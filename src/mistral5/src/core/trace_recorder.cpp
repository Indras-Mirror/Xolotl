// src/core/trace_recorder.cpp - the flight recorder thread, its history and its Chrome/Perfetto JSON dumps.
// The dump file is written to a .tmp name and renamed, so a reader never sees a half file; the dir keeps the
// newest 20 dumps - the `error` ones their own newest 3 -, their names leading with the zero-padded epoch ms
// so the name order is the time order.
#include "basalt/core/trace_recorder.hpp"

#include "basalt/core/trace.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace basalt::core::trace {

namespace fs = std::filesystem;

namespace {

/// us with 3 decimals, from steady ns, printed without floating point so no value loses digits
std::string us3(uint64_t ns) {
    const std::string frac = std::to_string(ns % 1000ull);
    return std::to_string(ns / 1000ull) + "." + std::string(3 - frac.size(), '0') + frac;
}

/// The reason a dump name carries (basalt-trace-<epoch ms>-<pid>-<seq>-<reason>.json), "" when it is not one.
std::string dump_reason(const std::string& name) {
    if (name.rfind("basalt-trace-", 0) != 0 || name.size() <= 5 || name.compare(name.size() - 5, 5, ".json") != 0)
        return std::string();
    size_t pos = 13;   // after the prefix: the ms, the pid and the seq fields lead the reason
    for (int field = 0; field < 3; ++field) {
        const size_t dash = name.find('-', pos);
        if (dash == std::string::npos) return std::string();
        pos = dash + 1;
    }
    return name.substr(pos, name.size() - 5 - pos);
}

}  // namespace

std::string chrome_json(const Event* ev, size_t n, int pid, const char* reason, double window_s, uint64_t dropped) {
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ev[a].t0_ns < ev[b].t0_ns; });
    bool lane_used[kLanes] = {};
    for (size_t i = 0; i < n; ++i)
        if (ev[i].lane < kLanes) lane_used[ev[i].lane] = true;
    // every piece is appended: a name of any length goes in whole, nothing is ever cut to a fixed buffer
    const std::string pid_s = std::to_string(pid);
    std::string out = "{\"traceEvents\":[{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":" + pid_s +
                      ",\"tid\":0,\"args\":{\"name\":\"basalt\"}}";
    for (int lane = 0; lane < kLanes; ++lane) {
        if (!lane_used[lane]) continue;
        const std::string tname = lane == 0 ? "command" : "lane " + std::to_string(lane);
        out += ",{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" + pid_s + ",\"tid\":" + std::to_string(lane) +
               ",\"args\":{\"name\":\"" + tname + "\"}}";
    }
    for (const size_t i : order) {   // merged over the lanes by start time
        const Event& e = ev[i];
        out += ",{\"name\":\"";
        out += site_name((Site) e.site);
        out += e.kind == 1 ? "\",\"ph\":\"i\",\"s\":\"t\",\"pid\":" : "\",\"ph\":\"X\",\"pid\":";
        out += pid_s;
        out += ",\"tid\":";
        out += std::to_string((int) e.lane);
        out += ",\"ts\":";
        out += us3(e.t0_ns);
        if (e.kind != 1) {
            const uint64_t dur_ns = e.t1_ns >= e.t0_ns ? e.t1_ns - e.t0_ns : 0;
            out += ",\"dur\":";
            out += us3(dur_ns);
        }
        out += ",\"args\":{\"slot\":";
        out += std::to_string(e.slot);
        out += ",\"payload\":";
        out += std::to_string(e.payload);
        out += "}}";
    }
    char w[64];   // %.3f of a finite double fits
    std::snprintf(w, sizeof w, "%.3f", window_s);
    out += "],\"otherData\":{\"reason\":\"";
    out += reason != nullptr ? reason : "";
    out += "\",\"window_s\":";
    out += w;
    out += ",\"dropped\":";
    out += std::to_string(dropped);
    out += ",\"events\":";
    out += std::to_string(n);
    out += "}}";
    return out;
}

// Leaked on purpose and never destroyed: a std::exit with the recorder on then neither meets a joinable std::thread
// in a destructor (std::terminate, an abort and a core dump) nor destroys the mutex, the condition variable and the
// rings under a thread that may still be waiting or draining - the OS ends that thread with the process.  A clean
// exit stops the thread anyway: serve's ~Runtime (program/serve/state.hpp) calls stop().
Recorder& Recorder::get() {
    static Recorder* const r = new Recorder();
    return *r;
}

std::string Recorder::clean_reason(const char* reason) {
    std::string out;
    if (reason != nullptr)
        for (const char c : std::string(reason))
            if (((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-') &&
                out.size() < 32)
                out.push_back(c);
    return out.empty() ? std::string("dump") : out;
}

bool Recorder::start(double window_s, const std::string& dir, std::string& err) {
    err.clear();
    if (!(window_s > 0.0) || !std::isfinite(window_s)) { err = "the window needs SECONDS > 0"; return false; }
    std::lock_guard<std::mutex> g(mx_);
    if (running_.load(std::memory_order_relaxed)) { err = "the recorder is already running"; return false; }
    dir_ = dir;
    window_s_ = window_s;
    // --trace-ring's range is (0, 60] (arguments.cpp): clamped before the size_t cast, a value past the range can
    // never wrap the history size into something
    const double sized = std::min(window_s, 60.0);
    const size_t cap = std::min<std::size_t>(std::max<std::size_t>((size_t) (sized * 8192.0), 65536),
                                             2u * 1024u * 1024u);
    hist_.assign(cap, Event{});
    hist_cap_ = cap;
    hist_pos_ = 0;
    hist_count_ = 0;
    scratch_.clear();
    stop_ = false;
    request_ = false;
    pending_reason_.clear();
    pending_ticket_ = 0;
    finished_.clear();   // tickets are never reused either way: the counter keeps running across restarts
    dropped_saved_.store(0, std::memory_order_relaxed);
    enable_rings();   // producers may already run: they see the rings through ring_on's acquire
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this] { thread_main(); });
    } catch (const std::exception& e) {
        // no disable_rings(): other threads may already be pushing into the rings and freeing them would be a
        // use after free.  They stay enabled with no consumer: a full ring just drops.
        running_.store(false, std::memory_order_release);
        err = std::string("cannot start the recorder thread: ") + e.what();
        return false;
    }
    return true;
}

void Recorder::stop() {
    {
        std::lock_guard<std::mutex> g(mx_);
        if (!running_.load(std::memory_order_relaxed)) return;
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();   // its last drain is the rings' last one: producers are joined already
    running_.store(false, std::memory_order_release);
    disable_rings();
}

bool Recorder::running() const { return running_.load(std::memory_order_acquire); }

uint64_t Recorder::request_dump(const char* reason) {
    std::lock_guard<std::mutex> g(mx_);
    // one dump at a time; stop_ says stop() has begun: its thread may already be past its last turn, and a
    // ticket handed out now would wait for a dump that never gets written
    if (!running_.load(std::memory_order_relaxed) || stop_ || request_) return 0;
    request_ = true;
    pending_reason_ = clean_reason(reason);
    pending_ticket_ = ++ticket_seq_;
    cv_.notify_all();
    return pending_ticket_;
}

DumpState Recorder::take_result(uint64_t ticket, std::string& path, std::string& err) {
    std::lock_guard<std::mutex> g(mx_);
    path.clear();
    err.clear();
    for (size_t i = 0; i < finished_.size(); ++i)
        if (finished_[i].ticket == ticket) {
            path = std::move(finished_[i].path);
            err = std::move(finished_[i].err);
            finished_.erase(finished_.begin() + (long) i);
            return DumpState::done;
        }
    return request_ && pending_ticket_ == ticket ? DumpState::pending : DumpState::gone;
}

bool Recorder::dump_now(const char* reason, std::string& path, std::string& err) {
    path.clear();
    err.clear();
    if (running_.load(std::memory_order_acquire)) { err = "stop the recorder thread first"; return false; }
    drain_all();   // the rings may still be enabled: their last events join the history before the write
    write_dump(clean_reason(reason), path, err);
    return err.empty();
}

uint64_t Recorder::dropped() const {
    uint64_t sum = 0;
    size_t alive = 0;
    for (int lane = 0; lane < kLanes; ++lane)
        if (const Ring* r = lane_ring(lane)) { sum += r->dropped(); ++alive; }
    return alive > 0 ? sum : dropped_saved_.load(std::memory_order_relaxed);
}

void Recorder::thread_main() {
    for (;;) {
        bool req = false, stop = false;
        std::string reason;
        uint64_t ticket = 0;
        {
            std::unique_lock<std::mutex> g(mx_);
            stop = stop_;
            if (request_) { req = true; reason = pending_reason_; ticket = pending_ticket_; }
            else if (!stop)
                cv_.wait_for(g, std::chrono::milliseconds(20), [this] { return request_ || stop_; });
        }
        drain_all();
        if (req) {
            std::string path, werr;
            write_dump(reason, path, werr);   // on this thread: no producer and no command thread waits on disk
            std::lock_guard<std::mutex> g(mx_);
            finished_.push_back(Finished{ticket, std::move(path), std::move(werr)});
            if (finished_.size() > kKeptResults) finished_.erase(finished_.begin());   // the oldest untaken drops
            pending_ticket_ = 0;
            request_ = false;   // a request that comes after this sees an idle recorder again
        }
        if (stop) break;
    }
}

void Recorder::drain_all() {
    if (hist_cap_ == 0) return;
    if (scratch_.empty()) scratch_.resize(4096);
    uint64_t sum = 0;
    size_t alive = 0;
    for (int lane = 0; lane < kLanes; ++lane) {
        Ring* const r = lane_ring(lane);
        if (r == nullptr) continue;   // the rings are off again
        ++alive;
        sum += r->dropped();
        for (;;) {
            const size_t k = r->drain(scratch_.data(), scratch_.size());
            for (size_t i = 0; i < k; ++i) {   // overflow overwrites the oldest: the history is a ring
                hist_[hist_pos_] = scratch_[i];
                hist_pos_ = (hist_pos_ + 1) % hist_cap_;
                if (hist_count_ < hist_cap_) ++hist_count_;
            }
            if (k < scratch_.size()) break;
        }
    }
    if (alive > 0) dropped_saved_.store(sum, std::memory_order_relaxed);   // for the dumps after disable_rings()
}

void Recorder::write_dump(const std::string& reason, std::string& path, std::string& err) {
    path.clear();
    err.clear();
    // the events of the last window, oldest first, merged over the lanes by start time
    const uint64_t now = now_ns();
    const long double span = (long double) window_s_ * 1e9L;
    const uint64_t cutoff = span >= (long double) now ? 0 : (uint64_t) ((long double) now - span);
    std::vector<Event> win;
    win.reserve(hist_count_);
    const size_t first = hist_count_ == hist_cap_ ? hist_pos_ : 0;   // the oldest event in the ring
    for (size_t i = 0; i < hist_count_; ++i) {
        const Event& e = hist_[(first + i) % hist_cap_];
        if (e.t0_ns >= cutoff) win.push_back(e);
    }
    std::stable_sort(win.begin(), win.end(), [](const Event& a, const Event& b) { return a.t0_ns < b.t0_ns; });
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) { err = "cannot create " + dir_ + ": " + ec.message(); return; }
    const int pid = (int) basalt::platform::process_id();
    const std::string json = chrome_json(win.data(), win.size(), pid, reason.c_str(), window_s_, dropped());
    // the name leads with the epoch ms zero-padded to 13 digits, then the pid and a per-process sequence number:
    // the name order is the time order, and two dumps never share a name
    const uint64_t epoch_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::system_clock::now().time_since_epoch()).count();
    char stamp[24];
    std::snprintf(stamp, sizeof stamp, "%013llu", (unsigned long long) epoch_ms);
    const std::string dump_name = std::string("basalt-trace-") + stamp + "-" + std::to_string(pid) + "-" +
                                  std::to_string(++dump_seq_) + "-" + reason + ".json";
    path = dir_ + "/" + dump_name;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { err = "cannot open " + tmp + " for writing"; return; }
        f.write(json.data(), (std::streamsize) json.size());
        f.close();
        if (!f) {
            err = "writing " + tmp + " failed";
            std::error_code e2;
            fs::remove(tmp, e2);
            return;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        err = "cannot move the dump into place: " + ec.message();
        std::error_code e2;
        fs::remove(tmp, e2);
        path.clear();
        return;
    }
    std::vector<std::string> names;
    for (fs::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind("basalt-trace-", 0) == 0 && name.size() > 5 && name.compare(name.size() - 5, 5, ".json") == 0)
            names.push_back(name);
    }
    std::sort(names.begin(), names.end());   // the leading fixed-width epoch ms makes the name order the time order
    // the newest 20 stay - the `error` ones their own newest 3 -, ...
    std::vector<bool> is_err(names.size());
    size_t n_err = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        is_err[i] = dump_reason(names[i]) == "error";
        if (is_err[i]) ++n_err;
    }
    size_t extra_err = n_err > 3 ? n_err - 3 : 0;
    const size_t n_other = names.size() - n_err;
    size_t extra_other = n_other > 20 ? n_other - 20 : 0;
    for (size_t i = 0; i < names.size(); ++i) {
        size_t& extra = is_err[i] ? extra_err : extra_other;
        if (extra == 0) continue;
        if (names[i] == dump_name) continue;   // ... but never the dump just written, whatever the sort says
        std::error_code e2;
        fs::remove(fs::path(dir_) / names[i], e2);
        --extra;
    }
}

}  // namespace basalt::core::trace
