// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/protocol.hpp"
#include "state.hpp"
#include "xolotl_git.h"
#include "xolotl_version.h"
#include "xolotl/platform/cpu.hpp"
#include "xolotl/platform/memory.hpp"

namespace xolotl::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard
};
MemSample mem_sample() {
    const xolotl::platform::ProcessMemory p = xolotl::platform::process_memory();
    MemSample m;
    m.faults = p.faults;
    m.rss_mib = p.rss_mib;
    m.avail_mib = p.avail_mib;
    m.commit_mib = p.commit_mib;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const xolotl::core::Progress& p = xolotl::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const xolotl::platform::ThreadWaits w = xolotl::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    xolotl::core::Progress& p = xolotl::core::progress();
    std::fprintf(f, "xolotl serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", XOLOTL_VERSION, stage_text().c_str(),
                 (long long) ((xolotl::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = xolotl::core::diag_pool_fn().load()) fn(f);
        if (auto fn = xolotl::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

// the recorder's last look at an engine that is ending (a stall the watchdog found, or any other abrupt exit):
// the recorder's own thread writes the file, so this works while the command thread is stuck.  Bounded: it must
// never keep the engine from ending.  Nothing on stdout.  `why` names the dump and the log line ("stall", "error").
void last_look_dump(const char* why) {
    auto& rec = xolotl::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder running: nothing to ask for
    int slices = 100;   // 20 ms slices: the asking and the waiting together stay within 2 s
    uint64_t ticket = 0;
    while (slices > 0 && (ticket = rec.request_dump(why)) == 0) {   // refused while a dump is being written:
        if (!rec.running()) break;                                  // ask again every 20 ms; a recorder that
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // ended is not asked for again
        --slices;
    }
    if (ticket == 0) {
        xolotl::log::error("xolotl serve", "no %s dump: the recorder refused one", why);
        return;
    }
    std::string path, err;
    for (int i = 0; i < slices; ++i) {   // 20 ms polls, what is left of the 2 s
        const auto st = rec.take_result(ticket, path, err);
        if (st == xolotl::core::trace::DumpState::done) {
            if (err.empty()) xolotl::log::error("xolotl serve", "%s dump %s", why, path.c_str());
            else xolotl::log::error("xolotl serve", "%s dump failed: %s", why, err.c_str());
            return;
        }
        if (st == xolotl::core::trace::DumpState::gone) {
            xolotl::log::error("xolotl serve", "no %s dump: its result is gone", why);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    xolotl::log::error("xolotl serve", "no %s dump: still being written after 2 s", why);
}

void Runtime::report_conversations(long long restored, double restored_ms) {
    if (!conversations) return;
    report_park_pool();
    // The disk tier's figures ride along, under their own names: a write or a read that went to disk is not the RAM
    // tier's, and a counter that mixes them cannot tell a tier that is working from one that is refused.
    xolotl::protocol::DiskFigures df;
    const xolotl::protocol::DiskFigures* disk_figures = nullptr;
    if (disk.enabled()) {
        const auto st = disk.stats();
        df.files = st.files;
        df.bytes = st.bytes;
        df.counted = st.counted;
        df.budget = st.budget;
        df.written = st.written;
        df.written_bytes = st.written_bytes;
        df.whole_bytes = st.whole_bytes;
        df.read_bytes = st.read_bytes;
        df.restored = st.restored;
        df.evicted = st.evicted;
        df.dropped = st.dropped;
        df.streamed = st.streamed;
        df.streamed_bytes = st.streamed_bytes;
        df.kv_in_files = st.kv_in_files;
        df.refused_budget = st.refused_budget;
        df.refused_volume = st.refused_volume;
        df.refused_queue = st.refused_queue;
        disk_figures = &df;
    }
    xolotl::protocol::emit_text(xolotl::protocol::conversation_line(conversations->size(), conversations->bytes(),
                                                                    conversations->evictions(), parking_refusals.total(),
                                                                    restored, restored_ms, disk_figures,
                                                                    (long long) (conversations->locked_bytes() >> 20),
                                                                    (long long) (conversations->lock_skipped_bytes() >> 20), &park_figures));
}

bool Runtime::capture_admit(uint64_t need, uint64_t floor, xolotl::core::Admission* verdict) {
    uint64_t guard_floor = 0;
    const bool guard_ok = xolotl::platform::ram_guard_level(nullptr, &guard_floor) == xolotl::platform::RamLevel::Ok;
    const xolotl::core::Admission a = xolotl::core::conversation_admission(
        guard_ok, guard_floor, xolotl::core::conversation_available_memory(), need, floor);
    if (verdict) *verdict = a;
    return (bool) a;
}

bool Runtime::capture_admit_shedding(uint64_t need, uint64_t floor, xolotl::core::Admission* verdict) {
    xolotl::core::Admission why;
    if (capture_admit(need, floor, &why)) return true;
    if (!conversations || why.check == xolotl::core::AdmitCheck::NoTelemetry) {
        if (verdict) *verdict = why;
        return false;
    }
    (void) shed_park_pool();
    (void) conversations->take_freed();
    xolotl::platform::release_free_heap();
    if (capture_admit(need, floor, &why)) return true;
    // Physical-pressure eviction can also drop idle slots, but never the retained reuse buffers.
    if (!why.may_admit_after_reclaim(conversations->evictable_bytes())) {
        if (verdict) *verdict = why;
        return false;
    }
    size_t handed = 0;
    const size_t shed = conversations->evict_until_fits(
        [&] {
            (void) conversations->take_freed();
            xolotl::platform::release_free_heap();
            return capture_admit(need, floor);
        },
        [&] {
            // spilling keeps an evicted park in RAM until the disk tier takes it, and only the RAM guard drains that
            // queue otherwise: this gate hands the parks over itself, or the shed frees nothing
            for (auto& sc : conversations->take_spilled())
                if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                    disk.put(std::move(sc), disk_queue_cap()))
                    ++handed;
        });
    if (shed)
        xolotl::log::info("xolotl serve", "conversation cache: RAM admission short, shed %zu parked conversation%s (%zu handed to the disk tier) and retried (need %zu MiB plus %llu MiB floor)",
                          shed, shed == 1 ? "" : "s", handed, (size_t) (need >> 20), (unsigned long long) o.conversation_cache_min_free_mib);
    return capture_admit(need, floor, verdict);
}

uint64_t Runtime::untiered_park_floor() const {
    return std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, xolotl::platform::ram_reserve());
}

size_t Runtime::park_recycle_limit(std::optional<size_t> full_segments) {
    xolotl::core::Admission room;
    if (!capture_admit(0, untiered_park_floor(), &room)) return 0;
    const size_t headroom = (size_t) (room.available - room.floor);
    return full_segments ? std::min(headroom, *full_segments * xolotl::core::ConversationBuffer::segment_bytes)
                         : headroom;
}

void Runtime::refuse_parking(const xolotl::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    park_figures.note(why);
    if (parking_refusals.refused()) {
        const bool ram = conversations && conversations->enabled();
        xolotl::log::warn("xolotl serve", "conversation cache: %s refused for %zu tokens (snapshot %llu MiB): %s; %s closed "
                          "until free RAM recovers", what, tokens,
                          (unsigned long long) (snapshot_bytes >> 20), xolotl::core::conversation_refusal(why).c_str(),
                          ram && disk.enabled() ? "both tiers (RAM and disk)" : disk.enabled() ? "the disk tier" : "the RAM tier");
    }
    report_conversations();
}

void Runtime::parking_admitted() {
    if (const uint64_t n = parking_refusals.admitted())
        xolotl::log::info("xolotl serve", "conversation cache: RAM admission open again: %llu refusal%s while it was closed, "
                          "%llu since startup", (unsigned long long) n, n == 1 ? "" : "s",
                          (unsigned long long) parking_refusals.total());
}

bool Runtime::admit_parking(uint64_t need, uint64_t floor, const char* what, size_t tokens, uint64_t snapshot_bytes,
                            bool shed) {
    xolotl::core::Admission a;
    if ((shed ? capture_admit_shedding(need, floor, &a) : capture_admit(need, floor, &a))) {
        parking_admitted();
        return true;
    }
    refuse_parking(a, what, tokens, snapshot_bytes);
    return false;
}

bool Runtime::next_line(std::string& out) {
    const Clock::time_point t0 = Clock::now();
    std::unique_lock<std::mutex> lk(in_mu);
    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
    gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    const Clock::time_point t0 = Clock::now();
    std::unique_lock<std::mutex> lk(in_mu);
    const bool came = in_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !in_lines.empty() || in_eof; });
    gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
    if (!came) return 0;
    if (in_lines.empty()) return -1;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return 1;
}

bool Runtime::halted() {
    if (stop_req.load() || stdin_lost.load()) return true;
    xolotl::platform::MemoryStalls stalls;
    uint64_t avail = 0, floor = 0;
    if (xolotl::platform::ram_guard_level(&avail, &floor, &stalls) != xolotl::platform::RamLevel::Critical) {
        if (ram_trim_ms.load(std::memory_order_relaxed) >= 0 &&
            xolotl::platform::ram_guard_level() == xolotl::platform::RamLevel::Ok)
            ram_trim_ms.store(-1);   // RAM came back: the next critical spell trims again
        return false;
    }
    // Critical: trim first (only the give-backs that are safe from any thread; the decode loop's shed moved the
    // parked conversations to disk already), then let the request run on for a grace window while the OS pages the
    // trimmed memory out. Below the hard floor, or still critical after the window, the request stops as before.
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t at = ram_trim_ms.load();
    if (at < 0 && ram_trim_ms.compare_exchange_strong(at, now)) {
        const long long got = trim_ram();
        xolotl::log::warn("xolotl serve", "RAM critical (%llu MiB free < %llu MiB guard): trimmed %+lld MiB, the "
                          "request runs on for up to %llu s", (unsigned long long) (avail >> 20),
                          (unsigned long long) (floor >> 20), got,
                          (unsigned long long) (xolotl::platform::kRamTrimGraceMs / 1000));
        at = now;
    }
    const bool above_hard = xolotl::platform::available_memory() >= xolotl::platform::ram_hard_floor(floor);
    if (above_hard && now - at < (int64_t) xolotl::platform::kRamTrimGraceMs) return false;
    std::lock_guard<std::mutex> lock(ram_stop_mu);
    if (!ram_stop_reason.empty()) return true;
    const uint64_t footprint = (uint64_t) xolotl::platform::process_memory().footprint_mib << 20;
    const uint64_t own = ready_footprint > 0 && footprint > ready_footprint ? footprint - ready_footprint : 0;
    const uint64_t drop = ready_avail > avail ? ready_avail - avail : 0;
    ram_stop_reason = xolotl::platform::ram_stop_message(avail, floor, xolotl::platform::ram_hard_floor(floor),
                                                         stalls, drop > own ? drop - own : 0, own);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (xolotl::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            xolotl::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            xolotl::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            xolotl::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            [&] {   // the pre-tokenizer the pack's tokenizer.json names (the adapter's first one when it lists none)
                const std::string_view json((const char*) cj.data(), cj.size());
                auto named = [&](const xolotl::model::ModelAdapter::PreTokenizer& p) {
                    return json.find("\"pre\": \"" + std::string(p.name) + "\"") != std::string_view::npos;
                };
                for (const auto& p : pres_)
                    if (named(p)) { pre_ = p; return true; }
                return named(pre_);
            }()) {
            text_tokenizer.set_pretokenize(pre_.split);
            text_tokenizer.set_ignore_merges(pre_.ignore_merges);
            text_tokenizer.set_sentencepiece(pre_.sentencepiece);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    gent_seq = 0;
    stop_req.store(false);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running

    in_eof = false;
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
    reader_ = std::thread([&] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        std::string l, buf;
        char chunk[4096];
        // the next bytes of stdin, waited for in slices so that the runtime's end stops this thread before its state
        // goes; -2 when it has
        auto read_some = [&]() -> std::ptrdiff_t {
            while (!xolotl::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) xolotl::platform::pipe_read(0, chunk, sizeof chunk);
        };
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
                const std::ptrdiff_t n = read_some();
                if (n == -2) return false;
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        // exactly n raw bytes: what the line reader already holds, then the pipe
        auto read_exact = [&](size_t n, std::string& out) -> bool {
            while (buf.size() < n) {
                const std::ptrdiff_t got = read_some();
                if (got == -2) return false;
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                buf.append(chunk, (size_t) got);
            }
            out.assign(buf, 0, n);
            buf.erase(0, n);
            return true;
        };
        // PROMPT <nbytes> [plain=a:b,...] [cut=c,...] + nbytes of text: the same, held by handle and answered at once
        // "PROMPT <handle> <n>" (or "PROMPT ERR <why>"); the main loop never sees it.  PROMPTI [img] <ids> likewise.
        // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...] + nbytes of UTF-8: tokenize
        // here (`plain` byte spans are text; pre-tokenizing starts afresh at each `cut` byte offset) and hand the main
        // loop the matching GEN/SGEN/BGEN line, with "@<seq>" where the ids would be.  False: the input ends inside the
        // payload.
        auto take_text = [&](const std::string& head_line, std::string& line_out) -> bool {
            std::vector<std::string> tk;
            {
                std::istringstream is(head_line);
                for (std::string w; is >> w;) tk.push_back(w);
            }
            const size_t lead = tk[0] == "PROMPT" ? 1 : tk[0] == "GENT" ? 2 : 3;   // the command, [the slot,] max_new
            std::string head = tk[0] == "PROMPT" ? tk[0] : tk[0].substr(0, tk[0].size() - 1);
            long long nbytes = -1;
            std::string plain_text, cut_text;
            bool sp = true;   // sp=0: tokenize the payload as plain text (no special tokens; the raw-completion API)
            for (size_t i = 1; i < tk.size(); ++i) {
                if (i < lead) head += " " + tk[i];
                else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                else if (tk[i].rfind("cut=", 0) == 0) cut_text = tk[i].substr(4);
                else if (tk[i] == "sp=0") sp = false;
                else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
                else if (nbytes < 0) {
                    char* nb_end = nullptr;
                    errno = 0;
                    const long long parsed = std::strtoll(tk[i].c_str(), &nb_end, 10);
                    if (nb_end != tk[i].c_str() && *nb_end == '\0' && errno == 0) nbytes = parsed;
                }
            }
            if (tk.size() < lead || nbytes < 0 || nbytes > (1LL << 31)) {
                line_out = "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...]";
                return true;
            }
            std::string payload;
            if (!read_exact((size_t) nbytes, payload)) { line_out = "ERR_GENT the prompt text was cut short"; return false; }
            if (!text_tokenizer_note.empty()) { line_out = "ERR_GENT " + text_tokenizer_note; return true; }
            std::vector<xolotl::program::Tokenizer::Span> spans;
            for (size_t p = 0; p < plain_text.size();) {
                char* e1 = nullptr;
                const unsigned long long a = std::strtoull(plain_text.c_str() + p, &e1, 10);
                if (*e1 != ':') break;
                char* e2 = nullptr;
                const unsigned long long b = std::strtoull(e1 + 1, &e2, 10);
                spans.push_back({(size_t) a, (size_t) b});
                p = (size_t) (e2 - plain_text.c_str());
                if (p < plain_text.size() && plain_text[p] == ',') ++p;
            }
            std::vector<size_t> cuts;
            for (size_t p = 0; p < cut_text.size();) {
                char* e = nullptr;
                const unsigned long long c = std::strtoull(cut_text.c_str() + p, &e, 10);
                if (e == cut_text.c_str() + p || (!cuts.empty() && c <= cuts.back()) || c > payload.size()) {
                    line_out = "ERR_GENT bad cut list: ascending byte offsets into the text";
                    return true;
                }
                cuts.push_back((size_t) c);
                p = (size_t) (e - cut_text.c_str());
                if (p < cut_text.size() && cut_text[p] == ',') ++p;
            }
            std::vector<int32_t> tids;
            std::string terr;
            if (!text_tokenizer.encode(payload, sp, spans, cuts, tids, terr)) { line_out = "ERR_GENT tokenizer: " + terr; return true; }
            if (tids.empty()) { line_out = "ERR_GENT empty prompt"; return true; }
            if (tk[0] == "PROMPT") {
                const size_t n = tids.size();
                const uint64_t handle = hold_prompt({std::move(tids), false});
                std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
                std::fflush(stdout);
                line_out.clear();
                return true;
            }
            std::lock_guard<std::mutex> lk(gent_mu);
            const uint64_t seq = ++gent_seq;
            gent_ids[seq] = std::move(tids);
            constexpr size_t kGentIdsMax = 256;
            while (gent_ids.size() > kGentIdsMax) gent_ids.erase(gent_ids.begin());   // cap unclaimed requests
            line_out = head + " @" + std::to_string(seq);
            return true;
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop_req.store(true); continue; }
            if (l.rfind("LIVE ", 0) == 0) { live_take(l); continue; }
            if (l == "TRACE") {   // a flight-recorder dump on request: the recorder's ticket is taken here (its
                // calls are thread-safe), the one answer line comes from the command thread; a TRACE while one
                // is outstanding is dropped (the server sends one at a time).  The reader writes nothing.
                if (trace_state_.load() != 0) continue;
                auto& rec = xolotl::core::trace::Recorder::get();
                if (!rec.running()) trace_state_.store(3);
                else if (const uint64_t t = rec.request_dump("command")) {
                    trace_ticket_.store(t);   // the ticket before state 1, so the command thread finds it
                    trace_state_.store(1);
                } else trace_state_.store(2);
            }
            if (l.rfind("PROMPTI", 0) == 0) {
                take_prompt_ids(l);
                continue;
            }
            if (l.rfind("GENT ", 0) == 0 || l.rfind("SGENT ", 0) == 0 || l.rfind("BGENT ", 0) == 0 ||
                l.rfind("PROMPT ", 0) == 0) {
                const bool prompt = l.rfind("PROMPT ", 0) == 0;
                std::string rewritten;
                const bool framed = take_text(l, rewritten);
                if (prompt && !rewritten.empty()) {   // refused: said at once, like the answer
                    std::printf("PROMPT ERR %s\n", rewritten.rfind("ERR_GENT ", 0) == 0 ? rewritten.c_str() + 9 : rewritten.c_str());
                    std::fflush(stdout);
                    rewritten.clear();
                }
                if (prompt) {
                    if (!framed) break;
                    continue;
                }
                l = rewritten;
                if (!framed) {   // the input ended inside the payload: report it
                    std::lock_guard<std::mutex> lk(in_mu);
                    in_lines.push_back(l);
                    in_cv.notify_one();
                    break;
                }
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(l);
            in_cv.notify_one();
        }
        stdin_lost.store(true);
        stop_req.store(true);
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
    });

    {
        std::lock_guard<std::mutex> lock(ram_stop_mu);
        ram_stop_reason.clear();
        ram_trim_ms.store(-1);
    }

    after_input_start();
    return 0;
}

// What is left once everything is allocated, which init_after_input calls after the start's last allocations: a GPU
// filled to the brim may not fail but page, and a page-in while the verify graph spins on a host flag stalls the request
// for good
void Runtime::note_free_vram() {
    size_t free_b = 0, total_b = 0;
    const cudaError_t e = xolotl::core::gpu_mem_info(&free_b, &total_b);
    if (e != cudaSuccess) {
        xolotl::log::warn("xolotl", "could not measure free VRAM after loading (%s)", cudaGetErrorString(e));
        return;
    }
    const int64_t free_mib = (int64_t) (free_b >> 20);
    const int floor = vram_floor_mib();
    if (free_mib >= floor) {
        xolotl::log::info("xolotl serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
    } else {
        xolotl::log::warn("xolotl", "requests may stall with %lld MiB of VRAM free after loading (below the %d MiB floor). "
                                    "With --expert-cache auto, try raising --vram-reserve-mib", (long long) free_mib, floor);
    }
}

int Runtime::announce() {
    print_info();
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    {   // the build's commit, and the processors that share each L3 cache (the console's load per CCD)
        std::string l3;
        for (const std::vector<int>& g : xolotl::platform::cpu_l3_groups()) {
            std::string part;
            for (size_t i = 0; i < g.size(); ++i) {
                size_t j = i;
                while (j + 1 < g.size() && g[j + 1] == g[j] + 1) ++j;
                part += (part.empty() ? "" : ",") + std::to_string(g[i]) + (j > i ? "-" + std::to_string(g[j]) : "");
                i = j;
            }
            l3 += (l3.empty() ? "" : ";") + part;
        }
        std::printf("INFO commit=%s%s%s%s\n", XOLOTL_BENCH_GIT, XOLOTL_BENCH_DIRTY ? "-dirty" : "",
                    l3.empty() ? "" : " cpu_l3=", l3.c_str());
    }
    if (!o.lossy.empty()) {   // the flags that change the output, for a client that labels what it measures
        std::string flags;
        for (const auto& f : o.lossy) flags += (flags.empty() ? "" : ",") + f.flag;
        std::printf("INFO lossy=%s\n", flags.c_str());
    }
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = o.stall_seconds;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                xolotl::core::Progress& p = xolotl::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    xolotl::log::error("xolotl serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again (--stall-seconds)",
                                 limit, stage_text().c_str());
                    stall_report(xolotl::log::stream(), p.ticks.load() - ticks_at);
                    xolotl::core::end_engine(xolotl::core::kStallExit);   // its last look first (last_look -> the
                        // recorder's own thread, at most 2 s), then: no spin kernel outlives the process, and no
                        // fault report holds the process's memory
                }
            }).detach();
    }
    return 0;
}

}  // namespace xolotl::program::serve
