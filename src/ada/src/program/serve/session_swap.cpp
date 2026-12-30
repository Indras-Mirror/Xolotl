// src/program/serve/session_swap.cpp - the session server's batch rounds: a slot swapped out and in, preemption, the next
// batch window, and the image encoder's commands.
#include "session_runtime.hpp"

#include <cctype>
#include <iomanip>

namespace xolotl::program::serve {

// Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    xolotl::model::ModelSession& s = *sessions_[(size_t) b];
    xolotl::core::RunningState rs;
    xolotl::model::Result r = s.running_state(sl.p, true, rs);
    if (r.ok()) r = s.save_cells(sl.swap, sl.p);
    if (r.ok()) {   // the running state too (its head, then its regions): the session's own buffers go back with its cells
        sl.swap_state.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
        if (std::string e; !xolotl::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {xolotl::model::Status::Error, e};
    }
    if (!r.ok()) {
        xolotl::log::warn("xolotl serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    s.kv_trim(0);
    sl.swapped = true;
    ++preempted_total_;
    xolotl::log::info("xolotl serve", "KV pool: slot %d preempted at %lld positions, its cells in RAM (%s)", b, (long long) sl.p,
                      s.kv_pool_line().c_str());
    return true;
}

// A request longer than every running slot's conversation that the pool cannot back takes its room from the newest running
// slots (preempted: they resume, oldest first, once the pool backs them); a shorter one waits for a slot's end.
// `refused` is the pool's refusal of the request: returned as it is when no slot is preempted, so the request ends
// with the pool's own reason.
xolotl::model::Result SessionRuntime::preempt_for(int b, int64_t positions, xolotl::model::Result refused) {
    std::vector<int> order;
    int64_t longest = 0;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            order.push_back(i);
            longest = std::max(longest, bs[(size_t) i].p);
        }
    xolotl::model::Result r = std::move(refused);
    if (order.empty() || positions <= longest) return r;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return bs[(size_t) x].t0 > bs[(size_t) y].t0; });
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != xolotl::model::Status::Refused) break;
    }
    return r;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
bool SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    xolotl::model::ModelSession& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot
    if (pool_back(b, want, true).status == xolotl::model::Status::Refused) return false;
    xolotl::model::Result r = s.restore_cells(sl.swap, sl.p);
    xolotl::core::RunningState rs;
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {xolotl::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !xolotl::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {xolotl::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (!r.ok()) {
        xolotl::log::warn("xolotl serve", "KV pool: slot %d could not resume (%s)", b, r.message.c_str());
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    xolotl::log::info("xolotl serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return true;
}

void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    // a slot that resumes and another preempted in one round leave both counts as they were: the slots and the
    // preemption count still moved, so the line goes out again
    if (running == sched_running_ && swapped == sched_swapped_ && preempted_total_ == sched_preemptions_ &&
        which == sched_which_)
        return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    sched_preemptions_ = preempted_total_;
    sched_which_ = which;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again; when nothing newer is left to preempt it sits out the round. When none can run, the newest such request ends
// (finish `room`): its conversation stays cached, so the next round's room comes from it.
bool SessionRuntime::next_batch_window() {
    struct InWindow {
        bool& on;
        const bool was;
        ~InWindow() { on = was; }
    } in_window{in_window_, in_window_};
    in_window_ = true;
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        if (!swap_in(b)) break;
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1;
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        xolotl::model::Result r = pool_back(b, want, true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); r.status == xolotl::model::Status::Refused && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped) continue;
            // a job in flight on the split pipeline lands before a running slot gives its pages up: the job may hold that slot
            bool job_in_flight = false;
            for (int s = 0; s < (int) bs.size() && !job_in_flight; ++s) job_in_flight = pipeline_slot_inflight(s);
            if (!drain_split_pipeline()) return false;
            if (job_in_flight) {   // the landed job may have freed the room: ask again before a running slot is swapped out
                r = pool_back(b, want, true);
                if (r.status != xolotl::model::Status::Refused) continue;
            }
            if (!y.active || !swap_out(*it)) continue;   // the drain may have ended this slot
            r = pool_back(b, want, true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) xolotl::log::info("xolotl serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != xolotl::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        newest = b;
        if (!waited) xolotl::log::info("xolotl serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    if (ready == 0 && newest >= 0 && disk.writing_here()) return true;   // beside a write: its end may make room
    if (ready == 0 && newest >= 0) {
        xolotl::log::warn("xolotl serve", "KV pool: every running slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        std::fflush(stdout);
        sched_note();
        return true;
    }
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group. With a live conversation that reads video: one record a picture and one for the
// sound behind it, the reply's times each picture's and `sound=<rows,rows,...>` after them.
// ENCA <sound.f32> <out>: a sound file (16 kHz, mono, FP32) through a live conversation's ears: one record of its rows, `ENC OK <rows> <ms>`.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    const bool audio = cmd.rfind("ENCA ", 0) == 0;
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    std::vector<xolotl::model::ModelSession::ImageKvHold> holds(sessions_.size());
    for (size_t b = 0; b < bs.size() && b < holds.size(); ++b) {
        const BSlot& sl = bs[b];
        if (!sl.swapped)
            holds[b] = {std::max<int64_t>((int64_t) sl.ids.size(), sl.active ? sl.p : 0), sl.active};
    }
    // Slot 0 also serves the solo path. Keep both books' positions if they name the same model session.
    if (solo_out != nullptr || live_ok || solo_busy) {
        const auto& ids = solo_out != nullptr ? solo_out->live : live;
        holds[0].positions = std::max<int64_t>(holds[0].positions, (int64_t) ids.size());
        holds[0].active = holds[0].active || solo_busy;
    }
    session().images_begin(holds);
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, xolotl::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (audio) {
        std::istringstream in(cmd);
        std::string word, apath, opath;
        in >> word;
        if (!(in >> std::quoted(apath)) || !(in >> std::quoted(opath)) || !(in >> std::ws).eof())
            fail = "expected: ENCA <sound> <output>";
        else if (live_ == nullptr || !live_->hears_audio()) fail = "this model reads no audio";
        else {
            const auto te = Clock::now();
            std::FILE* fo = xolotl::platform::open_file_utf8(opath, "wb");
            const int we = errno;
            if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
            std::vector<float> rows;
            int n = 0;
            if (fo) {
                const xolotl::model::Result er = live_->encode_audio(apath, rows, n, [this] { live_between(); });
                if (!er.ok()) fail = er.message.empty() ? "sound encoding failed" : er.message;
                else if (n < 1) fail = "the sound has no rows";
                else if (!write_record(fo, rows, n, {0, 0})) fail = "short write to " + opath;
                if (std::fclose(fo) != 0 && fail.empty()) fail = "short write to " + opath;
            }
            if (fail.empty()) replies.push_back("ENC OK " + std::to_string(n) + " " + std::to_string(ms_since(te)));
        }
    } else if (video) {
        std::string vpath, opath;
        xolotl::vision::VideoOptions vo;
        const xolotl::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        xolotl::vision::Video v;
        const auto te = Clock::now();
        const bool film = live_ != nullptr && live_->reads_video();   // the live conversation's eyes and ears
        if (film || !session().reads_patches()) vo.fps = 0;   // a request that names no rate takes the model processor's
        if (film) vo.max_frames = 64;   // unless the request names a number: a minute at a picture a second
        if (!film && !session().reads_patches() && !session().reads_video()) fail = "this model reads no video";
        else if (!xolotl::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (film) {
            std::FILE* fo = xolotl::platform::open_file_utf8(opath, "wb");
            const int we = errno;
            if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
            xolotl::model::Live::Film f;
            if (fo) {
                const xolotl::model::Result er = live_->encode_video(vpath, vo.sound ? vpath + ".f32" : "", vo.fps, vo.max_frames,
                                                                     [&](const std::vector<float>& rows, int n, xolotl::model::ImageGrid grid) { return write_record(fo, rows, n, grid); },
                                                                     f, [this] { live_between(); });
                if (!er.ok()) fail = er.message.empty() ? "video encoding failed" : er.message;
                if (std::fclose(fo) != 0 && fail.empty()) fail = "short write to " + opath;
            }
            std::string sound;
            for (const int n : f.sound_rows) sound += (sound.empty() ? " sound=" : ",") + std::to_string(n);
            if (fail.empty())
                replies.push_back("ENC OK " + std::to_string(f.times.size()) + " " + std::to_string(f.picture_rows) + " 1 " + std::to_string(ms_since(te)) + " " +
                                  xolotl::vision::times_text(f.times) + sound);
        } else if (!session().reads_patches()) {   // the model's own processor
            std::FILE* fo = xolotl::platform::open_file_utf8(opath, "wb");
            const int we = errno;
            if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
            int groups = 0;
            xolotl::model::ImageGrid grid;
            std::vector<double> times;
            const auto put = [&](const std::vector<float>& rows, int n) {
                if (write_record(fo, rows, n, {0, 0})) return true;
                fail = "short write to " + opath;
                return false;
            };
            if (fo) {
                const xolotl::model::Result er = session().encode_video(vpath, vo.fps, vo.max_frames, put, groups, grid, times);
                if (!er.ok() && fail.empty()) fail = er.message;
                std::fclose(fo);
            }
            if (fail.empty())
                replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) +
                                  " " + std::to_string(ms_since(te)) + " " + xolotl::vision::times_text(times));
        } else if (!xolotl::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            xolotl::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = xolotl::platform::open_file_utf8(opath, "wb");
                const int we = errno;                       // the code from the failed open, taken at the failing call
                if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const xolotl::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message.empty() ? "video encoding failed" : er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      xolotl::vision::times_text(xolotl::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        constexpr const char* usage = "expected: ENC <image> <out> ...";
        for (;;) {
            in >> std::ws;
            if (in.eof()) break;
            if (!(in >> std::quoted(word)) || word.empty()) { fail = usage; break; }
            const int next = in.peek();
            if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<unsigned char>(next))) {
                fail = usage;
                break;
            }
            words.push_back(word);
        }
        if (words.empty() || words.size() % 2 != 0) fail = usage;
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = xolotl::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            std::vector<float> rows;
            int rows_n = 0;
            xolotl::model::ImageGrid grid;
            const auto te = Clock::now();
            const xolotl::model::Result er = bytes.empty() ? xolotl::model::Result{xolotl::model::Status::Error, "cannot read the image " + words[i]}
                                                           : live_ != nullptr && live_->sees()
                                                               ? live_->encode_image(bytes.data(), bytes.size(), rows, rows_n, grid, [this] { live_between(); })
                                                               : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message.empty() ? "image encoding failed" : er.message; break; }
            if (xolotl::core::diagnostics().decode_timing)
                xolotl::log::info("xolotl serve", "image %zu/%zu: grid %dx%d, %d rows, encoder %d ms",
                                  i / 2 + 1, words.size() / 2, grid.nx, grid.ny, rows_n, ms_since(te));
            std::FILE* fo = xolotl::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
            std::string handle;
            if (retain) {
                Block block;
                block.n_rows = rows_n;
                block.grid = grid;
                const int64_t dims[3] = {rows_n, grid.nx, grid.ny};
                block.hash = fnv1a(dims, sizeof dims);
                block.hash = fnv1a(rows.data(), rows.size() * sizeof(float), block.hash);
                block.rows = std::make_shared<const std::vector<float>>(std::move(rows));
                handle = media_cache.put(std::move(block));
            }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)) + (handle.empty() ? "" : " media=" + handle));
        }
    }
    session().images_done();
    // the server raises the refusal to the client; the engine log keeps it beside the cache and KV lines that explain it
    if (!fail.empty()) xolotl::log::info("xolotl serve", "the %s could not be read: %s", audio ? "sound" : video ? "video" : "image", fail.c_str());
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace xolotl::program::serve
