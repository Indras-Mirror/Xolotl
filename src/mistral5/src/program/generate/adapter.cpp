// src/program/generate/adapter.cpp - models served by their adapter session: the CLI path and the --serve line protocol.
#include "run.hpp"
#include "session_model.hpp"
#include "../cli/tokens.hpp"
#include "../serve/session_engine.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/model/gpu_check.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/options.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/protocol.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iterator>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

namespace basalt::program::generate {

namespace {

using Clock = std::chrono::steady_clock;
namespace cli = basalt::program::cli;

// The name of the engine's expert profile for a model (data/profiles/<key>.prof).
std::string profile_key(const basalt::core::Json& meta) {
    using T = basalt::core::Json::Type;
    const basalt::core::Json* kv = meta.get("gguf_kv");
    const basalt::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    // the counts under the architecture's own prefix, or under the one other prefix a converter wrote them with
    std::string prefix = arch->s;
    if (kv->get(prefix + ".block_count") == nullptr) {
        prefix.clear();
        for (const auto& [name, v] : kv->members) {
            const size_t at = name.size() > 12 ? name.size() - 12 : std::string::npos;
            if (at == std::string::npos || name.compare(at, 12, ".block_count") != 0) continue;
            if (!prefix.empty()) return {};
            prefix = name.substr(0, at);
        }
    }
    const basalt::core::Json* nl = kv->get(prefix + ".block_count");
    const basalt::core::Json* ne = kv->get(prefix + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    uint64_t n_layers = nl->u64();
    const basalt::core::Json* nn = kv->get(prefix + ".nextn_predict_layers");
    if (nn != nullptr && nn->type == T::Int && !nn->neg) {
        const uint64_t nextn = nn->u64();
        const basalt::core::Json* iv = kv->get(prefix + ".full_attention_interval");
        uint64_t interval = arch->s == "qwen4exp" ? 4 : 0;
        if (iv != nullptr && iv->type == T::Int && !iv->neg) interval = iv->u64();
        if (nextn > 0 && n_layers > nextn && (interval == 0 || (n_layers - nextn) % interval == 0))
            n_layers -= nextn;
    }
    return arch->s + "-" + std::to_string(n_layers) + "x" + std::to_string(ne->u64());
}

int fatal_start_error(const std::string& text) {
    basalt::log::error("basalt", "%s", text.c_str());
    return 1;
}

bool g_diag_serial_prompt = false;   // --diag-serial-prompt
std::FILE* g_diag_logits = nullptr;  // --diag-logits FILE: each decoded row's logits (the serial prompt and the last prompt token)
int64_t g_n_vocab = 0;

/// A picture's embedding block, placed before the prompt token at `at`.
struct AdapterImage {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

struct AdapterTimes {
    double prompt_ms = 0;
    int64_t prompt_tokens = 0;   ///< positions in the prompt: text tokens and picture rows
    int64_t reused = 0;          ///< leading positions the session already held
};

/// Runs the prompt (text and picture blocks, in order) through the session and decodes its last token, which must be
/// text. `next` is the token after the prompt; `pos` the next free position. The first `reuse` tokens (no pictures)
/// are already in the session. `report`: print `PP <position> <positions in the prompt> <ms> <tok/s>` as the prompt is
/// read, the reused positions counted as read and left out of the speed.
bool adapter_prompt(basalt::model::ModelSession& sess, const std::vector<int32_t>& toks,
                    const std::vector<AdapterImage>& images, int32_t& next, int64_t& pos, AdapterTimes& tm,
                    std::string& err, float* logits = nullptr, size_t reuse = 0, bool report = false,
                    const basalt::kernels::SamplerParams* sampling = nullptr) {
    if (toks.empty()) { err = "empty prompt"; return false; }
    const auto t0 = Clock::now();
    pos = (int64_t) reuse;
    int64_t total = (int64_t) toks.size();
    for (const AdapterImage& im : images) total += im.n_rows;
    // live progress inside a prefill chunk, as PL lines at most twice a second (from the layer ticks' thread)
    auto live_at = [&](int64_t at) {
        static std::atomic<double> last_ms{-1e9};
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const double prev = last_ms.load();
        if (ms - prev < 500.0 && ms >= prev) return;
        last_ms.store(ms);
        basalt::protocol::emit("PL %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                               ms > 0.0 ? 1000.0 * (double) (at - (int64_t) reuse) / ms : 0.0);
    };
    auto report_at = [&](int64_t at) {
        if (!report) return;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                    ms > 0.0 ? 1000.0 * (double) (at - (int64_t) reuse) / ms : 0.0);
        std::fflush(stdout);
    };
    size_t done = reuse;   // prompt tokens consumed
    const size_t n_pre = toks.size() - 1;
    basalt::model::Result r;
    for (size_t i = 0; r.ok() && i <= images.size(); ++i) {
        const size_t end = i < images.size() ? (size_t) images[i].at : n_pre;
        if (end > done) {
            basalt::model::PrefillRequest pr;
            pr.tokens = toks.data() + done;
            pr.n_tokens = (int) (end - done);
            pr.pos = pos;
            pr.rows_after = total - 1 - (pos + pr.n_tokens);
            if (g_diag_serial_prompt) {   // one token per step, through the decode path
                for (int t = 0; r.ok() && t < pr.n_tokens; ++t) {
                    int32_t row_next = -1;
                    basalt::model::DecodeRequest one;
                    one.tokens = pr.tokens + t;
                    one.n_tokens = 1;
                    one.pos = pos + t;
                    one.next_token = &row_next;
                    std::vector<float> row_logits;
                    if (g_diag_logits) {
                        row_logits.resize((size_t) g_n_vocab);
                        one.logits = row_logits.data();
                    }
                    r = sess.decode_window(one);
                    if (!r.ok()) break;
                    if (g_diag_logits) std::fwrite(row_logits.data(), sizeof(float), row_logits.size(), g_diag_logits);
                    std::printf("R %lld %d\n", (long long) (pos + t), row_next);
                }
                pos += pr.n_tokens;
                done = end;
                continue;
            }
            const int64_t base = pos;
            if (report) pr.progress = [&, base](int n) { report_at(base + n); };
            if (report) pr.live = [&, base](int n) { live_at(base + n); };
            const auto tp = Clock::now();
            r = sess.prefill_chunk(pr);
            basalt::log::info("basalt generate", "batched prefill %d tokens in %.0f ms", pr.n_tokens,
                         std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
            pos += pr.n_tokens;
            done = end;
            if (r.ok()) report_at(pos);
        }
        if (r.ok() && i < images.size()) {
            basalt::model::PrefillCallbacks callbacks;
            const int64_t base = pos;
            if (report) callbacks.progress = [&, base](int n) { report_at(base + n); };
            if (report) callbacks.live = [&, base](int n) { live_at(base + n); };
            const auto tp = Clock::now();
            r = sess.prefill_embeddings(images[i].rows.data(), images[i].n_rows, pos, images[i].grid, callbacks);
            basalt::log::info("basalt generate", "image prefill %d rows in %.0f ms", images[i].n_rows,
                         std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
            pos += images[i].n_rows;
            if (r.ok()) report_at(pos);
        }
    }
    if (r.ok()) {
        basalt::model::DecodeRequest dr;
        dr.tokens = toks.data() + n_pre;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        dr.sampling = sampling;   // the first token is draw 0
        std::vector<float> diag_row;
        if (g_diag_logits && logits == nullptr) {
            diag_row.resize((size_t) g_n_vocab);
            logits = diag_row.data();
        }
        dr.logits = logits;
        r = sess.decode_window(dr);
        if (r.ok() && g_diag_logits) std::fwrite(logits, sizeof(float), (size_t) g_n_vocab, g_diag_logits);
        ++pos;
    }
    tm.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    tm.prompt_tokens = pos;
    tm.reused = (int64_t) reuse;
    if (!r.ok()) err = r.message;
    return r.ok();
}

}  // namespace

// The CLI path of a session model: decode (greedy unless `sampling` says otherwise) of a pre-tokenized prompt, one `T <id>` line per token.
// Each --image's embedding block goes before the prompt token at its --image-at index.
int adapter_generate(basalt::model::ModelSession* sess, const std::vector<int64_t>& prompt, int64_t max_new,
                            const std::vector<int64_t>& stop_ids, const std::vector<std::string>& images,
                            const std::vector<int64_t>& image_at, const std::vector<int64_t>& oracle, bool teacher,
                     const basalt::kernels::SamplerParams& sampling) {
    if (prompt.empty()) {
        basalt::log::error("basalt generate", "empty prompt: supply --tokens or --tokens-file");
        return 2;
    }
    if (images.size() != image_at.size()) {
        basalt::log::error("basalt generate", "every --image needs an --image-at");
        return 2;
    }
    std::vector<int32_t> toks(prompt.begin(), prompt.end());
    // the pictures, encoded before the prompt runs
    std::vector<AdapterImage> blocks(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (image_at[i] < 0 || image_at[i] >= (int64_t) toks.size() || (i > 0 && image_at[i] < image_at[i - 1])) {
            basalt::log::error("basalt generate", "--image-at must rise and stay inside the prompt");
            return 2;
        }
        blocks[i].at = image_at[i];
        std::vector<uint8_t> bytes;
        if (std::FILE* fi = basalt::platform::open_file_utf8(images[i], "rb")) {
            uint8_t buf[16384];
            for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                bytes.insert(bytes.end(), buf, buf + got);
            std::fclose(fi);
        }
        const auto te = Clock::now();
        const basalt::model::Result er = bytes.empty()
            ? basalt::model::Result{basalt::model::Status::Error, "cannot read the image"}
            : sess->encode_image(bytes.data(), bytes.size(), blocks[i].rows, blocks[i].n_rows, blocks[i].grid);
        if (!er.ok()) {
            basalt::log::error("basalt generate", "%s: %s", images[i].c_str(), er.message.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "image %s -> %d rows in %.0f ms", images[i].c_str(), blocks[i].n_rows,
                     std::chrono::duration<double, std::milli>(Clock::now() - te).count());
    }
    if (!images.empty()) sess->images_done();
    int32_t next = -1;
    int64_t pos = 0;
    AdapterTimes tm;
    std::string err;
    const auto t0 = Clock::now();
    if (!adapter_prompt(*sess, toks, blocks, next, pos, tm, err, nullptr, 0, false, &sampling)) {
        basalt::log::error("basalt generate", "%s", err.c_str());
        return 1;
    }
    const auto t1 = Clock::now();
    // A window holds the last pick and the drafts after it, from the drafter or from the expected continuation.
    const int max_rows = sess->max_window();
    // --diag-logits: a file's row i is the distribution the pick at token i came from, and a session owes
    // DecodeRequest::logits the logits of one row - the window's last - so a drafted window would leave the file's later
    // slots unwritten and its earlier ones the wrong position. One row per window keeps every row of the dump real.
    const bool logits_only = g_diag_logits && max_rows > 1;
    if (logits_only) basalt::log::info("basalt generate", "--diag-logits: no drafting, one row per window");
    const int cap = logits_only ? 1 : max_rows;
    std::vector<int32_t> window((size_t) cap), rows((size_t) cap), drafts((size_t) cap);
    std::vector<float> conf((size_t) cap);
    std::vector<float> diag_rows;
    basalt::kernels::SamplerParams window_sp = sampling;
    int64_t made = 0, windows = 0, offered = 0, accepted = 0, differ = 0;
    std::vector<int64_t> offered_at((size_t) cap, 0), accepted_at((size_t) cap, 0);   // by draft position (1 = the first draft)
    double ms_draft = 0, ms_verify = 0;
    bool stop = false;
    const auto emit = [&](int32_t tok) {
        std::printf("T %d\n", tok);
        ++made;
        for (int64_t s : stop_ids) stop = stop || s == tok;
    };
    if (max_new > 0) {
        emit(next);
        std::fflush(stdout);
    }
    if (teacher && !oracle.empty()) next = (int32_t) oracle[0];
    while (!stop && made < max_new) {
        const auto w0 = Clock::now();
        int n_draft = 0;
        if (!oracle.empty()) {
            while (n_draft < cap - 1 && made + n_draft < (int64_t) oracle.size()) {
                drafts[(size_t) n_draft] = (int32_t) oracle[(size_t) (made + n_draft)];
                ++n_draft;
            }
        } else if (cap > 1) {
            basalt::model::Result dres = sess->draft_begin(next, pos, cap - 1);
            if (dres.ok()) dres = sess->draft_end(drafts.data(), conf.data(), cap - 1, n_draft, {});   // a fixed window verifies every draft
            if (dres.ok() && !basalt::core::diagnostics().draft_log.empty()) {   // --draft-log: the position, the anchor and the drafts of each window
                if (std::FILE* f = basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a")) {
                    std::fprintf(f, "D %lld %d", (long long) pos, next);
                    for (int i = 0; i < n_draft; ++i) std::fprintf(f, " %d/%.3f", drafts[(size_t) i], (double) conf[(size_t) i]);
                    std::fputc('\n', f);
                    std::fclose(f);
                }
            }
            if (!dres.ok() && dres.status != basalt::model::Status::NotImplemented) {
                basalt::log::error("basalt generate", "%s", dres.message.c_str());
                return 1;
            }
        }
        const int T = 1 + n_draft;
        window[0] = next;
        std::copy(drafts.begin(), drafts.begin() + n_draft, window.begin() + 1);
        const auto w1 = Clock::now();
        basalt::model::DecodeRequest dr;
        dr.tokens = window.data();
        dr.n_tokens = T;
        dr.pos = pos;
        dr.sampling = &window_sp;
        window_sp.counter = (uint64_t) made;   // row 0 draws token number `made`, so a seed gives one text at any window
        (T > 1 ? dr.row_tokens : dr.next_token) = rows.data();
        int tree_acc = -1;
        if (T > 1) dr.tree_accepted = &tree_acc;
        if (g_diag_logits && T == 1) {
            diag_rows.resize((size_t) g_n_vocab);
            dr.logits = diag_rows.data();
        }
        const basalt::model::Result r = sess->decode_window(dr);
        if (!r.ok()) {
            basalt::log::error("basalt generate", "%s", r.message.c_str());
            return 1;
        }
        const auto w2 = Clock::now();
        ms_draft += std::chrono::duration<double, std::milli>(w1 - w0).count();
        ms_verify += std::chrono::duration<double, std::milli>(w2 - w1).count();
        int a = 0;
        if (tree_acc >= 0) {
            a = tree_acc;
        } else {
            while (a < T - 1 && window[(size_t) a + 1] == rows[(size_t) a]) ++a;
        }
        ++windows;
        offered += T - 1;
        accepted += a;
        for (int k = 0; k < T - 1; ++k) {
            ++offered_at[(size_t) k];
            accepted_at[(size_t) k] += k < a;
        }
        if (g_diag_logits) {
            const int n_write = teacher ? T : a + 1;
            if (T > 1) {
                diag_rows.resize((size_t) n_write * (size_t) g_n_vocab);
                for (int i = 0; i < n_write; ++i) {
                    const basalt::model::Result cr = sess->copy_logits(i, diag_rows.data() + (size_t) i * (size_t) g_n_vocab);
                    if (!cr.ok()) {
                        basalt::log::error("basalt generate", "diag-logits: %s", cr.message.c_str());
                        return 1;
                    }
                }
            }
            std::fwrite(diag_rows.data(), sizeof(float), (size_t) n_write * (size_t) g_n_vocab, g_diag_logits);
        }
        if (teacher) {
            // the expected text goes on whatever the picks: every row runs, and each pick that differs is counted
            for (int i = 0; i < T && !stop && made < max_new; ++i) {
                const int64_t at = made;
                if (at < (int64_t) oracle.size() && oracle[(size_t) at] != rows[(size_t) i]) ++differ;
                emit(rows[(size_t) i]);
            }
            std::fflush(stdout);
            pos += T;
            if (made >= (int64_t) oracle.size()) break;
            next = (int32_t) oracle[(size_t) made - 1];
            continue;
        }
        for (int i = 0; i <= a && !stop && made < max_new; ++i) emit(rows[(size_t) i]);
        std::fflush(stdout);
        pos += a + 1;
        next = rows[(size_t) a];
    }
    const auto t2 = Clock::now();
    basalt::log::info("basalt generate", "prompt %.0f ms, %lld tokens in %.0f ms",
                 std::chrono::duration<double, std::milli>(t1 - t0).count(), (long long) made,
                 std::chrono::duration<double, std::milli>(t2 - t1).count());
    if (cap > 1) {
        std::string by;
        for (int k = 0; k + 1 < cap && offered_at[(size_t) k] > 0; ++k)
            by += (k ? " " : "") + std::to_string(accepted_at[(size_t) k]) + "/" + std::to_string(offered_at[(size_t) k]);
        basalt::log::info("basalt generate", "drafts accepted by position: %s", by.c_str());
    }
    if (cap > 1) {
        // Only a teacher run (--diag-teacher over a --spec-oracle) compares picks with an expected text: without it the
        // count would sit at 0 and read as a check that never ran.
        const std::string oracle_clause =
            !teacher ? std::string() : ", " + std::to_string(differ) + " picks differ from the oracle";
        basalt::log::info("basalt generate", "windows %lld of %.2f tokens: %lld of %lld drafts accepted%s; draft %.2f ms, verify %.2f ms per window",
                          (long long) windows, windows ? (double) (accepted + windows) / (double) windows : 0.0, (long long) accepted,
                          (long long) offered, oracle_clause.c_str(), windows ? ms_draft / (double) windows : 0.0, windows ? ms_verify / (double) windows : 0.0);
    }
    return 0;
}

bool load_request(const basalt::program::CommonOptions& o, const basalt::core::ModelFile& model_file,
                  const basalt::model::ModelAdapter& adapter, basalt::model::LoadRequest& lreq, std::string& err) {
    lreq.paths = o.native_shards;
    lreq.diag_dump = o.diag_dump;
    lreq.diag_tier_ram = o.diag_tier_ram;
    lreq.diag_tier_vram = o.diag_tier_vram;
    lreq.gpus = o.gpus;
    lreq.max_context = o.max_context;
    lreq.sessions = std::max(o.batch, 1);
    lreq.vision = o.vision;
    lreq.expert_profile = o.expert_profile;
    const std::string key = profile_key(model_file.meta());
    {   // what the engine ships for this pack must be there; --expert-profile stands in for the main one
        std::vector<std::string> need;
        for (const std::string& name : adapter.shipped_profiles(key)) {
            if (!(name == key + ".prof" && !o.expert_profile.empty())) need.push_back(name);
        }
        const std::string miss = basalt::core::missing_shipped_profile(basalt::platform::install_root() + "/data/profiles", need);
        if (!miss.empty()) {
            err = miss;
            return false;
        }
    }
    if (lreq.expert_profile.empty()) {   // the engine's own for this model, when it ships one
        const std::string prof = basalt::platform::install_root() + "/data/profiles/" + key + ".prof";
        uint64_t bytes = 0;
        if (!key.empty() && basalt::platform::file_size(prof, bytes) && bytes > 0) lreq.expert_profile = prof;
    }
    lreq.expert_cache = o.expert_cache;
    lreq.resident_budget = o.resident_budget;
    lreq.pool_workers = o.pool_workers;
    lreq.pool_affinity = o.pool_affinity;
    lreq.pool_affinity_given = o.pool_affinity_given;
    lreq.peer_reserve_mib = o.peer_reserve_mib;
    lreq.peer_reserve_given = o.peer_reserve_given;
    lreq.peer_reserves_mib = o.peer_reserves_mib;
    lreq.prompt_skip = !o.no_prompt_skip;
    lreq.vram_reserve_mib = o.vram_reserve_given ? o.vram_reserve_mib : 0;
    lreq.vram_reserve_given = o.vram_reserve_given;
    lreq.spec = o.spec;
    lreq.draft = o.spec >= 2 && o.spec_oracle.empty();
    lreq.drafter_device = o.drafter_device;
    lreq.profile_dir = basalt::platform::install_root() + "/data/profiles";
    lreq.draft_experts = o.draft_experts;
    lreq.diag_tier_frozen = o.diag_tier_frozen;
    lreq.kv = o.kv;
    lreq.ablate_file = o.ablate_file;
    lreq.ple_io = o.ple_io;
    lreq.rope = o.rope;
    lreq.route = o.route;
    lreq.kv_resident = o.kv_resident;
    lreq.kv_floor = o.kv_floor;
    lreq.diag_rows = o.diag_rows;
    return true;
}

std::string memory_plan_json(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& adapter) {
    basalt::core::ModelFile file;
    std::string err;
    if (!file.open(o.model, err, true) || !file.load_meta(err) || !file.register_gguf_view(err))
        return basalt::model::memory_null_json("--model: " + err);
    o.native_shards = {o.model};
    basalt::model::MemoryAsk ask;
    ask.o = &o;
    ask.file = &file;
    ask.kv = o.kv.empty() ? basalt::model::kv_default(adapter.kv_formats()) : o.kv;
    ask.context = o.max_context;
    ask.host_available = basalt::platform::available_memory();
    for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
        basalt::model::CardRoom r;
        r.device = c.device;
        r.visible = c.index;
        const basalt::core::OnDevice on(c.device);
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return basalt::model::memory_null_json(c.label + ": its free memory cannot be read");
        }
        r.free = free_b;
        r.total = total_b;
        basalt::model::reclaim(r, basalt::program::reclaim_of(o.plan_reclaim, c.index));
        ask.cards.push_back(r);
    }
    if (!load_request(o, file, adapter, ask.req, err)) return basalt::model::memory_null_json(err);
    return basalt::model::memory_json(adapter, std::move(ask));
}

int run_session_model(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& model_adapter) {
    const basalt::model::ModelAdapter* adapter = &model_adapter;
    basalt::core::ModelFile model_file;
    {
        std::string merr;
        if (!model_file.open(o.model, merr, true) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr))
            return fatal_start_error("--model: " + merr);
    }
    o.native_shards = {o.model};
    g_diag_serial_prompt = o.diag_serial_prompt;
    struct DiagLogitsGuard {
        ~DiagLogitsGuard() {
            if (g_diag_logits != nullptr) {
                std::fclose(g_diag_logits);
                g_diag_logits = nullptr;
            }
        }
    } diag_logits_guard;
    if (!o.diag_logits.empty()) {
        g_diag_logits = basalt::platform::open_file_utf8(o.diag_logits, "wb");
        if (g_diag_logits == nullptr) return fatal_start_error("cannot open --diag-logits " + o.diag_logits);
    }
    try {
        const basalt::GgufFile model_gguf(o.native_shards.front());
        std::string err = adapter->validate(model_gguf);
        if (!err.empty()) return fatal_start_error(err);
        const basalt::model::ModelDesc desc = adapter->describe(model_gguf);
        g_n_vocab = desc.n_vocab;
        basalt::model::Started started;
        const basalt::core::GpuLeftRunningExit left_running;
        basalt::model::LoadRequest lreq;
        if (std::string err; !load_request(o, model_file, *adapter, lreq, err)) return fatal_start_error(err);
        const basalt::model::Result r = adapter->start(lreq, started);
        if (!r.ok() || started.sessions.empty()) return fatal_start_error(r.message);
        if (o.gpus.cards.size() > 1) {   // the start line after the load: each card's part as the model reports it
            std::vector<std::string> parts;
            for (size_t c = 0; c < o.gpus.cards.size(); ++c) parts.push_back(started.model->gpu_report((int) c));
            const std::string line = basalt::model::gpu_parts_line(o.gpus, parts);
            if (!line.empty()) basalt::log::info("basalt", "%s", line.c_str());
        }
        std::vector<int64_t> stop;
        if (o.stop_eos) stop = o.eos_ids;
        if (started.model->context() != 0) o.max_context = started.model->context();
        if (o.batch > 0) o.batch = (int) started.sessions.size();   // a model may make fewer slots than asked (the memory left)
        if (o.serve) return basalt::program::serve::run_session(o, model_file, *adapter, started);
        if (o.diag_batch_check) {   // every session's windows alone from a fresh start against the same windows in company, bitwise
            if (o.tokens.empty()) return fatal_start_error("empty prompt: supply --tokens or --tokens-file");
            std::vector<basalt::model::ModelSession*> ss;
            for (auto& s : started.sessions) ss.push_back(s.get());
            const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
            basalt::model::BatchCheck bc;
            const basalt::model::Result r = basalt::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4),
                                                                       started.model->desc().n_vocab, bc);
            std::printf("%s", bc.report.c_str());
            if (!r.ok()) return fatal_start_error(r.message);
            std::printf("%s", bc.summary().c_str());
            if (bc.failed()) return 1;
            // a prompt read beside decode windows: neither changes the other's bits (a model whose grid chunks read between the
            // rounds, not beside them, has no such step)
            if (ss.size() < 3 || ss[0]->prefill_window_rows() <= 0 || ss[0]->prefill_beside_rows() > ss[0]->prefill_window_rows()) return 0;
            basalt::model::BatchCheck mc;
            const basalt::model::Result mr = basalt::model::check_mixed(ss.data(), (int) ss.size(), prompt, started.model->desc().n_vocab, mc);
            std::printf("%s", mc.report.c_str());
            if (!mr.ok()) return fatal_start_error(mr.message);
            std::printf("mixed-step check: %d windows compared, %d differ: %s\n", mc.compared, mc.differ, mc.differ ? "FAILED" : "PASSED");
            return mc.differ ? 1 : 0;
        }
        if (o.diag_gpu_same) return fatal_start_error("--diag-gpu-same: this model does not run a layer split with both stages on one GPU");
        if (o.diag_gpu_check) {   // the prompt and its greedy steps recorded, and compared with a reference run's trace
            if (o.tokens.empty()) return fatal_start_error("empty prompt: supply --tokens or --tokens-file");
            const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
            std::string err;
            basalt::model::GpuTrace ref;   // a comparing run feeds the reference's picks, so each step sees the reference's context
            if (!o.diag_gpu_ref.empty() && !basalt::model::read_gpu_trace(o.diag_gpu_ref, ref, err)) return fatal_start_error(err);
            basalt::model::GpuTrace trace;
            const basalt::model::Result r = basalt::model::record_gpu_trace(*started.sessions.front(), prompt, (int) std::max<int64_t>(o.max_new, 1),
                                                                            started.model->desc().n_vocab, trace,
                                                                            o.diag_gpu_ref.empty() ? nullptr : &ref.tokens);
            if (!r.ok()) return fatal_start_error(r.message);
            if (!o.diag_gpu_trace.empty() && !basalt::model::write_gpu_trace(o.diag_gpu_trace, trace, err)) return fatal_start_error(err);
            if (o.diag_gpu_ref.empty()) {
                std::printf("gpu check: %d steps recorded\n", trace.steps());
                return 0;
            }
            const basalt::model::GpuCompare c = basalt::model::compare_gpu_traces(ref, trace);
            std::printf("%s\n", basalt::model::gpu_compare_line(c).c_str());
            return c.same() ? 0 : 1;
        }
        std::vector<int64_t> oracle;
        if (const auto code = cli::load_spec_oracle(o.spec_oracle, oracle)) return *code;
        if (o.diag_teacher && oracle.empty()) return fatal_start_error("--diag-teacher needs --spec-oracle");
        basalt::kernels::SamplerParams sampler;   // --seed S samples with Philox; no seed, or temperature 0, is greedy
        sampler.greedy = o.greedy || o.temperature <= 0.0f;
        sampler.seed = o.seed;
        sampler.top_k = o.top_k;
        sampler.top_p = o.top_p;
        sampler.temperature = sampler.greedy ? 0.0f : o.temperature;
        sampler.draw_drafts = false;   // the reply follows the seed at any window (sampler.hpp)
        if (sampler.greedy) basalt::log::info("basalt generate", "sampling greedy");
        else basalt::log::info("basalt generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu", (double) sampler.temperature, sampler.top_k, (double) sampler.top_p, (unsigned long long) sampler.seed);
        return adapter_generate(started.sessions.front().get(), o.tokens, o.max_new, stop, o.images, o.image_at, oracle, o.diag_teacher, sampler);
    } catch (const std::exception& e) {
        return fatal_start_error(e.what());
    }
}

}  // namespace basalt::program::generate
