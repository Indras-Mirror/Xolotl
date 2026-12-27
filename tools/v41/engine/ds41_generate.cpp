// tools/v41/engine/ds41_generate.cpp - the Strata DeepSeek-V4.1-Flash engine end to end: Ds41Dense (attention,
// Engram, router, shared expert; CUDA or CPU ggml backend) + Ds41MoeTier (routed experts with per-expert formats:
// VRAM cache, pinned RAM arena, file tier, CPU pool, PCIe share) + sampling.  Token ids in, token ids out (text is
// the server's job: tools/v41/serve/serve_ds41.py).
//
//   ds41_generate -m V41-GSQ.gguf (--ids 1,2,3 | --ids-file f.i32) [-n 64] [--backend cuda|cpu] [--experts gpu|cpu]
//                 [--engram DIR:DIR:DIR] [--engram-hot hot.bin] [--slots auto|N] [--vram-margin GiB] [--arena-gib 60] [--rank r.bin]
//                 [--vram-lru] [--arena-adapt] [--arena-skip-resident] [--remote-device N [--remote-gib G]] [--pcie 0.25] [--tier-batch-pcie 1.0] [--prefill-chunk N] [--prompt-batch B] [--chunk-mmq] [--ctx N]
//                 [--temp 0] [--seed 1] [--stop id,id] [--ppl] [--no-actquant] [--o-fp8] [--kv-fp4] [--serve] [--quiet]
//                 [--enc-skip|--no-enc-skip] [--enc-replay N] [--dump-last F]
// --enc-skip (layer-major batches only; DEFAULT for one-shot runs, --no-enc-skip = full path): prompt tokens before the last --enc-replay (default 2560 = 128 * 20) stop
// after layer 20's persistent-KV writes; only the last 2560 tokens run layers 21-39.  Same last-token logits / decode.
//
// --serve speaks Strata's engine line protocol (~/AI/Strata/serve/server.py StrataEngine, as glm_generate):
//   in:  GEN <max_new> [temperature=.. top_p=.. top_k=.. min_p=.. seed=..] <ids csv> | STOP | QUIT
//        GENI <max_new> [k=v ..] <image embeddings file> <ids csv>   (GEN with vision; see --image-token)
//        CHECKPOINT_PAUSE -> CHECKPOINT_PAUSED (idle CUDA graph clock, before driver checkpoint)
//        CHECKPOINT_RESUME -> CHECKPOINT_RESUMED paused_us=N graph_execs=N (after restore/unlock)
//   out: READY <ctx> stop, RESUME <reused>, PP <read> <total> <ms> <tok/s>, T <id>, DONE ..., ERR <text>
// --batch-slots N (or Strata's --batch N, which serve/server.py passes for "parallel": N): N conversations decode
// together, one row each per batch window (Strata's slot protocol, serve/server.py generate_batched; INFO batch_slots=N):
//   in:  BGEN <slot> <max_new> [k=v ..] <ids csv> | BGENI <slot> <max_new> [k=v ..] <file> <ids csv> | BSTOP <slot> |
//        BYIELD <slot>
//   out: BGEN reads the prompt into <slot> as a GEN 1 (RESUME / PP / T / DONE on the control lines), then
//        BADM <slot> <1 = it decodes on in the slot | 0 = done>; the slot's tokens are BT <slot> <id> lines and its end
//        BDONE <slot> <produced> <stop|length|cancel|nonfinite> <ms>.  BSTOP ends a slot before its next window;
//        BYIELD <slot> stops a long prompt read at its next layer-major batch: the part read stays in <slot>,
//        YIELDED <slot> <tokens> + DONE .. cancel (+ BADM <slot> 0), and the read goes on from there when it is sent again.
// A window takes every decoding slot of one routing class (the decode biases are global: -exact and -fast requests never
// share a window) plus up to 16 - that rows of a short prompt being read (<= STRATA_BATCH_MIX_MAX new tokens); a longer
// prompt, or one with images, is read alone between windows (layer-major) and the slots wait.  With one slot left a window
// is the old single-sequence step.  GEN (alone: the server sends it when no slot is busy) runs as before, DSpark included,
// in the idle slot that holds the longest start of its prompt.  A slot's conversation stays in it after BDONE (and goes to
// the conversation pool then); the next BGEN / GEN picks the slot (swap_slots) or the pool record that holds the most.
// Conversation reuse: a request that extends what the state has seen continues; one that shares the last prompt
// restores the snapshot taken at its end (Ds41Dense::snapshot: every other cache is position-indexed); the same prompt
// again (regenerate) restores it and samples from the saved last-row logits without a prefill.  VRAM: a multi-token
// prompt runs with the expert cache closed (its buffers need that VRAM) and the decode after it re-seeds the cache from
// the measured free memory (~0.6 s), as a one-shot run; the decode biases (--route-bias / --route-bias-file) apply only
// while decoding.
//
// Load the real model only through tools/ds4/memguard.sh (RAM cap + the shared GPU lock).
#include "ds41_conversation.hpp"
#include "ds41_cuda_policy.hpp"
#include "ds41_attn_dispatch.hpp"
#include "ds41_dense.hpp"
#include "ds41_exec.hpp"
#include "ds41_moe.hpp"
#include "ds41_conv_reuse.hpp"
#include "ds41_persistent_state.hpp"
#include "ds41_session_file.hpp"
#include "ds41_batch_slots.hpp"
#include "ds41_batch.hpp"
#include "../../../src/qwen35/q36_grammar.hpp"
#include "ds41_sampling.hpp"
#include "ds41_pipeline.hpp"
#if defined(DS41_HAVE_DSPARK)
#include "ds41_dspark.hpp"
#include "ds41_dfly2.hpp"
#include "ds41_window_policy.hpp"
#endif

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "strata/kernels/cpu/pool.hpp"

#ifdef STRATA_ENABLE_CUDA
#include <cuda_runtime.h>
#include "ggml-cuda.h"
#include "strata/platform/memory.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata;
using namespace strata::v41;

namespace {

struct Args {
    std::string model, ids_csv, ids_file, rank, dump_logits, dump_last;
    std::string pool_cores, host_core;
    std::vector<int> pool_cpu_ids;
    bool help = false;
    std::string build_mirror;      // --build-mirror F [--mirror-gib N]: write the blob mirror (coldest experts by --rank) and exit
    std::string build_shadow;      // --build-shadow F: write an expert sidecar (STRATA_SHADOW) and exit - STRATA_SHADOW_FROM=<gate/up type ids,> (default 39,11 = MXFP4, Q3_K), STRATA_SHADOW_TYPE=<ggml type id> (default 10 = Q2_K; 42 = Q2_0), STRATA_SHADOW_THREADS (default 16)
    double mirror_gib = 85.0;
    std::string prune;            // --prune F: "layer expert" lines (coldest first - v41_prune_list.py), soft or hard pruned
    float prune_penalty = 0.0f;   // --prune-penalty X: selection bias -X on the listed experts (0 = masked out of routing)
    float route_bias_file = 0.6f;    // --route-bias-file X: selection penalty -X on file-tier experts (neither VRAM nor RAM arena);
                                     // DEFAULT 0.6 (Mal: max decode w/o too much loss): 21.1 vs 15.1 tok/s, code ppl 2.67->2.87, agentic 6.88->6.39
                                     // (Keisawaakira's fork defaults it to 0 = exact; Xolotl keeps 0.6 - the load line says which applies)
    int   bias_prompt = 0;          // --bias-prompt N: quality proxy - apply route bias during the prompt, treating the first N
                                    // ranked experts as VRAM-resident (what the deferred seed will cache)
    float route_bias_remote = 0.0f;  // --route-bias-remote X: selection bonus +X on the experts the remote card (--remote-device)
                                     // holds - computed there beside the main card, off the decode's critical path (0 = as before)
    float route_bias = 1.0f;      // --route-bias X: selection bonus +X on the experts resident in VRAM at the seed (DEFAULT 1.0, Mal 2026-10-11:
                                  // ~4x decode; 4096-tok ppl code 2.38 -> 2.67, agentic 15.1 -> 6.9; --route-bias 0 = exact routing).
                                  // Keisawaakira's fork defaults both to 0; Xolotl keeps 1.0 / 0.6 and the load line now names them.
    bool route_bias_given = false;   // a --route-bias* flag was given (the load line says where the routing came from)
    std::vector<std::string> engram;
    std::string engram_hot;
    int n_predict = 64;
    std::string backend = "cuda", experts = "gpu";
    int64_t slots = 0;            // 0 = auto (free VRAM after the dense half, minus --vram-margin)
    // defaults = the measured best decode config on the 4090 (2026-10-11): --pcie 0.75 --pf-b 1.43 --vram-lru
    double vram_margin_gib = 1.0, pcie = 0.75, arena_gib = 60.0, pf_b = 1.43;
    double tier_batch_pcie = -1.0;   // < 0 = STRATA_TIER_BATCH_PCIE / 1.0
    int remote_device = -1;          // --remote-device N: a second card holds the experts ranked after the VRAM head and computes them
    double remote_gib = 0.0, remote_reserve_gib = 1.5;   // --remote-gib G (0 = its free memory less --remote-reserve-gib)
    bool arena_skip_resident = false;   // --arena-skip-resident: the VRAM head stays out of the RAM arena
    int threads = 0, prefill_chunk = 0, prompt_batch = 8192;   // prompt_batch: layer-major batch B (0 = the chunk path)
    int64_t ctx = 0;
    float temp = 0.0f;
    uint64_t seed = 1;
    std::vector<int> stop;
    bool ppl = false, serve = false, quiet = false, vram_lru = true, arena_adapt = false, chunk_mmq = true;
    bool act_quant = true, chunk_prefetch = true, kv_fp4 = false;
    std::vector<std::pair<std::string, float>> loras;   // --lora FILE [--lora-scale S] / --lora-scaled FILE S (repeatable)
    float lora_scale = 1.0f;      // --lora-scale S: the scale of every --lora given without one (xolotl-dense's flag)
    std::string loop_adapter;     // --loop-adapter FILE (tools/v41/loop/dsv41_loop_to_gguf.py): the looped core (opt-in)
    int   loop_passes = 2;        // --loop-passes T (1 = Gear 1: anchor-only single pass, the core once with its LoRA)
    float loop_cd_omega = 0.0f;   // --loop-cd-omega W: LoopCD-Hidden before the coda (0 = off)
    int  kv_type = -1;            // --kv-q8 / --kv-type N: the compressed KV + indexer keys' ggml type (-1 = BF16 with act_quant, else F32)
    int  enc_skip = -1;           // -1 = default (on for one-shot layer-major runs), 1 = --enc-skip, 0 = --no-enc-skip; only run the tokens before the replay window through layers 21-39
    int  enc_replay = 2560;       // --enc-replay N: the replay window (window_size * (n_layer - cand_layer) = 128*20)
    float skip_miss = 0.0f, skip_file = 0.0f;
    double chunk_prefetch_gib = 0.0;
    int image_token = 129264;     // --image-token N: the model's <|image|> id (each image is one run of it in the prompt)
    bool vision = false;
    std::string ablate;           // --ablate FILE: 2 x n_embd float32 (r, then v) - x - r (v.x) / (v.r) on every residual write
                                  // (Ds41DenseConfig::ablate_r; local rb26, Orca's abliteration without its weights)
    float ablate_scale = 1.0f;    // --ablate-scale S: x - S r (v.x) / (v.r) (2 with v = r: a reflection, Atomic's edit; local rb32)
    std::string ablate_sites;     // --ablate-sites LIST: embd,engram,attn,shexp,routed (or all) - the writes that take it
    // --serve's conversation pool: --conversation-cache-mib N (default 8192; 0 = the single park of STRATA_SERVE_PARK)
    // of host memory for conversations saved at their turn boundary, at most --conversation-cache-slots of them
    int conv_mib = 8192, conv_slots = 64;
    // --batch-slots N | auto (--batch N: the server's "parallel": N): conversation states held at once for the batch
    // windows (ds41_batch.hpp; the protocol in the serve loop); 1 = the single-sequence engine as before, 0 = auto
    // (Ds41DenseConfig::n_slots)
    int batch_slots = 1;
    std::string layer_split;
    std::string split_device;
    std::string stage_devices;   ///< alias for --split-device (V100 stage ordinals only)
    std::string head_device;     ///< CUDA ordinal for output head + DSpark (--head-device / STRATA_HEAD_DEVICE)
    std::string stage_pcie;      ///< optional per-stage pcie_frac list (comma-separated)
    bool split_skip_if_fits = false;
    int64_t conversation_cache_min_tokens = 0;
    int64_t conversation_cache_min_free_mib = 2560;
    int prompt_cache = 1;
    int prompt_cache_every = 0;
    std::string prompt_cache_root;
};

std::vector<int> parse_csv(const std::string & s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}

// The image-embedding file of a GENI line: one or more strata-vision records (int32 'SVE1', n, nx, ny, n_embd, then
// n * n_embd float32) in prompt order (serve/server.py combined_embeddings_path; generate.cpp reads the same).

// --loop-adapter: the layer order of one pass.  Without a loop adapter, 0 .. n_layer-1.  With one: the prelude,
// loop_anchor, the core T times (loop_next before every pass after the first), loop_coda, then the coda and the rest.
// The tier is told where the core loops back (set_next_layer), so its next-layer prestage arms the layer that really
// runs next and every pass of a core layer gets the same expert kernels (the bits of the first pass).
template <class F>
static bool ds41_layer_walk(Ds41Dense & d, Ds41MoeTier & t, int n_layer, F layer, std::string & ferr) {
    if (!d.loop_on()) {
        for (int l = 0; l < n_layer; ++l) if (!layer(l)) return false;
        return true;
    }
    const int lo = d.loop_core_lo(), hi = d.loop_core_hi(), T = d.loop_passes();
    for (int l = 0; l < lo; ++l) if (!layer(l)) return false;
    if (!d.loop_anchor()) { ferr = d.last_error(); return false; }
    for (int p = 0; p < T; ++p) {
        if (p > 0 && !d.loop_next(p)) { ferr = d.last_error(); return false; }
        if (p + 1 < T) t.set_next_layer(hi - 1, lo);
        else t.set_next_layer(-1, -1);
        for (int l = lo; l < hi; ++l) if (!layer(l)) { t.set_next_layer(-1, -1); return false; }
    }
    if (!d.loop_coda()) { ferr = d.last_error(); return false; }
    for (int l = hi; l < n_layer; ++l) if (!layer(l)) return false;
    return true;
}

static bool read_sve1(const std::string & path, std::vector<std::vector<float>> & rows, std::vector<int64_t> & counts,
                      int64_t n_embd, int64_t max_rows, std::string & err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open the embeddings file"; return false; }
    int32_t hdr[5];
    int64_t total = 0;
    for (;;) {
        f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        if (f.gcount() == 0 && f.eof()) break;
        if (f.gcount() != sizeof(hdr)) { err = "short embeddings header"; return false; }
        if (hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || hdr[4] != (int32_t) n_embd
            || (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[1] > max_rows - total) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
            return false;
        }
        const int64_t n = hdr[1];
        total += n;
        std::vector<float> r((size_t) (n * n_embd));
        if (f.read(reinterpret_cast<char *>(r.data()), (std::streamsize) (r.size() * 4)).gcount()
                != (std::streamsize) (r.size() * 4)) { err = "short embeddings file"; return false; }
        rows.push_back(std::move(r));
        counts.push_back(n);
    }
    if (rows.empty()) { err = "the embeddings file has no records"; return false; }
    return true;
}

// Map records onto image-token runs, using the row counts to split adjacent images within the same run.
static bool map_vision(const std::vector<int> & ids, int image_token, const std::vector<std::vector<float>> & rows,
                       const std::vector<int64_t> & counts, std::vector<float> & vis_rows,
                       std::vector<int64_t> & vis_pos, std::string & err) {
    size_t k = 0;
    for (size_t i = 0; i < ids.size(); ) {
        if (ids[i] != image_token) { ++i; continue; }
        size_t j = i;
        while (j < ids.size() && ids[j] == image_token) ++j;
        const int64_t run = (int64_t) (j - i);
        if (k >= rows.size()) { err = "the prompt has more images than the embeddings file"; return false; }
        int64_t matched = 0;
        while (matched < run && k < rows.size()) {
            if (counts[k] > run - matched) { err = "an image span does not match its embeddings"; return false; }
            matched += counts[k];
            vis_rows.insert(vis_rows.end(), rows[k].begin(), rows[k].end());
            ++k;
        }
        if (matched != run) { err = "an image span is missing embeddings"; return false; }
        for (size_t t = i; t < j; ++t) vis_pos.push_back((int64_t) t);
        i = j;
    }
    if (k != rows.size()) { err = "the embeddings file has more images than the prompt"; return false; }
    return true;
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (k == "--help" || k == "-h") a.help = true;
        else if (k == "-m" || k == "--model") a.model = next();
        else if (k == "--ids") a.ids_csv = next();
        else if (k == "--ids-file") a.ids_file = next();
        else if (k == "-n" || k == "--n-predict") a.n_predict = std::atoi(next().c_str());
        else if (k == "--backend") a.backend = next();
        else if (k == "--experts") a.experts = next();
        else if (k == "--engram-hot") a.engram_hot = next();
#ifdef _WIN32
        // the Windows path-list separator: a drive letter's ':' must not split "D:\a;E:\b"
        else if (k == "--engram") { std::stringstream ss(next()); std::string d; while (std::getline(ss, d, ';')) a.engram.push_back(d); }
#else
        else if (k == "--engram") { std::stringstream ss(next()); std::string d; while (std::getline(ss, d, ':')) a.engram.push_back(d); }
#endif
        else if (k == "--slots") { const std::string v = next(); a.slots = v == "auto" ? 0 : std::atoll(v.c_str()); }
        else if (k == "--vram-margin") a.vram_margin_gib = std::atof(next().c_str());
        else if (k == "--arena-gib") a.arena_gib = std::atof(next().c_str());
        else if (k == "--rank") a.rank = next();
        else if (k == "--build-mirror") a.build_mirror = next();
        else if (k == "--build-shadow") a.build_shadow = next();
        else if (k == "--check-mirror") { a.build_mirror = next(); a.mirror_gib = -1; }
        else if (k == "--mirror-gib") a.mirror_gib = std::atof(next().c_str());
        else if (k == "--vram-lru") a.vram_lru = true;
        else if (k == "--no-vram-lru") a.vram_lru = false;
        else if (k == "--arena-adapt") a.arena_adapt = true;
        else if (k == "--arena-skip-resident") a.arena_skip_resident = true;
        else if (k == "--remote-device") a.remote_device = std::atoi(next().c_str());
        else if (k == "--remote-gib") a.remote_gib = std::atof(next().c_str());
        else if (k == "--remote-reserve-gib") a.remote_reserve_gib = std::atof(next().c_str());
        else if (k == "--pcie") a.pcie = std::atof(next().c_str());
        else if (k == "--tier-batch-pcie") a.tier_batch_pcie = std::atof(next().c_str());
        else if (k == "--pf-b") a.pf_b = std::atof(next().c_str());
        else if (k == "--prefill-chunk") a.prefill_chunk = std::atoi(next().c_str());
        else if (k == "--prompt-batch") a.prompt_batch = std::atoi(next().c_str());
        else if (k == "--loop-adapter") a.loop_adapter = next();
        else if (k == "--lora") a.loras.push_back({next(), -1.0f});   // -1: --lora-scale (default 1) after parsing
        else if (k == "--lora-scaled") { std::string f = next(); a.loras.push_back({f, (float) std::atof(next().c_str())}); }
        else if (k == "--lora-scale") a.lora_scale = (float) std::atof(next().c_str());
        else if (k == "--loop-passes") a.loop_passes = std::atoi(next().c_str());
        else if (k == "--loop-cd-omega") a.loop_cd_omega = (float) std::atof(next().c_str());
        // prompt experts on MMQ (int8 tensor cores; PTQ1_0 through its lossless Q2_0 transcode) - DEFAULT since
        // 2026-10-12: 8K prompt 219-220 -> 244-248 tok/s, 4096 code ppl 2.3799 -> 2.3790, KL 7.6e-3, deterministic
        // (8K --dump-last md5 ee31507a0e88; the MMVQ path's was 4d229102872a).  --no-chunk-mmq = the MMVQ kernels.
        else if (k == "--chunk-mmq") a.chunk_mmq = true;
        else if (k == "--no-chunk-mmq") a.chunk_mmq = false;
        else if (k == "--no-chunk-prefetch") a.chunk_prefetch = false;
        else if (k == "--chunk-prefetch") a.chunk_prefetch_gib = std::atof(next().c_str());
        else if (k == "--skip-miss") a.skip_miss = (float) std::atof(next().c_str());
        else if (k == "--skip-file") a.skip_file = (float) std::atof(next().c_str());
        else if (k == "--threads") a.threads = std::atoi(next().c_str());
        else if (k == "--pool-cores") {
            a.pool_cores = next();
            if (a.pool_cores.empty()) { std::fprintf(stderr, "--pool-cores requires a value\n"); return false; }
        }
        else if (k == "--host-core") {
            a.host_core = next();
            if (a.host_core.empty()) { std::fprintf(stderr, "--host-core requires a value\n"); return false; }
        }
        else if (k == "--ctx") a.ctx = std::atoll(next().c_str());
        else if (k == "--temp") a.temp = (float) std::atof(next().c_str());
        else if (k == "--seed") a.seed = (uint64_t) std::atoll(next().c_str());
        else if (k == "--stop") a.stop = parse_csv(next());
        else if (k == "--ppl") a.ppl = true;
        else if (k == "--no-actquant") a.act_quant = false;
        else if (k == "--o-fp8") ds41_sys::setenv("STRATA_O_FP8", "1", 1);   // model.py 1214 o rounding (dense + DSpark); = the GGUF key
        else if (k == "--kv-fp4") a.kv_fp4 = true;
        // 8-bit cache: the same compressed-KV / indexer-key tensors as Q8_0 instead of the default BF16 (act_quant).
        // ggml's flash-attn takes Q8_0 K/V (its kv-type list), set_rows quantizes on the way in and the ring's
        // ggml_cast dequantizes on the way out, so this halves the state's bytes at 8 bits a weight - the 4-bit
        // grids (--kv-fp4) are the aggressive ones and need the packers of tools/v41/ggml/kv-fp4.patch.
        else if (k == "--kv-q8") a.kv_type = (int) GGML_TYPE_Q8_0;
        else if (k == "--kv-type") a.kv_type = std::atoi(next().c_str());
        else if (k == "--serve") a.serve = true;
        else if (k == "--prune") a.prune = next();
        else if (k == "--prune-penalty") a.prune_penalty = (float) std::atof(next().c_str());
        else if (k == "--route-bias") { a.route_bias = (float) std::atof(next().c_str()); a.route_bias_given = true; }
        else if (k == "--bias-prompt") a.bias_prompt = std::atoi(next().c_str());
        else if (k == "--route-bias-file") { a.route_bias_file = (float) std::atof(next().c_str()); a.route_bias_given = true; }
        else if (k == "--route-bias-remote") { a.route_bias_remote = (float) std::atof(next().c_str()); a.route_bias_given = true; }
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--dump-logits") a.dump_logits = next();
        else if (k == "--dump-last") a.dump_last = next();
        else if (k == "--enc-skip") a.enc_skip = 1;
        else if (k == "--no-enc-skip") a.enc_skip = 0;
        else if (k == "--enc-replay") a.enc_replay = std::atoi(next().c_str());
        else if (k == "--image-token") a.image_token = std::atoi(next().c_str());
        else if (k == "--vision") a.vision = true;
        else if (k == "--ablate") a.ablate = next();
        else if (k == "--ablate-scale") a.ablate_scale = (float) std::atof(next().c_str());
        else if (k == "--ablate-sites") a.ablate_sites = next();
        else if (k == "--conversation-cache-mib") a.conv_mib = std::max(0, std::atoi(next().c_str()));
        else if (k == "--conversation-cache-slots") a.conv_slots = std::max(1, std::atoi(next().c_str()));
        else if (k == "--batch-slots" || k == "--batch") { const std::string v = next(); a.batch_slots = v == "auto" ? 0 : std::max(1, std::atoi(v.c_str())); }
        // Strata serve / router config compatibility (the ones ds41_generate does not implement; the HTTP server and
        // generate.cpp implement them for Qwen).  Accept the flags so the same JSON drops in without edits.
        else if (k == "--conversation-cache-min-tokens") a.conversation_cache_min_tokens = std::atoll(next().c_str());
        else if (k == "--conversation-cache-min-free-mib") a.conversation_cache_min_free_mib = std::atoll(next().c_str());
        else if (k == "--prompt-cache") a.prompt_cache = std::atoi(next().c_str());
        else if (k == "--prompt-cache-every") a.prompt_cache_every = std::atoi(next().c_str());
        else if (k == "--prompt-cache-root") a.prompt_cache_root = next();
        else if (k == "--layer-split") a.layer_split = next();
        else if (k == "--split-device") a.split_device = next();
        else if (k == "--stage-devices") a.stage_devices = next();
        else if (k == "--head-device") a.head_device = next();
        else if (k == "--stage-pcie") a.stage_pcie = next();
        else if (k == "--split-skip-if-fits") a.split_skip_if_fits = true;
        else if (k == "--peer-device") {
            // accepted so a config shared with the strata binary still starts, but this engine has no peer tier:
            // its second-card expert tier is --remote-device (#98: --peer-device 1 left the V100 at 0 MiB, silently)
            const std::string v = next();
            std::fprintf(stderr, "[ds41] --peer-device %s is ignored by the DeepSeek-V4.1 engine: use --remote-device %s to "
                         "hold and compute experts on that card, or --layer-split to split the layers\n", v.c_str(), v.c_str());
        }
        else if (k == "--pool-workers" || k == "--max-context" || k == "--kv-resident" ||
                 k == "--spec" || k == "--spec-min-p" || k == "--batch-mtp" ||
                 k == "--vram-reserve-mib" || k == "--vram-elastic" || k == "--vram-segment-mib" ||
                 k == "--expert-profile" ||
                 k == "--expert-profile-save" || k == "--expert-profile-save-every" || k == "--calibrate")
            (void) next();
        else if (k == "--prompt-cache-tail" || k == "--no-vision") { /* flag only (--no-vision: vision is off unless --vision) */ }
        else if (k == "--pcie-frac") a.pcie = std::atof(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); return false; }
    }
    if (a.help) return true;
    if (a.pool_cores.empty())
        if (const char * e = std::getenv("STRATA_POOL_CORES")) a.pool_cores = e;
    if (!a.pool_cores.empty()) {
        std::string err;
        if (!kernels::cpu::parse_pool_cores(a.pool_cores, a.pool_cpu_ids, err)) {
            std::fprintf(stderr, "ds41_generate: --pool-cores: %s\n", err.c_str());
            return false;
        }
    }
    if (a.host_core.empty())
        if (const char * e = std::getenv("STRATA_HOST_CORE")) a.host_core = e;
    if (!a.host_core.empty() && a.host_core != "first" && a.host_core != "last" && a.host_core != "sibling") {
        std::fprintf(stderr, "ds41_generate: --host-core expects first, last or sibling\n");
        return false;
    }
    return !a.model.empty() && (a.serve || !a.ids_csv.empty() || !a.ids_file.empty() || !a.build_mirror.empty() || !a.build_shadow.empty());
}

void usage(std::FILE * out) {
    std::fprintf(out,
        "usage: ds41_generate -m MODEL (--serve | --ids IDS | --ids-file FILE) [options]\n"
        "  --threads N          CPU expert workers (0 selects the pool default)\n"
        "  --pool-cores LIST    Explicit worker CPUs, e.g. 2,4,6 or 2-14:2 (STRATA_POOL_CORES)\n"
        "                       Without --threads, the usable list determines the worker count\n"
        "  --host-core WHERE    Pin the executor after startup: first, last or sibling\n"
        "                       STRATA_HOST_CORE sets it too; unset leaves the executor unpinned\n"
        "  --lora FILE          llama.cpp LoRA adapter GGUF on the dense projections (repeatable; --lora-scale S)\n"
        "  --lora-scaled FILE S The same with its own scale (adapters on one projection are summed)\n"
        "  --help, -h           Show this help without loading a model\n"
        "Other model and inference options are documented in tools/v41/engine/ds41_generate.cpp.\n");
}

struct NativeHostAffinity {
    kernels::cpu::ThreadAffinity previous;
    ~NativeHostAffinity() { kernels::cpu::restore_thread_affinity(previous); }
    void pin(const std::string & selection) {
        if (selection.empty()) return;
        const int core = kernels::cpu::planned_host_core();
        if (core < 0) { std::fprintf(stderr, "ds41_generate: no host CPU available for --host-core\n"); return; }
        previous = kernels::cpu::pin_current_thread(core);
        if (previous.valid)
            std::fprintf(stderr, "ds41_generate: executor pinned to CPU %d (--host-core %s)\n", core, selection.c_str());
    }
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// temperature + top-k / min-p / top-p over the top candidates (top_k 0 = the 256 best); temp 0 = argmax
double log_softmax_at(const float * lg, int nv, int tok) {
    const float mx = *std::max_element(lg, lg + nv);
    double z = 0;
    for (int i = 0; i < nv; ++i) z += std::exp((double) lg[i] - mx);
    return (double) lg[tok] - mx - std::log(z);
}

// STRATA_IMATRIX_OUT accumulator (see the tap in pass_m).  File scope because the serve loop leaves through std::_Exit
// (static destructors never run): save() is called explicitly before it.
struct ImatAcc {
    std::string path; int nl = 0, ne = 0, nd = 0; bool init = false, off = false;
    std::vector<std::vector<float>> s; std::vector<double> c;
    bool on() {
        if (off) return false;
        if (!init) {
            const char * e = std::getenv("STRATA_IMATRIX_OUT");
            if (!e || !*e) { off = true; return false; }
            path = e;
        }
        return true;
    }
    template <class Geom> void add(int64_t l, int m, int top_k, int64_t n_embd, const float * fn, const int * ids, const Geom & TG) {
        if (!init) {
            nl = (int) TG.n_layers; ne = (int) TG.n_experts; nd = (int) n_embd;
            s.resize((size_t) nl * ne); c.assign((size_t) nl * ne, 0.0); init = true;
            std::fprintf(stderr, "imatrix: collecting per-expert input x^2 -> %s (written at exit)\n", path.c_str());
        }
        for (int t = 0; t < m; ++t) {
            const float * x = fn + (size_t) t * n_embd;
            for (int k = 0; k < top_k; ++k) {
                const int e = ids[(size_t) t * top_k + k];
                if (l < 0 || l >= nl || e < 0 || e >= ne) continue;
                auto & sv = s[(size_t) l * ne + e];
                if (sv.empty()) sv.assign((size_t) nd, 0.0f);
                for (int64_t q = 0; q < nd; ++q) sv[(size_t) q] += x[q] * x[q];
                c[(size_t) l * ne + e] += 1.0;
            }
        }
    }
    void save() {
        if (!init || path.empty()) return;
        std::FILE * f = std::fopen((path + ".tmp").c_str(), "wb");
        if (!f) { std::fprintf(stderr, "imatrix: cannot write %s.tmp\n", path.c_str()); return; }
        std::fwrite("X41IMAT1", 1, 8, f);
        const int32_t h[3] = { nl, ne, nd };
        std::fwrite(h, 4, 3, f);
        long n = 0;
        for (int i = 0; i < nl * ne; ++i) {
            if (c[(size_t) i] <= 0) continue;
            const int32_t le[2] = { i / ne, i % ne };
            std::fwrite(le, 4, 2, f);
            std::fwrite(&c[(size_t) i], 8, 1, f);
            std::fwrite(s[(size_t) i].data(), 4, (size_t) nd, f);
            ++n;
        }
        const bool ok = std::fclose(f) == 0 && std::rename((path + ".tmp").c_str(), path.c_str()) == 0;
        std::fprintf(stderr, "imatrix: %ld experts %s %s\n", n, ok ? "written to" : "FAILED to write", path.c_str());
        init = false;   // once
    }
};
ImatAcc g_imat;

// Xolotl names for the engine's switches: every XOLOTL_<X> in the environment is copied onto STRATA_<X> before anything
// reads it (the Xolotl name wins when both are set), so XOLOTL_ARENA_PIN_AFTER=0 == STRATA_ARENA_PIN_AFTER=0.  The
// STRATA_* names keep working unchanged; the code reads only STRATA_* (upstream Strata syncs stay conflict-free).
void xolotl_env_aliases() {
    std::vector<std::pair<std::string, std::string>> al;
#ifdef _WIN32
    for (char ** e = _environ; e && *e; ++e) {
#else
    for (char ** e = environ; e && *e; ++e) {
#endif
        const char * kv = *e;
        if (std::strncmp(kv, "XOLOTL_", 7) != 0) continue;
        const char * eq = std::strchr(kv, '=');
        if (!eq || eq == kv + 7) continue;
        al.push_back({"STRATA_" + std::string(kv + 7, eq), std::string(eq + 1)});
    }
#ifdef _WIN32
    for (const auto & [k, v] : al) _putenv_s(k.c_str(), v.c_str());     // copies the value (_putenv keeps the pointer) (#144)
#else
    for (const auto & [k, v] : al) setenv(k.c_str(), v.c_str(), 1);
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    xolotl_env_aliases();
    if (!std::getenv("DS41_GGML_DEBUG"))
        ggml_log_set([](ggml_log_level lv, const char * text, void *) { if (lv != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr); }, nullptr);
    Args a;
    if (!parse(argc, argv, a)) {
        usage(stderr);
        return 2;
    }
    if (a.help) { usage(stdout); return 0; }
    if (!a.pool_cpu_ids.empty()) kernels::cpu::set_pool_cores(a.pool_cpu_ids);
    if (a.host_core == "first") kernels::cpu::set_host_core(kernels::cpu::HostCore::First);
    else if (a.host_core == "last") kernels::cpu::set_host_core(kernels::cpu::HostCore::Last);
    else if (a.host_core == "sibling") kernels::cpu::set_host_core(kernels::cpu::HostCore::Sibling);
    NativeHostAffinity host_affinity;
    ds41_apply_mmq_cc_policy(a.backend == "cuda", a.chunk_mmq);
    if (!a.build_shadow.empty()) {   // an expert sidecar (STRATA_SHADOW / XOLOTL_SHADOW); the model file is only read
        std::string err;
        if (std::getenv("STRATA_SHADOW")) { std::fprintf(stderr, "ds41_generate: unset STRATA_SHADOW / XOLOTL_SHADOW to build one\n"); return 2; }
        Ds41FileBlobs src(a.model);
        if (!src.open(err)) { std::fprintf(stderr, "ds41_generate: experts: %s\n", err.c_str()); return 1; }
        std::vector<int> from = parse_csv(std::getenv("STRATA_SHADOW_FROM") ? std::getenv("STRATA_SHADOW_FROM") : "39,11");
        const int to = std::getenv("STRATA_SHADOW_TYPE") ? std::atoi(std::getenv("STRATA_SHADOW_TYPE")) : 10;   // Q2_K: 86.2 % short34 top-1 vs Q2_0 84.5 % (7 Nov)
        const int th = std::getenv("STRATA_SHADOW_THREADS") ? std::max(1, std::atoi(std::getenv("STRATA_SHADOW_THREADS"))) : 16;
        // STRATA_SHADOW_SKIP_TOP=<n> (with --rank): the n best-ranked experts stay exact - the hot set the VRAM cache holds,
        // so the shadow only replaces experts served from the RAM arena / the NVMe file tier (the slow lanes)
        std::vector<char> skip;
        if (const char * st = std::getenv("STRATA_SHADOW_SKIP_TOP"); st && std::atoi(st) > 0) {
            if (a.rank.empty()) { std::fprintf(stderr, "ds41_generate: STRATA_SHADOW_SKIP_TOP needs --rank\n"); return 2; }
            const std::vector<std::pair<int32_t, int32_t>> rk = ds41_read_ranked(a.rank, err);
            if (rk.empty()) { std::fprintf(stderr, "ds41_generate: --rank: %s\n", err.c_str()); return 1; }
            const Ds41MoeGeom & sg = src.geom();
            skip.assign((size_t) (sg.n_layers * sg.n_experts), 0);
            int n = 0;
            for (const auto & le : rk) {
                if (n >= std::atoi(st)) break;
                if (le.first < 0 || le.first >= sg.n_layers || le.second < 0 || le.second >= sg.n_experts) continue;
                char & k = skip[(size_t) (le.first * sg.n_experts + le.second)];
                if (!k) { k = 1; ++n; }
            }
            std::fprintf(stderr, "build-shadow: the %d best-ranked experts stay exact (%s)\n", n, a.rank.c_str());
        }
        if (!src.build_shadow(a.build_shadow, from, to, to, th, err, skip.empty() ? nullptr : &skip)) { std::fprintf(stderr, "ds41_generate: build-shadow: %s\n", err.c_str()); return 1; }
        return 0;
    }
    // STRATA_HOST_PIN=1 (opt-in): this thread - the decode loop, which also joins the expert pool's drains - on the
    // pool's reserved core, as Strata's own session loop does (src/core/session.cpp).  The pool pins its workers to
    // the other physical cores; left to the OS this thread can land on a worker's core or its SMT sibling.  A CPU Set
    // (a placement preference, never a hard mask): the same jobs, rows and bits.  STRATA_HOST_PIN=2: the reserved core
    // is the LAST physical core instead of the first (Strata's --host-core last; the pool then takes the first).
    if (const char* hp = std::getenv("STRATA_HOST_PIN"); hp && (hp[0] == '1' || hp[0] == '2')) {
        if (hp[0] == '2') strata::kernels::cpu::set_host_core(strata::kernels::cpu::HostCore::Last);
        const int hc = strata::kernels::cpu::planned_host_core();
        const bool ok = strata::kernels::cpu::pin_current_thread(hc).valid;
        std::fprintf(stderr, "ds41_generate: STRATA_HOST_PIN: decode thread on processor %d%s\n", hc, ok ? "" : " FAILED");
    }
    if (!a.build_mirror.empty()) {   // the second-drive blob mirror (STRATA_BLOB_MIRROR): coldest experts first
        std::string err;
        if (a.mirror_gib < 0) {   // --check-mirror F: open it with every blob compared against the model file
            ds41_sys::setenv("STRATA_BLOB_MIRROR", a.build_mirror.c_str(), 1);
            ds41_sys::setenv("STRATA_BLOB_MIRROR_CHECK", "0", 1);
            Ds41FileBlobs chk(a.model);
            if (!chk.open(err)) { std::fprintf(stderr, "ds41_generate: experts: %s\n", err.c_str()); return 1; }
            return chk.mirrored() > 0 ? 0 : 1;
        }
        Ds41FileBlobs src(a.model);
        if (!src.open(err)) { std::fprintf(stderr, "ds41_generate: experts: %s\n", err.c_str()); return 1; }
        if (a.rank.empty()) { std::fprintf(stderr, "ds41_generate: --build-mirror needs --rank\n"); return 2; }
        std::vector<std::pair<int32_t, int32_t>> order = ds41_read_ranked(a.rank, err);
        if (order.empty()) { std::fprintf(stderr, "ds41_generate: --rank: %s\n", err.c_str()); return 1; }
        std::reverse(order.begin(), order.end());
        if (!src.build_mirror(a.build_mirror, order, (uint64_t) (a.mirror_gib * 1073741824.0), err)) {
            std::fprintf(stderr, "ds41_generate: build-mirror: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    std::vector<int> prompt = a.ids_csv.empty() ? std::vector<int>() : parse_csv(a.ids_csv);
    if (!a.ids_file.empty()) {
        std::ifstream f(a.ids_file, std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "ds41_generate: cannot open %s\n", a.ids_file.c_str()); return 2; }
        prompt.resize((size_t) f.tellg() / 4);
        f.seekg(0);
        f.read((char *) prompt.data(), (std::streamsize) (prompt.size() * 4));
    }
    std::mt19937_64 rng(a.seed);

    // ---- dense half (device 0 in the process's visible GPU set; layer-split stages use ggml_backend_cuda_init per stage)
    ggml_backend_t be = nullptr;
    if (a.backend == "cuda") {
#ifdef STRATA_ENABLE_CUDA
        be = ggml_backend_cuda_init(0);
#else
        be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
#endif
    } else {
        be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!be) { std::fprintf(stderr, "ds41_generate: no %s backend\n", a.backend.c_str()); return 1; }
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, a.threads > 0 ? a.threads : 8);
    int64_t ctx = a.ctx > 0 ? a.ctx : (int64_t) prompt.size() + a.n_predict + 64;
    ctx = std::max<int64_t>(4096, (ctx + 255) / 256 * 256);
    Ds41DenseConfig dc;
    dc.backend = be;
    dc.n_threads = a.threads > 0 ? a.threads : 8;
    dc.ctx_max = ctx;
    // the layer-major batch B: --prompt-batch, capped to the prompt length for a one-shot run (the state tensors hold
    // B columns, so a short prompt must not pay for the flag's full size; --serve sizes for the largest request)
    if (!a.loop_adapter.empty()) {   // --loop-adapter: prompts on the chunk path (the layer-major walk is not looped)
        if (a.prompt_batch > 0 || a.prefill_chunk <= 0)
            std::fprintf(stderr, "loop: --loop-adapter runs prompts on the chunk path (--prompt-batch 0, --prefill-chunk %d)\n",
                         a.prefill_chunk > 0 ? a.prefill_chunk : 512);
        a.prompt_batch = 0;
        if (a.prefill_chunk <= 0) a.prefill_chunk = 512;
    }
    const int PB = a.prompt_batch > 0 ? (a.serve ? a.prompt_batch : (int) std::min<int64_t>(a.prompt_batch, (int64_t) prompt.size())) : 0;
    // the dense sub-batch size S: --prefill-chunk, or 512 with a layer-major prompt batch and no chunk size given
    const int S = a.prefill_chunk > 0 ? a.prefill_chunk : (a.prompt_batch > 0 ? 512 : 1);
    dc.max_pass = S;
    dc.prompt_batch = PB;
    // --serve: elastic state columns (STRATA_ELASTIC_COLS=0 = the fixed prompt_batch columns): decode keeps S columns and
    // the ~0.31 MiB a column of a big prompt batch (2.6 GiB at 8192) goes to VRAM expert slots; a layer-major batch
    // grows them (the VRAM cache is released for it anyway) and gives them back.  s11: 2.6 GiB of slots = 10-20% of a
    // verify pass (one-shot, margin 1.0 / 2.3 / 3.6: python 131 / 136 / 145 ms, code 89 / 93 / 107 ms).
    dc.elastic_cols = a.serve && PB > 1 && !(std::getenv("STRATA_ELASTIC_COLS") && std::getenv("STRATA_ELASTIC_COLS")[0] == '0');
    // encoder-only prompt prefill (enc-skip): tokens before the last `enc_replay` need their layers past layer 20 only
    // through the per-layer 128-token window, so for a long prompt they can stop after the KV-writing part of layer
    // 20 (the layer-major batch path only; the chunk path has no per-layer column split, --ppl/--dump-logits need
    // every row's logits, which the skipped rows do not have).
    // default ON (byte-identical last-row logits vs the full path, 8192 tokens, 2026-10-11) for layer-major runs, --serve
    // included (a continuation / snapshot restore only reads per-position caches + the last window of every layer,
    // which the replay window computes in full)
    bool enc_skip = a.enc_skip == 1 || (a.enc_skip < 0 && PB > 1);
    if (enc_skip && a.enc_replay < 1) { std::fprintf(stderr, "ds41_generate: --enc-replay must be >= 1\n"); return 2; }
    if (enc_skip && (a.ppl || !a.dump_logits.empty())) {
        if (a.enc_skip == 1) std::fprintf(stderr, "note: --enc-skip disabled (--ppl/--dump-logits need every row's logits, the old full path)\n");
        enc_skip = false;
    }
    if (enc_skip && PB <= 1) { std::fprintf(stderr, "ds41_generate: --enc-skip needs the layer-major prompt path (--prompt-batch >= 2)\n"); return 2; }
    int64_t ER = enc_skip ? (int64_t) a.enc_replay : 0;
    dc.engram_dirs = a.engram;
    dc.engram_hot = a.engram_hot;
    dc.vision = a.vision;
    if (!a.ablate.empty()) {
        // raw float32: r (the write direction) then v (the read direction), n_embd each; the dense init checks the size
        std::ifstream f(a.ablate, std::ios::binary | std::ios::ate);
        const std::streamoff bytes = f ? (std::streamoff) f.tellg() : -1;
        if (bytes <= 0 || bytes % 8 != 0) { std::fprintf(stderr, "ds41_generate: --ablate %s: not 2 x n float32\n", a.ablate.c_str()); return 2; }
        std::vector<float> rv((size_t) (bytes / 4));
        f.seekg(0);
        f.read(reinterpret_cast<char *>(rv.data()), bytes);
        const size_t n = rv.size() / 2;
        dc.ablate_r.assign(rv.begin(), rv.begin() + (std::ptrdiff_t) n);
        dc.ablate_v.assign(rv.begin() + (std::ptrdiff_t) n, rv.end());
        double vr = 0.0, rr = 0.0, vv = 0.0;
        for (size_t i = 0; i < n; ++i) {
            vr += (double) dc.ablate_v[i] * dc.ablate_r[i];
            rr += (double) dc.ablate_r[i] * dc.ablate_r[i];
            vv += (double) dc.ablate_v[i] * dc.ablate_v[i];
        }
        // --ablate-sites: a comma list of these (Ds41DenseConfig::kAbl* bits); --ablate-scale: S in x - S r (v.x) / (v.r)
        static const std::pair<const char *, int> sites[] = {
            { "embd", Ds41DenseConfig::kAblEmbd }, { "engram", Ds41DenseConfig::kAblEngram }, { "attn", Ds41DenseConfig::kAblAttn },
            { "shexp", Ds41DenseConfig::kAblShexp }, { "routed", Ds41DenseConfig::kAblRouted }, { "all", Ds41DenseConfig::kAblAll } };
        if (!a.ablate_sites.empty()) {
            int bits = 0;
            for (size_t p = 0; p <= a.ablate_sites.size();) {
                const size_t q = std::min(a.ablate_sites.find(',', p), a.ablate_sites.size());
                const std::string w = a.ablate_sites.substr(p, q - p);
                int b = -1;
                for (const auto & s : sites) if (w == s.first) b = s.second;
                if (b < 0) {
                    std::fprintf(stderr, "ds41_generate: --ablate-sites: unknown write '%s' (embd, engram, attn, shexp, routed, all)\n",
                                 w.c_str());
                    return 2;
                }
                bits |= b;
                p = q + 1;
            }
            dc.ablate_sites = bits;
        }
        dc.ablate_scale = a.ablate_scale;
        if (dc.ablate_scale == 1.0f && dc.ablate_sites == Ds41DenseConfig::kAblAll) {
            std::fprintf(stderr, "ablate: %s (%zu dims, cos(r, v) %.4f): x - r (v.x) / (v.r) on every residual write\n", a.ablate.c_str(),
                         n, vr / std::sqrt(rr * vv));
        } else {
            std::string on;
            for (const auto & s : sites)
                if (s.second != Ds41DenseConfig::kAblAll && (dc.ablate_sites & s.second)) on += std::string(on.empty() ? "" : ", ") + s.first;
            std::fprintf(stderr, "ablate: %s (%zu dims, cos(r, v) %.4f): x - %g r (v.x) / (v.r) on %s\n", a.ablate.c_str(), n,
                         vr / std::sqrt(rr * vv), (double) dc.ablate_scale, on.empty() ? "no write" : on.c_str());
        }
    } else if (a.ablate_scale != 1.0f || !a.ablate_sites.empty()) {
        std::fprintf(stderr, "ds41_generate: --ablate-scale / --ablate-sites need --ablate\n");
        return 2;
    }
    dc.engram_hot = a.engram_hot;
    dc.act_quant = a.act_quant;
    // --kv-fp4 / STRATA_KV_FP4=1: the compressed KV + indexer keys packed to their exact FP4 grids (Ds41DenseConfig::kv_fp4)
    const bool kv_fp4_env = std::getenv("STRATA_KV_FP4") && std::getenv("STRATA_KV_FP4")[0] == '1';
    if ((a.kv_fp4 || kv_fp4_env) && a.kv_type >= 0) {
        std::fprintf(stderr, "ds41_generate: --kv-fp4 and --kv-q8/--kv-type are mutually exclusive "
                             "(FP4 packs the caches; --kv-type picks one ggml type for them)\n");
        return 2;
    }
    dc.kv_fp4 = a.kv_fp4 || kv_fp4_env;
    if (dc.kv_fp4) std::fprintf(stderr, "kv: compressed KV NVFP4 + indexer keys MXFP4 (--kv-fp4, exact)\n");
    dc.kv_type = a.kv_type;
    dc.loop_adapter = a.loop_adapter;
    for (auto & l : a.loras) dc.loras.push_back({l.first, l.second < 0.0f ? a.lora_scale : l.second});
    dc.loop_passes = a.loop_passes;
    dc.loop_cd_omega = a.loop_cd_omega;
    if (a.kv_type >= 0) std::fprintf(stderr, "kv: compressed KV + indexer keys as %s (--kv-q8/--kv-type)\n",
                                     ggml_type_name((ggml_type) a.kv_type));
    // --batch-slots N | auto: decided before the dense half loads (its per-slot states are allocated with it).  Off,
    // with the reason in the log, when they cannot run: the server then says "N asked, the engine runs one at a time".
    int NS = 0;   // the batch slots the serve loop runs (0 = off: one request at a time, as before)
    const bool slots_stub = std::getenv("STRATA_BATCH_STUB") && std::getenv("STRATA_BATCH_STUB")[0] == '1';
    bool slots_on = false;
    if (a.batch_slots != 1) {
        const char * off = nullptr;
        const bool park_env_off = std::getenv("STRATA_SERVE_PARK") && std::getenv("STRATA_SERVE_PARK")[0] == '0';
        if (!a.serve) off = "--serve only";
        else if (!a.layer_split.empty()) off = "a layer split runs one request at a time (the slots and the pool hold one stage's state)";
        else if (std::getenv("STRATA_BATCH_SLOTS") && std::getenv("STRATA_BATCH_SLOTS")[0] == '0') off = "STRATA_BATCH_SLOTS=0";
        else if (a.conv_mib <= 0 || park_env_off) off = "they need the conversation pool (--conversation-cache-mib > 0)";
        else if (!ds41_core_slots() && !slots_stub)
            off = "this build's dense half has no per-slot states (STRATA_BATCH_STUB=1 runs them one by one, for tests)";
        else if (a.batch_slots == 0 && (slots_stub || !ds41_core_slots())) off = "--batch-slots auto needs the dense half's slots";
        const std::string asked = a.batch_slots == 0 ? std::string("auto") : std::to_string(a.batch_slots);
        if (off) std::fprintf(stderr, "batch slots: --batch-slots %s asked, OFF: %s - one request at a time\n", asked.c_str(), off);
        else {
            slots_on = true;
            NS = a.batch_slots == 0 ? 0 : std::min(a.batch_slots, (int) Ds41MoeTier::kMaxMulti);
            if (a.batch_slots > NS)
                std::fprintf(stderr, "batch slots: %d asked, %d run (a window is at most %d rows, one per slot)\n",
                             a.batch_slots, NS, (int) Ds41MoeTier::kMaxMulti);
        }
    }
    const bool slots_core = slots_on && ds41_core_slots() && !slots_stub;
    ds41_k_config(dc, slots_core ? NS : 1);   // (0 = auto: the core sizes them)
    std::string err;
    const double t_load = now_ms();
    int head_cuda_device = -1;
    if (const char * hd = std::getenv("STRATA_HEAD_DEVICE")) head_cuda_device = std::atoi(hd);
    if (!a.head_device.empty()) head_cuda_device = std::atoi(a.head_device.c_str());
    std::vector<int> split_devs;
    if (!a.layer_split.empty()) {
        auto parse_ints = [](const std::string & str, std::vector<int> & out) -> bool {
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back(std::atoi(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        int n_dev = 1;
#ifdef STRATA_ENABLE_CUDA
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
#endif
        const std::string & stage_list = !a.stage_devices.empty() ? a.stage_devices : a.split_device;
        if (!stage_list.empty()) {
            if (!parse_ints(stage_list, split_devs)) {
                std::fprintf(stderr, "ds41_generate: --stage-devices needs comma-separated GPU indices\n");
                return 2;
            }
        } else if (head_cuda_device >= 0) {
            std::fprintf(stderr, "ds41_generate: --head-device requires --stage-devices (the trunk GPUs, not the head)\n");
            return 2;
        } else {
            // one GPU per stage, in order: "24" = 2 stages, "7,14,20,27,34" = 6 (it took the first 2 GPUs whatever the
            // split, so a 3+ stage split without --stage-devices failed with "need N stage devices", issue #33)
            const int want = a.layer_split == "auto" ? 2 : 2 + (int) std::count(a.layer_split.begin(), a.layer_split.end(), ',');
            for (int d = 0; d < n_dev && (int) split_devs.size() < want; ++d) split_devs.push_back(d);
        }
        if (head_cuda_device >= 0 && split_devs.size() < 2) {
            std::fprintf(stderr, "ds41_generate: --head-device needs a multi-stage layer split\n");
            return 2;
        }
        if (a.layer_split != "auto" && split_devs.size() < 2) {
            for (int d = 1; d < n_dev && (int) split_devs.size() < 2; ++d)
                if (d != head_cuda_device) split_devs.push_back(d);
        }
    }
    Ds41FileBlobs src(a.model);
    if (!src.open(err)) { std::fprintf(stderr, "ds41_generate: experts: %s\n", err.c_str()); return 1; }
    const Ds41MoeGeom & TG = src.geom();
    Ds41MoeConfig mc;
    mc.cpu_only = a.experts == "cpu" || (be && ggml_backend_is_cpu(be));
    // slots=0 sizes the VRAM cache from free GiB at seed time (slot_gib); the full expert count made the byte budget huge.
    mc.slots = a.slots > 0 ? a.slots : 0;
    mc.slot_gib = 0.0;
    mc.pcie_frac = a.pcie;
    mc.tier_batch_pcie = a.tier_batch_pcie;
    mc.pf_b = a.pf_b;   // predicted prefetch (Ds41Dense::predict -> tier.prefetch), experts per layer
    mc.threads = a.threads;
    mc.arena_gib = a.arena_gib;
    mc.max_arena_gib = a.arena_gib;
    mc.vram_lru = a.vram_lru;
    mc.arena_adapt = a.arena_adapt;
    mc.arena_skip_resident = a.arena_skip_resident;
    mc.remote_device = a.remote_device;
    mc.remote_gib = a.remote_gib;
    mc.remote_reserve_gib = a.remote_reserve_gib;
    mc.chunk_mmq = a.chunk_mmq;
    mc.chunk_prefetch = a.chunk_prefetch;
    mc.chunk_prefetch_gib = a.chunk_prefetch_gib;
    mc.skip_miss = a.skip_miss;
    mc.skip_file = a.skip_file;
    // soft / hard pruning (the GLM recipe, as tools/ds4/ds4_generate): listed experts take no VRAM slot and no arena space;
    // with --prune-penalty X they keep a selection bias -X (still chosen when the router prefers them by more than X, then
    // read from the file tier), without it they are never routed
    std::vector<char> pruned;
    int64_t n_pruned = 0;
    if (!a.prune.empty()) {
        pruned.assign((size_t) (TG.n_layers * TG.n_experts), 0);
        std::FILE * pf = std::fopen(a.prune.c_str(), "r");
        if (!pf) { std::fprintf(stderr, "ds41_generate: cannot open %s\n", a.prune.c_str()); return 2; }
        long l, e;
        while (std::fscanf(pf, "%ld %ld", &l, &e) == 2)
            if (l >= 0 && l < TG.n_layers && e >= 0 && e < TG.n_experts && !pruned[(size_t) (l * TG.n_experts + e)]) {
                pruned[(size_t) (l * TG.n_experts + e)] = 1;
                ++n_pruned;
            }
        std::fclose(pf);
        std::fprintf(stderr, "prune: %lld (layer, expert) pairs %s (%s)\n", (long long) n_pruned,
                     a.prune_penalty > 0 ? ("penalised -" + std::to_string(a.prune_penalty)).c_str() : "masked out of routing", a.prune.c_str());
        mc.exclude = pruned;
    }
    std::vector<double> stage_pcie_fracs;
    if (!a.stage_pcie.empty()) {
        std::stringstream ss(a.stage_pcie);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            stage_pcie_fracs.push_back(std::atof(tok.c_str()));
        }
    }
    Ds41Pipeline pipe;
    if (!ds41_build_pipeline(a.model, a.layer_split, split_devs, head_cuda_device, a.vram_margin_gib, stage_pcie_fracs, dc, mc, src,
                            pipe, err)) {
        std::fprintf(stderr, "ds41_generate: pipeline: %s\n", err.c_str());
        return 1;
    }
    if (std::getenv("STRATA_SELFTEST_HANDOFF")) {
        if (!ds41_selftest_handoffs(pipe, err)) {
            std::fprintf(stderr, "ds41_generate: handoff self-test failed: %s\n", err.c_str());
            return 1;
        }
    }
    Ds41Dense & dense = ds41_head_dense(pipe);
    if (slots_core) {
        const int k = ds41_k_n(dense);
        if (NS > 0 && k != NS) std::fprintf(stderr, "batch slots: %d asked, the dense half holds %d\n", NS, k);
        NS = k < 2 ? 0 : std::min(k, (int) Ds41MoeTier::kMaxMulti);
        if (NS == 0) std::fprintf(stderr, "batch slots: OFF (the dense half holds %d) - one request at a time\n", k);
    }
    if (NS > 0)
        std::fprintf(stderr, "batch slots: %d (%s)\n", NS, slots_core ? "per-slot states in the dense half"
                                                                       : "STUB: one state, the slots run one by one");
    // gate tap: the single-sequence paths on another batch slot (they must not care which one)
    if (const char * e = std::getenv("DS41_TEST_SOLO_SLOT"); e && !dense.bind_slot(std::atoi(e))) {
        std::fprintf(stderr, "ds41_generate: DS41_TEST_SOLO_SLOT: %s\n", dense.last_error().c_str());
        return 2;
    }
    const Ds41Geometry & G = pipe.dense(0).geom();
    const int n_layer = (int) G.n_layer, n_embd = (int) G.n_embd, top_k = (int) G.n_used, nv = (int) G.vocab;
    int CL = 0;
    for (int64_t s : G.kv_sources) CL = std::max<int>(CL, (int) s);
    const int64_t reach = (int64_t) G.n_swa * (int64_t) (n_layer - CL);
    if (enc_skip && ER < reach) {
        std::fprintf(stderr, "note: --enc-replay %lld < the window reach %lld (swa %lld x %d layers past %d); raised\n",
                     (long long) ER, (long long) reach, (long long) G.n_swa, n_layer - CL, CL);
        ER = reach;
    }
    if (enc_skip) std::fprintf(stderr, "enc-skip: cut at layer %d (last kv source), replay window %lld (reach %lld)\n", CL, (long long) ER, (long long) reach);
    if (a.engram.empty()) std::fprintf(stderr, "WARNING: no --engram dirs: the Engram add is skipped (not the real model)\n");
    if (a.serve && a.conv_mib > 0 && a.prompt_cache == 0)
        std::fprintf(stderr, "strata serve: warning: conversation caching is disabled by %s\n",
                     "--prompt-cache 0");
    for (int st = 0; st < pipe.n_stages(); ++st) {
        pipe.dense(st).set_oom_hook([st, &pipe]() { return pipe.tier(st).release_prestage(); });
        std::fprintf(stderr, "ds41: stage %d layers [%lld,%lld) CUDA device %d\n", st, (long long) pipe.layer_lo(st),
                     (long long) pipe.layer_hi(st), pipe.stages[(size_t) st].cuda_device);
    }
    Ds41MoeTier & tier = pipe.tier(0);
    // defer the VRAM cache: the prompt's chunk + graph buffers (~4 GiB) use that VRAM first, then the cache opens into
    // it (measured) - the old fixed --vram-margin had to cover prefill and starved decode of slots.  --serve does this
    // per request: a multi-token prompt closes the cache (release_cache), the decode after it re-seeds (~0.6 s)
    const bool defer_vram = !mc.cpu_only && (a.prefill_chunk > 1 || a.prompt_batch > 1);
    std::vector<std::pair<int32_t, int32_t>> ranked;
    if (!mc.cpu_only) {
        if (!a.rank.empty()) {
            ranked = ds41_read_ranked(a.rank, err);
            if (ranked.empty()) { std::fprintf(stderr, "ds41_generate: --rank: %s\n", err.c_str()); return 1; }
        } else {
            for (int64_t l = 0; l < TG.n_layers; ++l)
                for (int64_t e = 0; e < TG.n_experts; ++e) ranked.emplace_back((int32_t) l, (int32_t) e);
        }
        const double t0 = now_ms();
        for (int st = 0; st < pipe.n_stages(); ++st) {
            auto sub = filter_ranked_layers(ranked, pipe.layer_lo(st), pipe.layer_hi(st));
            Ds41MoeTier & stier = pipe.tier(st);
            if (defer_vram ? !stier.build_arena_ranked(sub, err) : !stier.seed_from_ranked(sub, err)) {
                std::fprintf(stderr, "ds41_generate: seed stage %d: %s\n", st, err.c_str());
                return 1;
            }
        }
        long long res = 0, arena = 0;
        for (int st = 0; st < pipe.n_stages(); ++st) {
            res += pipe.tier(st).resident();
            arena += pipe.tier(st).arena_experts();
        }
        std::fprintf(stderr, "tier: %lld experts in VRAM, %lld on the remote card (%.1f GiB), %lld in the RAM arena (%.1f GiB%s), "
                     "%lld file tier; seeded in %.1f s\n",
                     res, (long long) tier.remote_experts(), tier.remote_gib(), arena, tier.arena_gib(),
                     pipe.n_stages() > 1 ? " per stage" : "", (long long) tier.file_tier(), (now_ms() - t0) / 1000.0);
    }
    // the selection-only bias per layer: the prune penalty / mask, + route_bias on the experts resident in VRAM now
    std::vector<char> proxy_res;   // --bias-prompt: the would-be VRAM set (first N ranked) until the real seed
    if (a.bias_prompt > 0) {
        proxy_res.assign((size_t) (TG.n_layers * TG.n_experts), 0);
        int got = 0;
        for (const auto & le : ranked) {
            if (got >= a.bias_prompt) break;
            char & r = proxy_res[(size_t) ((int64_t) le.first * TG.n_experts + le.second)];
            if (!r) { r = 1; ++got; }
        }
    }
    // STRATA_DS41_REMOTE_BIAS=1 (with STRATA_DS41_REMOTE): the helper's experts take --route-bias's bonus too, as the
    // ones in this card's VRAM do (they cost a round trip that runs under the layer's own work, not a PCIe copy)
    static const bool remote_bias = std::getenv("STRATA_DS41_REMOTE_BIAS") && std::getenv("STRATA_DS41_REMOTE_BIAS")[0] == '1';
    auto resident_now = [&](int64_t l, int64_t e) {
        if (remote_bias && ds41_tier_for(pipe, (int) l).remote_holds(l, e)) return true;
        if (!proxy_res.empty()) return proxy_res[(size_t) (l * TG.n_experts + e)] != 0;
        return ds41_tier_for(pipe, (int) l).resident(l, e);
    };
    // bias_now: route-bias / file penalty are DECODE levers - before the VRAM seed (the prompt) only the prune part
    // applies, unless --bias-prompt measures them (the prompt's file tier is prefetched; a penalty there buys nothing)
    bool bias_now = a.bias_prompt > 0 || !defer_vram;
    bool bias_set = false;   // a nonzero bias is in the dense half now (--serve turns it off again for the next prompt)
    auto apply_bias = [&]() {
        const bool want = n_pruned > 0 || (bias_now && (a.route_bias != 0.0f || a.route_bias_file != 0.0f || a.route_bias_remote != 0.0f));
        if (!want && !bias_set) return;
        bias_set = want;
        std::vector<float> rb((size_t) TG.n_experts);
        for (int64_t l = 0; l < TG.n_layers; ++l) {
            for (int64_t e = 0; e < TG.n_experts; ++e)
                rb[(size_t) e] = (!pruned.empty() && pruned[(size_t) (l * TG.n_experts + e)]) ? (a.prune_penalty > 0 ? -a.prune_penalty : -1e30f)
                               : (bias_now && a.route_bias != 0.0f && !mc.cpu_only && resident_now(l, e)) ? a.route_bias
                               : (bias_now && a.route_bias_remote != 0.0f && tier.in_remote(l, e)) ? a.route_bias_remote
                               : (bias_now && a.route_bias_file != 0.0f && !resident_now(l, e) &&
                                  !ds41_tier_for(pipe, (int) l).in_arena(l, e)) ? -a.route_bias_file : 0.0f;
            for (int st = 0; st < pipe.n_stages(); ++st) {
                if (l < pipe.layer_lo(st) || l >= pipe.layer_hi(st)) continue;
                pipe.dense(st).set_route_bias((int) l, rb.data());
            }
        }
    };
    apply_bias();   // the prune part now (the prompt routes with it); route_bias again once the VRAM cache is seeded
    std::fprintf(stderr, "loaded in %.1f s: %d layers, ctx %lld, prefill chunk %d, experts %s, %zu classes\n",
                 (now_ms() - t_load) / 1000.0, n_layer, (long long) ctx, a.prefill_chunk, tier.mode(), TG.cls_gu.size());
    // the decode routing this run starts on (a request's route_bias= keys change it), in the engine's own log: the server's
    // "engine started" line with the flags can be written over by another process sharing the log
    const bool exact_routing = a.route_bias == 0.0f && a.route_bias_file == 0.0f && a.route_bias_remote == 0.0f;
    std::fprintf(stderr, "route bias: VRAM bonus %.2f, file penalty %.2f, remote bonus %.2f (%s)\n", a.route_bias,
                 a.route_bias_file, a.route_bias_remote,
                 exact_routing ? (a.route_bias_given ? "exact routing" : "exact routing, the default") : "decode routes are biased");

    // ---- the forward pieces
    std::vector<int> ids1((size_t) top_k);
    std::vector<float> w1((size_t) top_k), routed1((size_t) n_embd), logits1((size_t) nv);
    // --serve's short-turn passes (STRATA_SERVE_PASS_M tokens per dense pass; 1 = single decode steps)
    const int pass_max = std::max(1, std::getenv("STRATA_SERVE_PASS_M") ? std::atoi(std::getenv("STRATA_SERVE_PASS_M")) : 16);
    std::vector<float> crouted_m((size_t) std::max(pass_max, 17) * n_embd);   // 17: pass_v's DSpark seeding / verify passes
    std::string ferr;
    // STRATA_HIT_PF: a graph whose prefetched expert did not arrive within its 50 ms ran nothing of it - stop before
    // logits computed after it are used (the tier's next call would stop too, but not before the last layer's logits)
    static const bool hit_pf_any = std::getenv("STRATA_HIT_PF") != nullptr;
    long long n_head = 0;
    auto head_logits = [&](int row0, int nrows, float * out) -> bool {
        if (!ds41_head_logits(pipe, row0, nrows, out, err)) { ferr = err; return false; }
        ++n_head;
        for (int l = 0; hit_pf_any && l < n_layer; ++l)
            if (const int32_t s = ds41_tier_for(pipe, l).hit_pf_fault()) {
                std::fprintf(stderr, "ds41_generate: STRATA_HIT_PF: a graph's prefetched expert did not arrive within "
                             "50 ms (stamp %d): stopping before logits read %lld is used\n", (int) s, n_head);
                std::abort();
            }
        return true;
    };
    // STRATA_DEC_PROF=1: per-stage wall time of the decode step (begin / predict+prefetch / attn_router / tier / finish)
    static const bool dprof = std::getenv("STRATA_DEC_PROF") != nullptr;
    // STRATA_DEC_PROF=2: a device sync before each stamp, so each stage holds its own GPU work (slower; diagnostic)
    static const bool dsync = dprof && std::getenv("STRATA_DEC_PROF")[0] == '2';
    auto dp_now = [&]() { if (dsync) Ds41MoeTier::device_sync(); return now_ms(); };
    // decode: finish(l) and predict(l+1) as one graph (identical results; STRATA_NO_FUSE_PREDICT=1 = separate graphs)
    static const bool fuse_predict = std::getenv("STRATA_NO_FUSE_PREDICT") == nullptr;
    // STRATA_ADVISE_AHEAD=k (0 = off): at layer l, predict layer l+k's routing from the current state and hint its
    // top STRATA_ADVISE_TOP (8) file-tier experts to the kernel (page-cache readahead; the SSD is idle in decode)
    const int advise_ahead = std::getenv("STRATA_ADVISE_AHEAD") ? std::atoi(std::getenv("STRATA_ADVISE_AHEAD")) : 0;
    const int advise_top = std::getenv("STRATA_ADVISE_TOP") ? std::atoi(std::getenv("STRATA_ADVISE_TOP")) : 8;
    // STRATA_FILE_PRED=1 (measurement only, slower): at layer l, predict layers l+1..l+4 from the current state and count
    // how many of the file-tier misses each layer actually routes were in that prediction's top 4 / 8 / 16 - the hit
    // rate a speculative O_DIRECT read k layers ahead would get.  Printed after the decode line.
    // speculative file-tier reads (decode, OPT-IN): finish(l)'s fused prediction graph also predicts layers
    // l+2..l+1+SPEC_AHEAD; the file-tier experts among each prediction's top STRATA_SPEC_TOP are read ahead
    // (tier.spec_read).  Measured 2026-10-12 (p256 x 256, --slots 1500, tokens identical): 61-81% of the file misses
    // come from the stash and the tier gets ~1.8 ms/token faster, but the bigger finish graph (+1.5 ms) and issuing
    // (+1.3 ms) eat it - net 24.97-25.10 vs 25.56 tok/s off.  Default 0 = off; try STRATA_SPEC_TOP=4.
    const int spec_top = std::getenv("STRATA_SPEC_TOP") ? std::atoi(std::getenv("STRATA_SPEC_TOP")) : 0;
    const int spec_ahead = std::getenv("STRATA_SPEC_AHEAD") ? std::atoi(std::getenv("STRATA_SPEC_AHEAD")) : 2;
    // STRATA_SPEC_L1=1: also read the next layer's predicted file-tier experts (one layer of lead: mostly late)
    const bool spec_l1 = std::getenv("STRATA_SPEC_L1") && std::getenv("STRATA_SPEC_L1")[0] == '1';
    // STRATA_DUMP_MAIN=F (measurement only, slower): per decode step append {int32 token, int32 pos, 3 x n_embd f32} to F
    // = the step's input token and DeepSeek model.py's DSpark main_hidden: the HC-mean of the state ENTERING target
    // layers 37/38/39 ("the MTP head reads the attention input of its target layers, not their output") = the output
    // of layers 36/37/38 - for the offline DSpark acceptance test (tools/v41/dspark_accept.py).  The one-shot run then
    // feeds the last 128 prompt tokens (DSpark's attention window) as steps too.
    const char * dump_main_path = std::getenv("STRATA_DUMP_MAIN");
    std::FILE * dump_main = dump_main_path ? std::fopen(dump_main_path, "wb") : nullptr;
    const int dm_layers[3] = { 36, 37, 38 };   // outputs of these = inputs of the targets 37 / 38 / 39
    std::vector<float> dm_x, dm_pre, dm_row;
    int dm_tok = 0, dm_pos = 0;
    // STRATA_DUMP_DFLY2=F (measurement only, slower): the DFly2 drafter's offline acceptance test (docs/ds4/DFLY2_SPEC.md).
    // Every prompt token after the first and every generated token runs as a decode step; per step append
    // {int32 token, int32 pos, int32 HC, 5 x (HC x n_embd f32 state, HC f32 pre mix)} = the raw mHC state LEAVING layers
    // 19 / 27 / 31 / 35 / 39 and the pre mix that layer's FFN hc_mixes made for the next attention (model.py Block.forward
    // returns it).  The harness forms attn_norm_{L+1}(hc_pre(x_L, pre_L)) = layer L+1's attention input (what AngelSpec
    // captures, NOT the stream mean) and hc_pre(x_39, pre_39) = the pre-final-norm hidden.
    const char * dump_dfly_path = std::getenv("STRATA_DUMP_DFLY2");
    std::FILE * dump_dfly = dump_dfly_path ? std::fopen(dump_dfly_path, "wb") : nullptr;
    const int df_layers[5] = { 19, 27, 31, 35, 39 };
    std::vector<float> df_row;
    const bool file_pred = std::getenv("STRATA_FILE_PRED") != nullptr;
    // STRATA_ATTN_AHEAD=1 (decode, opt-in; needs STRATA_PIN_RB=1 + STRATA_DENSE_ASYNC=1): layer l's finish + predict
    // graph and layer l+1's attention graph go out back to back (Ds41Dense::finish_predict_attn), so the card does not
    // idle for the prediction's round trip and the next graph's launch.  Only when nothing else runs on the dense
    // object between finish(l) and attn_router(l+1): no diagnostic predictions, state dumps or stage handoffs.
    const bool attn_ahead = std::getenv("STRATA_ATTN_AHEAD") && std::getenv("STRATA_ATTN_AHEAD")[0] == '1' &&
                            !file_pred && advise_ahead <= 0 && !dump_main && !dump_dfly && !pipe.enabled() && !mc.cpu_only;
    // STRATA_ATTN_TAIL=2 (Ds41Dense::queue_tail): the tail graph queued by the tier's after-card-side hook (=3 without
    // STRATA_RB_HOOK runs as =2; with it queue_tail has nothing to queue)
    const bool attn_tail2 = std::getenv("STRATA_ATTN_TAIL") && (std::string(std::getenv("STRATA_ATTN_TAIL")) == "2" ||
                                                                std::string(std::getenv("STRATA_ATTN_TAIL")) == "3");
    // STRATA_X_DEV=1 (decode, opt-in): the tier quantizes the MoE input where the attention graph left it (o_fn on the
    // card) and the pool takes the routing readback's host copy - the same bytes without the per-layer host-to-device
    // copy.  One GPU stage only (o_fn must be on the tier's card).
    const bool x_dev_dec = std::getenv("STRATA_X_DEV") && std::getenv("STRATA_X_DEV")[0] == '1' && !pipe.enabled() &&
                           !mc.cpu_only;
    // STRATA_HIT_FAST=1 (decode, opt-in; needs STRATA_ATTN_AHEAD's queued attention graphs): the tier queues each layer's
    // hits behind its attention graph, from the routing on the card (Ds41MoeTier::spec_hits).  A layer whose experts are
    // all VRAM-resident then has no host trip between the router and the hits, or between their sum and the finish.
    // The same kernels on the same values: the same bits.  =2: only for a layer whose predicted top-k (the prefetch's
    // prediction) is all resident - the others skip the launch, which does nothing there.
    const int hit_fast = attn_ahead && std::getenv("STRATA_HIT_FAST") ? std::atoi(std::getenv("STRATA_HIT_FAST")) : 0;
    // =3 (needs STRATA_RB_HOOK=1): the same launch as a node of each layer's attention graph, behind the routing
    // readback (Ds41MoeTier::hit_hook / hit_arm): no launch of its own; armed before each launch of the graph
    // (set up at the first decode step: the tier opens its VRAM cache after the prompt)
    bool hit_graph = false, hit_graph_tried = hit_fast != 3 || mc.cpu_only || std::getenv("STRATA_DEC_HOSTSUM");
    auto hit_graph_setup = [&]() {
        hit_graph_tried = true;
        int n_hooked = 0;
        for (int l = 0; l < n_layer; ++l) {
            Ds41Dense & d = ds41_dense_for(pipe, l);
            if (!d.rb_hook_on()) continue;
            void * ud = ds41_tier_for(pipe, l).hit_hook(l, d.cuda_stream());
            if (ud && d.set_hit_hook(l, &Ds41MoeTier::hit_launch, ud)) ++n_hooked;
        }
        hit_graph = n_hooked > 0;
        std::fprintf(stderr, "ds41_generate: STRATA_HIT_FAST=3: %d layers launch their hits from the attention graph%s\n",
                     n_hooked, hit_graph ? "" : " (needs STRATA_RB_HOOK=1)");
    };
    // STRATA_DEC_ROUTE_LOG=F (diagnostic, off by default): the decode steps' routing in token order, for offline
    // cache-policy simulation (the batch passes' STRATA_ROUTE_LOG has no token order).  Before the first step one
    // "S <layer> <expert> <where>" line per cached expert (1 VRAM, 2 RAM arena, 3 both); then per step "T <pos>" and
    // per layer "<layer> <expert>:<tier> x top_k" with the tier each routed expert was in (0 VRAM, 1 arena, 2 file).
    static std::FILE * dec_rlog = std::getenv("STRATA_DEC_ROUTE_LOG") ? std::fopen(std::getenv("STRATA_DEC_ROUTE_LOG"), "w") : nullptr;
    bool dec_rlog_census = dec_rlog != nullptr;
    constexpr int kFP = 4;
    std::vector<int> fp_ids(file_pred ? (size_t) kFP * (size_t) n_layer * 16 : 0, -1);
    long long fp_miss[kFP + 1] = {0}, fp_hit[kFP + 1][3] = {{0}}, fp_cand[kFP + 1][3] = {{0}};
    // decode: the tier sums the routed experts on the card straight into the dense half's routed tensor (same bits as
    // the host sum; no parts readback / routed upload per layer).  STRATA_DEC_HOSTSUM=1 = the host round trip
    // the routed tensor's device address: re-read after every dense.set_columns (elastic columns reallocate it)
    float * rdev1 = (!mc.cpu_only && !std::getenv("STRATA_DEC_HOSTSUM")) ? pipe.dense(0).routed_dev() : nullptr;
    double dp[6] = {0, 0, 0, 0, 0, 0};
    long dp_n = 0;
    auto step = [&](int tok, int pos) -> bool {   // one token through every layer; logits via dense.logits
        double ta = dprof ? dp_now() : 0;
        if (dump_main) {
            dm_tok = tok;
            dm_pos = pos;
            dm_row.assign((size_t) 3 * n_embd, 0.0f);
        }
        if (dump_dfly) { dm_tok = tok; dm_pos = pos; df_row.clear(); }
        if (dec_rlog) {
            if (dec_rlog_census) {
                for (int l = 0; l < n_layer; ++l) {
                    const Ds41MoeTier & t = ds41_tier_for(pipe, l);
                    for (int64_t e = 0; e < TG.n_experts; ++e) {
                        const int w = (t.resident(l, e) ? 1 : 0) | (t.in_arena(l, e) ? 2 : 0);
                        if (w) std::fprintf(dec_rlog, "S %d %lld %d\n", l, (long long) e, w);
                    }
                }
                dec_rlog_census = false;
            }
            std::fprintf(dec_rlog, "T %d\n", pos);
        }
        if (!hit_graph_tried) hit_graph_setup();   // STRATA_HIT_FAST=3
        if (!pipe.dense(0).begin(&tok, 1, pos)) { ferr = pipe.dense(0).last_error(); return false; }
        if (dprof) { const double t = dp_now(); dp[0] += t - ta; ta = t; }
        int32_t top16[16];
        bool have_pred = false;
        auto one_layer = [&](int l) -> bool {
            Ds41Dense & d = ds41_dense_for(pipe, l);
            Ds41MoeTier & t = ds41_tier_for(pipe, l);
            const int stage_end = (int) pipe.layer_hi(ds41_stage_for_layer(pipe, l));
            float * rdev = (!mc.cpu_only && !std::getenv("STRATA_DEC_HOSTSUM")) ? d.routed_dev() : nullptr;
            if (file_pred) {
                for (int k = 1; k <= kFP; ++k) {
                    if (l + k >= stage_end) continue;
                    int * const pk = fp_ids.data() + ((size_t) (k - 1) * n_layer + (size_t) (l + k)) * 16;
                    if (!d.predict(l + k, pk, 16)) std::fill(pk, pk + 16, -1);
                    for (int i = 0; i < 16; ++i)
                        if (pk[i] >= 0 && !t.resident(l + k, pk[i]) && !t.in_arena(l + k, pk[i]))
                            for (int c = 0; c < 3; ++c) fp_cand[k][c] += i < (4 << c);
                }
            }
            if (advise_ahead > 0 && l + advise_ahead < stage_end) {
                int ta_ids[16];
                if (d.predict(l + advise_ahead, ta_ids, 16)) t.advise_file(l + advise_ahead, ta_ids, advise_top);
            }
            // STRATA_HIT_PF: the arming first, so this layer's prefetch below goes out with its stamp (an ahead layer was
            // armed before its graph went out)
            static const bool hit_pf = std::getenv("STRATA_HIT_PF") &&
                                       std::getenv("STRATA_HIT_PF")[0] >= '1' && std::getenv("STRATA_HIT_PF")[0] <= '3';
            const bool arm_here = hit_graph && rdev && d.ahead_layer() != l;
            if (hit_pf && arm_here) t.hit_arm(l, rdev);
            if (mc.pf_b > 0 && !mc.cpu_only) {
                int t16[16];
                if (have_pred) t.prefetch(l, top16, 16);
                else if (d.predict(l, t16, 16)) {
                    for (int i = 0; i < 16; ++i) top16[i] = t16[i];
                    t.prefetch(l, top16, 16);
                }
                have_pred = false;
            }
            if (!hit_pf && arm_here) t.hit_arm(l, rdev);   // =3: the graph attn_router launches
            if (hit_fast > 0 && hit_fast < 3 && rdev && d.ahead_layer() == l) {
                bool want = true;
                for (int j = 0; hit_fast == 2 && want && j < top_k; ++j) want = top16[j] >= 0 && t.resident(l, top16[j]);
                if (want) t.spec_hits(l, d.ids_dev(), d.wts_dev(), d.batch_fn_dev(), rdev, d.cuda_stream());
            }
            if (dprof) { const double t1 = dp_now(); dp[1] += t1 - ta; ta = t1; }
            const float * fn = nullptr;
            if (!d.attn_router(l, ids1.data(), w1.data(), &fn)) { ferr = d.last_error(); return false; }
            if (dprof) { const double t1 = dp_now(); dp[2] += t1 - ta; ta = t1; }
            if (dec_rlog) {
                std::fprintf(dec_rlog, "%d", l);
                for (int j = 0; j < top_k; ++j) {
                    const int e = ids1[(size_t) j];
                    std::fprintf(dec_rlog, " %d:%d", e, e < 0 ? 9 : t.resident(l, e) ? 0 : t.in_arena(l, e) ? 1 : 2);
                }
                std::fputc('\n', dec_rlog);
                if (l + 1 == n_layer) std::fflush(dec_rlog);
            }
            if (file_pred) {
                for (int j = 0; j < top_k; ++j) {
                    const int e = ids1[(size_t) j];
                    if (e < 0 || t.resident(l, e) || t.in_arena(l, e)) continue;
                    ++fp_miss[0];
                    for (int k = 1; k <= kFP; ++k) {
                        if (l - k < 0) continue;
                        const int * pk = fp_ids.data() + ((size_t) (k - 1) * n_layer + (size_t) l) * 16;
                        ++fp_miss[k];
                        int at = 16;
                        for (int i = 0; i < 16; ++i) if (pk[i] == e) { at = i; break; }
                        if (at < 4) ++fp_hit[k][0];
                        if (at < 8) ++fp_hit[k][1];
                        if (at < 16) ++fp_hit[k][2];
                    }
                }
            }
            if (g_imat.on()) g_imat.add(l, 1, top_k, n_embd, fn, ids1.data(), TG);   // STRATA_IMATRIX_OUT
            // STRATA_ATTN_TAIL=2: the dense half's tail graph goes out from inside the tier, right after its card side
            if (attn_tail2 && rdev) t.set_after_gpu([&d, l] { d.queue_tail(l); });
            const bool tok_ok = rdev ? t.run_to_dev(l, ids1.data(), w1.data(), fn, rdev, x_dev_dec ? d.batch_fn_dev() : nullptr)
                                     : t.run(l, ids1.data(), w1.data(), fn, routed1.data());
            if (attn_tail2 && rdev) t.set_after_gpu(nullptr);
            if (!tok_ok) { ferr = "tier.run failed"; return false; }
            if (dprof) { const double t1 = dp_now(); dp[3] += t1 - ta; ta = t1; }
            const float * rsum = rdev ? nullptr : routed1.data();
            const bool loop_edge = d.loop_passes() > 1 && (l == d.loop_core_lo() - 1 || l == d.loop_core_hi() - 1);   // the next layer is not l + 1
            if (fuse_predict && mc.pf_b > 0 && !mc.cpu_only && l + 1 < stage_end && !loop_edge) {
                int t16[16];
                if (spec_top > 0 && spec_ahead > 0) {
                    int ahead[16 * 8];
                    const int na = std::max(0, std::min({spec_ahead, 8, stage_end - l - 2}));
                    if (!d.finish_predict_ahead(l, rsum, l + 1, t16, 16, na, ahead)) { ferr = d.last_error(); return false; }
                    if (dprof) { const double t1 = dp_now(); dp[4] += t1 - ta; ta = t1; }
                    if (spec_l1 && l + 1 < stage_end) t.spec_read(l + 1, t16, std::min(spec_top, 16));
                    for (int ai = 0; ai < na; ++ai)
                        if (l + 2 + ai < stage_end) t.spec_read(l + 2 + ai, ahead + ai * 16, std::min(spec_top, 16));
                    if (dprof) { const double t1 = dp_now(); dp[5] += t1 - ta; ta = t1; }
                } else {
                    const bool ahead = attn_ahead && !spec_l1 && d.can_attn_ahead();
                    if (hit_graph && ahead && rdev) t.hit_arm(l + 1, rdev);   // =3: before the graph goes out
                    if (!(ahead ? d.finish_predict_attn(l, rsum, l + 1, t16, 16) : d.finish_predict(l, rsum, l + 1, t16, 16))) {
                        ferr = d.last_error();
                        return false;
                    }
                    // STRATA_SPEC_L1=1 with STRATA_SPEC_AHEAD=0: the next layer's predicted file-tier experts straight
                    // from this graph's own prediction - no wider graph; the reads start now, after this layer's
                    // reads, and the next call cancels the guesses it does not route (STRATA_SPEC_CANCEL)
                    if (spec_l1 && spec_top > 0) t.spec_read(l + 1, t16, std::min(spec_top, 16));
                }
                for (int i = 0; i < 16; ++i) top16[i] = t16[i];
                have_pred = true;
            } else if (!d.finish(l, rsum)) { ferr = d.last_error(); return false; }
            if (dprof) { const double t1 = dp_now(); dp[4] += t1 - ta; ta = t1; }
            for (int j = 0; dump_dfly && j < 5; ++j) {
                if (l != df_layers[j]) continue;
                d.read_state(dm_x, dm_pre);
                if (j == 0 && dm_x.size() % (size_t) n_embd) { ferr = "STRATA_DUMP_DFLY2: state size"; return false; }
                df_row.insert(df_row.end(), dm_x.begin(), dm_x.end());
                df_row.insert(df_row.end(), dm_pre.begin(), dm_pre.end());   // the next layer's attention pre mix (hc floats)
                if (j == 4) {
                    const int32_t hc = (int32_t) (dm_x.size() / (size_t) n_embd);
                    std::fwrite(&dm_tok, 4, 1, dump_dfly);
                    std::fwrite(&dm_pos, 4, 1, dump_dfly);
                    std::fwrite(&hc, 4, 1, dump_dfly);
                    std::fwrite(df_row.data(), 4, df_row.size(), dump_dfly);
                }
            }
            for (int j = 0; dump_main && j < 3; ++j) {
                if (l != dm_layers[j]) continue;
                d.read_state(dm_x, dm_pre);
                const size_t HC = dm_x.size() / (size_t) n_embd;
                for (size_t h = 0; h < HC; ++h)
                    for (int64_t di = 0; di < n_embd; ++di) dm_row[(size_t) j * n_embd + di] += dm_x[h * n_embd + di] / (float) HC;
                if (j == 2) {
                    std::fwrite(&dm_tok, 4, 1, dump_main);
                    std::fwrite(&dm_pos, 4, 1, dump_main);
                    std::fwrite(dm_row.data(), 4, dm_row.size(), dump_main);
                }
            }
            return true;
        };
        int cur_st = 0;
        if (!ds41_layer_walk(pipe.dense(0), pipe.tier(0), n_layer, [&](int l) -> bool {
                const int st = ds41_stage_for_layer(pipe, l);
                if (pipe.enabled() && st != cur_st) {
                    if (!ds41_sync_stages(pipe, cur_st, st, 0, 1, ferr)) return false;
                    if (!ds41_begin_stage_continued(pipe, st, &tok, 1, pos, false, ferr)) return false;
                    cur_st = st;
                }
                return one_layer(l);
            }, ferr)) return false;
        if (dprof && ++dp_n % 64 == 0)
            std::fprintf(stderr, "decode step ms/token: begin %.2f predict %.2f attn_router %.2f tier %.2f finish %.2f spec %.2f (%ld steps)\n",
                         dp[0] / dp_n, dp[1] / dp_n, dp[2] / dp_n, dp[3] / dp_n, dp[4] / dp_n, dp[5] / dp_n, dp_n);
        return true;
    };
    // a few tokens in ONE dense pass (the dense weights - ~8 GB - read once for m tokens, not per token), the routed
    // experts token by token from the VRAM cache (run_to_dev into the pass's routed rows): --serve's short turns.
    // Row-batched matmuls: the same model, not the same bits as m single steps.
    double fd_dense = 0, fd_tier = 0, fd_logits = 0;   // prompt wall split (printed with the prompt line)
    std::vector<int> mids;
    std::vector<float> mw;
    auto pass_m = [&](const int * toks, int m, int pos, bool prefill) -> bool {
        mids.resize((size_t) m * top_k);
        mw.resize((size_t) m * top_k);
        double t0 = now_ms();
        if (!pipe.dense(0).begin(toks, m, pos)) { ferr = pipe.dense(0).last_error(); return false; }
        auto run_pm = [&](int l) -> bool {
            Ds41Dense & d = ds41_dense_for(pipe, l);
            Ds41MoeTier & tr = ds41_tier_for(pipe, l);
            float * rdev = (!mc.cpu_only && !std::getenv("STRATA_DEC_HOSTSUM")) ? d.routed_dev() : nullptr;
            const float * fn = nullptr;
            if (!d.attn_router(l, mids.data(), mw.data(), &fn, nullptr, prefill)) { ferr = d.last_error(); return false; }
            const double t1 = now_ms();
            fd_dense += t1 - t0;
            t0 = t1;
            if (g_imat.on()) g_imat.add(l, m, top_k, n_embd, fn, mids.data(), TG);   // STRATA_IMATRIX_OUT
            for (int ti = 0; ti < m; ++ti) {
                const bool ok = rdev ? tr.run_to_dev(l, mids.data() + (size_t) ti * top_k, mw.data() + (size_t) ti * top_k,
                                                     fn + (size_t) ti * n_embd, rdev + (size_t) ti * n_embd)
                                     : tr.run(l, mids.data() + (size_t) ti * top_k, mw.data() + (size_t) ti * top_k,
                                              fn + (size_t) ti * n_embd, routed1.data());
                if (!ok) { ferr = "tier.run failed"; return false; }
                if (!rdev) std::copy(routed1.begin(), routed1.end(), crouted_m.begin() + (size_t) ti * n_embd);
            }
            const double t2 = now_ms();
            fd_tier += t2 - t1;
            t0 = t2;
            if (!d.finish(l, rdev ? nullptr : crouted_m.data())) { ferr = d.last_error(); return false; }
            t0 = now_ms();
            return true;
        };
        // --loop-adapter: the looped walk, as step and the chunk path (a short serve turn's tokens get every core pass)
        int cur_st = 0;
        return ds41_layer_walk(pipe.dense(0), pipe.tier(0), n_layer, [&](int l) -> bool {
            const int st = ds41_stage_for_layer(pipe, l);
            if (pipe.enabled() && st != cur_st) {
                if (!ds41_sync_stages(pipe, cur_st, st, 0, m, ferr)) return false;
                if (!ds41_begin_stage_continued(pipe, st, toks, m, pos, false, ferr)) return false;
                cur_st = st;
            }
            return run_pm(l);
        }, ferr);
    };
    // pass_m + DSpark's main_hidden: vh[t * 3D + j * D ..] = the HC-mean of the state leaving layer dm_layers[j] (=
    // entering the DSpark target layer 37 + j) for pass token t (the STRATA_DUMP_MAIN math, token-major read_state);
    // vlog = the pass's m rows of logits.
    std::vector<float> vh, vlog, vx, vpre;
    std::vector<int> pv_pred, pv_rank;                 // D3 prefetch: per-token predictions, the ranked union
    std::vector<std::pair<int, int>> pv_score;
    double pv_ms[4] = {0, 0, 0, 0};   // pass_v split: dense (begin/attn_router/finish), tier, taps (read_state), logits
    long pv_n = 0, pv_tok = 0;
    // prefill (no default): true only for prompt rows. Verify passes (DSpark, prompt lookup) pass kVerifyPass, so the
    // opt-in fused prompt attention (STRATA_ATTN_FUSED_MIN_ROWS) can never run on them - ds41_attn::eligible needs it.
    constexpr bool kPromptPass = true, kVerifyPass = false;
    auto pass_v = [&](const int * toks, int m, int pos, bool prefill) -> bool {
        // D3 (the batched per-class verify tier) is the default: correct (bias-off verify-vs-prefill gate, near-ties
        // only) and faster (verify 167.6 -> ~100 ms/pass).  STRATA_TIER_BATCH=0 = the per-token run_to_dev path.
        static const bool no_tier_batch = [] { const char* v = std::getenv("STRATA_TIER_BATCH"); return v && v[0] == '0'; }();
        double tq = now_ms();
        auto lap = [&](int i) { const double t = dp_now(); pv_ms[i] += t - tq; tq = t; };
        ++pv_n; pv_tok += m;
        mids.resize((size_t) m * top_k);
        mw.resize((size_t) m * top_k);
        vh.assign((size_t) m * 3 * n_embd, 0.0f);
        if (!pipe.dense(0).begin(toks, m, pos)) { ferr = pipe.dense(0).last_error(); return false; }
        // D3 prefetch (STRATA_D3_PF = slots per layer, default 1, 0 = off): before each layer's attention, predict
        // every pass token's routing (predict_multi), rank the union (score 16 - rank, summed over tokens) and DMA the
        // likely misses into the prefetch slots on the prefetch stream - they land under the attention.  PCIe is the
        // wall (nsys: ~100 expert DMAs per verify pass, 1.4 s of a 4.2 s decode), so a wrong guess costs a full blob:
        // docs prompt, same text: slots 0/1/2/3/6 -> verify 104.4/101.7/104.5/111.1/124.1 ms (precision 40% at 1).
        // Its row cap stays 8 (the old kMaxMulti, i.e. the passes it was measured on): since kMaxMulti 16 a 9-16-row
        // pass is ONE tier call too, but it ran without the prefetch before and still does (a separate experiment).
        static const int d3_pf = std::getenv("STRATA_D3_PF") ? std::atoi(std::getenv("STRATA_D3_PF")) : 1;
        static const bool passv_fpred = std::getenv("STRATA_PASSV_FPRED") && std::getenv("STRATA_PASSV_FPRED")[0] == '1';
        constexpr int kD3PfRows = 8;
        static_assert(kD3PfRows <= Ds41MoeTier::kMaxMulti, "the prefetch is consumed by ONE tier call per layer");
        bool pv_pred_ready = false;
        auto pv_layer = [&](int l) -> bool {
            Ds41Dense & d = ds41_dense_for(pipe, l);
            Ds41MoeTier & tr = ds41_tier_for(pipe, l);
            const int stage_end = (int) pipe.layer_hi(ds41_stage_for_layer(pipe, l));
            float * rdev = (!mc.cpu_only && !std::getenv("STRATA_DEC_HOSTSUM")) ? d.routed_dev() : nullptr;
            const bool pf_now = rdev && !no_tier_batch && d3_pf > 0 && m <= kD3PfRows;
            if (pf_now) {
                pv_pred.resize((size_t) m * 16);
                const bool have_pred = pv_pred_ready || d.predict_multi(l, pv_pred.data());
                pv_pred_ready = false;
                if (have_pred) {
                    pv_score.clear();
                    for (int t = 0; t < m; ++t)
                        for (int i = 0; i < 16; ++i) {
                            const int e = pv_pred[(size_t) t * 16 + i];
                            if (e < 0) continue;
                            auto it = std::find_if(pv_score.begin(), pv_score.end(), [&](const std::pair<int, int> & p) { return p.first == e; });
                            if (it == pv_score.end()) pv_score.push_back({ e, 16 - i }); else it->second += 16 - i;
                        }
                    std::stable_sort(pv_score.begin(), pv_score.end(), [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.second > b.second; });
                    pv_rank.clear();
                    for (const auto & p : pv_score) pv_rank.push_back(p.first);
                    tr.prefetch_multi(l, pv_rank.data(), (int) pv_rank.size(), d3_pf);
                }
            } else {
                pv_pred_ready = false;
            }
            // D3 speculative NVMe reads (STRATA_D3_SPEC=n, default 0 = off; STRATA_D3_SPEC_AHEAD=k, default 2): the
            // pass's routing for layer l+k predicted from the state entering l (predict_multi, bias included), its
            // union ranked as above, and the NVMe-tier experts among the top n read into the stash by background
            // readers while layers l..l+k-1 run - the verify pass otherwise waits on them (nsys x0.5: pthread_join
            // 7.9 ms/token on the decode thread).  A wrong guess costs SSD bandwidth only.
            static const int d3_spec = std::getenv("STRATA_D3_SPEC") ? std::atoi(std::getenv("STRATA_D3_SPEC")) : 0;
            static const int d3_spec_ahead = std::getenv("STRATA_D3_SPEC_AHEAD") ? std::atoi(std::getenv("STRATA_D3_SPEC_AHEAD")) : 2;
            // STRATA_D3_SPEC_SRC=la2 (needs STRATA_LA2=1): the guesses come from layer l's own attention graph instead
            // (o_la2: l+2's router on l's FFN input, read back with l's routing), so the separate predict_multi graph
            // per layer - the cost that made D3_SPEC flat on 27 Oct - goes away; the reads issue after attn_router(l).
            static const bool d3_src_la2 = [] { const char* v = std::getenv("STRATA_D3_SPEC_SRC"); return v && std::string(v) == "la2"; }();
            if (!d3_src_la2 && rdev && !no_tier_batch && d3_spec > 0 && m <= Ds41MoeTier::kMaxMulti && l + d3_spec_ahead < stage_end) {
                pv_pred.resize((size_t) m * 16);
                if (d.predict_multi(l + d3_spec_ahead, pv_pred.data())) {
                    pv_score.clear();
                    for (int t = 0; t < m; ++t)
                        for (int i = 0; i < 16; ++i) {
                            const int e = pv_pred[(size_t) t * 16 + i];
                            if (e < 0) continue;
                            auto it = std::find_if(pv_score.begin(), pv_score.end(), [&](const std::pair<int, int> & q) { return q.first == e; });
                            if (it == pv_score.end()) pv_score.push_back({ e, 16 - i }); else it->second += 16 - i;
                        }
                    std::stable_sort(pv_score.begin(), pv_score.end(), [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.second > b.second; });
                    pv_rank.clear();
                    for (const auto & q : pv_score) pv_rank.push_back(q.first);
                    tr.spec_read(l + d3_spec_ahead, pv_rank.data(), std::min(d3_spec, (int) pv_rank.size()), true);
                }
            }
            const float * fn = nullptr;
            if (!d.attn_router(l, mids.data(), mw.data(), &fn, nullptr, prefill)) { ferr = d.last_error(); return false; }
            lap(0);
            if (d3_src_la2 && rdev && !no_tier_batch && d3_spec > 0 && m <= Ds41MoeTier::kMaxMulti && l + 2 < stage_end) {
                if (const int * la2 = d.lookahead2_ids()) {
                    // only the NVMe-tier experts among the pass tokens' guesses, scored W - rank summed over the tokens
                    // (a per-expert array: O(tokens x W)), the best D3_SPEC of them read per layer - the drive serves
                    // one blob at a time, so a wide budget queues guesses in front of real misses
                    const int W = d.lookahead2_width();
                    static std::vector<int> la2_sc;
                    static std::vector<int> la2_touch;
                    if ((int) la2_sc.size() < (int) TG.n_experts) la2_sc.assign((size_t) (int) TG.n_experts, 0);
                    la2_touch.clear();
                    for (int t = 0; t < m; ++t)
                        for (int i = 0; i < W; ++i) {
                            const int e = la2[(size_t) t * W + i];
                            if (e < 0 || e >= (int) TG.n_experts) continue;
                            if (la2_sc[(size_t) e] == 0) {
                                if (tr.resident(l + 2, e) || tr.in_arena(l + 2, e)) { la2_sc[(size_t) e] = -1; la2_touch.push_back(e); continue; }
                                la2_touch.push_back(e);
                            }
                            if (la2_sc[(size_t) e] >= 0) la2_sc[(size_t) e] += W - i;
                        }
                    pv_rank.clear();
                    for (int e : la2_touch) if (la2_sc[(size_t) e] > 0) pv_rank.push_back(e);
                    const int nb = std::min(d3_spec, (int) pv_rank.size());
                    std::partial_sort(pv_rank.begin(), pv_rank.begin() + nb, pv_rank.end(),
                                      [&](int a, int b) { return la2_sc[(size_t) a] != la2_sc[(size_t) b] ? la2_sc[(size_t) a] > la2_sc[(size_t) b] : a < b; });
                    pv_rank.resize((size_t) nb);
                    for (int e : la2_touch) la2_sc[(size_t) e] = 0;
                    if (!pv_rank.empty()) tr.spec_read(l + 2, pv_rank.data(), (int) pv_rank.size(), true);
                }
            }
            // STRATA_LOOKAHEAD (after Project Maya; ported from c7896e3d9 for STRATA_P2P): attn_router(l) also gave layer
            // l+1's guessed top 16 per pass token (o_la: l+1's router on l's FFN input, ~96% of the real top-6 inside it on
            // 25 Oct).  STRATA_PRED_STAT=1 scores the previous layer's guess at THIS layer ([lookahead] line).  =2: layer
            // l+1's guessed NVMe-tier experts are read now, under this layer's tier call (spec_read - with STRATA_P2P into the
            // VRAM stash, so a wrong guess costs drive time only).  Budget: guess ranks below STRATA_LA_SPEC_RANK (default 6),
            // ranked by the union score over the pass tokens, at most STRATA_LA_SPEC per layer (default 2).
            {
                static const int la_mode = std::getenv("STRATA_LOOKAHEAD") ? std::atoi(std::getenv("STRATA_LOOKAHEAD")) : 0;
                static const int la_spec = std::getenv("STRATA_LA_SPEC") ? std::atoi(std::getenv("STRATA_LA_SPEC")) : 2;
                static const int la_rank = std::getenv("STRATA_LA_SPEC_RANK") ? std::max(1, std::min(16, std::atoi(std::getenv("STRATA_LA_SPEC_RANK")))) : 6;
                static std::vector<int> la_prev;
                static int la_prev_layer = -2, la_prev_m = 0;
                // STRATA_PRED_STAT coverage: each REAL file-tier pick of this layer, against the previous layer's guess
                // (any of 16 / within la_rank) and against what was actually sent to spec_read for this layer
                static std::vector<int32_t> la_sent;   // experts sent for layer la_sent_layer
                static int la_sent_layer = -2;
                static long cv_file = 0, cv_g16 = 0, cv_grank = 0, cv_sent = 0, cv_calls = 0, cv_cands = 0, cv_issued = 0, cv_nola = 0;
                if (la_mode >= 2 && std::getenv("STRATA_PRED_STAT")) {
                    const bool have = la_prev_layer == l - 1 && la_prev_m == m;
                    std::vector<int> seen;
                    for (int t = 0; t < m; ++t)
                        for (int k = 0; k < top_k; ++k) {
                            const int e = mids[(size_t) t * top_k + k];
                            if (e < 0 || tr.resident(l, e) || tr.in_arena(l, e)) continue;
                            if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;   // once per expert (the tier reads it once)
                            seen.push_back(e);
                            ++cv_file;
                            if (!have) { ++cv_nola; continue; }
                            bool g16 = false, gr = false;
                            for (int u = 0; u < m && !(g16 && gr); ++u)
                                for (int i = 0; i < 16; ++i)
                                    if (la_prev[(size_t) u * 16 + i] == e) { g16 = true; if (i < la_rank) gr = true; }
                            cv_g16 += g16; cv_grank += gr;
                            if (la_sent_layer == l && std::find(la_sent.begin(), la_sent.end(), e) != la_sent.end()) ++cv_sent;
                        }
                    if (++cv_calls % 640 == 0)
                        std::fprintf(stderr, "[la-cover] %ld layer calls: %ld real file-tier picks (%ld with no guess) | guessed in top 16 %.1f%%, "
                                     "in top %d %.1f%%, SENT %.1f%% | candidates %ld, sent %ld\n", cv_calls, cv_file, cv_nola,
                                     cv_file ? 100.0 * cv_g16 / cv_file : 0.0, la_rank, cv_file ? 100.0 * cv_grank / cv_file : 0.0,
                                     cv_file ? 100.0 * cv_sent / cv_file : 0.0, cv_cands, cv_issued);
                }
                if (la_mode > 0 && std::getenv("STRATA_PRED_STAT") && la_prev_layer == l - 1 && la_prev_m == m) {
                    static double ls_rank[16] = {}, ls_rec[3] = {};
                    static long ls_tok = 0, ls_calls = 0;
                    for (int t = 0; t < m; ++t) {
                        const int * act = mids.data() + (size_t) t * top_k;
                        const int * pr = la_prev.data() + (size_t) t * 16;
                        auto in_act = [&](int e) { for (int k = 0; k < top_k; ++k) if (act[k] == e) return true; return false; };
                        int hit = 0;
                        for (int r = 0; r < 16; ++r) {
                            const bool h = in_act(pr[r]);
                            ls_rank[r] += h; hit += h;
                            if (r == 5) ls_rec[0] += (double) hit / top_k;
                            if (r == 7) ls_rec[1] += (double) hit / top_k;
                        }
                        ls_rec[2] += (double) hit / top_k;
                        ++ls_tok;
                    }
                    if (++ls_calls % 640 == 0) {
                        std::fprintf(stderr, "[lookahead] %ld tokens x layers: rank hit %%:", ls_tok);
                        for (int r = 0; r < 10; ++r) std::fprintf(stderr, " %.0f", 100.0 * ls_rank[r] / ls_tok);
                        std::fprintf(stderr, " | recall of the real top-%d in guess top-6 %.1f%%, top-8 %.1f%%, top-16 %.1f%%\n", (int) top_k,
                                     100.0 * ls_rec[0] / ls_tok, 100.0 * ls_rec[1] / ls_tok, 100.0 * ls_rec[2] / ls_tok);
                    }
                }
                if (const int * la = la_mode > 0 ? d.lookahead_ids() : nullptr) {
                    la_prev.assign(la, la + (size_t) m * 16);
                    la_prev_layer = l; la_prev_m = m;
                    if (la_mode >= 2 && la_spec > 0 && l + 1 < stage_end && m <= Ds41MoeTier::kMaxMulti) {
                        Ds41MoeTier & tn = ds41_tier_for(pipe, l + 1);
                        std::vector<std::pair<int, int>> sc;   // (expert, union score) of the NVMe-tier guesses
                        for (int t = 0; t < m; ++t)
                            for (int i = 0; i < la_rank; ++i) {
                                const int e = la[(size_t) t * 16 + i];
                                if (e < 0 || tn.resident(l + 1, e) || tn.in_arena(l + 1, e)) continue;
                                auto it = std::find_if(sc.begin(), sc.end(), [&](const std::pair<int, int> & q) { return q.first == e; });
                                if (it == sc.end()) sc.push_back({ e, 16 - i }); else it->second += 16 - i;
                            }
                        cv_cands += (long) sc.size();
                        la_sent.clear();
                        la_sent_layer = l + 1;
                        if (!sc.empty()) {
                            std::stable_sort(sc.begin(), sc.end(), [](const std::pair<int, int> & x, const std::pair<int, int> & y) { return x.second > y.second; });
                            std::vector<int32_t> rk;
                            for (const auto & q : sc) rk.push_back(q.first);
                            const int ns = std::min(la_spec, (int) rk.size());
                            la_sent.assign(rk.begin(), rk.begin() + ns);
                            cv_issued += ns;
                            tn.spec_read(l + 1, rk.data(), ns, true);
                        }
                        // STRATA_LA_ARENA=1 (STRATA_P2P): the guessed ARENA experts of layer l+1 too, NVMe -> VRAM, so the tier
                        // runs them on the card instead of the CPU pool / a PCIe copy (both read the blob over the host RAM
                        // bus, the wall).  Own budget: STRATA_LA_ARENA_SPEC per layer (default 2), the same guess ranks.
                        static const bool la_arena = std::getenv("STRATA_LA_ARENA") && std::atoi(std::getenv("STRATA_LA_ARENA")) != 0;
                        static const int la_arena_spec = std::getenv("STRATA_LA_ARENA_SPEC") ? std::atoi(std::getenv("STRATA_LA_ARENA_SPEC")) : 2;
                        if (la_arena && la_arena_spec > 0) {
                            std::vector<std::pair<int, int>> sa;
                            for (int t = 0; t < m; ++t)
                                for (int i = 0; i < la_rank; ++i) {
                                    const int e = la[(size_t) t * 16 + i];
                                    if (e < 0 || tn.resident(l + 1, e) || !tn.in_arena(l + 1, e)) continue;
                                    auto it = std::find_if(sa.begin(), sa.end(), [&](const std::pair<int, int> & q) { return q.first == e; });
                                    if (it == sa.end()) sa.push_back({ e, 16 - i }); else it->second += 16 - i;
                                }
                            if (!sa.empty()) {
                                std::stable_sort(sa.begin(), sa.end(), [](const std::pair<int, int> & x, const std::pair<int, int> & y) { return x.second > y.second; });
                                std::vector<int32_t> ra;
                                for (const auto & q : sa) ra.push_back(q.first);
                                tn.spec_read_any(l + 1, ra.data(), std::min(la_arena_spec, (int) ra.size()));
                            }
                        }
                    }
                } else la_prev_layer = -2;
            }
            // STRATA_IMATRIX_OUT=<file> (measurement only, outputs unchanged): per (layer, expert), the sum of x^2 over every
            // input channel of the tokens routed to it (x = the experts' input row) and the token count - the gate/up
            // importance matrix --build-shadow can weight its scale search with (STRATA_SHADOW_IMATRIX).  Decode-side passes
            // only (verify + prompts <= 768 tokens).  Written at exit: "X41IMAT1", i32 n_layers, n_experts, n_embd, then per
            // (layer, expert) with a count: i32 layer, i32 expert, f64 count, f32[n_embd] sums.
            if (g_imat.on()) g_imat.add(l, m, top_k, n_embd, fn, mids.data(), TG);
            if (rdev && !no_tier_batch) {
                // D3: ONE batched per-class tier call for the pass's m tokens (the union of their experts is served
                // once), not m run_to_dev calls.  Split at Ds41MoeTier::kMaxMulti (16: a depth-4 pass and a 16-row
                // lookup verify / prompt pass are one call each).
                constexpr int kMM = Ds41MoeTier::kMaxMulti;
                for (int off = 0; off < m; off += kMM) {
                    const int chunk = std::min(kMM, m - off);
                    if (!tr.run_multi_to_dev(l, chunk, mids.data() + (size_t) off * top_k, mw.data() + (size_t) off * top_k,
                                               fn + (size_t) off * n_embd, rdev + (size_t) off * n_embd)) {
                        ferr = "tier.run_multi_to_dev failed"; return false;
                    }
                }
            } else {
                for (int t = 0; t < m; ++t) {
                    const bool ok = rdev ? tr.run_to_dev(l, mids.data() + (size_t) t * top_k, mw.data() + (size_t) t * top_k,
                                                            fn + (size_t) t * n_embd, rdev + (size_t) t * n_embd)
                                          : tr.run(l, mids.data() + (size_t) t * top_k, mw.data() + (size_t) t * top_k,
                                                     fn + (size_t) t * n_embd, routed1.data());
                    if (!ok) { ferr = "tier.run failed"; return false; }
                    if (!rdev) std::copy(routed1.begin(), routed1.end(), crouted_m.begin() + (size_t) t * n_embd);
                }
            }
            lap(1);
            const bool pv_loop_edge = d.loop_passes() > 1 && (l == d.loop_core_lo() - 1 || l == d.loop_core_hi() - 1);   // next != l + 1
            if (passv_fpred && pf_now && l + 1 < stage_end && !pv_loop_edge) {
                pv_pred.resize((size_t) m * 16);
                if (!d.finish_predict_multi(l, rdev ? nullptr : crouted_m.data(), l + 1, pv_pred.data())) { ferr = d.last_error(); return false; }
                pv_pred_ready = true;
            } else {
                if (!d.finish(l, rdev ? nullptr : crouted_m.data())) { ferr = d.last_error(); return false; }
            }
            lap(0);
            // STRATA_DFLY2 (one-shot) reads the trunk's caches, not DSpark's main_hidden: no taps
            static const bool dfly_on = !a.serve && std::getenv("STRATA_DFLY2") && *std::getenv("STRATA_DFLY2");
            for (int j = 0; j < 3 && !dfly_on; ++j) {
                if (l != dm_layers[j]) continue;
                if (!d.read_state(vx, vpre)) { ferr = d.last_error(); return false; }
                const size_t HC = vx.size() / ((size_t) m * n_embd);
                for (int t = 0; t < m; ++t)
                    for (size_t h = 0; h < HC; ++h) {
                        const float * xs = vx.data() + ((size_t) t * HC + h) * n_embd;
                        float * dst = vh.data() + (size_t) t * 3 * n_embd + (size_t) j * n_embd;
                        for (int64_t d = 0; d < n_embd; ++d) dst[d] += xs[d] / (float) HC;
                    }
                lap(2);
            }
            return true;
        };
        // --loop-adapter: the looped walk (the core runs T times; the taps at 36-38 are past it, so they read the
        // coda's state as in stock).  Rejected drafts leave nothing behind in the loop's extra rings: core layers
        // write only window rings, slotted by position with RAW = SWA + 16 spare rows, as the stock ones.
        int cur_st = 0;
        if (!ds41_layer_walk(pipe.dense(0), pipe.tier(0), n_layer, [&](int l) -> bool {
                const int st = ds41_stage_for_layer(pipe, l);
                if (pipe.enabled() && st != cur_st) {
                    pv_pred_ready = false;
                    if (!ds41_sync_stages(pipe, cur_st, st, 0, m, ferr)) return false;
                    if (!ds41_begin_stage_continued(pipe, st, toks, m, pos, false, ferr)) return false;
                    cur_st = st;
                }
                return pv_layer(l);
            }, ferr)) return false;
        vlog.resize((size_t) m * nv);
        if (!head_logits(0, m, vlog.data())) return false;
        lap(3);
        if (dprof && pv_n % 16 == 0)
            std::fprintf(stderr, "verify pass ms/token: dense %.2f tier %.2f taps %.2f logits %.2f (%ld passes, %ld tokens)\n",
                         pv_ms[0] / pv_tok, pv_ms[1] / pv_tok, pv_ms[2] / pv_tok, pv_ms[3] / pv_tok, pv_n, pv_tok);
        return true;
    };
    const int NP = std::max(1, a.prefill_chunk);
    const int SB = std::max(1, S);                 // the dense sub-batch size
    std::vector<int> cids((size_t) NP * top_k);
    std::vector<float> cw((size_t) NP * top_k), crouted((size_t) NP * n_embd), clog;
    const bool routed_host = std::getenv("STRATA_ROUTED_HOST") != nullptr;
    // STRATA_WIDE_PROMPT=1 (opt-in): wide layer-major prompt batches.  A batch column costs ~0.36 MiB of VRAM instead of
    // ~0.72 (the dense half keeps the FFN's hc state in x_state and the MoE input on the card; the tier reads it there
    // and holds only the buffers it uses: Ds41MoeTier::run_chunk_xdev), so --prompt-batch can be ~2x wider, and every
    // batch is one tier call per layer (each call sweeps the layer's experts once).  Batches are whole sub-batches and
    // never end inside the enc-skip replay window (either would run layers 20-39 for an extra batch).  Same kernels and
    // sums per token: the last logits are the narrow batch's bits.
    const bool wide = std::getenv("STRATA_WIDE_PROMPT") && std::atoi(std::getenv("STRATA_WIDE_PROMPT")) != 0;
    // TEST HOOK (S4a): STRATA_EXL3_PROMPT_VERIFY=1 runs prompt rows through the verify window (run_multi_to_dev) - the
    // EXL3-capable expert kernel - because the prompt GEMM refuses an EXL3 expert until S4b lands.  Off = unchanged.
    static const bool x3_prompt_verify = [] {
        const char* v = std::getenv("STRATA_EXL3_PROMPT_VERIFY");
        return v && v[0] != '0';
    }();
    if (wide && (routed_host || mc.cpu_only || pipe.enabled() || !tier.chunk_xdev_ok())) {
        // the dense half no longer copies the MoE input to the host, so a host-row tier call would read stale rows
        std::fprintf(stderr, "ds41_generate: STRATA_WIDE_PROMPT needs one GPU stage with a GPU tier, no remote helper "
                             "card and no STRATA_ROUTED_HOST\n");
        return 2;
    }
    if (wide && PB > 1) std::fprintf(stderr, "wide prompt: on (batch columns ~0.36 MiB, one tier call per layer and batch)\n");
    std::vector<float> brouted;                    // the layer-major path's routed sums (n_embd * B)
    if (PB > 0 && !wide) brouted.resize((size_t) n_embd * (size_t) PB);
    // a single run_chunk call streams layer l's experts once for its n tokens; the card's chunk buffers (dominated by
    // c_parts = n * top_k * n_embd * 4) must fit ~1 GiB, so a larger batch is run in pieces (each streams once again)
    // budget 3 GB by default (STRATA_CHUNK_BUDGET_GB): at B=8192 the old 1 GB cap split every layer into 2 pieces and each
    // piece re-uploaded the whole layer over PCIe (1.97M vs 0.98M expert copies); the prompt has ~12 GiB of VRAM free
    // (the VRAM expert cache is only seeded after the prompt, from the memory measured then)
    const double chunk_budget = std::getenv("STRATA_CHUNK_BUDGET_GB") ? std::atof(std::getenv("STRATA_CHUNK_BUDGET_GB")) * 1e9 : 3.0e9;
    const int piece = wide ? std::max(1, PB)   // wide: the batch width was sized for its whole tier call
                           : (int) std::max<int64_t>(1, (int64_t) chunk_budget / std::max<int64_t>(1, (int64_t) n_embd * 4 * (top_k + 3)));
    // the prompt ids[0, n) at positions pos0..: last_logits = the last row; all_logits (if given) every row
    std::vector<float> last_logits((size_t) nv);
    // the deferred VRAM seed after a prompt: the prompt's buffers go back, the cache opens into the free space, and the
    // decode biases (route bias + file penalty) switch on.  Returns the free GiB measured (for the log).
    double seed_free = 0, seed_gib = 0, seed_s = 0;
    double seed_budget = -1, seed_used = 0;   // stage 0's WDDM local-memory budget / this process's use (GiB; -1 = unknown)
    // STRATA_SERVE_RESEED_FIXED=1 (opt-in, --serve): a seed after the first (the re-seed after a prompt that released the
    // cache) opens the cache at the first seed's slot GiB minus STRATA_SERVE_RESEED_PAD_GIB (default 0.5: the process
    // grows ~0.32 GiB at its first long prompt and then stays), rounded down to 1/16 GiB - not at the free VRAM measured
    // then, which moves by a few slots with the idle time before it.  The measured free VRAM minus the margin still caps
    // it; a seed under the target says so (that seed is not reproducible).
    std::vector<double> first_seed_gib;   // per stage; -1 = no seed yet
    // STRATA_DSPARK=<sidecar> (one-shot, greedy): DSpark speculative decoding - the checkpoint's mtp.0-2 draft stack
    // (ds41_dspark) drafts STRATA_DSPARK_DEPTH (default 4, <= 5) tokens, one dense pass verifies them (pass_v).  The
    // drafter loads here, before the VRAM expert cache measures the free memory, so the cache sizes around it.
    // --serve: STRATA_SERVE_DSPARK=<sidecar> (opt-in) - speculative SAMPLING (spec_accept), same output distribution
    const char * dsp_path = a.serve ? std::getenv("STRATA_SERVE_DSPARK") : std::getenv("STRATA_DSPARK");
    if (dsp_path && !*dsp_path) dsp_path = nullptr;   // an empty value means off (issue #53)
    if (a.serve && dsp_path && (!defer_vram || S < 17)) {
        std::fprintf(stderr, "serve: STRATA_SERVE_DSPARK needs the GPU layer-major prompt path - DSpark off\n");
        dsp_path = nullptr;
    }
#if defined(DS41_HAVE_DSPARK)
    std::unique_ptr<Ds41DSpark> dsp;
    // STRATA_DFLY2=<sidecar> (one-shot, greedy, one GPU stage, the head on the trunk's card): the DFly2 block drafter
    // (ds41_dfly2, AngelSpec dfly2-b6) in DSpark's place - it reads the trunk's own caches (window rings of layers
    // 28/32/36, layer 20's compressed KV, their indexer picks) and final hidden, so it has no window to seed.
    const char * dfly_path = a.serve ? nullptr : std::getenv("STRATA_DFLY2");
    if (dfly_path && !*dfly_path) dfly_path = nullptr;
    if (dfly_path && dsp_path) { std::fprintf(stderr, "ds41_generate: STRATA_DFLY2 and STRATA_DSPARK are exclusive\n"); return 2; }
    std::unique_ptr<Ds41DFly2> dfly;
#else
    const char * dfly_path = nullptr;
#endif
    // --loop-adapter: DSpark verifies through the looped walk (pass_v), so it stays on (its drafter was trained on stock
    // hiddens: lower acceptance, same output).  DFly2 reads core-layer rings (28 / 32) that the loop keeps per pass: off.
    if (!a.loop_adapter.empty() && dfly_path) {
        std::fprintf(stderr, "loop: --loop-adapter - DFly2 speculative decoding off\n");
        dfly_path = nullptr;
    }
    if (!a.loop_adapter.empty() && dsp_path) std::fprintf(stderr, "loop: --loop-adapter with DSpark (looped verify passes)\n");
    auto open_cache = [&]() -> bool {
        const double toc = now_ms();
        for (int st = 0; st < pipe.n_stages(); ++st) pipe.dense(st).release_pass();
        if (std::getenv("STRATA_SEED_LOG")) std::fprintf(stderr, "seed: release_pass %.0f ms\n", now_ms() - toc);
#if defined(DS41_HAVE_DSPARK)
        if (dfly_path && !dfly) {
            if (pipe.enabled()) { err = "STRATA_DFLY2 needs one GPU stage (no layer split)"; return false; }
            Ds41DFly2Config fc;
            fc.backend = dense.backend();
            fc.sidecar = dfly_path;
            fc.main_gguf = a.model;
            // the head on another card (STRATA_REMOTE_HEAD): the drafter loads its own copy (~0.7 GB) beside the caches
            fc.shared_head = pipe.head_offload() ? nullptr : dense.weight("output.weight");
            fc.shared_out_norm = pipe.head_offload() ? nullptr : dense.weight("output_norm.weight");
            dfly = std::make_unique<Ds41DFly2>();
            const double ti = now_ms();
            if (!dfly->init(fc, err)) { err = "DFly2 init: " + err; dfly.reset(); return false; }
            std::fprintf(stderr, "\nDFly2: %s, %.2f GB of weights on the card (%.1f s)", dfly_path, dfly->weight_bytes() / 1e9,
                         (now_ms() - ti) / 1000.0);
        }
        if (dsp_path && !dsp) {
            Ds41DSparkConfig sc;
            // Layer split: the trunk head (shared output.weight) lives on the last stage; DSpark must run there too.
            sc.backend = dense.backend();
            if (pipe.head_offload()) sc.cuda_device = pipe.head->cuda_device;
            sc.sidecar = dsp_path;
            sc.main_gguf = a.model;
            sc.max_append = 16;
            if (!std::getenv("STRATA_DSPARK_OWN_HEAD")) sc.shared_head = dense.weight("output.weight");   // -0.7 GB
#ifdef STRATA_ENABLE_CUDA
            if (pipe.head_offload()) cudaSetDevice(pipe.head->cuda_device);
            else if (pipe.enabled()) cudaSetDevice(pipe.stages[(size_t) (pipe.n_stages() - 1)].cuda_device);
            // STRATA_DSPARK_DEVICE=<cuda ordinal>: the drafter on its own card (e.g. a second, slower GPU beside the
            // trunk - the main card keeps its VRAM for experts).  It takes host rows in and gives ids back, so only its
            // output head (a copy, ~0.7 GB) moves with it; leave that card room (--remote-reserve-gib with --remote-device).
            static ggml_backend_t dsp_be = nullptr;
            if (const char* dd = std::getenv("STRATA_DSPARK_DEVICE"); dd && *dd && !pipe.enabled()) {
                const int dv = std::atoi(dd);
                int ndev = 0;
                cudaGetDeviceCount(&ndev);
                if (dv >= 1 && dv < ndev) {
                    if (!dsp_be) dsp_be = ggml_backend_cuda_init(dv);
                    if (dsp_be) {
                        sc.backend = dsp_be;
                        sc.cuda_device = dv;
                        sc.shared_head = nullptr;
                        sc.restore_device = true;
                        cudaSetDevice(dv);
                        std::fprintf(stderr, "DSpark: on CUDA device %d (STRATA_DSPARK_DEVICE)\n", dv);
                    }
                } else {
                    std::fprintf(stderr, "DSpark: STRATA_DSPARK_DEVICE=%s is not a second visible card - on the trunk's\n", dd);
                }
            }
#endif
            dsp = std::make_unique<Ds41DSpark>();
            const double ti = now_ms();
            const bool dsp_ok = dsp->init(sc, err);
#ifdef STRATA_ENABLE_CUDA
            if (sc.restore_device) cudaSetDevice(0);   // the trunk's card (no layer split on this path)
#endif
            if (!dsp_ok) {
                if (a.serve) {
                    std::fprintf(stderr, "serve: DSpark disabled (%s) — decoding without drafts\n", err.c_str());
                    dsp.reset();
                    dsp_path = nullptr;   // off for the run: no DSpark tail to feed, no retry each request (#53)
                } else {
                    err = "DSpark init: " + err;
                    return false;
                }
            } else {
                std::fprintf(stderr, "\nDSpark: %s, %.2f GB of weights on the card (%.1f s)", dsp_path, dsp->weight_bytes() / 1e9,
                             (now_ms() - ti) / 1000.0);
            }
        }
#endif
        const double min_gib = 0.25;
        const bool explicit_slots = a.slots > 0;
        static const bool reseed_fixed = a.serve && std::getenv("STRATA_SERVE_RESEED_FIXED") &&
                                         std::getenv("STRATA_SERVE_RESEED_FIXED")[0] == '1';
        static const double reseed_pad = std::getenv("STRATA_SERVE_RESEED_PAD_GIB") ? std::atof(std::getenv("STRATA_SERVE_RESEED_PAD_GIB")) : 0.5;
        const double ts = now_ms();
        for (int st = 0; st < pipe.n_stages(); ++st) {
            ggml_backend_t st_be = pipe.stages[(size_t) st].backend;
#ifdef STRATA_ENABLE_CUDA
            cudaSetDevice(pipe.stages[(size_t) st].cuda_device);
#endif
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(st_be), &fr, &tot);
            const double free_gib = fr / 1073741824.0;
            seed_gib = std::max(0.0, ((double) fr - a.vram_margin_gib * 1073741824.0) / 1073741824.0);
            if (st == 0) seed_free = free_gib;
            if (reseed_fixed && !explicit_slots) {
                if ((int) first_seed_gib.size() <= st) first_seed_gib.resize((size_t) st + 1, -1.0);
                double & f0 = first_seed_gib[(size_t) st];
                if (f0 < 0) {
                    f0 = seed_gib;
                } else {
                    const double want = std::max(0.0, std::floor((f0 - reseed_pad) * 16.0) / 16.0);
                    if (seed_gib >= want) seed_gib = want;
                    else std::fprintf(stderr, "serve: re-seed: stage %d has %.3f GiB for slots, under the fixed %.3f GiB - "
                                      "this seed follows the free VRAM (not reproducible)\n", st, seed_gib, want);
                }
            }
#ifdef STRATA_ENABLE_CUDA
            // Windows, STRATA_SEED_LOG: also the budget WDDM gives this process (DXGI, local segment).  It is NOT a safe
            // cap: 2026-10-22 (RTX 5090, desktop apps holding ~2 GiB) it read 30.68 GiB with 9.18 GiB used, and a margin-1
            // seed (20.50 GiB of slots, inside that budget) still had 320-384 MiB of the engine's allocations (and
            // ~600 MiB of other programs') moved to system memory - every GPU phase ran 18-37 % slower than with
            // --vram-margin 2 or 3, and two equal runs differed by 8 %.  A budget cap of budget - used - 0.25 GiB did not
            // shrink the cache; the free-VRAM margin is what keeps it in the card.
            static const bool want_budget = std::getenv("STRATA_SEED_LOG") != nullptr;
            if (want_budget) {
                cudaDeviceProp dp{};
                uint64_t bud = 0, use = 0;
                std::string why;
                if (cudaGetDeviceProperties(&dp, pipe.stages[(size_t) st].cuda_device) == cudaSuccess &&
                    strata::platform::gpu_local_memory_budget(dp.luid, bud, use, why)) {
                    if (st == 0) { seed_budget = bud / 1073741824.0; seed_used = use / 1073741824.0; }
                } else {
                    (void) cudaGetLastError();
                }
            }
#endif
            const bool cache_room = explicit_slots || seed_gib >= min_gib;
            Ds41MoeTier & stier = pipe.tier(st);
            stier.set_cache_enabled(cache_room);
            stier.set_slot_gib(explicit_slots ? 0.0 : seed_gib);
            auto sub = filter_ranked_layers(ranked, pipe.layer_lo(st), pipe.layer_hi(st));
            if (!cache_room)
                std::fprintf(stderr, "serve: stage %d VRAM %.2f GiB free - no room for the expert cache\n", st, free_gib);
            if (!stier.seed_from_ranked(sub, err)) {
                if (cache_room) {
                    std::fprintf(stderr, "serve: stage %d cache seed failed (%s) - seeding with VRAM cache off\n", st,
                                 err.c_str());
                    stier.set_cache_enabled(false);
                    if (!stier.seed_from_ranked(sub, err)) return false;
                } else return false;
            }
        }
        seed_s = (now_ms() - ts) / 1000.0;
        // every seed (the DSpark tail opens the cache silently otherwise): what another process on the card - the
        // image encoder - costs the decode is the slot count here
        if (std::getenv("STRATA_SEED_LOG")) {
            std::fprintf(stderr, "seed: %.2f GiB free (margin %.2f) -> %.2f GiB of slots: %lld experts in VRAM (%.2f s)\n",
                         seed_free, a.vram_margin_gib, seed_gib, (long long) tier.resident(), seed_s);
            if (seed_budget >= 0)
                std::fprintf(stderr, "seed: WDDM local budget %.2f GiB, this process used %.2f GiB before the cache\n",
                             seed_budget, seed_used);
        }
        proxy_res.clear();   // the real VRAM set from here on
        bias_now = true;     // decode: route bias + file penalty on
        apply_bias();
        return true;
    };
    bool enc_reported = false;
    // ---- env-gated per-layer dumps (determinism bisect): STRATA_LAYER_DUMP=<dir> writes, for every layer of the
    // sequential chunk path, the routed experts' input (fn, the dense half's output) and their weighted sum, plus an
    // index source layer's top-k ids.  Two runs' files diff at the first layer where a run-to-run difference appears,
    // and fn-vs-routed tells whether it is the MoE tier or the attention / indexer half.
    const char * dump_dir = std::getenv("STRATA_LAYER_DUMP");
    auto dumpf = [&](const char * name, const void * p, size_t bytes) {
        std::ofstream f(std::string(dump_dir) + "/" + name, std::ios::binary);
        f.write((const char *) p, (std::streamsize) bytes);
    };
    // tail capture (STRATA_SERVE_DUMP_TAIL, the quality scorer): the last `tail_keep` rows of a feed's logits into
    // tail_logits (row n - tail_keep first) - a teacher-forced continuation's rows without the whole prompt's (a 23K-token
    // prompt's full logits would be 12 GB).  0 = off.
    int tail_keep = 0;
    std::vector<float> tail_logits;
    // STRATA_SERVE_DUMP_ROWS=1 (12 Dec 2026, packed quality scoring): when <dump dir>/reqNNN.rows exists (int32 row indices
    // into this request's new tokens, ascending), capture exactly those rows instead of the tail, in that order, into the
    // same reqNNN.tail.f32.  Lets the scorer pack many cases into one prompt (each expert read once per chunk, not per case).
    std::vector<int> sel_slot;   // per feed row: output slot or -1 (empty = tail mode)
    auto capture_tail = [&](int n, int row0, int nrows, int dense_row0) -> bool {   // rows [row0, row0+nrows) of this feed
        if (tail_keep <= 0) return true;
        if (!sel_slot.empty()) {
            const int hi = std::min(row0 + nrows, (int) sel_slot.size());
            for (int r = row0; r < hi;) {
                if (sel_slot[(size_t) r] < 0) { ++r; continue; }
                int e = r + 1;   // a run of consecutive rows with consecutive slots -> one head call
                while (e < hi && sel_slot[(size_t) e] == sel_slot[(size_t) (e - 1)] + 1) ++e;
                if (!head_logits(dense_row0 + (r - row0), e - r, tail_logits.data() + (size_t) sel_slot[(size_t) r] * nv)) return false;
                r = e;
            }
            return true;
        }
        const int t0 = n - tail_keep, lo = std::max(row0, t0), hi = row0 + nrows;
        if (lo >= hi) return true;
        if (tail_logits.size() != (size_t) tail_keep * (size_t) nv) tail_logits.assign((size_t) tail_keep * (size_t) nv, 0.0f);
        if (!head_logits(dense_row0 + (lo - row0), hi - lo, tail_logits.data() + (size_t) (lo - t0) * nv)) return false;
        return true;
    };
    int bcap_n = 0, bcap_got = 0;  // serve DSpark seed captured from a layer-major batch (see the layer loop below)
    std::vector<float> bcap_vh;    // [bcap_n][3 * n_embd], as pass_v's vh
    // the layer-major batch width for THIS turn: PB, clamped per request by the VRAM actually free (the --serve loop
    // sets it; a one-shot run keeps PB)
    int pb_cap = PB;
    // STRATA_VRAM_TRACE=1: every allocation-relevant step prints the free VRAM (debugging a shared card)
    const bool vram_trace = std::getenv("STRATA_VRAM_TRACE") != nullptr;
    auto vram_log = [&](const char * where, int a) {
        if (!vram_trace) return;
        size_t tf = 0, tt = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(be), &tf, &tt);
        std::fprintf(stderr, "vram trace: %s %d free %.2f GiB\n", where, a, tf / 1073741824.0);
    };
    // STRATA_VRAM_LEDGER=1 (diagnostic): at a request's start and its decode's end, the dense ledger, the card's free memory
    // and (Windows) WDDM's view of this process - its local and shared use against their budgets (DXGI)
    const bool vram_ledger_on = std::getenv("STRATA_VRAM_LEDGER") != nullptr;
    auto vram_ledger_log = [&](const char * when) {
        if (!vram_ledger_on) return;
        size_t tf = 0, tt = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(be), &tf, &tt);
        std::string wddm;
#ifdef STRATA_ENABLE_CUDA
        cudaDeviceProp dp{};
        uint64_t lb = 0, lu = 0, sb = 0, su = 0;
        std::string why;
        if (cudaGetDeviceProperties(&dp, pipe.stages[0].cuda_device) == cudaSuccess &&
            strata::platform::gpu_local_memory_budget(dp.luid, lb, lu, why) &&
            strata::platform::gpu_shared_memory_budget(dp.luid, sb, su, why)) {
            char b[160];
            std::snprintf(b, sizeof b, "; WDDM local %.2f of %.2f GiB, shared %.2f of %.2f GiB", lu / 1073741824.0,
                          lb / 1073741824.0, su / 1073741824.0, sb / 1073741824.0);
            wddm = b;
        } else {
            (void) cudaGetLastError();
        }
#endif
        std::fprintf(stderr, "vram ledger %s: %s; free %.2f of %.2f GiB%s\n", when, dense.vram_ledger().c_str(),
                     tf / 1073741824.0, tt / 1073741824.0, wddm.c_str());
    };
    // --batch-slots' BYIELD: asked before each layer-major batch of a read (c0, its width B) whether that batch is the
    // read's last one; then its enc-skip cut ends at the batch's own end (the replay window before it is computed in
    // full, so the read can go on from there) and feed() stops after it with feed_stopped = the tokens fed.
    std::function<bool(int, int)> feed_yield;
    // Optional host snapshot at an already completed chunk. It never changes
    // prefill widths or yields the native slot to another owner.
    std::function<void(int, int)> persistent_chunk;
    int feed_stopped = -1;
    // The serve stdin reader can receive STOP while a long layer-major prompt is
    // running. Poll only between completed graph/tier operations; one-shot has no
    // callback and keeps the existing path.
    std::function<bool()> prefill_stop;
    bool prefill_cancelled = false;
    auto stop_prefill = [&]() -> bool {
        if (prefill_cancelled || (prefill_stop && prefill_stop())) {
            prefill_cancelled = true;
            ferr = "cancelled";
            return true;
        }
        return false;
    };
    auto feed = [&](const int * ids, int n, int pos0, const std::function<void(int)> & progress,
                    std::vector<float> * all_logits) -> bool {
        feed_stopped = -1;
        for (int c0 = 0; c0 < n; ) {
            if (stop_prefill()) return false;
            bool yield_here = false;
            int completed_last_row = 0;
            if (PB > 1 && n - c0 >= 2) {
                // ---- layer-major: up to B tokens of every layer, the experts run once per layer over the whole batch
                int B = std::min(pb_cap, n - c0);
                // The batch must FIT: its state columns (~0.31 MiB a column) and its graph (~0.17 MiB a column,
                // 8192 -> 1424 MiB) come out of whatever is left after everything else sharing the card (a
                // desktop's STT server, DSpark's 2.9 GB, the dense half).  A batch that does not fit is retried at
                // HALF the width (twice the sweeps over the file tier, the same answer) down to SB, so a tight card
                // makes a prompt slower instead of failing the request (s13 run8: "prefill failed: graph allocation
                // failed" on a 21K prompt with Whisper's 2.5 GB resident).
                Ds41Dense & batch_dense = pipe.enabled() ? pipe.dense(0) : dense;
                // wide: a batch that is not the last ends on a sub-batch boundary (its last columns would otherwise be
                // past the enc-skip cut, which rounds down to one, and run layers 20-39 - another sweep of their experts)
                // and before the replay window (else this batch and the last both run layers 20-39)
                auto halve = [&](int b) { return wide ? std::max(SB, b / 2 / SB * SB) : std::max(SB, b / 2); };
                if (wide && B < n - c0) {
                    B = std::max(SB, B / SB * SB);
                    if (enc_skip && n - c0 - B < ER && pb_cap >= ER + SB) {
                        const int b2 = (int) ((n - c0 - ER) / SB * SB);
                        if (b2 >= SB) B = b2;
                    }
                }
                for (;;) {
                    // a DSpark batch seed is read off the final layer-major batch; a 1-token remainder would run on the
                    // chunk path and capture nothing (prompt = batch + 1: "DSpark batch seed captured nothing", #53)
                    if (bcap_n > 0 && n - c0 - B == 1 && B > 2) --B;
                    const auto set_cols = [&](int cols) -> bool {
                        if (!pipe.enabled()) {
                            if (cols <= dense.columns()) return true;
                            if (!dense.set_columns(cols)) { ferr = dense.last_error(); return false; }
                            if (rdev1) rdev1 = dense.routed_dev();
                            return true;
                        }
                        for (int st = 0; st < pipe.n_stages(); ++st) {
                            if (cols <= pipe.dense(st).columns()) continue;
                            if (!pipe.dense(st).set_columns(cols)) {
                                ferr = pipe.dense(st).last_error();
                                return false;
                            }
                        }
                        if (rdev1) rdev1 = pipe.dense(0).routed_dev();
                        return true;
                    };
                    if (!set_cols(B)) {
                        if (B > SB) {
                            std::fprintf(stderr, "ds41_generate: %d state columns did not fit (%s) - retrying at %d\n",
                                         B, ferr.c_str(), halve(B));
                            B = halve(B);
                            continue;
                        }
                        return false;
                    }
                    if (batch_dense.begin_batch(ids + c0, B, pos0 + c0)) {
                        if (c0 + B < n) batch_dense.engram_next(ids + c0 + B, std::min(B, n - c0 - B), pos0 + c0 + B);
                        break;
                    }
                    if (B > SB) {
                        std::fprintf(stderr, "ds41_generate: batch of %d did not fit (%s) - retrying at %d\n",
                                     B, dense.last_error().c_str(), halve(B));
                        B = halve(B);
                        continue;
                    }
                    ferr = dense.last_error();
                    return false;
                }
                // enc-skip: columns whose global position is before `pos0 + n - ER` are phase A (layers past layer 20
                // are never read for them), rounded DOWN to a sub-batch boundary so a straddling sub-batch still runs
                // the full path (more work, never wrong); the last sub-batches holding the final token are always full.
                if (feed_yield && c0 + B < n) yield_here = feed_yield(c0, B);
                const int n_cut = yield_here ? c0 + B : n;   // (the read's end, as far as enc-skip is concerned)
                int cut = 0;
                if (enc_skip) {
                    const int64_t gpos = (int64_t) pos0 + c0;
                    const int64_t ta = (int64_t) pos0 + n_cut - ER - gpos;
                    cut = ta <= 0 ? 0 : ta >= B ? B : (int) ta;
                    cut = (cut / SB) * SB;
                    if (!enc_reported) { enc_reported = true; std::fprintf(stderr, "enc-skip: first batch B=%d, cut=%d (phase A %d cols, phase B %d)\n", B, cut, cut, B - cut); }
                }
                double t0 = now_ms();
                Ds41Dense * cur_dense = &pipe.dense(0);
                Ds41MoeTier * cur_tier = &pipe.tier(0);
                int cur_st = 0;
                for (int l = 0; l < n_layer; ++l) {
                    if (stop_prefill()) return false;
                    const int st = ds41_stage_for_layer(pipe, l);
                    if (pipe.enabled() && st != cur_st) {
                        if (!ds41_sync_stages(pipe, cur_st, st, 0, B, ferr)) return false;
                        if (!ds41_begin_stage_continued(pipe, st, ids + c0, B, pos0 + c0, true, ferr)) return false;
                        cur_dense = &pipe.dense(st);
                        cur_tier = &pipe.tier(st);
                        cur_st = st;
                    }
                    if (l < 4) vram_log("batch layer", l);
                    // layer 20 is the last kv source: for phase A only its persistent KV writes run; layers 21-39 run
                    // nothing at all for phase A (their output columns are never read, and no later layer reads state
                    // a phase-A position would leave past layer 20)
                    const int d0 = (cut > 0 && l >= CL) ? cut : 0;
                    if (cut > 0 && l == CL) {
                        for (int s = 0; s < cut; s += SB) {
                            const int sn = std::min(SB, cut - s);
                            if (!cur_dense->attn_router_span_kv(l, s, sn)) { ferr = cur_dense->last_error(); return false; }
                        }
                    }
                    for (int s = d0; s < B; s += SB) {   // sub-batches in order: the layer's KV state advances as today
                        const int sn = std::min(SB, B - s);
                        if (!cur_dense->attn_router_span(l, s, sn)) { ferr = cur_dense->last_error(); return false; }
                    }
                    const double t1 = now_ms();
                    fd_dense += t1 - t0;
                    // GPU: the tier writes the routed sums straight into the dense half's routed tensor (no 2 x n*D*4
                    // host round trip per layer); CPU / STRATA_ROUTED_HOST=1: through the host as before
                    float * rdev = routed_host ? nullptr : cur_dense->routed_dev();
                    if (l < 2) vram_log("pre-tier", l);
                    for (int s = d0; s < B; s += piece) {   // the experts for the dense rows (in pieces if the buffers cap)
                        const int pn = std::min(piece, B - s);
                        bool ok;
                        if (x3_prompt_verify && rdev && !wide) {
                            // TEST HOOK (STRATA_EXL3_PROMPT_VERIFY=1): prompt rows through the VERIFY window
                            // (run_multi_to_dev, the EXL3-capable kernel) instead of the prompt GEMM, which refuses an
                            // EXL3 expert (S4a).  The real prompt GEMM is S4b; this exists for the S4a end-to-end gate.
                            ok = true;
                            for (int q = s; q < s + pn && ok; q += (int) Ds41MoeTier::kMaxMulti) {
                                const int nq = std::min<int>(Ds41MoeTier::kMaxMulti, s + pn - q);
                                ok = cur_tier->run_multi_to_dev(l, nq, cur_dense->batch_ids() + (size_t) q * top_k,
                                                                cur_dense->batch_wts() + (size_t) q * top_k,
                                                                cur_dense->batch_fn() + (size_t) q * n_embd,
                                                                rdev + (size_t) q * n_embd);
                            }
                        } else {
                            ok = wide ? cur_tier->run_chunk_xdev(l, pn, cur_dense->batch_ids() + (size_t) s * top_k,
                                                                 cur_dense->batch_wts() + (size_t) s * top_k,
                                                                 cur_dense->batch_fn_dev() + (size_t) s * n_embd,
                                                                 rdev + (size_t) s * n_embd)
                                      : rdev ? cur_tier->run_chunk_dev(l, pn, cur_dense->batch_ids() + (size_t) s * top_k,
                                                                  cur_dense->batch_wts() + (size_t) s * top_k,
                                                                  cur_dense->batch_fn() + (size_t) s * n_embd,
                                                                  rdev + (size_t) s * n_embd)
                                             : cur_tier->run_chunk(l, pn, cur_dense->batch_ids() + (size_t) s * top_k,
                                                              cur_dense->batch_wts() + (size_t) s * top_k,
                                                              cur_dense->batch_fn() + (size_t) s * n_embd,
                                                              brouted.data() + (size_t) s * n_embd);
                        }
                        if (!ok) { ferr = "tier run refused"; return false; }
                    }
                    t0 = now_ms();
                    fd_tier += t0 - t1;
                    if (!rdev && !cur_dense->upload_routed(brouted.data(), B)) { ferr = cur_dense->last_error(); return false; }
                    for (int s = d0; s < B; s += SB) {
                        const int sn = std::min(SB, B - s);
                        if (!cur_dense->finish_span(l, s, sn)) { ferr = cur_dense->last_error(); return false; }
                    }
                    // serve DSpark seed (bcap_n > 0): the main_hidden rows of the batch's last bcap_n tokens - pass_v's
                    // HC-mean of the state leaving dm_layers[j] - read here, so the tail need not re-run as passes
                    if (bcap_n > 0 && c0 + B == n) {
                        for (int j = 0; j < 3; ++j) {
                            if (l != dm_layers[j]) continue;
                            const int cn = std::min(bcap_n, B);
                            bcap_got = cn;
                            if (!cur_dense->read_state_cols(B - cn, cn, vx)) { ferr = cur_dense->last_error(); return false; }
                            const size_t HC = vx.size() / ((size_t) cn * n_embd);
                            for (int t = 0; t < cn; ++t) {
                                float * dst = bcap_vh.data() + (size_t) (bcap_n - cn + t) * 3 * n_embd + (size_t) j * n_embd;
                                for (size_t h = 0; h < HC; ++h) {
                                    const float * xs = vx.data() + ((size_t) t * HC + h) * n_embd;
                                    for (int64_t d = 0; d < n_embd; ++d) dst[d] += xs[d] / (float) HC;
                                }
                            }
                        }
                    }
                }
                fd_dense += now_ms() - t0;
                const double tl = now_ms();
                if (all_logits) {   // every row, one sub-batch at a time (a B-wide head would need a ~2 GiB buffer)
                    all_logits->resize((size_t) (c0 + B) * (size_t) nv);
                    for (int s = 0; s < B; s += SB) {
                        const int sn = std::min(SB, B - s);
                        if (!head_logits(s, sn, all_logits->data() + (size_t) (c0 + s) * nv)) return false;
                    }
                    if (c0 + B == n) std::copy(all_logits->end() - nv, all_logits->end(), last_logits.begin());
                } else if (c0 + B == n && !head_logits(B - 1, 1, last_logits.data())) return false;
                for (int s = 0; tail_keep > 0 && s < B; s += SB)   // one sub-batch at a time, as above
                    if (!capture_tail(n, c0 + s, std::min(SB, B - s), s)) return false;
                fd_logits += now_ms() - tl;
                if (vram_trace) {   // the batch's peak is its last layers' (the pass graph only grows within a prompt)
                    size_t tf = 0, tt = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(be), &tf, &tt);
                    std::fprintf(stderr, "vram trace: batch at %d (B %d) done: free %.2f GiB; %s\n", pos0 + c0, B,
                                 tf / 1073741824.0, dense.vram_ledger().c_str());
                }
                completed_last_row = B - 1;
                c0 += B;
            } else {
                // ---- the sequential chunk path (unchanged): one pass of up to NP tokens through every layer
                const int m = std::min(NP, n - c0);
                double t0 = now_ms();
                if (!pipe.dense(0).begin(ids + c0, m, pos0 + c0)) { ferr = pipe.dense(0).last_error(); return false; }
                if (c0 + m < n) pipe.dense(0).engram_next(ids + c0 + m, std::min(NP, n - c0 - m), pos0 + c0 + m);
                Ds41Dense * cur_dense = &pipe.dense(0);
                Ds41MoeTier * cur_tier = &pipe.tier(0);
                int cur_st = 0;
                if (!ds41_layer_walk(pipe.dense(0), pipe.tier(0), n_layer, [&](int l) -> bool {
                    if (stop_prefill()) return false;
                    const int st = ds41_stage_for_layer(pipe, l);
                    if (pipe.enabled() && st != cur_st) {
                        if (!ds41_sync_stages(pipe, cur_st, st, 0, m, ferr)) return false;
                        if (!ds41_begin_stage_continued(pipe, st, ids + c0, m, pos0 + c0, false, ferr)) return false;
                        cur_dense = &pipe.dense(st);
                        cur_tier = &pipe.tier(st);
                        cur_st = st;
                    }
                    const float * fn = nullptr;
                    if (!cur_dense->attn_router(l, cids.data(), cw.data(), &fn, nullptr, true)) { ferr = cur_dense->last_error(); return false; }
                    if (dump_dir) {
                        char nb[64];
                        std::snprintf(nb, sizeof(nb), "L%02d_fn.f32", l);
                        dumpf(nb, fn, (size_t) m * (size_t) n_embd * 4);
                        std::vector<int> sel; std::vector<float> smask; int K = 0;
                        if (cur_dense->read_sel(l, sel, smask, &K) && K > 0 && !sel.empty()) {
                            std::snprintf(nb, sizeof(nb), "L%02d_sel.i32", l);
                            dumpf(nb, sel.data(), sel.size() * 4);
                        }
                    }
                    const double t1 = now_ms();
                    fd_dense += t1 - t0;
                    const bool ok = m == 1 ? cur_tier->run(l, cids.data(), cw.data(), fn, crouted.data())
                                           : cur_tier->run_chunk(l, m, cids.data(), cw.data(), fn, crouted.data());
                    if (!ok) { ferr = "tier run refused"; return false; }
                    if (dump_dir) {
                        char nb[64];
                        std::snprintf(nb, sizeof(nb), "L%02d_routed.f32", l);
                        dumpf(nb, crouted.data(), (size_t) m * (size_t) n_embd * 4);
                    }
                    t0 = now_ms();
                    fd_tier += t0 - t1;
                    if (!cur_dense->finish(l, crouted.data())) { ferr = cur_dense->last_error(); return false; }
                    return true;
                }, ferr)) return false;
                fd_dense += now_ms() - t0;
                const double tl = now_ms();
                if (all_logits) {
                    all_logits->resize((size_t) (c0 + m) * (size_t) nv);
                    if (!head_logits(0, m, all_logits->data() + (size_t) c0 * nv)) return false;
                    if (c0 + m == n) std::copy(all_logits->end() - nv, all_logits->end(), last_logits.begin());
                } else if (c0 + m == n && !head_logits(m - 1, 1, last_logits.data())) return false;
                if (!capture_tail(n, c0, m, 0)) return false;
                fd_logits += now_ms() - tl;
                completed_last_row = m - 1;
                c0 += m;
            }
            if (persistent_chunk) persistent_chunk(pos0 + c0, completed_last_row);
            progress(c0);
            if (yield_here) { feed_stopped = c0; break; }
        }
        if (dc.elastic_cols) {   // back to S columns
            if (!dense.set_columns(0)) { ferr = dense.last_error(); return false; }
            if (rdev1) rdev1 = dense.routed_dev();
        }
        tier.release_chunk();
        return true;
    };

    // ---- serve
    if (a.serve) {
        std::mutex qm;
        std::condition_variable qc;
        std::deque<std::string> q;
        bool eof = false;
        std::thread([&]() {
            std::string ln;
            while (std::getline(std::cin, ln)) {
                std::lock_guard<std::mutex> lk(qm);
                q.push_back(ln);
                qc.notify_all();
            }
            std::lock_guard<std::mutex> lk(qm);
            eof = true;
            qc.notify_all();
        }).detach();
        auto next_line = [&](std::string & out) -> bool {
            std::unique_lock<std::mutex> lk(qm);
            qc.wait(lk, [&] { return !q.empty() || eof; });
            if (q.empty()) return false;
            out = q.front();
            q.pop_front();
            return true;
        };
        auto stop_pending = [&]() -> bool {
            std::lock_guard<std::mutex> lk(qm);
            for (auto it = q.begin(); it != q.end(); ++it)
                if (*it == "STOP") { q.erase(it); return true; }
            return false;
        };
        prefill_stop = stop_pending;
        auto is_stop = [&](int t) { return std::find(a.stop.begin(), a.stop.end(), t) != a.stop.end() || t == (int) G.eos; };
        const int ctxv = (int) ctx;
        std::vector<int> hist;
        int snap_len = -1;
        std::vector<float> snap_logits;   // the last prompt row's logits at the snapshot (a repeated prompt samples from them)
        // s6: DSpark's seed rows (main_hidden) of the snapshot's prompt tail - a repeated prompt (regenerate / a client
        // retry) feeds no new tokens, so without them DSpark had nothing to seed from and the whole answer decoded
        // without drafts (measured: 21.9 vs 31.8 tok/s on the same 1200-token edit).  cur_seed = this prompt's tail.
        std::vector<float> snap_seed, cur_seed;
        int snap_seed_n = 0, cur_seed_n = 0;
        int n_req = 0;
        // STRATA_SERVE_PARK (default on): an agent harness sends short UNRELATED requests between the turns of its main
        // conversation (titles, summaries).  Each wrote its own positions from 0 over the main conversation's caches, so
        // the next main turn re-read the whole prompt (2026-10-15 harness: a 454-token side call -> the 20,736-token
        // system prompt again, 69.5 s).  Now the main conversation is parked (Ds41Dense::park: the snapshot rings + the
        // rows the side request can write, to host memory) and unparked when a request continues it.
        // STRATA_SERVE_PARK_MIN: only conversations of >= this many tokens (default 2048); STRATA_SERVE_PARK_MAX: the
        // most positions a side request may write (prompt + max tokens, default 65536 ~ 1 GB of host memory).
        // conversation caching: one stage = the pinned conversation pool (#20, below); a layer split across cards =
        // buster's Ds41ConversationServe (it captures and restores every stage's state).  Same flags.
        Ds41ConversationServe conv_cache(pipe.n_stages() > 1 ? a.conv_mib : 0, a.conv_slots, a.conversation_cache_min_tokens,
                                         a.prompt_cache_every, a.prompt_cache_root);
        const bool conv_on = pipe.n_stages() > 1 && conv_cache.enabled() && a.prompt_cache > 0;
        const bool park_on = conv_on ? false : !(std::getenv("STRATA_SERVE_PARK") && std::getenv("STRATA_SERVE_PARK")[0] == '0');
        // (batch slots: 256 - a slot's conversation that another request takes over goes to the pool, and agents' turns
        // under 2K tokens were simply lost then: 20.10 card, conversations of 1.5-1.9K read again after an eviction)
        const int park_min = std::getenv("STRATA_SERVE_PARK_MIN") ? std::atoi(std::getenv("STRATA_SERVE_PARK_MIN")) : NS > 0 ? 256 : 2048;
        const int64_t park_max = std::getenv("STRATA_SERVE_PARK_MAX") ? std::atoll(std::getenv("STRATA_SERVE_PARK_MAX")) : 65536;
        // STRATA_SERVE_PARK_FLOOR (default 8192): the window a parked conversation reserves for the side requests that
        // FOLLOW it, not only for the one that triggered the park.  An agent harness sends several of them between two
        // turns: s1 2026-10-17 a 1,013-token title call parked the 92,792-token conversation with the 1,125 positions
        // THAT call needs, the next call (5,188 tokens) fell past that window, drop_park() threw the cache away, and
        // the main turn re-read 94,320 tokens: 250.71 s (the log: "park dropped (request reaches past 1125
        // positions)" -> "prompt=94320 -> reused=0").  Widening the window is nearly free: park() copies the snapshot
        // rings whole whatever this is, and only the compressor caches grow with it (~16 KiB a position, so 8192 is
        // ~130 MB on a 1 TB box).  0 = the old behaviour: the window of the one request that triggered the park.
        static const int64_t park_floor = std::getenv("STRATA_SERVE_PARK_FLOOR")
            ? std::atoll(std::getenv("STRATA_SERVE_PARK_FLOOR")) : 8192;
        std::vector<int> park_hist;       // the parked conversation's tokens (its snapshot length)
        std::vector<float> park_logits;
        int64_t park_rows = 0;            // positions saved: a request writing past this invalidates the park
        bool cache_open = !defer_vram;   // deferred: the arena only until the first decode
        std::vector<int64_t> lent;       // rb21 LEND: the VRAM cache bytes each stage lent to the image encoder
        int64_t lent_n = 0;              // ... and the tail slots that took (0: no lend out)
        // STRATA_SERVE_DSPARK leaves the live state DIRTY when its last verify pass rejected drafts: the ratio-2
        // compressor state ring then holds the rejected positions' states, so a request that continues the live
        // history at an odd position (its group's first half is the last accepted token) must re-feed that token -
        // the same rule as the in-request refeed (`dirty && (P + 1) & 1`).
        bool live_dirty = false;
        // ---- the conversation pool (--conversation-cache-mib, default 8192 MiB; 0 = the single park above): N agents
        // that take turns on one engine (each conversation differs only by its tokens - there is no session id)
        // re-read their whole prompt at every switch with one park, and a park needed the NEXT request's prompt +
        // max tokens to fit STRATA_SERVE_PARK_MAX (an agent's max_tokens 32K kept it from parking at all).  Now the
        // live conversation goes to the pool whenever a request does not continue it (at its turn boundary: the
        // snapshot at its prompt's end, every position-indexed row before it), and a request resumes from whichever
        // holds the longest prefix of it - the live state or a pool record (ties: the live one, no copy).  A position
        // matches when its token AND its identity do (conv_img_ident: which picture row; 0 = text), so image prompts
        // reuse like text.  STRATA_SERVE_PARK_MIN is the smallest conversation worth a record.  KV with --kv-fp4 is
        // ~890 bytes a position (+ ~6 MB of rings a record): 8 GiB holds ~9M positions, i.e. ~150 agents at 60K.
        const bool pool_on = park_on && a.conv_mib > 0 && pipe.n_stages() == 1;   // (the pool holds one stage's state)
        Ds41ConvStore pool;
        if (pool_on) {
            std::string perr;
            if (!pool.init(dense, ctx, (size_t) a.conv_mib << 20, (size_t) a.conv_slots, !ggml_backend_is_cpu(be), perr)) {
                std::fprintf(stderr, "ds41_generate: conversation pool: %s\n", perr.c_str());
                return 1;
            }
        }
        // No filesystem/model inventory work occurs on the disabled path.
        core::prefix::Store persistent_prefix(core::prefix::Config::from_env());
        std::string persistent_base, live_prefix_identity;
        if (persistent_prefix.enabled() && pipe.n_stages() == 1 && pool_on) {
            std::vector<std::string> inputs{a.model};
            inputs.insert(inputs.end(), a.engram.begin(), a.engram.end());
            if (!a.engram_hot.empty()) inputs.push_back(a.engram_hot);
            if (!a.rank.empty()) inputs.push_back(a.rank);
            if (!a.prune.empty()) inputs.push_back(a.prune);
            if (dsp_path) inputs.push_back(dsp_path);
            std::vector<std::string> environment;
#ifdef __linux__
            for (char ** variable = ::environ; variable && *variable; ++variable) {
                const std::string value(*variable);
                if ((value.rfind("STRATA_", 0) == 0 && value.rfind("STRATA_PREFIX_CACHE_", 0) != 0) ||
                    value.rfind("DS41_", 0) == 0 || value.rfind("GGML_", 0) == 0 ||
                    value.rfind("V41_", 0) == 0 || value.rfind("CUDA_", 0) == 0 ||
                    value.rfind("HIP_", 0) == 0 || value.rfind("ROCR_", 0) == 0 || value.rfind("OMP_", 0) == 0)
                    environment.push_back(value);
            }
#endif
            auto query_runtime = [&]() -> std::string {
                // Identify the backend that actually owns dense state, not the
                // requested CLI backend or a CUDA current device left by a helper.
                const auto backend = dense.backend();
                const auto device = backend ? ggml_backend_get_device(backend) : nullptr;
                if (!device) return {};
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(device, &props);
                const char * name = ggml_backend_name(backend);
                if (!name || !*name || !props.name || !*props.name || !props.description || !*props.description) return {};
                std::ostringstream out;
                auto field = [&](const char * value) { const std::string text = value ? value : "";
                    out << text.size() << ':' << text << ':'; };
                field(name); field(props.name); field(props.description); field(props.device_id);
                out << int(props.type) << ':' << props.memory_total << ':';
                // The expert tier may execute CPU kernels even with a CUDA dense backend.
                out << ggml_cpu_has_avx2() << ':' << ggml_cpu_has_avx_vnni() << ':'
                    << ggml_cpu_has_avx512() << ':' << ggml_cpu_has_avx512_vnni() << ':'
                    << ggml_cpu_has_avx512_bf16() << ':' << ggml_cpu_has_amx_int8() << ':'
                    << ggml_cpu_has_neon() << ':' << ggml_cpu_has_sve() << ':' << ggml_cpu_get_sve_cnt() << ':';
                if (ggml_backend_is_cpu(backend)) { out << "cpu"; return out.str(); }
#ifdef STRATA_ENABLE_CUDA
                if (ggml_backend_is_cuda(backend)) {
                    int ordinal = -1, runtime = 0, driver = 0;
                    cudaDeviceProp properties{};
                    if (!props.device_id || !*props.device_id ||
                        cudaDeviceGetByPCIBusId(&ordinal, props.device_id) != cudaSuccess ||
                        cudaGetDeviceProperties(&properties, ordinal) != cudaSuccess ||
                        cudaRuntimeGetVersion(&runtime) != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess ||
                        runtime <= 0 || driver <= 0) return {};
                    out << "cuda:" << ordinal << ':' << properties.major << ':' << properties.minor << ':'
                        << runtime << ':' << driver << ':';
                    field(properties.name);
                    return out.str();
                }
#endif
                // No opaque GPU backend is accepted without its runtime descriptor.
                return {};
            };
            persistent_base = ds41_persistent_identity_if_enabled(true, argc, argv, inputs, environment, query_runtime);
        }
        if (persistent_prefix.enabled() && persistent_base.empty())
            std::fprintf(stderr, "serve: persistent prefix unavailable: requires a single-stage conversation pool and valid immutable input/runtime identity\n");
        const int persistent_gap = [] {
            const char * e = std::getenv("STRATA_PREFIX_CACHE_SAVE_GAP");
            return e ? std::max(0, std::atoi(e)) : 0;
        }();
        struct SavedPrefix { std::string identity; size_t cells; uint64_t hash; };
        std::vector<SavedPrefix> saved_prefixes;
        auto cells_hash = [](const uint64_t * cells, size_t n) {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < n; ++i) { h ^= cells[i]; h *= 1099511628211ull; h ^= h >> 29; }
            return h;
        };
        auto base_identity = [](const std::string & identity) {
            const auto at = identity.find("/anchor-replay/");
            return at == std::string::npos ? identity : identity.substr(0, at);
        };
        auto saved_mark = [&](const std::string & identity, const std::vector<uint64_t> & cells) {
            return SavedPrefix{ base_identity(identity), cells.size(), cells_hash(cells.data(), cells.size()) };
        };
        auto remember_saved = [&](SavedPrefix mark) {
            if (mark.identity.empty() || mark.cells == 0) return;
            saved_prefixes.push_back(std::move(mark));
            if (saved_prefixes.size() > 32) saved_prefixes.erase(saved_prefixes.begin());
        };
        auto saved_upto = [&](const std::string & identity, const std::vector<uint64_t> & cells) -> size_t {
            const std::string base = base_identity(identity);
            size_t best = 0;
            for (const auto & s : saved_prefixes)
                if (s.cells > best && s.cells <= cells.size() && s.identity == base && cells_hash(cells.data(), s.cells) == s.hash)
                    best = s.cells;
            return best;
        };
        if (persistent_prefix.enabled() && !persistent_base.empty() && persistent_gap > 0)
            std::fprintf(stderr, "serve: persistent prefix save gap %d tokens (STRATA_PREFIX_CACHE_SAVE_GAP)\n", persistent_gap);
        struct PrefixPending {
            // Destroy host bytes before releasing their queue reservation.
            std::shared_ptr<void> reservation;
            std::string identity;
            std::vector<uint64_t> cells;
            std::vector<uint8_t> payload;
        };
        std::vector<PrefixPending> live_prefix_pending;
        auto publish_prefixes = [&](std::vector<PrefixPending> & pending, bool committed) {
            if (committed) for (auto & image : pending) {
                try {
                    const auto tokens = image.cells.size() / 2;
                    auto mark = saved_mark(image.identity, image.cells);
                    const bool queued = persistent_prefix.enqueue_reserved(std::move(image.identity), std::move(image.cells),
                                                                           std::move(image.payload), std::move(image.reservation));
                    if (queued) remember_saved(std::move(mark));
                    std::fprintf(stderr, "serve: persistent prefix anchor tokens=%zu queued=%d\n", tokens, queued ? 1 : 0);
                } catch (...) { std::fprintf(stderr, "serve: persistent prefix anchor skipped (host allocation)\n"); }
            }
            pending.clear();
        };
        auto persistent_cancelled = [&](int slot) {
            std::lock_guard<std::mutex> guard(qm);
            for (const auto & command : q)
                if (command == "STOP" || (slot >= 0 && command == "BSTOP " + std::to_string(slot))) return true;
            return false;
        };
        auto turn_end_cancelled = [&](int slot) {
            std::lock_guard<std::mutex> guard(qm);
            bool later = false;
            for (const auto & command : q) {
                const bool stop = command == "STOP" || (slot >= 0 && command == "BSTOP " + std::to_string(slot));
                if (stop && later) return true;
                if (!stop && !command.empty()) later = true;
            }
            return false;
        };
        auto persistent_save = [&](const std::string & identity, const std::vector<int> & tokens,
                                   const std::vector<uint64_t> & images, int boundary,
                                   const std::vector<float> & logits, const std::vector<float> & seed, int seed_rows, int slot,
                                   bool force = false) {
            auto cancelled = [&] { return turn_end_cancelled(slot); };
            if (identity.empty() || boundary < std::max(1, park_min) || tokens.size() < (size_t) boundary || cancelled()) return;
            try {
                auto cells = ds41_persistent_cells(tokens, images, boundary);
                const size_t done = saved_upto(identity, cells);
                if (done == cells.size()) return;
                if (!force && persistent_gap > 0 && done > 0 && cells.size() - done < (size_t) persistent_gap * 2) {
                    std::fprintf(stderr, "serve: persistent prefix save deferred tokens=%d saved=%zu gap=%d\n",
                                 boundary, done / 2, persistent_gap);
                    return;
                }
                Ds41PersistentBoundary state;
                state.pos = boundary; state.logits = logits; state.seed_rows = seed_rows;
                const size_t seed_count = (size_t) std::max(0, seed_rows) * 3 * (size_t) dense.geom().n_embd;
                if (seed_count > seed.size()) return;
                state.seed.assign(seed.begin(), seed.begin() + seed_count);
                uint64_t estimate = 48 + logits.size() * 4 + seed_count * 4;
                for (const auto & region : dense.state_regions(boundary)) estimate += region.bytes + 88;
                auto reservation = persistent_prefix.reserve(estimate + (uint64_t) boundary * 16 + identity.size());
                if (!reservation) return;
                std::vector<uint8_t> payload;
                payload.reserve((size_t) estimate);
                std::string error;
                core::prefix::CaptureTrace trace("ds41","completed",slot);
                auto capture_cancelled = [&] { return trace.cancelled(cancelled()); };
                if (!ds41_capture_persistent(dense, state, payload, error, capture_cancelled) || capture_cancelled()) return;
                auto mark = saved_mark(identity, cells);
                const bool queued = persistent_prefix.enqueue_reserved(identity, std::move(cells),
                                                                        std::move(payload), std::move(reservation));
                if (queued) remember_saved(std::move(mark));
                trace.finish(queued ? "enqueued" : "dropped");
                std::fprintf(stderr, "serve: persistent prefix save tokens=%d queued=%d%s\n", boundary, queued ? 1 : 0,
                             force ? " (shutdown)" : "");
            } catch (...) { std::fprintf(stderr, "serve: persistent prefix save skipped (host allocation)\n"); }
        };
        std::vector<uint64_t> live_id;   // hist's position identities (its prompt part; past it: text = 0)
        std::map<int64_t, std::string> pool_identity;
        auto note_pool_identity = [&](int64_t id, const std::string & identity) {
            if (id == 0) return;
            pool_identity[id] = identity;
            while (pool_identity.size() > 1024) pool_identity.erase(pool_identity.begin());
        };
        // the live conversation's turn boundary into the pool (logged as serve/server.py ConvCacheLog reads it)
        auto save_live = [&](const char * why) {
            if (!pool_on || snap_len < std::max(1, park_min) || hist.size() < (size_t) snap_len) return;
            const double t0 = now_ms();
            std::string perr;
            const int64_t id = pool.save(dense, hist.data(), live_id.data(), live_id.size(), snap_len,
                                         snap_logits.empty() ? nullptr : snap_logits.data(), snap_logits.size(), perr);
            note_pool_identity(id, live_prefix_identity);
            std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu (%s%s%s)\n",
                         id ? "parked" : "skipped", snap_len, now_ms() - t0, pool.size(), pool.bytes(), pool.evictions(), why,
                         id ? "" : ": ", id ? "" : perr.c_str());
        };
#if defined(DS41_HAVE_DSPARK)
        // STRATA_SERVE_DSPARK: DSpark's window (main_hidden of the last <= 128 positions) is seeded by running a
        // request's last min(128, new) prompt tokens through pass_v instead of the passes / batch (no extra work), and
        // it carries over when the next request continues this one (dsp_next = the position its ring expects next);
        // any other reuse resets it (lower acceptance for a while, never a different output).
        int dsp_next = -1;
        const int sp_depth_serve = std::getenv("STRATA_DSPARK_DEPTH") ? std::max(1, std::min(5, std::atoi(std::getenv("STRATA_DSPARK_DEPTH")))) : 4;
        long sv_pass = 0, sv_acc = 0;
#endif
        // STRATA_SERVE_STEP_MAX: new prompt tokens up to which a request runs on the decode side - passes of
        // STRATA_SERVE_PASS_M tokens with the VRAM cache and the decode biases (~40 tok/s) - instead of the exact
        // layer-major batch (~16.8 s + n / 250 tok/s; measured crossover ~765 tokens); 0 = always the batch (every prompt
        // token exact)
        const int step_max = std::getenv("STRATA_SERVE_STEP_MAX") ? std::atoi(std::getenv("STRATA_SERVE_STEP_MAX")) : 768;
        // STRATA_SERVE_PASS_BIAS=0: those passes route exactly (the decode biases only while decoding)
        const bool pass_bias = !(std::getenv("STRATA_SERVE_PASS_BIAS") && std::getenv("STRATA_SERVE_PASS_BIAS")[0] == '0');
        // Dual-V100: fill the VRAM expert cache at load (Qwen-like) instead of waiting for the first decode.
        // Layer-major batches still release/re-seed via the paths below. Opt out: STRATA_SERVE_SEED_AT_READY=0.
        if (defer_vram && !(std::getenv("STRATA_SERVE_SEED_AT_READY") && std::getenv("STRATA_SERVE_SEED_AT_READY")[0] == '0')) {
            if (!open_cache()) {
                std::fprintf(stderr, "serve: VRAM seed at ready failed: %s\n", err.c_str());
            } else {
                cache_open = true;
                int64_t resid = 0, arena_n = 0;
                for (int st = 0; st < pipe.n_stages(); ++st) {
                    resid += pipe.tier(st).resident();
                    arena_n += pipe.tier(st).arena_experts();
                }
                std::fprintf(stderr, "serve: VRAM ready seed -> %lld experts in VRAM, %lld arena (seed %.2f s)\n",
                             (long long) resid, (long long) arena_n, seed_s);
            }
        }
        int64_t resid_all = 0, arena_all = 0;
        for (int st = 0; st < pipe.n_stages(); ++st) {
            resid_all += pipe.tier(st).resident();
            arena_all += pipe.tier(st).arena_experts();
        }
#ifdef STRATA_ENABLE_CUDA
        // An explicitly checkpointed idle interval must not age the CUDA graph
        // eviction clock. Preserve executables and all model/KV/expert-cache state.
        // DSpark shares a dense backend; each backend's clock is adjusted once.
        std::vector<ggml_backend_t> checkpoint_backends;
        auto checkpoint_backend = [&](ggml_backend_t backend) {
            if (ggml_backend_is_cuda(backend) &&
                std::find(checkpoint_backends.begin(), checkpoint_backends.end(), backend) == checkpoint_backends.end())
                checkpoint_backends.push_back(backend);
        };
        for (const auto & stage : pipe.stages) checkpoint_backend(stage.backend);
        if (pipe.head) checkpoint_backend(pipe.head->backend);
        bool checkpoint_clock_paused = false;
        int64_t checkpoint_pause_started_us = 0;
#endif
        std::printf("INFO ctx=%d experts_vram=%lld arena_experts=%lld", ctxv, (long long) resid_all, (long long) arena_all);
#ifdef STRATA_ENABLE_CUDA
        if (!checkpoint_backends.empty()) std::printf(" checkpoint_clock=1");
#endif
#ifdef STRATA_Q36_GRAMMAR
        std::printf(" grammar=1 grammar_replay=1");
#endif
        std::unique_ptr<Q36Vocabulary> grammar_vocab;
        if (pool_on) std::printf(" conversation_cache_mib=%d conversation_cache_slots=%d", a.conv_mib, a.conv_slots);
        if (NS > 0) std::printf(" batch_slots=%d slot_cache=1", NS);   // serve/server.py: the slot protocol (generate_batched)
        std::printf("\n");
        if (pool_on) std::fprintf(stderr, "serve: conversation pool %d MiB, %d slots, records >= %d tokens\n", a.conv_mib,
                                  a.conv_slots, std::max(1, park_min));
        if (pool_on) std::fprintf(stderr, "serve: conversation pool store: %s\n", pool.kind());
        // All existing pools, readers and startup jobs keep the broad affinity they inherited at creation.
        host_affinity.pin(a.host_core);
        std::printf("READY %d stop\n", ctxv);
        std::fflush(stdout);
        std::fprintf(stderr, "serve: ready (ctx %d, prefill chunk %d)\n", ctxv, NP);
        // per-request decode biases (GEN keys route_bias= / route_bias_file=, from the server's "strata_tune"): a request
        // that names neither gets the --route-bias / --route-bias-file the engine started with, so one server can answer
        // exact-routing requests (both 0) beside the fast default without a restart.  apply_bias() writes zeros over a
        // bias it set earlier, so an exact request never inherits the previous one's.
        const float cfg_route_bias = a.route_bias, cfg_route_bias_file = a.route_bias_file, cfg_route_bias_remote = a.route_bias_remote;
        // the smart router's ranks (route_protect= / route_pool=, engines built with STRATA_RB_SMART / _PROTECT / _POOL):
        // a request that names neither gets the env's
        auto env_rank = [](const char * k) { const char * e = std::getenv(k); return e ? std::max(0, std::atoi(e)) : 0; };
        const int cfg_rprot = env_rank("STRATA_RB_PROTECT"), cfg_rpool = env_rank("STRATA_RB_POOL");
        int cur_rprot = cfg_rprot, cur_rpool = cfg_rpool;
        static const bool rewind1 = std::getenv("STRATA_SERVE_REWIND1") && std::getenv("STRATA_SERVE_REWIND1")[0] == '1';
        // STRATA_SERVE_REWIND_GAP (tokens; default 16, 0 = off): a request that continues the live conversation but
        // is a FEW tokens shorter than the live history.  That is what an aborted turn leaves behind: the harness
        // cancels the in-flight request (ctrl+x / chat:sendNow) and drops its partial assistant turn, so the next
        // template render differs by a few tokens (DeepSeek's thinking re-render / an empty assistant turn) and
        // lcp sits just under hist.size() - every exact reuse branch above misses and with pool_on the whole
        // conversation is parked as "unrelated" and re-read.  Positional caches make a short rewind safe inside the
        // window ring (RAW - SWA = 16); the forward pass re-feeds from the common prefix and overwrites the stale
        // tail.  Same rule as the partial unpark, which is why 16 is the ceiling.
        static const int rewind_gap = std::getenv("STRATA_SERVE_REWIND_GAP") ? std::atoi(std::getenv("STRATA_SERVE_REWIND_GAP")) : 16;
        std::string line;
        bool previous_vision = false;
        // ---- batch slots (--batch-slots N; the protocol is at the top of this file).  Slot s's conversation is a Conv
        // (what the request path calls hist / live_id / snap_len / ..: those locals belong to the slot the request on
        // the control lines works in, `gslot`, and are swapped in and out around it) plus its device state (the core's
        // slot s, or the stub's copy).  A decoding slot is a BSlot.
        struct Conv {
            std::vector<int> hist;
            std::vector<uint64_t> live_id;
            std::string persistent_identity;
            std::vector<PrefixPending> prefix_pending;
            int snap_len = -1;
            std::vector<float> snap_logits, snap_seed;
            int snap_seed_n = 0;
            bool live_dirty = false;
            double used = 0;
        };
        struct RouteCls {
            float rb = 0, rbf = 0;
            int prot = 0, pool = 0;
            bool operator==(const RouteCls & o) const { return rb == o.rb && rbf == o.rbf && prot == o.prot && pool == o.pool; }
        };
        struct BSlot {
            bool active = false, stop = false;
            int x = 0, p = 0;                  // the token the next window feeds, at position p
            int64_t produced = 0, max_new = 0;
            double t0 = 0;
            float temp = 0, top_p = 1, min_p = 0;
            int top_k = 0;
            std::mt19937_64 rng;
            RouteCls cls;
            Q36Grammar grammar;
            std::vector<PrefixPending> prefix_pending;
            ds41_attn::Stats attention_stats;
        };
        std::vector<Conv> cv((size_t) NS);
        std::vector<BSlot> bs((size_t) NS);
        std::vector<RouteCls> cls_seen;      // routing classes by id (the planner compares ids)
        auto cls_id = [&](const RouteCls & c) -> int {
            for (size_t i = 0; i < cls_seen.size(); ++i) if (cls_seen[i] == c) return (int) i;
            cls_seen.push_back(c);
            return (int) cls_seen.size() - 1;
        };
        int gslot = -1;                      // the slot of the request on the control lines (-1: none)
        int64_t batch_epoch = 0;             // bumped by every window / admission / swap (DSpark's window is the solo path's)
#if defined(DS41_HAVE_DSPARK)
        int dsp_slot = -1;
        int64_t dsp_epoch = -1;
#endif
        auto conv_pos = [&](int s) -> int64_t {   // the positions slot s's conversation has in its state
            const std::vector<int> & h = s == gslot ? hist : cv[(size_t) s].hist;
            const int sl = s == gslot ? snap_len : cv[(size_t) s].snap_len;
            return std::max<int64_t>((int64_t) h.size(), sl);
        };
        Ds41SlotsStub stub;
        if (NS > 0 && !slots_core)
            stub.init(dense, NS, conv_pos, [&]() { if (pool_on) pool.fence(); });
        auto bind = [&](int s) -> bool {
            if (slots_core ? !ds41_k_bind(dense, s) : !stub.bind_slot(s, ferr)) {
                if (slots_core) ferr = dense.last_error();
                return false;
            }
            return true;
        };
        auto conv_swap = [&](Conv & c) {   // the request path's locals <-> a slot's record
            std::swap(hist, c.hist);
            std::swap(live_id, c.live_id);
            std::swap(snap_len, c.snap_len);
            std::swap(snap_logits, c.snap_logits);
            std::swap(snap_seed, c.snap_seed);
            std::swap(snap_seed_n, c.snap_seed_n);
            std::swap(live_dirty, c.live_dirty);
            std::swap(live_prefix_identity, c.persistent_identity);
            std::swap(live_prefix_pending, c.prefix_pending);
        };
        // exchange two idle slots' conversations (device state and records): a conversation moves to the slot id the
        // server asked for, or the one a yielded read waits in
        auto swap_conv = [&](int x, int y) -> bool {
            if (x == y) return true;
            if (slots_core ? !ds41_k_swap(dense, x, y) : !stub.swap_slots(x, y, ferr)) {
                if (slots_core) ferr = dense.last_error();
                return false;
            }
            std::swap(cv[(size_t) x], cv[(size_t) y]);
            ++batch_epoch;
            return true;
        };
        // what slot s's live state offers a prompt (the request path's own rules): its history continued, or its
        // snapshot restored
        auto live_offer = [&](const Conv & c, const std::vector<int> & q, const std::vector<uint64_t> & qid) -> int {
            const size_t l = conv_common_prefix(c.hist.data(), c.live_id.data(), c.live_id.size(), c.hist.size(), q.data(),
                                                qid.data(), qid.size(), q.size());
            if (!c.hist.empty() && l == c.hist.size() && l < q.size()) return (int) l;
            if (!c.hist.empty() && l == c.hist.size() && l == q.size() && l >= 2 && !c.live_dirty &&
                (c.snap_len < 0 || (size_t) c.snap_len < q.size()))
                return (int) l - 1;   // (cont_last below)
            if (c.snap_len > 0 && l >= (size_t) c.snap_len && (size_t) c.snap_len <= q.size()) return c.snap_len;
            return 0;
        };
        auto any_active = [&]() { for (const BSlot & b : bs) if (b.active) return true; return false; };
        // a conversation that has ended in its slot goes to the pool (its turn boundary, as save_live)
        auto save_conv = [&](int s, const char * why) {
            Conv & c = cv[(size_t) s];
            if (!pool_on || c.snap_len < std::max(1, park_min) || c.hist.size() < (size_t) c.snap_len) return;
            if (!bind(s)) { std::fprintf(stderr, "strata batch: slot %d: %s\n", s, ferr.c_str()); return; }
            const double t0 = now_ms();
            std::string perr;
            const int64_t id = pool.save(dense, c.hist.data(), c.live_id.data(), c.live_id.size(), c.snap_len,
                                         c.snap_logits.empty() ? nullptr : c.snap_logits.data(), c.snap_logits.size(), perr);
            note_pool_identity(id, c.persistent_identity);
            std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu (%s, slot %d%s%s)\n",
                         id ? "parked" : "skipped", c.snap_len, now_ms() - t0, pool.size(), pool.bytes(), pool.evictions(), why,
                         s, id ? "" : ": ", id ? "" : perr.c_str());
        };
        auto try_line = [&](std::string & out) -> bool {
            std::lock_guard<std::mutex> lk(qm);
            if (q.empty()) return false;
            out = q.front();
            q.pop_front();
            return true;
        };
        // the slot lines that may come while a prompt is read: BSTOP is taken at once; BYIELD (`yield`: the slot it
        // names, else -1) - the rest wait their turn
        auto take_slot_lines = [&](int * yield) {
            std::lock_guard<std::mutex> lk(qm);
            for (auto it = q.begin(); it != q.end();) {
                if (it->rfind("BSTOP ", 0) == 0) {
                    const int b = std::atoi(it->c_str() + 6);
                    if (b >= 0 && b < NS) {
                        bs[(size_t) b].stop = true;
                        if (!bs[(size_t) b].active) {
                            if (b == gslot) live_prefix_pending.clear();
                            else cv[(size_t) b].prefix_pending.clear();
                        }
                    }
                    it = q.erase(it);
                } else if (it->rfind("BYIELD", 0) == 0) {
                    if (yield) *yield = it->size() > 7 ? std::atoi(it->c_str() + 7) : -1;
                    it = q.erase(it);
                } else {
                    ++it;
                }
            }
        };
        auto set_class = [&](const RouteCls & c) {   // the dense half's decode biases for this window's rows
            if (a.route_bias != c.rb || a.route_bias_file != c.rbf || !bias_now) {
                a.route_bias = c.rb;
                a.route_bias_file = c.rbf;
                bias_now = true;
                apply_bias();
            }
            if ((c.prot != cur_rprot || c.pool != cur_rpool) && dense.set_route_select(c.prot, c.pool)) {
                cur_rprot = c.prot;
                cur_rpool = c.pool;
            }
        };
        static const bool btrace = std::getenv("STRATA_BATCH_TRACE") != nullptr;
        // STRATA_BATCH_MIX_MAX: a BGEN prompt of at most this many new tokens is read in the windows (its rows beside
        // the decoding slots'); a longer one alone (layer-major), the slots waiting.  Default: STRATA_SERVE_STEP_MAX.
        const int mix_max = std::getenv("STRATA_BATCH_MIX_MAX") ? std::atoi(std::getenv("STRATA_BATCH_MIX_MAX")) : step_max;
        constexpr int kRows = Ds41MoeTier::kMaxMulti;
        // the prompt being read in the windows (its slot, its rows still to go, its class)
        struct Mix {
            int slot = -1, pos = 0, left = 0;
            const int * ids = nullptr;            // the whole prompt (Engram history: the 3 tokens before a pass)
            const uint64_t * rid = nullptr;
            size_t nrid = 0;
            RouteCls cls;
        };
        std::vector<float> wlog, wlog2;
        std::vector<int> wslot, wpos, wtok, wwant;
        std::vector<Ds41Dense::Row> wrows;
        Ds41RowsStep rows_step(dense, tier);
        // STRATA_BATCH_SERIAL=1: every window slot by slot through the old single-sequence path (bind + step / pass_m)
        // on the core's per-slot states - the solo engine's numbers exactly (the protocol checks), not its speed
        static const bool slots_serial = std::getenv("STRATA_BATCH_SERIAL") && std::getenv("STRATA_BATCH_SERIAL")[0] == '1';
        int win_rr = 0;
        int64_t bw_windows = 0, bw_rows = 0, bw_read = 0, bw_tokens = 0;
        double bw_ms = 0, bw_start = 0;
        // the stub's Engram history: one history for every slot, so a slot's pass at p rewrites the 3 tokens before it
        auto engram_tail = [&](int p, const int * toks, const uint64_t * idn, size_t nidn) {
            if (slots_core || p <= 0) return;
            const int h0 = std::max(0, p - 3);
            uint8_t dead[3] = { 0, 0, 0 };
            for (int i = h0; i < p; ++i) dead[i - h0] = (size_t) i < nidn && idn[(size_t) i] != 0;
            dense.set_engram_history(h0, p - h0, toks + h0, dead);
        };
        auto end_slot = [&](int b, const char * fin) {
            BSlot & sl = bs[(size_t) b];
            std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, now_ms() - sl.t0);
            sl.active = false;
            sl.stop = false;
            sl.grammar = Q36Grammar();
            publish_prefixes(sl.prefix_pending, std::strcmp(fin, "cancel") != 0 &&
                             std::strcmp(fin, "error") != 0 && std::strcmp(fin, "nonfinite") != 0 &&
                             std::strcmp(fin, "grammar") != 0);
            if (std::strcmp(fin, "nonfinite") == 0 || std::strcmp(fin, "grammar") == 0) {   // its state is not worth keeping
                cv[(size_t) b].hist.clear();
                cv[(size_t) b].live_id.clear();
                cv[(size_t) b].snap_len = -1;
            } else {
                save_conv(b, "slot done");
                if (!cv[(size_t) b].persistent_identity.empty() && std::strcmp(fin, "cancel") != 0 &&
                    std::strcmp(fin, "error") != 0 && bind(b)) {
                    const Conv & c = cv[(size_t) b];
                    persistent_save(c.persistent_identity, c.hist, c.live_id, c.snap_len,
                                    c.snap_logits, c.snap_seed, c.snap_seed_n, b);
                }
            }
            cv[(size_t) b].used = now_ms();
            if (ds41_attn::Stats::enabled()) sl.attention_stats.print();
        };
        auto flush_slot_attention = [&] {
            if (ds41_attn::Stats::enabled())
                for (const auto & slot : bs)
                    if (slot.active) slot.attention_stats.print();
        };
        // one batch window: every decoding slot of one routing class + rows of the prompt being read (`mx`); the rows
        // of each slot through the dense half: the core's begin_rows when several slots share it, else the old step /
        // pass_m on the bound slot (one slot left = the solo engine).  The read's last row's logits -> last_logits.
        auto run_window = [&](Mix * mx) -> bool {
            for (int b = 0; b < NS; ++b)   // BSTOPped slots end before their next row
                if (bs[(size_t) b].active && bs[(size_t) b].stop) end_slot(b, "cancel");
            std::vector<Ds41PlanSlot> ps((size_t) NS);
            for (int b = 0; b < NS; ++b) ps[(size_t) b] = { bs[(size_t) b].active, bs[(size_t) b].active ? cls_id(bs[(size_t) b].cls) : -1 };
            const Ds41Plan pl = ds41_plan_window(ps, mx ? mx->slot : -1, mx ? cls_id(mx->cls) : -1, mx ? mx->left : 0, kRows, win_rr);
            if (pl.cls < 0) { std::fflush(stdout); return true; }
            const double tw0 = now_ms();
            if (bw_windows == 0) bw_start = tw0;
            set_class(cls_seen[(size_t) pl.cls]);
            if (defer_vram && !cache_open) {   // a long read released the cache: it opens into what is free now
                if (!open_cache()) { std::printf("ERR batch window: VRAM seed failed: %s\n", err.c_str()); return false; }
                cache_open = true;
                set_class(cls_seen[(size_t) pl.cls]);
            }
            const int A = (int) pl.dec.size(), R = pl.read_rows, n = A + R;
            wslot.assign((size_t) n, 0); wpos.assign((size_t) n, 0); wtok.assign((size_t) n, 0);
            for (int i = 0; i < A; ++i) {
                const BSlot & sl = bs[(size_t) pl.dec[(size_t) i]];
                wslot[(size_t) i] = pl.dec[(size_t) i]; wpos[(size_t) i] = sl.p; wtok[(size_t) i] = sl.x;
            }
            for (int i = 0; i < R; ++i) {
                wslot[(size_t) (A + i)] = mx->slot; wpos[(size_t) (A + i)] = mx->pos + i; wtok[(size_t) (A + i)] = mx->ids[mx->pos + i];
            }
            const bool read_ends = R > 0 && R == mx->left;
            wlog.resize((size_t) std::max(n, 1) * (size_t) nv);
            int groups = 0;
            for (int i = 0; i < n; ++i) groups += i == 0 || wslot[(size_t) i] != wslot[(size_t) i - 1];
            bool ok = true;
            if (slots_core && groups > 1 && !slots_serial) {
                // ---- one pass over every row (the core's per-slot states, Ds41RowsStep): the dense half batched over the
                // rows, attention per slot, the tier once per layer over the union of the rows' experts
                wrows.resize((size_t) n);
                for (int i = 0; i < n; ++i) wrows[(size_t) i] = Ds41Dense::Row{ wslot[(size_t) i], wpos[(size_t) i], wtok[(size_t) i] };
                wwant.clear();
                for (int i = 0; i < A; ++i) wwant.push_back(i);
                if (read_ends) wwant.push_back(n - 1);
                std::vector<ds41_attn::Stats *> shared_attention;
                if (ds41_attn::Stats::enabled())
                    for (int b : pl.dec) shared_attention.push_back(&bs[(size_t) b].attention_stats);
                ds41_attn::StatsScope attention_scope(R > 0 && ds41_attn::stats_active ?
                    ds41_attn::stats_active->request : nullptr, &shared_attention);
                if (!rows_step.run(wrows.data(), n, wwant.data(), (int) wwant.size(), rdev1, wlog2, ferr)) ok = false;
                for (size_t k = 0; ok && k < wwant.size(); ++k)
                    std::copy_n(wlog2.data() + k * (size_t) nv, nv, wlog.data() + (size_t) wwant[k] * nv);
            } else {
                // ---- slot by slot through the old single-sequence path (the stub; or one slot in the window): the
                // read's rows last, so its slot is the bound one afterwards
                for (int i0 = 0; ok && i0 < n;) {
                    int i1 = i0 + 1;
                    while (i1 < n && wslot[(size_t) i1] == wslot[(size_t) i0]) ++i1;
                    const int s = wslot[(size_t) i0], m = i1 - i0, p0 = wpos[(size_t) i0];
                    if (!bind(s)) { ok = false; break; }
                    if (i0 < A) {
                        const Conv & c = cv[(size_t) s];
                        engram_tail(p0, c.hist.data(), c.live_id.data(), c.live_id.size());
                    } else {
                        engram_tail(p0, mx->ids, mx->rid, mx->nrid);
                    }
                    ds41_attn::StatsScope attention_scope(i0 < A ? &bs[(size_t) s].attention_stats :
                        ds41_attn::stats_active ? ds41_attn::stats_active->request : nullptr);
                    if (!(m == 1 ? step(wtok[(size_t) i0], p0) : pass_m(wtok.data() + i0, m, p0, i0 >= A))) { ok = false; break; }
                    const bool want = i0 < A || (read_ends && i1 == n);
                    if (want && !dense.logits(m - 1, 1, wlog.data() + (size_t) (i1 - 1) * nv)) { ferr = dense.last_error(); ok = false; }
                    i0 = i1;
                }
            }
            if (!ok) {
                std::printf("ERR batch window: %s\n", ferr.c_str());
                std::fflush(stdout);
                return false;
            }
            ++batch_epoch;
            for (int i = 0; i < A; ++i) {
                const int b = pl.dec[(size_t) i];
                BSlot & sl = bs[(size_t) b];
                const float * lg = wlog.data() + (size_t) i * nv;
                bool finite = true;
                for (int v = 0; v < nv && finite; ++v) finite = std::isfinite(lg[v]);
                if (!finite) {
                    std::fprintf(stderr, "strata batch: non-finite logits in slot %d at position %d: it ends (BDONE nonfinite)\n", b, sl.p);
                    end_slot(b, "nonfinite");
                    continue;
                }
                const int y = grammar_sample(sl.grammar, lg, nv, sl.temp, sl.top_k, sl.top_p, sl.min_p, sl.rng);
                if (y < 0) { end_slot(b, y == -2 ? "nonfinite" : "grammar"); continue; }
                sl.grammar.accept(y);
                cv[(size_t) b].hist.push_back(sl.x);   // the fed token is in the slot's state now
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                ++bw_tokens;
                const char * fin = is_stop(y) ? "stop" : sl.stop ? "cancel" : (sl.produced >= sl.max_new && sl.max_new > 0) ? "length"
                                 : sl.p + 2 > ctxv ? "length" : nullptr;
                if (fin) { end_slot(b, fin); continue; }
                sl.x = y;
                sl.p += 1;
            }
            if (R > 0) {
                if (read_ends) std::copy(wlog.begin() + (size_t) (n - 1) * nv, wlog.begin() + (size_t) n * nv, last_logits.begin());
                mx->pos += R;
                mx->left -= R;
            }
            std::fflush(stdout);
            tier.rebalance_tick();
            const double wms = now_ms() - tw0;
            ++bw_windows;
            bw_rows += A;
            bw_read += R;
            bw_ms += wms;
            if (btrace) {
                std::string who;
                for (int i = 0; i < A; ++i) who += (i ? "," : "") + std::to_string(pl.dec[(size_t) i]);
                std::fprintf(stderr, "strata batch: window %lld class %d (bias %.2f/%.2f) decode [%s] read %d%s - %.1f ms\n",
                             (long long) bw_windows, pl.cls, cls_seen[(size_t) pl.cls].rb, cls_seen[(size_t) pl.cls].rbf,
                             who.c_str(), R, R ? (" of slot " + std::to_string(mx->slot)).c_str() : "", wms);
            }
            if (!any_active() && !(mx && mx->left > 0)) {   // all idle: one line for the run of windows
                const double wall = now_ms() - bw_start;
                std::fprintf(stderr, "strata batch: %lld windows, %lld decode rows + %lld prompt rows in %.2f s (windows %.2f s) = "
                                     "%.1f tok/s decoded, %.2f rows/window\n", (long long) bw_windows, (long long) bw_rows,
                             (long long) bw_read, wall / 1000.0, bw_ms / 1000.0, 1000.0 * bw_tokens / std::max(wall, 1e-9),
                             (double) (bw_rows + bw_read) / std::max<int64_t>(1, bw_windows));
                if (slots_core && !slots_serial) std::fprintf(stderr, "strata batch: rows passes: %s\n", rows_step.stats_line(true).c_str());
                bw_windows = bw_rows = bw_read = bw_tokens = 0;
                bw_ms = 0;
            }
            return true;
        };
        // the slot of a request: an admission (BGEN) takes its slot - first exchanged with an idle slot whose live state
        // offers more of the prompt; a solo request (GEN) the idle slot that offers the most, else an empty one, else
        // the one used longest ago.  -1: no slots.
        auto pick_slot = [&](int admit, const std::vector<int> & q, const std::vector<uint64_t> & qid) -> int {
            if (NS <= 0) return -1;
            auto empty = [&](int k) { return cv[(size_t) k].hist.empty() && cv[(size_t) k].snap_len < 0; };
            int target = admit, best = admit >= 0 ? live_offer(cv[(size_t) admit], q, qid) : -1, bk = -1;
            for (int k = 0; k < NS; ++k) {
                if (k == admit || bs[(size_t) k].active) continue;
                const int o = live_offer(cv[(size_t) k], q, qid);
                if (admit >= 0) {
                    if (o > best) { best = o; bk = k; }
                } else if (target < 0 || o > best ||
                           (o == best && (empty(k) != empty(target) ? empty(k) : cv[(size_t) k].used < cv[(size_t) target].used))) {
                    target = k;
                    best = o;
                }
            }
            if (admit >= 0 && bk >= 0) {
                if (swap_conv(admit, bk)) std::fprintf(stderr, "strata batch: slot %d takes slot %d's conversation (%d tokens of the prompt)\n", admit, bk, best);
                else std::fprintf(stderr, "strata batch: swap %d <-> %d failed: %s\n", admit, bk, ferr.c_str());
            }
            return target;
        };
        if (NS > 0)
            std::fprintf(stderr, "serve: batch slots %d (%s), prompts of <= %d new tokens read in the windows\n", NS,
                         !slots_core ? "stub" : slots_serial ? "core, windows slot by slot" : "core", mix_max);
        for (;;) {
            if (NS > 0 && any_active()) {   // slots decoding: a window whenever no line is waiting
                if (!try_line(line)) {
                    if (!run_window(nullptr)) {
                        flush_slot_attention();
                        std::fflush(stdout); std::fflush(stderr); std::_Exit(1);
                    }
                    continue;
                }
            } else if (!next_line(line)) {
                break;
            }
            if (line == "QUIT") break;
            if (line == "STOP" || line.empty()) continue;
            if (line == "CHECKPOINT_PAUSE" || line == "CHECKPOINT_RESUME") {
                // The server drains requests before PAUSE and sends RESUME after
                // driver restore/unlock (also after a recoverable checkpoint failure).
                // Neither command is a prompt: leave vision and every slot unchanged.
                if (any_active()) {
                    std::printf("ERR %s: batch slots are active\n", line.c_str());
                } else {
#ifdef STRATA_ENABLE_CUDA
                    if (checkpoint_backends.empty()) {
                        std::printf("ERR %s: no CUDA backend\n", line.c_str());
                    } else if (line == "CHECKPOINT_PAUSE") {
                        if (!checkpoint_clock_paused) {
                            checkpoint_pause_started_us = ggml_time_us();
                            checkpoint_clock_paused = true;
                        }
                        std::printf("CHECKPOINT_PAUSED\n");
                    } else {
                        int64_t paused_us = 0, graph_execs = 0;
                        if (checkpoint_clock_paused) {
                            paused_us = std::max<int64_t>(0, ggml_time_us() - checkpoint_pause_started_us);
                            for (ggml_backend_t backend : checkpoint_backends)
                                graph_execs += ggml_backend_cuda_graph_cache_shift_age(backend, paused_us);
                            checkpoint_clock_paused = false;
                            checkpoint_pause_started_us = 0;
                        }
                        std::fprintf(stderr, "serve: checkpoint clock resumed: paused_us=%lld graph_execs=%lld; "
                                             "model, KV and expert-cache state retained\n",
                                     (long long) paused_us, (long long) graph_execs);
                        std::printf("CHECKPOINT_RESUMED paused_us=%lld graph_execs=%lld\n",
                                    (long long) paused_us, (long long) graph_execs);
                    }
#else
                    std::printf("ERR %s: CUDA checkpoint is unsupported in this build\n", line.c_str());
#endif
                }
                std::fflush(stdout);
                continue;
            }
            // (local) disk sessions: SAVE <path> | RESTORE <path> between requests - the live conversation at its turn
            // boundary, the state a pool record holds (ds41_session_file.hpp).  Answers SAVED / RESTORED <tokens> <bytes>
            // <ms>, or SERR <invalid|storage|memory|io> 0 <reason> with the live state unchanged.
            if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
                const bool save = line[0] == 'S';
                const std::string path = line.substr(save ? 5 : 8);
                const double t0 = now_ms();
                auto serr = [&](const char * kind, std::string why) {
                    for (char & c : why) if (c == '\n' || c == '\r') c = ' ';
                    std::fprintf(stderr, "strata serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(), why.c_str());
                    std::printf("SERR %s 0 %s\n", kind, why.c_str());
                    std::fflush(stdout);
                };
                if (path.empty()) { serr("invalid", "missing path"); continue; }
                if (NS > 0 || pipe.n_stages() > 1) { serr("invalid", "session files need one stage and no batch slots"); continue; }
                std::vector<std::string> fp_files = strata::gguf_split_paths(a.model);
                for (const auto & e : a.engram) fp_files.push_back(e);
                const uint64_t fp = ds41_session_fingerprint(fp_files, G.n_layer, ctx);
                std::string serr_msg;
                const char * kind = "io";
                size_t bytes = 0;
                if (save) {
                    if (snap_len < 1 || hist.size() < (size_t) snap_len || dense.parked()) {
                        serr("invalid", "no complete session to save");
                        continue;
                    }
                    if (pool_on) {   // a queued pool save may still be reading the device state
                        std::string ferr2;
                        pool.fence(&ferr2);
                    }
                    if (!ds41_session_save(path, dense, fp, hist.data(), live_id.data(), live_id.size(), snap_len, snap_logits,
                                           bytes, serr_msg, kind)) {
                        serr(kind, serr_msg);
                        continue;
                    }
                    std::fprintf(stderr, "strata serve: session saved %d tokens, %zu bytes to %s in %.1f ms\n", snap_len, bytes,
                                 path.c_str(), now_ms() - t0);
                    std::printf("SAVED %d %zu %.1f\n", snap_len, bytes, now_ms() - t0);
                } else {
                    Ds41SessionImage img;
                    if (!ds41_session_read(path, dense, fp, img, bytes, serr_msg, kind)) {
                        serr(kind, serr_msg);
                        continue;
                    }
                    save_live("session restore");   // the outgoing conversation stays reachable from the pool
                    if (pool_on) {
                        std::string ferr2;
                        pool.fence(&ferr2);
                    }
                    if (dense.parked()) dense.drop_park();
                    ds41_session_apply(dense, img);
                    dense.rearm((int) img.n);
                    dense.restore();
                    hist = img.tokens;
                    live_id = img.ident;
                    snap_len = (int) img.n;
                    snap_logits = img.logits;
                    snap_seed_n = 0;
                    live_dirty = false;
                    previous_vision = !img.ident.empty();
#if defined(DS41_HAVE_DSPARK)
                    dsp_next = -1;
#endif
                    std::fprintf(stderr, "strata serve: session restored %lld tokens, %zu bytes from %s in %.1f ms\n",
                                 (long long) img.n, bytes, path.c_str(), now_ms() - t0);
                    std::printf("RESTORED %lld %zu %.1f\n", (long long) img.n, bytes, now_ms() - t0);
                }
                std::fflush(stdout);
                continue;
            }
#ifdef STRATA_ENABLE_CUDA
            if (checkpoint_clock_paused) {
                // No new graph may be created or used during the measured pause.
                std::printf("ERR checkpoint clock is paused; CHECKPOINT_RESUME is required\n");
                std::fflush(stdout);
                continue;
            }
#endif
            // (local, rb21) LEND <MiB> between requests - serve_ds41's GPU image encoder (vision "lend_mib"), a CUDA
            // process of its own, is about to run: hand it the VRAM cache's tail now, a part of the slots the next batch
            // borrow gives back anyway.  A fixed size, no free-VRAM reading.  The next GEN's batch then evicts only the
            // rest of its own borrow, so the cache it reads with and the regrow after it are the ones it has without a
            // LEND; a turn without a batch borrow puts the lent tail back before it reads.  Answers LENT <slots> <MiB>
            // <free MiB> (0 0: nothing lent - no open cache, or a lend is out already), or ERR LEND <why> (unchanged).
            if (line.rfind("LEND ", 0) == 0) {
                const double mib = std::atof(line.c_str() + 5);
                auto free_mib = [&]() -> long long {
                    if (mc.cpu_only || pipe.n_stages() < 1) return -1;
#ifdef STRATA_ENABLE_CUDA
                    cudaSetDevice(pipe.stages[0].cuda_device);
#endif
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(pipe.stages[0].backend), &fr, &tot);
                    return (long long) (fr >> 20);
                };
                if (!(mib > 0) || (NS > 0 && any_active())) {
                    std::printf("ERR LEND %s\n", mib > 0 ? "slots are decoding" : "expected: LEND <MiB>");
                    std::fflush(stdout);
                    continue;
                }
                if (mc.cpu_only || !defer_vram || !cache_open || !lent.empty()) {
                    std::printf("LENT 0 0 %lld\n", free_mib());
                    std::fflush(stdout);
                    continue;
                }
                std::string lerr;
                lent.assign((size_t) pipe.n_stages(), 0);
                int64_t n = 0;
                int st = 0;
                for (; st < pipe.n_stages(); ++st) {
                    std::string sk;
                    const int64_t b0 = pipe.tier(st).cache_bytes();
                    const int64_t g = pipe.tier(st).shrink_cache_for((int64_t) (mib * 1048576.0), sk, false, true);
                    if (g < 0) { lerr = sk; break; }
                    lent[(size_t) st] = b0 - pipe.tier(st).cache_bytes();
                    n += g;
                }
                if (st < pipe.n_stages()) {   // the stages that lent already take their tail back
                    for (int k = 0; k < st; ++k) { std::string sk; (void) pipe.tier(k).regrow_cache(sk); }
                    lent.clear();
                    std::fprintf(stderr, "serve: LEND %.0f MiB refused: %s\n", mib, lerr.c_str());
                    std::printf("ERR LEND %s\n", lerr.c_str());
                    std::fflush(stdout);
                    continue;
                }
                lent_n = n;
                int64_t lb = 0;
                for (const int64_t x : lent) lb += x;
                const long long fm = free_mib();
                std::fprintf(stderr, "serve: LEND: %lld tail slots (%.2f GiB) lent to the image encoder, %lld MiB free\n",
                             (long long) n, lb / 1073741824.0, fm);
                std::printf("LENT %lld %lld %lld\n", (long long) n, (long long) (lb >> 20), fm);
                std::fflush(stdout);
                continue;
            }
            // the slot lines: BSTOP ends a slot at its next window; BYIELD for a read that has ended meanwhile; BGEN
            // <slot> <max_new> .. reads the prompt into <slot> as a GEN 1, then the slot decodes on (BADM)
            int admit = -1;
            long long admit_max = 0;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < NS) {
                    bs[(size_t) b].stop = true;
                    if (!bs[(size_t) b].active) cv[(size_t) b].prefix_pending.clear();
                }
                continue;
            }
            if (line.rfind("BYIELD", 0) == 0) continue;
            if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
                const bool bimg = line.rfind("BGENI ", 0) == 0;
                char * e1 = nullptr;
                const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
                char * e2 = nullptr;
                const long long mn = std::strtoll(e1, &e2, 10);
                if (b < 0 || b >= NS || bs[(size_t) b].active || mn < 1 || e2 == e1) {
                    std::printf("ERR BGEN: no such free slot (--batch-slots %d) or a bad max_new\n", NS);
                    std::fflush(stdout);
                    continue;
                }
                admit = (int) b;
                admit_max = mn;
                line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
            }
            dense.clear_vision();
            if (previous_vision && !pool_on) {   // the single park: token-only reuse, an image prompt is never continued
                hist.clear();
                live_id.clear();
                snap_len = -1;
                previous_vision = false;
            }
            // GENI = GEN with an image-embedding file: GENI <max_new> [k=v ..] <embeddings file> <ids csv> (the file
            // holds one strata-vision record per image, in prompt order; the engine lands them on the image_token runs).
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!geni && line.rfind("GEN ", 0) != 0) { std::printf("ERR unsupported command\n"); std::fflush(stdout); continue; }
            ds41_attn::RequestStats attention;
            ds41_attn::StatsScope attention_scope(&attention.stats);
            std::istringstream ss(line);
            std::string w, csv, emb_file;
            int max_new = 0, tk = 0;
            std::string grammar_path, grammar_prefix, grammar_after;
            Q36Grammar grammar;
            float temp = a.temp, top_p = 1.0f, min_p = 0.0f;
            bool req_seeded = false;   // seed=N: the generator restarts at N (else it goes on from the last request's draws)
            uint64_t req_seed = 0;
            float req_rb = cfg_route_bias, req_rbf = cfg_route_bias_file, req_rbr = cfg_route_bias_remote;
            int req_rprot = cfg_rprot, req_rpool = cfg_rpool;
            std::vector<uint64_t> req_img_keys;   // img_keys=<hex>,<hex>.. (GENI): the server's key per picture, in prompt order
            ss >> w >> max_new;
            while (ss >> w) {
                const size_t eq = w.find('=');
                if (eq == std::string::npos) {   // the two positionals: GENI's embeddings file then the csv (GEN: just the csv)
                    if (geni && emb_file.empty()) emb_file = w; else csv = w;
                    continue;
                }
                const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                if (k == "grammar") grammar_path = v;
                else if (k == "grammar_after") grammar_after = v;
                else if (k == "grammar_prefix") grammar_prefix = v;
                else if (k == "temperature") temp = (float) std::atof(v.c_str());
                else if (k == "top_p") top_p = (float) std::atof(v.c_str());
                else if (k == "top_k") tk = std::atoi(v.c_str());
                else if (k == "min_p") min_p = (float) std::atof(v.c_str());
                else if (k == "seed") { req_seed = (uint64_t) std::atoll(v.c_str()); rng.seed(req_seed); req_seeded = true; }
                else if (k == "route_bias") req_rb = std::max(0.0f, (float) std::atof(v.c_str()));
                else if (k == "route_bias_file") req_rbf = std::max(0.0f, (float) std::atof(v.c_str()));
                else if (k == "route_bias_remote") req_rbr = std::max(0.0f, (float) std::atof(v.c_str()));
                else if (k == "route_protect") req_rprot = std::max(0, std::atoi(v.c_str()));
                else if (k == "route_pool") req_rpool = std::max(0, std::atoi(v.c_str()));
                else if (k == "img_keys") {
                    std::stringstream ks(v);
                    std::string h;
                    while (std::getline(ks, h, ',')) {
                        char * e = nullptr;
                        const unsigned long long x = std::strtoull(h.c_str(), &e, 16);
                        if (h.empty() || !e || *e != '\0') { req_img_keys.clear(); break; }
                        req_img_keys.push_back((uint64_t) x);
                    }
                }
            }
            // a changed bias is applied again just before the decode: a repeated prompt (regenerate) runs no prompt pass,
            // and the passes are what turn the decode bias on - without this it decoded with the previous request's
            bool bias_changed = false;
            if (req_rb != a.route_bias || req_rbf != a.route_bias_file || req_rbr != a.route_bias_remote) {
                a.route_bias = req_rb;
                a.route_bias_file = req_rbf;
                a.route_bias_remote = req_rbr;
                bias_changed = true;
                std::fprintf(stderr, "serve: decode route bias %.2f, remote %.2f, file penalty %.2f%s\n", req_rb, req_rbr, req_rbf,
                             (req_rb == 0.0f && req_rbf == 0.0f && req_rbr == 0.0f) ? " (exact routing)" : "");
            }
            if ((req_rprot != cur_rprot || req_rpool != cur_rpool) && dense.set_route_select(req_rprot, req_rpool)) {
                cur_rprot = req_rprot;
                cur_rpool = req_rpool;
                std::fprintf(stderr, "serve: smart routing: exact top %d always kept, picks inside the exact top %d%s\n",
                             req_rprot, req_rpool, (req_rprot == 0 && req_rpool == 0) ? " (off: the flat bias)" : "");
            }
            // a sampled request's settings and seed in the log (the server sends a seed with every request, a new one when
            // the client gives none: "seed": N repeats a turn on the same build, prompt and routing)
            if (temp > 0.0f) {
                const std::string seed_s = req_seeded ? std::to_string((unsigned long long) req_seed) : "none (the running generator)";
                std::fprintf(stderr, "serve: sampling temperature %.2f, top_k %d, top_p %.2f, min_p %.2f, seed %s\n", temp, tk,
                             top_p, min_p, seed_s.c_str());
            }
            std::vector<int> ids = csv.empty() ? std::vector<int>() : parse_csv(csv);
            if (ids.empty()) { std::printf("ERR empty prompt\n"); std::fflush(stdout); continue; }
            if ((int64_t) ids.size() + std::max(0, max_new) > ctxv) {
                std::printf("ERR prompt (%zu) + max tokens (%d) exceed the context (%d)\n", ids.size(), max_new, ctxv);
                std::fflush(stdout);
                continue;
            }
            try {
                auto strict_id = [&](const std::string & value) {
                    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                        throw std::runtime_error("invalid grammar token id");
                    const unsigned long long token = std::stoull(value);
                    if (token >= (unsigned long long) nv) throw std::runtime_error("grammar token out of vocabulary");
                    return (int) token;
                };
                const int after = grammar_after.empty() ? -1 : strict_id(grammar_after);
                if (grammar_path.empty() && (!grammar_prefix.empty() || after >= 0))
                    throw std::runtime_error("grammar replay/after requires grammar");
                if (!grammar_path.empty()) {
                    if (!grammar_vocab) grammar_vocab.reset(new Q36Vocabulary(a.model));
                    if ((uint64_t) G.eos >= (uint64_t) nv) throw std::runtime_error("invalid DeepSeek end token");
                    grammar_vocab->prepare(grammar, grammar_path, after, (int) G.eos);
                    if (grammar.vocab_size() != nv) throw std::runtime_error("grammar vocabulary size mismatch");
                    if (!grammar_prefix.empty()) {
                        if (grammar_prefix.back() == ',') throw std::runtime_error("invalid grammar_prefix");
                        std::stringstream replay(grammar_prefix);
                        std::string value;
                        int count = 0;
                        while (std::getline(replay, value, ',')) {
                            if (++count > ctxv) throw std::runtime_error("grammar_prefix exceeds context");
                            const int token = strict_id(value);
                            float permitted = 0.f;
                            grammar.mask(&permitted, &token, 1);
                            if (!std::isfinite(permitted))
                                throw std::runtime_error("grammar_prefix violates grammar");
                            if (is_stop(token)) throw std::runtime_error("grammar_prefix contains terminal token");
                            grammar.accept(token);
                        }
                    }
                }
            } catch (const std::exception & error) {
                std::printf("ERR grammar: %s\n", error.what());
                std::fflush(stdout);
                continue;
            }
            // vision: resolve this request's image rows onto its image_token runs and hand them to the dense layers
            std::vector<float> vis_rows;
            std::vector<int64_t> vis_pos;
            std::vector<uint64_t> rid;   // this prompt's position identities (empty: all text)
            const bool is_vision = geni;
            if (is_vision) {
                if (!dense.vision()) { std::printf("ERR image input requires --vision\n"); std::fflush(stdout); continue; }
                std::string verr;
                std::vector<std::vector<float>> recs;
                std::vector<int64_t> counts;
                const int64_t ne = dense.geom().n_embd;
                if (!read_sve1(emb_file, recs, counts, ne, (int64_t) ids.size(), verr)
                    || !map_vision(ids, a.image_token, recs, counts, vis_rows, vis_pos, verr)) {
                    std::printf("ERR %s\n", verr.c_str()); std::fflush(stdout); continue;
                }
                if (vis_rows.empty()) { std::printf("ERR GENI prompt has no image tokens\n"); std::fflush(stdout); continue; }
                if (pool_on) {
                    // every image span is the same run of image_token: the positions' identities tell the pictures
                    // apart - the server's key for picture k (img_keys=, its normalized bytes' hash) or, without
                    // keys, a hash of its rows - so reuse compares (token, identity) and an image prompt reuses too
                    rid.assign(ids.size(), 0);
                    const bool keyed = req_img_keys.size() == recs.size();
                    size_t r = 0;
                    for (size_t k = 0; k < recs.size(); ++k) {
                        uint64_t key = 0;
                        if (keyed) key = conv_mix64(req_img_keys[k]);
                        else {
                            key = conv_fnv1a(&counts[k], sizeof(counts[k]));
                            key = conv_fnv1a(recs[k].data(), recs[k].size() * sizeof(float), key);
                        }
                        for (int64_t j = 0; j < counts[k] && r < vis_pos.size(); ++j, ++r)
                            rid[(size_t) vis_pos[r]] = conv_img_ident(key, j);
                    }
                } else {
                    // the single park: an image prompt prefills fresh (a token-only reuse test would "continue" a
                    // different image: same ids, different embeddings).  Empty hist / no snapshot / no park.
                    dense.drop_park();
                    park_hist.clear();
                    hist.clear();
                    live_id.clear();
                    snap_len = -1;
                }
                dense.set_vision(vis_rows.data(), vis_pos.data(), (int) vis_pos.size());
                previous_vision = true;
            } else {
                dense.clear_vision();
            }
            // batch slots: the request works in its slot (an admission's, or the idle one that offers the most): the dense
            // half is bound to it, and hist / live_id / snap_len / .. below are its conversation until this iteration ends
            const int my_slot = pick_slot(admit, ids, rid);
            struct SlotScope {
                std::function<void()> f;
                ~SlotScope() { if (f) f(); }
            } slot_scope;
            if (my_slot >= 0) {
                if (!bind(my_slot)) {
                    std::printf("ERR batch slot %d: %s\n", my_slot, ferr.c_str());
                    std::fflush(stdout);
                    continue;
                }
                conv_swap(cv[(size_t) my_slot]);
                gslot = my_slot;
                if (btrace) std::fprintf(stderr, "strata batch: request in slot %d (%s)\n", my_slot, admit >= 0 ? "BGEN" : "GEN");
                slot_scope.f = [&, my_slot]() {
                    conv_swap(cv[(size_t) my_slot]);
                    cv[(size_t) my_slot].used = now_ms();
                    gslot = -1;
                    feed_yield = nullptr;
                    dense.clear_vision();   // a window's rows are text (and these rows die with the request)
                };
#if defined(DS41_HAVE_DSPARK)
                if (admit < 0 && (my_slot != dsp_slot || batch_epoch != dsp_epoch)) dsp_next = -1;   // another conversation
#endif
                if (admit >= 0) ++batch_epoch;
            }
            // A source-KV anchor is not a reusable live conversation until its
            // native late-layer replay completes. Early errors must not leave an
            // apparently valid short history in a reused slot.
            bool restore_needs_replay = false;
            SlotScope replay_scope;
            if (!persistent_base.empty()) replay_scope.f = [&]() {
                if (restore_needs_replay) {
                    hist.clear(); live_id.clear(); snap_len = -1;
                    snap_logits.clear(); snap_seed.clear(); snap_seed_n = 0;
                    live_prefix_identity.clear();
                    live_prefix_pending.clear();
                }
            };
            std::string request_prefix_identity;
            if (!persistent_base.empty() && core::prefix::image_state_allowed(
                    std::any_of(rid.begin(),rid.end(),[](uint64_t value){return value!=0;}))) {
                // Preserve exact float bits in the computation identity (decimal rounding is unsafe).
                uint32_t rb, rbf, rbr;
                std::memcpy(&rb, &req_rb, 4); std::memcpy(&rbf, &req_rbf, 4); std::memcpy(&rbr, &req_rbr, 4);
                request_prefix_identity = persistent_base + "/route/" + std::to_string(rb) + "/" +
                    std::to_string(rbf) + "/" + std::to_string(rbr) + "/" + std::to_string(req_rprot) + "/" + std::to_string(req_rpool);
                try {
                    const auto cells = ds41_persistent_cells(ids, rid, ids.size());
                    const size_t common = conv_common_prefix(hist.data(), live_id.data(), live_id.size(), hist.size(),
                                                             ids.data(), rid.data(), rid.size(), ids.size());
                    int64_t offered = snap_len > 0 && common >= (size_t) snap_len ? snap_len : 0;
                    if (!hist.empty() && common == hist.size() && common < ids.size()) offered = common;
                    if (pool_on) {
                        const auto match = pool.best_prefix(ids.data(), rid.data(), rid.size(), ids.size());
                        int64_t pool_offer = match.resume();
                        const bool exact = match.pos > 0 && match.pos == (int64_t) ids.size();
                        if ((exact && !match.has_logits) || (!exact && pool_offer >= (int64_t) ids.size())) pool_offer = 0;
                        offered = std::max(offered, pool_offer);
                    }
                    auto cancelled = [&]() { return persistent_cancelled(my_slot); };
                    const double start = now_ms();
                    auto disk = persistent_prefix.find(request_prefix_identity, cells, cells.size(), cancelled, (size_t) offered * 2);
                    bool disk_replay = false;
                    if (enc_skip && ER > 0 && ids.size() > (size_t) ER) {
                        const size_t floor = disk ? disk->cells.size() : (size_t) offered * 2;
                        auto anchor = persistent_prefix.find(request_prefix_identity + "/anchor-replay/" + std::to_string(ER),
                                                             cells, (ids.size() - (size_t) ER) * 2, cancelled, floor);
                        if (anchor) { disk = std::move(anchor); disk_replay = true; }
                    }
                    if (disk && disk->cells.size() % 2 == 0 && disk->cells.size() / 2 > (size_t) offered) {
                        // Allocate request metadata before the native commit. Allocation failure
                        // must leave the previous slot and its owner/history consistent.
                        const size_t restored_tokens = disk->cells.size() / 2;
                        std::vector<int> restored_hist(ids.begin(), ids.begin() + restored_tokens);
                        std::vector<uint64_t> restored_images(rid.begin(), rid.begin() + std::min(rid.size(), restored_tokens));
                        std::string restored_identity = request_prefix_identity;
                        Ds41PersistentBoundary state;
                        std::string error;
                        if (ds41_restore_persistent(dense, disk->payload, disk->cells.size() / 2, (size_t) nv, disk_replay,
                                                     cancelled, state, error)) {
                            hist.swap(restored_hist);
                            live_id.swap(restored_images);
                            snap_len = disk_replay ? -1 : (int) state.pos;
                            snap_logits = std::move(state.logits);
                            snap_seed = std::move(state.seed); snap_seed_n = state.seed_rows;
                            live_dirty = false; live_prefix_identity.swap(restored_identity);
                            restore_needs_replay = disk_replay;
#if defined(DS41_HAVE_DSPARK)
                            dsp_next = -1;
#endif
                            std::fprintf(stderr, "serve: persistent prefix restored=%lld new=%zu replay=%lld io_ms=%.3f\n",
                                         (long long) state.pos, ids.size() - (size_t) state.pos,
                                         (long long) (disk_replay ? ER : 0), now_ms() - start);
                            remember_saved(saved_mark(request_prefix_identity, disk->cells));
                        } else std::fprintf(stderr, "serve: persistent prefix miss (%s)\n", error.c_str());
                    }
                } catch (...) { std::fprintf(stderr, "serve: persistent prefix miss (host allocation)\n"); }
            }
            size_t lcp = conv_common_prefix(hist.data(), live_id.data(), live_id.size(), hist.size(), ids.data(), rid.data(),
                                            rid.size(), ids.size());
            // batch slots: the live state holds the WHOLE prompt (a solo request STOPped for a promotion fed its last token
            // before it saw the STOP): continue it by re-feeding that one token instead of restoring the prompt's snapshot
            // and re-reading everything generated since (the ring and ratio-2 states are position-indexed: re-feeding the
            // last position writes what is there)
            const bool cont_last = NS > 0 && !hist.empty() && lcp == hist.size() && lcp == ids.size() && lcp >= 2 && !live_dirty &&
                                   (snap_len < 0 || (size_t) snap_len < ids.size());
            // ... and such a request (the prompt is the slot's own history - its turn and what it generated - plus at most
            // the last generated token) keeps the turn's snapshot at the prompt's end: a promotion is not a turn boundary,
            // and the client's next turn (or the same prompt again) resumes at that end, not 2 tokens into the reply
            // (20.10 card: snapshots taken at prompt + 2 left 5 of 8 conversations unreachable at N=8)
            const bool keep_snap = NS > 0 && snap_len > 0 && !hist.empty() && lcp + 1 >= hist.size() &&
                                   ids.size() <= hist.size() + 1 && (size_t) snap_len < ids.size();
            if (conv_on && hist.empty()) {   // a layer split: the best parked conversation in buster's cache
                const int restored = conv_cache.try_restore(pipe, ids, hist, snap_len, snap_logits, err);
                if (restored > 0) lcp = (size_t) restored;
            }
            bool unparked = false;
            int reuse_override = -1;   // a partial unpark: resume at the longest common prefix (see below)
            size_t lp_show = 0;        // how far this request actually continues the PARKED conversation (logged)
            bool pool_regen = false;   // a pool record's boundary IS this prompt: sample from its saved logits
            if (pool_on) {
                // what the live state offers (the rules below): its history continued, or its snapshot restored
                int live = 0;
                if (!hist.empty() && lcp == hist.size() && lcp < ids.size()) live = (int) lcp;
                else if (cont_last) live = (int) lcp - 1;
                else if (snap_len > 0 && lcp >= (size_t) snap_len && (size_t) snap_len <= ids.size()) live = snap_len;
                ConvMatch m;
                int64_t pr = 0;
                bool exact = false;
                auto match = [&]() {
                    m = pool.best_prefix(ids.data(), rid.data(), rid.size(), (int64_t) ids.size());
                    pr = m.resume();
                    exact = m.pos > 0 && m.pos == (int64_t) ids.size();
                    if (exact && !m.has_logits) pr = 0;                      // nothing to sample the first token from
                    if (!exact && pr >= (int64_t) ids.size()) pr = 0;        // a partial resume must feed something
                    lp_show = (size_t) m.lcp;
                };
                match();
                if (pr > live) {
                    // the live conversation's save may continue (and supersede) the very record matched - a turn of
                    // the same chat, with its boundaries carried over - so match again against what the pool holds now
                    save_live("switch");
                    match();
                }
                if (pr > live) {
                    ConvRestore rs;
                    std::string perr;
                    const double t0 = now_ms();
                    if (pool.restore(dense, m, (int64_t) std::min<size_t>(lcp, (size_t) pr), rs, perr)) {
                        dense.rearm((int) rs.pos);
                        dense.restore();
                        // positions [0, pr) are this prompt's own (the match is strict on token + identity)
                        hist.assign(ids.begin(), ids.begin() + pr);
                        live_id.assign(rid.begin(), rid.begin() + std::min<size_t>(rid.size(), (size_t) pr));
                        if (pr == rs.pos) { snap_len = (int) rs.pos; snap_logits = rs.logits; }
                        else snap_len = -1;
                        {
                            const auto known = pool_identity.find(m.rec);
                            if (known != pool_identity.end()) live_prefix_identity = known->second;
                            else live_prefix_identity.clear();
                        }
                        snap_seed_n = 0;   // no DSpark seed rows in a record: a repeat decodes its first tokens draftless
                        live_dirty = false;
                        reuse_override = (int) pr;
                        pool_regen = exact;
                        if (exact) last_logits = rs.logits;
                        lcp = (size_t) pr;
                        unparked = true;
#if defined(DS41_HAVE_DSPARK)
                        dsp_next = -1;
#endif
                        std::fprintf(stderr, "strata serve: conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu\n",
                                     (long long) pr, pr == rs.pos ? "pool" : "pool, partial", now_ms() - t0, pool.size(), pool.bytes());
                    } else {
                        std::fprintf(stderr, "strata serve: conversation cache: restore failed (%s)\n", perr.c_str());
                        if (rs.live_clobbered) { hist.clear(); live_id.clear(); snap_len = -1; lcp = 0; }
                    }
                }
            } else if (dense.parked()) {   // does this request continue the parked conversation (better than the live one)?
                size_t lp = 0;
                while (lp < park_hist.size() && lp < ids.size() && park_hist[lp] == ids[lp]) ++lp;
                lp_show = lp;
                // STRATA_SERVE_PARK_PARTIAL (default on): a request that continues MOST of the parked conversation is
                // worth restoring, not only one that continues ALL of it.  A chat template that re-renders its tail -
                // or an EMPTY assistant turn, as the s13 harness produces - leaves lp just under park_hist.size(), and
                // requiring an exact prefix threw away a 21,349-token cache over a 27-token difference: run8/run15 both
                // logged "reuse lcp=27 hist=0 snap=-1 prompt=23531 -> reused=0" and re-read the whole prompt.
                // Positional caches make a partial resume safe: unpark() restores positions [0, park_size) and the
                // forward pass then re-feeds from lp, overwriting the stale tail (that is the documented fix: "resume
                // at the longest common prefix even when it is below the snapshot").
                static const bool park_partial = !(std::getenv("STRATA_SERVE_PARK_PARTIAL") && std::getenv("STRATA_SERVE_PARK_PARTIAL")[0] == '0');
                const size_t lp_min = (size_t) std::max<int64_t>(park_min, (int64_t) park_hist.size() * 3 / 4);
                // ...but NOT every cache is positional: the window ring at the park's end P holds positions [P - RAW, P)
                // (RAW = SWA + 16) and the ratio-2 compressor state P - 2, P - 1.  A resume at s < P reads the window
                // [s - SWA + 1, s) from the ring and, at an odd s, the state of s - 1: exact only for an even s with
                // P - s <= RAW - SWA = 16 - and only after restore() (the live rings are the side request's).  The
                // old path resumed at any lp with the side request's rings (tools/v41/engine/check_conv_reuse.py
                // park_partial, CPU: 20 back -> KL 2.1 against a fresh prefill, top-1 wrong).
                const size_t ps = lp & ~(size_t) 1;
                if (park_partial && lp < park_hist.size() && lp >= lp_min && ps > lcp && park_hist.size() - ps <= 16
                    && dense.unpark() && dense.restore()) {
                    std::fprintf(stderr, "serve: unparked the %zu-token conversation at %zu (lcp %zu; partial: re-feeds from there)\n",
                                 park_hist.size(), ps, lp);
                    hist = park_hist;
                    snap_len = -1;        // the tail under the park's end is re-fed, so no snapshot survives this
                    reuse_override = (int) ps;
                    lcp = ps;
                    unparked = true;
#if defined(DS41_HAVE_DSPARK)
                    dsp_next = -1;        // DSpark's window holds the side request's states
#endif
                } else if (lp == park_hist.size() && lp > lcp && dense.unpark()) {
                    std::fprintf(stderr, "serve: unparked the %zu-token conversation\n", park_hist.size());
                    hist = park_hist;
                    snap_len = (int) park_hist.size();
                    snap_logits = park_logits;
                    snap_seed_n = 0;
                    lcp = lp;
                    unparked = true;   // the live rings are the side request's: resume through restore()
#if defined(DS41_HAVE_DSPARK)
                    dsp_next = -1;     // DSpark's window holds the side request's states
#endif
                } else if ((int64_t) ids.size() + std::max(0, max_new) > park_rows) {
                    dense.drop_park();   // this request writes past the saved rows
                    std::fprintf(stderr, "serve: park dropped (request reaches past %lld positions)\n", (long long) park_rows);
                }
            }
            int reused = 0;
            bool regen = false;   // the snapshot's own prompt again: nothing new to feed
            if (reuse_override >= 0) { reused = reuse_override; regen = pool_regen; }   // a partial unpark / a pool record
            else if (!unparked && !hist.empty() && lcp == hist.size() && lcp < ids.size()) {
                // STRATA_SERVE_TURN_SAVE (default on): the turn boundary this request moves past goes to the pool as
                // it would on a switch.  The live snapshot is the only state a resume below the last boundary could
                // come from (the window ring and the ratio-2 state rewind at most kConvPartialMax), so a client that
                // later edits the history (opencode's tool-output pruning) found no boundary <= the common prefix and
                // re-read the whole prompt: "reuse lcp=10484 ... snap=-1 -> reused=0".  Records continue each other,
                // so this is incremental: the new chunks and one boundary's regions (the fence below orders it)
                static const bool turn_save = !(std::getenv("STRATA_SERVE_TURN_SAVE") && std::getenv("STRATA_SERVE_TURN_SAVE")[0] == '0');
                if (turn_save && pool_on) save_live("turn");
                reused = (int) lcp;
                if (live_dirty && (reused & 1)) {   // re-feed the last accepted token (its group's ratio-2 state)
                    --reused;
                    hist.resize((size_t) reused);
                    std::fprintf(stderr, "serve: the live state is dirty (DSpark) at an odd position: resuming at %d\n", reused);
                }
            }
            else if (!unparked && cont_last) {
                reused = (int) lcp - 1;
                hist.resize((size_t) reused);
            }
            else if (snap_len > 0 && lcp >= (size_t) snap_len && (size_t) snap_len == ids.size() && dense.restore()) {
                hist.resize((size_t) snap_len);   // the same prompt again (regenerate): its end state + saved logits
                reused = snap_len;
                last_logits = snap_logits;
                regen = true;
            } else if (snap_len > 0 && lcp >= (size_t) snap_len && (size_t) snap_len < ids.size() && dense.restore()) {
                hist.resize((size_t) snap_len);
                reused = snap_len;
            } else if (rewind1 && !unparked && snap_len > 1 && lcp + 1 == (size_t) snap_len && lcp < ids.size() && dense.restore()) {
                // STRATA_SERVE_REWIND1=1 (opt-in): the request matches the snapshot's prompt except its LAST token -
                // DeepSeek's template, in thinking mode, re-renders the previous turn's "<think>" generation prompt as
                // "</think>" once a new user message follows (drop_thinking), so every new user message re-read the whole
                // conversation.  Restore the snapshot and re-feed from that token: one token back is exact - after
                // restore() the window ring holds [P - RAW, P) and the ratio-2 compressor state P - 2, P - 1, so the
                // re-fed token's window and group partner are intact; KV / compressed / indexer rows and Engram's history
                // are positional and are overwritten.  Two tokens back would not be (see the partial unpark above).
                hist.resize(lcp);
                if (live_id.size() > lcp) live_id.resize(lcp);
                reused = (int) lcp;
                std::fprintf(stderr, "serve: rewound the snapshot one token (%d -> %zu)\n", snap_len, lcp);
                snap_len = -1;
            } else if (rewind_gap > 0 && !unparked && !hist.empty() && lcp > 0 && lcp < hist.size() &&
                       lcp < ids.size() && hist.size() - lcp <= (size_t) rewind_gap) {
                // STRATA_SERVE_REWIND_GAP: the live state continues this prompt but overshoots it by a few tokens
                // (an aborted turn's dropped assistant turn).  Keep the state and re-feed from the common prefix;
                // round down to an even position so the ratio-2 compressor's group partner is re-fed too.
                const size_t gap = hist.size() - lcp;
                size_t rs = lcp & ~(size_t) 1;
                if (rs < 1) rs = lcp;
                hist.resize(rs);
                if (live_id.size() > rs) live_id.resize(rs);
                snap_len = -1;   // the end state belonged to the dropped turn
                reused = (int) rs;
                std::fprintf(stderr, "serve: rewound the live state to %zu (gap %zu <= %d, STRATA_SERVE_REWIND_GAP)\n",
                             rs, gap, rewind_gap);
            } else if (pool_on) {
                // an unrelated request: the conversation it overwrites goes to the pool
                save_live("unrelated");
                hist.clear();
                live_id.clear();
                snap_len = -1;
            } else {
                // an unrelated request: park the conversation it would overwrite (see STRATA_SERVE_PARK)
                int64_t rows = (int64_t) ids.size() + (max_new > 0 ? max_new : park_max) + 64;
                if (rows < park_floor) rows = std::min(park_floor, park_max);   // the window for the NEXT side call
                if (conv_on && snap_len >= park_min && hist.size() >= (size_t) snap_len && rows <= park_max)
                    conv_cache.park_live(pipe, hist, snap_len, rows, snap_logits, err);
                else if (park_on && !dense.parked() && snap_len >= park_min && hist.size() >= (size_t) snap_len &&
                         rows <= park_max && dense.park(rows)) {
                    park_hist.assign(hist.begin(), hist.begin() + snap_len);
                    park_logits = snap_logits;
                    park_rows = rows;
                    std::fprintf(stderr, "serve: parked the %d-token conversation (%lld positions saved)\n", snap_len, (long long) rows);
                }
                hist.clear();
                live_id.clear();
                snap_len = -1;
            }
            live_dirty = false;
            if (pool_on) {   // a save queued above reads positions this request is about to overwrite
                std::string ferr2;
                if (!pool.fence(&ferr2)) std::fprintf(stderr, "strata serve: conversation cache: fence: %s\n", ferr2.c_str());
            }
            if (pool_on) std::fprintf(stderr, "serve: reuse lcp=%zu pool=%zu lp=%zu hist=%zu snap=%d prompt=%zu images=%zu -> reused=%d\n",
                                      lcp, pool.size(), lp_show, hist.size(), snap_len, ids.size(), vis_pos.size(), reused);
            else
            std::fprintf(stderr, "serve: reuse lcp=%zu park=%zu lp=%zu hist=%zu snap=%d prompt=%zu -> reused=%d\n", lcp,
                         park_hist.size(), lp_show, hist.size(), snap_len, ids.size(), reused);
            vram_ledger_log("request start");
            if (reused > 0) {
                // the Engram hashes of the first new positions read the 3 tokens before `reused` from the history, which
                // is kept by position: an unrelated request since (a parked conversation's side request) wrote its own
                // tokens there.  The reused prefix is this prompt's own, so write it back (a no-op when unchanged).
                const int h0 = std::max(0, reused - 3);
                uint8_t dead[3] = { 0, 0, 0 };
                for (int p = h0; p < reused; ++p) dead[p - h0] = (size_t) p < rid.size() && rid[(size_t) p] != 0;
                dense.set_engram_history(h0, reused - h0, ids.data() + h0, dead);
                std::printf("RESUME %d\n", reused);
                std::fflush(stdout);
            }
            const int total = (int) ids.size();
            // STRATA_PROFILE_SERVE_REQ=N (diagnostic): nsys --capture-range=cudaProfilerApi captures exactly request N
            // (0-based, prompt + decode) of a serve run
            static const int prof_req = std::getenv("STRATA_PROFILE_SERVE_REQ") ? std::atoi(std::getenv("STRATA_PROFILE_SERVE_REQ")) : -1;
            static bool prof_req_on = false;
            if (prof_req >= 0 && n_req == prof_req && !prof_req_on) { Ds41MoeTier::profiler(true); prof_req_on = true; }
            // a long prompt runs layer-major without the VRAM cache (its pass / chunk buffers need that VRAM) and with
            // the prompt's routing (no decode bias).  A short one (<= step_max new tokens: a chat / agent turn's tool
            // result) runs on the decode side instead - small dense passes, the cache and the decode biases: the
            // layer-major path streams nearly every expert of every layer whatever the batch size (~18 s for 40 tokens)
            const int delta = total - reused;
            int sp_tail = 0;   // DSpark: the last new prompt tokens, fed by pass_v (seeds the window)
#if defined(DS41_HAVE_DSPARK)
            if (dsp_path && admit < 0) {   // (an admission decodes on in a slot: no drafts there)
                if (!(reused > 0 && reused == dsp_next) && dsp) dsp->reset();
                dsp_next = -1;
                sp_tail = std::min(128, delta);
            }
#endif
            int dh = delta - sp_tail;   // the part the passes / batch feed
            bool by_step = defer_vram && dh >= 1 && dh <= step_max;
            // STRATA_SERVE_BATCH_TAIL (default on, =0 the old way): a turn that runs as a layer-major batch anyway takes
            // its DSpark tail INTO the batch and the seed rows are read off the batch's state (bcap_vh) - the tail as
            // 16-token exact passes was half of every turn (s11 2026-10-15: +273 tokens 33.5 s = batch 17.1 + tail 15.8).
            // DSpark drafts are verified, so only the seed's numerics (batch vs pass kernels) change, never the output.
            static const bool batch_tail = !(std::getenv("STRATA_SERVE_BATCH_TAIL") && std::getenv("STRATA_SERVE_BATCH_TAIL")[0] == '0');
            int bcap = 0;
            if (batch_tail && sp_tail > 0 && !by_step && dh >= 2 && PB > 1) { bcap = sp_tail; dh = delta; }
            // STRATA_SERVE_BATCH_MIN (tokens; default 128, 0 = off): a turn of at least this many new tokens runs as a
            // layer-major batch even when the passes would take it (every turn up to 128 + STEP_MAX = 224 tokens did:
            // the DSpark tail + the step path).  The batch's floor fell with the routed-only reads.  s11, 512K, prompt s
            // (+ 32-token decode) passes / batch: +30 5.0 (1.7) / 6.0 (2.0), +60 6.6 (1.7) / 7.0 (2.0), +90 9.7 (1.0) /
            // 7.7 (1.7), +150 17.6 (1.4) / 9.8 (1.6).  Decode right after a batch starts colder (the VRAM cache is
            // re-seeded), hence the margin above the ~80-token crossover.
            // V4 (2026-10-25, Mal's serve config, warm cache, turnprobe.py x3 interleaved): 16 is the default now - the
            // batch won at every size, decode after it no slower: +32 tokens 7.37 -> 3.94 s, +50 5.62 -> 4.40 s,
            // +85 9.41 -> 5.27 s (decode after 16.7 / 21.3 / 18.4 -> 17.7 / 21.0 / 20.8 tok/s).
            // #59: the pass/batch crossover is a property of the BOX, not of the engine.  When the RAM arena holds
            // every routed expert (file tier 0) a short turn's passes have no disk reads and win up to ~128-152 new
            // tokens (5090/EPYC report, 2026-10-26); when an arena misses to the file tier the layer-major batch wins
            // even at 16 (bm_ab.txt, 4090/DDR4, this config: 32 new 3.94 s batch vs 7.37 s passes; 50 4.40 vs 5.62;
            // 85 5.27 vs 9.41).  So the default follows the arena: 128 when it took everything, else 16.  The env
            // (STRATA_SERVE_BATCH_MIN, 0 = off) still wins on any box; the cost-based selector the issue proposes is
            // the next step, this is the safe default until it is measured.
            static const int bm_env = std::getenv("STRATA_SERVE_BATCH_MIN") ? std::atoi(std::getenv("STRATA_SERVE_BATCH_MIN")) : -1;
            int64_t ft_all = 0;
            for (int st = 0; st < pipe.n_stages(); ++st) ft_all += pipe.tier(st).file_tier();
            static const int batch_min = bm_env >= 0 ? bm_env : (ft_all == 0 ? 128 : 16);
            static bool bm_logged = false;
            if (!bm_logged) {
                bm_logged = true;
                std::fprintf(stderr, "serve: batch path threshold %d new tokens (%s; file-tier experts %lld)\n", batch_min,
                             bm_env >= 0 ? "STRATA_SERVE_BATCH_MIN"
                                         : (ft_all == 0 ? "the arena holds every expert" : "a file tier is present"),
                             (long long) ft_all);
            }
            bool force_batch = false;
            if (batch_min > 0 && batch_tail && sp_tail > 0 && bcap == 0 && delta >= batch_min && PB > 1 && delta >= 2) {
                bcap = sp_tail; dh = delta; force_batch = true; by_step = false;
            }
            (void) force_batch;
            // batch slots: a short BGEN prompt is read in the windows, its rows beside the decoding slots' (feed_mixed);
            // an image prompt, or a longer one, alone (the slots wait)
            const bool mix_read = NS > 0 && admit >= 0 && !is_vision && dh >= 1 && dh <= mix_max && any_active();
            if (mix_read && defer_vram) by_step = true;
            if (by_step && !cache_open) {
                if (!open_cache()) { std::printf("ERR VRAM seed failed: %s\n", err.c_str()); std::fflush(stdout); continue; }
                cache_open = true;
            }
            // exact passes (STRATA_SERVE_PASS_BIAS=0): the decode-side prompt tokens route with the model's own
            // selection (no route bias / file penalty) - only the batch shape differs from the exact batch path
            const bool exact_pass = by_step && !pass_bias;
            if (exact_pass && bias_set) {
                bias_now = a.bias_prompt > 0;
                apply_bias();
            }
            // STRATA_SERVE_KEEP_CACHE=1 (s6, opt-in until measured): a batch turn of at most STRATA_SERVE_KEEP_MAX new
            // tokens (default 4096) gives back only the VRAM its batch needs (the calibrated need(B) below) - the cache's
            // lowest-ranked tail - instead of the whole cache, so the hot experts serve the batch from VRAM (no PCIe) and
            // the decode after it skips the re-seed (regrow_cache refills just the tail).  The prompt still routes exactly.
            // s6 A/B: it never engages with the default --vram-lru (the LRU reorders slots, so "the tail" is not the
            // coldest experts and a batch-time admission could duplicate a saved one) - it needs --no-vram-lru for now.
            static const bool pb_graph = !(std::getenv("STRATA_PB_GRAPH") && std::atoi(std::getenv("STRATA_PB_GRAPH")) == 0);
            bool kept = false;
            if (Ds41MoeTier::keep_cache_mode() && !by_step && dh >= 2 && !(defer_vram && cache_open))
                std::fprintf(stderr, "serve: keep-cache: not applicable (deferred VRAM %d, cache open %d)\n", (int) defer_vram,
                             (int) cache_open);
            if (!by_step && defer_vram && cache_open && dh >= 2) {
                static const int keep_max = std::getenv("STRATA_SERVE_KEEP_MAX") ? std::atoi(std::getenv("STRATA_SERVE_KEEP_MAX")) : 4096;
                if (Ds41MoeTier::keep_cache_mode() && dh <= keep_max && !mc.cpu_only) {
                    // STRATA_SERVE_KEEP_SHORT_MIB (diagnostic): borrow that much less, to exercise the top-up below
                    static const double keep_short = std::getenv("STRATA_SERVE_KEEP_SHORT_MIB") ? std::atof(std::getenv("STRATA_SERVE_KEEP_SHORT_MIB")) : 0.0;
                    const double need = (4.3 * 1073741824.0 + 0.95 * 1048576.0 * (double) std::min(dh, PB)) +
                                        a.vram_margin_gib * 1073741824.0 - keep_short * 1048576.0;
                    // STRATA_SERVE_KEEP_FIXED=1 (opt-in): the borrow follows from the batch alone - the width's need below
                    // (both terms + one segment) less the margin, plus STRATA_SERVE_KEEP_PAD_GIB (default 1.5) for what
                    // the decode's own buffers took of the margin since the seed (0.5-1.3 GiB on GSQ, 2026-10-28).  Sized
                    // from a free-VRAM reading, one 631-token turn of one config took 587-649 tail slots over five runs,
                    // and the batch's placement (so its rounding and the answers after it) moved with them.  `need`
                    // stays the floor: a fixed borrow that leaves less free is topped up from the reading (logged).
                    static const bool keep_fixed = std::getenv("STRATA_SERVE_KEEP_FIXED") && std::getenv("STRATA_SERVE_KEEP_FIXED")[0] == '1';
                    static const double keep_pad = std::getenv("STRATA_SERVE_KEEP_PAD_GIB") ? std::atof(std::getenv("STRATA_SERVE_KEEP_PAD_GIB")) : 1.5;
                    double give = 0.0;
                    if (keep_fixed) {
                        const double g_need = pb_graph ? (double) dense.span_graph_bytes(total, SB) : 0.0;
                        give = 64.0 * 1048576.0 + keep_pad * 1073741824.0 +
                               std::max(4.3 * 1073741824.0 + 0.95 * 1048576.0 * (double) dh,
                                        2.5 * 1073741824.0 + 0.78 * 1048576.0 * (double) dh + g_need);
                    }
                    std::string kerr;
                    int64_t g = 0; bool shrink_ok = true;
                    for (int st = 0; st < pipe.n_stages(); ++st) {
                        std::string sk;
                        // after a LEND (rb21) the lent tail is a part of this borrow: evict only the rest of it
                        const int64_t lt = lent.empty() ? 0 : lent[(size_t) st];
                        const int64_t gs = keep_fixed ? pipe.tier(st).shrink_cache_for((int64_t) give - lt, sk, lt > 0, true)
                                                      : pipe.tier(st).shrink_cache_for((int64_t) need, sk, lt > 0);
                        if (gs < 0) { shrink_ok = false; kerr = sk.empty() ? kerr : sk; g = -1; break; }
                        g += gs;
                    }
                    int64_t g_short = 0;
                    if (shrink_ok && g >= 0 && keep_fixed)
                        for (int st = 0; st < pipe.n_stages(); ++st) {
                            std::string sk;
                            const int64_t gs = pipe.tier(st).shrink_cache_for((int64_t) need, sk, true);
                            if (gs > 0) g_short += gs;
                        }
                    if (shrink_ok && g >= 0) {
                        kept = true;
                        int64_t stay = 0; for (int st = 0; st < pipe.n_stages(); ++st) stay += pipe.tier(st).resident();
                        std::fprintf(stderr, "serve: cache kept for a %d-token batch (%lld tail slots out, %lld experts stay)\n",
                                     dh, (long long) (g + g_short + lent_n), (long long) stay);
                        if (keep_fixed)
                            std::fprintf(stderr, "serve: keep-cache: fixed borrow %.2f GiB = %lld slots%s\n", give / 1073741824.0,
                                         (long long) (g + lent_n), g_short > 0 ? " - short of the free VRAM the batch needs, more from the "
                                                                      "reading (this turn is not reproducible)" : "");
                    } else if (!kerr.empty()) {
                        std::fprintf(stderr, "serve: keep-cache: %s - releasing the cache\n", kerr.c_str());
                    }
                }
                if (!kept) {
                    for (int st = 0; st < pipe.n_stages(); ++st) pipe.tier(st).release_cache();
                    cache_open = false;
#if defined(DS41_HAVE_DSPARK)
                    // STRATA_SERVE_DSPARK_EVICT=N (s6, opt-in until measured; 0 = off): a batch of >= N new tokens also
                    // frees DSpark's ~2.9 GB of weights for its duration - the prompt batch is sized from free VRAM
                    // (s6: 8731 columns before DSpark loads, 5434 after), so a long prompt takes fewer expert sweeps.
                    // open_cache() re-creates it for the tail (~1-4 s); the window is re-seeded by the tail as always.
                    static const int dsp_evict = std::getenv("STRATA_SERVE_DSPARK_EVICT") ? std::atoi(std::getenv("STRATA_SERVE_DSPARK_EVICT")) : 0;
                    // ... but only when the batch would NOT already take the whole turn in one sweep with DSpark loaded
                    // (the width line below, on the VRAM free now): a 6.4K V4 prompt fits 7165 columns either way, and
                    // the eviction then only cost the 2.5 s reload.  STRATA_SERVE_DSPARK_EVICT_FIT=0: always evict.
                    static const bool evict_fit = !(std::getenv("STRATA_SERVE_DSPARK_EVICT_FIT") && std::atoi(std::getenv("STRATA_SERVE_DSPARK_EVICT_FIT")) == 0);
                    auto one_sweep_now = [&]() -> bool {
                        if (!evict_fit || mc.cpu_only || PB <= 1) return false;
                        size_t frb = std::numeric_limits<size_t>::max();
                        for (int st = 0; st < pipe.n_stages(); ++st) {
#ifdef STRATA_ENABLE_CUDA
                            cudaSetDevice(pipe.stages[(size_t) st].cuda_device);
#endif
                            size_t fr = 0, tot = 0;
                            ggml_backend_dev_memory(ggml_backend_get_device(pipe.stages[(size_t) st].backend), &fr, &tot);
                            frb = std::min(frb, fr);
                        }
                        if (frb == std::numeric_limits<size_t>::max()) return false;
                        const double g_need = (double) dense.span_graph_bytes(total, SB);
                        // s28: the width line's own constants - STRATA_WIDE_PROMPT columns (no kept cache here) are 0.44 /
                        // 0.38 MiB with a 4.3 GiB graph term, not 0.95 / 0.78 + 2.5 (that made every wide batch >= ~5.5K
                        // columns evict and pay the 2.3-3.3 s reload in its TTFT)
                        const bool wc = wide;
                        const double mib_line = wc ? 0.44 : 0.95, mib_g = wc ? 0.38 : 0.78, gib_g = wc ? 4.3 : 2.5;
                        auto fit_at = [&](double fb) -> int64_t {
                            const double room = fb - a.vram_margin_gib * 1073741824.0 - 4.3 * 1073741824.0;
                            const double room_g = fb - a.vram_margin_gib * 1073741824.0 - gib_g * 1073741824.0 - g_need;
                            return std::max<int64_t>(1, std::min<int64_t>(PB, std::min<int64_t>((int64_t) (room / (mib_line * 1048576.0)),
                                                                                                (int64_t) (room_g / (mib_g * 1048576.0)))));
                        };
                        const int64_t fit = fit_at((double) frb);
                        bool one = fit >= dh && PB >= dh;
                        // STRATA_SERVE_DSPARK_EVICT_SWEEPS (s28, default on with wide prompts): keep it too when evicting
                        // would not save an expert sweep - ceil(dh / width) the same with and without its weights
                        static const bool ev_sweeps = wide && !(std::getenv("STRATA_SERVE_DSPARK_EVICT_SWEEPS") &&
                                                                std::atoi(std::getenv("STRATA_SERVE_DSPARK_EVICT_SWEEPS")) == 0);
                        int64_t fit_wo = 0;
                        if (!one && ev_sweeps && dsp) {
                            fit_wo = fit_at((double) frb + (double) dsp->weight_bytes());
                            one = (dh + fit - 1) / fit <= (dh + fit_wo - 1) / fit_wo;
                        }
                        if (one) std::fprintf(stderr, "serve: DSpark kept for a %d-token batch (%lld columns fit with it loaded, %lld without)\n",
                                              dh, (long long) fit, (long long) fit_wo);
                        return one;
                    };
                    if (dsp && dsp_evict > 0 && dh >= dsp_evict && !one_sweep_now()) {
                        dsp.reset();
                        std::fprintf(stderr, "serve: DSpark weights freed for a %d-token batch\n", dh);
                    }
#endif
                }
                bias_now = a.bias_prompt > 0;
                apply_bias();
            }
            if (!lent.empty()) {   // rb21: a LEND is out
                if (kept) {
                    std::fprintf(stderr, "serve: LEND: the %lld lent slots are a part of this batch's borrow\n", (long long) lent_n);
                } else if (cache_open) {   // no batch borrow this turn: the lent tail back before the read
                    int64_t back = 0;
                    bool bad = false;
                    for (int st = 0; st < pipe.n_stages(); ++st) {
                        std::string sk;
                        const int64_t r = pipe.tier(st).regrow_cache(sk);
                        if (r < 0) { bad = true; std::fprintf(stderr, "serve: LEND regrow stage %d: %s\n", st, sk.c_str()); }
                        else back += r;
                    }
                    if (bad) {
                        for (int st = 0; st < pipe.n_stages(); ++st) pipe.tier(st).release_cache();
                        cache_open = false;
                        std::fprintf(stderr, "serve: LEND: the regrow failed - the cache re-seeds\n");
                    } else {
                        std::fprintf(stderr, "serve: LEND: no batch borrow this turn - %lld lent experts back first\n", (long long) back);
                    }
                } else {   // the cache was released whole: nothing to regrow
                    for (int st = 0; st < pipe.n_stages(); ++st) pipe.tier(st).forget_shrunk();
                }
                lent.clear();
                lent_n = 0;
            }
            tier.rebalance_begin_prompt();
            tier.reset_stats();
            if (const char* rl = std::getenv("STRATA_ROUTE_LOG")) {   // a turn marker for the route log (see ds41_moe.cpp)
                if (FILE* f = std::fopen(rl, "a")) { std::fprintf(f, "# turn %d new %d %s\n", n_req, dh, by_step ? "passes" : "batch"); std::fclose(f); }
            }
            const double tp0 = now_ms();
            auto pp = [&](int done) {
                const double ms = now_ms() - tp0;
                std::printf("PP %d %d %.0f %.1f\n", reused + done, total, ms, 1000.0 * done / std::max(ms, 1e-9));
                std::fflush(stdout);
            };
            std::vector<PrefixPending> request_prefix_pending;
            if (!live_prefix_pending.empty()) {
                try {
                    if (!request_prefix_identity.empty() && live_prefix_identity == request_prefix_identity && reused > 0) {
                        const auto cells = ds41_persistent_cells(ids, rid, (size_t) reused);
                        const std::string replay_identity = request_prefix_identity + "/anchor-replay/" + std::to_string(ER);
                        for (auto & pending : live_prefix_pending)
                            if ((pending.identity == request_prefix_identity || pending.identity == replay_identity) &&
                                pending.cells.size() <= cells.size() &&
                                std::equal(pending.cells.begin(), pending.cells.end(), cells.begin()))
                                request_prefix_pending.push_back(std::move(pending));
                    }
                } catch (...) { request_prefix_pending.clear(); }
                live_prefix_pending.clear();
            }
            int last_prefix_anchor = reused;
            if (!request_prefix_identity.empty() && (reused == 0 || live_prefix_identity == request_prefix_identity)) {
                persistent_chunk = [&](int boundary, int last_row) {
                    auto cancelled = [&] { return prefill_cancelled ||
                        (my_slot >= 0 && bs[(size_t) my_slot].stop) || persistent_cancelled(my_slot); };
                    if (boundary >= total || boundary < std::max(8192, park_min) ||
                        boundary - last_prefix_anchor < std::max(8192, persistent_gap) || request_prefix_pending.size() >= 64 ||
                        cancelled()) return;
                    try {
                        uint64_t estimate = 48 + (uint64_t) nv * 4;
                        for (const auto & region : dense.state_regions(boundary)) estimate += region.bytes + 88;
                        auto reservation = persistent_prefix.reserve(estimate + (uint64_t) boundary * 16 + request_prefix_identity.size());
                        if (!reservation) return;
                        Ds41PersistentBoundary image;
                        image.pos = boundary; image.replay = enc_skip;
                        if (!enc_skip) {
                            image.logits.resize((size_t) nv);
                            if (!head_logits(last_row, 1, image.logits.data())) return;
                        }
                        if (!dense.snapshot(boundary)) return;
                        PrefixPending pending;
                        pending.reservation = std::move(reservation);
                        pending.identity = request_prefix_identity;
                        if (enc_skip) pending.identity += "/anchor-replay/" + std::to_string(ER);
                        pending.cells = ds41_persistent_cells(ids, rid, (size_t) boundary);
                        pending.payload.reserve((size_t) estimate);
                        std::string error;
                        core::prefix::CaptureTrace trace("ds41","anchor",my_slot);
                        auto capture_cancelled = [&] { return trace.cancelled(cancelled()); };
                        if (!ds41_capture_persistent(dense, image, pending.payload, error, capture_cancelled) || capture_cancelled()) return;
                        request_prefix_pending.push_back(std::move(pending));
                        trace.finish("pending");
                        last_prefix_anchor = boundary;
                    } catch (...) { std::fprintf(stderr, "serve: persistent prefix anchor skipped (host allocation)\n"); }
                };
            }
            prefill_cancelled = false;
            auto feed_steps = [&]() -> bool {   // the short-turn path: passes of up to pass_max tokens (a lone token: a step)
                int last_rows = 1;
                // STRATA_BIAS_REFRESH (see the decode loop): the biased passes (STRATA_SERVE_PASS_BIAS=1) rebuild the bias too
                static const int fs_refresh = std::getenv("STRATA_BIAS_REFRESH") ? std::atoi(std::getenv("STRATA_BIAS_REFRESH")) : 1;
                int fs_n = 0;
                for (int i = 0; i < dh; ) {
                    if (stop_prefill()) return false;
                    if (fs_refresh > 0 && bias_now && bias_set && fs_n > 0 && fs_n % fs_refresh == 0) apply_bias();
                    ++fs_n;
                    const int m = std::min(pass_max, dh - i);
                    if (m == 1) {
                        const double ts0 = now_ms();
                        if (!step(ids[(size_t) (reused + i)], reused + i)) return false;
                        fd_dense += now_ms() - ts0;
                    } else if (!pass_m(ids.data() + reused + i, m, reused + i, true)) return false;
                    if (!capture_tail(delta, i, m, 0)) return false;   // this pass's rows, before the next pass replaces them
                    const int before = i;
                    i += m;
                    last_rows = m;
                    if (i / 64 != before / 64 && i < dh) pp(i);
                }
                if (!head_logits(last_rows - 1, 1, last_logits.data())) return false;
                pp(dh);
                return true;
            };
            static const int dump_tail = std::getenv("STRATA_SERVE_DUMP_TAIL") ? std::atoi(std::getenv("STRATA_SERVE_DUMP_TAIL")) : 0;
            tail_keep = dump_tail > 0 ? std::min(dump_tail, delta) : 0;
            tail_logits.clear();
            sel_slot.clear();
            static const bool dump_rows = std::getenv("STRATA_SERVE_DUMP_ROWS") && std::getenv("STRATA_SERVE_DUMP");
            if (dump_rows) {
                char nb[48];
                std::snprintf(nb, sizeof(nb), "/req%03d.rows", n_req);
                std::ifstream rf(std::string(std::getenv("STRATA_SERVE_DUMP")) + nb, std::ios::binary);
                if (rf) {
                    rf.seekg(0, std::ios::end); const std::streamoff sz = rf.tellg(); rf.seekg(0);
                    std::vector<int32_t> rows((size_t) (sz / 4));
                    rf.read((char *) rows.data(), (std::streamsize) (rows.size() * 4));
                    sel_slot.assign((size_t) delta, -1);
                    int k = 0;
                    for (int32_t r : rows) if (r >= 0 && r < delta) sel_slot[(size_t) r] = k++;
                    tail_keep = k;
                    tail_logits.assign((size_t) k * (size_t) nv, 0.0f);
                    std::fprintf(stderr, "serve: dump rows: %d selected rows of %d (%s)\n", k, delta, nb + 1);
                }
            }
            // VRAM-aware batch width for this turn (feed() halves it again if even this does not fit): the batch's
            // state columns + graph are ~0.48 MiB a column, and the card is shared with whatever else the desktop
            // runs.  This is what lets a big --prompt-batch stay OPT-IN: the engine takes what is actually free.
            pb_cap = PB;
            if (!by_step && dh >= 2 && PB > 1 && !mc.cpu_only) {
                auto free_now = [&]() -> size_t {
                    size_t fb = std::numeric_limits<size_t>::max();
                    for (int st = 0; st < pipe.n_stages(); ++st) {
#ifdef STRATA_ENABLE_CUDA
                        cudaSetDevice(pipe.stages[(size_t) st].cuda_device);
#endif
                        size_t fr = 0, tot = 0;
                        ggml_backend_dev_memory(ggml_backend_get_device(pipe.stages[(size_t) st].backend), &fr, &tot);
                        fb = std::min(fb, fr);
                    }
                    return fb == std::numeric_limits<size_t>::max() ? 0 : fb;
                };
                size_t frb = free_now();
                // The layer-major batch's own VRAM, CALIBRATED on four traced points (STRATA_VRAM_TRACE=1, s13
                // run9/run13/run14, a 4 GiB foreign process): free 9.28 GiB with B=8192 failed, free 9.26 with
                // B=5210 passed, free 5.92 with B=2411 failed, a free card with B=8192 passed - all four fit
                //     need(B) ~= 4.3 GiB + 0.95 MiB * B
                // 4.3 GiB fixed = the tier's two 1 GiB stage halves + a ~2.19 GiB graph buffer that is the SAME
                // SIZE at B=2411 and B=8192 (so it is not the piece buffers; identity unconfirmed - see the
                // residuals in V41_START_HERE).  0.95 MiB a column = columns 0.32 + graph 0.17 + part buffers 0.41,
                // measured directly.  Per-tensor arithmetic undercounted the tier 2x and let a 2.19 GiB allocation
                // fail while cudaMemGetInfo still said 6.83 GiB free.  A free card (>= 13 GiB) still gets its full PB.
                // run20 (2026-10-16) fixes the GRAPH term: the pass-graph buffer is B-INDEPENDENT - the B=16384 leg
                // OOM'd on "allocating 1424.31 MiB", the very size this comment records for 8192, so "graph 0.17 MiB
                // a column" is a mis-derivation (1424/8192) and the decomposition is really ~5.7 GiB fixed + 0.78 a
                // column.  Same line, same fit - but it matters: a wide batch's per-column STATE is what starves the
                // fixed graph buffer (16384 = 5.14 GiB of state, 1.03 GiB short), not the graph itself.
                // 2026-10-20: the GRAPH also grows with the CONTEXT.  The indexer's score / mask tensors are
                // [visible compressed rows x queries] (build_attn), and the visible rows are a power of two: a
                // ratio-1 layer past 2^19 rows builds a 9.06 GiB span graph untiled (5.56 with build_attn's indexer
                // tile) instead of ~1.2, and it is built first by
                // the prompt's LAST batch (under enc-skip the only one that runs layers 21-39) - long after this width
                // took the columns.  The line above budgets the graph as its own decomposition says, 2.19 GiB + 0.17
                // MiB a column (4.2 GiB at 12288 columns): room for some growth over the 1.16 GiB a short context
                // builds, none for 9 GiB.  So the width must also fit the batch's memory WITHOUT that allowance plus
                // the graph this prompt's last sub-batch will really build, as the allocator plans it:
                //     need(B) = max(4.3 GiB + 0.95 MiB * B,  2.5 GiB + 0.78 MiB * B + graph)
                // The second term is a 5090 trace (2026-10-20, 12288 columns, 18.74 GiB free at the cap): a 512K
                // prompt's batches took 13.01 GiB with a 1.16 GiB graph - 11.85 GiB besides it = 2.5 GiB + run20's
                // 0.78 MiB a column - and its last batch's 4.56 GiB graph left 2.33 GiB free, as the term says.  Up to
                // the allowance (here every context up to 512K at the full width) the cap is the one it was.
                // STRATA_PB_GRAPH=0 (pb_graph, above the keep-cache block): the line alone (diagnostics).
                const double g_need = pb_graph ? (double) dense.span_graph_bytes(total, SB) : 0.0;   // memoized per row count
                double room = 0;
                int fit_line = 0, fit_g = 0;
                // STRATA_WIDE_PROMPT with the cache released: a column is the state's ~0.24 MiB + the tier's parts ~0.12
                // (no MMVQ scratch: nothing is VRAM-resident).  2026-10-27, 60K one-shot at 30720 columns: state 7.30 +
                // tier 7.09 GiB, + the 1.5 GiB lazy prestage in the batch that runs layers 20-39 = 4.75 GiB + 0.352 MiB
                // a column, so the graph term's fixed part is the line's 4.3 here, not 2.5.  A kept cache's batch keeps
                // the calibrated constants.
                const bool wide_cols = wide && !kept;
                const double mib_line = wide_cols ? 0.44 : 0.95, mib_g = wide_cols ? 0.38 : 0.78, gib_g = wide_cols ? 4.3 : 2.5;
                auto fit_cap = [&](size_t fb) {
                    room = (double) fb - a.vram_margin_gib * 1073741824.0 - 4.3 * 1073741824.0;
                    const double room_g = (double) fb - a.vram_margin_gib * 1073741824.0 - gib_g * 1073741824.0 - g_need;
                    fit_line = (int) std::max<int64_t>(2, (int64_t) (room / (mib_line * 1048576.0)));
                    fit_g = pb_graph ? (int) std::max<int64_t>(2, (int64_t) (room_g / (mib_g * 1048576.0))) : fit_line;
                    return std::min(PB, std::max(SB, std::min(fit_line, fit_g)));
                };
                pb_cap = fit_cap(frb);
                // keep-cache's borrow (need, above) can come up short by the time the width is taken: free VRAM moves
                // with the desktop and the driver's own frees (2026-10-27: a 1421-token turn split 1143 + 278 and paid a
                // second sweep of the expert tier, +4.1 s).  Borrow the rest once - both terms here, + one segment.
                if (kept && pb_cap < dh && pb_cap < PB) {
                    const double need2 = a.vram_margin_gib * 1073741824.0 + 64.0 * 1048576.0 +
                                         std::max(4.3 * 1073741824.0 + 0.95 * 1048576.0 * (double) dh,
                                                  2.5 * 1073741824.0 + 0.78 * 1048576.0 * (double) dh + g_need);
                    int64_t more = 0;
                    std::string me;
                    for (int st = 0; st < pipe.n_stages(); ++st) {
                        const int64_t gs = pipe.tier(st).shrink_cache_for((int64_t) need2, me, true);
                        if (gs < 0) break;
                        more += gs;
                    }
                    const size_t fr0 = frb;
                    const int cap0 = pb_cap;
                    if (more > 0) pb_cap = fit_cap(frb = free_now());
                    std::fprintf(stderr, "serve: keep-cache: the %d-token batch fit %d columns at %.2f GiB free - %lld more tail "
                                         "slots out%s -> %.2f GiB, prompt batch %d\n", dh, cap0, fr0 / 1073741824.0,
                                 (long long) more, me.empty() ? "" : (" (" + me + ")").c_str(), frb / 1073741824.0, pb_cap);
                }
                if (vram_trace) std::fprintf(stderr, "vram trace: cap free %.2f GiB room %.2f GiB fit %d, graph %.2f GiB fit %d -> pb_cap %d\n",
                                             frb / 1073741824.0, room / 1073741824.0, fit_line, g_need / 1073741824.0, fit_g, pb_cap);
                if (fit_g < fit_line && fit_g < PB)
                    std::fprintf(stderr, "serve: a %d-token context's pass graph needs %.2f GiB -> prompt batch %d (of %d)\n",
                                 total, g_need / 1073741824.0, pb_cap, PB);
                else if (pb_cap < PB) std::fprintf(stderr, "serve: VRAM %.2f GiB free -> prompt batch %d (of %d)\n",
                                                   frb / 1073741824.0, pb_cap, PB);
            }
            const double tph0 = now_ms();
            const double fd0[3] = { fd_dense, fd_tier, fd_logits };   // this request's batch split (stderr)
            bcap_n = bcap; bcap_got = 0;
            if (bcap > 0) bcap_vh.assign((size_t) bcap * 3 * n_embd, 0.0f);
            auto feed_mixed = [&]() -> bool {   // the read's rows go into the windows, up to 16 - the decoding rows each
                Mix mx;
                mx.slot = gslot;
                mx.pos = reused;
                mx.left = dh;
                mx.ids = ids.data();
                mx.rid = rid.data();
                mx.nrid = rid.size();
                const RouteCls own{ a.route_bias, a.route_bias_file, cur_rprot, cur_rpool };
                mx.cls = own;
                if (exact_pass) mx.cls.rb = mx.cls.rbf = 0.0f;
                while (mx.left > 0) {
                    take_slot_lines(nullptr);   // BSTOPs now; a short read gives way to nobody (BYIELD not taken)
                    const int before = dh - mx.left;
                    if (!run_window(&mx)) {
                        if (ds41_attn::Stats::enabled()) attention.stats.print();
                        flush_slot_attention();
                        std::fflush(stdout); std::fflush(stderr); std::_Exit(1);
                    }
                    if (!bind(gslot)) return false;
                    const int done = dh - mx.left;
                    if (done / 64 != before / 64 && mx.left > 0) pp(done);
                }
                pp(dh);
                set_class(own);
                return true;
            };
            // BYIELD during a long read (a solo one, or this admission's): at the next layer-major batch boundary the
            // part read stays in the named slot (the admission's own, or a free one the server reserved for a solo read)
            int yield_slot = -1;
            if (NS > 0 && !is_vision)
                feed_yield = [&](int c0, int B) -> bool {
                    int ys = -1;
                    take_slot_lines(&ys);
                    if (ys < 0) return false;
                    const int rest = dh - (c0 + B);
                    const bool can = ys < NS && !bs[(size_t) ys].active && (admit < 0 || ys == admit) && rest > std::max(SB, 16) &&
                                     (!enc_skip || B >= ER || c0 == 0) &&
                                     (!restore_needs_replay || (int64_t) c0 + B >= ER);
                    if (!can) {
                        std::fprintf(stderr, "strata batch: BYIELD %d not taken at %d of %d new tokens\n", ys, c0, dh);
                        return false;
                    }
                    yield_slot = ys;
                    std::fprintf(stderr, "strata batch: the prompt read gives way after %d of %d new tokens; slot %d holds it\n",
                                 c0 + B, dh, ys);
                    return true;
                };
            dense.reset_span_width();   // a sub-batch narrowed by the last prompt's tight card starts wide again
            // rb27 STRATA_SERVE_PREFIX_SAVE=1 (opt-in; off = rb26 bit for bit): a pool boundary at the end of the system
            // prompt.  Subagents send the same system prompt + tools and each its own task: a pool record can only be
            // resumed at a saved boundary (its prompt's end) or <= kConvPartialMax below one, so with tasks longer than
            // that every conversation re-read the whole system prompt (2026-11-02, 4 conversations on a 6K system
            // prompt: "reuse lcp=6064 ... -> reused=0", 7-9 s each).  A layer-major read that crosses the first
            // user-turn token (STRATA_SERVE_PREFIX_TOKENS, default <｜User｜> 128803 and <｜latest_reminder｜> 128828)
            // now stops there, snapshots and saves [0, p) to the pool, and reads on from p - the same two reads as a
            // turn that continues an earlier one, so a request that later resumes at p computes what this one did.
            // Costs the rest of the prompt its own expert sweep (~1 s for a short task); text prompts on the solo path
            // only (no batch slots, no images, no DSpark tail).  STRATA_SERVE_PREFIX_MIN: the shortest such prefix
            // worth a boundary (default 1024 tokens).
            static const bool prefix_save = std::getenv("STRATA_SERVE_PREFIX_SAVE") && std::getenv("STRATA_SERVE_PREFIX_SAVE")[0] == '1';
            static const int prefix_min = std::getenv("STRATA_SERVE_PREFIX_MIN") ? std::atoi(std::getenv("STRATA_SERVE_PREFIX_MIN")) : 1024;
            static const std::vector<int> prefix_toks = [] {
                std::vector<int> v;
                if (const char * e = std::getenv("STRATA_SERVE_PREFIX_TOKENS")) {
                    for (const char * s = e; *s; ) {
                        char * end = nullptr;
                        const long t = std::strtol(s, &end, 10);
                        if (end == s) { ++s; continue; }
                        v.push_back((int) t);
                        s = end;
                    }
                } else v = { 128803, 128828 };
                return v;
            }();
            int pfx = 0;
            if (prefix_save && pool_on && NS <= 0 && !is_vision && !mix_read && !by_step && bcap == 0 && tail_keep == 0 &&
                dh == delta && total > reused + 1 && PB > 1) {
                for (int i = 1; i < total; ++i)
                    if (std::find(prefix_toks.begin(), prefix_toks.end(), ids[(size_t) i]) != prefix_toks.end()) {
                        if (i > reused && i >= prefix_min && i - reused >= 2 && total - i >= 2) pfx = i;
                        break;
                    }
            }
            bool ok;
            if (pfx > 0) {
                std::fprintf(stderr, "serve: prefix save: the read stops at %d of %d (the first user turn) for a pool boundary\n",
                             pfx, total);
                ok = feed(ids.data() + reused, pfx - reused, reused, pp, nullptr);
                if (ok) {
                    const double ts0 = now_ms();
                    std::string perr;
                    int64_t id = 0;
                    if (dense.snapshot(pfx))
                        id = pool.save(dense, ids.data(), rid.data(), std::min<size_t>(rid.size(), (size_t) pfx), pfx, nullptr, 0, perr);
                    else perr = "snapshot failed";
                    note_pool_identity(id, reused == 0 || live_prefix_identity == request_prefix_identity
                                               ? request_prefix_identity : std::string());
                    std::string ferr3;   // the rest of the read writes the spare compressor row the save copies
                    if (!pool.fence(&ferr3)) std::fprintf(stderr, "strata serve: conversation cache: fence: %s\n", ferr3.c_str());
                    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu (prefix%s%s)\n",
                                 id ? "parked" : "skipped", pfx, now_ms() - ts0, pool.size(), pool.bytes(), pool.evictions(),
                                 id ? "" : ": ", id ? "" : perr.c_str());
                    dense.reset_span_width();
                    ok = feed(ids.data() + pfx, total - pfx, pfx, [&](int d) { pp(pfx - reused + d); }, nullptr);
                }
            } else
                ok = total == reused || dh == 0 || (mix_read ? feed_mixed() : by_step ? feed_steps() : feed(ids.data() + reused, dh, reused, pp, nullptr));
            feed_yield = nullptr;
            persistent_chunk = nullptr;
            bcap_n = 0;
            if (kept) {   // the batch is done: the tail slots back (exactly the evicted experts), decode biases on
                std::string kerr;
                for (int st = 0; st < pipe.n_stages(); ++st) pipe.dense(st).release_pass();
                if (!ok) {
                    if (dc.elastic_cols) {
                        for (int st = 0; st < pipe.n_stages(); ++st) (void) pipe.dense(st).set_columns(0);
                        if (rdev1) rdev1 = dense.routed_dev();
                    }
                    for (int st = 0; st < pipe.n_stages(); ++st) pipe.tier(st).release_chunk();
                }
                bool regrow_hard_fail = false;
                for (int st = 0; st < pipe.n_stages(); ++st) {
                    std::string sk;
                    if (pipe.tier(st).regrow_cache(sk) < 0) {
                        std::fprintf(stderr, "serve: keep-cache regrow stage %d: %s\n", st, sk.c_str());
                        regrow_hard_fail = true;
                        kerr = sk;
                    }
                }
                if (regrow_hard_fail) {
                    std::fprintf(stderr, "serve: keep-cache regrow hard-fail - re-seeding\n");
                    for (int st = 0; st < pipe.n_stages(); ++st) pipe.tier(st).release_cache();
                    cache_open = false;
                } else {
                    bias_now = true;
                    apply_bias();
                }
            }
            if (ok && feed_stopped >= 0 && yield_slot >= 0 && !by_step && !mix_read) {   // BYIELD taken: the read goes on later
                const int qn = reused + feed_stopped;
                feed_stopped = -1;
                // BYIELD is admitted only after this anchor's ER replay is complete.
                restore_needs_replay = false;
                if (reused == 0) live_prefix_identity = request_prefix_identity;
                else if (live_prefix_identity != request_prefix_identity) live_prefix_identity.clear();
                live_prefix_pending = std::move(request_prefix_pending);
                hist.assign(ids.begin(), ids.begin() + qn);
                live_id.assign(rid.begin(), rid.begin() + std::min<size_t>(rid.size(), (size_t) qn));
                snap_len = -1;
                live_dirty = false;
                std::printf("YIELDED %d %d\n", yield_slot, qn);
                std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0 0 0 0.0 %d\n", total, now_ms() - tp0, reused, qn - reused);
                if (admit >= 0) std::printf("BADM %d 0\n", admit);
                std::fflush(stdout);
                if (yield_slot != gslot) {   // a solo read: into the slot the server reserved for it
                    const int from = gslot;
                    slot_scope.f();
                    slot_scope.f = nullptr;
                    if (!swap_conv(yield_slot, from))
                        std::fprintf(stderr, "strata batch: swap %d <-> %d failed: %s\n", yield_slot, from, ferr.c_str());
                }
                ++batch_epoch;
                continue;
            }
            feed_stopped = -1;
            double ph_feed = now_ms() - tph0, ph_open = 0, ph_tail = 0;   // the request's prompt phases (stderr)
            int sp_t = -1;   // DSpark: the first decode token (sampled from the last prompt row), its drafts in sp_ids
            int sp_ids[5] = {0}, sp_tmp[5];
            float sp_conf[5];
#if defined(DS41_HAVE_DSPARK)
            // the cache opens before dsp is tested: open_cache() re-creates DSpark when STRATA_SERVE_DSPARK_EVICT freed it
            // for this prompt's batch (otherwise the tail is skipped and the turn decodes without drafts)
            if (ok && sp_tail > 0 && defer_vram && !cache_open) {
                const double to0 = now_ms();
                if (!open_cache()) { ferr = "VRAM seed failed: " + err; ok = false; }
                else cache_open = true;
                ph_open = now_ms() - to0;
            }
            // STRATA_DSPARK_SAMPLE=1 (opt-in, s25): at temperature > 0 the drafter SAMPLES its block (softmax(logits / T'),
            // T' = T * STRATA_DSPARK_SAMPLE_T, default 1) and the verify accepts with min(1, p/q) (spec_accept_q) - lossless,
            // acceptance 1 - TV(p, q) instead of p(argmax q).  T = 0: argmax drafts as before.
            if (dsp) {
                static const bool dsp_samp = std::getenv("STRATA_DSPARK_SAMPLE") && std::atoi(std::getenv("STRATA_DSPARK_SAMPLE")) != 0;
                static const float dsp_samp_t = std::getenv("STRATA_DSPARK_SAMPLE_T") ? (float) std::atof(std::getenv("STRATA_DSPARK_SAMPLE_T")) : 1.0f;
                dsp->set_sampling(dsp_samp && temp > 0 ? temp * dsp_samp_t : 0.0f, dsp_samp ? rng() : 0);
            }
            if (ok && dsp && sp_tail > 0) {   // the tail through pass_v (chunks of <= 16); routing as the passes
                bias_now = pass_bias;
                apply_bias();
                const double tt0 = now_ms();
                std::vector<int> spos;
                if (bcap > 0) {   // the seed rows came off the batch (bcap_vh, its last bcap_got tokens): DSpark steps only
                    const int c0s = total - bcap_got;
                    // the capture wrote the final batch's rows at the END of bcap_vh (row bcap_n - cn + t); a final batch
                    // shorter than the tail fills only the last bcap_got of its bcap rows, so read from there, not from row 0
                    const size_t vh0 = (size_t) (bcap - bcap_got);   // bcap: this request's tail width (bcap_n is cleared after the feed)
                    for (int i0 = c0s; ok && i0 < total; i0 += 16) {
                        if (stop_prefill()) { ok = false; break; }
                        const int m = std::min(16, total - i0);
                        spos.resize((size_t) m);
                        for (int t = 0; t < m; ++t) spos[(size_t) t] = i0 + t;
                        const bool last = i0 + m == total;
                        if (last) { sp_t = grammar_sample(grammar, last_logits.data(), nv, temp, tk, top_p, min_p, rng);
                            if (sp_t < 0) { ferr = sp_t == -2 ? "nonfinite logits" : "grammar has no valid token"; ok = false; break; } }   // the batch's last row
                        if (i0 == c0s) cur_seed_n = 0;
                        cur_seed.resize((size_t) (cur_seed_n + m) * 3 * n_embd);
                        std::copy_n(bcap_vh.data() + (vh0 + (size_t) (i0 - c0s)) * 3 * n_embd, (size_t) m * 3 * n_embd,
                                    cur_seed.data() + (size_t) cur_seed_n * 3 * n_embd);
                        cur_seed_n += m;
                        if (!dsp->step(bcap_vh.data() + (vh0 + (size_t) (i0 - c0s)) * 3 * n_embd, spos.data(), m, last ? sp_t : -1,
                                       last ? sp_ids : sp_tmp, sp_conf)) {
                            ferr = "DSpark step: " + dsp->last_error(); ok = false; break;
                        }
                    }
                    if (bcap_got < 1) { ferr = "DSpark batch seed captured nothing"; ok = false; }
                }
                for (int i0 = total - sp_tail; ok && bcap == 0 && i0 < total; i0 += 16) {
                        if (stop_prefill()) { ok = false; break; }
                    const int m = std::min(16, total - i0);
                    if (!pass_v(ids.data() + i0, m, i0, kPromptPass)) { ok = false; break; }
                    spos.resize((size_t) m);
                    for (int t = 0; t < m; ++t) spos[(size_t) t] = i0 + t;
                    const bool last = i0 + m == total;
                    if (last) {
                        std::copy(vlog.end() - nv, vlog.end(), last_logits.begin());
                        sp_t = grammar_sample(grammar, last_logits.data(), nv, temp, tk, top_p, min_p, rng);
                        if (sp_t < 0) { ferr = sp_t == -2 ? "nonfinite logits" : "grammar has no valid token"; ok = false; break; }
                    }
                    if (i0 == total - sp_tail) cur_seed_n = 0;
                    cur_seed.resize((size_t) (cur_seed_n + m) * 3 * n_embd);
                    std::copy_n(vh.data(), (size_t) m * 3 * n_embd, cur_seed.data() + (size_t) cur_seed_n * 3 * n_embd);
                    cur_seed_n += m;
                    if (!dsp->step(vh.data(), spos.data(), m, last ? sp_t : -1, last ? sp_ids : sp_tmp, sp_conf)) {
                        ferr = "DSpark step: " + dsp->last_error(); ok = false; break;
                    }
                }
                if (ok) { bias_now = true; apply_bias(); }
                ph_tail = now_ms() - tt0;
                pp(delta);
            } else if (ok && regen && dsp && snap_seed_n > 0 && admit < 0) {   // a repeated prompt: re-seed DSpark from the snapshot's rows
                const double tt0 = now_ms();
                dsp->reset();
                std::vector<int> spos;
                const int s0 = total - snap_seed_n;
                for (int i0 = s0; i0 < total; i0 += 16) {
                    const int m = std::min(16, total - i0);
                    spos.resize((size_t) m);
                    for (int t = 0; t < m; ++t) spos[(size_t) t] = i0 + t;
                    const bool last = i0 + m == total;
                    if (last) { sp_t = grammar_sample(grammar, last_logits.data(), nv, temp, tk, top_p, min_p, rng);
                            if (sp_t < 0) { ferr = sp_t == -2 ? "nonfinite logits" : "grammar has no valid token"; ok = false; break; } }
                    if (!dsp->step(snap_seed.data() + (size_t) (i0 - s0) * 3 * n_embd, spos.data(), m, last ? sp_t : -1,
                                   last ? sp_ids : sp_tmp, sp_conf)) {
                        std::fprintf(stderr, "serve: DSpark re-seed: %s (decoding without drafts)\n", dsp->last_error().c_str());
                        dsp->reset();
                        sp_t = -1;
                        break;
                    }
                }
                ph_tail = now_ms() - tt0;
                std::fprintf(stderr, "serve: repeated prompt - DSpark re-seeded from %d saved rows (%.2f s)\n", snap_seed_n, ph_tail / 1000.0);
            }
#endif
            dense.prof_report("turn");
            dense.embd_prof_report("prompt");
            tier.lru_stat_report("prompt");
            std::fprintf(stderr, "serve: prompt phases: %d new = %d %s (%.2f s: dense %.2f, experts %.2f, logits %.2f) + DSpark tail %d%s "
                         "(cache open %.2f s, seed %.2f s)\n", delta, dh, by_step ? "passes" : "batch", ph_feed / 1000.0,
                         (fd_dense - fd0[0]) / 1000.0, (fd_tier - fd0[1]) / 1000.0, (fd_logits - fd0[2]) / 1000.0,
                         bcap > 0 ? bcap_got : sp_tail, bcap > 0 ? " from the batch" : " as passes", ph_open / 1000.0, ph_tail / 1000.0);
            if (tail_keep > 0 && ok) {   // the quality scorer's rows: req%03d.tail.f32, [tail_keep x n_vocab], last prompt row last
                if (const char * dd = std::getenv("STRATA_SERVE_DUMP")) {
                    char nb[40];
                    std::snprintf(nb, sizeof(nb), "/req%03d.tail.f32", n_req);
                    std::ofstream f(std::string(dd) + nb, std::ios::binary);
                    f.write((const char *) tail_logits.data(), (std::streamsize) (tail_logits.size() * 4));
                }
            }
            tail_keep = 0;
            sel_slot.clear();
            if (!ok) {
                if (grammar.active() && (ferr == "grammar has no valid token" || ferr == "nonfinite logits")) {
                    snap_seed_n = cur_seed_n = 0;
#if defined(DS41_HAVE_DSPARK)
                    dsp_next = -1;
#endif
                    std::printf("DONE 0 %d %.1f 0.0 %s\n", total, now_ms() - tp0,
                                ferr == "nonfinite logits" ? "nonfinite" : "grammar");
                    if (admit >= 0) std::printf("BADM %d 0\n", admit);
                } else if (prefill_cancelled) {
                    // No partial prompt can be reused as a valid conversation.
                    snap_seed_n = cur_seed_n = 0;
                    // feed returned before its ordinary elastic-column/chunk cleanup.
                    dense.release_pass();
                    const bool cleaned = !dc.elastic_cols || dense.set_columns(0);
                    if (rdev1) rdev1 = dense.routed_dev();
                    tier.release_chunk();
                    tier.rebalance_tick(true);
                    if (cleaned) std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0 0 0 0 0\n",
                                             total, now_ms() - tp0, reused);
                    else std::printf("ERR cancelled prefill cleanup: %s\n", dense.last_error().c_str());
                } else std::printf("ERR prefill failed: %s\n", ferr.c_str());
                std::fflush(stdout);
                hist.clear();
                live_id.clear();
                snap_len = -1;
                continue;
            }
            restore_needs_replay = false;
            if (reused == 0) live_prefix_identity = request_prefix_identity;
            else if (live_prefix_identity != request_prefix_identity) live_prefix_identity.clear();
            hist = ids;
            live_id = rid;
            // the single park: no snapshot for an image prompt (a text request with the same ids would restore its
            // embeddings); the pool compares identities, so an image prompt is snapshotted like any other
            if (keep_snap && !unparked) {
                if (btrace) std::fprintf(stderr, "strata batch: the turn's snapshot stays at %d (this request re-feeds its own output)\n", snap_len);
            } else if (total > reused && (!is_vision || pool_on) && dense.snapshot(total)) {
                snap_len = total;
                snap_logits = last_logits;
                snap_seed.swap(cur_seed);   // this prompt's DSpark tail rows (0 rows when DSpark is off / no tail ran)
                snap_seed_n = cur_seed_n;
            }
            cur_seed_n = 0;
            if (const char * dd = std::getenv("STRATA_SERVE_DUMP")) {   // exactness checks: request N's last-row logits
                char nb[32];
                std::snprintf(nb, sizeof(nb), "/req%03d.f32", n_req);
                std::ofstream f(std::string(dd) + nb, std::ios::binary);
                f.write((const char *) last_logits.data(), (std::streamsize) (last_logits.size() * 4));
            }
            ++n_req;
            const double prompt_ms = now_ms() - tp0;
            if (exact_pass && cache_open) {   // decode: the biases back on, from the VRAM set as it is now
                bias_now = true;
                apply_bias();
            }
            const Ds41MoeStats pst = tier.stats();
            std::fprintf(stderr, "serve: prompt %d tokens (%d reused, %s) in %.2f s = %.1f tok/s (experts %lld hit / %lld cpu / "
                                 "%lld pcie / %lld file)\n", total, reused, by_step ? (exact_pass ? "exact passes" : "passes") : "batch", prompt_ms / 1000.0,
                         1000.0 * (total - reused) / std::max(prompt_ms, 1e-9), (long long) pst.hits, (long long) pst.cpu,
                         (long long) pst.pcie, (long long) pst.file_tier);
            if (defer_vram && !cache_open) {   // decode next: the VRAM cache opens into what the prompt freed
                if (!open_cache()) {
                    std::printf("ERR VRAM seed failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                cache_open = true;
                { int64_t resid = 0; for (int st = 0; st < pipe.n_stages(); ++st) resid += pipe.tier(st).resident();
                std::fprintf(stderr, "serve: VRAM %.2f GiB free -> %lld experts in VRAM (seed %.2f s)\n", seed_free,
                             (long long) resid, seed_s); }
            }
            if (ok) tier.rebalance_plan();
            if (bias_changed) {   // decode: this request's route bias + file penalty (see bias_changed)
                bias_now = true;
                apply_bias();
            }
            tier.reset_stats();
            dense.route_meter(true);
            const double td0 = now_ms();
            int gen = 0, pos = total;
            const char * finish = "length";
            std::vector<float> lg = last_logits;
#if defined(DS41_HAVE_DSPARK)
            // ---- DSpark speculative sampling (as the one-shot loop: P = last fed position, t = the token for P+1,
            // sp_ids = drafts for P+2..; each verify row's distribution is sample_p's, spec_accept keeps it exact)
            long rq_pass = 0, rq_acc = 0;
            // STRATA_DSPARK_SAMPLE_STATS=1 (needs STRATA_DSPARK_SAMPLE=1): per verified draft row, the EXPECTED acceptance of an
            // argmax draft p(argmax q) vs a sampled draft sum_x min(p, q) on the same row - the noise-free A/B of the two rules
            double ss_det[5] = {0}, ss_tv[5] = {0}; long ss_n[5] = {0};
            // serve pass split (ms summed over this request's passes): verify = pass_v (its own split from pv_ms),
            // sample = sample_dist/spec_accept/sample_p over the verify rows, draft = DSpark step; the rest of the
            // decode wall (emit, lookup, rebalance_tick) is reported as "other"
            double sq_ms[3] = {0, 0, 0};
            const double pv0[4] = {pv_ms[0], pv_ms[1], pv_ms[2], pv_ms[3]};
            if (sp_t >= 0) {
                int P = total - 1, t = sp_t, prev = ids.back();
                bool dirty = false;
                std::vector<int> vt;
                std::vector<std::pair<int, double>> dist;
                std::vector<float> sp_q;   // STRATA_DSPARK_SAMPLE: the drafter's q for the row being accepted
                // STRATA_SERVE_LOOKUP=L (s6, opt-in until measured; mab776/Strata-DS4 M11's design): when the context's
                // last G+1 tokens (STRATA_LOOKUP_NGRAM=G, default 3) occurred earlier in this request (prompt + output),
                // the tokens that followed them there are the verify pass's drafts instead of DSpark's - an agent's output
                // copies its context (edits, rewrites, quoted tool results).  spec_accept treats every draft as a
                // deterministic token (accept with p, else resample without it), so the output distribution is unchanged.
                // A match of M tokens drafts M - G + 1 (<= L, <= the pass width).  STRATA_LOOKUP_AGREE (default 1): only
                // when the copy's first token is DSpark's own first draft.  A lookup pass with less than half accepted
                // sits the lookup out 1, 2, 4 .. 64 passes.  DSpark steps on the verified rows either way.
                // kVerify (s6): rows one verify pass may take - 16, as the prompt passes (pass_v splits the tier calls at
                // kMaxMulti - 8 then, 16 now - and the pass buffers hold 17).  A copy is accepted ~96% on edits, so the
                // draft length was the limit at the old kMaxMulti - 2 = 6 (s6: 932/972 accepted in 169 passes, only +3%
                // over DSpark's own).
                constexpr int kVerify = 16;
                // STRATA_DSPARK_COST=1 (opt-in, off by default): the pass's window is chosen by what it measured - the
                // expected committed tokens per ms of DSpark's own drafts against a prompt-lookup copy, per context band.
                // Disabled: the fixed cuts below decide, exactly as before (defaults unchanged).  The rule is Project
                // Maya's MIT-licensed draft policy (include/strata/spec/draft_policy.hpp, the same one the 27B MTP path
                // uses); ds41_window_policy.hpp is the seam.  It only picks WHICH drafts are verified: sampling, grammar
                // state, batch slots, caches and cancellation keep their contracts, and the output is unchanged.
                static const bool cost_window_on = [] {
                    const char* v = std::getenv("STRATA_DSPARK_COST");
                    return v != nullptr && v[0] != '0';
                }();
                static strata::spec::DraftPolicy cost_pol(strata::spec::DraftPolicy::kMaxT);
                static const bool cost_pol_ready = [] {
                    cost_pol.set_robust(true);
                    if (const char* tab = std::getenv("STRATA_DSPARK_COST_TABLE"); tab != nullptr && tab[0] != '\0') {
                        // "T1,T2,..;T1,T2,..;T1,..": row costs of the 3 context bands (< 6K, < 24K, longer); one list seeds the first
                        double ms[strata::spec::DraftPolicy::kMaxT] = {};
                        int n = 0, bucket = 0;
                        for (const char* q = tab; *q != '\0' && bucket < strata::spec::DraftPolicy::kCtxBuckets;) {
                            if (n < strata::spec::DraftPolicy::kMaxT) ms[n++] = std::atof(q);
                            while (*q != '\0' && *q != ',' && *q != ';') ++q;
                            const bool end_list = *q == ';' || *q == '\0';
                            if (*q != '\0') ++q;
                            if (end_list) { cost_pol.seed_costs(ms, n, 6.0, bucket++); n = 0; }
                        }
                    }
                    return true;
                }();
                static const int lk_max = std::getenv("STRATA_SERVE_LOOKUP") ? std::max(0, std::min(kVerify - 2, std::atoi(std::getenv("STRATA_SERVE_LOOKUP")))) : 0;
                static const int lk_g = std::getenv("STRATA_LOOKUP_NGRAM") ? std::max(1, std::atoi(std::getenv("STRATA_LOOKUP_NGRAM"))) : 3;
                static const bool lk_agree = !(std::getenv("STRATA_LOOKUP_AGREE") && std::getenv("STRATA_LOOKUP_AGREE")[0] == '0');
                int lk_cool = 0, lk_back = 1;
                long lk_pass = 0, lk_dr = 0, lk_acc = 0;
                int dr[kVerify] = {0};
                auto emit = [&](int tok) -> bool {   // false = stop here
                    std::printf("T %d\n", tok);
                    std::fflush(stdout);
                    ++gen;
                    grammar.accept(tok);
                    if (is_stop(tok)) { finish = "stop"; return false; }
                    if (max_new > 0 && gen >= max_new) return false;
                    return true;
                };
                while (emit(t)) {
                    if (stop_pending()) { finish = "cancel"; break; }
                    int k = sp_depth_serve;
                    if (max_new > 0) k = std::min(k, max_new - gen);
                    k = std::min(k, ctxv - (P + 3));   // the pass writes P+1 .. P+1+k
                    if (k < 0) break;
                    // STRATA_DSPARK_CONF=<tau>, as the one-shot loop: verify only the leading drafts whose confidence-head
                    // probability is >= tau (the emitted tokens are still the trunk's - only the verify width changes)
                    static const float conf_tau_s = std::getenv("STRATA_DSPARK_CONF") ? (float) std::atof(std::getenv("STRATA_DSPARK_CONF")) : -1.0f;
                    if (conf_tau_s >= 0) {
                        int kk = 0;
                        while (kk < k && 1.0f / (1.0f + std::exp(-sp_conf[kk])) >= conf_tau_s) ++kk;
                        k = kk;
                    }
                    // STRATA_DSPARK_CUM=<c> (after upstream Strata f73ae5a6): also stop where the product of the leading
                    // drafts' confidences - the chance they all survive - falls below c.  Lossless, as the cut above.
                    static const float cum_s = std::getenv("STRATA_DSPARK_CUM") ? (float) std::atof(std::getenv("STRATA_DSPARK_CUM")) : -1.0f;
                    if (cum_s > 0) {
                        float pc = 1.0f;
                        int kk = 0;
                        while (kk < k && (pc *= 1.0f / (1.0f + std::exp(-sp_conf[kk]))) >= cum_s) ++kk;
                        k = kk;
                    }
                    const bool refeed = dirty && ((P + 1) & 1);
                    bool is_lk = false;
                    int lk_k = 0, lk_match = 0;   // the copy the search finds (0 = none); taken or not just below
                    int lkr[kVerify];
                    if (lk_max > 0 && lk_cool > 0) --lk_cool;
                    else if (lk_max > 0) {
                        // the sequence is hist + t (t = the token for P+1, not in hist yet); find the latest earlier q with
                        // seq[q-G .. q] == seq[n-G .. n] (G+1 tokens, the last being t), then copy seq[q+1 ..]
                        const int n = (int) hist.size();
                        auto sq = [&](int i) { return i == n ? t : hist[(size_t) i]; };
                        int cap = std::min(lk_max, kVerify - 1 - (refeed ? 1 : 0));
                        if (max_new > 0) cap = std::min(cap, max_new - gen);
                        cap = std::min(cap, ctxv - (P + 3));
                        if (cap >= 2 && n > lk_g + 1) {
                            for (int q = n - 1; q >= lk_g; --q) {
                                if (hist[(size_t) q] != t) continue;
                                int m = 1;
                                while (m < 64 && q - m >= 0 && hist[(size_t) (q - m)] == sq(n - m)) ++m;
                                if (m < lk_g + 1) continue;
                                const int L = std::min({cap, m - lk_g + 1, n - q});
                                if (L < 2) break;   // the latest match copies too little: not worth a pass
                                if (lk_agree && sq(q + 1) != sp_ids[0]) break;
                                for (int i = 0; i < L; ++i) lkr[i] = sq(q + 1 + i);
                                lk_k = L;
                                lk_match = m;
                                break;
                            }
                        }
                    }
                    float round_p[kVerify] = {};   // this round's draft confidences as probabilities (STRATA_DSPARK_COST)
                    if (cost_window_on) {
                        // DSpark's own width first (its drafts' confidences through the learned acceptance curve), then
                        // the copy against it: both are capped by the cuts above - the policy only narrows them.
                        cost_pol.set_context(P + 1);   // the context band this round's costs are read from and learned into
                        strata::spec::DraftPolicy::ChainState st;
                        const int cap_rows = std::min(kVerify, k + 1);
                        for (int i = 0; i < k; ++i) {
                            round_p[i] = 1.0f / (1.0f + std::exp(-sp_conf[i]));
                            cost_pol.keep_draft(st, i, round_p[i], cap_rows);
                        }
                        const int mtp_rows = std::clamp(st.best_rows, 1, cap_rows);
                        k = mtp_rows - 1;
                        if (lk_k > 0) {
                            const auto w = strata::ds41::choose_window(cost_pol, {mtp_rows, lk_k, lk_match},
                                                                       kVerify - 1 - (refeed ? 1 : 0));
                            is_lk = w.lookup;
                            k = w.drafts;
                        }
                    } else if (lk_k > 0) {
                        is_lk = true;
                        k = lk_k;
                    }
                    for (int i = 0; i < k; ++i) dr[i] = is_lk ? lkr[i] : sp_ids[i];
                    vt.clear();
                    if (refeed) vt.push_back(prev);
                    vt.push_back(t);
                    for (int i = 0; i < k; ++i) vt.push_back(dr[i]);
                    const int r0 = refeed ? 1 : 0, p0 = refeed ? P : P + 1;
                    const double tq0 = now_ms();
                    if (!pass_v(vt.data(), (int) vt.size(), p0, kVerifyPass)) { finish = "error"; break; }
                    const double tq1 = now_ms();
                    int acc = 0, tn = -1;
                    Q36Grammar trial = grammar;
                    int grammar_status = 1;
                    for (; acc < k; ++acc) {
                        grammar_status = grammar_dist(trial, vlog.data() + (size_t) (r0 + acc) * nv, nv, temp, tk, top_p, min_p, dist);
                        if (grammar_status <= 0) break;
                        if (!is_lk && dsp && dsp->draft_q(acc, sp_q)) {
                            static const bool ss_on = std::getenv("STRATA_DSPARK_SAMPLE_STATS") != nullptr;
                            if (ss_on && acc < 5) {
                                int qa = 0;
                                for (int v = 1; v < (int) sp_q.size(); ++v) if (sp_q[(size_t) v] > sp_q[(size_t) qa]) qa = v;
                                double pa = 0, tv = 0;
                                for (const auto & c : dist) { if (c.first == qa) pa = c.second; tv += std::min(c.second, (double) sp_q[(size_t) c.first]); }
                                ss_det[acc] += pa; ss_tv[acc] += tv; ++ss_n[acc];
                            }
                            if (!spec_accept_q(dist, dr[acc], sp_q, rng, tn)) break;
                        }
                        else if (!spec_accept(dist, dr[acc], rng, tn)) break;
                        trial.accept(dr[acc]);
                        // Later verify rows are unreachable once an accepted draft ends the reply.
                        if (grammar.active() && is_stop(dr[acc])) { tn = dr[acc]; ++acc; break; }
                    }
                    if (grammar_status <= 0) { finish = grammar_status < 0 ? "nonfinite" : "grammar"; break; }
                    if (acc == k && tn < 0) tn = grammar_sample(trial, vlog.data() + (size_t) (r0 + k) * nv, nv, temp, tk, top_p, min_p, rng);
                    if (tn < 0) { finish = tn == -2 ? "nonfinite" : "grammar"; break; }
                    const double tq2 = now_ms();
                    ++rq_pass; rq_acc += acc;
                    // STRATA_MARGIN_LOG=1|<file> (measurement only, outputs unchanged): the top-1 - top-2 logit gap of every
                    // verify row whose token is emitted (rows r0 .. r0+acc) - how many tokens a margin gate (PROMETHEVS,
                    // Ryan Flavell / MAGNVS: exact recompute below 0.45) would flag.  stderr histogram every 256 passes;
                    // a file path also gets one "pass row margin top1 top2" line per row.
                    {
                        static const char * mg_env = std::getenv("STRATA_MARGIN_LOG");
                        static FILE * mg_f = mg_env && std::strcmp(mg_env, "1") != 0 ? std::fopen(mg_env, "w") : nullptr;
                        static const float mg_cut[6] = { 0.1f, 0.25f, 0.45f, 0.75f, 1.0f, 2.0f };
                        static long mg_rows = 0, mg_below[6] = {}, mg_pass = 0;
                        if (mg_env) {
                            for (int i = 0; i <= acc; ++i) {
                                const float * row = vlog.data() + (size_t) (r0 + i) * nv;
                                int b1 = 0, b2 = -1;
                                for (int v = 1; v < nv; ++v) {
                                    if (row[v] > row[b1]) { b2 = b1; b1 = v; }
                                    else if (b2 < 0 || row[v] > row[b2]) b2 = v;
                                }
                                const float gap = row[b1] - row[b2];
                                ++mg_rows;
                                for (int c = 0; c < 6; ++c) mg_below[c] += gap < mg_cut[c];
                                if (mg_f) std::fprintf(mg_f, "%ld %d %.4f %d %d\n", mg_pass, i, gap, b1, b2);
                            }
                            if (++mg_pass % 256 == 0) {
                                if (mg_f) std::fflush(mg_f);
                                std::fprintf(stderr, "[margin] %ld rows: gap <0.1 %.2f%% <0.25 %.2f%% <0.45 %.2f%% <0.75 %.2f%% <1 %.2f%% <2 %.2f%%\n",
                                             mg_rows, 100.0 * mg_below[0] / mg_rows, 100.0 * mg_below[1] / mg_rows, 100.0 * mg_below[2] / mg_rows,
                                             100.0 * mg_below[3] / mg_rows, 100.0 * mg_below[4] / mg_rows, 100.0 * mg_below[5] / mg_rows);
                            }
                        }
                    }
                    // STRATA_BIAS_REFRESH=N (default 1, 0 = the old per-request snapshot; changes outputs like any residency change): the route bias + file penalty
                    // are a snapshot of the VRAM set taken when the request's decode starts, while the vram_lru admissions
                    // and arena rebalance keep changing that set - so a long decode biases toward evicted experts and away
                    // from admitted ones.  Every N verify passes the bias is rebuilt from the set as it is now.
                    static const int bias_refresh = std::getenv("STRATA_BIAS_REFRESH") ? std::atoi(std::getenv("STRATA_BIAS_REFRESH")) : 1;
                    if (bias_refresh > 0 && bias_now && bias_set && rq_pass % bias_refresh == 0) apply_bias();
                    if (is_lk) {
                        ++lk_pass; lk_dr += k; lk_acc += acc;
                        if (2 * acc < k) { lk_cool = lk_back; lk_back = std::min(64, lk_back * 2); }
                        else lk_back = 1;
                    }
                    int spos[kVerify + 1];
                    for (int i = 0; i <= acc; ++i) spos[i] = P + 1 + i;
                    int drafts[kVerify];
                    for (int i = 0; i < k; ++i) drafts[i] = dr[i];
                    if (!dsp->step(vh.data() + (size_t) r0 * 3 * n_embd, spos, acc + 1, tn, sp_ids, sp_conf)) {
                        ferr = "DSpark step: " + dsp->last_error(); finish = "error"; break;
                    }
                    sq_ms[0] += tq1 - tq0; sq_ms[1] += tq2 - tq1; sq_ms[2] += now_ms() - tq2;
                    if (cost_window_on) {   // the round's cost (verify + sample + the DSpark step), as draft_policy.hpp prices it
                        cost_pol.observe(is_lk, k + 1, acc, lk_match, now_ms() - tq0);
                        if (!is_lk && k > 0) cost_pol.observe_probs(round_p, k, acc);
                    }
                    hist.push_back(t);
                    bool more = true;
                    for (int i = 0; i < acc && more; ++i) { hist.push_back(drafts[i]); more = emit(drafts[i]); }
                    prev = acc == 0 ? t : drafts[acc - 1];
                    dirty = acc < k;
                    P += 1 + acc;
                    t = tn;
                    tier.rebalance_tick();
                    if (!more) break;
                }
                if (lk_pass > 0)
                    std::fprintf(stderr, "serve: lookup %ld/%ld drafts accepted in %ld passes\n", lk_acc, lk_dr, lk_pass);
                if (cost_window_on)   // the round times learned so far (per window size and context band)
                    std::fprintf(stderr, "serve: draft window costs (STRATA_DSPARK_COST): %s\n", cost_pol.cost_table_text().c_str());
                dsp_next = P + 1;   // the ring holds every position <= P (the last emitted token is not fed)
                if (std::strcmp(finish, "error") == 0) dsp_next = -1;
                live_dirty = dirty;   // the last pass rejected drafts: the ratio-2 state ring holds rejected positions
                sv_pass += rq_pass; sv_acc += rq_acc;
            }
#endif
            int last_tok = -1;   // (an admission's first token: its slot feeds it first)
            // STRATA_SERVE_TRACE=<file> (diagnostic, off by default): per decode step "S <request> <step> <pos> <token>
            // <top1 id> <top1> <top2 id> <top2> <hash of all logits>" - two runs of the same requests then show the
            // first step whose logits differ at all (the hash) and how close the top two were where the text parted
            static std::FILE * strace = std::getenv("STRATA_SERVE_TRACE") ? std::fopen(std::getenv("STRATA_SERVE_TRACE"), "a") : nullptr;
            static long strace_req = 0;
            if (strace) std::fprintf(strace, "R %ld pos %d\n", ++strace_req, pos);
            while (sp_t < 0 && (gen < max_new || max_new <= 0)) {
                if (stop_pending()) { finish = "cancel"; break; }
                const int tok = grammar_sample(grammar, lg.data(), nv, temp, tk, top_p, min_p, rng);
                if (tok < 0) { finish = tok == -2 ? "nonfinite" : "grammar"; break; }
                grammar.accept(tok);
                if (strace) {
                    int i1 = 0, i2 = -1;
                    uint64_t h = 1469598103934665603ULL;   // FNV-1a style, over the logits' 32-bit words
                    for (int i = 0; i < nv; ++i) {
                        uint32_t b;
                        std::memcpy(&b, &lg[(size_t) i], 4);
                        h = (h ^ b) * 1099511628211ULL;
                        if (i == 0) continue;
                        if (lg[(size_t) i] > lg[(size_t) i1]) { i2 = i1; i1 = i; }
                        else if (i2 < 0 || lg[(size_t) i] > lg[(size_t) i2]) i2 = i;
                    }
                    std::fprintf(strace, "S %ld %d %d %d %d %.6f %d %.6f %016llx\n", strace_req, gen, pos, tok, i1,
                                 lg[(size_t) i1], i2, i2 >= 0 ? lg[(size_t) i2] : 0.0f, (unsigned long long) h);
                    std::fflush(strace);
                }
                last_tok = tok;
                std::printf("T %d\n", tok);
                std::fflush(stdout);
                ++gen;
                if (is_stop(tok)) { finish = "stop"; break; }
                if ((max_new > 0 && gen >= max_new) || pos + 1 >= ctxv) break;
                if (!step(tok, pos) || !head_logits(0, 1, lg.data())) { finish = "error"; break; }
                hist.push_back(tok);
                ++pos;
                tier.rebalance_tick();
            }
            const double dec_ms = now_ms() - td0;
            const Ds41MoeStats st = tier.stats();
            if (std::strcmp(finish, "error") == 0) {
                std::fprintf(stderr, "serve: decode failed: %s\n", ferr.c_str());
                hist.clear();
                live_id.clear();
                snap_len = -1;
                finish = "length";
            }
            if (std::strcmp(finish, "grammar") == 0 || std::strcmp(finish, "nonfinite") == 0) {
                hist.clear(); live_id.clear(); snap_len = -1;
                snap_seed_n = cur_seed_n = 0;
#if defined(DS41_HAVE_DSPARK)
                dsp_next = -1;
#endif
            }
            std::fprintf(stderr, "serve: %d tokens in %.2f s = %.2f tok/s (%s); experts: %lld hit, %lld cpu, %lld pcie, %lld file",
                         gen, dec_ms / 1000.0, 1000.0 * std::max(0, gen - 1) / std::max(dec_ms, 1e-9), finish,
                         (long long) st.hits, (long long) st.cpu, (long long) st.pcie, (long long) st.file_tier);
            if (st.remote > 0) std::fprintf(stderr, ", %lld remote", (long long) st.remote);   // STRATA_DS41_REMOTE
            // INSTRUMENT (no behaviour change): the file tier's real cost per request, and whether it is re-reading
            // experts the vram_lru rule would admit.  `blocked` is the host's pure wait in the read pool (the ports
            // 'fwait'); `block` also spans the HIT launches, which overlap the reads.
            if (st.fileg > 0)
                std::fprintf(stderr, "; file tier %lld staged, %lld recurring (%.0f%%), blocked %.1f ms of %.1f ms",
                             (long long) st.fileg, (long long) st.fileg_recurring,
                             100.0 * (double) st.fileg_recurring / (double) st.fileg, st.fwait_ms, st.file_ms);
            std::fprintf(stderr, " (read wall %.2f s, spec %lld issued / %lld used)\n", st.file_ms / 1000.0,
                         (long long) st.spec_issued, (long long) st.spec_hits);
            dense.embd_prof_report("decode");
            tier.lru_stat_report("decode");
            vram_ledger_log("decode end");
            if (file_pred) {   // STRATA_FILE_PRED's totals so far (a served engine is killed, never reaches the end)
                std::fprintf(stderr, "file-pred: %lld file-tier routes", fp_miss[0]);
                for (int k = 1; k <= kFP; ++k)
                    std::fprintf(stderr, " | k=%d: top4 %.1f%% top8 %.1f%% top16 %.1f%%", k,
                                 100.0 * fp_hit[k][0] / std::max(1LL, fp_miss[k]), 100.0 * fp_hit[k][1] / std::max(1LL, fp_miss[k]),
                                 100.0 * fp_hit[k][2] / std::max(1LL, fp_miss[k]));
                std::fprintf(stderr, "\n");
            }
            if (vram_trace) {   // who holds the card while decoding (the expert slots are the rest)
                size_t tf = 0, tt = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(be), &tf, &tt);
                double dsp_gib = 0.0;
#if defined(DS41_HAVE_DSPARK)
                if (dsp) dsp_gib = (double) dsp->weight_bytes() / 1073741824.0;
#endif
                std::fprintf(stderr, "vram ledger: %s; DSpark weights %.2f GiB; free %.2f of %.2f GiB\n",
                             dense.vram_ledger().c_str(), dsp_gib, tf / 1073741824.0, tt / 1073741824.0);
            }
            if (const Ds41Dense::RouteMeter rm = dense.route_meter(false); rm.on && rm.slots > 0)
                std::fprintf(stderr, "serve: routing vs exact: %.2f%% of expert picks swapped, %.2f%% of router weight kept (%lld slots)\n",
                             100.0 * (double) rm.swaps / (double) rm.slots, 100.0 * rm.weight_kept, rm.slots);
            if (vram_trace) {   // who holds the card while decoding (the expert slots are the rest)
                size_t tf = 0, tt = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(be), &tf, &tt);
                double dsp_gib = 0.0;
#if defined(DS41_HAVE_DSPARK)
                if (dsp) dsp_gib = (double) dsp->weight_bytes() / 1073741824.0;
#endif
                std::fprintf(stderr, "vram ledger: %s; DSpark weights %.2f GiB; free %.2f of %.2f GiB\n",
                             dense.vram_ledger().c_str(), dsp_gib, tf / 1073741824.0, tt / 1073741824.0);
            }
#if defined(DS41_HAVE_DSPARK)
            if (rq_pass > 0)
                std::fprintf(stderr, "serve: DSpark %ld passes, %.2f tokens/pass (all requests %.2f)\n", rq_pass,
                             1.0 + (double) rq_acc / rq_pass, 1.0 + (double) sv_acc / std::max(1L, sv_pass));
                if (ss_n[0] > 0) {
                    std::fprintf(stderr, "serve: DSpark sample stats (expected acceptance per draft row: argmax p(argmax q) / sampled 1-TV, n):");
                    for (int r = 0; r < 5; ++r) if (ss_n[r]) std::fprintf(stderr, " r%d %.3f/%.3f n%ld", r, ss_det[r] / ss_n[r], ss_tv[r] / ss_n[r], ss_n[r]);
                    std::fputc('\n', stderr);
                }
            if (rq_pass > 0) {
                const double n = (double) rq_pass;
                std::fprintf(stderr, "serve: pass split %.2f ms/pass = verify %.2f (dense %.2f, tier %.2f, taps %.2f, logits %.2f) "
                             "+ sample %.2f + draft %.2f + other %.2f; file blocked %.2f ms/pass (%.1f%% of the pass)\n",
                             dec_ms / n, sq_ms[0] / n, (pv_ms[0] - pv0[0]) / n,
                             (pv_ms[1] - pv0[1]) / n, (pv_ms[2] - pv0[2]) / n, (pv_ms[3] - pv0[3]) / n, sq_ms[1] / n,
                             sq_ms[2] / n, (dec_ms - sq_ms[0] - sq_ms[1] - sq_ms[2]) / n,
                             st.fwait_ms / n, 100.0 * (st.fwait_ms / n) / std::max(1e-9, dec_ms / n));
            }
#endif
            tier.rebalance_tick(true);   // the gap until the next request: retire a large batch for the reader
            if (prof_req_on) { Ds41MoeTier::profiler(false); prof_req_on = false; }
            std::printf("DONE %d %d %.1f %.1f %s 0 0 %d %lld %lld 0 %lld 0 %d\n", gen, total, prompt_ms, dec_ms, finish, reused,
                        (long long) st.hits, (long long) st.lookups(), (long long) st.file_tier, total - reused);
            std::fflush(stdout);
            if (admit >= 0) {   // BADM: the request decodes on in its slot (the windows), or it is done
                const bool cont = gen == 1 && last_tok >= 0 && admit_max > 1 && std::strcmp(finish, "length") == 0 &&
                                  (int) hist.size() == total && total + 1 < ctxv;
                if (cont) {
                    BSlot & sl = bs[(size_t) admit];
                    sl = BSlot();
                    sl.active = true;
                    sl.x = last_tok;
                    sl.p = total;
                    sl.produced = 1;
                    sl.max_new = admit_max;
                    sl.t0 = now_ms();
                    sl.temp = temp; sl.top_k = tk; sl.top_p = top_p; sl.min_p = min_p;
                    sl.rng = rng;
                    sl.grammar = grammar;
                    sl.cls = RouteCls{ a.route_bias, a.route_bias_file, cur_rprot, cur_rpool };
                    sl.prefix_pending = std::move(request_prefix_pending);
                    sl.attention_stats = std::move(attention.stats);
                    attention.deferred = true;
                    std::fprintf(stderr, "strata batch: slot %d decodes on from %d tokens (%d reused; route bias %.2f/%.2f)\n",
                                 admit, total, reused, a.route_bias, a.route_bias_file);
                }
                std::printf("BADM %d %d\n", admit, cont ? 1 : 0);
                std::fflush(stdout);
                ++batch_epoch;
                if (!cont) {
                    publish_prefixes(request_prefix_pending, std::strcmp(finish, "cancel") != 0 && std::strcmp(finish, "error") != 0);
                    save_live("turn end");
                    if (std::strcmp(finish, "cancel") != 0 && std::strcmp(finish, "error") != 0)
                        persistent_save(live_prefix_identity, hist, live_id, snap_len, snap_logits, snap_seed, snap_seed_n, my_slot);
                }   // (a slot that decodes on goes to the pool at its BDONE)
            }
            // batch slots: every turn's boundary into the pool at once (an async copy of the new tail).  With one live
            // state the pool got it when the next request overwrote it; with slots a side request takes another slot,
            // nothing is overwritten, and an earlier boundary of this conversation (an edited turn's resume point) would
            // be gone with the slot's next snapshot (20.10 card: c3edit read 8185 tokens again instead of resuming at 8081)
            else if (my_slot >= 0) {
                publish_prefixes(request_prefix_pending, std::strcmp(finish, "cancel") != 0 && std::strcmp(finish, "error") != 0);
                save_live("turn end");
                if (std::strcmp(finish, "cancel") != 0 && std::strcmp(finish, "error") != 0)
                    persistent_save(live_prefix_identity, hist, live_id, snap_len, snap_logits, snap_seed, snap_seed_n, my_slot);
#if defined(DS41_HAVE_DSPARK)
                dsp_slot = my_slot;         // a solo request: DSpark's window is this slot's conversation now
                dsp_epoch = batch_epoch;
#endif
            } else if (std::strcmp(finish, "cancel") != 0 && std::strcmp(finish, "error") != 0) {
                publish_prefixes(request_prefix_pending, true);
                persistent_save(live_prefix_identity, hist, live_id, snap_len, snap_logits, snap_seed, snap_seed_n, my_slot);
            }
        }
        if (NS == 0 && snap_len > 0 && hist.size() >= (size_t) snap_len)
            persistent_save(live_prefix_identity, hist, live_id, snap_len, snap_logits, snap_seed, snap_seed_n, -1, true);
        persistent_prefix.flush();
        tier.close();
        // the stdin reader thread (detached) sits in getline holding cin's lock: a normal exit's stream teardown waits
        // on it until the client closes the pipe - leave without the static destructors
        std::fflush(stdout);
        std::fflush(stderr);
        flush_slot_attention();
        g_imat.save();   // STRATA_IMATRIX_OUT (static destructors do not run past _Exit)
#if defined(DS41_HAVE_DSPARK)
        if (dsp) dsp->save_counts();   // STRATA_DSPARK_COUNT (the destructor does not run past _Exit either)
#endif
        std::_Exit(0);
    }

    // ---- one-shot: prompt (+ perplexity), then generate
    if (prompt.empty()) { std::fprintf(stderr, "ds41_generate: empty prompt\n"); return 2; }
    host_affinity.pin(a.host_core);
    tier.reset_stats();
    const double tp0 = now_ms();
    std::vector<float> all;
    const int dm_tail = dump_dfly ? (int) prompt.size() - 1   // DFly2 reads target latents over the whole context
                      : dump_main ? std::min<int>(128, (int) prompt.size() - 1) : 0;   // DSpark's window, as steps
    bool spec = dsp_path != nullptr || dfly_path != nullptr;
#if !defined(DS41_HAVE_DSPARK)
    if (spec) { std::fprintf(stderr, "ds41_generate: STRATA_DSPARK: built without ds41_dspark\n"); return 2; }
#endif
    const int spec_depth = std::getenv("STRATA_DSPARK_DEPTH") ? std::atoi(std::getenv("STRATA_DSPARK_DEPTH")) : 4;
    if (spec && (!defer_vram || S < 17 || dump_main || dump_dfly || spec_depth < 0 || spec_depth > 5)) {
        std::fprintf(stderr, "ds41_generate: STRATA_DSPARK needs the GPU layer-major prompt path (S >= 17), depth 1..5, and no "
                             "STRATA_DUMP_MAIN\n");
        return 2;
    }
    // STRATA_FORCE_IDS=<file>: decode this token sequence (one id per line - a previous run's stdout) in place of the
    // sampled tokens, so kernel A/Bs whose variants round differently still do the same work (greedy decoding flips on
    // near-ties, and a different text means different experts and a different VRAM hit rate).  Under STRATA_DSPARK the
    // trunk's verdict rows are replaced by these tokens: a draft is accepted when it equals the forced token, so every
    // DSpark variant decodes the same text as plain decode with the same forcing.
    std::vector<int> forced;
    if (const char * fp = std::getenv("STRATA_FORCE_IDS")) {   // lines that are not a bare id (a memguard banner) skipped
        std::ifstream f(fp);
        for (std::string line; std::getline(f, line);) {
            char * end = nullptr;
            const long t = std::strtol(line.c_str(), &end, 10);
            if (end != line.c_str() && *end == '\0') forced.push_back((int) t);
        }
        std::fprintf(stderr, "STRATA_FORCE_IDS: %zu forced tokens from %s\n", forced.size(), fp);
    }
    if (spec && a.temp > 0) std::fprintf(stderr, "note: STRATA_DSPARK decodes greedily (temp ignored)\n");
    // the DSpark window needs per-position main_hidden, which the layer-major prompt does not produce: the last
    // min(128, L-1) prompt tokens run through pass_v (chunks of <= 16) after the VRAM cache opens
    const int sp_tail = spec ? std::min<int>(dfly_path ? 1 : 128, (int) prompt.size() - 1) : 0;
    // STRATA_PROFILE_PROMPT=1: nsys --capture-range=cudaProfilerApi captures exactly the layer-major prompt (as
    // STRATA_PROFILE_DECODE does the decode)
    static const bool prof_prompt = std::getenv("STRATA_PROFILE_PROMPT") != nullptr;
    if (prof_prompt) Ds41MoeTier::profiler(true);
    ds41_attn::RequestStats attention;
    ds41_attn::StatsScope attention_scope(&attention.stats);
    const bool ok = feed(prompt.data(), (int) prompt.size() - dm_tail - sp_tail, 0, [&](int done) {
        if (!a.quiet) std::fprintf(stderr, "\rprompt %d/%zu", done, prompt.size());
    }, a.ppl || !a.dump_logits.empty() ? &all : nullptr);
    if (prof_prompt) Ds41MoeTier::profiler(false);
    if (!ok) { std::fprintf(stderr, "\nds41_generate: prefill: %s\n", ferr.c_str()); return 1; }
    if (dm_tail > 0 && defer_vram && !open_cache()) { std::fprintf(stderr, "ds41_generate: deferred seed: %s\n", err.c_str()); return 1; }
    for (int i = (int) prompt.size() - dm_tail; i < (int) prompt.size(); ++i)
        if (!step(prompt[(size_t) i], i) || !head_logits(0, 1, last_logits.data())) {
            std::fprintf(stderr, "ds41_generate: dump-main prompt step: %s\n", ferr.c_str());
            return 1;
        }
#if defined(DS41_HAVE_DSPARK)
    int sp_bonus = -1;   // the trunk's token for position L (argmax of the last prompt row) and DSpark's first drafts
    int sp_ids[5] = {0}, sp_tmp[5];
    float sp_conf[5] = { 10, 10, 10, 10, 10 };   // DFly2 has no confidence head: every draft passes the filters
    // DFly2: draft after pass column `col` (= position a-1); anchor = the trunk's token for a, prevtok = the one at a-1
    std::vector<int32_t> df_sel[3];
    std::vector<float> df_selm[3], df_x, df_pre;
    double df_ms = 0, df_main_ms = 0;
    auto dfly_draft = [&](int col, int a_pos, int anchor, int prevtok, int depth, int * ids) -> bool {
        Ds41DFly2Ctx cx;
        const auto & tl = dfly->target_layers();
        for (int i = 0; i < 3; ++i) {
            if (!dense.dfly2_tap(tl[(size_t) i], col, &cx.raw[i], &cx.comp[i], df_sel[i], df_selm[i], &cx.K[i])) { ferr = dense.last_error(); return false; }
            cx.sel[i] = df_sel[i].data();
            cx.selm[i] = df_selm[i].data();
        }
        if (!dense.read_state_cols(col, 1, df_x) || !dense.read_pre_col(col, df_pre)) { ferr = dense.last_error(); return false; }
        cx.x = df_x.data();
        cx.pre = df_pre.data();
        float pr[5];
        if (!dfly->draft(cx, a_pos, anchor, prevtok, depth, ids, pr)) { ferr = dfly->last_error(); return false; }
        for (int i = 0; i < 5; ++i) {   // as a logit, the form DSpark's confidence head gives (sig() in the cuts)
            const float q = std::min(std::max(pr[i], 1e-6f), 1.0f - 1e-6f);
            sp_conf[i] = std::log(q / (1.0f - q));
            if (ids[i] < 0) sp_conf[i] = -30.0f;
        }
        // STRATA_DFLY2_LOG=<file> (gate tap): per draft "a anchor prev d1..d5 K28 K32 K36"
        static FILE * dlog = std::getenv("STRATA_DFLY2_LOG") ? std::fopen(std::getenv("STRATA_DFLY2_LOG"), "w") : nullptr;
        if (dlog) {
            std::fprintf(dlog, "%d %d %d", a_pos, anchor, prevtok);
            for (int i = 0; i < 5; ++i) std::fprintf(dlog, " %d", ids[i]);
            std::fprintf(dlog, " %d %d %d\n", cx.K[0], cx.K[1], cx.K[2]);
            std::fflush(dlog);
        }
        df_ms += dfly->last_ms();
        df_main_ms += dfly->last_main_ms();
        return true;
    };
    if (spec && dfly_path) {
        if (!open_cache()) { std::fprintf(stderr, "ds41_generate: deferred seed: %s\n", err.c_str()); return 1; }
        bias_now = false;
        apply_bias();
        const int i0 = (int) prompt.size() - sp_tail;
        if (!pass_v(prompt.data() + i0, sp_tail, i0, kPromptPass)) { std::fprintf(stderr, "ds41_generate: DFly2 tail: %s\n", ferr.c_str()); return 1; }
        std::copy(vlog.end() - nv, vlog.end(), last_logits.begin());
        sp_bonus = (int) (std::max_element(last_logits.begin(), last_logits.end()) - last_logits.begin());
        if (!forced.empty()) sp_bonus = forced[0];
        if (!dfly_draft(sp_tail - 1, (int) prompt.size(), sp_bonus, prompt.back(), spec_depth, sp_ids)) {
            std::fprintf(stderr, "ds41_generate: DFly2 draft: %s\n", ferr.c_str());
            return 1;
        }
        bias_now = true;
        apply_bias();
    } else if (spec) {
        if (!open_cache()) { std::fprintf(stderr, "ds41_generate: deferred seed: %s\n", err.c_str()); return 1; }
        bias_now = false;   // the tail is PROMPT: it routes like the rest of the prompt (no decode biases), as plain decode
        apply_bias();
        std::vector<int> spos;
        for (int i0 = (int) prompt.size() - sp_tail; i0 < (int) prompt.size(); i0 += 16) {
            const int m = std::min<int>(16, (int) prompt.size() - i0);
            if (!pass_v(prompt.data() + i0, m, i0, kPromptPass)) { std::fprintf(stderr, "ds41_generate: DSpark seed: %s\n", ferr.c_str()); return 1; }
            spos.resize((size_t) m);
            for (int t = 0; t < m; ++t) spos[(size_t) t] = i0 + t;
            const bool last = i0 + m == (int) prompt.size();
            if (last) {
                std::copy(vlog.end() - nv, vlog.end(), last_logits.begin());
                sp_bonus = (int) (std::max_element(last_logits.begin(), last_logits.end()) - last_logits.begin());
                if (!forced.empty()) sp_bonus = forced[0];
            }
            if (!dsp->step(vh.data(), spos.data(), m, last ? sp_bonus : -1, last ? sp_ids : sp_tmp, sp_conf)) {
                std::fprintf(stderr, "ds41_generate: DSpark seed step: %s\n", dsp->last_error().c_str());
                return 1;
            }
        }
        bias_now = true;    // decode: route bias + file penalty on (open_cache's state)
        apply_bias();
    }
#endif
    const double prompt_ms = now_ms() - tp0;
    if (defer_vram && dm_tail == 0 && !spec) {   // the prompt is done: its buffers go back, the VRAM expert cache opens into the free space
        if (!open_cache()) { std::fprintf(stderr, "ds41_generate: deferred seed: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "\nVRAM after the prompt: %.2f GiB free -> %.2f GiB of expert slots: %lld experts in VRAM (%.1f s)",
                     seed_free, seed_gib, (long long) tier.resident(), seed_s);
    }
    const Ds41MoeStats pst = tier.stats();
    std::fprintf(stderr, "\nprompt: %zu tokens in %.2f s = %.1f tok/s (experts %lld hit / %lld cpu / %lld pcie / %lld file)\n",
                 prompt.size(), prompt_ms / 1000.0, 1000.0 * prompt.size() / prompt_ms, (long long) pst.hits,
                 (long long) pst.cpu, (long long) pst.pcie, (long long) pst.file_tier);
    std::fprintf(stderr, "prompt split: dense %.1f s, experts %.1f s (file wait %.1f s), logits %.1f s\n", fd_dense / 1000.0,
                 fd_tier / 1000.0, pst.file_ms / 1000.0, fd_logits / 1000.0);
    dense.embd_prof_report("prompt");
    tier.lru_stat_report("prompt");
    if (a.ppl) {
        double nll = 0;
        int n = 0, top1 = 0;
        for (size_t t = 0; t + 1 < prompt.size(); ++t) {
            const float * lg = all.data() + t * (size_t) nv;
            nll -= log_softmax_at(lg, nv, prompt[t + 1]);
            top1 += (int) (std::max_element(lg, lg + nv) - lg) == prompt[t + 1];
            ++n;
        }
        std::printf("PPL %.4f  mean NLL %.4f over %d tokens, top-1 %.3f\n", std::exp(nll / std::max(1, n)), nll / std::max(1, n), n,
                    (double) top1 / std::max(1, n));
    }
    if (!a.dump_logits.empty()) {
        // STRATA_DUMP_ROWS=<from>:<to> (measurement): only rows from..to-1 (llama-perplexity's scored half of a chunk)
        size_t r0 = 0, r1 = all.size() / (size_t) nv;
        if (const char * dr = std::getenv("STRATA_DUMP_ROWS")) {
            const char * c = std::strchr(dr, ':');
            r0 = std::min(r1, (size_t) std::atoll(dr));
            if (c) r1 = std::min(r1, std::max(r0, (size_t) std::atoll(c + 1)));
        }
        std::ofstream f(a.dump_logits, std::ios::binary);
        f.write((const char *) (all.data() + r0 * (size_t) nv), (std::streamsize) ((r1 - r0) * (size_t) nv * 4));
    }
    if (!a.dump_last.empty()) {   // the last row's logits - the one row enc-skip still computes exactly
        std::ofstream f(a.dump_last, std::ios::binary);
        f.write((const char *) last_logits.data(), (std::streamsize) (last_logits.size() * 4));
    }
    tier.reset_stats();
    // STRATA_PROFILE_DECODE=1: nsys --capture-range=cudaProfilerApi captures exactly the decode
    static const bool prof_decode = std::getenv("STRATA_PROFILE_DECODE") != nullptr;
    if (prof_decode) Ds41MoeTier::profiler(true);
    const double td0 = now_ms();
    double dec_head_ms = 0;   // STRATA_DEC_PROF: the one-shot decode's head_logits (outside step())
    std::vector<float> lg = last_logits;
    int pos = (int) prompt.size(), gen = 0;
    if (std::getenv("STRATA_DEC_REPORT")) {   // the census the decode starts from (see dec-report below)
        int64_t cv = 0, ca = 0, cb = 0;
        tier.cache_census(cv, ca, cb);
        std::fprintf(stderr, "dec-report: start | vram %lld arena %lld both %lld\n", (long long) cv, (long long) ca,
                     (long long) cb);
    }
#if defined(DS41_HAVE_DSPARK)
    // ---- DSpark: P = the last fed position, t = the trunk's token for P+1 (not fed yet), d = drafts for P+2..
    // A pass verifies [t, d0..d(k-1)] at P+1..P+1+k; g_i = the argmax of row P+1+i (the trunk's token for P+2+i);
    // a = #leading d_i == g_i; d0..d(a-1) + t' = g_a are emitted, DSpark appends the a+1 accepted rows and drafts
    // after t'.  Every cache is position-indexed (rejected rows are overwritten when re-fed; the window ring is sized
    // for it), except the ratio-2 compressor's 2-slot state ring: a pass writes its LAST 2 tokens' states, so after a
    // rejection a pass that starts at an odd position re-feeds the last accepted token (its group's state then comes
    // from inside the pass).
    // STRATA_ROUTE_TRACE=<file> (measurement only): the verify passes' routing + acceptance, for
    // tools/v41/sim/route_sim.py (session 13: in-pass draft pruning and the VRAM replacement policy, replayed offline)
    if (const char * rt = std::getenv("STRATA_ROUTE_TRACE")) tier.trace_open(rt);
    long sp_pass = 0, sp_acc = 0, sp_refeed = 0, sp_full = 0;
    const bool sp_noacc = std::getenv("STRATA_DSPARK_NOACC") != nullptr;
    double sp_vms = 0, sp_dms = 0;
    long sp_prof_n = 0;
    if (spec) {
        int P = (int) prompt.size() - 1, t = sp_bonus, prev = prompt.back();
        bool dirty = false;   // the last pass rejected something
        std::vector<int> vt;
        auto emit = [&](int tok) -> bool {   // false = stop here
            std::printf("%d\n", tok);
            std::fflush(stdout);
            ++gen;
            return !(std::find(a.stop.begin(), a.stop.end(), tok) != a.stop.end() || tok == (int) G.eos || gen >= a.n_predict);
        };
        // STRATA_DSPARK_CONF=<tau>: verify only the leading drafts whose confidence-head probability (sigmoid of
        // conf) is >= tau - a draft that will be rejected still costs its experts' PCIe / NVMe bytes in the verify
        // pass, while every emitted token is still the trunk's own (lossless: only the verify width changes).
        // STRATA_DSPARK_CONFLOG=<file>: per pass "k acc verify_ms p0 p1 p2 p3 p4" (the offline threshold screen).
        static const float conf_tau = std::getenv("STRATA_DSPARK_CONF") ? (float) std::atof(std::getenv("STRATA_DSPARK_CONF")) : -1.0f;
        static FILE * conf_log = std::getenv("STRATA_DSPARK_CONFLOG") ? std::fopen(std::getenv("STRATA_DSPARK_CONFLOG"), "w") : nullptr;
        auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        // STRATA_DSPARK_SCHED=1: the verify width is chosen per pass the way DeepInfer's MTPVarlen::schedule chooses it -
        // the k (0..depth) with the most expected tokens per expected ms.  Expected tokens = 1 + sum over j <= k of the
        // product of c_0..c_(j-1), c_i = sigmoid(conf_i) (DeepInfer multiplies its confidence head's per-token rates the
        // same way).  Expected ms = the median of the last 16 passes of that width, verify + draft step: measured here,
        // since this PC's cost is the drafts' expert misses, not a GPU launch curve.  The first passes measure every width
        // (4 each), and every 24th pass re-measures the stalest one.  Without STRATA_DSPARK_CONF.
        static const bool sched = std::getenv("STRATA_DSPARK_SCHED") && std::getenv("STRATA_DSPARK_SCHED")[0] == '1';
        std::vector<std::deque<double>> sk_ms(6);
        std::vector<long> sk_last(6, -1);
        long sk_pick[6] = { 0, 0, 0, 0, 0, 0 };
        auto med = [](const std::deque<double> & q) {
            std::vector<double> v(q.begin(), q.end());
            std::nth_element(v.begin(), v.begin() + (long) (v.size() / 2), v.end());
            return v[v.size() / 2];
        };
        static const int dec_report_s = std::getenv("STRATA_DEC_REPORT") ? std::atoi(std::getenv("STRATA_DEC_REPORT")) : 0;
        int rep_mark = 0;
        while (emit(t)) {
            int k = std::min(spec_depth, a.n_predict - gen);   // drafts past the budget are never emitted
            if (conf_tau >= 0) {
                int kk = 0;
                while (kk < k && sig(sp_conf[kk]) >= conf_tau) ++kk;
                k = kk;
            }
            static const float cum = std::getenv("STRATA_DSPARK_CUM") ? (float) std::atof(std::getenv("STRATA_DSPARK_CUM")) : -1.0f;
            if (cum > 0) {   // STRATA_DSPARK_CUM=<c>: as the serve loop
                float pc = 1.0f;
                int kk = 0;
                while (kk < k && (pc *= sig(sp_conf[kk])) >= cum) ++kk;
                k = kk;
            }
            if (sched) {
                const int kmax = k;
                int pick = -1;
                for (int w = 0; w <= kmax && pick < 0; ++w)
                    if (sk_ms[(size_t) w].size() < 4) pick = w;
                if (pick < 0 && sp_pass % 24 == 23) {
                    long oldest = sp_pass;
                    for (int w = 0; w <= kmax; ++w)
                        if (sk_last[(size_t) w] < oldest) { oldest = sk_last[(size_t) w]; pick = w; }
                }
                if (pick < 0) {
                    double best = -1, e = 1, cp = 1;
                    for (int w = 0; w <= kmax; ++w) {
                        if (w > 0) { cp *= sig(sp_conf[w - 1]); e += cp; }
                        const double tput = e / med(sk_ms[(size_t) w]);
                        if (tput > best) { best = tput; pick = w; }
                    }
                }
                k = pick;
                ++sk_pick[k];
            }
            const bool refeed = dirty && ((P + 1) & 1);
            vt.clear();
            if (refeed) vt.push_back(prev);
            vt.push_back(t);
            for (int i = 0; i < k; ++i) vt.push_back(sp_ids[i]);
            const int r0 = refeed ? 1 : 0, p0 = refeed ? P : P + 1;
            const double tv = now_ms();
            if (!pass_v(vt.data(), (int) vt.size(), p0, kVerifyPass)) { std::fprintf(stderr, "ds41_generate: verify: %s\n", ferr.c_str()); return 1; }
            sp_vms += now_ms() - tv;
            // STRATA_DSPARK_DUMP=<file> (correctness tap): every verify row as {pos, m, row, refeed, nv floats} - row
            // `pos` predicts the token at pos+1, so it lines up with row `pos` of a --dump-logits prefill of the stream
            static FILE * sp_dump = std::getenv("STRATA_DSPARK_DUMP") ? std::fopen(std::getenv("STRATA_DSPARK_DUMP"), "wb") : nullptr;
            if (sp_dump) {
                for (int i = 0; i < (int) vt.size(); ++i) {
                    const int32_t hdr[4] = { p0 + i, (int32_t) vt.size(), i, refeed ? 1 : 0 };
                    std::fwrite(hdr, 4, 4, sp_dump);
                    std::fwrite(vlog.data() + (size_t) i * nv, 4, (size_t) nv, sp_dump);
                }
                std::fflush(sp_dump);
            }
            int g[6];
            for (int i = 0; i <= k; ++i) {
                const float * row = vlog.data() + (size_t) (r0 + i) * nv;
                g[i] = (int) (std::max_element(row, row + nv) - row);
                if (gen + i < (int) forced.size()) g[i] = forced[(size_t) (gen + i)];   // STRATA_FORCE_IDS: the forced verdict
            }
            const double pass_ms = now_ms() - tv;
            int acc = 0;
            while (acc < k && sp_ids[acc] == g[acc]) ++acc;
            if (sp_noacc) acc = 0;   // bisect tap: every draft rejected (the stream must stay plain greedy)
            ++sp_pass; sp_acc += acc; sp_refeed += refeed; sp_full += acc == k;
            if (conf_log) {
                // acceptance of EVERY draft against the trunk rows this pass computed (beyond k: unknown, -1)
                std::fprintf(conf_log, "%d %d %.2f", k, acc, now_ms() - tv);
                for (int i = 0; i < spec_depth; ++i) std::fprintf(conf_log, " %.4f", sig(sp_conf[i]));
                std::fprintf(conf_log, "\n");
                std::fflush(conf_log);
            }
            {   // STRATA_ROUTE_TRACE: 'P' {m, k, acc, refeed, verify ms, conf p0..p4}
                float pm[10] = { (float) vt.size(), (float) k, (float) acc, (float) refeed, (float) (now_ms() - tv) };
                for (int i = 0; i < 5; ++i) pm[5 + i] = i < spec_depth ? sig(sp_conf[i]) : 0.0f;
                tier.trace_mark(pm, 10);
            }
            int spos[6];
            for (int i = 0; i <= acc; ++i) spos[i] = P + 1 + i;
            const int drafts[5] = { sp_ids[0], sp_ids[1], sp_ids[2], sp_ids[3], sp_ids[4] };
            const double td = now_ms();
            if (dfly) {   // anchor g[acc] at P+2+acc; the last accepted row = pass row r0+acc (position P+1+acc)
                const int ptok = acc == 0 ? t : drafts[acc - 1];
                if (!dfly_draft(r0 + acc, P + 2 + acc, g[acc], ptok, spec_depth, sp_ids)) {
                    std::fprintf(stderr, "ds41_generate: DFly2 draft: %s\n", ferr.c_str());
                    return 1;
                }
            } else if (!dsp->step(vh.data() + (size_t) r0 * 3 * n_embd, spos, acc + 1, g[acc], sp_ids, sp_conf)) {
                std::fprintf(stderr, "ds41_generate: DSpark step: %s\n", dsp->last_error().c_str());
                return 1;
            }
            sp_dms += now_ms() - td;
            if (sched) {
                std::deque<double> & q = sk_ms[(size_t) k];
                q.push_back(pass_ms + (now_ms() - td));
                if (q.size() > 16) q.pop_front();
                sk_last[(size_t) k] = sp_pass;
            }
            bool more = true;
            for (int i = 0; i < acc && more; ++i) more = emit(drafts[i]);
            if (dec_report_s > 0 && gen / dec_report_s != rep_mark) {   // as the plain loop's dec-report (at the pass that crosses k)
                rep_mark = gen / dec_report_s;
                const Ds41MoeStats s = tier.stats();
                int64_t cv = 0, ca = 0, cb = 0;
                tier.cache_census(cv, ca, cb);
                std::fprintf(stderr, "dec-report: %d tokens %.0f ms | hit %lld cpu %lld pcie %lld file %lld | read %.0f ms | "
                             "arena swaps %lld vram swaps %lld demotes %lld | vram %lld arena %lld both %lld | passes %ld acc %ld\n",
                             gen, now_ms() - td0, (long long) s.hits, (long long) s.cpu, (long long) s.pcie,
                             (long long) s.file_tier, s.file_ms, (long long) s.arena_swaps, (long long) s.vram_swaps,
                             (long long) s.vram_demotes, (long long) cv, (long long) ca, (long long) cb, sp_pass, sp_acc);
            }
            if (!more) break;
            prev = acc == 0 ? t : drafts[acc - 1];
            dirty = acc < k;
            P += 1 + acc;
            t = g[acc];
            if (dprof) {
                ++sp_prof_n;
                if (sp_prof_n % 32 == 0 && sp_pass > 0)
                    std::fprintf(stderr, "DSpark ms/token: verify %.2f draft %.2f acc %.2f (%ld passes)\n", sp_vms / sp_pass,
                                 sp_dms / sp_pass, (double) sp_acc / sp_pass, sp_pass);
            }
        }
        if (dprof && sp_pass > 0)
            std::fprintf(stderr, "DSpark totals: verify %.2f ms/pass draft %.2f ms/pass acc %.2f (%ld passes, %ld tokens)\n",
                         sp_vms / sp_pass, sp_dms / sp_pass, (double) sp_acc / sp_pass, sp_pass, gen);
        if (sched) {
            std::fprintf(stderr, "DSpark sched: passes by width");
            for (int w = 0; w <= spec_depth; ++w)
                std::fprintf(stderr, " k%d %ld (%.0f ms)", w, sk_pick[w], sk_ms[(size_t) w].empty() ? 0.0 : med(sk_ms[(size_t) w]));
            std::fprintf(stderr, "\n");
        }
        if (sp_pass > 0)   // always: acceptance + the draft cost (the DFly2 gate reads these)
            std::fprintf(stderr, "spec: %s %ld passes, drafted accepted %.3f/pass (+1 bonus), full %ld, refeed %ld, verify %.2f ms/pass, "
                         "draft %.2f ms/pass%s\n", dfly ? "DFly2" : "DSpark", sp_pass, (double) sp_acc / sp_pass, sp_full, sp_refeed,
                         sp_vms / sp_pass, sp_dms / sp_pass,
                         dfly ? (" (blocks+slot1 " + std::to_string(df_main_ms / std::max(1L, sp_pass)) + " ms)").c_str() : "");
    }
#endif
    for (; !spec && gen < a.n_predict; ++gen) {
        int tok = sample_p(lg.data(), nv, a.temp, 0, 1.0f, 0.0f, rng);
        if (gen < (int) forced.size()) {
            // STRATA_DEC_MARGIN=1 (gate tap, with STRATA_FORCE_IDS): per step the argmax, its logit and the forced
            // token's logit - a forced stream that leaves the greedy path at a near-tie shows a tiny gap there
            static const bool margin = std::getenv("STRATA_DEC_MARGIN") != nullptr;
            if (margin && tok != forced[(size_t) gen])
                std::fprintf(stderr, "margin: step %d argmax %d (%.4f) forced %d (%.4f) gap %.4f\n", gen, tok, lg[(size_t) tok],
                             forced[(size_t) gen], lg[(size_t) forced[(size_t) gen]], lg[(size_t) tok] - lg[(size_t) forced[(size_t) gen]]);
            tok = forced[(size_t) gen];
        }
        // STRATA_DEC_TOPK=<file> (measurement): per step {int32 step, int32 token, f32 logsumexp, f32 token's logit,
        // kTopK x {int32 id, f32 logit}} of the logits that chose `tok` - for teacher-forced logprob / top-K comparisons
        // (DeepInfer's yoco_equiv method) between engine variants that decode the same STRATA_FORCE_IDS tokens
        static std::FILE * topk_f = std::getenv("STRATA_DEC_TOPK") ? std::fopen(std::getenv("STRATA_DEC_TOPK"), "wb") : nullptr;
        if (topk_f) {
            constexpr int kTopK = 32;
            double mx = -INFINITY, se = 0;
            for (int i = 0; i < nv; ++i) mx = std::max(mx, (double) lg[(size_t) i]);
            for (int i = 0; i < nv; ++i) se += std::exp((double) lg[(size_t) i] - mx);
            static std::vector<int> ix;
            ix.resize((size_t) nv);
            for (int i = 0; i < nv; ++i) ix[(size_t) i] = i;
            auto by = [&](int x, int y) { return lg[(size_t) x] > lg[(size_t) y] || (lg[(size_t) x] == lg[(size_t) y] && x < y); };
            std::nth_element(ix.begin(), ix.begin() + kTopK, ix.end(), by);
            std::sort(ix.begin(), ix.begin() + kTopK, by);
            const int32_t hd[2] = { gen, tok };
            const float hf[2] = { (float) (mx + std::log(se)), lg[(size_t) tok] };
            std::fwrite(hd, 4, 2, topk_f);
            std::fwrite(hf, 4, 2, topk_f);
            for (int i = 0; i < kTopK; ++i) {
                const int32_t id = ix[(size_t) i];
                std::fwrite(&id, 4, 1, topk_f);
                std::fwrite(&lg[(size_t) id], 4, 1, topk_f);
            }
            std::fflush(topk_f);
        }
        // STRATA_DEC_LOGITS=<file> (measurement): per step the full f32 logits that chose `tok` (nv floats, no header) -
        // with a one-token prompt, row `gen` lines up with row `gen` of a --dump-logits prefill of the same stream
        static std::FILE * lg_f = std::getenv("STRATA_DEC_LOGITS") ? std::fopen(std::getenv("STRATA_DEC_LOGITS"), "wb") : nullptr;
        if (lg_f) {
            std::fwrite(lg.data(), 4, (size_t) nv, lg_f);
            std::fflush(lg_f);
        }
        std::printf("%d\n", tok);
        std::fflush(stdout);
        if (std::find(a.stop.begin(), a.stop.end(), tok) != a.stop.end() || tok == (int) G.eos) { ++gen; break; }
        if (gen + 1 == a.n_predict) { ++gen; break; }
        if (!step(tok, pos)) { std::fprintf(stderr, "ds41_generate: decode: %s\n", ferr.c_str()); return 1; }
        const double th0 = dprof ? now_ms() : 0;
        if (!head_logits(0, 1, lg.data())) { std::fprintf(stderr, "ds41_generate: decode: %s\n", ferr.c_str()); return 1; }
        if (dprof) dec_head_ms += now_ms() - th0;
        ++pos;
        // STRATA_DEC_REPORT=<k> (diagnostic): every k tokens the cumulative tier counters and the VRAM / arena census
        static const int dec_report = std::getenv("STRATA_DEC_REPORT") ? std::atoi(std::getenv("STRATA_DEC_REPORT")) : 0;
        if (dec_report > 0 && (gen + 1) % dec_report == 0) {
            const Ds41MoeStats s = tier.stats();
            int64_t cv = 0, ca = 0, cb = 0;
            tier.cache_census(cv, ca, cb);
            std::fprintf(stderr, "dec-report: %d tokens %.0f ms | hit %lld cpu %lld pcie %lld file %lld | read %.0f ms | "
                         "arena swaps %lld vram swaps %lld demotes %lld | vram %lld arena %lld both %lld\n",
                         gen + 1, now_ms() - td0, (long long) s.hits, (long long) s.cpu, (long long) s.pcie,
                         (long long) s.file_tier, s.file_ms, (long long) s.arena_swaps, (long long) s.vram_swaps,
                         (long long) s.vram_demotes, (long long) cv, (long long) ca, (long long) cb);
        }
    }
    const double dec_ms = now_ms() - td0;
    if (prof_decode) Ds41MoeTier::profiler(false);
    const Ds41MoeStats st = tier.stats();
    std::fprintf(stderr, "decode: %d tokens in %.2f s = %.2f tok/s; experts %lld hit / %lld cpu / %lld pcie / %lld file "
                 "(%.1f%% VRAM hits), cpu %.0f ms, file %.0f ms; spec reads %lld issued / %lld used; prefetch %lld issued / "
                 "%lld outside the arena / %lld used\n",
                 gen, dec_ms / 1000.0, 1000.0 * std::max(0, gen - 1) / std::max(dec_ms, 1e-9), (long long) st.hits,
                 (long long) st.cpu, (long long) st.pcie, (long long) st.file_tier,
                 100.0 * st.hits / std::max<int64_t>(1, st.lookups()), st.cpu_ms, st.file_ms,
                 (long long) st.spec_issued, (long long) st.spec_hits, (long long) st.prefetch_issued,
                 (long long) st.prefetch_dummy, (long long) st.prefetched_useful);
    dense.embd_prof_report("decode");
    tier.lru_stat_report("decode");
    if (dprof && !spec)
        std::fprintf(stderr, "decode head: %.2f ms/token (%.0f ms over %d tokens)\n", dec_head_ms / std::max(1, gen - 1),
                     dec_head_ms, gen);
    if (spec)
        std::fprintf(stderr, "DSpark: %ld verify passes, %.3f accepted drafts/pass = %.3f tokens/pass, %.1f%% full, %ld re-fed; "
                     "verify %.1f ms/pass, draft %.2f ms/pass (depth %d)\n", sp_pass, (double) sp_acc / std::max(1L, sp_pass),
                     1.0 + (double) sp_acc / std::max(1L, sp_pass), 100.0 * sp_full / std::max(1L, sp_pass), sp_refeed,
                     sp_vms / std::max(1L, sp_pass), sp_dms / std::max(1L, sp_pass), spec_depth);
    if (spec)
        std::fprintf(stderr, "pass_v split (all %ld passes, %.2f tokens each): dense %.1f ms, tier %.1f ms, taps %.1f ms, "
                     "logits %.1f ms per pass\n", pv_n, (double) pv_tok / std::max(1L, pv_n), pv_ms[0] / std::max(1L, pv_n),
                     pv_ms[1] / std::max(1L, pv_n), pv_ms[2] / std::max(1L, pv_n), pv_ms[3] / std::max(1L, pv_n));
    if (dump_main) std::fclose(dump_main);
    if (dump_dfly) std::fclose(dump_dfly);
    if (file_pred) {
        std::fprintf(stderr, "file-pred: %lld file-tier routes", fp_miss[0]);
        for (int k = 1; k <= kFP; ++k)
            std::fprintf(stderr, " | k=%d: %lld scored, in top4 %.1f%% top8 %.1f%% top16 %.1f%%", k, fp_miss[k],
                         100.0 * fp_hit[k][0] / std::max(1LL, fp_miss[k]), 100.0 * fp_hit[k][1] / std::max(1LL, fp_miss[k]),
                         100.0 * fp_hit[k][2] / std::max(1LL, fp_miss[k]));
        std::fprintf(stderr, "\nfile-pred candidates (file-tier experts in the top 4/8/16, all layers):");
        for (int k = 1; k <= kFP; ++k)
            std::fprintf(stderr, " k=%d %lld/%lld/%lld", k, fp_cand[k][0], fp_cand[k][1], fp_cand[k][2]);
        std::fprintf(stderr, "\n");
    }
    tier.close();
    return 0;
}
