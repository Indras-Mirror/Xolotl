#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../cli/refusal.hpp"
#include "context.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"
#include "xolotl/models/qwen4exp/decode/dmtp.hpp"

namespace xolotl::models::qwen4exp::generate {


int weights(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& pack_files = *context.pack_files;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& hc8_names = *context.hc8_names;
    auto& pool_bytes = *context.pool_bytes;

    // ---- the model's bytes from the model file's tables: the dense weights, the 8-bit copies, the draft layer, the head
    // and every expert (what the RAM and VRAM checks below weigh; the start's total is what its pass places).
    uint64_t model_bytes = 0, expert_total_bytes = 0, cuda0_fixed_bytes = 0;   // the latter: all but the cache fill
    for (int64_t l = 0; l < g.n_layers; ++l)
        expert_total_bytes += xolotl::kernels::cpu::expert_layout().layer_total_bytes(l);
    // The default expert mode copies every expert into RAM and keeps it there, so a machine that cannot hold them
    // would swap until it froze.  Refuse before anything is allocated.  (A shared arena may already be in RAM.)
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        bool known = false;
        const uint64_t budget = xolotl::platform::ram_budget(&known);
        if (known && expert_total_bytes > budget) {
            xolotl::log::error("xolotl", "the experts need %.1f GiB of RAM, %.1f GiB can be pinned; use "
                                 "--resident-experts or --mmap-experts",
                         (double) expert_total_bytes / 1073741824.0,
                         (double) budget / 1073741824.0);
            return 1;
        }
    }
    // CUDA0's int8 projections: those of its layers (a layer split: those before the first stage's) and any outside a layer
    const DenseI8& dense_i8 = *context.dense_i8;
    const int64_t i8_hi = multi_gpu ? (*context.split_at)[0] : g.n_layers;
    uint64_t dense_bytes = 0, mtp_bytes = 0;
    xolotl::core::NativeHead::Form head_form;
    std::set<std::string> index_names;
    for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
    const bool planned =
        xolotl::core::NativeDense::plan_bytes(o.native_shards, true, 0, -1, dense_bytes, err) &&
        xolotl::core::NativeHead::plan_form(o.native_shards, *context.model_file, head_form, err) &&
        (o.mtp.empty() || o.spec < 2 ||
         xolotl::core::MtpDrafter::plan_bytes(xolotl::core::MtpFiles::from(srcs),
                                              xolotl::core::MtpDrafter::draft_geometry(xolotl::core::MtpFiles::from(srcs), g),
                                              mtp_bytes, err));
    const uint64_t head_bytes = head_form.bytes();
    uint64_t df_bytes = 0;
    if (planned && !o.dflash2.empty() && o.spec >= 2) {
        xolotl::core::Dflash2Config dc;
        if (!xolotl::core::Dflash2Config::from_meta(context.model_file->meta(), g, srcs.dflash2.bytes, dc, err)) {
            xolotl::log::error("xolotl generate", "%s", err.c_str());
            return 1;
        }
        uint64_t df_sec = srcs.dflash2.bytes;
        if (const xolotl::core::Json* dfm = context.model_file->meta().get("dflash2")) {
            if (const xolotl::core::Json* ts = dfm->get("tensors")) {
                const xolotl::core::Json* cb = ts->get("candidate_selector.predecessor_codebook");
                if (cb == nullptr) cb = ts->get("selector.pred");
                const xolotl::core::Json* b = cb ? cb->get("bytes") : nullptr;
                if (b != nullptr && b->type == xolotl::core::Json::Type::Int && !b->neg &&
                    b->u64() > 0 && b->u64() % 256 == 0 && b->u64() < df_sec / 2) {
                    df_sec -= 2 * b->u64();
                }
            }
        }
        df_bytes = xolotl::core::Dflash2Drafter::plan_bytes(dc, g, std::max(o.batch, 1),
                                                            xolotl::models::qwen4exp::window_rows(o), df_sec,
                                                            head_bytes);
    }
    // the DMTP drafter's bytes: the full-attention rings hold the context ceiling, capped at 262144 cells (v1)
    uint64_t dm_bytes = 0;
    if (planned && !o.dmtp.empty() && o.spec >= 2) {
        xolotl::core::DmtpConfig dc;
        if (!xolotl::core::DmtpConfig::from_meta(context.model_file->meta(), g, srcs.dmtp.bytes, dc, err)) {
            xolotl::log::error("xolotl generate", "%s", err.c_str());
            return 1;
        }
        dm_bytes = xolotl::core::DmtpDrafter::plan_bytes(dc, g, std::max(o.batch, 1), srcs.dmtp.bytes, head_bytes,
                                                         std::min(o.max_context, (int64_t) 262144),
                                                         xolotl::core::dmtp_weights_of(o.dmtp_weights));
    }
    if (planned) {
        // a layer split loads each stage's layers (the dense bytes partition) and the drafter's own copy of the head
        const bool draft_head = multi_gpu && !o.mtp.empty() && o.spec >= 2;
        context.cuda0_post_sessions_bytes =
            mtp_bytes + (multi_gpu ? (draft_head ? head_bytes : 0) : head_bytes) + df_bytes + dm_bytes;
        cuda0_fixed_bytes = pool_bytes + dense_bytes + head_bytes + (draft_head ? head_bytes : 0) + mtp_bytes + df_bytes +
                            dm_bytes +
                            dense_i8.bytes(0, i8_hi, true) +
                            xolotl::core::Verifier::hc8_plan_bytes(
                                [&](const std::string& n) {
                                    return xolotl::core::hc_fp8_loaded() ? n.rfind("blk.", 0) != 0 || std::atoll(n.c_str() + 4) < i8_hi
                                                           : index_names.count(n) > 0;
                                }, g);
        model_bytes = cuda0_fixed_bytes + expert_total_bytes;
    } else {
        xolotl::log::warn("xolotl generate", "the model's size not computed: %s", err.c_str());
    }
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess) {
        // the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        xolotl::core::gpu_mem_info(&free_b, &total_b);
        xolotl::log::error("xolotl generate", "cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    xolotl::core::WeightTable wt;
    if (!wt.load(pack_files, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, true, context.reads)) {
        return fatal_start_error(err);
    }
    // the 2048-wide shape's hyper-connection down and up matrices: the pack's FP8 copies, their only form
    if (xolotl::core::hc_fp8_loaded() && !xolotl::core::hc_fp8_place(wt, 0, i8_hi, nullptr, *context.reads, err))
        return fatal_start_error(err);
    // every tensor's shape and engine form against what the kernels read (skipped rows keep their metadata)
    if (!xolotl::core::check_all(wt, g, err)) {
        return fatal_start_error(o.model + ": " + err);
    }
    xolotl::log::info("xolotl generate", "%llu MiB of weights from %s laid out in %.1f s (%zu tensors "
                         "skipped: served from the source tensors)",
                 (unsigned long long) (pool_bytes >> 20), o.model.c_str(), load_s(), skip.size());
    if (!hc8_names.empty()) {
        // the matrices held only as 8-bit copies are registered from the model file's table
        for (const std::string& n : hc8_names) {
            const xolotl::core::WeightRef* r0 = wt.find(n);
            const void* q = r0 ? xolotl::core::hc8_table_adopt(n, nullptr, (int) r0->ne1, (int) r0->ne0, *context.reads) : nullptr;
            if (q == nullptr || !wt.rebind(n, q)) {
                xolotl::log::error("xolotl generate", "hc8: no 8-bit copy of %s", n.c_str());
                return 1;
            }
        }
        for (const auto& kv : wt.all())   // the injections stay bf16 in the arena, with copies beside them
            if (kv.first.ends_with("_inject.weight") && kv.first.find(".hc_") != std::string::npos && kv.second.data &&
                xolotl::core::hc8_table_adopt(kv.first, (const uint16_t*) kv.second.data, (int) kv.second.ne1,
                                              (int) kv.second.ne0, *context.reads) == nullptr) {
                xolotl::log::error("xolotl generate", "hc8: no 8-bit copy of %s", kv.first.c_str());
                return 1;
            }
        xolotl::log::info("xolotl hc8", "%zu hyper-connection matrices held only as 8-bit copies (%.0f MiB of copies) "
                             "in %.1f s",
                     hc8_names.size(), (double) xolotl::kernels::hc8_bytes() / 1048576.0, load_s());
    }

    xolotl::core::NativeDense native_dense;
    {
        if (!native_dense.load(o.native_shards, wt, err, true, 0, -1, nullptr, 0, context.reads)) {
            xolotl::log::error("xolotl generate", "native dense projections: %s", err.c_str());
            return 1;
        }
        xolotl::log::info("xolotl generate", "%zu native projection matrices, %.2f MiB of weights, in %.1f s",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }

    // the projections' int8 form (meta.dense_i8): per tensor int8 codes [out][in] and FP32 row scales [out], CUDA0's
    // layers' read into one block of VRAM
    if (!dense_i8.empty()) {
        const uint64_t bytes = dense_i8.bytes(0, i8_hi, true);
        void* block = nullptr;
        if (bytes > 0 && cudaMalloc(&block, bytes) != cudaSuccess) {
            xolotl::log::error("xolotl generate", "dense_i8: no room for %.0f MiB of int8 projections", (double) bytes / 1048576.0);
            return 1;
        }
        // the int8-row matrices' shared activation scratch (WeightRef::native_q8_1), as wide as the widest input
        void* i8_q8_1 = nullptr;
        if (cudaMalloc(&i8_q8_1, xolotl::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
            xolotl::log::error("xolotl generate", "dense_i8: no room for the activation scratch");
            return 1;
        }
        int dev = 0;
        cudaGetDevice(&dev);
        if (!dense_i8.place(*context.model_file, wt, (uint8_t*) block, 0, i8_hi, true, dev, i8_q8_1, *context.reads, err)) {
            xolotl::log::error("xolotl generate", "%s", err.c_str());
            return 1;
        }
        xolotl::log::info("xolotl generate", "dense_i8: %.0f MiB of int8 projections", (double) bytes / 1048576.0);
    }

    // The fused hyper-connection read needs the layout where R lags by one pending write; the per-stage measurement
    // needs the unfused layout of R.
    xolotl::core::layer_set_fused_gr(!o.gpu_stages && !o.stage_timing);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (xolotl/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        // one row range of the table per slot that holds an image conversation, after the identity range that every
        // other slot's rows read (a slot's rotary positions are staged as its range's offset + cell, see
        // Verifier::set_slot_rope_offset)
        const int64_t cells = o.max_context + 64;
        const int64_t ranges = 1 + std::min<int64_t>(std::max(o.batch, 1), xolotl::kernels::kMropeSlots);
        mrope_host.resize((size_t) (cells * ranges) * 3);
        for (int64_t c = 0; c < cells * ranges; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) (c % cells);
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            xolotl::core::device_copy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            xolotl::log::error("xolotl generate", "cannot allocate the image position table");
            return 1;
        }
        xolotl::kernels::mrope_table_set(d_mrope);
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!cli::load_control_vectors(o, g, cvec_summary, ce)) {
            xolotl::log::error("xolotl generate", "control vector: %s", ce.c_str());
            return 2;
        }
    }
    // the refusal-direction bank: loaded once here, before any session is carved or graph captured.  The bank rides
    // the control vector's tables (project mode, unit directions, scale 1), so every site the vector applies -
    // the row flows of decode, prefill and the verify recorder - applies the bank too.
    std::string ablate_summary = "0";
    if (!o.ablate_file.empty()) {
        std::string ae;
        if (!cli::load_refusal(o.ablate_file, g, ablate_summary, ae)) {
            xolotl::log::error("xolotl generate", "refusal direction: %s", ae.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        xolotl::log::error("xolotl generate", "--max-context %lld cannot hold %zu prompt + %lld new tokens",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    xolotl::core::SessionState ss;
    void* sbuf = nullptr;   // allocated after the layer-split search, sized to CUDA0's own layer range (the carve)
    // The engine runs its captured graphs and kernels on its own stream, not the legacy default stream: every
    // session call - `session_capture`, `session_replay`, `session_token` and `session_loop` - is handed that stream,
    // because a launch through stream 0 carries a large fixed per-launch cost.
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        xolotl::log::error("xolotl generate", "cannot create the main stream");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    xolotl::core::Doorbell db;
    if (xolotl::core::doorbell_init(g, K, db) == 0) {
        xolotl::log::error("xolotl generate", "doorbell_init failed");
        return 1;
    }
    ss.db = &db;


    context.model_bytes = &model_bytes;
    context.expert_total_bytes = &expert_total_bytes;
    context.cuda0_fixed_bytes = &cuda0_fixed_bytes;
    context.arena = &arena;
    context.wt = &wt;
    context.d_mrope = &d_mrope;
    context.mrope_host = &mrope_host;
    context.cvec_summary = &cvec_summary;
    context.ablate_summary = &ablate_summary;
    context.ss = &ss;
    context.sbuf = &sbuf;
    context.main_stream = &main_stream;
    context.main_cs = &main_cs;
    context.db = &db;
    return vision(context);
}

}
