// The whole start of a Flash-Next engine, in order: its stack frames hold the resources while the server runs.
#include <cuda_runtime.h>

#include "xolotl/models/vram_reserve.hpp"
#include "xolotl/program/flag_rules.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/core/prompt_stage.hpp"
#include "xolotl/core/shipped_profiles.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/system.hpp"
#include "xolotl/platform/vram_backing.hpp"
#include "context.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "xolotl/models/qwen4exp/decode/native_dense.hpp"
#include "dense_i8.hpp"
#include "dense_patch.hpp"
#include "../../../program/generate/run.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "models/qwen4exp/meta.hpp"

namespace xolotl::models::qwen4exp {

int run_engine(Options& o, std::vector<program::GpuCard>& chosen_cards) {
    using namespace xolotl::models::qwen4exp::generate;
    if (o.serve && o.release_vram_commit) xolotl::platform::protect_vram_context();
    Context context;
    std::string& ppl_base = o.ppl_base;
    std::string& ppl_out = o.ppl_out;
    xolotl::core::ModelSources srcs;
    xolotl::core::ModelFile model_file;
    bool dense_pack = false;   // no routed experts: none of the expert tiers, cache, pool or peers exist
    bool a3b_pack = false;     // Qwen4-35B-A3B's shape: its own default VRAM reserve
    {
        std::string merr;
        if (!model_file.open(o.model, merr) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr)) {
            return fatal_start_error("--model: " + merr);
        }
        xolotl::core::model_sources(model_file, srcs);
        // the source tensors (embedding, PLE table, native projections, head) are served through the GGUF view of the file
        o.native_shards = {o.model};
        // a dense model (no qwen4exp.expert_count) has no experts section; the pack's metadata says which it is
        {
            xolotl::core::ModelGeometry gm;
            int64_t n_vocab = 0;   // the vocabulary: the embedding's rows
            try {
                const xolotl::GgufFile pack_meta(o.native_shards.front());
                if (const std::string refused = geometry_from_meta(pack_meta, gm); !refused.empty())
                    return fatal_start_error(o.model + ": " + refused);
                const xolotl::TensorInfo* embd = pack_meta.find("token_embd.weight");
                if (embd != nullptr && embd->shape.size() == 2) n_vocab = (int64_t) embd->shape[1];
            } catch (const std::exception& e) {
                return fatal_start_error(o.model + ": " + e.what());
            }
            dense_pack = gm.dense();
            a3b_pack = shape_of(gm) == kA3bShape;
            // --draft-vocab FILE: read and checked once, whether or not a drafter runs; the drafters read these bytes
            // where they would read the pack's mtp/draft_vocab section
            if (!o.draft_vocab.empty()) {
                std::string verr = n_vocab > 0 ? "" : "the pack has no token_embd.weight to size the vocabulary";
                if (verr.empty() && !xolotl::core::draft_list_read(o.draft_vocab, n_vocab, srcs.mtp_draft_vocab, verr))
                    verr = verr.empty() ? "cannot be read" : verr;
                if (!verr.empty()) return fatal_start_error("--draft-vocab " + o.draft_vocab + ": " + verr);
                xolotl::log::info("xolotl generate", "draft vocabulary: %llu tokens from %s",
                                  (unsigned long long) (srcs.mtp_draft_vocab.size() / 4), o.draft_vocab.c_str());
            }
            if (dense_pack) {   // nothing of the expert machinery exists: its options mean nothing
                o.expert_cache = 0;
                o.no_pool = true;
                o.resident_cpu_experts = false;
                o.mmap_experts = false;
                o.adapt_every = 0;
                o.expert_profile_save.clear();
            }
        }
        // the hyper-connection matrices' copies: the 2048-wide shape's FP8 rows (hc_fp8, their only form), else the
        // 8-bit copies (hc8)
        if (!xolotl::core::hc_fp8_read(model_file, merr)) return fatal_start_error(o.model + ": " + merr);
        const bool hc_fp8 = xolotl::core::hc_fp8_loaded();
        if (srcs.dense.empty() || srcs.dense_index.empty() || (!hc_fp8 && srcs.hc8.empty()) ||
            (!dense_pack && (srcs.experts.empty() || srcs.experts_layout.empty()))) {
            return fatal_start_error(o.model + (dense_pack ? " lacks the dense, dense.index or hc8 section"
                                                           : " lacks the dense, dense.index, experts, experts.layout or hc8 section"));
        }
        if (dense_pack && !srcs.experts.empty())
            return fatal_start_error(o.model + " is a dense model (no expert_count) and has an experts section");
        const bool has_mtp = !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty();
        // the DMTP drafter: the MTP proposes T1 and the pack's dmtp section drafts T2..T7 behind it; it takes precedence
        // over the plain block drafter's auto-pick (the taps are read on the card that runs the whole stack, so no split)
        const bool has_dmtp = !srcs.dmtp.empty();
        // CUDA0 runs the whole stack on one card and beside a peer (the peer holds expert copies only), so the block
        // drafters' taps are read there in both; a layer split puts the stack on several cards
        const bool whole_stack = o.gpus.mode == xolotl::program::GpuMode::One || o.gpus.mode == xolotl::program::GpuMode::Peer;
        const bool dmtp_on = has_dmtp && has_mtp && o.gpus.mode != xolotl::program::GpuMode::Split &&
                             (o.drafter == "dmtp" || (o.drafter.empty() && whole_stack));
        // the pack's plain block drafter (one card, beside a peer, or across a layer split), or the MTP when --drafter mtp asks for it
        const bool block = !dmtp_on && !srcs.dflash2.empty() &&
                           (o.drafter == "dflash2" || o.drafter.empty());
        if (o.drafter == "dflash2" && !block)
            return fatal_start_error(o.model + (srcs.dflash2.empty() ? " has no dflash2 section" : ": --drafter dflash2 is unavailable"));
        if (o.drafter == "dmtp") {
            if (!has_dmtp) return fatal_start_error(o.model + " has no dmtp section");
            if (!has_mtp) return fatal_start_error(o.model + " has no MTP drafter: the dmtp drafter needs it for its first token");
            if (o.gpus.mode == xolotl::program::GpuMode::Split) return fatal_start_error("--drafter dmtp runs without a layer split");
        }
        if (o.drafter == "mtp" && !has_mtp) return fatal_start_error(o.model + " has no MTP drafter");
        if (dmtp_on) {
            o.dmtp = o.model;
            o.mtp = o.model;   // the DMTP round runs the MTP for T1 beside the block
        }
        else if (block) o.dflash2 = o.model;
        else if (has_mtp) o.mtp = o.model;
        // the expert profile: the one --expert-profile names, else the engine's for this model when it has one
        uint64_t prof_bytes = 0;
        if (dense_pack) {
            o.expert_profile.clear();
        } else if (!o.expert_profile.empty()) {
            if (!xolotl::platform::file_size(o.expert_profile, prof_bytes) || prof_bytes == 0) {
                return fatal_start_error("--expert-profile " + o.expert_profile + ": no such file, or it is empty");
            }
        } else {
            const std::string key = cli::profile_key(model_file.meta());
            const std::string miss = xolotl::core::missing_shipped_profile(xolotl::platform::install_root() + "/data/profiles", cli::shipped_profiles(key));
            if (!miss.empty()) return fatal_start_error(miss);
            const std::string prof = xolotl::platform::install_root() + "/data/profiles/" + key + ".prof";
            if (!key.empty() && xolotl::platform::file_size(prof, prof_bytes) && prof_bytes > 0) o.expert_profile = prof;
            else {
                // serving runs every window through the verifier, which reads the VRAM expert tier the profile fills
                if (o.serve)
                    return fatal_start_error("no expert profile for " + (key.empty() ? std::string("this model") : key + " (" + prof + ")") +
                                             ": serving fills the VRAM expert tier from one; pass --expert-profile FILE");
                xolotl::log::info("xolotl generate", "no expert profile for %s", key.empty() ? "this model" : key.c_str());
                if (o.resident_cpu_experts) {
                    xolotl::log::error("xolotl generate", "expert profile not found: %s; ship data/profiles with the engine "
                                       "(or pass --mmap-experts without --resident-experts)",
                                       key.empty() ? "the model names no architecture or layer and expert counts" : prof.c_str());
                    return 2;
                }
            }
        }
        if (!hc_fp8) {   // the 8-bit hyper-connection copies
            std::map<std::string, xolotl::core::Hc8Copy> table;
            if (!xolotl::core::hc8_read(srcs.hc8, table, merr)) {
                return fatal_start_error(o.model + ": " + merr);
            }
            xolotl::core::hc8_set_table(std::move(table));
        }
        // the projections the pack holds as int8 copies (meta.dense_i8) are served from those, never from their
        // GGUF blocks
        std::set<std::string> i8_names;
        if (const xolotl::core::Json* di = model_file.meta().get("dense_i8"))
            if (const xolotl::core::Json* t = di->get("tensors"))
                for (const auto& kv : t->members) i8_names.insert(kv.first);
        // the prompt path's readers follow the forms the pack holds: int8 rows (dense_i8) or native GGUF blocks for the
        // dense projections; FP8 rows (hc_fp8), int8 rows or BF16 matrices for the hyper-connections
        const auto holds = [&](const char* tail) {
            for (const std::string& n : i8_names)
                if (n.ends_with(tail)) return true;
            return false;
        };
        o.native_dense = !holds("attn_output.weight") && !holds("ssm_out.weight");
        o.hc_bf16 = !hc_fp8 && !holds("hc_attn_down.weight");
        // a projection a pack keeps as a BF16 matrix (ISTA's GSQ-RCO quants keep the QSA K and V there): the prompt
        // path reads it through its BF16 product, which needs the FP32 product buffer bound
        const xolotl::core::Json* tensors = model_file.meta().get("tensors");
        if (tensors != nullptr && tensors->is_object()) {
            for (const auto& [name, entry] : tensors->members) {
                const xolotl::core::Json* type = entry.get("type");
                if (type != nullptr && type->is_string() && type->s == "BF16" &&
                    xolotl::core::NativeDense::projection_name(name)) {
                    o.bf16_dense = true;
                    break;
                }
            }
        }
        xolotl::core::NativeDense::set_served_elsewhere(std::move(i8_names));
    }
    const xolotl::core::PackFiles pack_files = xolotl::core::PackFiles::from(srcs);
    const xolotl::core::ExpertFiles expert_files = xolotl::core::ExpertFiles::from(srcs);
    // the int8 projections by layer: each card holds its own layers' (the main load and each split stage place theirs)
    DenseI8 dense_i8;
    DensePatch dense_patch;   // the fine-tunes the environment names, mixed into them as they load
    {
        std::set<std::string> index_names;
        for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
        std::string i8err;
        if (!dense_i8.open(model_file.meta().get("dense_i8"), index_names, i8err)) return fatal_start_error(o.model + ": " + i8err);
        if (!dense_patch.open_env(dense_i8.tensors(), i8err)) return fatal_start_error(i8err);
        if (!dense_patch.empty()) {
            dense_i8.set_patch(&dense_patch);
            xolotl::log::info("xolotl generate", "fine-tunes, mixed in while loading: %s", dense_patch.describe().c_str());
        }
    }
    // ---- two or more cards: what they do together is the user's gpu-mode (one card: nothing to choose, and no other card is
    // touched). Peer: the cards after the main one hold the expert tier and read prompt stages; split: they run the later
    // layers, cut by the shares once the weights' sizes are known (layer_plan).
    const bool split_mode = o.gpus.mode == xolotl::program::GpuMode::Split;
    if (dense_pack && o.gpus.mode != xolotl::program::GpuMode::One)
        return fatal_start_error(o.model + " is a dense model: it runs on one GPU (--gpu-mode peer places experts, and layer split is not built for it yet)");
    // --diag-main-card-bits (the bitwise A/B against one card): a split card divides its kernels' work as the main card
    // (CUDA0) does, so a stage on a smaller card computes its bits. Otherwise every card plans by its own SM count
    if (split_mode && xolotl::core::diagnostics().main_card_bits) xolotl::core::plan_sms_device(0);
    if (o.gpus.mode == xolotl::program::GpuMode::Peer) {
        o.peer_devices = o.gpus.peers();
        o.peer_device = o.peer_devices.front();
    }
    // the prompt-time layer split over the expert tier cards (PromptStage), every card a stage; with slots a read splits
    // only while no slot decodes
    bool split_want = o.serve && o.peer_device >= 1;
    // a stage reads its layers with the prompt kernels of the main card: a PEER_ADA build has an older card's kernels only for
    // the expert tier, so such a peer holds experts and no prompt layers
    for (const int d : o.peer_devices) {
        int major = 0, minor = 0;
        if (split_want && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            !xolotl::core::cuda_cc_is_ours(major, minor)) {
            xolotl::core::log_prompt_split_off("xolotl generate", "CUDA" + std::to_string(d) + " is sm_" +
                                                                      std::to_string(major * 10 + minor) +
                                                                      ", the prompt layers' kernels are " +
                                                                      xolotl::core::cuda_cc_name() + " only");
            split_want = false;
        }
    }
    xolotl::core::PeerExperts::set_min_scratch((size_t) xolotl::kernels::moe_hit_grouped_scratch_bytes(xolotl::kernels::cpu::MAXT * 10, xolotl::kernels::cpu::H, xolotl::kernels::cpu::FF));
    xolotl::core::PeerExperts::set_capacity(64 * 10);   // a wide window's peer entries (64 rows of 10 routed experts)
    xolotl::core::set_peer_portable(o.peer_device >= 1 || split_mode);   // multi-GPU: the Portable flag on mapped host buffers only with a peer device (before any allocation)
    // the prompt chunk size from which every expert streams: a second card keeps its share of the shorter chunks
    xolotl::prefill::Prefill::set_stream_all_min(o.peer_device >= 1 || split_mode ? xolotl::prefill::Prefill::kStreamAllMinPeer
                                                                                  : xolotl::prefill::Prefill::kStreamAllMinDefault);
    xolotl::prefill::Prefill::set_fine_rows(o.vision || xolotl::core::exp_flag("prompt_fine", 0) != 0);
    if (o.serve && o.conversation_cache_disk_mib > 0 && o.conversation_cache_dir.empty()) {
        xolotl::log::error("xolotl", "--conversation-cache-disk-mib needs --conversation-cache-dir");
        return 2;
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        xolotl::log::warn("xolotl serve", "conversation caching is disabled by %s",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    // Layer split (gpu-mode split): the later stages run layers [K_i, K_i+1) on the cards after the main one, cut by the shared
    // driver (LayerSplit, model::SplitHooks) once the weights are sized (layer_plan), which also gives their devices.  KV
    // streaming and images run across a split, also with parking and slots: the in-engine encoder (--vision) lends the
    // main card's cache slots and gives them back before a window reads.  Parking saves every stage
    // (SavedConversation::stage_images).
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    LayerSplit split;
    bool split_same = false;   // both stages on one GPU, sharing everything: the hand-off's bit-exact A/B (--diag-gpu-same)
    if (o.gpus.diag_same && !split_mode) {
        xolotl::log::error("xolotl generate", "--diag-gpu-same needs gpu-mode split (and --diag-gpu-cut L, the layer the second stage starts at)");
        return 2;
    }
    if (split_mode) {
        if (!o.serve) {
            xolotl::log::error("xolotl generate", "gpu-mode split runs Qwen3.8-Flash-Next with --serve");
            return 2;
        }
        if (o.gpus.diag_same) {   // the split's reference: the same cut, the second stage on CUDA0 too, the second card untouched
            if (o.gpus.diag_cut < 2) {
                xolotl::log::error("xolotl generate", "--diag-gpu-same takes its cut from --diag-gpu-cut L, a layer from 2");
                return 2;
            }
            if (o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
                xolotl::log::error("xolotl serve", "conversation parking does not support a layer split on one GPU (--diag-gpu-same); "
                                   "disable parking with --conversation-cache-mib 0");
                return 2;
            }
            split_same = true;
        }
    }
    bool multi_gpu = split_mode && !split_same;
    constexpr int kPairMib0 = serve::kPipeReserveMib;
    {   // the unset value is the model's default spare: Qwen4-35B-A3B's own where a full card fails an allocation (a
        // driver that pages device memory stalls well above the floor, so it keeps qwen4exp's)
        const bool a3b_default = a3b_pack && !xolotl::platform::gpu_memory_pages();
        const xolotl::program::VramReserve reserve = xolotl::program::resolve_vram_reserve(
            o.vram_reserve_given, o.vram_reserve_mib,
            a3b_default ? xolotl::models::kQwen4A3bReserve.mib : xolotl::models::kQwen4expReserve.mib, vram_floor_mib());
        xolotl::program::log_vram_reserve("xolotl generate", reserve);
        o.vram_reserve_mib = reserve.mib;
    }
    if (const auto code = cli::resolve_model_options(o, multi_gpu)) return *code;
    // chain B for batch windows (batch > 1 takes no pair): on by rule, no flag. The first-card reserve is added here
    // and taken back by chain_b_off when the experts would not fit beside it.
    bool pipe_batch_want = multi_gpu && o.gpus.cards.size() == 2 && (!o.mtp.empty() || !o.dflash2.empty()) && o.serve && o.batch > 1 &&
                           o.dmtp.empty() && !o.reproducible && !o.vision &&
                           cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
    if (pipe_batch_want) o.vram_reserve_mib += kPairMib0;
    if (o.serve) xolotl::platform::watch_resident_ram(o.resident_cpu_experts, 0);
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            xolotl::log::error("xolotl generate", "a layer split across GPUs needs a model with an expert profile");
            return 2;
        }
        // A stage's prompt path borrows from that stage's own expert cache: the loan is the tail of the stage's own
        // cache (see `PfPart` in the serve block), and outside the prompt that tail is expert cache, so a large chunk
        // costs a stage nothing permanent.
    }
    if (const auto code = cli::prepare_input_options(o)) return *code;
    xolotl::core::qsa_set_kv_int8(o.kv == "int8");
    xolotl::core::qsa_set_kv_fp4(o.kv == "nvfp4");
    xolotl::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    xolotl::core::qsa_set_kv_k8v5(o.kv == "k8v5");     // K8V5: rotated Q8_0 K + rotated Q5_1 V, 928 B/cell
    if (const auto code = cli::validate_kv_streaming(o)) return *code;
    xolotl::core::qsa_set_kv_resident(o.kv_resident);
    const bool no_spec = cli::normalize_speculation_options(o);
    xolotl::core::layer_set_shared_early(true);
    {
        // the source tensors hold the PLE table (a pack without per-layer embeddings has neither it nor the layer's weights)
        try {
            const xolotl::GgufModel model(o.native_shards);
            if (model.find("per_layer_token_embd.weight") == nullptr && model.find("blk.1.ple_key.weight") != nullptr) {
                xolotl::log::error("xolotl generate", "%s has no per_layer_token_embd.weight", o.model.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            xolotl::log::error("xolotl generate", "%s: %s", o.model.c_str(), e.what());
            return 2;
        }
    }
    xolotl::kernels::RopeScaling rope_cfg;
    if (const auto code = cli::validate_generation_options(o, multi_gpu)) return *code;

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI), so on a CPU without those features it
    // does not fail - it executes an illegal instruction at some unpredictable token.  Refusing at second zero is the
    // whole point of this check.
    // ... and nothing runs on a CPU without AVX2: every CPU expert kernel is AVX2 at least (the AVX-512 ones are
    // chosen above it), and so is ggml-cpu, which the native pack's layout load initializes next.  Refused here, by name, rather than an illegal instruction in the first expert.
    if (!xolotl::kernels::cpu::cpu_kernels_ok()) {
        xolotl::log::error("xolotl generate", "this CPU (%s) does not support %s, which this engine's "
                             "CPU expert kernels need",
                     xolotl::kernels::cpu::cpu_name().c_str(),
                     xolotl::platform::kArm64 ? "NEON with the Armv8.2 dot product" : "AVX2 with FMA and F16C");
        return 2;
    }

    std::string err;
    // Where the experts live.  The model keeps every quantized tensor in its GGUF form, so its experts run in verify
    // windows only (--spec) and its dense projections, head and embedding come from the source tensors.
    {
        xolotl::core::ModelGeometry g0;
        try {
            const xolotl::GgufFile pack_meta(o.native_shards.front());
            const std::string refused = geometry_from_meta(pack_meta, g0);
            if (!refused.empty()) return fatal_start_error(o.model + ": " + refused);
            select_shape(g0);
        } catch (const std::exception& e) {
            return fatal_start_error(o.model + ": " + e.what());
        }
        if (g0.dense()) {   // no experts: an empty layout, and none of the checks and the report below
            xolotl::kernels::cpu::expert_layout_none(g0.n_layers);
            xolotl::log::info("xolotl generate", "dense model: %lld layers, feed-forward width %lld, no experts", (long long) g0.n_layers,
                              (long long) g0.n_ff);
        }
        std::vector<uint8_t> text;
        bool layout_ok = g0.dense() || (xolotl::core::read_range(srcs.experts_layout, text, err) &&
                         xolotl::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g0.n_layers,
                                                                       g0.n_expert, err, g0.n_embd, g0.n_ff));
        if (!layout_ok) {
            return fatal_start_error(err);
        }
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated: an unsupported type would otherwise fail from inside the first verify window or leave
        // the prompt path's fp16 buffer unwritten.
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        auto is_exl3_fam = [](int t) {
            return xolotl::kernels::cpu::exl3_supported(t) || xolotl::kernels::cpu::stq_pair_supported(t);
        };
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            // the EXL3 / STQ-PAIR1 types are covered by exl3_expert_supported only: the other models' checks must not
            // accept them (native_fmt: gate, up and down are all EXL3/STQ or none)
            const bool exl3 = is_exl3_fam(f.gu_type);
            if (!(exl3 ? xolotl::kernels::exl3_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                       : xolotl::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type))) {
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s%s%s/%s (ggml types %d/%d/%d), which "
                                               "this engine has no GPU kernels for: format not supported for decode",
                              (long long) l, xolotl::ggml_type_name((uint32_t) f.gu_type),
                              f.up_type != f.gu_type ? "+" : "",
                              f.up_type != f.gu_type ? xolotl::ggml_type_name((uint32_t) f.up_type) : "",
                              xolotl::ggml_type_name((uint32_t) f.d_type), f.gu_type, f.up_type, f.d_type);
                return fatal_start_error(msg);
            }
            if (lay.has_per_expert(l)) {
                // v8: per-expert mixed rates in qwen4exp require all experts on that layer to be of one family, STQ-PAIR1 or
                // mul1 EXL3 (exl3_expert_grouped_v8_dev), or uniform plain types matching the layer line.
                const bool mul1 = xolotl::kernels::cpu::exl3_supported(lay.gu_type(l, 0));
                for (int64_t e = 0; e < lay.n_expert; ++e) {
                    const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e), ut = lay.up_type(l, e);
                    if (exl3) {
                        const bool ok = mul1 ? xolotl::kernels::exl3_gateless_supported(gt, dt, f.n_embd, f.n_ff)
                                             : xolotl::kernels::cpu::stq_pair_supported(gt) &&
                                                   xolotl::kernels::cpu::stq_pair_supported(dt) &&
                                                   xolotl::kernels::exl3_expert_supported(gt, dt, f.n_embd, f.n_ff);
                        if (!ok || ut != gt) {
                            char msg[224];
                            std::snprintf(msg, sizeof msg,
                                          "layer %lld expert %lld: a per-expert layer takes STQ-PAIR1 rates only or mul1 EXL3 rates only "
                                          "(got %s/%s, up %s)",
                                          (long long) l, (long long) e, xolotl::ggml_type_name((uint32_t) gt),
                                          xolotl::ggml_type_name((uint32_t) dt), xolotl::ggml_type_name((uint32_t) ut));
                            return fatal_start_error(msg);
                        }
                    } else if (gt != f.gu_type || dt != f.d_type || ut != f.up_type ||
                               lay.blob_size(l, e) != lay.blob_bytes(l)) {
                        char msg[224];
                        std::snprintf(msg, sizeof msg,
                                      "layer %lld expert %lld: non-STQ v8 per-expert types or blob sizes must match the layer line",
                                      (long long) l, (long long) e);
                        return fatal_start_error(msg);
                    }
                }
            }
            if ((o.peer_device >= 1 || split_mode) && exl3) {   // peer or split
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: EXL3/STQ experts run on one GPU only "
                                               "(not with peer or split)",
                              (long long) l, xolotl::ggml_type_name((uint32_t) f.gu_type),
                              xolotl::ggml_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
            if (split_mode && f.gu_type == 46) {   // peer mode covers decode; layer split still requires one GPU
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are MXFP8: layer split runs on one GPU only "
                                               "(use --gpu-mode peer instead of split)", (long long) l);
                return fatal_start_error(msg);
            }
            // Q6_K experts run on the fast kernels only (decode-once grouped / device-planned tail, MMQ prefill, CPU
            // dot): a pair or shape outside them is refused rather than routed to a general path.
            if ((f.gu_type == 14 || f.d_type == 14) &&
                (!xolotl::kernels::dec_moe_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type,
                                                      o.peer_device >= 1 || split_mode) ||
                 !xolotl::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) || !xolotl::prefill::mmq::fits(f.d_type, f.n_embd))) {
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: Q6_K experts have fast kernels only "
                                               "for the covered pairs and shapes",
                              (long long) l, xolotl::ggml_type_name((uint32_t) f.gu_type),
                              xolotl::ggml_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
        }
        // one line per run of layers with the same formats: the kernels each decode and prefill path uses
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size();) {
            const auto& f = lay.fmt[(size_t) l];
            int64_t e = l;
            while (e + 1 < (int64_t) lay.fmt.size() && lay.fmt[(size_t) e + 1].gu_type == f.gu_type &&
                   lay.fmt[(size_t) e + 1].up_type == f.up_type && lay.fmt[(size_t) e + 1].d_type == f.d_type)
                ++e;
            // a layer whose up rows have their own type shows both: gate+up/down
            const bool mixed = f.up_type != f.gu_type;
            // MXFP8 at 2048 x 512: the tensor-core tiles on the GPU in every window, the FP8 block-scaled products in
            // the prompt path
            const bool mx8 = f.gu_type == 46 && f.up_type == 46 && f.d_type == 46 && f.n_embd == 2048 && f.n_ff == 512;
            const bool tail = xolotl::kernels::dec_moe_layer_ok(f, o.peer_device >= 1 || split_mode);
            xolotl::log::info("xolotl generate", "experts %s%s%s/%s, layers %lld-%lld: decode %s, prefill %s, CPU tier dot",
                         xolotl::ggml_type_name((uint32_t) f.gu_type), mixed ? "+" : "",
                         mixed ? xolotl::ggml_type_name((uint32_t) f.up_type) : "",
                         xolotl::ggml_type_name((uint32_t) f.d_type), (long long) l, (long long) e,
                         mx8 ? (tail ? "device-planned tail + tensor-core tiles" : "tensor-core tiles")
                             : tail ? "device-planned tail + grouped kernels" : "grouped kernels",
                         mx8 ? "MXFP8 tensor cores"
                             : xolotl::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) && xolotl::prefill::mmq::fits(f.up_type, 2 * f.n_ff) &&
                                       xolotl::prefill::mmq::fits(f.d_type, f.n_embd)
                                   ? "MMQ" : "dequant GEMM");
            l = e + 1;
        }
    }
    // The PCIe share of the missed experts.  The GPU's SMs read that share over the link (the copy kernel), so on a
    // slower link it must shrink or the window waits for it.  The real H2D bandwidth is probed once; at x16 rates
    // the default stays.
    double main_link_gbps = 0;   // the probed host->device bandwidth
    if (o.diag_fixed_experts) {   // a prompt's missed experts over PCIe on the GPU, no CPU rows (the windows: serve/verify)
        o.pcie_frac = 1.0;
        o.prefill_cpu_share = 0.0;
    }
    if (dense_pack) o.pcie_frac = 0.0;   // no experts to share over the link
    if (o.pcie_frac < 0.0) {
        const double base = 0.55;
        std::string how;
        const double bw = link_gbps(o.reproducible, &how);
        main_link_gbps = bw;
        if (bw > 0.0) {
            o.pcie_frac = pcie_frac_for_gbps(bw, base);
            xolotl::log::info("xolotl generate", "PCIe probe: %.1f GB/s host->device (%s) -> pcie_frac %.2f "
                                 "(default %.2f)", bw, how.c_str(), o.pcie_frac, base);
        } else {
            o.pcie_frac = base;
            xolotl::log::warn("xolotl generate", "PCIe probe failed -> pcie_frac default %.2f", base);
        }
    }
    // a server on one card: the adaptive round's swaps follow the probed link (their copies share it with the windows)
    if (o.serve && !o.adapt_swaps_given && !(o.peer_device >= 1 || split_mode) && main_link_gbps > 0.0) {
        const int swaps = adapt_swaps_for_gbps(main_link_gbps, o.adapt_swaps, 8);
        if (swaps != o.adapt_swaps)
            xolotl::log::info("xolotl generate", "adaptive tier: at most %d swaps a round (%.1f GB/s link)", swaps, main_link_gbps);
        o.adapt_swaps = swaps;
    }
    // one card: the chunk size from which every expert streams follows the probed link (a second card keeps its own)
    if (!(o.peer_device >= 1 || split_mode) && main_link_gbps > 0.0) {
        const int64_t sam = stream_all_min_for_gbps(main_link_gbps, xolotl::prefill::Prefill::kStreamAllMinDefault,
                                                    xolotl::prefill::Prefill::kStreamAllMinCap);
        xolotl::prefill::Prefill::set_stream_all_min(sam);
        if (sam != xolotl::prefill::Prefill::kStreamAllMinDefault)
            xolotl::log::info("xolotl generate", "prompt chunks stream every expert from %lld tokens on (%.1f GB/s link)",
                              (long long) sam, main_link_gbps);
    }
    if (!dense_pack && xolotl::platform::kX86 && !xolotl::kernels::cpu::cpu_avx512_ok())
        xolotl::log::warn("xolotl generate", "this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)",
                     !xolotl::kernels::cpu::cpu_avx2_ok() ? "ggml-cpu vec_dot (no AVX2)" : "AVX-2");

    context.o = &o;
    context.ppl_base = &ppl_base;
    context.ppl_out = &ppl_out;
    context.chosen_cards = &chosen_cards;
    context.srcs = &srcs;
    context.model_file = &model_file;
    context.pack_files = &pack_files;
    context.expert_files = &expert_files;
    context.split_want = &split_want;
    context.split_at = &split_at;
    context.split_devs = &split_devs;
    context.split_same = &split_same;
    context.split = &split;
    context.dense_i8 = &dense_i8;
    context.dense_patch = &dense_patch;
    context.multi_gpu = &multi_gpu;
    context.pipe_batch_want = &pipe_batch_want;
    context.kPairMib0 = &kPairMib0;
    context.no_spec = &no_spec;
    context.rope_cfg = &rope_cfg;
    context.err = &err;
    context.main_link_gbps = &main_link_gbps;
    return xolotl::models::qwen4exp::generate::model(context);
}

}  // namespace xolotl::models::qwen4exp
