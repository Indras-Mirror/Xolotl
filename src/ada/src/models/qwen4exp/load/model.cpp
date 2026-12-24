#include "xolotl/core/load_progress.hpp"
#include "xolotl/model/rope_flags.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "models/qwen4exp/meta.hpp"
#include "context.hpp"

namespace xolotl::models::qwen4exp::generate {

int model(Context& context) {
    auto& o = *context.o;
    auto& pack_files = *context.pack_files;
    auto& no_spec = *context.no_spec;
    auto& rope_cfg = *context.rope_cfg;
    auto& err = *context.err;

    xolotl::core::LoadProgress::planning();
    xolotl::core::ModelGeometry g;   // the model file's metadata sets it below
    int64_t K = 10;
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first (precedence: xolotl/model/rope_flags.hpp).
    {
        xolotl::model::RopeKeys keys;   // the model file's rope keys, when it carries any
        {
            // the model file is the authority on its own MoE shape (a pruned variant has fewer experts);
            // everything else in the geometry is unchanged
            try {
                xolotl::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                const std::string refused = geometry_from_meta(model_gguf, g);
                if (!refused.empty()) {
                    xolotl::log::error("xolotl generate", "%s: %s", o.model.c_str(), refused.c_str());
                    return 1;
                }
                select_shape(g);
                g.native_dense = o.native_dense;
                g.hc_bf16 = o.hc_bf16;
                g.bf16_dense = o.bf16_dense;
                K = g.n_expert_used;
                keys = xolotl::model::rope_keys(model_gguf, "qwen4exp");
            } catch (const std::exception& e) {
                xolotl::log::error("xolotl generate", "reading the model's expert shape from %s: %s",
                             o.model.c_str(), e.what());
                return 1;
            }
        }
        if (!xolotl::model::resolve_rope_scaling(o.rope, keys, o.max_context, "xolotl generate", rope_cfg, err)) {
            xolotl::log::error("xolotl generate", "%s: %s", o.model.c_str(), err.c_str());
            return 2;
        }
        xolotl::kernels::rope_scaling_set(rope_cfg);
    }
    xolotl::core::LoadPlan reads;
    std::vector<std::function<bool(std::string&)>> after;
    xolotl::core::Loader loader;
    {   // its copy streams on the cards whose weights are read before their caches are sized (the main card, a layer
        // split's stages), before anything is sized there; a tier card's come with its experts, after its slots are sized
        std::vector<int> devices;
        if (*context.multi_gpu) devices = o.gpus.peers();   // (the cut comes later; every card runs a stage)
        devices.push_back(0);
        std::sort(devices.begin(), devices.end());
        devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
        if (!loader.prepare(devices, err)) return fatal_start_error(err);
    }
    context.reads = &reads;
    context.after = &after;
    context.loader = &loader;
    xolotl::core::NativeEmbed native_embed;
    {
        if ((o.spec < 2 && !no_spec) || (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            xolotl::log::error("xolotl generate", "%s runs its experts in verify windows: it needs --spec T (T >= 2; "
                                 "--serve also takes 0) and --prefill CHUNK", o.model.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.native_shards, g.n_embd, 248320, reads, err)) {
            return fatal_start_error(err);
        }
        xolotl::core::set_native_embed(&native_embed);
        xolotl::log::info("xolotl generate", "%s %s (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s), its first %lld rows in VRAM (%.1f MiB)",
                     o.model.c_str(), g.dense() ? "dense, no experts" : "experts", (double) xolotl::kernels::cpu::expert_layout().max_blob / 1e6,
                     xolotl::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count(),
                     (long long) native_embed.hot_rows(), (double) native_embed.hot_bytes() / 1048576.0);
    }
    // Tensors served from the source tensors are not also loaded into the weight arena.
    std::set<std::string> skip;
    if (!arena_skip(o.native_shards, context.model_file->meta(), pack_files, skip, err)) return fatal_start_error(err);
    std::vector<std::pair<int32_t, int32_t>> profile;
    double peer_hot_share = 0;   // the peer's share of the hot pairs the profile was reordered for (0: none)
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        // --expert-profile-save's file from an earlier run of this model: the start places what that run's adaptive
        // tier learned instead of the model's profile (the same format; another model's file is refused by its shape)
        bool learned = false;
        if (o.serve && !o.expert_profile_save.empty()) {
            uint64_t bytes = 0;
            std::string perr;
            if (xolotl::platform::file_size(o.expert_profile_save, bytes) && bytes > 0) {
                if (xolotl::core::read_expert_profile(xolotl::core::FileRange(o.expert_profile_save), g.n_layers,
                                                      g.n_expert, profile, pslots, perr)) {
                    learned = true;
                    o.expert_profile = o.expert_profile_save;
                } else {
                    xolotl::log::warn("xolotl generate", "%s not used (%s): the engine's profile instead",
                                      o.expert_profile_save.c_str(), perr.c_str());
                    profile.clear();
                }
            }
        }
        if (!learned && !xolotl::core::read_expert_profile(xolotl::core::FileRange(o.expert_profile), g.n_layers,
                                                           g.n_expert, profile, pslots, err)) {
            return fatal_start_error(err);
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the file).
        // `--expert-cache 0` means auto: the profile ranks every pair.
        if (o.expert_cache == 0) o.expert_cache = -1;
        // Multi-GPU: the main card keeps the hottest pairs and one peer takes the pairs after its own.  With gpu-share given
        // on two cards the hottest are interleaved main/peer by the peer's share (peer_hot_share_order), so both cards
        // compute routed experts every layer.
        if (o.peer_device >= 1 && o.peer_devices.size() == 1 && o.gpus.given.size() == 2) {
            size_t at = 0, fill = 0;
            peer_hot_share = o.gpus.given[1];
            const size_t n_moved = peer_hot_share_order(profile, peer_hot_share, at, fill);
            if (at > 0)
                xolotl::log::info("xolotl generate", "peer hot share %.2f (gpu-share): %zu of the first %zu ranked pairs moved "
                                     "behind rank %zu (the peer's)", peer_hot_share, n_moved, at, fill);
        }
        xolotl::log::info("xolotl generate", "profile %s: %zu ranked pairs, built for %lld slots",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only CUDA0's pairs
    // in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    if (!o.expert_profile_save.empty()) profile_loaded = profile;

    context.g = &g;
    context.K = &K;
    context.skip = &skip;
    context.profile = &profile;
    context.peer_hot_share = &peer_hot_share;
    context.profile_loaded = &profile_loaded;
    return layer_plan(context);
}

}
