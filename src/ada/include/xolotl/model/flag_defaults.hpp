// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.
#pragma once

#include <cstdint>

/// The default of each engine flag that states one, under the flag's name: what an option struct starts from.
namespace xolotl::model::flag_default {
inline constexpr const char* ple_io = "direct";
inline constexpr int64_t ple_row_cache = 1048576;
inline constexpr int ple_inflight = 256;
inline constexpr double ple_delay_us = 0.0;
inline constexpr int64_t kv_resident = 0;
inline constexpr int64_t mtp_window = 32768;
inline constexpr int64_t prompt_cache_root = 2048;
inline constexpr int stall_seconds = 60;
inline constexpr int64_t max_new = 16;
inline constexpr int64_t max_context = 8192;
inline constexpr double rope_scale = 0.0;
inline constexpr double rope_freq_base = 0.0;
inline constexpr double rope_freq_scale = 0.0;
inline constexpr double yarn_orig_ctx = 0.0;
inline constexpr double yarn_ext_factor = -1.0;
inline constexpr double yarn_attn_factor = 1.0;
inline constexpr double yarn_beta_fast = 32.0;
inline constexpr double yarn_beta_slow = 1.0;
inline constexpr int seed = 0;
inline constexpr int top_k = 20;
inline constexpr double top_p = 0.95;
inline constexpr double temperature = 1.0;
inline constexpr int prompt_cache = 6;
inline constexpr int64_t checkpoint_pool_mib = 4096;
inline constexpr int64_t conversation_cache_mib = 0;
inline constexpr int64_t conversation_cache_prefault_mib = 0;
inline constexpr int conversation_cache_slots = 4;
inline constexpr int64_t conversation_cache_min_free_mib = 2560;
inline constexpr int64_t ram_reserve_mib = 2048;
inline constexpr int conversation_cache_min_tokens = 0;
inline constexpr int conversation_idle_seconds = 0;
inline constexpr int conversation_cache_disk_min_tokens = -1;
inline constexpr int64_t conversation_cache_disk_mib = 0;
inline constexpr int64_t conversation_cache_disk_queue_mib = 4096;
inline constexpr int64_t vram_segment_mib = 512;
inline constexpr int max_running = 0;
inline constexpr int64_t prompt_cache_every = 16384;
inline constexpr int64_t turn_token = -1;
inline constexpr int64_t tail_role_token = -1;
inline constexpr int64_t short_read = 64;
inline constexpr int suffix_draft = 3;
inline constexpr int spec = 0;
inline constexpr int draft_experts = 32;
inline constexpr int mtp_max_t = 0;
inline constexpr int live_gpu = -1;
inline constexpr int64_t live_context = 32768;
inline constexpr double expert_profile_save_every = 10.0;
inline constexpr int expert_cache = 0;
inline constexpr int vram_reserve_mib = 0;
inline constexpr int peer_reserve_mib = 600;
inline constexpr int adapt_every = 4;
inline constexpr double adapt_decay = 0.7;
inline constexpr double prefill_cpu_share = 0.6;
inline constexpr int adapt_swaps = 96;
inline constexpr int peer_adapt_swaps = -1;
inline constexpr int pool_workers = 0;
inline constexpr int diag_drafter_gpu = -1;
inline constexpr int diag_gpu_cut = 0;
inline constexpr int diag_rows = 0;
inline constexpr int diag_tier_ram = -1;
inline constexpr int diag_tier_vram = -1;
inline constexpr int64_t image_pad_id = -1;
inline constexpr int64_t prefill_until = 0;
inline constexpr int spec_corrupt = 0;
}  // namespace xolotl::model::flag_default
