#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "helpers.hpp"

namespace xolotl::models::qwen4exp::generate {

// A byte count in GiB with one decimal, rounded down (a safe limit must not round up past itself).
std::string gib_text(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", std::floor((double) bytes / 1073741824.0 * 10.0) / 10.0);
    return buf;
}

// A start-ending failure: one `xolotl error:` line, which the server shows as the reason.  Returns the exit code.
int fatal_start_error(const std::string& text) {
    xolotl::log::error("xolotl", "%s", text.c_str());
    return 1;
}
void checkpoint_parts(const xolotl::core::ModelGeometry& g, const xolotl::core::SessionState& ss,
                      const std::vector<std::unique_ptr<GpuStage>>& stages, uint64_t& bytes, std::vector<uint64_t>& parts) {
    bytes = 0;
    parts.clear();
    auto add = [&](const xolotl::core::SessionState& u) {
        bytes += xolotl::core::conversation_checkpoint_bytes(u, g);
        xolotl::core::ConversationStateSizes z;
        std::string ze;
        const bool known = xolotl::core::conversation_session_sizes(g, u, z, ze);
        parts.push_back(known && z.gdn >= xolotl::core::CheckpointBytes::allocator_type::kMinBytes ? (uint64_t) z.gdn : 0);
    };
    add(ss);
    for (const auto& st : stages) add(st->ss);
}

bool arena_skip(const std::vector<std::string>& shards, const xolotl::core::Json& meta, const xolotl::core::PackFiles& pack,
                std::set<std::string>& skip, std::string& err) {
    if (!xolotl::core::NativeDense::served_names(shards, true, skip, err)) return false;
    // the projections the pack holds as int8 copies are served from those (meta.dense_i8; an int8-only pack has no GGUF
    // blocks for them)
    if (const xolotl::core::Json* di = meta.get("dense_i8"))
        if (const xolotl::core::Json* t = di->get("tensors"))
            for (const auto& kv : t->members)
                if (xolotl::core::NativeDense::projection_name(kv.first)) skip.insert(kv.first);
    skip.insert("output.weight");
    // a PLE key the dense index holds in BF16 stays in the arena
    if (!xolotl::core::NativeDense::keep_unquantized_ple_key(pack, skip, err)) return false;
    skip.insert("token_embd.weight");
    return true;
}

// " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

/// Calls `f` with the tensor name of every row of a pack index (the first field of each non-comment line).
bool for_each_index_name(const xolotl::core::FileRange& index, const std::function<void(const std::string&)>& f) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!xolotl::core::read_range(index, raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        char name[256];
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%255s", name) != 1) continue;
        f(name);
    }
    return true;
}


int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = (int) i;
    return best;
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share for a x16 link) from 20 GB/s
// up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about what the
// x16 share costs.  Continuous, so a reading near either edge does not move the share by a large part of its range.
double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// The most experts one adaptive round swaps into the VRAM tier, for a link measured at `gbps`.  A round's copies run
// over the link beside the next decode window and share it with the window's own host traffic, so their bytes must
// stay a small part of what the link moves in a window: `base` from 50 GB/s up, below that in proportion to the
// bandwidth, at least `floor`.
int adapt_swaps_for_gbps(double gbps, int base, int floor) {
    if (gbps <= 0.0 || gbps >= 50.0) return base;
    return std::max(floor, (int) std::lround((double) base * gbps / 50.0));
}

// The chunk size from which one card streams every expert, for a link measured at `gbps`.  Streaming them all costs
// one pass of the non-resident experts over the link and leaves the CPU pool idle; a routed chunk moves only the
// share the pool does not take, and the pool's time grows with the chunk.  The crossover therefore moves up as the
// link slows: `base` from 50 GB/s up, below that in inverse proportion to the bandwidth, in steps of 1024 tokens,
// at most `cap`.
int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap) {
    if (gbps <= 0.0 || gbps >= 50.0) return base;
    const int64_t t = (int64_t) std::ceil((double) base * 50.0 / gbps / 1024.0) * 1024;
    return std::clamp<int64_t>(t, base, cap);
}

// The current card's host-to-device rate the plans use: the startup probe's best burst, or under --reproducible the
// link the driver reports (generation and width, never timed) times what a copy reaches of it, so every start plans the
// same.  `how` (when given) says which, for the log; 0 when neither can say.
double link_gbps(bool reproducible, std::string* how) {
    if (!reproducible) {
        if (how == nullptr) return xolotl::core::probe_h2d_gbps();
        std::string bursts;
        const double gbps = xolotl::core::probe_h2d_gbps(&bursts);
        *how = "best of " + bursts;
        return gbps;
    }
    constexpr double kCopyShare = 0.9;   // what a host-to-device copy reaches of the link's line rate
    if (how != nullptr) *how = "the driver's link rate x 0.9, not probed";
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return xolotl::core::device_rates(dev).link_bytes * kCopyShare / 1e9;
}


}  // namespace
