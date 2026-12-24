#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "conversation_checked.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace xolotl::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = xolotl::core::device_copy(dst, src, bytes, cudaMemcpyDefault);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve: `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = xolotl::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.state_a.size(), c.state_b.size(), c.state_c.size(), c.state_d.size(), c.state_e.size()})
        if (!add(total, n)) return false;
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {(uint64_t) xolotl::kernels::NG_HIST, (uint64_t) xolotl::kernels::ple_hc_dim(), sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (xolotl::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c.state_a.size() != z.gdn || c.state_b.size() != (ss.ple_hist ? z.ple : 0) ||
        c.state_c.size() != layers * z.tail || c.state_d.size() != layers * z.dead ||
        c.state_e.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

namespace {
// The running state's five parts, each a packed list of this session's device regions.
std::array<std::vector<DeviceRegion>, 5> state_regions(const SessionState& ss, const ConversationStateSizes& z) {
    std::array<std::vector<DeviceRegion>, 5> v;
    v[0] = {{ss.gdn_state, z.gdn}};
    v[1] = {{ss.ple_hist, ss.ple_hist ? z.ple : 0}};
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        v[2].push_back({st.idx_tail, z.tail});
        v[3].push_back({st.idx_dead, z.dead});
        v[4].push_back({st.idx_block_pos, z.block_pos});
    }
    return v;
}

// The same as the checkpoint's five byte parts.
template <class P, class C>
std::vector<Segment<P>> state_segments(C& c, const SessionState& ss, const ConversationStateSizes& z) {
    auto regions = state_regions(ss, z);
    P* const host[5] = {c.state_a.data(), c.state_b.data(), c.state_c.data(), c.state_d.data(), c.state_e.data()};
    std::vector<Segment<P>> v(5);
    for (size_t k = 0; k < v.size(); ++k) v[k] = {host[k], std::move(regions[k])};
    return v;
}

// packed device regions as a reader: copied out on the caller's thread
ConversationBytes region_bytes(std::vector<DeviceRegion> regions) {
    ConversationBytes b;
    for (const DeviceRegion& r : regions) b.size += r.bytes;
    b.read = [regions = std::move(regions)](uint64_t o, uint8_t* d, uint64_t c) {
        for (const DeviceRegion& r : regions) {
            if (c == 0) break;
            if (o >= r.bytes) { o -= r.bytes; continue; }
            const uint64_t n = std::min<uint64_t>(c, r.bytes - o);
            const uint8_t* from = static_cast<const uint8_t*>(r.dev) + o;
            if (cudaMemcpy(d, from, n, cudaMemcpyDefault) != cudaSuccess) return false;
            d += n;
            c -= n;
            o = 0;
        }
        return c == 0;
    };
    return b;
}

void size_parts(ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z) {
    const size_t layers = owned_qsa(ss);
    c.state_a.resize(z.gdn); c.state_b.resize(ss.ple_hist ? z.ple : 0);
    c.state_c.resize(layers * z.tail); c.state_d.resize(layers * z.dead); c.state_e.resize(layers * z.block_pos);
}
} // namespace

namespace {
// a checkpoint's bytes: the session's GDN rows (z.gdn), its PLE history when it holds one, each owned QSA layer's indexer parts
size_t checkpoint_parts_bytes(const ConversationStateSizes& z, bool ple, size_t qsa_layers) {
    return z.gdn + (ple ? z.ple : 0) + qsa_layers * (z.tail + z.dead + z.block_pos);
}
}  // namespace

size_t conversation_checkpoint_bytes(const SessionState& ss, const ModelGeometry& g) {
    ConversationStateSizes z;
    std::string error;
    if (!conversation_session_sizes(g, ss, z, error)) return 0;
    return checkpoint_parts_bytes(z, ss.ple_hist != nullptr, owned_qsa(ss));
}

size_t conversation_checkpoint_bytes(const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    ConversationStateSizes z;
    std::string error;
    if (!conversation_state_sizes(g, z, error)) return 0;
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    // session_init's carve: the range's QSA ordinals (at least one, which owns the RoPE table) and its GDN rows
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1), q_n = layer_hi / I - layer_lo / I;
    const int64_t qsa = std::max<int64_t>(q_n, g.n_qsa_layers() > 0 ? 1 : 0), gdn = std::max<int64_t>((layer_hi - layer_lo) - q_n, 0);
    const int64_t n_gdn = g.n_gdn_layers();
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) gdn : 0;
    return checkpoint_parts_bytes(z, true, (size_t) qsa);
}

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    size_parts(c, ss, z);
    return checkpoint_copy_out(state_segments<uint8_t>(c, ss, z), nullptr, error);
}

bool conversation_checkpoint_save_deferred(CheckpointDeferral& deferral, ConversationCheckpoint& c,
                                           const SessionState& ss, const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    size_parts(c, ss, z);
    return deferral.save(state_segments<uint8_t>(c, ss, z), nullptr, c.state_a.data(), error);
}

bool conversation_checkpoint_save_layers(ConversationCheckpoint& c, const SessionState& part, const ModelGeometry& g,
                                         int64_t layer_lo, int64_t layer_hi, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t g0 = layer_lo - layer_lo / I, g1 = layer_hi - layer_hi / I;   // the range's GDN ordinals
    const int64_t q0 = layer_lo / I, q1 = layer_hi / I;                         // and its QSA ones
    const size_t n_qsa = (size_t) g.n_qsa_layers();
    if (layer_lo < 0 || layer_hi > g.n_layers || layer_lo >= layer_hi || c.state_a.size() != z.gdn ||
        c.state_c.size() != n_qsa * z.tail || c.state_d.size() != n_qsa * z.dead || c.state_e.size() != n_qsa * z.block_pos ||
        g0 < part.gdn_ord0 || g1 > part.gdn_ord0 + part.gdn_alloc || q0 < part.qsa_ord0 ||
        q1 > part.qsa_ord0 + part.qsa_alloc || (q1 > q0 && !part.qsa_states))
        return fail(error, "a layer range's running state outside the checkpoint or the session");
    const size_t row = g.n_gdn_layers() > 0 ? z.gdn / (size_t) g.n_gdn_layers() : 0;
    if (g1 > g0 && !copy(c.state_a.data() + (size_t) g0 * row,
                         reinterpret_cast<const uint8_t*>(part.gdn_state) + (size_t) (g0 - part.gdn_ord0) * row,
                         (size_t) (g1 - g0) * row, error))
        return false;
    for (int64_t q = q0; q < q1; ++q) {
        const QsaState& st = part.qsa_states[q];
        if (!copy(c.state_c.data() + (size_t) q * z.tail, st.idx_tail, z.tail, error) ||
            !copy(c.state_d.data() + (size_t) q * z.dead, st.idx_dead, z.dead, error) ||
            !copy(c.state_e.data() + (size_t) q * z.block_pos, st.idx_block_pos, z.block_pos, error))
            return false;
    }
    return true;
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (!checkpoint_copy_in(state_segments<const uint8_t>(c, ss, z), nullptr, error)) return false;
    if (!c.ids.empty()) {   // the indexer's spare pooled row is a copy of the partial block's dead keys
        const size_t row = c.ids.size() / xolotl::kernels::qsa_real_shapes().idx_block;
        for (size_t j = 0; j < owned_qsa(ss); ++j) {
            const auto& st = owned(ss, j);
            if (!z.dead) continue;
            if (const auto status = cudaMemcpyAsync(st.idx_pooled + row * st.idx_pooled_stride, st.idx_dead, z.dead,
                                                    cudaMemcpyDeviceToDevice, nullptr); status != cudaSuccess) {
                error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
                return false;
            }
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    return sync(error);
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = view.checkpoints;
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes)) return false;
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes)) return false;
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_source(ConversationSource& out, const ConversationView& view, const SessionState& ss,
                                  const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error) || !sync(error)) return false;
    ConversationSource s;
    s.geometry = geometry_key(g);
    s.layer_lo = ss.layer_lo;
    s.layer_hi = ss.layer_hi;
    s.cvec = view.cvec;
    s.ids = &view.ids;
    s.imgs = &view.images;
    for (const auto& c : view.checkpoints) s.checkpoints.push_back(&c);
    auto regions = state_regions(ss, z);
    for (size_t k = 0; k < s.live.size(); ++k) s.live[k] = region_bytes(std::move(regions[k]));
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    s.kv.resize(layers + (draft ? 1 : 0));
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(s.kv[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_source(s.kv.back(), *draft, g, upto, false, error)) return false;
    out = std::move(s);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error,
                                    const ConversationKvRead* kv) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    if (kv && kv->layers() != image.kv.size()) return fail(error, "invalid K/V layer count in the files");
    auto layer_ok = [&](size_t j, const QsaState& st, bool index) {
        if (!kv) return conversation_kv_validate(image.kv[j], st, g, upto, index, error);
        std::array<uint64_t, 5> payload{};
        for (int b = 0; b < 5; ++b) payload[(size_t) b] = kv->bytes(j, b);
        return conversation_kv_validate(image.kv[j], payload, st, g, upto, index, error);
    };
    for (size_t j = 0; j < layers; ++j)
        if (!layer_ok(j, owned(ss, j), true)) return false;
    return !draft || layer_ok(image.kv.size() - 1, *draft, false);
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error,
                                                   ConversationKvRead* kv) {
    if (!conversation_snapshot_validate(image, ss, g, draft, error, kv)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    if (kv) {
        std::vector<ConversationKvTarget> targets;
        for (size_t j = 0; j < owned_qsa(ss); ++j) targets.push_back({&owned(ss, j), true});
        if (draft) targets.push_back({draft, false});
        if (!conversation_kv_restore(*kv, targets, g, upto, error) ||
            !conversation_checkpoint_restore(image.live, ss, g, error))
            return ConversationRestore::transfer_failed;
        return ConversationRestore::restored;
    }
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
            return ConversationRestore::transfer_failed;
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
} // namespace xolotl::core
