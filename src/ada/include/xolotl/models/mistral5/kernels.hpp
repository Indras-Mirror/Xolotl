// include/xolotl/models/mistral5/kernels.hpp - the Mistral 5 kernels: the wide residual (three fp32 streams, each block
// reading a sigmoid-weighted sum of them and writing its update back with a retention), the gated DeltaProduct mixer
// (causal convolution, three Householder steps a token over an fp32 state, the gated group norm), the sparse MQA (cache
// rows, the FP8 indexer, its top-k, the attention over the chosen keys) and the glue between the products.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them: the kernels that
// run a window's rows and a prompt chunk's rows are the same, and each row reduces in its own fixed order. `stream` may be
// null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xolotl::models::mistral5 {

constexpr int kRows = 16;            ///< rows of a decode window
constexpr int kBatchCap = 128;       ///< rows of a batch window (every running slot's window side by side) at most
constexpr int kStreams = 3;          ///< residual streams
constexpr int kSdsaHeadDim = 256;    ///< the sparse attention's head width (keys and values)
constexpr int kSdsaMaxHeads = 16;    ///< its query heads
constexpr int kIdxDim = 128;         ///< the indexer's head width
constexpr int kIdxMaxHeads = 8;      ///< its heads at most
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width
constexpr int kGdpMaxN = 4;          ///< its Householder steps a token at most

// ---- the wide residual ------------------------------------------------------------------------------------------------

/// streams[r][s] = bf16 table[tokens[r]] widened, for every stream s (the table may be mapped host memory).
void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream);
/// out[r] = bf16 table[tokens[r]] widened.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);
/// streams[r][s] = x[r] for every stream s.
void replicate_streams(const float* x, int rows, int width, float* streams, void* stream);
/// A read of the streams through a norm: out[r] = rms(sum_s sigmoid(logit[s]) streams[r][s]) * norm, and with `out_q`
/// its q8_1 codes (the bits of xolotl::kernels::native_quantize_q8_1 of out).
struct StreamRead {
    const float* logit = nullptr;
    const float* norm = nullptr;
    float* out = nullptr;
    void* out_q = nullptr;
};
/// A sublayer's write, then up to two reads: with `write`, streams[r][s] = streams[r][s] (1 - max_forget
/// sigmoid(-retain[s])) + 2 sigmoid(write[s]) (update[r] + update2[r]) (update2 may be null); then reads[0..n_reads)
/// of the streams as written. Rows of up to 4,096 values, a multiple of 32.
void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// y = relu(cap tanh(x / cap))^2 over n values (the squared ReLU of the dense MLP and the shared expert).
void relu2(const float* x, float* y, int64_t n, float cap, void* stream);
/// relu2 and the q8_1 codes of y in `yq` (the bits of xolotl::kernels::native_quantize_q8_1 of y); n a multiple of 32.
void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream);
/// out[r] = rms(sum_j w[r][j] e[r * k + j]) * norm (j in slot order): the routed experts' latent sum through its norm.
void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream);
/// y = a + b over n values.
void add(const float* a, const float* b, float* y, int64_t n, void* stream);
/// lo[i] = bf16(x[i] - hi[i]) in place over hi[i] = bf16(x[i]): x's BF16 split hi + lo (about 16 significant bits), for
/// products of FP32 rows on the BF16 tensor cores at near-FP32 precision.
void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream);
/// out[i] = ids[i] when part_of[ids[i]] == part, else -1 (a negative id stays -1): the choices one part of a layer's experts
/// takes.
void choices_of_part(const int32_t* ids, int64_t n, const int32_t* part_of, int part, int32_t* out, void* stream);
/// out[at[i]] = x[i] for n rows of `width` values.
void scatter_rows(const float* x, const int32_t* at, int n, int width, float* out, void* stream);
/// out[r] = [rms(e[r]) * we | rms(h[r]) * wh]: the MTP block's input before its projection (e, h of `width` values).
void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream);

// ---- the experts off the card: a decode window's hand-off to the host through mapped memory

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};
constexpr int kMoePairs = kRows * 16;   ///< a session window's (row, slot) pairs at most (a batch window's: rows x 16)
constexpr int kPeerRows = 64;                ///< rows of a window the card-to-card exchange takes (wider windows use the host)
constexpr int kPeerPairs = kPeerRows * 16;   ///< its (row, slot) pairs at most
// ---- the peer card's experts without the host: flags and rows go card to card
//
// A layer's choices and latent rows are stored into the peer card's memory by a kernel on this card, which then raises the
// peer's flag for the layer; the peer's chain for the window (queued ahead, a spin on that flag first) computes the
// experts it holds and stores their rows into this card's `rows` and raises this card's `done` flag; the merge waits for
// that flag. Both flags count the layer's windows (`sent` is this card's count), so neither side needs the other's epoch.
// Every wait gives up after kPeerWaitNs and sets `lost` (mapped host memory), which releases every other wait.
constexpr int kPeerFlagStride = 16;                   ///< u64 words between two layers' flags
constexpr unsigned long long kPeerWaitNs = 10000000000ull;
/// One layer's wires as the main card's kernels see them.
struct PeerLink {
    unsigned long long* go = nullptr;           ///< the peer's flag for the layer
    int32_t* ids = nullptr;                     ///< the peer's [kPeerPairs] choices
    float* lat = nullptr;                       ///< the peer's [kPeerRows][width] latent rows
    unsigned long long* sent = nullptr;         ///< this card's count of the layer's sends
    unsigned* arrive = nullptr;                 ///< this card's block counter of the send
    const unsigned long long* done = nullptr;   ///< this card's flag, raised by the peer to the send count
    const float* rows = nullptr;                ///< this card's [kPeerPairs][width], the peer's rows by pair
    const uint8_t* has = nullptr;               ///< this card's [n_expert]: non-zero where the peer computes the expert
    volatile int32_t* lost = nullptr;           ///< mapped: non-zero once a wait gave up
};
/// One layer's wires as the peer card's kernels see them.
struct PeerChain {
    const unsigned long long* go = nullptr;     ///< this card's flag for the layer
    unsigned long long* last = nullptr;         ///< the go value the last window took
    unsigned long long* done = nullptr;         ///< the main card's flag
    volatile int32_t* lost = nullptr;
    int layer = 0;
    int live = 0;                               ///< 0: no waits and no stores (a warm-up launch loads the kernels)
    const unsigned* behind = nullptr;           ///< a word of the main card read before the flag goes up: it pushes the rows ahead of it
};
/// Main card: stores ids [rows * k] and x [rows][width] into the peer and raises its flag for the layer.
void peer_send(const PeerLink& link, const int32_t* ids, const float* x, int rows, int k, int width, void* stream);
/// Main card: waits for the peer's flag of the layer's last send (the last layer's, once the window is done). With `warm`,
/// more blocks pull `warm_bytes` from it into L2 while the flag is awaited (the next weights to read).
void peer_wait(const PeerLink& link, void* stream, const void* warm = nullptr, size_t warm_bytes = 0);
/// Peer card: waits for the layer's next go and takes it.
void peer_take(const PeerChain& c, void* stream);
/// Peer card: `bytes` of `out` (the grouped kernels' rows by pair) to `rows` on the main card (device `to`) through the copy
/// engines (a kernel storing across the link is several times slower), then the main card's flag. `from`: this card.
void peer_return(const PeerChain& c, const float* out, float* rows, size_t bytes, int to, int from, void* stream);
/// Peer card: the rows of `out` a plan computed (moe_plan's start, n_groups and dst) stored into `rows` on the main card, those alone:
/// over a narrow link (core::SharedVram) the other pairs' rows would take most of the time. `peer_done` then raises the flag.
void peer_rows(const PeerChain& c, const float* out, const int32_t* start, const int32_t* n_groups, const int32_t* dst, int pairs,
               float* rows, int width, void* stream);
void peer_done(const PeerChain& c, void* stream);

/// `rows` at most kBatchCap, rows * k at most 16 * kBatchCap. When a pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to ids_m and the
/// experts' inputs x[r] of the rows with such a pair to x_m (width floats each, mapped), then the ticket and the ring.
/// `peer_only`: the ring asks for the second card's pairs alone (a drafter's layer, whose table marks only those).
/// With `peer_has` ([n_expert], non-zero: the peer card computes the expert, see PeerLink; not with `peer_only`) the pairs of
/// those experts are neither rung nor published (their ids_m entries are -1): the host only sees the pairs the CPU computes.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only = false,
              const uint8_t* peer_has = nullptr);
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; with
/// `link` (link.has non-null) a pair the peer card computes takes its row from link.rows instead (the peer's flag has been
/// waited for by peer_wait, which the caller launches first). With
/// `warm`, while some pair waits on the host, more blocks pull `warm_bytes` from `warm` into L2 (the next weights to read).
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm = nullptr,
               size_t warm_bytes = 0, const PeerLink& link = PeerLink{});

// ---- the gated DeltaProduct ---------------------------------------------------------------------------------------------

/// The shapes of one DeltaProduct layer.
struct GdpShape {
    int heads = 24, n = 3;    ///< heads, Householder steps a token
    int conv = 4;             ///< the causal convolution's taps
    int q_cols() const { return heads * kGdpK; }
    int k_cols() const { return heads * n * kGdpK; }
    int v_cols() const { return heads * n * kGdpV; }
    int conv_cols() const { return q_cols() + k_cols() + v_cols(); }
    int out_cols() const { return heads * kGdpV; }
    int rec_n() const { return 16; }   ///< floats of a head's prompt record of a row: its decay, betas and inner products (gdp_gram), at most 15
};
/// The causal depthwise convolution of the projection's first conv_cols() columns (row r at proj + r * ld) and SiLU,
/// into out [rows][conv_cols]: each channel over its last `conv` inputs, the ones before the call from `state`
/// ([conv - 1][conv_cols], oldest first, left as it is). w is [conv_cols][conv]. With `in_copy`, the rows' inputs are
/// also copied there ([rows][conv_cols]).
void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream);
/// The convolution states of `layers` layers (`in_stride` floats apart in `in`, conv_cols() rows of `ld` floats; the states
/// one after another) moved on by `rows` inputs.
void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream);
/// The rows' scan inputs made ready in place: in `conv` (gdp_conv's output) each head's q and each step's k L2-normed (a
/// 1e-6 floor under the squared norm); in `ab` (rows `ld_ab` apart) the decay input of head h to its decay
/// exp(-exp(a_log[h]) softplus(ab[r][h] + dt_bias[h])) and the
/// step inputs ab[r][heads + h * n + j] to their betas sigmoid(.). Run once a row, before any scan of it.
void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream);
/// gdp_conv (with `in_copy`) and gdp_prep of the rows in one launch, the same bits.
void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream);
/// The recurrence over the call's rows in order from `state` (fp32 [heads][kGdpV][kGdpK]), the state after the last row
/// into `state_out` (it may be `state`): each row decays the state by its decay, then for each step j moves it toward v_j
/// along k_j by beta_j; the row's output is state . q / sqrt(kGdpK) into out [rows][heads][kGdpV] (null: none). conv and
/// ab as gdp_prep leaves them.
void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream);
/// A prompt slice's records for gdp_scan_prompt: per row and head the decay, the betas, the inner products k_i . k_j (i < j,
/// pair order (0,1), (0,2) .. (n-2,n-1)) and k_j . q of the rows gdp_prep left in `conv`, in 16 floats at
/// ab + r * ld_ab + heads * (1 + n) + h * rec_n (ld_ab at least heads * (1 + n + rec_n), a multiple of 4).
void gdp_gram(const float* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream);
/// gdp_scan of a prompt slice from the inner products gdp_gram wrote: the same recurrence, each row's dots with the state
/// reduced together in one pass and the steps' coupling from the inner products, so a row costs one reduction chain rather
/// than one a step (the sums associate differently from gdp_scan's).
void gdp_scan_prompt(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream);
/// A batch window's segment: its rows (row0 .. row0 + rows of the window) and its session's DeltaProduct buffers (layer 0's;
/// GdpOff adds a layer's offset, the same for every session).
struct GdpSeg {
    const float* conv_state = nullptr;   // the convolution histories
    float *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;   // the window's records
    const float* state = nullptr;        // the kept states
    float* state_win = nullptr;          // the window's final states
    int row0 = 0, rows = 0;
};
struct GdpOff {
    int64_t conv_state = 0, rec = 0, ab = 0, state = 0;
};
/// gdp_conv_prep of a batch window's `rows` rows (proj and ab_in the window's rows), each segment's on its session's
/// history into its records (the prepared decays and betas into rec_ab): each row the bits of its own window's.
void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream);
/// gdp_scan of each segment's records from its kept state into its window's state, its rows' outputs into out at row0.
void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream);
/// y[r][h] = rms(x[r][h] * silu(gate[r][h])) * w[h] per head of kGdpV values (the gated group norm, eps); gate rows `ld`
/// apart. With `yq`, also y's q8_1 codes (the bits of xolotl::kernels::native_quantize_q8_1 of y).
void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream);

// ---- the sparse MQA ---------------------------------------------------------------------------------------------------

/// A cache row's format: the release's FP8 (E4M3 codes, a power-of-two scale per 128 values), int8 (an absmax/127 scale per
/// 128 values), or BF16 (the MTP block's).
enum class KvFmt : int { Fp8 = 0, Int8 = 1, Bf16 = 2 };
/// Bytes of one cached position: key then value, 256 values each, then 4 fp32 scales (key's two, value's two) unless BF16.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::Bf16 ? 4 * (size_t) kSdsaHeadDim : 2 * (size_t) kSdsaHeadDim + 16; }
/// Bytes of one indexer key: 128 E4M3 codes and an fp32 power-of-two scale.
constexpr size_t kIdxRowBytes = kIdxDim + 4;

/// One SDSA layer's caches: rows by position.
struct SdsaCache {
    uint8_t* kv = nullptr;       ///< position p's row at kv + p * kv_stride()
    uint8_t* idx = nullptr;      ///< position p's indexer key at idx + p * idx_stride()
    KvFmt fmt = KvFmt::Fp8;
    /// The cell stride: a position's cells of every cache side by side in one range (core::PooledKv::add_cells), each
    /// cache's rows `cs` bytes apart; 0: each cache's rows packed on their own.
    int64_t cs = 0;
};
constexpr int64_t kv_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kv_row_bytes(c.fmt); }
constexpr int64_t idx_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kIdxRowBytes; }

/// The rows' keys and values (k, v: 256 values each at row r * ld) into their positions' cache rows.
void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream);

/// The indexer's inputs of the rows: k = layernorm(kw[r][0..128)) (weights, biases, eps) to the positions' indexer rows;
/// q (rows of `heads` x kIdxDim, from the q product) rounded per (row, head) to E4M3 with a power-of-two scale into qf
/// [rows][heads][kIdxDim] (the codes' values), and the head weights qw[r][h] = kw[r][kIdxDim + h] * scale(r, h) *
/// head_scale. kw rows `ld_kw` apart.
void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream);
/// Each row's scores over keys 0..pos[r]: sum_h qw[r][h] relu(qf[r][h] . key) * key scale, into scores [rows][ld].
/// Only rows whose pos[r] + 1 exceeds top_k are scored. `max_keys` bounds pos[r] + 1 (the grid).
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream);
/// Each scored row's top_k keys (the larger score first; the lower position wins a tie) into sel [rows][top_k], in
/// position order; a row with at most top_k keys takes keys 0..pos[r]. `max_keys` bounds pos[r] + 1. A long row among few
/// is selected in two stages over several blocks, with the same result as one block.
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream);
/// Bytes of scratch for idx_topk with at most `rows` rows and `max_keys` keys: the candidates of a long row split over blocks.
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys);
/// Bytes of attention scratch for `rows` rows attending to at most top_k of at most `max_keys` keys.
size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys);
/// Each row's attention over its keys (sel's top_k when pos[r] + 1 > top_k, else 0..pos[r]): q [rows][heads][256] at
/// `ld_q` floats a row, scores q . k * scale, softmax in fp32, into out [rows][heads][256]. The keys go in fixed chunks,
/// each a block, merged in order by a second kernel. With `row_kv` (device [rows]) row r reads its keys and values at
/// row_kv[r] (c's format and stride), not at c.kv: the rows of several conversations in one launch, each as alone.
void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv = nullptr);
/// sdsa_attend writing its output directly as q8_1 blocks into out_q8 (bit-identical to native_quantize_q8_1 of out).
void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv = nullptr);
/// The same attention for a prompt chunk's rows: a block per row over all its keys in one online softmax (the same tiles,
/// no chunk split), no scratch.
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream);

// ---- [vision] the image encoder's glue (its products run on cuBLAS). Rows are patches in raster order of the patch grid.

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
/// The fused q|k|v product [rows][3 * heads * hd] to BF16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Softmax of each of `rows` rows of n fp32 scores to BF16 probabilities.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
/// silu(gu[r][0..f)) * gu[r][f..2f) to BF16 [rows][f].
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

}  // namespace xolotl::models::mistral5
