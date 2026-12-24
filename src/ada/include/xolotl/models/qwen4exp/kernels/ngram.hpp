// include/xolotl/models/qwen4exp/kernels/ngram.hpp - the PLE n-gram hash and the per-layer token table.
//
// Two halves that share nothing but the row indices they exchange:
//
//   * `ngram_rows` - the HOST hash.  Sixteen row indices per token from the last three token ids, computed
//     with 64-bit multiply/xor and no tensor op at all.  The source computes it on the host
//     because "ggml has no int64 and no xor".
//   * `PleTable`  - the row gather.  `per_layer_token_embd.weight` is IQ4_NL in the official pack (a standalone table
//     may also be Q5_0, Q5_1, Q8_0, BF16 or EXL3 rows) and is NOT IN THE DENSE POOL: it is 51.2e9 elements (28.8 GB) and is
//     read straight from the source GGUF section of the model file.
//
// THE HASH IS THE ONE PLACE IN THIS MODEL WHERE A WRONG BIT IS SILENTLY PLAUSIBLE.  Every one of its
// properties has a rival reading that produces a valid index in range:
//
//   * XOR, not sum.  Two equal tokens with equal multipliers cancel to zero under XOR and double under sum.
//   * `%` vocab_size, not `& (vocab_size-1)`.  The vocab sizes are 20000003, 20000023, 20000033, ... - not
//     powers of two, so a mask would be a different function.
//   * the EOS cut propagates FORWARD: an EOS at any position replaces that position AND every older one.
//   * a missing predecessor is `LLAMA_TOKEN_NULL = -1`, tested as `t < 0`.  Token id 0 is a REAL token.
//   * the token's OWN eos does not cut its own context - only the predecessors are examined.
//
// All of those are asserted observable in `ple_parity.cpp` rather than trusted.
#pragma once

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/models/qwen4exp/shape.hpp"

#include <cstdint>
#include <string>

namespace xolotl::core {
class LoadPlan;
}

namespace xolotl::kernels {

// ---- geometry, every value confirmed against Flash-Next's artifact.  Another model's widths are its own: the table's row
// width is n_embd / 16 (the table's ne0, PleTable::head_dim), the block's widths the active shape's (ple_n_embd).
inline constexpr int NG_N_EMBD = 2560;          // Flash-Next's n_embd
inline constexpr int PLE_HEAD_DIM = 160;        // Flash-Next's qwen4exp.embedding_length_per_layer_input, the widest row read
inline constexpr int NGRAM_SIZE = 3;            // qwen4exp.ple.ngram_size
inline constexpr int HEADS_PER_NGRAM = 8;       // qwen4exp.ple.heads_per_ngram
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   // 16
inline constexpr int PLE_CONV_KERNEL = 4;       // qwen4exp.ple.conv_kernel
inline constexpr int32_t PLE_EOS_TOKEN_ID = 248044;
inline constexpr int NG_HC = 4;                 // hyper_connection.count
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;                      // 10240
/// The loaded model's widths for the PLE block (the active shape's hidden size; a PLE pack's table rows are a sixteenth of it).
inline int ple_n_embd() { return models::qwen4exp::active_shape().embd; }
inline int ple_hc_dim() { return NG_HC * ple_n_embd(); }
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;       // 9
inline constexpr int32_t TOKEN_NULL = -1;       // LLAMA_TOKEN_NULL
inline constexpr float NG_RMS_EPS = 1e-6f;

// The table: [160, 320001536] IQ4_NL.  ne0 = 160 is the FAST axis, so one row is 160 contiguous elements =
// 5 blocks of 32 at 18 bytes = 90 bytes.  The head-slowest flatten then makes 16 rows exactly n_embd = 2560.
inline constexpr uint64_t PLE_TABLE_ROWS = 320001536ull;
inline constexpr int PLE_ROW_BYTES = (PLE_HEAD_DIM / 32) * 18;           // 90: an IQ4_NL row
inline constexpr int PLE_ROW_BYTES_Q4_0 = (PLE_HEAD_DIM / 32) * 18;       // 90: a Q4_0 row
inline constexpr int PLE_ROW_BYTES_Q4_1 = (PLE_HEAD_DIM / 32) * 20;       // 100: a Q4_1 row
inline constexpr int PLE_ROW_BYTES_Q5_0 = (PLE_HEAD_DIM / 32) * 22;       // 110: a Q5_0 row
inline constexpr int PLE_ROW_BYTES_Q5_1 = (PLE_HEAD_DIM / 32) * 24;       // 120: a Q5_1 row
inline constexpr int PLE_ROW_BYTES_Q8_0 = (PLE_HEAD_DIM / 32) * 34;       // 170: a Q8_0 row
inline constexpr int PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2;                // 320: a BF16 row
inline constexpr int PLE_ROW_BYTES_MAX = PLE_ROW_BYTES_BF16;
// An EXL3 row of K bits per value (type id PLE_EXL3_TYPE_BASE + K, K = 1 .. 8): 2 + 20 K bytes, at most 162.
inline constexpr int PLE_EXL3_TYPE_BASE = 180;
inline constexpr int ple_exl3_row_bytes(int k, int hd = PLE_HEAD_DIM) { return 2 + hd * k / 8; }

/// The artifact's own hash constants, transcribed from the GGUF metadata:
///
///     layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
///     head_vocab_sizes  = [20000003, 20000023, ...]          16 entries, NOT an arithmetic sequence
///     head_offsets      = [0, 20000003, 40000026, ...]       the running sum of head_vocab_sizes
///
/// A selftest that uses synthetic copies of these would use
/// `20000003 + 10*i` for the vocab sizes, which the artifact's are not (20000003, 20000023, 20000033 - the
/// differences are 20, 10, ...).  A selftest is free to use whatever constants it likes, but a PARITY test
/// against the artifact must use these, and the difference is recorded because it is exactly the kind of
/// thing that gets copied from the reference into an engine.
struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
    int32_t eos = PLE_EOS_TOKEN_ID;   ///< the id that ends a document: the history behind it is cut
};
PleConsts ple_artifact_consts();
/// The constants a pack's metadata states (`qwen4exp.ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets`, and
/// `ple.eos_token_id` when it names one),
/// which are the n-gram hash of that model: another config hashes into another table. Empty string on success.
std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out);

/// `mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])` in uint64.
///
/// Exposed separately so a test can assert the XOR STRUCTURE directly rather than only its consequences.
uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n);

/// The sixteen row indices per token.
///
///   tokens  (n_tokens,)      the ubatch's own tokens
///   prev    (n_tokens, 2)    predecessors OLDEST FIRST, `TOKEN_NULL` where there is none
///   out     (n_tokens, 16)   row indices into the PLE table
///
/// The window is built once per token and then only its PREFIXES are used, which is what makes the bigram
/// heads (0..7) and the trigram heads (8..15) agree about the recent history.
void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);

/// The IQ4_NL codebook: `{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`,
/// which is `kvalues_iq4nl` from `ggml-common.h` L1121 and also the manifest's `codebooks.IQ4NL`.
///
/// There is NO `-8` in this version of ggml.  Some releases of `dequantize_row_iq4_nl` subtract 8 from the
/// codebook value; at 3cf03257 they do not, and the difference would shift every one of the 51.2e9 elements.
int iq4nl_code(int code);

/// One 90-byte row -> 160 floats.  The canonical rule `value = cb[code] * scale + offset` with offset 0,
/// because IQ4_NL has no min term (`has_offset` is false in the manifest).
///
/// THE NIBBLE ORDER IS SPLIT-HALF, NOT INTERLEAVED, and that is the trap here.  `dequantize_row_iq4_nl` is
///     y[j]           = d * kvalues[qs[j] & 0xf];
///     y[j + QK4_NL/2] = d * kvalues[qs[j] >> 4];
/// so byte j carries elements j and j+16 - NOT 2j and 2j+1, which is the natural reading and which produces
/// a perfectly plausible embedding of the wrong 160 values.
void iq4nl_dequant_row(const uint8_t* row, float* out160, int hd = PLE_HEAD_DIM);

/// One EXL3 n-gram row (ExLlamaV3's exl3_ngram_trellis) -> 160 floats.  The row is 1 + 10 K little-endian uint16:
/// an fp16 scale, then a tail-biting ring of 160 steps of K bits, step i in stream bits [i K, (i + 1) K), least
/// significant bit first.  Step i's 16-bit state has its own K bits lowest and the earlier steps' above them, and
///     out[i] = fp16(fma(1024 + S, 0x1eee, 0xc931)) * scale + bias[i],   S = bytesum(state * 0x83DCD12D mod 2^32)
/// in float; `bias160` is the row's head's 160 values (`per_layer_token_embd.head_bias`), or null for none.
void exl3_ring_dequant_row(const uint8_t* row, int k, const float* bias160, float* out160, int hd = PLE_HEAD_DIM);

/// How the table's rows are read. `Direct` is the default: 4 KiB reads from the SSD (platform::DirectFile),
/// so the table never occupies the process's memory. `Mmap` is the earlier memory-mapped path, kept as the
/// A/B arm; it returns the same bytes.
///
/// The table is a section of the model file, which the expert source maps and the loaders read. Direct mode drops
/// its own mapping after the header parse, and its reader opens the file as one mapped elsewhere, so those views do
/// not serialize its reads (see DirectFile::open).
enum class PleIo { Direct, Mmap };

struct PleIoOptions {
    PleIo mode = PleIo::Direct;
    uint32_t max_inflight = 256;     ///< outstanding SSD reads (decode needs 16; a prompt chunk saturates the SSD at 256)
    uint64_t cache_rows = 1u << 20;  ///< bounded row cache: 1,048,576 rows x 90 B ~ 95 MB; 0 disables
    /// Mmap mode only (`--ple-io ram`): the whole table in RAM, held in physical memory from the open on
    /// (core::RamTable), so no SSD read ever sits on the prompt or token path. Needs RAM for the full table;
    /// `locked()` reports whether it is held.
    bool lock = false;
    /// With `lock`: the start's plan, whose one pass then reads the table's bytes as a part of its total (rows read
    /// as zeros until it has run). None: open() reads them with a pass of its own.
    core::LoadPlan* reads = nullptr;
    /// Direct mode: keep the SSD awake while rows are asked for - one page of the table
    /// after this long without a read (0 = off), until `keepalive_window_s` after the last request for rows
    /// (see PleReader::set_keepalive).
    double keepalive_ms = 0;
    double keepalive_window_s = 60;
    /// The heads' row ranges, which pick an EXL3 row's bias: the same constants the hash is given. The default is
    /// the artifact's.
    PleConsts consts = ple_artifact_consts();
};

#ifdef XOLOTL_PLE_CAPTURE_SEAM
/// Test seam — set only by tests, never by the engine (off by default): a PLE gather helper sleeps this long
/// after capturing a generation and before its first chunk claim, widening the window in which a capture can
/// overlap the next gather.  0 disables it.  The declaration exists only when XOLOTL_PLE_CAPTURE_SEAM is
/// defined: the gather-pool test compiles ngram.cpp with it, the shipping build without.
void ple_gather_set_capture_delay_us(double us);
#endif

/// The PLE table.  Held by pointer-to-impl so this header does not drag the file reader and the I/O ring into every
/// translation unit that wants the hash.
/// What a device gather needs of a table held in host memory (PleTable::host_view): the rows, their format, and an
/// EXL3 table's codebook by byte sum and head biases, so the GPU decodes exactly what `read_row` returns.
struct PleHostView {
    const uint8_t* data = nullptr;   ///< row r at data + r * row_bytes
    const uint8_t* device = nullptr; ///< `data` as a card reads it, when the table's hold registered it with the driver
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    int hd = 0;
    int fmt = -1;                    ///< 0 IQ4_NL, 1 EXL3, 2 Q8_0, 3 Q4_1, 4 Q4_0 (other formats have no device decode)
    int exl3_k = 0;
    const float* head_bias = nullptr;   ///< EXL3: 16 x hd
    const float* mul1_by_sum = nullptr; ///< EXL3: 1021 values
};

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Open with an explicit I/O mode. The two-argument `open` below is the default (Direct).
    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);

    /// The split the plan asks for: `issue` as soon as the token id is known, `collect` just before layer 1
    /// needs the rows. `gather` is `issue` followed by `collect`. In Mmap mode `issue` only prefetches.
    bool issue(const uint32_t* rows16);
    bool collect(float* out2560, std::string& err);
    /// Non-blocking prefetch of 16 rows for one token into the reader's row cache while the GPU is busy.
    void prefetch_rows(const uint32_t* rows16);
    /// Non-blocking prefetch of a window's `n_tokens` tokens (16 rows each, token-major) as one reader request, so
    /// that `gather_batch` of the same rows collects it. Tokens already at the front of the ring (prefetched one by
    /// one) are not read again. Never waits for a read: when the ring holds other tokens, or the window is longer than
    /// 64 tokens, it issues nothing and `gather_batch` reads the window itself.
    void prefetch_batch(const uint32_t* rows, size_t n_tokens);
    void wait_prefetches();
    /// The rows of `n_tokens` tokens (16 each, `rows` token-major) into `out` (2560 floats per token),
    /// as ONE reader request - page dedupe and sort across the whole batch, the reader's full queue depth.  Not
    /// while a single-token `issue` is pending.  The mapped mode gathers row by row.
    bool gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err);
    /// Same result as `gather_batch`, but it issues and collects only its own request: it never touches the
    /// prefetch ring or the single-token slot, so a prompt read on another thread cannot collect, or wait on,
    /// the decode path's prefetches. Safe to call concurrently with the decode path's methods.
    bool gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err);
    /// Reads the rows of `n_tokens` tokens (16 each) into the reader's row cache and discards them, so a later
    /// `gather_rows` of the same rows is served from memory.  Direct mode only (no-op otherwise); the gathered
    /// values are unchanged.  Safe to call concurrently with `gather_rows`.
    bool warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err);
    /// Capacity of the row cache in rows (0 when there is none).
    uint64_t cache_rows() const;

    /// Fault injection (Direct mode): every row read completes no earlier than `us` after issue.
    void set_injected_delay_us(double us);

    /// Starts the SSD keep-alive window again from now (see PleReader::rearm_keepalive).
    void rearm_keepalive();

    /// Maps the ORIGINAL second GGUF shard read-only.  The tensor's data does NOT start at file offset 0:
    /// the manifest's `shard2_tensor.offset` is relative to the GGUF's DATA SECTION, and the header before it
    /// is 192 bytes.  Reading at 0 would silently decode the header plus 192 bytes of shifted rows - still
    /// plausible IQ4_NL, which is why the reader takes the offset from a real GGUF parse (`GgufFile`, the
    /// project's validated reader) and checks that the tensor exactly fills the rest of the file.
    bool open(const std::string& gguf_path, std::string& err);
    void close();
    bool is_open() const;
    /// True when `PleIoOptions::lock` was asked for and the whole table was locked (false: pages only pre-touched).
    bool locked() const;
    /// True when the table is staged in an anonymous RAM region (`--ple-io ram`'s backing), locked or not.
    bool ram_staged() const;
    uint64_t rows() const;
    /// Values per row (the table's ne0: n_embd / 16, 160 for Flash-Next); a gathered token is 16 rows of it.
    int head_dim() const;
    /// "IQ4_NL", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "BF16" or "EXL3R_<K>".
    const char* format() const;

    /// 16 row indices -> 2560 floats.  The gathered rows are flattened HEAD-SLOWEST: row h's 160 values
    /// occupy `out[h*160, (h+1)*160)`, which is what `ggml_get_rows` does and what makes the result a plain
    /// n_embd-wide vector for the block that consumes it.
    void gather(const uint32_t* rows16, float* out2560) const;

    /// One row -> 160 floats, for diagnostics and for the parity test's oracle comparison.
    void read_row(uint32_t row, float* out160) const;

    /// Bytes actually touched since `open`, for the "how often is it not ready" measurement.
    uint64_t bytes_read() const;

    /// One line of reader statistics (Direct mode), e.g. for --stats. Empty in Mmap mode.
    std::string io_report() const;
    PleIo mode() const;
    /// The table as host memory a device gather can read: false in Direct mode, or for a format with no device decode.
    bool host_view(PleHostView& v) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};


}  // namespace xolotl::kernels
