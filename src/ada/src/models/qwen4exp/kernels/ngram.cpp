// src/models/qwen4exp/kernels/ngram.cpp - the PLE n-gram hash and the IQ4_NL table read.
//
// See include/xolotl/models/qwen4exp/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/artifact/dequant.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/ram_table.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/ngram/ple_reader.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <bit>
#ifdef XOLOTL_PLE_CAPTURE_SEAM
#include <chrono>
#endif
#include <condition_variable>
#include <mutex>
#include <memory>
#include <thread>
#include <vector>
#include <stdexcept>
#include "xolotl/log.hpp"


namespace xolotl::kernels {

PleConsts ple_artifact_consts() {
    // the GGUF metadata, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out) {
    auto array = [&](const char* key, int want, uint64_t* into) -> std::string {
        const MetaValue* v = g.get(key);
        if (!v || v->type != MetaType::ARRAY) return std::string("missing ") + key;
        if (v->items.size() != (size_t) want)
            return std::string(key) + " has " + std::to_string(v->items.size()) + " values, the engine hashes " + std::to_string(want);
        for (int i = 0; i < want; ++i) into[i] = v->items[(size_t) i].u;
        return {};
    };
    PleConsts c{};
    for (const std::string& e : {array("qwen4exp.ple.layer_multipliers", NGRAM_SIZE, c.mult),
                                array("qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS, c.vocab),
                                array("qwen4exp.ple.head_offsets", PLE_N_HEADS, c.offset)})
        if (!e.empty()) return e;
    if (const MetaValue* v = g.get("qwen4exp.ple.eos_token_id")) c.eos = (int32_t) v->u;
    out = c;
    return {};
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160, int hd) {
    for (int b = 0; b < hd / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

namespace {
// The mul1 codebook by byte sum (0 .. 1020), the one the CPU EXL3 kernels use.
struct Mul1BySum {
    float v[1021];
    Mul1BySum() {
        for (int s = 0; s <= 1020; ++s) v[s] = cpu::exl3_mul1_of_sum(s);
    }
};
}  // namespace

void exl3_ring_dequant_row(const uint8_t* row, int k, const float* bias160, float* out160, int hd) {
    static const Mul1BySum cb;
    uint16_t w[1 + PLE_HEAD_DIM * 8 / 16];
    const int words = hd * k / 16;
    static_assert(std::endian::native == std::endian::little, "the row's uint16 words are little-endian");
    std::memcpy(w, row, (size_t) 2 * (1 + words));
    const float scale = f32_from_f16(w[0]);
    const uint16_t* st = w + 1;
    const uint32_t mask = (1u << k) - 1;
    auto symbol = [&](int i) {
        const int bit = i * k, lo = bit >> 4, hi = lo + 1 == words ? 0 : lo + 1;
        return ((((uint32_t) st[hi] << 16) | st[lo]) >> (bit & 15)) & mask;
    };
    // the state before step 0 holds the ring's last steps
    uint32_t state = 0;
    for (int i = hd - (15 + k) / k; i < hd; ++i) state = (state << k) | symbol(i);
    for (int i = 0; i < hd; ++i) {
        state = ((state << k) | symbol(i)) & 0xffffu;
        const float v = cb.v[cpu::exl3_bytesum(state)] * scale;
        out160[i] = bias160 != nullptr ? v + bias160[i] : v;
    }
}

// ---------------------------------------------------------------------------------------------------
enum class PleFormat { IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16, EXL3 };

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    PleFormat fmt = PleFormat::IQ4_NL;
    mutable std::atomic<uint64_t> bytes_read{0};
    // Direct mode: the mapping above is released after the header parse and every row comes
    // from an SSD read into `raw` (see PleReader).
    PleIo mode = PleIo::Mmap;
    xolotl::ngram::PleReader reader;
    xolotl::core::RamTable ram;   // --ple-io ram: the table whole in memory
    // `ring_mu` guards the single-token slot (ticket, pending, rows) and the prefetch ring (n_prefetch,
    // prefetch_tickets, prefetch_keys). It is held only to read or change those fields, never across a reader
    // wait or an SSD read. The ring and the slot belong to the decode path; the prompt path uses `gather_rows`.
    std::mutex ring_mu;
    xolotl::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    // The ring holds `n_prefetch` tokens in order: token t's rows at prefetch_keys[t * 16], their bytes at
    // prefetch_raw + t * 16 * rb. Each reader request (`n_tickets` of them) covers a run of consecutive tokens.
    static constexpr size_t kMaxPrefetch = 64;
    size_t n_prefetch = 0;
    size_t n_tickets = 0;
    xolotl::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch * PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch * PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    /// Appends `n` tokens' rows to the ring as one reader request (`ring_mu` held, room checked by the caller).
    void ring_issue(const uint32_t* rows, size_t n) {
        uint32_t* keys = prefetch_keys + n_prefetch * PLE_N_HEADS;
        std::memcpy(keys, rows, n * PLE_N_HEADS * sizeof(uint32_t));
        prefetch_tickets[n_tickets++] = reader.issue(keys, n * PLE_N_HEADS, prefetch_raw + n_prefetch * PLE_N_HEADS * rb);
        n_prefetch += n;
    }
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    int hd = PLE_HEAD_DIM;            // values per row: the table's own (n_embd / 16)
    // EXL3 rows: bits per value and each head's bias
    int exl3_k = 0;
    PleConsts consts{};
    std::vector<float> head_bias;
    const float* bias_of(uint32_t row) const {
        int h = PLE_N_HEADS - 1;
        while (h > 0 && row < consts.offset[h]) --h;
        return head_bias.data() + (size_t) h * hd;
    }
    void decode(uint32_t index, const uint8_t* row, float* out160) const {
        switch (fmt) {
        case PleFormat::EXL3:
            // an out-of-range row reads as zeros in both modes (the head bias is not added to it)
            if (index >= n_rows) std::memset(out160, 0, (size_t) hd * sizeof(float));
            else exl3_ring_dequant_row(row, exl3_k, bias_of(index), out160, hd);
            break;
        case PleFormat::Q4_0:
            for (int b = 0; b < hd / 32; ++b) xolotl::dequantize_q4_0(row + (size_t) b * 18, out160 + b * 32);
            break;
        case PleFormat::Q4_1:
            for (int b = 0; b < hd / 32; ++b) xolotl::dequantize_q4_1(row + (size_t) b * 20, out160 + b * 32);
            break;
        case PleFormat::Q5_0:
            for (int b = 0; b < hd / 32; ++b) xolotl::dequantize_q5_0(row + (size_t) b * 22, out160 + b * 32);
            break;
        case PleFormat::Q5_1:
            for (int b = 0; b < hd / 32; ++b) xolotl::dequantize_q5_1(row + (size_t) b * 24, out160 + b * 32);
            break;
        case PleFormat::Q8_0:
            for (int b = 0; b < hd / 32; ++b) xolotl::dequantize_q8_0(row + (size_t) b * 34, out160 + b * 32);
            break;
        case PleFormat::BF16:
            for (int j = 0; j < hd; ++j) {
                uint16_t u;
                std::memcpy(&u, row + 2 * (size_t) j, 2);
                const uint32_t w = (uint32_t) u << 16;
                float f;
                std::memcpy(&f, &w, 4);
                out160[j] = f;
            }
            break;
        default: iq4nl_dequant_row(row, out160, hd); break;
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    impl_->consts = io.consts;
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.  The row width is
    // the model's (n_embd / 16): whole 32-value blocks, at most Flash-Next's 160.
    if (t->shape.size() != 2 || t->shape[0] % 32 != 0 || t->shape[0] == 0 || t->shape[0] > (uint64_t) PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has an unexpected shape (rows of whole 32-value blocks, at most 160)";
        close();
        return false;
    }
    impl_->hd = (int) t->shape[0];
    const int hd = impl_->hd;
    // IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16 or EXL3 rows
    if (std::strcmp(t->type_name(), "IQ4_NL") == 0) impl_->fmt = PleFormat::IQ4_NL;
    else if (std::strcmp(t->type_name(), "Q4_0") == 0) impl_->fmt = PleFormat::Q4_0;
    else if (std::strcmp(t->type_name(), "Q4_1") == 0) impl_->fmt = PleFormat::Q4_1;
    else if (std::strcmp(t->type_name(), "Q5_0") == 0) impl_->fmt = PleFormat::Q5_0;
    else if (std::strcmp(t->type_name(), "Q5_1") == 0) impl_->fmt = PleFormat::Q5_1;
    else if (std::strcmp(t->type_name(), "Q8_0") == 0) impl_->fmt = PleFormat::Q8_0;
    else if (std::strcmp(t->type_name(), "BF16") == 0) impl_->fmt = PleFormat::BF16;
    else if (t->type > (uint32_t) PLE_EXL3_TYPE_BASE && t->type <= (uint32_t) PLE_EXL3_TYPE_BASE + 8) {
        // each head's bias is its own small tensor beside the table
        const TensorInfo* b = impl_->file->find("per_layer_token_embd.head_bias");
        if (b == nullptr || b->type != 1 || b->shape.size() != 2 || b->shape[0] != (uint64_t) hd ||
            b->shape[1] != (uint64_t) PLE_N_HEADS) {
            err = "per_layer_token_embd.head_bias (F16, row width x 16) is not in " + gguf_path;
            close();
            return false;
        }
        const uint64_t bias_bytes = (uint64_t) PLE_N_HEADS * hd * 2;
        const uint64_t payload = impl_->file->file_size() - impl_->file->data_start();
        if (b->offset > payload || bias_bytes > payload - b->offset) {
            err = "per_layer_token_embd.head_bias lies outside " + gguf_path;
            close();
            return false;
        }
        impl_->fmt = PleFormat::EXL3;
        impl_->exl3_k = (int) t->type - PLE_EXL3_TYPE_BASE;
        impl_->head_bias.resize((size_t) PLE_N_HEADS * hd);
        const uint8_t* bd = impl_->file->tensor_data(*b);
        for (size_t i = 0; i < impl_->head_bias.size(); ++i) {
            uint16_t v;
            std::memcpy(&v, bd + 2 * i, 2);
            impl_->head_bias[i] = f32_from_f16(v);
        }
    } else {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16 or EXL3R_<K>";
        close();
        return false;
    }
    impl_->rb = impl_->fmt == PleFormat::EXL3 ? (uint32_t) ple_exl3_row_bytes(impl_->exl3_k, hd)
              : impl_->fmt == PleFormat::Q8_0 ? (uint32_t) (hd / 32) * 34
              : impl_->fmt == PleFormat::Q4_1 ? (uint32_t) (hd / 32) * 20
              : impl_->fmt == PleFormat::Q5_0 ? (uint32_t) (hd / 32) * 22
              : impl_->fmt == PleFormat::Q5_1 ? (uint32_t) (hd / 32) * 24
              : impl_->fmt == PleFormat::BF16 ? (uint32_t) hd * 2 : (uint32_t) (hd / 32) * 18;
    // PleReader's row_bytes is a runtime parameter: every format's rows go through the same generic path
    // (ple_reader_test --selftest covers straddling, caching, in-flight tickets, keep-alive).
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
        // --ple-io ram: the table whole in anonymous memory on 2 MiB pages, held in RAM (core::RamTable, as
        // DeepSeek-V4.1 and Hy4-flash keep theirs) instead of a 4 KiB-stuck file view.  Its bytes come with the
        // start's pass (io.reads), or with a pass of their own here.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        core::LoadPlan own;
        if (!impl_->ram.open(gguf_path, table_offset, n_rows * (uint64_t) impl_->rb, core::RamTable::kNgramPart,
                             io.reads != nullptr ? *io.reads : own, err)) {
            close();
            return false;
        }
        if (io.reads == nullptr) {
            core::Loader loader;
            if (!loader.run(own, err)) {
                close();
                return false;
            }
        }
        impl_->n_rows = n_rows;
        impl_->data = impl_->ram.data();
        impl_->locked = impl_->ram.held();
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::wait_prefetches() {
    xolotl::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        n = impl_->n_tickets;
        std::memcpy(claimed, impl_->prefetch_tickets, n * sizeof(claimed[0]));
        impl_->n_prefetch = 0;
        impl_->n_tickets = 0;
    }
    std::string dummy;
    for (size_t i = 0; i < n; ++i) (void) impl_->reader.collect(claimed[i], dummy);
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    if (impl_->mode != PleIo::Direct) {
        if (!impl_->locked && impl_->ram.data() == nullptr)
            xolotl::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open()) return;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->ring_mu);
            for (size_t i = 0; i < impl_->n_prefetch; ++i)
                if (std::memcmp(impl_->prefetch_keys + i * PLE_N_HEADS, rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
            if (impl_->n_prefetch < Impl::kMaxPrefetch) {
                impl_->ring_issue(rows16, 1);
                return;
            }
        }
        wait_prefetches();    // the ring is full: drain it outside the lock, then take a slot
    }
}

void PleTable::prefetch_batch(const uint32_t* rows, size_t n_tokens) {
    if (impl_->mode != PleIo::Direct) {
        if (!impl_->locked && impl_->ram.data() == nullptr)
            xolotl::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows, n_tokens * PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open() || n_tokens == 0 || n_tokens > Impl::kMaxPrefetch) return;
    std::lock_guard<std::mutex> lk(impl_->ring_mu);
    const size_t have = std::min(impl_->n_prefetch, n_tokens);
    // The ring holds other tokens: leave it. Draining it here would wait for its reads on the caller's thread;
    // `gather_batch` drains it and reads the window itself.
    if (std::memcmp(impl_->prefetch_keys, rows, have * PLE_N_HEADS * sizeof(uint32_t)) != 0) return;
    // the ring starts with the window's first tokens (drafted ones prefetched one by one): read the rest
    if (have < n_tokens) impl_->ring_issue(rows + have * PLE_N_HEADS, n_tokens - have);
}

void PleTable::close() {
    wait_prefetches();
    impl_->reader.close();
    impl_->ram.close();
    impl_->pending = false;
    impl_->locked = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->hd = PLE_HEAD_DIM;
    impl_->fmt = PleFormat::IQ4_NL;
    impl_->exl3_k = 0;
    impl_->head_bias.clear();
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::ram_staged() const { return impl_->ram.data() != nullptr; }
const char* PleTable::format() const {
    return impl_->fmt == PleFormat::EXL3 ? ggml_type_name((uint32_t) (PLE_EXL3_TYPE_BASE + impl_->exl3_k))
         : impl_->fmt == PleFormat::Q8_0 ? "Q8_0" : impl_->fmt == PleFormat::Q4_0 ? "Q4_0"
           : impl_->fmt == PleFormat::Q4_1 ? "Q4_1" : impl_->fmt == PleFormat::Q5_0 ? "Q5_0"
           : impl_->fmt == PleFormat::Q5_1 ? "Q5_1"
           : impl_->fmt == PleFormat::BF16 ? "BF16" : "IQ4_NL";
}
PleIo PleTable::mode() const { return impl_->mode; }

bool PleTable::host_view(PleHostView& v) const {
    if (impl_->mode != PleIo::Mmap || impl_->data == nullptr) return false;
    if (impl_->fmt != PleFormat::IQ4_NL && impl_->fmt != PleFormat::EXL3 && impl_->fmt != PleFormat::Q8_0 &&
        impl_->fmt != PleFormat::Q4_1 && impl_->fmt != PleFormat::Q4_0)
        return false;
    static const Mul1BySum cb;
    v.data = impl_->data;
    v.device = impl_->ram.device();
    v.n_rows = impl_->n_rows;
    v.row_bytes = impl_->rb;
    v.hd = impl_->hd;
    v.fmt = impl_->fmt == PleFormat::IQ4_NL ? 0
          : impl_->fmt == PleFormat::EXL3   ? 1
          : impl_->fmt == PleFormat::Q8_0   ? 2
          : impl_->fmt == PleFormat::Q4_1   ? 3 : 4;
    v.exl3_k = impl_->exl3_k;
    v.head_bias = impl_->fmt == PleFormat::EXL3 ? impl_->head_bias.data() : nullptr;
    v.mul1_by_sum = cb.v;
    return true;
}
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->hd; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
            return;
        }
        impl_->decode(row, raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
        return;
    }
    impl_->decode(row, impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    wait_prefetches();
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->mode == PleIo::Direct) {
            if (impl_->pending) return false;              // one token in flight per table
            std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
            impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
            impl_->pending = true;
            return true;
        }
        std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
        impl_->pending = true;
    }
    if (!impl_->locked && impl_->ram.data() == nullptr)
        xolotl::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    xolotl::ngram::PleReader::Ticket t;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
        impl_->pending = false;
        t = impl_->ticket;
    }
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(t, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->rows[h], impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * impl_->hd);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * impl_->hd);
    return true;
}

namespace {
// A few persistent helper threads that split a batch gather's rows (the rows are independent pure reads and decodes,
// so any split gives the same bytes).  The caller works too and waits on a counter; the threads sleep between calls.
//
// Every gather owns its claim state (a GatherJob): run() publishes it under mu and waits on ITS counters, and a
// helper copies the job pointer under mu and claims on that job's own counters.  A helper descheduled between
// waking and its first claim therefore claims the exhausted job of the generation it woke for - every one of its
// chunks is taken - and returns to the park without touching that gather's context, a stack local of the caller
// that is already dead.  No counter is shared between generations, so there is nothing to reset and no captured
// generation can outlive its gather.
struct GatherJob {
    void (*fn)(const void*, size_t) = nullptr;
    const void* ctx = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0}, done{0};
};

struct GatherPool {
    static constexpr int kHelpers = 3;
    std::mutex mu;
    std::condition_variable cv;
    uint64_t gen = 0;
    std::shared_ptr<GatherJob> cur;
    // Keeps one gather's run() body away from another's for throughput (the helpers stay on a single split);
    // correctness does not rest on it - concurrent gathers are safe by construction above.
    std::mutex call_mu;
#ifdef XOLOTL_PLE_CAPTURE_SEAM
    // Test seam: a helper sleeps this long after capturing a generation and before its first claim, widening
    // the window in which a capture can overlap the next gather (0 = off).
    static inline std::atomic<double> capture_delay_us{0};
#endif
    GatherPool() {
        for (int i = 0; i < kHelpers; ++i)
            std::thread([this] {
                uint64_t seen = 0;
                for (;;) {
                    std::shared_ptr<GatherJob> job;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return gen != seen; });
                        seen = gen;
                        job = cur;
                    }
#ifdef XOLOTL_PLE_CAPTURE_SEAM
                    const double delay = capture_delay_us.load();
                    if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(delay));
#endif
                    for (size_t c; (c = job->next.fetch_add(1)) < job->n;) {
                        job->fn(job->ctx, c);
                        // The job's shared_ptr copy keeps it alive across this notify: the caller may have
                        // returned already.
                        if (job->done.fetch_add(1) + 1 == job->n) job->done.notify_one();
                    }
                }
            }).detach();
    }
    void run(void (*f)(const void*, size_t), const void* ctx, size_t n) {
        std::lock_guard<std::mutex> call(call_mu);
        auto job = std::make_shared<GatherJob>();
        job->fn = f;
        job->ctx = ctx;
        job->n = n;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = job;
            ++gen;
        }
        cv.notify_all();
        for (size_t c; (c = job->next.fetch_add(1)) < n;) {
            f(ctx, c);
            if (job->done.fetch_add(1) + 1 == n) job->done.notify_one();
        }
        // The caller worked chunks too; the wait parks on the completion counter (C++20 atomic wait) rather
        // than spinning, so a descheduled helper costs the caller nothing and no timer granularity is tuned.
        for (size_t d; (d = job->done.load()) < n;) job->done.wait(d);
    }
};
GatherPool& gather_pool() { static GatherPool* p = new GatherPool; return *p; }
}  // namespace

#ifdef XOLOTL_PLE_CAPTURE_SEAM
void ple_gather_set_capture_delay_us(double us) { GatherPool::capture_delay_us.store(us); }
#endif

bool PleTable::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        // own ticket and own buffer: nothing here touches the decode path's ring or single-token slot
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) impl_->decode(rows[i], raw.data() + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    if ((impl_->locked || impl_->ram.data() != nullptr) && impl_->data != nullptr && n >= 1024) {
        struct Ctx { const Impl* im; const uint32_t* rows; float* out; size_t n; } ctx{impl_, rows, out, n};
        constexpr size_t kChunk = 128;
        gather_pool().run([](const void* p, size_t c) {
            const Ctx& x = *static_cast<const Ctx*>(p);
            const size_t i1 = std::min(x.n, (c + 1) * kChunk);
            for (size_t i = c * kChunk; i < i1; ++i) {
                if (x.rows[i] >= x.im->n_rows) std::memset(x.out + i * x.im->hd, 0, (size_t) x.im->hd * sizeof(float));
                else x.im->decode(x.rows[i], x.im->data + (size_t) x.rows[i] * x.im->rb, x.out + i * x.im->hd);
            }
        }, &ctx, (n + kChunk - 1) / kChunk);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    constexpr size_t kStep = 256;
    for (size_t i0 = 0; i0 < n; i0 += kStep) {
        const size_t k = std::min(kStep, n - i0);
        if (!impl_->locked && impl_->ram.data() == nullptr)
            xolotl::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows + i0, k);
        for (size_t j = 0; j < k; ++j) {
            const size_t i = i0 + j;
            read_row(rows[i], out + i * impl_->hd);
        }
    }
    return true;
}

bool PleTable::warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err) {
    if (impl_->mode != PleIo::Direct) return true;
    std::vector<uint8_t> raw(n_tokens * (size_t) PLE_N_HEADS * impl_->rb);
    return impl_->reader.collect(impl_->reader.issue(rows, n_tokens * (size_t) PLE_N_HEADS, raw.data()), err);
}

uint64_t PleTable::cache_rows() const {
    return impl_->mode == PleIo::Direct && impl_->reader.is_open() ? impl_->reader.cache_capacity() : 0;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode != PleIo::Direct) {
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        return gather_rows(rows, n_tokens, out, err);
    }
    // Fast path: the requested tokens are exactly the in-flight prefetches, so collect those instead of issuing
    // a second request. The tickets are claimed under the lock and collected outside it.
    xolotl::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n_claimed = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        if (impl_->n_prefetch >= n_tokens &&
            std::memcmp(impl_->prefetch_keys, rows, n_tokens * PLE_N_HEADS * sizeof(uint32_t)) == 0) {
            n_claimed = impl_->n_tickets;
            std::memcpy(claimed, impl_->prefetch_tickets, n_claimed * sizeof(claimed[0]));
            impl_->n_prefetch = 0;
            impl_->n_tickets = 0;
        }
    }
    if (n_claimed > 0) {
        bool ok = true;
        for (size_t i = 0; i < n_claimed; ++i) ok = impl_->reader.collect(claimed[i], err) && ok;
        if (!ok) return false;
        for (size_t i = 0; i < n; ++i)
            impl_->decode(impl_->prefetch_keys[i], impl_->prefetch_raw + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    return gather_rows(rows, n_tokens, out, err);
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }
void PleTable::rearm_keepalive() { impl_->reader.rearm_keepalive(); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const xolotl::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            xolotl::log::error("xolotl", "PleTable::gather: %s", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * impl_->hd * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS ================================
    //
    // **THIS COSTS MILLISECONDS PER TOKEN.**  The table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB
    // mapping, so the sixteen rows a token needs are 1,440 B.  That is not bandwidth, it is latency: sixteen reads
    // into sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and the table is not in
    // the OS cache when the expert arena competes for RAM.  Sixteen serial NVMe reads add up to milliseconds.
    //
    // A prefetch issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    if (!impl_->locked)
        xolotl::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * impl_->hd);
}

}  // namespace xolotl::kernels
