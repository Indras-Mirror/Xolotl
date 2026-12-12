// include/strata/core/exl3_model.hpp - the EXL3 artifact the Ember-4 pack carries beside its GGUF.
//
// The converter (`tools/exl3/ember_to_xolotl.py`, M2) writes two byte streams and two text tables:
//
//   dense.exl3       every dense EXL3 linear as one 256-B aligned record:
//                    16-byte header {char[4] "EXL3", u16 k2=2K, u16 cb=2 (mul1), u32 k, u32 n}
//                    suh f16[k] | svh f16[n] | trellis u16[k/16][n/16][tile_u16(K)]
//   exl3_dense.txt   name offset bytes k n k2 cb
//   experts.exl3     10,240 [gate|up|down] record blobs, one per (layer, expert), contiguous
//   exl3_experts.txt layer expert offset bytes gate_k2 up_k2 down_k2 cb
//
// This is the M4a PLUMBING: parse + validate both tables, upload `dense.exl3` to VRAM, inject its 271 records
// into the engine's `WeightTable`, and fill every `ExpertCache` slot from `experts.exl3` so all 10,240 pairs are
// resident.  It computes nothing; the matmuls that are not wired for EXL3 yet refuse through `not_wired()`.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/weights.hpp"

namespace strata::core {

class ExpertCache;
class WeightTable;

/// `WeightRef::native_type` marker for an injected EXL3 dense record (the dsv41 runtime marker).  No GGUF type
/// switch treats 200 as a real type: every EXL3 call site branches on it first.
inline constexpr int kExl3Type = 200;

/// One EXL3 linear, as the kernels read it: `y = H128(W_hat^T H128(x * suh)) * svh`, K = k2 / 2.
struct Exl3Record {
    const uint16_t* trellis = nullptr;   ///< device, k/16 x n/16 tiles
    const uint16_t* suh = nullptr;       ///< device, f16[k]
    const uint16_t* svh = nullptr;       ///< device, f16[n]
    int k = 0, n = 0;
    int k2 = 0;                          ///< 2*K; an odd k2 is a half rate (mul1 only)
    int cb = 2;                          ///< 0 3INST, 1 MCG, 2 mul1 (the only codebook the converter emits)
    uint64_t bytes = 0;                  ///< the record's padded bytes in its file
    /// V-head order (checkpoint grouped-by-K -> engine tiled), applied by the kernels on x (in) / y (out); off < 0 = none
    int in_off = -1, out_off = -1, map_nk = 0, map_r = 0, map_d = 0;
};

struct Exl3Dense {
    std::string name;                    ///< the engine name the record serves, e.g. "blk.0.attn_qkv.weight"
    uint64_t offset = 0, bytes = 0;      ///< inside dense.exl3
    Exl3Record rec;
};

struct Exl3ExpertPair {
    int layer = 0, expert = 0;
    uint64_t offset = 0, bytes = 0;      ///< inside experts.exl3 (gate | up | down, contiguous)
    int gk2 = 0, uk2 = 0, dk2 = 0, cb = 2;
    Exl3Record gate, up, down;           ///< device pointers filled by upload_experts()
};

class Exl3Model {
public:
    Exl3Model() = default;
    ~Exl3Model();
    Exl3Model(const Exl3Model&) = delete;
    Exl3Model& operator=(const Exl3Model&) = delete;

    /// Parse both tables and validate EVERY record header against them (magic, cb, k, n, k2, the computed size
    /// against the table's `bytes`, and contiguity).  `n_embd`/`n_ff` pin the experts' role shapes.
    bool load(const std::string& dir, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
              std::string& err);
    /// cudaMalloc `dense.exl3` and upload it in chunks (progress on stderr).
    bool upload_dense(std::string& err);
    /// The GDN projections were quantized in the checkpoint's V-head order (grouped by K head); the engine's GDN kernels
    /// use llama.cpp's tiled order.  Sets the run-time maps: attn_qkv output rows after the q|k part, attn_gate output
    /// rows, ssm_out input columns.  Call before any matmul (the records are read by pointer).
    void set_v_head_maps(int n_k, int n_v, int d_k, int d_v);
    /// `WeightTable::add_external` for every dense record.  Call right after `wt.load` and before
    /// `wt.find("output.weight")`, which is the first hard failure without them.
    bool inject_dense(WeightTable& wt, std::string& err) const;
    /// One slot size per (layer, expert), in table order - the order `upload_experts` admits them, so slot i
    /// holds pair i and `slot_of(l, e)` is that pair's index.
    void expert_slot_sizes(std::vector<int64_t>& out) const;
    /// Fill every cache slot from `experts.exl3` (chunked reads, progress) and publish the per-record device
    /// pointers into the cache arena.  Requires the cache opened with `expert_slot_sizes`.
    bool upload_experts(ExpertCache& cache, std::string& err);

    // ---- the RAM tier (12 Dec 2026): only a VRAM budget of pairs in the cache, the rest in pinned host memory the
    // GPU reads over PCIe (mapped, zero-copy).  `in_vram[i]` (pair index) picks the cache pairs; they are admitted in
    // pair order, so cache slot k = the k-th VRAM pair.
    /// Slot sizes of the VRAM pairs only, in pair order.
    void expert_slot_sizes(std::vector<int64_t>& out, const std::vector<char>& in_vram) const;
    /// Upload the VRAM pairs into the cache and copy every other pair into one pinned, mapped host arena (owned by
    /// this model); every record points at its copy.  `host_dev_ptr[i]` = the device address of pair i's host blob
    /// (0 for a VRAM pair) - the residency table's virtual slots point there.
    bool upload_experts_tiered(ExpertCache& cache, const std::vector<char>& in_vram, std::vector<uint64_t>& host_dev_ptr,
                               std::string& err);
    uint64_t host_tier_bytes() const { return host_bytes_; }

    size_t dense_records() const { return dense_.size(); }
    size_t expert_pairs() const { return experts_.size(); }
    uint64_t dense_bytes() const { return dense_bytes_; }
    uint64_t expert_bytes() const { return expert_bytes_; }
    uint64_t dense_vram_bytes() const { return dense_vram_bytes_; }
    const std::vector<Exl3Dense>& dense() const { return dense_; }
    const std::vector<Exl3ExpertPair>& experts() const { return experts_; }

    /// THE single message every matmul site that is not wired for EXL3 yet reports.
    static std::string not_wired(const char* site, const std::string& name) {
        return std::string("EXL3: ") + site + " not wired yet (" + name + ")";
    }

private:
    std::string dir_;
    std::vector<Exl3Dense> dense_;
    std::vector<Exl3ExpertPair> experts_;
    uint8_t* dense_dev_ = nullptr;           ///< owned cudaMalloc of dense.exl3
    uint8_t* host_arena_ = nullptr;          ///< owned cudaHostAlloc (mapped) of the RAM-tier pairs
    uint64_t host_bytes_ = 0;
    uint64_t dense_bytes_ = 0, expert_bytes_ = 0, dense_vram_bytes_ = 0;
    int64_t n_layers_ = 0, n_expert_ = 0;
};

/// Process-wide "this run serves EXL3" switch, set once at startup.  The routed-expert sites have no WeightRef
/// to test (the pack carries no ffn_*_exps rows), so the verify window's grouped op and the T=1 hit path read it.
bool exl3_active();
void set_exl3_active(bool on);

}  // namespace strata::core
