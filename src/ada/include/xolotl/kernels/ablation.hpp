// include/xolotl/kernels/ablation.hpp - the runtime ablation sidecar (Xolotl's ABLQ / ABL2 / ABL3 files): on each block's mixer
// output (site 0) and feed-forward output (site 1), y -= s Q (Q^T y) before the write into the residual streams. The
// weights stay the release's; without a file nothing is launched.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::kernels {

struct AblFile {
    struct Layer {
        int k = 0;                ///< rank (0: off)
        float s0 = 0, s1 = 0;     ///< the sites' strengths
        std::vector<float> q;     ///< [n_embd][k]
    };
    /// A linear probe of the per-prompt switch ("GATE", int32 n, then n x {int32 layer, float bias, float w[n_embd]} behind
    /// the layers): w . x + bias of the residual x that enters `layer` at the prompt's last token, taken with the projection
    /// off. The mean over the probes is the score; above 0 the prompt is read again with the projection on.
    struct Gate {
        int layer = 0;
        float bias = 0;
        std::vector<float> w;     ///< [n_embd]
    };
    std::vector<Layer> layers;    ///< a mixer each, with the feed-forward behind it
    std::vector<Gate> gates;      ///< empty: the projection is always on
    std::string summary;
};
/// Reads FILE[:SCALE] for a model of `n_layers` mixers `n_embd` wide. A file with a switch is refused unless the caller
/// runs switches (`switched`): applied to every prompt it would lose the switch and what keeps it off.
bool read_abl(const std::string& spec, int n_layers, int n_embd, AblFile& out, std::string& err, bool switched = false);

/// A block's projection on the card.
struct Abl {
    const float* q = nullptr;
    int k = 0;
    float s0 = 0, s1 = 0;
};

/// u[r] -= s Q (Q^T (u[r] + u2[r])) for `rows` rows of n values (u2 may be null; Q [n][k], k <= 8): the ablation of a write
/// of u + u2.
void abl_project(float* u, const float* u2, int rows, int n, const float* q, int k, float s, void* stream);

/// The same over BF16 rows: the projection is formed in FP32 and what is left is rounded once.
void abl_project_bf16(uint16_t* u, int rows, int n, const float* q, int k, float s, void* stream);

/// The projection of a write that was added to BF16 rows in place: `before` holds the rows as they were, x[r] -= s Q (Q^T (x[r] -
/// before[r])), and `before` takes the result, ready for the next write. k = 0 or s = 0: `before` = x alone.
void abl_project_write(uint16_t* x, uint16_t* before, int rows, int n, const float* q, int k, float s, void* stream);

/// A process's one ablation, for a model whose layers may run on any card: abl_bank_set keeps the file's values, abl_bank_here copies them
/// to the CURRENT card (nothing to do without a bank, or when they are there), and abl_bank is a layer's projection on the current card.
bool abl_bank_set(const AblFile& file, std::string& err);
bool abl_bank_here(std::string& err);
/// Whether the layer's writes are projected: known before any card has the values, and the same for the whole run.
bool abl_bank_covers(int64_t layer);
Abl abl_bank(int64_t layer);

/// u[r] += *k * v for `rows` rows of n values: a steering vector on a write. `k` is one float on the card, read when the
/// kernel runs, so a captured graph follows it.
void steer_add(float* u, int rows, int n, const float* v, const float* k, void* stream);
/// The same with one strength a row: u[r] += k[r] * v.
void steer_add_rows(float* u, int rows, int n, const float* v, const float* k, void* stream);

}  // namespace xolotl::kernels
