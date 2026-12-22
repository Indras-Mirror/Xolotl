// src/models/mistral5/abl.hpp - the runtime ablation sidecar (Xolotl's ABLQ / ABL2 / ABL3 files): on each block's mixer
// output (site 0) and feed-forward output (site 1), y -= s Q (Q^T y) before the write into the residual streams. The
// weights stay the release's; without a file nothing is launched.
#pragma once

#include <string>
#include <vector>

namespace xolotl::models::mistral5 {

struct AblFile {
    struct Layer {
        int k = 0;                ///< rank (0: off)
        float s0 = 0, s1 = 0;     ///< the sites' strengths
        std::vector<float> q;     ///< [n_embd][k]
    };
    std::vector<Layer> layers;    ///< a mixer each, with the feed-forward behind it
    std::string summary;
};
/// Reads FILE[:SCALE] for a model of `n_layers` mixers `n_embd` wide.
bool read_abl(const std::string& spec, int n_layers, int n_embd, AblFile& out, std::string& err);

/// A block's projection on the card.
struct Abl {
    const float* q = nullptr;
    int k = 0;
    float s0 = 0, s1 = 0;
};

}  // namespace xolotl::models::mistral5
