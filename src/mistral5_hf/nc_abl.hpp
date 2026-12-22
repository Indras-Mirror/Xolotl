// nc_abl.hpp - runtime uncensor sidecar for the Mistral 5 engine (the strata ABLQ / ABL2 / ABL3 format, as
// xolotl-glimmer --abl-proj): y -= s Q (Q^T y) on each block's mixer output (site 0) and FFN output (site 1: the dense
// FFN, or the MoE's routed and shared outputs - linear, so each is projected) before the wide write.  Off = no kernel.
// --abl-capture: per --ids-file row, the wide READS of its last token, [n_blocks][2][dim] f32 (slot 0 = the mixer read,
// slot 1 = the FFN read; the mix of the residual streams before the RMSNorm) - the layout the ABL2 fitters read
// (xq tools/abl/abl_fit.py, as Glimmer's [L][2][E]).
#pragma once

#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace strata::nemochonk {

struct NcAblFile {
    struct Block {
        int k = 0;               // rank used (0 = off)
        float s0 = 0, s1 = 0;    // strengths: site 0 (mixer), site 1 (FFN)
        std::vector<float> q;    // [dim][k]
    };
    std::vector<Block> blocks;
    std::string summary;
    bool load(const std::string& spec, int n_blocks, int dim, std::string& err);   // spec = FILE[:SCALE]
};

void nc_abl_proj_bf16(__nv_bfloat16* y, int T, int H, const float* Q, int k, float s, cudaStream_t stream);
void nc_abl_read_last(const float* streams, const float* read_param, int T, int H, int R, bool prebaked, float* out,
                      cudaStream_t stream);

}  // namespace strata::nemochonk
