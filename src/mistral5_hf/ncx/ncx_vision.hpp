// ncx_vision.hpp - Pixtral vision encoder for the NemoChonk Vision pack (NemoChonk-Nano-95B-A7B-Vision.strata).
//
// Mirrors encode_images() of nemochonk_engine_v31.py: patch_conv 14x14/14 -> ln_pre RMSNorm -> 30 x (pre-norm attention
// with 2D RoPE, 16 heads x 128 + SwiGLU FFN 6144) -> pre_mm_projector_norm -> 2x2 patch merger -> adapter
// w_in -> gelu(tanh) -> w_out. Output: [n_tokens, 3072] bf16 rows that replace the [IMG] token embeddings
// (n_tokens = (h/28)*(w/28), row-major over the merged grid; the caller inserts [IMG_BREAK] after every grid row and
// [IMG_END] at the end).
//
// Two paths computing the same function:
//   GPU: S8_K weights stay in VRAM in the pack's encoding (262 B / 256 weights), decoded (+inverse FWHT128) per matrix
//        into one scratch and applied with cuBLAS; attention with cuBLAS batched GEMMs + a softmax kernel.
//   CPU: S8_K weights kept as int8 + scales in RAM in a 16-row packed layout, multithreaded AVX2/FMA GEMM
//        (the FWHT128 is applied to the activations: W x = W' (H x)); BF16 weights packed as fp32.
// Precision: this 30-layer encoder amplifies bf16 activation rounding a lot (the reference run in bf16 differs from
// the same reference in fp32 by token cos mean 0.986, min 0.37; torch-CUDA vs torch-CPU bf16: mean 0.994, min 0.85).
// So the default keeps activations and GEMMs in fp32 on both paths: token cos vs the fp32 reference >= 0.99998.
// Faster GPU options: TF32 GEMMs (1.8x, token cos >= 0.999 at 96 tokens, 0.990 at 384) and bf16 (3.2x, reference
// rounding points, noise as large as the reference's own).
// Policy (owner): cards with < 24 GB VRAM run it on the CPU, >= 24 GB (and UMA devices) on the GPU; a flag overrides
// (ncx_vision_pick_gpu).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct NcxVisionImpl;

struct NcxVision {
    NcxVision();
    ~NcxVision();
    NcxVision(const NcxVision&) = delete;
    NcxVision& operator=(const NcxVision&) = delete;

    // knobs (set before load)
    int cuda_device = 0;  // GPU path
    int threads = 0;      // CPU path worker threads (0 = all hardware threads)
    // true (default): fp32 activations (weights exact from the pack). false: bf16 activations rounded where the
    // reference rounds them (reference numerics, fastest on the GPU, but ~1% token-cos noise, see above).
    bool fp32_activations = true;
    // GPU + fp32_activations: TF32 tensor-core GEMMs (1.8x faster than exact fp32, a little noisier, see above).
    bool allow_tf32 = false;

    bool load(const std::string& vision_pack, bool use_gpu, std::string& err);
    // rgb_chw_normalized: [3, h, w] float, already normalised; h, w multiples of 28.
    // out_bf16: n_tokens*3072 bf16 bit patterns; grid_h = h/28, grid_w = w/28 (merged grid).
    bool encode(const float* rgb_chw_normalized, int h, int w, std::vector<uint16_t>& out_bf16, int& grid_h, int& grid_w,
                std::string& err);
    size_t vram_bytes() const;  // weights + scratch held on the GPU
    size_t ram_bytes() const;   // weights + scratch held in host RAM
    bool on_gpu() const;
    // per-stage times (ms) of the last encode: [0] patch+ln_pre, [1] 30 layers, [2] merger+adapter, [3] total
    double last_ms[4] = {0, 0, 0, 0};

    std::unique_ptr<NcxVisionImpl> impl;
};

// Owner rule: GPU when the device has >= 24 GB (cards sold as 24 GB report ~23.5 GiB, so the cut is 22 GiB) or is an
// integrated/UMA device; otherwise CPU. mode: "auto" (default), "gpu", "cpu".
bool ncx_vision_pick_gpu(const std::string& mode, int cuda_device, std::string* why = nullptr);

// Load an image file (PNG/JPEG/BMP/... via stb_image), composite alpha on white, resize (bicubic, PIL-style
// antialiased support when shrinking) to target_h x target_w and normalise with the Pixtral/CLIP mean/std.
// target_h/target_w <= 0: keep the aspect, shrink so the longer side <= max_side (1540), round each side up to a
// multiple of 28 (mistral_common ImageEncoder rule). chw receives [3, H, W]; out_h/out_w the final size.
bool ncx_load_image_rgb(const std::string& path, int target_h, int target_w, std::vector<float>& chw,
                        int* out_h = nullptr, int* out_w = nullptr, int max_side = 1540);

// "avx512" | "avx2" | "scalar": the kernel set the CPU path uses on this machine (env NCXV_NO_AVX512=1 skips AVX-512)
const char* ncx_vision_cpu_isa();

// Prompt tokens of one image in the mistral_common layout: each of the grid_h rows is grid_w x [IMG] (10) followed by
// [IMG_BREAK] (12), and the very last token is [IMG_END] (13) instead of the last [IMG_BREAK]; grid_h*(grid_w+1) tokens.
// emb_row[t] = the encoder output row that replaces token t's embedding, or -1 ([IMG_BREAK] / [IMG_END] keep their
// normal token embedding).
void ncx_vision_image_tokens(int grid_h, int grid_w, std::vector<int>& ids, std::vector<int>& emb_row);
