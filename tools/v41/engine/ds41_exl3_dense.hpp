// ds41_exl3_dense.hpp - EXL3 (exllamav3 trellis) dense projections for the DeepSeek-V4.1 dense half (opt-in).
//
// STRATA_DENSE_EXL3=<dir>: <dir>/dense.exl3 holds EXL3 records in the converter-blob format of
// strata/kernels/exl3.hpp (16-byte header {"EXL3", u16 k2, u16 cb, u32 k, u32 n}, suh f16[k], svh f16[n], trellis,
// padded to 256 bytes) and <dir>/dense_exl3.txt lists "<gguf tensor name> <offset> <bytes> <groups>" per line ('#' =
// comment).  A listed tensor is NOT loaded from the GGUF (nor requantized); its matrix products run as an EXL3
// GGML_OP_CUSTOM node on the CUDA backend instead:
//   y = H128( W_hat^T H128(x * suh) ) * svh      (strata::kernels::exl3; the same math as the Qwen4 EXL3 path)
// groups > 1 = a grouped (block-diagonal) projection, records consecutive: attn_output_a is 8 groups of 4096 -> 1024
// (group g = output rows [g*1024, (g+1)*1024) of the checkpoint's wo_a [8192, 4096]); x [k, T, G] -> y [n, T, G].
// Decode / verify columns (T <= STRATA_DENSE_EXL3_GEMV_MAX, default 32) use the grouped GEMV (8 columns a launch, CUDA
// graph safe); longer prompts decode W_hat once per call and run an fp16 cuBLAS GEMM in 512-row blocks.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <map>
#include <string>

struct Ds41Exl3Mat {
    ggml_tensor * blob = nullptr;   ///< I8 [bytes]: the G records, on the dense backend (set by the loader)
    int k = 0, n = 0, k2 = 0, cb = 2, groups = 1;
    bool paired = false;            ///< tiles reordered on the card (strata::kernels::exl3::pair_tiles)
    size_t rec_bytes = 0;           ///< one record's padded size
    size_t file_off = 0, bytes = 0; ///< in dense.exl3
};

struct Ds41Exl3Dense {
    std::string dir;
    std::map<std::string, Ds41Exl3Mat> mats;
    size_t total_bytes = 0;
    /// reads dense_exl3.txt and every record header (shapes, k2, cb; validated)
    bool parse(const std::string & dir, std::string & err);
    /// copies every record from dense.exl3 into its blob tensor (after the backend buffer is allocated)
    bool upload(std::string & err);
    const Ds41Exl3Mat * find(const std::string & name) const {
        const auto it = mats.find(name);
        return it == mats.end() ? nullptr : &it->second;
    }
};

/// The prompt path (more rows than STRATA_DENSE_EXL3_GEMV_MAX) 2 to 3 times faster: int8 products for the wide FFN matrices, fp16 accumulation
/// for the others.  Glimmer 1.5 against BF16: KL 0.1237, exact path 0.1248 (0.1273 with another batch size).  Off by default; call it before
/// ds41_exl3_dense_init.  XOLOTL_EXL3_PROMPT = exact | fp16 | int8 | mixed overrides.
void ds41_exl3_prompt_fast(bool on);

/// Device scratch + cuBLAS handle for `cuda_device` sized for every matrix of `x3` (call once per device at load,
/// outside any CUDA graph capture).  false + err when CUDA is not available.
bool ds41_exl3_dense_init(const Ds41Exl3Dense & x3, int cuda_device, std::string & err);

/// y = W x for an EXL3 matrix: x F32 [k, T] (or [k, T, G] for groups G), contiguous (made so if needed) -> F32 [n, T(, G)]
ggml_tensor * ds41_exl3_mm(ggml_context * c, const Ds41Exl3Mat & m, ggml_tensor * x);
