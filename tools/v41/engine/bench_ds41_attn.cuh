#pragma once
#include "ds41_attn_fused.cuh"

namespace ds41_attn {
void reference(Inputs inputs, const half * gathered, float * out, float * lse, int rows, cudaStream_t stream);
void reference_fp64(Inputs inputs, const half * gathered, double * out, int rows, cudaStream_t stream);
void gather_packed(Inputs inputs, uint8_t * out, int rows, cudaStream_t stream);
void unpack(const uint8_t * packed, half * out, int rows, cudaStream_t stream);
void flush(uint32_t * buffer, int words, cudaStream_t stream);
}
