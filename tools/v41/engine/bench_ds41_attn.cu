#include "bench_ds41_attn.cuh"
#include "ds41_attn_decode.cuh"

#include <math_constants.h>

namespace ds41_attn {
namespace {
// Independent scalar softmax and dot products. Fixture values in the
// gathered cache are exactly representable as half, including BF16 window rows.
template<typename Real>
__global__ void reference_kernel(Inputs in, const half * kv, Real * out, float * lse) {
    const int query = blockIdx.x;
    const int head = blockIdx.y;
    const int thread = threadIdx.x;
    const int output_row = query * heads + head;
    const float * q = in.q + output_row * width;
    kv += query * padded * width;
    __shared__ Real logits[candidates], norm;
    for (int j = thread; j < candidates; j += blockDim.x) {
        Real dot = 0;
        const float mask = __half2float(in.mask[query * padded + j]);
        if (mask != -CUDART_INF_F) {
            for (int d = 0; d < width; ++d) dot = fma(Real(q[d]), Real(__half2float(kv[j * width + d])), dot);
        }
        logits[j] = dot * Real(0.044194173824159220275) + mask;
    }
    __syncthreads();
    if (thread == 0) {
        Real maximum = in.sinks[head];
        for (int j = 0; j < candidates; ++j) maximum = fmax(maximum, logits[j]);
        norm = exp(Real(in.sinks[head]) - maximum);
        for (int j = 0; j < candidates; ++j) {
            logits[j] = exp(logits[j] - maximum);
            norm += logits[j];
        }
        if (lse) lse[output_row] = float(maximum + log(norm));
    }
    __syncthreads();
    for (int d = thread; d < width; d += blockDim.x) {
        Real sum = 0;
        for (int j = 0; j < candidates; ++j) sum = fma(logits[j], Real(__half2float(kv[j * width + d])), sum);
        out[output_row * width + d] = sum / norm;
    }
}

__global__ void packed_kernel(Inputs in, uint8_t * out) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int row = blockIdx.y * selected + j;
    const auto * src = reinterpret_cast<const uint32_t *>(in.packed + in.compressed_ids[row] * packed_bytes);
    auto * dst = reinterpret_cast<uint32_t *>(out + row * packed_bytes);
    for (int i = threadIdx.x; i < packed_bytes / 4; i += 32) dst[i] = src[i];
}

__global__ void unpack_kernel(const uint8_t * packed, half * out) {
    const int row = blockIdx.y * selected + blockIdx.x * blockDim.y + threadIdx.y;
    decode(packed + row * packed_bytes, out + row * width, threadIdx.x);
}

__global__ void flush_kernel(uint32_t * buffer, int words) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += blockDim.x * gridDim.x) {
        buffer[i] += 1;
    }
}
}

void reference(Inputs in, const half * gathered, float * out, float * lse, int rows, cudaStream_t stream) {
    reference_kernel<<<dim3(rows, heads), 128, 0, stream>>>(in, gathered, out, lse);
}
void reference_fp64(Inputs in, const half * gathered, double * out, int rows, cudaStream_t stream) {
    reference_kernel<<<dim3(rows, heads), 128, 0, stream>>>(in, gathered, out, nullptr);
}

void gather_packed(Inputs in, uint8_t * out, int rows, cudaStream_t stream) {
    packed_kernel<<<dim3(selected / 4, rows), dim3(32, 4), 0, stream>>>(in, out);
}
void unpack(const uint8_t * packed, half * out, int rows, cudaStream_t stream) {
    unpack_kernel<<<dim3(selected / 4, rows), dim3(32, 4), 0, stream>>>(packed, out);
}
void flush(uint32_t * buffer, int words, cudaStream_t stream) {
    flush_kernel<<<1024, 256, 0, stream>>>(buffer, words);
}
}
