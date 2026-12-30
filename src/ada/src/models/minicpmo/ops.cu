// src/models/minicpmo/ops.cu - ops.hpp's kernels.
#include "models/minicpmo/ops_kernels.cuh"

namespace xolotl::models::minicpmo::ops {
namespace {

// A few rows: a warp takes one row's one output, the weights read as they lie.
__global__ void row_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b, float* __restrict__ y, int k, int m) {
    const int lane = threadIdx.x & 31, o = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y;
    if (o >= m) return;
    const float4* const a = (const float4*) (x + (size_t) r * k);
    const ushort4* const c = (const ushort4*) (w + (size_t) o * k);
    const auto f = [](unsigned short v) { return __uint_as_float((unsigned) v << 16); };
    float acc = 0.0f;
    for (int i = lane; i < k / 4; i += 32) {
        const float4 p = a[i];
        const ushort4 q = c[i];
        acc = fmaf(p.x, f(q.x), acc);
        acc = fmaf(p.y, f(q.y), acc);
        acc = fmaf(p.z, f(q.z), acc);
        acc = fmaf(p.w, f(q.w), acc);
    }
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, i);
    if (lane == 0) y[(size_t) r * m + o] = acc + (b ? value(b + o) : 0.0f);
}
template <typename E>
struct Plain {   // rows of k values
    const E* p;
    int k;
    bool whole;   // four values lie in one aligned piece
    Plain(const E* at, int width) : p(at), k(width), whole(width % 4 == 0 && (uintptr_t) at % (4 * sizeof(E)) == 0) {}
    __device__ __forceinline__ float operator()(int r, int c) const { return c < k ? value(p + (size_t) r * k + c) : 0.0f; }
    __device__ __forceinline__ float4 four(int r, int c) const {
        if (!whole) return make_float4((*this)(r, c), (*this)(r, c + 1), (*this)(r, c + 2), (*this)(r, c + 3));
        const E* const a = p + (size_t) r * k + c;
        if constexpr (sizeof(E) == 4) {
            return *(const float4*) a;
        } else {
            const ushort4 v = *(const ushort4*) a;
            const auto f = [](const unsigned short& u) { return value((const E*) &u); };
            return make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
        }
    }
};
struct ConvRows {   // the inputs of an output row, picked from the rows of its window
    const float *x, *prev;
    Conv c;
    int before;
    bool whole;   // four columns of a row lie in one aligned piece
    ConvRows(const float* rows, const float* front, const Conv& conv, int n)
        : x(rows), prev(front), c(conv), before(n), whole(conv.in % 4 == 0 && (uintptr_t) rows % 16 == 0 && (uintptr_t) front % 16 == 0) {}
    __device__ __forceinline__ float4 four(int r, int q) const {
        if (!whole) return make_float4((*this)(r, q), (*this)(r, q + 1), (*this)(r, q + 2), (*this)(r, q + 3));
        const int batch = r / c.rows_out, s = c.stride * (r % c.rows_out) - c.pad + c.dilation * (q / c.in), col = q % c.in;
        if (s < 0 && prev) return *(const float4*) (prev + (size_t) (batch * before + (s + c.pad) / c.up) * c.in + col);
        if (s < 0 || s / c.up >= c.rows_in) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return *(const float4*) (x + (size_t) (batch * c.rows_in + s / c.up) * c.in + col);
    }
    __device__ __forceinline__ float operator()(int r, int q) const {
        if (q >= c.in * c.width) return 0.0f;
        const int batch = r / c.rows_out, s = c.stride * (r % c.rows_out) - c.pad + c.dilation * (q / c.in), col = q % c.in;
        if (s < 0) return prev ? prev[(size_t) (batch * before + (s + c.pad) / c.up) * c.in + col] : 0.0f;
        return s / c.up < c.rows_in ? x[(size_t) (batch * c.rows_in + s / c.up) * c.in + col] : 0.0f;
    }
};
struct Behind {   // keys and values of one stream, one behind the other
    static constexpr bool kDistance = false;
    const __half *k, *v;
    int past, stride, width;
    bool causal;
    __device__ __forceinline__ const __half* key(int, int h, int j) const { return k + (size_t) j * stride + h * width; }
    __device__ __forceinline__ const __half* value(int, int h, int j) const { return v + (size_t) j * stride + h * width; }
    __device__ __forceinline__ bool seen(int i, int j) const { return !causal || j <= past + i; }
};

__global__ void conv_rows_kernel(const float* __restrict__ x, float* __restrict__ y, int rows_in, int64_t count, int channels, int width, int stride,
                                 int pad) {
    const int row = channels * width;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < count; i += (int64_t) gridDim.x * 256) {
        const int t = (int) (i / row), at = (int) (i % row), c = at / width, s = stride * t + at % width - pad;
        y[i] = s >= 0 && s < rows_in ? x[(size_t) s * channels + c] : 0.0f;
    }
}

// a block: a row
template <typename W>
__global__ void norm_kernel(const float* x, const W* __restrict__ w, const W* __restrict__ b, float* y, int n, int d, float eps, bool centre) {
    __shared__ float part[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto total = [&](float a) {
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) part[warp] = a;
        __syncthreads();
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += part[i];
        __syncthreads();
        return s;
    };
    for (int r = blockIdx.x; r < n; r += gridDim.x) {
        const float* a = x + (size_t) r * d;
        float mean = 0.0f;
        if (centre) {
            for (int i = threadIdx.x; i < d; i += 256) mean += a[i];
            mean = total(mean) / d;
        }
        float sq = 0.0f;
        for (int i = threadIdx.x; i < d; i += 256) sq = fmaf(a[i] - mean, a[i] - mean, sq);
        const float s = rsqrtf(total(sq) / d + eps);
        for (int i = threadIdx.x; i < d; i += 256) y[(size_t) r * d + i] = (a[i] - mean) * s * value(w + i) + (b ? value(b + i) : 0.0f);
    }
}

struct Activate {
    float* x;
    Act a;
    __device__ void operator()(int64_t i) const {
        const float v = x[i];
        switch (a) {
            case Act::Gelu: x[i] = 0.5f * v * erfcf(-v * 0.70710678118654752f); break;
            case Act::Relu: x[i] = fmaxf(v, 0.0f); break;
            case Act::Silu: x[i] = v / (1.0f + expf(-v)); break;
            case Act::GeluTanh: x[i] = 0.5f * v * (1.0f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v))); break;
            case Act::Mish: x[i] = v * tanhf(v > 20.0f ? v : log1pf(expf(v))); break;
            case Act::Elu: x[i] = v > 0.0f ? v : expm1f(v); break;
            case Act::Leaky10: x[i] = v > 0.0f ? v : 0.1f * v; break;
            case Act::Leaky100: x[i] = v > 0.0f ? v : 0.01f * v; break;
        }
    }
};
template <typename E>
struct Add {
    float* x;
    const E* y;
    __device__ void operator()(int64_t i) const { x[i] += value(y + i); }
};
struct Mul {
    float* x;
    const float* y;
    __device__ void operator()(int64_t i) const { x[i] *= y[i]; }
};
struct ToHalf {
    const float* x;
    __half* y;
    __device__ void operator()(int64_t i) const { y[i] = __float2half(x[i]); }
};
struct Rope {   // i: a pair
    float* x;
    int heads, width;
    int64_t first;
    float theta;
    __device__ void operator()(int64_t i) const {
        const int half = width / 2, j = (int) (i % half);
        const int64_t head = i / half, row = head / heads;
        float* p = x + head * width + j;
        // (the angle in double: a position in the thousands times a frequency near 1 keeps few of FP32's bits)
        double s, c;
        sincos((double) (first + row) * pow((double) theta, -2.0 * j / width), &s, &c);
        const float a = p[0], b = p[half];
        p[0] = a * (float) c - b * (float) s;
        p[half] = b * (float) c + a * (float) s;
    }
};
struct Pool {
    const float* x;
    float* y;
    int d, step;
    __device__ void operator()(int64_t i) const {
        const int64_t r = i / d, c = i % d;
        float s = 0.0f;
        for (int j = 0; j < step; ++j) s += x[(r * step + j) * d + c];
        y[i] = s / step;
    }
};

constexpr int kMaxKeys = 4096;   // the scores of one row and head, in shared memory
// a block: one row's one head
__global__ void attend_kernel(const float* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v, float* __restrict__ y, int past,
                              int n, int heads, int width, bool causal) {
    extern __shared__ float score[];
    __shared__ float part[256];
    const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, stride = heads * width;
    const int keys = causal ? past + r + 1 : past + n;
    const float* a = q + (size_t) r * stride + h * width;
    const float scale = rsqrtf((float) width);
    float top = -INFINITY;
    for (int t = tid; t < keys; t += 256) {
        const __half* b = k + (size_t) t * stride + h * width;
        float s = 0.0f;
        for (int i = 0; i < width; ++i) s = fmaf(a[i], __half2float(b[i]), s);
        score[t] = s * scale;
        top = fmaxf(top, score[t]);
    }
    part[tid] = top;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) part[tid] = fmaxf(part[tid], part[tid + o]);
        __syncthreads();
    }
    top = part[0];
    __syncthreads();
    float sum = 0.0f;
    for (int t = tid; t < keys; t += 256) sum += score[t] = expf(score[t] - top);
    part[tid] = sum;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) part[tid] += part[tid + o];
        __syncthreads();
    }
    const float inv = 1.0f / part[0];
    __syncthreads();
    // a value column each, its keys shared by 256 / width threads
    const int col = tid % width, lanes = 256 / width, lane = tid / width;
    float acc = 0.0f;
    if (lane < lanes)
        for (int t = lane; t < keys; t += lanes) acc = fmaf(score[t], __half2float(v[(size_t) t * stride + h * width + col]), acc);
    part[tid] = acc;
    __syncthreads();
    if (lane == 0) {
        for (int l = 1; l < lanes; ++l) acc += part[l * width + col];
        y[(size_t) r * stride + h * width + col] = acc * inv;
    }
}

template <typename E>
struct Head {   // one head's part of rows of `stride` values
    const E* p;
    int stride, width;
    __device__ __forceinline__ float4 four(int r, int c) const {
        const E* a = p + (size_t) r * stride + c;
        return make_float4(value(a), value(a + 1), value(a + 2), value(a + 3));
    }
};
struct HeadColumns {   // the same turned over: a row for each of the head's columns, `keys` long
    const Half* p;
    int stride, keys;
    __device__ __forceinline__ float4 four(int o, int c) const {
        const Half* a = p + (size_t) c * stride + o;
        const auto at = [&](int i) { return c + i < keys ? value(a + (size_t) i * stride) : 0.0f; };
        return make_float4(at(0), at(1), at(2), at(3));
    }
};
/// Rows of n values, each to its softmax of `scale` times them.
__global__ void softmax_kernel(float* __restrict__ x, int n, float scale) {
    float* const a = x + (size_t) (blockIdx.x * 4 + (threadIdx.x >> 5)) * n;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x * 4 + (threadIdx.x >> 5) >= (unsigned) n) return;
    float top = -INFINITY, sum = 0.0f;
    for (int j = lane; j < n; j += 32) top = fmaxf(top, a[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    for (int j = lane; j < n; j += 32) sum += expf((a[j] - top) * scale);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    for (int j = lane; j < n; j += 32) a[j] = expf((a[j] - top) * scale) / sum;
}
}  // namespace

void linear(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n, int k, int m, void* stream) {
    if (n <= 4 && k % 4 == 0) row_kernel<<<dim3((m + 7) / 8, n), 256, 0, (cudaStream_t) stream>>>(x, w, b, y, k, m);
    else tile_product<true>(Plain<float>(x, k), Plain<uint16_t>(w, k), b, y, n, k, m, stream);
    check("linear");
}
void conv_rows(const float* x, float* y, int rows_in, int rows_out, int channels, int width, int stride, int pad, void* stream) {
    const int64_t count = (int64_t) rows_out * channels * width;
    conv_rows_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(x, y, rows_in, count, channels, width, stride, pad);
    check("conv_rows");
}
namespace {
template <typename W>
void run_conv(const float* x, const float* prev, const W* w, const W* b, float* y, const Conv& c, void* stream) {
    const int k = c.width * c.in;
    tile_product<std::is_same_v<W, uint16_t>>(ConvRows(x, prev, c, c.pad / c.up), Plain<W>(w, k), b, y, c.batches * c.rows_out, k, c.out, stream);
    check("conv");
}
template <typename W>
void run_norm(const float* x, const W* w, const W* b, float* y, int n, int d, float eps, void* stream) {
    norm_kernel<<<blocks(n, 1), 256, 0, (cudaStream_t) stream>>>(x, w, b, y, n, d, eps, true);
    check("layer_norm");
}
}  // namespace
void conv(const float* x, const float* prev, const Half* w, const Half* b, float* y, const Conv& c, void* stream) { run_conv(x, prev, w, b, y, c, stream); }
void conv(const float* x, const float* prev, const float* w, const float* b, float* y, const Conv& c, void* stream) { run_conv(x, prev, w, b, y, c, stream); }
void layer_norm(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n, int d, float eps, void* stream) { run_norm(x, w, b, y, n, d, eps, stream); }
void layer_norm(const float* x, const Half* w, const Half* b, float* y, int n, int d, float eps, void* stream) { run_norm(x, w, b, y, n, d, eps, stream); }
void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int d, float eps, void* stream) { run_norm(x, w, b, y, n, d, eps, stream); }
void rms_norm(const float* x, const uint16_t* w, float* y, int n, int d, float eps, void* stream) {
    norm_kernel<<<blocks(n, 1), 256, 0, (cudaStream_t) stream>>>(x, w, (const uint16_t*) nullptr, y, n, d, eps, false);
    check("rms_norm");
}
void activate(float* x, int64_t count, Act a, void* stream) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, Activate{x, a});
    check("activate");
}
void add(float* x, const float* y, int64_t count, void* stream) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, Add<float>{x, y});
    check("add");
}
void add(float* x, const uint16_t* y, int64_t count, void* stream) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, Add<uint16_t>{x, y});
    check("add");
}
void mul(float* x, const float* y, int64_t count, void* stream) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, Mul{x, y});
    check("mul");
}
void rope(float* x, int n, int heads, int width, int64_t first, float theta, void* stream) {
    const int64_t pairs = (int64_t) n * heads * (width / 2);
    each_kernel<<<blocks(pairs, 256), 256, 0, (cudaStream_t) stream>>>(pairs, Rope{x, heads, width, first, theta});
    check("rope");
}
void to_half(const float* x, uint16_t* y, int64_t count, void* stream) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, ToHalf{x, (__half*) y});
    check("to_half");
}
void attend(const float* q, const uint16_t* k, const uint16_t* v, float* y, int n, int past, int heads, int width, bool causal, void* stream) {
    if (past + n > kMaxKeys || width > 256) throw std::runtime_error("minicpmo attend: " + std::to_string(past + n) + " keys");
    if (grouped(n, past + n, width, false))
        group_attention(q, Behind{(const __half*) k, (const __half*) v, past, heads * width, width, causal}, y, 1, n, past + n, heads, width, stream);
    else
        attend_kernel<<<dim3(n, heads), 256, (size_t) (past + n) * sizeof(float), (cudaStream_t) stream>>>(q, (const __half*) k, (const __half*) v, y, past, n, heads, width, causal);
    check("attend");
}
void attend_all(const float* q, const uint16_t* k, const uint16_t* v, float* scores, float* y, int n, int heads, int width, void* stream) {
    const int stride = heads * width;
    for (int h = 0; h < heads; ++h) {
        const size_t at = (size_t) h * width;
        tile_product<false>(Head<float>{q + at, stride, width}, Head<Half>{(const Half*) k + at, stride, width}, (const float*) nullptr, scores, n, width, n, stream);
        softmax_kernel<<<(unsigned) ((n + 3) / 4), 128, 0, (cudaStream_t) stream>>>(scores, n, 1.0f / sqrtf((float) width));
        tile_product<false>(Plain<float>(scores, n), HeadColumns{(const Half*) v + at, stride, n}, (const float*) nullptr, y + at, n, n, width, stream, stride);
    }
    check("attend_all");
}
void pool(const float* x, float* y, int rows_out, int d, int step, void* stream) {
    const int64_t count = (int64_t) rows_out * d;
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, Pool{x, y, d, step});
    check("pool");
}

}  // namespace xolotl::models::minicpmo::ops
