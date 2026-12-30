// src/models/minicpmo/vocoder_ops.cu - vocoder_ops.hpp's kernels.
#include "models/minicpmo/vocoder_ops.hpp"

#include "models/minicpmo/ops_kernels.cuh"

namespace xolotl::models::minicpmo::ops {
namespace {

constexpr int kSamples = 480, kSines = 9, kPoints = 16, kStep = 4;

struct GatedAdd {
    float* x;
    const float *y, *gate;
    int d;
    __device__ void operator()(int64_t i) const { x[i] = fmaf(y[i], gate[i % d], x[i]); }
};
struct Sum {
    const float *x, *y;
    float* out;
    __device__ void operator()(int64_t i) const { out[i] = x[i] + y[i]; }
};
struct Scale {
    float* x;
    float f;
    __device__ void operator()(int64_t i) const { x[i] *= f; }
};
struct FlowInput {
    const float *x, *mu, *speaker, *cond;
    float* y;
    int n, bins;
    __device__ void operator()(int64_t i) const {
        const int row = (int) (i / (4 * bins)), at = (int) (i % (4 * bins)), part = at / bins, c = at % bins, t = row % n;
        float v = 0.0f;
        if (part == 0)
            v = x[t * bins + c];
        else if (row < n)
            v = part == 1 ? mu[t * bins + c] : part == 2 ? speaker[c] : cond ? cond[t * bins + c] : 0.0f;
        y[i] = v;
    }
};
struct FlowStep {
    float* x;
    const float* v;
    int64_t count;
    float dt;
    __device__ void operator()(int64_t i) const { x[i] += dt * (1.7f * v[i] - 0.7f * v[i + count]); }
};
struct PutRows {
    const float* x;
    const int32_t* at;
    __half* cells;
    int n, d;
    int64_t between;
    __device__ void operator()(int64_t i) const {
        const int64_t r = i / d;
        cells[r / n * between + (int64_t) at[r % n] * d + i % d] = __float2half(x[i]);
    }
};
struct KeepTail {
    const float* x;
    float* tail;
    int n, keep, d;
    __device__ void operator()(int64_t i) const {
        const int64_t b = i / (keep * d), at = i % (keep * d);
        tail[i] = x[(b * n + n - keep) * d + at];
    }
};
struct Snake {
    const float *x, *alpha;
    float* y;
    int d;
    __device__ void operator()(int64_t i) const {
        const float a = alpha[i % d], s = sinf(x[i] * a);
        y[i] = x[i] + s * s / (a + 1e-9f);
    }
};
struct Excite {
    const float *sines, *voiced, *mix, *bias;
    int64_t first;
    float* y;
    __device__ void operator()(int64_t i) const {
        const int f = (int) (i / kSamples);
        const float on = voiced[f], amp = on > 0.0f ? 0.003f : 0.1f / 3.0f;
        float v = *bias;
        for (int h = 0; h < kSines; ++h) {
            const float r = (float) noise((1ull << 40) + (uint64_t) ((first * kSamples + i) * kSines + h));
            v += mix[h] * (sines[f * kSines + h] * 0.1f * on + amp * r);
        }
        y[i] = tanhf(v);
    }
};
__device__ __forceinline__ float window(int n) { return 0.5f - 0.5f * cospif(n / 8.0f); }
struct Transform {
    const float* x;
    float* y;
    int samples;
    __device__ void operator()(int64_t i) const {
        const int row = (int) (i / (2 * kSines)), col = (int) (i % (2 * kSines)), k = col % kSines;
        float v = 0.0f;
        for (int n = 0; n < kPoints; ++n) {
            int s = row * kStep - kPoints / 2 + n;
            if (s < 0) s = -s;
            if (s >= samples) s = 2 * (samples - 1) - s;
            const float a = (float) (k * n % kPoints) / 8.0f;
            v += x[s] * window(n) * (col < kSines ? cospif(a) : -sinpif(a));
        }
        y[i] = v;
    }
};
struct Inverse {
    const float* x;
    float* y;
    int rows;
    float limit;
    __device__ void operator()(int64_t i) const {
        const int at = (int) i + kPoints / 2;
        float v = 0.0f, over = 0.0f;
        for (int row = max(0, (at - kPoints + kStep) / kStep); row < rows && row * kStep <= at; ++row) {
            const int n = at - row * kStep;
            if (n >= kPoints) continue;
            const float* r = x + (size_t) row * 2 * kSines;
            float s = 0.0f;
            for (int k = 0; k < kSines; ++k) {
                const float mag = fminf(expf(r[k]), 100.0f), phase = sinf(r[kSines + k]), a = (float) (k * n % kPoints) / 8.0f;
                float sp, cp;
                sincosf(phase, &sp, &cp);
                // (the two ends stand once and have no imaginary part)
                s += k == 0 || k == kSines - 1 ? mag * cp * cospif(a) : 2.0f * mag * (cp * cospif(a) - sp * sinpif(a));
            }
            const float w = window(n);
            v += s / kPoints * w;
            over += w * w;
        }
        y[i] = fminf(fmaxf(v / over, -limit), limit);
    }
};

template <typename F>
void each(int64_t count, F f, void* stream, const char* what) {
    each_kernel<<<blocks(count, 256), 256, 0, (cudaStream_t) stream>>>(count, f);
    check(what);
}

template <bool D>
struct Placed {   // keys and values that lie in two places (Cells), their positions as distances when D
    static constexpr bool kDistance = D;
    Cells c;
    Distance d;
    int stride, width;
    __device__ __forceinline__ const __half* at(const uint16_t* fixed, const uint16_t* live, int batch, int h, int j) const {
        const int i = c.at[j];
        return i >= 0 ? (const __half*) live + batch * c.live_between + (size_t) i * stride + h * width
                      : (const __half*) fixed + batch * c.fixed_between + (size_t) ~i * stride + h * width;
    }
    __device__ __forceinline__ const __half* key(int batch, int h, int j) const { return at(c.fixed_k, c.live_k, batch, h, j); }
    __device__ __forceinline__ const __half* value(int batch, int h, int j) const { return at(c.fixed_v, c.live_v, batch, h, j); }
    __device__ __forceinline__ bool seen(int, int) const { return true; }
    __device__ __forceinline__ float u(int h, int z) const { return ops::value(d.u + h * width + z); }
    __device__ __forceinline__ float v(int h, int z) const { return ops::value(d.v + h * width + z); }
    // (key j is past + i - j away from row i: `e` is i - j)
    __device__ __forceinline__ bool has(int e, int n, int keys) const { return e < n && e > -keys; }
    __device__ __forceinline__ const __half* far(int h, int e) const { return (const __half*) d.table + (int64_t) (d.past + e) * stride + h * width; }
};

constexpr int kMaxKeys = 4096;   // the scores of one row and head, in shared memory
// a block: one row's one head
__global__ void cells_kernel(const float* __restrict__ q, Cells c, Distance d, float* __restrict__ y, int n, int heads, int width) {
    extern __shared__ float score[];
    __shared__ float part[256];
    const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, stride = heads * width, batch = r / n, i = r % n;
    const __half *k0 = (const __half*) c.fixed_k + batch * c.fixed_between + h * width, *k1 = (const __half*) c.live_k + batch * c.live_between + h * width;
    const __half *v0 = (const __half*) c.fixed_v + batch * c.fixed_between + h * width, *v1 = (const __half*) c.live_v + batch * c.live_between + h * width;
    const float* a = q + (size_t) r * stride + h * width;
    const float inv_scale = rsqrtf((float) width);
    float top = -INFINITY;
    for (int t = tid; t < c.keys; t += 256) {
        const int at = c.at[t];
        const __half* b = at >= 0 ? k1 + (size_t) at * stride : k0 + (size_t) ~at * stride;
        float s = 0.0f;
        if (d.table) {
            const __half* p = (const __half*) d.table + (int64_t) (d.past + i - t) * stride + h * width;
            for (int z = 0; z < width; ++z)
                s += (a[z] + value(d.u + h * width + z)) * __half2float(b[z]) + (a[z] + value(d.v + h * width + z)) * __half2float(p[z]);
        } else {
            for (int z = 0; z < width; ++z) s = fmaf(a[z], __half2float(b[z]), s);
        }
        score[t] = s * inv_scale;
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
    for (int t = tid; t < c.keys; t += 256) sum += score[t] = expf(score[t] - top);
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
    for (int t = lane; t < c.keys && lane < lanes; t += lanes) {
        const int at = c.at[t];
        acc = fmaf(score[t], __half2float(at >= 0 ? v1[(size_t) at * stride + col] : v0[(size_t) ~at * stride + col]), acc);
    }
    part[tid] = acc;
    __syncthreads();
    if (lane == 0) {
        for (int l = 1; l < lanes; ++l) acc += part[l * width + col];
        y[(size_t) r * stride + h * width + col] = acc * inv;
    }
}

}  // namespace

void gated_add(float* x, const float* y, const float* gate, int n, int d, void* stream) { each((int64_t) n * d, GatedAdd{x, y, gate, d}, stream, "gated_add"); }
void sum(const float* x, const float* y, float* out, int64_t count, void* stream) { each(count, Sum{x, y, out}, stream, "sum"); }
void scale(float* x, float factor, int64_t count, void* stream) { each(count, Scale{x, factor}, stream, "scale"); }
void flow_input(const float* x, const float* mu, const float* speaker, const float* cond, float* y, int n, int bins, void* stream) {
    each((int64_t) 2 * n * 4 * bins, FlowInput{x, mu, speaker, cond, y, n, bins}, stream, "flow_input");
}
void flow_step(float* x, const float* v, int64_t count, float dt, void* stream) { each(count, FlowStep{x, v, count, dt}, stream, "flow_step"); }
void put_rows(const float* x, const int32_t* at, uint16_t* cells, int batches, int n, int d, int64_t between, void* stream) {
    each((int64_t) batches * n * d, PutRows{x, at, (__half*) cells, n, d, between}, stream, "put_rows");
}
void attend_cells(const float* q, const Cells& c, const Distance& d, float* y, int batches, int n, int heads, int width, void* stream) {
    if (c.keys > kMaxKeys || width > 256) throw std::runtime_error("minicpmo attend_cells: " + std::to_string(c.keys) + " keys");
    if (grouped(n, c.keys, width, d.table != nullptr)) {
        if (d.table) group_attention(q, Placed<true>{c, d, heads * width, width}, y, batches, n, c.keys, heads, width, stream);
        else group_attention(q, Placed<false>{c, d, heads * width, width}, y, batches, n, c.keys, heads, width, stream);
        return check("attend_cells");
    }
    cells_kernel<<<dim3(batches * n, heads), 256, (size_t) c.keys * sizeof(float), (cudaStream_t) stream>>>(q, c, d, y, n, heads, width);
    check("attend_cells");
}
void keep_tail(const float* x, float* tail, int batches, int n, int keep, int d, void* stream) {
    each((int64_t) batches * keep * d, KeepTail{x, tail, n, keep, d}, stream, "keep_tail");
}
void snake(const float* x, const float* alpha, float* y, int n, int d, void* stream) { each((int64_t) n * d, Snake{x, alpha, y, d}, stream, "snake"); }
void excite(const float* sines, const float* voiced, const float* mix, const float* bias, int64_t first_frame, float* y, int n, void* stream) {
    each((int64_t) n * kSamples, Excite{sines, voiced, mix, bias, first_frame, y}, stream, "excite");
}
void transform(const float* x, float* y, int samples, int rows, void* stream) {
    each((int64_t) rows * 2 * kSines, Transform{x, y, samples}, stream, "transform");
}
void inverse(const float* x, float* y, int rows, float limit, void* stream) {
    each((int64_t) (rows - 1) * kStep, Inverse{x, y, rows, limit}, stream, "inverse");
}

}  // namespace xolotl::models::minicpmo::ops
