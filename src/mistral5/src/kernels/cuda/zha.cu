// Shared ZHA variant. A zero reference query gives the uniform softmax summary (mean K,V,
// log mass log(64)). Refine the highest scoring chunk in each group, retaining the other
// summaries in the softmax. All indices come from device positions for graph replay.
#include "xolotl/kernels/zha.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <stdexcept>

namespace xolotl::zha {
Cache::~Cache() {
    if (stage_) cudaFree(stage_);
    if (host_) cudaFreeHost(host_);
}
bool Cache::init(bool ink, int heads, int slots, int layers, int64_t context, uint64_t available, std::string& err) {
    if (context < 1024 || context > (1 << 20) || heads <= 0 || heads > 8 || layers <= 0 || slots < layers || host_) {
        err = "ZHA requires 1024..1048576 positions and up to 8 KV heads";
        return false;
    }
    const uint64_t bytes = 2ull * layers * context * row_bytes(ink, heads);
    if (bytes > available || cudaHostAlloc(&host_, bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &mapped_, host_, 0) != cudaSuccess ||
        cudaMalloc((void**) &stage_, scratch_bytes(ink, heads, layers)) != cudaSuccess ||
        cudaMemset(stage_, 0xff, scratch_bytes(ink, heads, layers)) != cudaSuccess) {
        cudaGetLastError();
        err = "ZHA needs " + std::to_string(bytes >> 20) + " MiB of pinned RAM and its GPU staging buffers";
        return false;
    }
    layers_.resize(slots);
    ink_ = ink;
    heads_ = heads;
    count_ = layers;
    ctx_ = context;
    return true;
}

Layer& Cache::bind(int slot, void* ks, void* vs, int step) {
    Layer& a = layers_.at(slot);
    if (a.k || next_ >= count_) throw std::logic_error("duplicate ZHA slot");
    const int row = row_bytes(ink_, heads_);
    const int64_t span = ink_ ? ctx_ * row : row;
    a.k = mapped_ + 2 * span * next_++;
    a.v = a.k + span;
    a.stride = ink_ ? row : 2 * count_ * row;
    a.ks = static_cast<uint8_t*>(ks);
    a.vs = static_cast<uint8_t*>(vs);
    a.summary_stride = step * chunk;
    a.heads = heads_;
    a.ink = ink_;
    a.row = row;
    a.stage = stage_;
    a.tail = stage_ + scratch_bytes(ink_, heads_, next_ - 1);
    a.tags = reinterpret_cast<int*>(a.tail + 2 * ring * row);
    return a;
}

namespace {
constexpr int warps = 8, group = 16;
__device__ float4 read_row(const Layer& a, const uint8_t* row, int h, int lane) {
    const int off = a.ink ? h * 144 : h * 128;
    const int sc = a.ink ? off + 128 : a.heads * 128 + h * 4;
    const float d = __half2float(reinterpret_cast<const __half*>(row + sc)[lane >> 4]);
    const char4 x = reinterpret_cast<const char4*>(row + off)[lane];
    return make_float4(x.x*d, x.y*d, x.z*d, x.w*d);
}
__device__ float4 add(float4 a, float4 b, float w) {
    return make_float4(a.x+b.x*w, a.y+b.y*w, a.z+b.z*w, a.w+b.w*w);
}
__device__ float dot(float4 a, float4 b) {
    float s = a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
    return __shfl_sync(0xffffffff, s, 0);
}
// Reuse a single staging allocation across layers. Only the causal recent tail and this call's
// new rows are staged. A checkpoint restore rebuilds completed summaries directly from the leaves.
__global__ void stage_rows(Layer a, const int32_t* pos, int rows) {
    const int start = max(0, (pos[0] + 1 - recent) / chunk) * chunk;
    const int i = start + blockIdx.x;
    if (i >= pos[0] + rows) return;
    const int row = a.row;
    const int slot = i % ring;
    const bool hit = i < pos[0] && a.tags[slot] == i;
    for (int j = threadIdx.x; j < 2 * row / 16; j += blockDim.x) {
        const auto* src = (j < row/16 ? a.k : a.v) + int64_t(i) * a.stride;
        reinterpret_cast<uint4*>(a.stage + size_t(i - start) * 2 * row)[j] =
            hit ? reinterpret_cast<const uint4*>(a.tail + slot * 2 * row)[j] : reinterpret_cast<const uint4*>(src)[j % (row/16)];
    }
}
// The prior tail is consumed before any row can overwrite it, even on a large prompt or rewind.
__global__ void remember(Layer a, const int32_t* pos, int rows) {
    const int start = max(0, (pos[0] + 1 - recent) / chunk) * chunk;
    const int i = pos[0] + max(0, rows - ring) + blockIdx.x;
    const int slot = i % ring;
    for (int j = threadIdx.x; j < a.row / 8; j += blockDim.x)
        reinterpret_cast<uint4*>(a.tail + slot * 2 * a.row)[j] =
            reinterpret_cast<const uint4*>(a.stage + size_t(i - start) * 2 * a.row)[j];
    if (threadIdx.x == 0) a.tags[slot] = i;
}
__global__ void summarize(Layer a, const int32_t* pos, int rows) {
    const int first = pos ? pos[0] : 0;
    const int c = first / chunk + blockIdx.x;
    if ((c + 1) * chunk > first + rows) return;
    const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool value = blockIdx.y != 0;
    const uint8_t* src = value ? a.v : a.k;
    float4 x{};
    for (int t = 0; t < chunk; ++t)
        x = add(x, read_row(a, src + int64_t(c * chunk + t) * a.stride, h, lane), 1.f / chunk);
    auto* dst = reinterpret_cast<__half*>((value ? a.vs : a.ks) + size_t(c) * a.summary_stride) + h * 128 + lane * 4;
    dst[0] = __float2half(x.x); dst[1] = __float2half(x.y);
    dst[2] = __float2half(x.z); dst[3] = __float2half(x.w);
}
__device__ float4 summary(const uint8_t* base, int step, int c, int h, int lane) {
    const auto* p = reinterpret_cast<const __half*>(base + size_t(c) * step) + h * 128 + lane * 4;
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}
struct Sum {
    float m = -INFINITY, l = 0.f;
    float4 v{};
    __device__ void push(float score, float4 x, float count = 1.f) {
        const float top = fmaxf(m, score);
        const float old = __expf(m - top), w = __expf(score - top);
        v = add(add(float4{}, v, old), x, w);
        l = l * old + count * w;
        m = top;
    }
};
__global__ void attend_rows(Layer a, Query b) {
    const int r = blockIdx.x, head = blockIdx.y, h = head / (b.heads / a.heads);
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int qh = r * b.heads + head, pos = b.pos[r];
    const int first = max(0, (b.pos[0] + 1 - recent) / chunk) * chunk;
    const int far = max(0, (pos + 1 - recent) / chunk);
    const int row = a.row;
    const float4 q = reinterpret_cast<const float4*>(b.q + qh * 128)[lane];
    Sum s;
    for (int i = far * chunk + w; i <= pos; i += warps) {
        const uint8_t* kv = a.stage + size_t(i - first) * 2 * row;
        float score = dot(q, read_row(a, kv, h, lane)) * b.scale;
        if (b.rel && pos - i < 1024) {
            float bias = lane < 16 ? b.rel[qh * 16 + lane] * b.table[lane * 1024 + pos - i] : 0.f;
            for (int d = 8; d; d >>= 1) bias += __shfl_down_sync(0xffffffff, bias, d);
            score += __shfl_sync(0xffffffff, bias, 0);
        }
        s.push(score, read_row(a, kv + row, h, lane));
    }
    for (int begin = w * group; begin < far; begin += warps * group) {
        int best = -1;
        float top = -INFINITY;
        for (int i = begin; i < min(far, begin + group); ++i) {
            const float score = dot(q, summary(a.ks, a.summary_stride, i, h, lane)) * b.scale;
            const bool win = best < 0 || score > top;
            const int other = win ? best : i;
            if (other >= 0)
                s.push((win ? top : score) + 4.15888308336f, summary(a.vs, a.summary_stride, other, h, lane));
            if (win) { top = score; best = i; }
        }
        for (int j = 0; j < chunk; ++j) {
            const int64_t off = int64_t(best * chunk + j) * a.stride;
            s.push(dot(q, read_row(a, a.k + off, h, lane)) * b.scale, read_row(a, a.v + off, h, lane));
        }
    }
    __shared__ float4 partial[warps][32];
    __shared__ float2 stats[warps];
    partial[w][lane] = s.v;
    if (!lane) stats[w] = make_float2(s.m, s.l);
    __syncthreads();
    if (w) return;
    if (b.sink) s.push(b.sink[qh], float4{});
    for (int i = 1; i < warps; ++i)
        if (stats[i].y > 0) s.push(stats[i].x, partial[i][lane], stats[i].y);
    float vals[] = {s.v.x, s.v.y, s.v.z, s.v.w};
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i, idx = qh * 128 + d;
        float v = vals[i] / s.l;
        if (b.gate) v /= 1.f + expf(-b.gate[r * b.ld + head * 128 + d]);
        if (b.bf16) static_cast<__nv_bfloat16*>(b.bf16)[idx] = __float2bfloat16(v);
        else b.out[idx] = v;
    }
}
}  // namespace

void Cache::rebuild(int64_t positions, void* stream) const {
    if (positions < 0 || positions > ctx_) return;
    for (const Layer& a : layers_) {
        if (!a.k) continue;
        cudaMemsetAsync(a.tags, 0xff, ring * sizeof(int), (cudaStream_t)stream);
        if (positions >= chunk)
            summarize<<<dim3(unsigned(positions / chunk), 2), 32 * heads_, 0, (cudaStream_t)stream>>>(a, nullptr, int(positions));
    }
}
void attend(const Layer& a, Query q, int rows, void* stream) {
    if (rows <= 0 || rows > max_rows) throw std::runtime_error("invalid ZHA row count");
    const auto st = (cudaStream_t)stream;
    stage_rows<<<rows + recent + chunk, 128, 0, st>>>(a, q.pos, rows);
    remember<<<rows < ring ? rows : ring, 128, 0, st>>>(a, q.pos, rows);
    summarize<<<dim3(rows / chunk + 1, 2), 32 * a.heads, 0, st>>>(a, q.pos, rows);
    attend_rows<<<dim3(rows, q.heads), warps * 32, 0, st>>>(a, q);
}
}  // namespace xolotl::zha
