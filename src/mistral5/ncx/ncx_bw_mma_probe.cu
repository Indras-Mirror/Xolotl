// Standalone check of the sm_120a fragment / scale layout used by ncx_expert_bw.inc (not part of any target): nvcc -arch=sm_120a -O2 -o mma_probe ncx_bw_mma_probe.cu && ./mma_probe
// Expected: probe 1 prints 0.125 .. 2 for the bytes 0x01..0x10 (an e2m1 sits in bits 5:2), probe 3 "shift 2 tidsel 0: maxerr 0".
// sp-pp-bw probe: layout of mma.sync m16n8k32 kind::mxf8f6f4 block_scale e4m3 x e2m1 (ue8m0 scales, scale_vec::1X)
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

template <int BIDA, int TIDA, int BIDB, int TIDB>
__device__ __forceinline__ void mma_bs(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "n"(BIDA), "n"(TIDA), "r"(sb), "n"(BIDB), "n"(TIDB));
}

// probe 1: container position of e2m1 in the B byte. A = 1.0 (0x38), all scales 1.0 (127). D = 32 * value(B).
__global__ void k_probe_container(uint32_t bbyte, float* out) {
    const int lane = threadIdx.x;
    uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
    uint32_t b[2] = {bbyte * 0x01010101u, bbyte * 0x01010101u};
    float c[4] = {0, 0, 0, 0};
    mma_bs<0, 0, 0, 0>(c, a, b, 0x7f7f7f7fu, 0x7f7f7f7fu);
    if (lane == 0) out[0] = c[0];
}

// probe 2: which lane's scale register feeds which row / column. A = B = 1.0 (e2m1 bit pattern in 'bbyte').
// scale register of lane L: all four bytes = 127 + L (sel A) -- D[r][c] = 32 * 2^(srcLane - 0) * (B scale 1)
template <int BIDA, int TIDA, int BIDB, int TIDB>
__global__ void k_probe_scale(uint32_t bbyte, int which, float* out) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
    uint32_t b[2] = {bbyte * 0x01010101u, bbyte * 0x01010101u};
    float c[4] = {0, 0, 0, 0};
    // byte j of lane L's register = 127 + L + 32*j (j-th byte distinguishable): use 127 + (L & 31) for all bytes unless which>=2
    uint32_t v = 127u + (uint32_t)lane;
    uint32_t reg = v | ((v + (which >= 2 ? 40u : 0u)) << 8) | ((v + (which >= 2 ? 80u : 0u)) << 16) | ((v + (which >= 2 ? 120u : 0u)) << 24);
    uint32_t one = 0x7f7f7f7fu;
    if (which & 1) mma_bs<BIDA, TIDA, BIDB, TIDB>(c, a, b, one, reg);   // scale on B
    else mma_bs<BIDA, TIDA, BIDB, TIDB>(c, a, b, reg, one);             // scale on A
    out[(g) * 8 + 2 * t] = c[0];
    out[(g) * 8 + 2 * t + 1] = c[1];
    out[(g + 8) * 8 + 2 * t] = c[2];
    out[(g + 8) * 8 + 2 * t + 1] = c[3];
}

// probe 3: element layout. A(m,k) = one-hot per run is expensive; instead random data vs host reference under the assumed layout:
// a0:(g, 4t..4t+3) a1:(g+8, 4t..) a2:(g, 16+4t..) a3:(g+8, 16+4t..); b0:(k=4t..4t+3, col g), b1:(k=16+4t.., col g)
__device__ __forceinline__ uint32_t e2m1_container(uint32_t nib, int shift) { return nib << shift; }
__global__ void k_probe_layout(const uint8_t* A /*16x32 e4m3*/, const uint8_t* Bn /*32x8 nibble values*/, const uint8_t* sA /*16*/, const uint8_t* sB /*8*/, int shift, int tidsel, float* out) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b[2];
    auto A4 = [&](int r, int k0) { return (uint32_t)A[r * 32 + k0] | ((uint32_t)A[r * 32 + k0 + 1] << 8) | ((uint32_t)A[r * 32 + k0 + 2] << 16) | ((uint32_t)A[r * 32 + k0 + 3] << 24); };
    auto B4 = [&](int c, int k0) {
        uint32_t w = 0;
        for (int i = 0; i < 4; ++i) w |= e2m1_container(Bn[(k0 + i) * 8 + c], shift) << (8 * i);
        return w;
    };
    a[0] = A4(g, 4 * t); a[1] = A4(g + 8, 4 * t); a[2] = A4(g, 16 + 4 * t); a[3] = A4(g + 8, 16 + 4 * t);
    b[0] = B4(g, 4 * t); b[1] = B4(g, 16 + 4 * t);
    // scales: lane (g, t=tidsel) holds row g's scale (A) / col g's scale (B) in byte 0; lane t==tidsel+... for row g+8 in byte 1 -- hypothesis H1
    uint32_t sa = (t & 1) ? (uint32_t)sA[g + 8] : (uint32_t)sA[g];
    uint32_t sb = (uint32_t)sB[g];
    float c[4] = {0, 0, 0, 0};
    if (tidsel == 0) mma_bs<0, 0, 0, 0>(c, a, b, sa, sb);
    else mma_bs<1, 1, 0, 1>(c, a, b, sa, sb);
    out[g * 8 + 2 * t] = c[0]; out[g * 8 + 2 * t + 1] = c[1]; out[(g + 8) * 8 + 2 * t] = c[2]; out[(g + 8) * 8 + 2 * t + 1] = c[3];
}

static float e2m1v(int n) { static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; float m = v[n & 7]; return (n & 8) ? -m : m; }
static float e4m3v(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? ldexpf(m / 8.0f, -6) : ldexpf(1 + m / 8.0f, e - 7);
    return s ? -v : v;
}

int main() {
    float* d;
    cudaMalloc(&d, 4096);
    float h[128];
    printf("== probe 1: container (B byte -> D/32)\n");
    for (uint32_t bb : {0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u}) {
        cudaMemset(d, 0, 4096);
        k_probe_container<<<1, 32>>>(bb, d);
        cudaMemcpy(h, d, 4, cudaMemcpyDeviceToHost);
        cudaError_t e = cudaGetLastError();
        printf("byte 0x%02x -> %g  %s\n", bb, h[0] / 32.0f, cudaGetErrorString(e));
    }
    printf("== probe 2: scale source lane (log2 of D/(32*val)); B byte 0x02\n");
    for (int w = 0; w < 2; ++w) {
        cudaMemset(d, 0, 4096);
        k_probe_scale<0, 0, 0, 0><<<1, 32>>>(0x02, w, d);
        cudaMemcpy(h, d, 128 * 4, cudaMemcpyDeviceToHost);
        printf("tid=0 which=%d (0: scale on A, 1: scale on B), rows 0..15 x cols 0..7 (exponent of source lane, bias removed):\n", w);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 8; ++c) printf("%4d", (int)lroundf(log2f(h[r * 8 + c] / 32.0f)));
            printf("\n");
        }
    }
    for (int w = 0; w < 2; ++w) {
        cudaMemset(d, 0, 4096);
        k_probe_scale<0, 1, 0, 1><<<1, 32>>>(0x02, w, d);
        cudaMemcpy(h, d, 128 * 4, cudaMemcpyDeviceToHost);
        printf("tid=1 which=%d:\n", w);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 8; ++c) printf("%4d", (int)lroundf(log2f(h[r * 8 + c] / 32.0f)));
            printf("\n");
        }
    }
    for (int w = 2; w < 4; ++w) {
        cudaMemset(d, 0, 4096);
        k_probe_scale<1, 0, 1, 0><<<1, 32>>>(0x02, w, d);
        cudaMemcpy(h, d, 128 * 4, cudaMemcpyDeviceToHost);
        printf("bid=1 tid=0 which=%d (byte j offset j*40 -> byte index visible):\n", w);
        for (int r = 0; r < 16; r += 5) {
            for (int c = 0; c < 8; ++c) printf("%4d", (int)lroundf(log2f(h[r * 8 + c] / 32.0f)));
            printf("\n");
        }
    }
    printf("== probe 3: random data vs host reference\n");
    uint8_t A[16 * 32], Bn[32 * 8], sA[16], sB[8];
    srand(1);
    for (int i = 0; i < 16 * 32; ++i) { do A[i] = rand() & 255; while (((A[i] >> 3) & 15) == 15 && (A[i] & 7) == 7); }
    for (int i = 0; i < 32 * 8; ++i) Bn[i] = rand() & 15;
    for (int i = 0; i < 16; ++i) sA[i] = 125 + rand() % 5;
    for (int i = 0; i < 8; ++i) sB[i] = 125 + rand() % 5;
    uint8_t *dA, *dB, *dsA, *dsB;
    cudaMalloc(&dA, 512); cudaMalloc(&dB, 256); cudaMalloc(&dsA, 16); cudaMalloc(&dsB, 8);
    cudaMemcpy(dA, A, 512, cudaMemcpyHostToDevice); cudaMemcpy(dB, Bn, 256, cudaMemcpyHostToDevice);
    cudaMemcpy(dsA, sA, 16, cudaMemcpyHostToDevice); cudaMemcpy(dsB, sB, 8, cudaMemcpyHostToDevice);
    for (int shift : {0, 1, 2}) {
        for (int ts = 0; ts < 2; ++ts) {
            cudaMemset(d, 0, 4096);
            k_probe_layout<<<1, 32>>>(dA, dB, dsA, dsB, shift, ts, d);
            cudaMemcpy(h, d, 128 * 4, cudaMemcpyDeviceToHost);
            double maxerr = 0, maxref = 0;
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 8; ++c) {
                    double ref = 0;
                    for (int k = 0; k < 32; ++k) ref += (double)e4m3v(A[r * 32 + k]) * e2m1v(Bn[k * 8 + c]);
                    ref *= ldexp(1.0, sA[r] - 127) * ldexp(1.0, sB[c] - 127);
                    maxerr = fmax(maxerr, fabs(ref - h[r * 8 + c]));
                    maxref = fmax(maxref, fabs(ref));
                }
            printf("shift %d tidsel %d: maxerr %g (maxref %g)\n", shift, ts, maxerr, maxref);
        }
    }
    return 0;
}
