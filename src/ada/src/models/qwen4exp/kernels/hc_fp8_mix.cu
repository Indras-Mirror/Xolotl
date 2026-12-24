// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Xolotl's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Xolotl's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "xolotl/log.hpp"
#include "xolotl/kernels/fp8_tma/fp8_gemm.cuh"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "hc_fp8_mix_io.cuh"
#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_up.cuh"
#include "hc_fp8_mix_stream.cuh"

namespace xolotl::kernels {
namespace {

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        xolotl::log::error("xolotl", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base(false) + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 80) return f.template operator()<Segment<16, 16>, 16, 4>();
    return f.template operator()<Segment<16, 32>, 64, 2>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, int Stages, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T, Stages>;
    constexpr auto kernel = down_small<Sg, T, Stages>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
#if XOLOTL_CUDA_CC >= 90
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials, m));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials, m);
#else
    (void) dependent;
    kernel<<<grid, D::kThreads, bytes, stream>>>(s.codes, r.down.codes, s.partials, m);
#endif
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T, int Stages>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Stages, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (or 4x16 weight-cached for m > 16), for every window width the same bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    if (m <= 80) {
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    } else if (m <= 160) {
        constexpr int kChunks = 2;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    } else {
        constexpr int kChunks = 4;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    }
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        xolotl::log::error("xolotl", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

}  // namespace xolotl::kernels
