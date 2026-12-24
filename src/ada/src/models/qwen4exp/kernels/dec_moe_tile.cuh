// src/models/qwen4exp/kernels/dec_moe_tile.cuh - the peer window's experts on tensor cores: the A16 tile kernels of kernels/cuda/expert_tile.cuh
// as work items of the persistent grid, the same products the main card's tiles run (an entry's bits are its own at any
// window size, tile shape or company). Only the tile TUs include it (dec_moe_peer_t_*.cu: the a-variant architecture).
#pragma once
#include "../../../kernels/cuda/expert_tile.cuh"

#include <type_traits>

namespace xolotl::kernels {
namespace {

// A work item is 128 weight rows (64 gate + 64 up for gate/up) by up to 8 entries of one expert over two stages: a block of
// kDmThreads threads, and shared memory for two blocks an SM beside the window's own tables.
using DmTileGu = xt::Cfg<xt::kNvfp4, 2048, 8, 128, 2>;
using DmTileDn = xt::Cfg<xt::kNvfp4, 512, 8, 128, 2>;
static_assert(DmTileGu::NT == kDmThreads && DmTileDn::NT == kDmThreads, "an item is one block");
constexpr int kDmTileSmem = DmTileGu::SMEM > DmTileDn::SMEM ? DmTileGu::SMEM : DmTileDn::SMEM;
static_assert(DmTileGu::TT == kDmTileEnt8 && DmTileDn::TT == kDmTileEnt8, "an item takes the planner's tile of entries");

struct DmTileNoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

// The grouped experts of sm's lists on tensor cores (ng groups: blob gptr[g], entries [start[g], start[g+1]) reading row
// tok[e] of xh [row][n_embd] as f16 pairs at xt::xh_pos and writing row dst[e] of `out`): block b of nb takes gate/up
// items (tile, 64 + 64 rows) b, b + nb, ..., each counted in done[tile] when finished, then down items (tile, 128 rows)
// the same way, a tile's first down item on a block waiting until done[tile] holds all of its gate/up items. A block never
// waits during its gate/up items, so with a co-resident grid every wait ends. h: f16 [entry][n_ff] in global memory.
__device__ void dm_tile_experts(std::true_type, DmShared& sm, const uint16_t* xh, const NativeExpertLayout& L, uint16_t* h,
                                float* out, unsigned int* done, int b, int nb, const DmWatch* watch, uint8_t* tsmem) {
    const int tid = threadIdx.x;
    xt::Plan P;
    P.ptr = sm.gptr;
    P.start = sm.start;
    P.n_groups = &sm.ng;
    P.dst = sm.dst;
    P.tok = sm.tok;
    if (tid == 0) sm.stop = 0;
    __syncthreads();
    const int nt = sm.ntile;   // the caller counted the tiles
    constexpr int kGu = 2 * 512 / DmTileGu::ROWS, kDn = 2048 / DmTileDn::ROWS;
    for (int it = b; it < nt * kGu; it += nb) {
        const int tile = it / kGu, rb = it - tile * kGu;
        xt::gate_up_item<xt::kNvfp4, 2048, DmTileGu, false>(P, L, xh, h, tsmem, tile, rb);
        __threadfence();
        __syncthreads();   // the item's rows are out, and its shared memory is free
        if (tid == 0) atomicAdd(done + tile, 1u);
    }
    int waited = -1;
    const DmTileNoFinish none;
    for (int it = b; it < nt * kDn; it += nb) {
        const int tile = it / kDn, rb = it - tile * kDn;
        if (tile != waited) {
            if (tid == 0) {
                if (watch == nullptr) {
                    while (*(volatile unsigned int*) (done + tile) < (unsigned int) kGu) __nanosleep(20);
                    __threadfence();
                } else if (!dm_wait_ge(*watch, &sm, done + tile, (unsigned int) kGu, 1u, tile, true)) {
                    sm.stop = 1;   // the window is aborted: its rows are not needed
                }
            }
            __syncthreads();
            if (sm.stop) return;
            waited = tile;
        }
        xt::down_item<xt::kNvfp4, 512, DmTileDn, DmTileNoFinish, false>(P, L, h, out, none, false, tsmem, tile, rb);
        __syncthreads();
    }
}

}  // namespace
}  // namespace xolotl::kernels
