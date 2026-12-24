// src/models/qwen4exp/kernels/dec_moe_peer_t_m0.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = false (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace xolotl::kernels {
const void* dm_peer_fn_t_m0() { return (const void*) dm_peer_kernel<false, false, true>; }
int dm_peer_tile_smem() { return kDmTileSmem; }
}  // namespace xolotl::kernels
