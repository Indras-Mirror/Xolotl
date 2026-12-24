// src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = true (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace xolotl::kernels {
const void* dm_peer_fn_t_m1() { return (const void*) dm_peer_kernel<false, true, true>; }
}  // namespace xolotl::kernels
