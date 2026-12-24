// src/models/qwen4exp/kernels/dec_moe_peer.hpp - the peer window kernel's variants, one TU each (dec_moe_peer_*.cu): each returns its
// kernel's address for dec_moe.cu to launch.  The name carries the variant: q2 = Q2_0 gate/up rows, mix = the GDN mixer split's item,
// t = the experts on the tensor-core tiles (the a-variant architecture; no Q2_0).
#pragma once

namespace xolotl::kernels {
const void* dm_peer_fn_q0_m0();
const void* dm_peer_fn_q0_m1();
const void* dm_peer_fn_q1_m0();
const void* dm_peer_fn_q1_m1();
const void* dm_peer_fn_t_m0();
const void* dm_peer_fn_t_m1();
/// Dynamic shared memory the tile variants' items take.
int dm_peer_tile_smem();
}  // namespace xolotl::kernels
