// src/models/qwen4exp/kernels/dec_moe.cu - the decode MoE tail, on the shared expert kernels' device code.
// Its largest kernel families have TUs of their own, which compile beside this one: the peer window kernel's four
// variants (dec_moe_peer_*.cu, reached through dec_moe_peer.hpp), the VRAM share's pair kernels (dec_moe_vram.cu,
// through dec_moe_vram.hpp) and the persistent experts (pk_moe.cu).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.hpp"
#include "dec_moe_vram.hpp"
#include "dec_moe_kernels.cuh"   // route, stage, wait and the tests
#include "dec_moe_host.cuh"   // the launchers
