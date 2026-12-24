// src/models/qwen4exp/kernels/dec_moe.cuh - see include/xolotl/models/qwen4exp/kernels/dec_moe.hpp.  The decode MoE tail's device code: types, helpers and
// kernel templates, with no kernel of its own in it, so a TU that includes it compiles only the kernels it names.  The kernels
// are in dec_moe_kernels.cuh and dec_moe_peer.cuh, the launchers in dec_moe_host.cuh.
#pragma once
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/log.hpp"

#include <type_traits>

#include "dec_moe_plan.cuh"     // the tier plan
#include "dec_moe_glue.cuh"     // the route inside the gate/up kernels
#include "dec_moe_rows.cuh"     // the grouped rows, one work item at a time
#include "dec_moe_experts.cuh"  // the grouped experts and the format dispatch
#include "dec_moe_ring.cuh"     // between rings: arrivals, barrier, router, mixer rows
#include "dec_moe_share.cuh"    // CUDA0's VRAM share
