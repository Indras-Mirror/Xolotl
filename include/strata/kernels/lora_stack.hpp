// include/strata/kernels/lora_stack.hpp - a stack of plain low-rank deltas on the dense projections, in situ
// (8 Dec 2026: nokeep's Qwen4-35B-A3B-Unbound LoRA kit on a quantized file, no merge / requant).
//
// XOLOTL_LORA_STACK=FILE (STRATA_LORA_STACK also read) ("LST1", tools: ~/.quetza-data/qwen4/unbound/lora_to_lst.py): per (layer, target) y += B (A x),
// x = the projection's input, y = its output, in the engine's (GGUF) row order. Unset: every call is a no-op.
// Independent of the loop adapter. Targets: 0 GDN qkv, 1 GDN z, 2 GDN out, 3 QSA q(+gate), 4 k, 5 v, 6 o,
// 7 shared gate, 8 shared up, 9 shared down, 10 MoE router (logits += B A x before the top-k; Qwen4 route correction).
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

enum LoraStackTarget : int { kLsGdnQkv = 0, kLsGdnZ, kLsGdnOut, kLsQ, kLsK, kLsV, kLsO, kLsShGate, kLsShUp, kLsShDown, kLsRouter, kLsCount };   // 10 = MoE router logits (8 Dec: route correction)

bool lora_stack_load_env(int n_layers, std::string& summary, std::string& err);   // true + "" when unset
bool lora_stack_on();
bool lora_stack_has(int64_t layer, int target);
void lora_stack_add(const float* x, int ldx, float* y, int ldy, int64_t layer, int target, int rows, void* stream);
void lora_stack_add_f16(const uint16_t* x, int ldx, float* y, int ldy, int64_t layer, int target, int rows, void* stream);

}  // namespace strata::kernels
