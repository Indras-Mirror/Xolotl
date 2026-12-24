#pragma once

#include <string>

namespace xolotl::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8, K8V5 and NVFP4 K/V (resident or streamed;
// NVFP4 uses segment attention mode 6, the rotated batch tail) and on resident FP16 with the FP16 segment K/V
// append. The other formats (K8V4, streamed FP16) have no segment kernels: their slots take turns on the verifier's
// solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || kv == "nvfp4" || (kv == "fp16" && kv_resident == 0);
}

// Why requested batch slots cannot run and fall back to solo (one request at a time), or nullptr when slots stay on.
// A layer split does not enter per-slot solo windows (Engine::solo_enter), so a KV format without batch kernels
// cannot take turns across allocated slot sessions and falls back to solo (o.batch = 0) instead of failing at the
// first window.
inline const char* batch_slots_off_reason(bool serve, int batch, bool split_same, bool multi_gpu,
                                          const std::string& kv, int kv_resident) {
    if (!serve) return "it needs --serve";
    if (batch < 1) return "it needs 1 or more slots";
    if (split_same) return "it needs each stage of a layer split on its own GPU";
    if (multi_gpu && !kv_has_batch_kernels(kv, kv_resident))
        return "a layer split needs a K/V format with batch kernels (running one request at a time)";
    return nullptr;
}

}  // namespace xolotl::models::qwen4exp::cli
