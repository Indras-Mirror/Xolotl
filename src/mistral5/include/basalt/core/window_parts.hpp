// include/basalt/core/window_parts.hpp - where a model says its decode windows spend their time, for the shared
// serve code to read before and after a window.
#pragma once

#include <cstdint>

namespace basalt::core {

/// What a model can say about where its decode windows spend time. Every field is a running total since the
/// session started and only grows (a smaller value than before means the model reset it: start again from it).
/// The shared serve code reads it before and after a window and takes the difference.
struct WindowParts {
    double gpu_wait_ms = 0;     ///< host waiting for the GPU (the GPU is running)
    double cpu_offload_ms = 0;  ///< host computing offloaded work (CPU experts)
    double host_ms = 0;         ///< host work between GPU steps (the GPU idles)
    double launch_ms = 0;       ///< host time launching graphs/kernels
    // the two below are side time: work done outside any window's Owner scope, on another thread or on the serve
    // thread between windows (the owner thread's own KV-room sync before the window or drafter launch after it too).
    // The t_owner flag decides it, not which thread runs, so it is not part of the window's own time: it never counts
    // into the parts above and never picks a gap cause
    double side_gpu_wait_ms = 0;  ///< waiting for the GPU outside any Owner scope
    double side_cpu_ms = 0;       ///< offload and launch work outside any Owner scope
};

}  // namespace basalt::core
