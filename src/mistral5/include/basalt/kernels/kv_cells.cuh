// include/basalt/kernels/kv_cells.cuh - where a cache cell lives (KvInt8::cs): a buffer of its own ([cell][n_kv][head]), or
// one of the buffers of a sequence whose caches share one range, every cache's cell of a position side by side (a cell
// stride of the position's bytes). Device inlines only.
#pragma once

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {

/// Head `h` of cell `cell` in a buffer of `n` elements of T a head: `cs` the bytes from one cell to the next (0: the buffer
/// holds its cells alone, n_kv heads each).
template <class T>
__device__ __forceinline__ T* kv_head(T* base, int64_t cs, int64_t cell, int n_kv, int h, int64_t n) {
    using B = std::conditional_t<std::is_const<T>::value, const char, char>;
    const int64_t off = cs ? cell * cs + (int64_t) h * n * (int64_t) sizeof(T) : (cell * n_kv + h) * n * (int64_t) sizeof(T);
    return reinterpret_cast<T*>(reinterpret_cast<B*>(base) + off);
}

}  // namespace basalt::kernels
