# exllamav3 (EXL3 format)

Xolotl's EXL3 support follows exllamav3, https://github.com/turboderp-org/exllamav3 (commit 896a4f1):
the trellis codebooks (3INST / MCG / mul1), the circular-window decode, the in-tile tensor-core order and the
Hadamard scaling. The files that port that arithmetic are `src/kernels/cuda/exl3_gemv.cu`, `include/strata/kernels/exl3.hpp`,
`src/core/exl3_ref.cpp`, `include/strata/core/exl3_ref.hpp` and `tools/exl3/exl3_py.py`. The kernels' structure
(split-K, the grouped expert path, the prompt path) is Xolotl's own.

Copyright (c) 2025 Turboderp. MIT License, the full text is in `LICENSE` beside this file. The notice stays with every copy.
