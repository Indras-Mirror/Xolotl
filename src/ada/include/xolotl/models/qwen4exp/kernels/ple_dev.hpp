// include/xolotl/models/qwen4exp/kernels/ple_dev.hpp - the PLE rows gathered on the GPU from the RAM table.
//
// The hash (ngram_rows) and the row decode (PleTable::read_row) run on the device, reading the `--ple-io ram` table
// through a host registration, so a window's PLE input needs no host step once its token is on the device.  The result
// is bitwise the host gather's.
#pragma once

#include "xolotl/models/qwen4exp/kernels/ngram.hpp"

#include <cstdint>
#include <string>

namespace xolotl::kernels {

struct PleDev {
    const uint8_t* rows = nullptr;     ///< the table, device-visible
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    int hd = 0, fmt = -1, exl3_k = 0;
    const float* bias = nullptr;       ///< EXL3: 16 x hd, device
    const float* mul1 = nullptr;       ///< EXL3: 1021 values, device
    PleConsts consts{};
};

/// The table registered once per process (it lives as long as the process's table).  Null when the table is not in
/// host memory, its format has no device decode, or the registration fails - the host gather then stays.
const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why);

/// Rows of T tokens into `out` (T x 16 x hd floats, head-slowest per token, as PleTable::gather_batch).  Token t's
/// predecessors are prev2 (oldest first) followed by tokens[0 .. t).
void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream);

}  // namespace xolotl::kernels
