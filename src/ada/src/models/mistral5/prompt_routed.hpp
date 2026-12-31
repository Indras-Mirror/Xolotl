// src/models/mistral5/prompt_routed.hpp - what PromptPath keeps for the CPU's share of a prompt (prompt_routed.cpp).
#pragma once

#include "xolotl/kernels/cpu/pool.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <future>
#include <string>
#include <vector>

namespace xolotl::models::mistral5 {

struct PromptPath::Routed {
    ~Routed();
    bool init(const Geometry& g, std::string& err);
    bool cpu = true;                 // the CPU takes a share
    double bus_gbs = 12;             // the main card's link, host to card
    int32_t* choices = nullptr;      // pinned [kMaxChunk * n_used]
    float *x = nullptr, *y = nullptr;   // pinned [kCpuPairs][n_latent]: the CPU's input rows, its pairs' results
    int32_t* map = nullptr;          // pinned [2][kCpuPairs]: the input rows' tokens, the results' pairs
    uint8_t* acts = nullptr;         // [kCpuPairs][kNativeActBytes] the input rows an MXFP4 expert reads
    cudaEvent_t in = nullptr;        // the input rows are on the host
    std::vector<int32_t> slot;       // [rows] a token's input row, -1
    std::vector<uint8_t> quant;      // [input rows] an MXFP4 expert reads it
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::future<void> job;
    int pairs = 0;                   // the open share's results
    int64_t n_cpu = 0, n_kept = 0;
    double cpu_ms = 0, wait_ms = 0;
};

}  // namespace xolotl::models::mistral5
