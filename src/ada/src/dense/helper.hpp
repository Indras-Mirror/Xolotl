// src/dense/helper.hpp - a second card that holds some of a routed-expert model's EXL3 experts and computes their part of every
// layer (gpu-mode peer). The main card routes; it leaves the rows, choices and weights of a layer in page-locked memory, goes on
// with its own experts, and adds the one row a token the helper sends back: what crosses the link is a row each way for a token
// that chose an expert of the helper's, and nothing for the others. Any card the expert kernels are compiled for will do
// (-DPEER_AMPERE=ON: RTX 30, -DPEER_ADA=ON: RTX 40).
#pragma once

#include "xolotl/dense/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::dense {

class ExpertHelper {
public:
    /// Buffers for windows of `rows` rows and chunk tiles of `tile` rows; `layers` names each layer's experts there
    /// (Layer::helper_at, expert_desc). Called with the main card current.
    static std::unique_ptr<ExpertHelper> make(const Geometry& g, const std::vector<Layer>& layers, int device, int rows, int tile, std::string& err);
    /// The device bytes `make` takes on the helper.
    static uint64_t device_bytes(const Geometry& g, int rows, int tile);
    ~ExpertHelper();

    /// Whether the helper holds an expert of layer `il`.
    bool has(int il) const { return !blobs_[(size_t) il].empty(); }

    /// What the main card reads and writes for a layer's share, all of it mapped host memory; `flag` for windows only.
    struct Share {
        float *x = nullptr, *wgt = nullptr, *sum = nullptr;   // [rows][hidden], [rows][used], [rows][hidden]
        int32_t* idx = nullptr;                               // [rows][used]
        uint32_t* flag = nullptr;                             // [2]: the rows are there, the sums are there
    };
    Share share(int il, bool chunk) const;
    /// A decode window of T rows: the helper's graph for every layer is launched, each layer waiting for its flag. Before
    /// the main card's window.
    bool window(int T, std::string& err);
    /// Lets a window's waits go when the main card's window could not be launched.
    void release();
    /// A chunk's tile of n rows of layer `il`, whose share the main card's stream `s` has just written: computed behind it, and
    /// `s` waits for the sums where `chunk_wait` is called.
    void chunk(int il, int n, cudaStream_t s);
    void chunk_wait(cudaStream_t s);

private:
    struct Lane {   // a stream, its host rows and the workspace of one layer at a time
        int rows = 0;
        cudaStream_t s = nullptr;
        uint8_t* host = nullptr;
        size_t stride = 0;   // a layer's share there
        void* dev = nullptr;
        float *x = nullptr, *wgt = nullptr, *y = nullptr;
        int32_t *idx = nullptr, *start = nullptr, *n_groups = nullptr, *dst = nullptr, *tok = nullptr;
        unsigned long long* ptr = nullptr;
        void* x3 = nullptr;
    };
    ExpertHelper() = default;
    bool lane(Lane& l, int rows, int layers, std::string& err);
    Share at(const Lane& l, int i) const;
    void body(Lane& l, int il, const Share& h, int T);

    Geometry g_;
    int dev_ = -1, main_ = 0;
    Lane win_, tile_;
    uint32_t* flags_ = nullptr;                          // [layers][2]
    std::vector<std::vector<unsigned long long>> blobs_;   // per layer (empty: none there), and on the card with the descriptors
    std::vector<unsigned long long*> d_blobs_;
    std::vector<kernels::Exl3ExpertDesc*> d_descs_;
    cudaEvent_t sent_ = nullptr, done_ = nullptr;        // of the main card, of the helper
    std::vector<cudaGraphExec_t> graphs_;                // by rows
};

}  // namespace xolotl::dense
