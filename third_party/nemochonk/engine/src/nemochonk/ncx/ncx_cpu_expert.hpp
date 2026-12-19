// ncx_cpu_expert.hpp - CPU compute of NemoChonk routed experts straight from host/pinned slabs (nc-cuda lane).
// Experts that miss the VRAM pool are computed in place on the CPU, in parallel with the GPU, instead of being
// copied over PCIe. Same math as k_expert_w1/k_expert_act/k_expert_w2 in ncx_kernels.cu:
//   h  = W1 * (flags&1 ? H z : z)          W1 [4096 x 768], codec c1
//   a  = relu(16 tanh(h/16))^2
//   a' = (flags&2 ? H a : a)               H = normalised 128-point Walsh-Hadamard per 128-block
//   y  = W2 * a'                           W2 [768 x 4096], codec c2, at slab + w2off
// Codecs: 7 = S2_E8P, 3 = S3_K, 9 = MXFP4 (others: 4 = S4_K, 6 = S6_K, 8 = S8_K via the scalar path).
// Activations stay float (no int8 quantisation). Plain C++20, no CUDA, no pack headers.
#pragma once
#include <cstdint>
#include <memory>

namespace ncx {

struct NcxCpuExpertJob {
    const uint8_t* slab;  // w1 at +0, w2 at +w2off
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // EFFECTIVE flags: bit0 w1 FWHT128-rotated, bit1 w2 rotated (MXFP4 sides already cleared)
    const float* z;       // [768] plain latent
    const float* zh;      // [768] H-transformed copy, may be null (then computed here)
    float* y;             // [768] out (not scaled by the router weight)
};

class NcxCpuExpertPool {
public:
    // threads: total compute threads including the caller of run() (>= 1). e8p: the pack's sq.e8p_tables [256][8].
    NcxCpuExpertPool(int threads, const uint8_t* e8p);
    ~NcxCpuExpertPool();
    NcxCpuExpertPool(const NcxCpuExpertPool&) = delete;
    NcxCpuExpertPool& operator=(const NcxCpuExpertPool&) = delete;
    // Blocks until all n jobs are done. Work is split into row blocks (W1: 128 rows + act + FWHT, W2: 16 rows) over
    // all threads, so a single expert is row-parallel and many experts spread over the threads.
    void run(const NcxCpuExpertJob* jobs, int n);
    // Asynchronous form: submit() starts the batch on the worker threads and returns at once (the caller can queue GPU
    // work meanwhile); wait() joins in and returns when every y is written. jobs[] and all buffers must stay valid
    // until wait(). A new submit()/run() first completes a pending batch. run() == submit() + wait().
    void submit(const NcxCpuExpertJob* jobs, int n);
    void wait();
    int threads() const;
    const char* isa() const;  // "avx512", "avx2" or "scalar"
    // force a kernel set ("avx512", "avx2", "scalar"); returns false if the CPU lacks it. For tests.
    bool force_isa(const char* name);
    // Optional int8-activation kernels (activations quantised per 64-block: ~6e-3 rel. L2 error per expert vs ~2e-7
    // for float, faster per core). avx512 ISA + VNNI/VBMI: S2_E8P and S3_K (MXFP4 stays float); avx2 ISA: S2_E8P,
    // S3_K and MXFP4 with vpmaddubsw. Not combined with grouping. Returns whether it is active. Default off (env
    // NCX_CPU_INT8=1 turns it on); force_isa() turns it off.
    bool set_int8(bool on);
    bool int8() const;
    // Jobs with the same slab pointer (several tokens routed to one expert, e.g. prefill or a speculative batch) are
    // grouped and run through multi-RHS kernels that decode each weight once (default on; env NCX_CPU_GROUP=0 off).
    // Not used in int8 mode.
    void set_grouping(bool on);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace ncx
