#include "experts.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        const bool ready = cpu_fut.get();
        if (!ready || cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows,
                                      (size_t) rows_cpu * N * sizeof(float), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = ready ? "prefill: cannot submit CPU expert results" : "prefill: reading CPU expert inputs failed";
            return false;
        }
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    if (fp4_fused_l && fp4::tma_fits((int) N, (int) FF)) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace xolotl::prefill
