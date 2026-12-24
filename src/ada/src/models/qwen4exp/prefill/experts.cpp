#include "experts.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/prefill/moe_fused.hpp"
#include "xolotl/prefill/moe_fp4.hpp"
#include "xolotl/core/peer_experts.hpp"

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::execute() {
    if (fused_l) {
        if (!fused()) return false;
    } else if (fp4_fused_l) {
        if (!fp4_fused()) return false;
    } else if (mx8_flat_l) {
        if (!mx8_flat()) return false;
    } else {
        Group group(*this);
        if (!group.execute()) {
            if (cpu_fut.valid()) (void) cpu_fut.get();
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            return false;
        }
    }
    return finish();
}

bool Prefill::Run::Chunk::Experts::Group::execute() {
    if (!group()) return false;
    if (!cpu_start()) return false;
    if (!prepare_products()) return false;
    if (!peer_experts()) return false;   // enqueue the peer's share before the primary's own experts
    if (!start_staging()) return false;
    return walk();
}

// one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
// expert) is released once the blob is read
bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot) {
    core::progress_beat();   // a layer is its experts: one landing is progress, so a drive-bound layer is not a stall
    if (blob_dev == nullptr && slot < 0) {   // a resolved expert with no place: the streamed walk refuses with these words
        err = "prefill: an expert is neither resident, streamed nor on the peer";
        return false;
    }
    if (mx8_l) return compute_mx8(j, blob_dev, slot);
    if (fp4_l) return compute_fp4(j, blob_dev, slot);
    if (use_mmq) return compute_mmq(j, blob_dev, slot);
    return compute_fp16(j, blob_dev, slot);
}

}  // namespace xolotl::prefill
