// The shared host runs these hooks even with no optional weights loaded. Keep the unloaded
// behaviour here. Actual adapter, EXL3 and routing kernels still go through missing() in stubs.cpp.
#include <algorithm>
#include <cstdlib>

#include "strata/core/exl3_ops.hpp"
#include "strata/kernels/abl_proj.hpp"
#include "strata/kernels/expert_keep.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/lora_stack.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/soft_route.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::core {
// generate constructs this object for every model. Only the EXL3 load path would allocate storage.
Exl3Model::~Exl3Model() = default;
bool exl3_active() { return false; }
bool exl3ops::ready() { return false; }
}  // namespace strata::core

namespace strata::kernels {

const LoopAdapter& loop_adapter() {
    static const LoopAdapter none{};
    return none;
}
const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }
int64_t loop_extra_gdn_slots(int64_t, int64_t, int64_t) { return 0; }
int64_t loop_extra_qsa_slots(int64_t, int64_t, int64_t) { return 0; }
void loop_set_tokens(const int32_t*, int, int64_t) {}

// The single pass from loop_adapter.cu. Slot numbers count preceding layers of the same
// type across the whole model, even when this stage starts part way through it.
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t interval = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    layer_lo = std::max<int64_t>(layer_lo, 0);
    std::vector<LoopStep> steps;
    if (layer_lo >= layer_hi) return steps;
    steps.reserve(layer_hi - layer_lo);
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        auto& step = steps.emplace_back();
        step.layer = l;
        if (l % interval == interval - 1) step.qsa_slot = l / interval;
        else step.gdn_slot = l - l / interval;
        step.pending_before = l > layer_lo;
        step.materialize_after = l == layer_hi - 1;
    }
    return steps;
}

bool native_router_topk_supported(int, int) { return false; }
bool route_prior_supported(int, int) { return false; }

namespace {
const char* option(const char* key, const char* legacy) {
    const char* value = std::getenv(key);
    return value && *value ? value : std::getenv(legacy);
}
}  // namespace

// Never silently ignore a requested mask or adapter. Without one the host still calls
// the row hooks on every layer, with no changes to make to the supplied buffers.
bool expert_keep_load(int64_t, int64_t) {
    const char* path = std::getenv("STRATA_EXPERT_KEEP");
    if (path && *path) {
        strata::metal_engine::missing("strata::kernels::expert_keep_load");
        return false;
    }
    return true;
}
bool expert_keep_init(int64_t layers, int64_t experts) { return expert_keep_load(layers, experts); }
bool expert_keep_kept(int64_t, int64_t) { return true; }
void expert_keep_apply(float*, int64_t, int64_t, int64_t, void*) {}

bool head_lora_load_env(int, int64_t, std::string& summary, std::string& err) {
    summary.clear();
    const char* path = option("XOLOTL_HEAD_LORA", "STRATA_HEAD_LORA");
    if (!path || !*path) return true;
    err = "Head LoRA is unavailable on Metal";
    return false;
}
bool lora_stack_load_env(int, std::string& summary, std::string& err) {
    summary.clear();
    const char* path = option("XOLOTL_LORA_STACK", "STRATA_LORA_STACK");
    if (!path || !*path) return true;
    err = "LoRA stacks are unavailable on Metal";
    return false;
}
void head_lora_rows(const float*, int, float*, int, int, void*) {}
void lora_stack_add(const float*, int, float*, int, int64_t, int, int, void*) {}
void lora_stack_add_f16(const uint16_t*, int, float*, int, int64_t, int, int, void*) {}
void abl_proj_rows(float*, int, int, int64_t, void*, int) {}

void kv_fp4sim(float*, float*, int64_t, void*) {
    static const bool enabled = [] {
        const char* value = option("XOLOTL_KV_FP4SIM", "STRATA_KV_FP4SIM");
        return value && *value == '1';
    }();
    if (enabled) strata::metal_engine::missing("strata::kernels::kv_fp4sim");
}
float soft_route_eps() {
    static const float eps = [] {
        const char* value = std::getenv("XOLOTL_SOFT_ROUTE_EPS");
        return value ? static_cast<float>(std::atof(value)) : 0.0f;
    }();
    return eps;  // Positive values enter the stopping soft_route_boundary stub.
}

}  // namespace strata::kernels
