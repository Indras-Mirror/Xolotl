// include/basalt/model/rope_flags.hpp - the rope scaling flags of the models that extend their context past the trained
// one (--rope-scaling, --rope-scale, --rope-freq-base, --rope-freq-scale, --yarn-*: llama.cpp's names), and how they
// resolve with the model file's rope keys into the run's one scaling (basalt/kernels/rope_scaling.hpp).
//
// Precedence: an explicit flag over the model file's key over the model's own values; `none` and `1` are explicit values
// (the opt-outs), the absent flag is not.  The flag table (data/flags.toml) names the models that take these flags; a model
// that carries its own scaling is not one of them.
#pragma once

#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/model/flag_defaults.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace basalt {
class GgufFile;
}

namespace basalt::model {


struct RopeFlags {
    std::string type;          ///< --rope-scaling none|linear|yarn; empty = the flag is absent
    double scale = flag_default::rope_scale;   ///< --rope-scale F: the extension factor; 0 = absent (the model file's, else 1 = off)
    double freq_base = flag_default::rope_freq_base;   ///< --rope-freq-base N: 0 = the model's
    double freq_scale = flag_default::rope_freq_scale;   ///< --rope-freq-scale F: the raw ggml knob; 0 = 1/--rope-scale
    double orig_ctx = flag_default::yarn_orig_ctx;   ///< --yarn-orig-ctx N: 0 = the model's trained context
    double ext_factor = flag_default::yarn_ext_factor;   ///< --yarn-ext-factor F: <0 = auto (1 for yarn, 0 otherwise)
    double attn_factor = flag_default::yarn_attn_factor;   ///< --yarn-attn-factor F
    double beta_fast = flag_default::yarn_beta_fast;   ///< --yarn-beta-fast F
    double beta_slow = flag_default::yarn_beta_slow;   ///< --yarn-beta-slow F
};

/// The flags as words for an identity (a parked conversation's K is stored rotated): empty when none was given.
std::string rope_flag_words(const RopeFlags& r);

/// The ranges, before the model file is read: exit code 2 after the error line for a bad value.
std::optional<int> check_rope_flags(const RopeFlags& r, const char* area);

/// The model file's rope keys: `<arch>.rope.freq_base`, `<arch>.rope.scaling.type`, `.factor` and
/// `.original_context_length`; 0 or empty when absent.
struct RopeKeys {
    std::string type;
    double factor = 0, orig_ctx = 0, freq_base = 0;
};
RopeKeys rope_keys(const GgufFile& g, const std::string& arch);

/// The run's scaling: `out` holds the model's own values (its frequency base and trained context) and takes the keys,
/// then the flags.  False with `err` for a configuration that cannot run.  The info lines (area `area`) say what was
/// resolved, against `max_context`.
bool resolve_rope_scaling(const RopeFlags& f, const RopeKeys& k, int64_t max_context, const char* area,
                          kernels::RopeScaling& out, std::string& err);

}  // namespace basalt::model
