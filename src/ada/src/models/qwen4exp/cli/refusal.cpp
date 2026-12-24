// src/models/qwen4exp/cli/refusal.cpp - the refusal-direction bank GGUF, checked against the geometry it will steer.
// The bank is the control vector's project mode with unit directions and scale 1: the validated tables go to
// cvec_upload, so the bank rides every site the vector applies and the arithmetic is the vector's (the write
// fold's precise expf gate included).
#include "refusal.hpp"

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/models/qwen4exp/kernels/cvec.hpp"
#include "xolotl/log.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace xolotl::models::qwen4exp::cli {

// Xolotl's own sidecars (ABLQ, ABL2, ABL3) are recognised by their first bytes.
static bool is_abl(const std::string& path) {
    char m[4] = {};
    return std::ifstream(path, std::ios::binary).read(m, 4) && std::memcmp(m, "ABL", 3) == 0;
}

bool load_refusal(const std::string& path, const xolotl::core::ModelGeometry& g, std::string& summary, std::string& err) {
    if (is_abl(path)) {   // up to 8 directions a layer, out of each half's output before it is written
        xolotl::kernels::AblFile f;
        if (!xolotl::kernels::read_abl(path, (int) g.n_layers, (int) g.n_embd, f, err) || !xolotl::kernels::abl_bank_set(f, err)) return false;
        int on = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) on += xolotl::kernels::abl_bank_covers(l);
        summary = std::to_string(on) + ":0-" + std::to_string(g.n_layers - 1) + ":writes";
        xolotl::log::info("xolotl generate", "ablation: %s", f.summary.c_str());
        return true;
    }
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> dir((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    try {
        xolotl::GgufFile f(path);
        const xolotl::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        const xolotl::MetaValue* hint = f.get("controlvector.model_hint");
        if (hint != nullptr && hint->s != "qwen4exp") {
            err = path + ": the bank was made for '" + hint->s + "', not qwen4exp";
            return false;
        }
        for (const auto& [key, _] : f.metadata()) {
            if (key.rfind("maya.ablate.", 0) == 0) {
                err = path + ": a maya.ablate bank is an Inkling 2 bank (site=stream_moe, directions tensor); "
                       "this engine takes the refusal-direction bank (direction.<layer> tensors)";
                return false;
            }
        }
        int found = 0;
        for (const xolotl::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("direction.", 0) != 0) continue;
            if (t.name.size() == 10) { err = path + ": a tensor named 'direction.' carries no layer number"; return false; }
            // the whole suffix is the layer number, past any embedded NUL the name may carry: 'direction.1\0junk' is no direction.1
            for (size_t i = 10; i < t.name.size(); ++i)
                if (t.name[i] < '0' || t.name[i] > '9') {
                    err = path + ": '" + t.name + "' is not direction.<layer> with a whole layer number";
                    return false;
                }
            const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);   // every suffix character is a digit, so no NUL cuts it short
            if (l < 1 || l >= L) continue;   // layer 0 has no direction; past the model is ignored
            if (have[(size_t) l]) { err = path + ": layer " + std::to_string(l) + " has two direction tensors"; return false; }
            if (t.type != 0 || t.elements() != (uint64_t) N) {
                err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                return false;
            }
            const uint64_t bytes = t.elements() * sizeof(float);
            const uint64_t data_bytes = f.file_size() > f.data_start() ? f.file_size() - f.data_start() : 0;
            if (t.offset > data_bytes || bytes > data_bytes - t.offset) {
                err = path + ": " + t.name + " data past the end of the file";
                return false;
            }
            const uint8_t* data = f.tensor_data(t);
            // reading floats through a misaligned pointer is undefined behavior, and a malformed offset can leave one
            if ((reinterpret_cast<uintptr_t>(data) & (alignof(float) - 1)) != 0) {
                err = path + ": " + t.name + " data is not aligned to a float";
                return false;
            }
            const float* src = reinterpret_cast<const float*>(data);
            for (int64_t j = 0; j < N; ++j) {
                if (!std::isfinite(src[j])) {
                    err = path + ": " + t.name + " holds a non-finite value";
                    return false;
                }
                dir[(size_t) (l * N + j)] = src[j];
            }
            have[(size_t) l] = true;
            ++found;
        }
        if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        int steered = 0;
        std::vector<float> s((size_t) L, 0.0f);
        for (int64_t l = 1; l < L; ++l) {
            if (!have[(size_t) l]) continue;
            float* row = dir.data() + (size_t) l * N;
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) row[j] * row[j];
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0)) continue;   // a zero direction is unsteered, as in the cvec loader
            for (int64_t j = 0; j < N; ++j) row[j] = (float) ((double) row[j] / nrm);
            s[(size_t) l] = 1.0f;
            ++steered;
        }
        if (steered == 0) {
            err = path + ": no nonzero directions in layers 1.." + std::to_string(L - 1);
            return false;
        }
        // project mode, unit scale: the cvec kernel computes h -= s (h . v) v with s = 1.0, the bank's projection
        if (!xolotl::kernels::cvec_upload(dir, s, 0, 1, (int) (L - 1), N, g.hc, err)) return false;
        // INFO carries this as one word (its line splits on whitespace); the log line below is the description
        summary = std::to_string(steered) + ":1-" + std::to_string(L - 1) + ":unit";
        xolotl::log::info("xolotl generate", "refusal direction: site=stream_moe layers=1..%lld steered=%d (unit directions)",
                          (long long) (L - 1), steered);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace xolotl::models::qwen4exp::cli