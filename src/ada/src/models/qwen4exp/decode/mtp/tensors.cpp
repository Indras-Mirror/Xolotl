#include "xolotl/core/gpu_mem_info.hpp"
#include "common.hpp"

namespace xolotl::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::hc(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "fp8") return (const uint16_t*) t.dev;
    return bf16(name);
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

int MtpDrafter::vram_slots_for_device(int64_t n_expert) {
    if (n_expert != 512) return 0;
    size_t free_b = 0, total_b = 0;
    if (xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && total_b > 0 && total_b <= (16ull << 30))
        return kMtpVramSlots;
    return 0;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the blob holds no down or up matrix; their FP8 rows beside it
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) == 0)
                dense += (((uint64_t) c.rows * c.cols + 255) & ~255ull) + (((uint64_t) c.rows * 2 + 255) & ~255ull);
    } else if (xolotl::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    const uint64_t blob = xolotl::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    const int64_t ne = files.experts.size() >= blob
                           ? (int64_t) (files.experts.size() / blob)
                           : g.n_expert;
    const int slots = vram_slots_for_device(ne);
    out = dense + (uint64_t) (slots > 0 ? slots : ne) * blob;
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    const uint64_t blob = xolotl::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    if (blob > 0 && files.experts.size() >= blob) d.n_expert = (int64_t) (files.experts.size() / blob);
    return d;
}

}
