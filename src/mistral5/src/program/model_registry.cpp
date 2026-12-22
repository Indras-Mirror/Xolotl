// src/program/model_registry.cpp - matching a pack against the registered model shapes, and the quant rules (see model_registry.hpp).
#include "basalt/program/model_registry.hpp"

#include "basalt/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <sstream>

namespace basalt::program {

namespace {

const ModelShape* g_shapes = nullptr;
size_t g_count = 0;

int64_t kv_int(const core::Json& kv, const std::string& key) {
    const core::Json* v = kv.get(key);
    return v != nullptr && v->is_number() ? v->i64() : 0;
}

bool shape_matches(int64_t want, const core::Json& kv, const std::string& key) {
    return want == kAnyShape || kv_int(kv, key) == want;
}

// A tensor type name as the format is written: NVFP4_PLANES is NVFP4 in planes, F8_E4M3 is FP8, EXL3_2_5 is EXL3 at 2.5 bits.
std::string format_label(const std::string& type) {
    if (type == "NVFP4_PLANES") return "NVFP4";
    if (type == "F8_E4M3" || type == "F8_E4M3_RAW") return "FP8";
    if (type.rfind("EXL3_", 0) == 0) {
        std::string bits = type.substr(5);
        for (char& c : bits)
            if (c == '_') c = '.';
        return "EXL3-" + bits;
    }
    return type;
}

bool full_precision(const std::string& type) { return type == "F32" || type == "F16" || type == "BF16"; }

// The type holding the most weight in `bytes`; an exact tie takes the alphabetically first name, so a label is a
// function of the bytes alone and two runs of one pack name it the same.
std::string heaviest(const std::map<std::string, uint64_t>& bytes) {
    std::string best;
    uint64_t most = 0;
    for (const auto& [type, n] : bytes)
        if (n > most) best = type, most = n;
    return best;
}

// The UD tag in a pack's name: the converter names a UD pack "<model> UD-<quant>" after the source GGUF's file name,
// and that tag is the one quant that names the pack - its blocks are mixed, so no expert type does. Empty when the
// name carries no "UD-" tag.
std::string ud_tag(const core::Json& meta) {
    const core::Json* name = meta.get("name");
    if (name == nullptr || !name->is_string()) return {};
    const std::string s = name->s;
    const size_t at = s.find("UD-");
    if (at == std::string::npos) return {};
    std::string tag = s.substr(at + 3);
    const size_t sp = tag.find_first_of(" \t");
    if (sp != std::string::npos) tag.erase(sp);
    return tag;
}

// The routed experts' format, from experts.layout ("layer gate_up_type down_type offset bytes" per line). A plain pack
// stores its experts in one type and that type names it. A UD pack quantizes its blocks by difficulty, so several
// types share the experts and no one type names the pack: its quant is the UD tag in its name, and a mix whose name
// carries no tag falls back to the majority type, or stays unnamed when no type holds the majority.
std::string experts_quant(const std::string& layout, const core::Json& meta) {
    std::map<std::string, uint64_t> bytes;
    std::istringstream in(layout);
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string layer, gu, down, offset, blob;
        if (!(f >> layer >> gu >> down)) continue;
        f >> offset >> blob;
        char* end = nullptr;
        const unsigned long id = std::strtoul(gu.c_str(), &end, 10);
        if (end == gu.c_str() || *end != '\0') continue;
        const std::string name = ggml_type_name((uint32_t) id);
        if (name.empty() || name == "?" || name == "UNKNOWN") continue;
        const uint64_t n = std::strtoull(blob.c_str(), nullptr, 10);
        bytes[name] += n != 0 ? n : 1;
    }
    if (bytes.size() > 1) {
        const std::string tag = ud_tag(meta);
        if (!tag.empty()) return tag;
    }
    uint64_t total = 0, most = 0;
    for (const auto& [type, n] : bytes) total += n, most = std::max(most, n);
    if (total == 0 || 2 * most <= total) return {};
    return heaviest(bytes);
}

// The dense weights' format: the quantized type with the most bytes among the tensors, else the heaviest full-precision one.
std::string dense_quant(const core::Json& meta) {
    const core::Json* tensors = meta.get("tensors");
    if (tensors == nullptr || !tensors->is_object()) return {};
    std::map<std::string, uint64_t> quantized, full;
    for (const auto& [name, t] : tensors->members) {
        const core::Json* type = t.get("type");
        const core::Json* nb = t.get("bytes");
        if (type == nullptr || !type->is_string()) continue;
        const uint64_t n = nb != nullptr && nb->is_number() ? nb->u64() : 1;
        (full_precision(type->s) ? full : quantized)[type->s] += n;
    }
    return quantized.empty() ? heaviest(full) : heaviest(quantized);
}

}  // namespace

void register_model_shapes(const ModelShape* shapes, size_t count) {
    g_shapes = shapes;
    g_count = count;
}

const ModelShape* model_shapes(size_t& count) {
    count = g_count;
    return g_shapes;
}

PackIdentity identify_pack_meta(const core::Json& meta, const std::string& experts_layout) {
    PackIdentity id;
    id.model = id.quant = kUnknownLabel;
    const core::Json* kv = meta.get("gguf_kv");
    const core::Json* arch = kv != nullptr ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string()) return id;
    for (size_t i = 0; i < g_count; ++i) {
        const ModelShape& e = g_shapes[i];
        if (arch->s != e.arch && (e.alt_arch == nullptr || arch->s != e.alt_arch)) continue;
        const std::string p = std::string(e.prefix) + ".";
        if (!shape_matches(e.layers, *kv, p + "block_count") || !shape_matches(e.width, *kv, p + "embedding_length") ||
            !shape_matches(e.experts, *kv, p + "expert_count"))
            continue;
        id.known = true;
        id.model = e.model;
        id.community_kv = e.community_kv;
        break;
    }
    std::string q;
    if (!experts_layout.empty()) {
        q = experts_quant(experts_layout, meta);
        if (q.empty()) {   // a mixed pack with no UD tag and no majority type: the dense weights do not name it
            id.quant = kUnknownLabel;
            return id;
        }
    } else {
        q = dense_quant(meta);
    }
    if (!q.empty()) id.quant = format_label(q);
    return id;
}

PackIdentity identify_pack(const core::ModelFile& file) {
    std::string layout;
    if (file.find("experts.layout") != nullptr) {
        std::vector<uint8_t> raw;
        std::string err;
        if (file.read("experts.layout", raw, err)) layout.assign(raw.begin(), raw.end());
    }
    return identify_pack_meta(file.meta(), layout);
}

}  // namespace basalt::program
