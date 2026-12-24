#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/q6k_head.hpp"
#include "xolotl/models/qwen4exp/kernels/i8p_head.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/platform/memory.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include "xolotl/log.hpp"

namespace xolotl::core {

NativeHead::~NativeHead() {
    if (i8p_) cudaFree(i8p_);
    if (vproxy_) cudaFree(vproxy_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
}

bool NativeHead::plan_form(const std::vector<std::string>& shards, const ModelFile& mf, Form& out, std::string& err) {
    out = Form{};
    if (const Json* rec = mf.meta().get("head_i8")) {   // the int8 rows, the head's only form
        const Json *in = rec->get("in"), *n = rec->get("out");
        if (in == nullptr || n == nullptr) {
            err = "native head: meta.head_i8 has no shape";
            return false;
        }
        out.weight_bytes = xolotl::kernels::w8a8_plane_bytes((long long) n->u64(), (int) in->u64());
        out.n_out = (int64_t) n->u64();
        out.i8 = true;
        return true;
    }
    try {
        const xolotl::GgufModel model(shards);
        const xolotl::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !xolotl::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        const int n_in = (int) tensor->shape[0], n_out = (int) tensor->shape[1];
        out.weight_bytes = xolotl::kernels::native_mmvq_weight_bytes((int) tensor->type, n_in, n_out);
        out.n_out = n_out;
        out.type = (int) tensor->type;
        if (out.type == 14 && xolotl::kernels::q6k_vhead_supported(n_in, n_out, 1))
            out.vproxy_bytes = xolotl::kernels::q6k_vproxy_bytes(n_in, (int64_t) n_out);
        out.planes = out.type == 8 && xolotl::kernels::q80p_supported(n_in, 1);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out,
                      LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    if (mf.meta().get("head_i8") != nullptr) return load_i8(mf, n_in, n_out, reads, err);
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const xolotl::GgufModel model(shards);
        err = xolotl::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const xolotl::TensorInfo* tensor = model.find("output.weight", &at);
        const xolotl::GgufFile& gguf = model.shard(at);
        if (!tensor || !xolotl::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = xolotl::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, xolotl::kernels::native_q8_1_bytes((int) n_in, 1));
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && xolotl::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (cudaMalloc(&vproxy_, xolotl::kernels::q6k_vproxy_bytes((int) n_in, n_out)) != cudaSuccess) vproxy_ = nullptr;
            cudaGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

NativeHead::Form NativeHead::form() const {
    Form f;
    f.weight_bytes = bytes_;
    f.vproxy_bytes = vproxy_ != nullptr ? xolotl::kernels::q6k_vproxy_bytes(n_in_, (int64_t) n_out_) : 0;
    f.n_out = n_out_;
    f.type = type_;
    f.i8 = i8p_ != nullptr;
    f.planes = planes_planned();
    return f;
}

bool NativeHead::planes_planned() const { return loaded() && type_ == 8 && xolotl::kernels::q80p_supported(n_in_, 1); }

bool NativeHead::load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    const Json* rec = mf.meta().get("head_i8");
    const Json *in = rec->get("in"), *out = rec->get("out"), *so = rec->get("scales_offset");
    const FileRange r = mf.range("head_i8");
    if (in == nullptr || out == nullptr || so == nullptr || r.empty() || (int64_t) in->u64() != n_in ||
        (int64_t) out->u64() != n_out || !xolotl::kernels::i8p_supported((int) n_in) || n_out % 128 != 0) {
        err = "native head: meta.head_i8 does not describe an int8 head of the canonical dimensions";
        return false;
    }
    n_in_ = (int) n_in;
    n_out_ = (int) n_out;
    bytes_ = xolotl::kernels::w8a8_plane_bytes(n_out_, n_in_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes_) != cudaSuccess ||
        cudaMalloc(&scratch_, xolotl::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        cudaGetLastError();
        err = "native head: no room for the int8 head";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int file = reads.file(r.path);
    const uint64_t codes = (uint64_t) n_in_ * (uint64_t) n_out_;
    LoadItem c;
    c.file = file;
    c.off = r.offset;
    c.bytes = codes;
    c.dev = p;
    c.device = dev;
    reads.add(c);
    LoadItem sc = c;
    sc.off = r.offset + so->u64();
    sc.bytes = (uint64_t) n_out_ * 4;
    sc.dev = static_cast<uint8_t*>(p) + ((codes + 15) & ~15ull);
    reads.add(sc);
    i8p_ = p;
    return true;
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    if (i8p_ != nullptr) {   // the int8 rows as bit planes, in place: every kernel of this head reads them
        xolotl::kernels::i8p_pack(i8p_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the int8 head's bit planes failed";
            return false;
        }
    }
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (planes_planned()) {
        xolotl::kernels::q80p_pack(weights_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        xolotl::kernels::q6k_vproxy_pack(weights_, n_in_, n_out_, vproxy_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(vproxy_);
            vproxy_ = nullptr;
        }
        cudaGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (i8p_ != nullptr) {   // W8A8 on the int8 head's planes (the activations rounded once, from the floats)
            xolotl::kernels::w8a8_quantize(mixed, scratch_, n_in_, 1, stream);
            xolotl::kernels::i8p_head(i8p_, n_in_, n_out_, scratch_, 1, logits, stream);
        } else if (type_ == 13) {
            xolotl::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (planes_) {
            xolotl::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            xolotl::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            xolotl::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            xolotl::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (hot_) cudaFree(hot_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err) {
    try {
        const xolotl::GgufModel model(shards);
        err = xolotl::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const xolotl::TensorInfo* t = model.find("token_embd.weight", &at);
        const xolotl::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !xolotl::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = xolotl::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || xolotl::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        LoadItem it;   // the table, read in the caller's pass
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes_;
        if (cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess) {
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            it.dev = d;
            cudaGetDevice(&it.device);
            reads.add(it);
            xolotl::log::warn("xolotl", "native embedding: cannot pin %llu MiB, kept in VRAM instead",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            it.host = (uint8_t*) host_;
            reads.add(it);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
            // the hot rows: without the VRAM for them every row stays on the mapped path
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
                n_hot_ = n_hot;
                cudaGetDevice(&hot_device_);
                LoadItem hot;   // copied from the table once it has landed
                hot.from = (const uint8_t*) host_;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                hot.count = 0;
                reads.add(hot);
            } else {
                if (hot_) cudaFree(hot_);
                hot_ = nullptr;
                cudaGetLastError();
            }
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const bool hot = dev == hot_device_;
    xolotl::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    xolotl::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace xolotl::core
