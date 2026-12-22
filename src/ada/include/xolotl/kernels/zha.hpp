// Hierarchical attention for 128-channel heads. Only the dense global layers use this cache.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::zha {
constexpr int chunk = 64, recent = 1024, max_rows = 8192;
constexpr int summary_step(int heads) { return (heads * 128 * 2 / chunk + 15) & ~15; }
constexpr int row_bytes(bool ink, int heads) { return ink ? heads * 144 : (heads * 132 + 15) & ~15; }
constexpr int ring = recent + chunk;
constexpr uint64_t scratch_bytes(bool ink, int heads, int layers) {
    return 2ull * (max_rows + ring) * row_bytes(ink, heads) +
           uint64_t(layers) * ring * (2 * row_bytes(ink, heads) + sizeof(int));
}
struct Layer {
    uint8_t *k = nullptr, *v = nullptr;          // mapped host leaves in each model's native int8 layout
    uint8_t *ks = nullptr, *vs = nullptr;        // one FP16 key and value per completed chunk, in the KV pool
    uint8_t *stage = nullptr, *tail = nullptr;
    int* tags = nullptr;
    int row = 0, stride = 0, summary_stride = 0, heads = 0;
    bool ink = false;
};
class Cache {
public:
    Cache() = default;
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    ~Cache();
    bool init(bool ink, int heads, int slots, int layers, int64_t context, uint64_t available, std::string& err);
    Layer& bind(int slot, void* ks, void* vs, int step);
    const Layer& operator[](int slot) const { return layers_[slot]; }
    void rebuild(int64_t positions, void* stream) const;
private:
    std::vector<Layer> layers_;
    void* host_ = nullptr;
    uint8_t *mapped_ = nullptr, *stage_ = nullptr;
    int next_ = 0, count_ = 0, heads_ = 0;
    int64_t ctx_ = 0;
    bool ink_ = false;
};
struct Query {
    const int32_t* pos;
    const float* q;
    int heads;
    float scale;
    float* out;   // fp32 prompt or Inkling output
    const float *rel = nullptr, *table = nullptr, *sink = nullptr;
    const float* gate = nullptr;
    int64_t ld = 0;
    void* bf16 = nullptr;  // Glimmer decode
};
void attend(const Layer& layer, Query q, int rows, void* stream);
}  // namespace xolotl::zha
