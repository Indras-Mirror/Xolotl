// The DeepSeek-V4.1 image encoder when the card is short of room, on random weights (no model file).
//
//   ds41_vision_reserve_test
//
// Writes a one-layer deepseek41v projector and encodes a small and a large picture with fresh encoders as the reference.
// Then, with the card filled: the projector upload and the large picture's work buffers are refused with no CUDA error
// left behind, and the small picture still reserves. With the room given back (what the expert tier's lend does), the
// same encoder encodes both pictures bit for bit as the fresh ones did. A driver that pages device memory (Windows, WSL2)
// grants what the card has no room for, so nothing is refused there and the session asks for the room first: the bytes it
// asks for are checked against what a fresh encoder takes. Exit status 77 without a CUDA device, or when
// the card stops answering the harness's calls and nothing had failed yet (the operation that said no is printed, and
// the checks after it are skipped rather than run against a dead context); 1 when any check failed, including one that
// failed before such a stop.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xolotl::models::deepseek41;

namespace {

constexpr int E = 1024, F = 2816, QKV = 3 * E, MERGED = 9 * E, PROJ = 256;
int g_fail = 0, g_ran = 0;

void check(const std::string& what, bool ok) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    ++g_ran;
    g_fail += !ok;
}

// A refusal to expect of a card without room; a driver that pages has none to give.
void refused(const std::string& what, bool ok) {
    if (xolotl::platform::gpu_memory_pages()) std::printf("%-72s %s\n", what.c_str(), "granted, this driver pages");
    else check(what, ok);
}

// ---- a GGUF writer (tensors as flat rows: the projector checks type and element count) ----------------------------------
struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, const std::vector<float>& v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, uint32_t type, const void* p, size_t elems, size_t esz) {
        str(infos, name); put<uint32_t>(infos, 1); put<uint64_t>(infos, elems);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), (const uint8_t*) p, (const uint8_t*) p + elems * esz);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        return h + std::string((const char*) data.data(), data.size());
    }
};

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

void write_projector(const char* path) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "deepseek41v");
    g.kv_u32("clip.vision.image_size", 1024);
    g.kv_u32("clip.vision.patch_size", kVisionPatch);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", 1);
    g.kv_u32("clip.vision.attention.head_count", 16);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 3);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    const auto f32 = [&](const std::string& n, size_t elems, float scale, float offset = 0.f) {
        std::vector<float> v(elems);
        for (float& x : v) x = offset + scale * nd(rng);
        g.tensor(n, 0, v.data(), elems, 4);
    };
    const auto bf = [&](const std::string& n, size_t elems, size_t fan_in) {
        const float s = 1.f / std::sqrt((float) fan_in);
        std::vector<uint16_t> v(elems);
        for (uint16_t& x : v) x = bf16(s * nd(rng));
        g.tensor(n, 30, v.data(), elems, 2);
    };
    f32("v.patch_embd.weight", (size_t) E * kVisionPatchValues, 1.f / std::sqrt((float) kVisionPatchValues));
    f32("v.patch_embd.bias", E, 0.02f);
    f32("v.post_ln.weight", E, 0.05f, 1.f);
    bf("mm.1.weight", (size_t) MERGED * PROJ, MERGED);
    f32("mm.1.bias", PROJ, 0.02f);
    bf("mm.2.weight", (size_t) PROJ * PROJ, PROJ);
    f32("mm.2.bias", PROJ, 0.02f);
    f32("v.token_embd.img_start", PROJ, 1.f);
    f32("v.token_embd.img_end", PROJ, 1.f);
    f32("v.image_newline", PROJ, 1.f);
    f32("v.blk.0.ln1.weight", E, 0.05f, 1.f);
    f32("v.blk.0.ln2.weight", E, 0.05f, 1.f);
    f32("v.blk.0.attn_qkv.bias", QKV, 0.02f);
    f32("v.blk.0.attn_out.bias", E, 0.02f);
    bf("v.blk.0.attn_qkv.weight", (size_t) QKV * E, E);
    bf("v.blk.0.attn_out.weight", (size_t) E * E, E);
    bf("v.blk.0.ffn_gate.weight", (size_t) F * E, E);
    bf("v.blk.0.ffn_up.weight", (size_t) F * E, E);
    bf("v.blk.0.ffn_down.weight", (size_t) E * F, F);
    const std::string b = g.bytes();
    std::FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size()) { std::printf("cannot write %s\n", path); std::exit(2); }
    std::fclose(f);
}

struct Picture {
    VisionPlan plan;
    std::vector<float> rows;
};

Picture picture(int w, int h, uint32_t seed, const xolotl::vision::Mmproj& mp) {
    xolotl::vision::Image img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * h * 3);
    std::mt19937 rng(seed);
    for (uint8_t& c : img.rgb) c = (uint8_t) (rng() & 0xff);
    Picture p;
    p.plan = plan_image(w, h, mp.hp().merge, mp.hp().min_pixels);
    image_patches(img, p.plan, p.rows);
    return p;
}

// Holds device memory until no more than `left` bytes stay free to allocate: an integrated GPU's driver also hands out
// the host's RAM, past what gpu_mem_info lets a plan spend.
//
// A card that cannot be made scarce is the scenario, not a fault: the loop ends when the room is down to `left` or when
// the driver starts refusing, whichever comes first. What would make the checks that follow meaningless is a card that
// does not come back when the hold is given up - a refused release, or a memory query that has stopped answering - so
// `release` asks the card afterwards and `healthy` reports whether the room came back. `why` names the first operation
// that said no, which is what a skip has to print to be worth reading.
struct Fill {
    std::vector<void*> held;
    size_t free_after = 0;
    const char* failed_op = nullptr;                  // the first CUDA call here that did not succeed
    cudaError_t failed_code = cudaSuccess;
    size_t free_before = 0;                           // what the query said before anything was held
    size_t held_bytes = 0;                            // and what this fill actually managed to hold
    cudaError_t after_code = cudaSuccess;             // and after the hold was given back
    size_t free_returned = 0;
    bool released = false;

    explicit Fill(size_t left) {
        size_t chunk = (size_t) 256 << 20;
        for (;;) {
            size_t free_b = 0, total_b = 0;
            note("cudaMemGetInfo", cudaMemGetInfo(&free_b, &total_b));
            if (held.empty() && free_before == 0) free_before = free_b;
            if (xolotl::core::current_device_integrated())
                free_b = std::min(total_b, std::max<size_t>(free_b, (size_t) xolotl::platform::available_memory()));
            free_after = free_b;
            if (free_b <= left) break;
            const size_t want = std::min(chunk, free_b - left);
            void* p = nullptr;
            if (want >= ((size_t) 1 << 20) && cudaMalloc(&p, want) == cudaSuccess) {
                held.push_back(p);
                held_bytes += want;
                continue;
            }
            cudaGetLastError();   // out of room is what we came here to create
            if (chunk <= ((size_t) 2 << 20) || want < ((size_t) 1 << 20)) break;
            chunk /= 2;
        }
        cudaGetLastError();
    }
    Fill(const Fill&) = delete;
    Fill& operator=(const Fill&) = delete;
    ~Fill() { release(); }

    // Gives the room back and asks the card, in the same words it answered with before, whether it is there.
    void release() {
        if (released) return;
        released = true;
        for (void* p : held) note("cudaFree", cudaFree(p));
        held.clear();
        size_t total_now = 0;
        after_code = cudaMemGetInfo(&free_returned, &total_now);
        cudaGetLastError();
    }

    // The checks that follow a fill assume the card was answering while it was being filled. A query that had already
    // stopped answering leaves `free_after` reading zero with nothing held, which is how one of these runs came to look
    // like an emptied card it could not refill.
    bool engaged() const { return failed_op == nullptr; }

    bool healthy() const {
        if (failed_op != nullptr) return false;
        if (after_code != cudaSuccess) return false;
        return free_returned + ((size_t) 2 << 30) >= free_before;   // a couple of chunks is all a fill took back
    }

    std::string why() const {
        char buf[224];
        if (failed_op != nullptr)
            std::snprintf(buf, sizeof buf, "%s returned %d (%s)", failed_op, (int) failed_code, cudaGetErrorString(failed_code));
        else if (after_code != cudaSuccess)
            std::snprintf(buf, sizeof buf, "cudaMemGetInfo after the release returned %d (%s)", (int) after_code,
                          cudaGetErrorString(after_code));
        else
            std::snprintf(buf, sizeof buf, "the card kept %zu MiB of the %zu MiB it was given back",
                          free_before > free_returned ? (free_before - free_returned) >> 20 : 0, free_before >> 20);
        return buf;
    }

  private:
    void note(const char* op, cudaError_t e) {
        if (e == cudaSuccess || failed_op != nullptr) return;
        failed_op = op;
        failed_code = e;
    }
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool finite(const std::vector<float>& a) {
    return !a.empty() && std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); });
}

// A card that stops talking is neither a pass nor a fail: it means the checks after here would measure a dead context.
// What already failed still decides, so a real regression can never reach a reader as a skip.
int skip(const std::string& why, const std::string& rest) {
    std::printf("%s: %s; %d checks ran, %d failed; %s\n", g_fail ? "STOPPED" : "SKIPPED", why.c_str(), g_ran, g_fail,
                rest.c_str());
    return g_fail ? 1 : 77;
}

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }
    const char* path = "ds41_vision_reserve_test.gguf";
    write_projector(path);
    std::string err;
    xolotl::vision::Mmproj mp;
    if (!mp.open(xolotl::core::FileRange(path), err, "deepseek41v")) { std::printf("%s\n", err.c_str()); std::remove(path); return 1; }
    const Picture small = picture(100, 80, 1, mp), large = picture(1800, 1350, 2, mp);
    std::printf("small %d patches, %d rows; large %d patches, %d rows\n", small.plan.n_patches(), small.plan.n_tokens(),
                large.plan.n_patches(), large.plan.n_tokens());
    VisionBlas blas;

    // the reference: each picture on a fresh encoder
    std::vector<float> ref_small, ref_large;
    for (const Picture* p : {&small, &large}) {
        VisionEncoder fresh;
        err.clear();
        const bool ok = fresh.init(mp, blas, err) && fresh.encode(p->rows, p->plan, p == &small ? ref_small : ref_large, err);
        check("fresh encoder, " + std::string(p == &small ? "small" : "large") + " picture" + (ok ? "" : ": " + err), ok);
        if (!ok) { std::remove(path); return 1; }
    }
    check("the reference blocks are finite", finite(ref_small) && finite(ref_large));
    {
        VisionEncoder fresh;
        size_t before = 0, after = 0, total_b = 0;
        err.clear();
        const bool ok = cudaMemGetInfo(&before, &total_b) == cudaSuccess && fresh.init(mp, blas, err) && !fresh.holds(large.plan) &&
                        fresh.reserve(large.plan, err) && fresh.holds(large.plan) && cudaMemGetInfo(&after, &total_b) == cudaSuccess;
        const size_t took = before > after ? before - after : 0;
        const size_t asked = mp.tensor_bytes() + VisionEncoder::work_bytes(large.plan, PROJ);
        constexpr size_t slack = (size_t) 64 << 20;   // allocations round up, and small ones share a block
        check("the bytes to ask for (" + std::to_string(asked >> 20) + " MiB) are what an encoder takes (" + std::to_string(took >> 20) + " MiB)",
              ok && took <= asked + slack && asked <= took + slack);
    }

    VisionEncoder enc;
    err.clear();
    check("encoder init", enc.init(mp, blas, err));
    std::vector<float> out;
    err.clear();
    check("small picture before the card is filled", enc.encode(small.rows, small.plan, out, err) && same(out, ref_small));
    Fill fill((size_t) 64 << 20);   // far below the large picture's buffers, above the small one's
    std::printf("card filled: %zu MiB free, %zu MiB held\n", fill.free_after >> 20, fill.held_bytes >> 20);
    if (!fill.engaged()) {
        std::remove(path);
        return skip(fill.why(), "the card was never filled, so the refusals below would prove nothing");
    }
    err.clear();
    const bool reserved = enc.reserve(large.plan, err);
    refused("large picture's work buffers are refused" + (reserved ? std::string() : ": " + err),
            !reserved && err.find("work buffers") != std::string::npos);
    check("no CUDA error left behind by the refusal", cudaGetLastError() == cudaSuccess);
    err.clear();
    check("small picture still reserves in the room left", enc.reserve(small.plan, err));
    check("no CUDA error left behind", cudaGetLastError() == cudaSuccess);
    fill.release();
    if (!fill.healthy()) {
        std::remove(path);
        return skip(fill.why(), "the recovery path is not measured");
    }
    Fill tight((size_t) 8 << 20);   // below the projector's weights
    std::printf("card filled: %zu MiB free, %zu MiB held\n", tight.free_after >> 20, tight.held_bytes >> 20);
    if (!tight.engaged()) {
        std::remove(path);
        return skip(tight.why(), "the card was never filled, so the projector refusal would prove nothing");
    }
    {
        VisionEncoder late;
        err.clear();
        const bool loaded = late.init(mp, blas, err);
        refused("projector upload is refused" + (loaded ? std::string() : ": " + err), !loaded && !err.empty());
        check("no CUDA error left behind by the refusal", cudaGetLastError() == cudaSuccess);
    }
    tight.release();
    if (!tight.healthy()) {
        std::remove(path);
        return skip(tight.why(), "the recovery path is not measured");
    }
    // the room is back: the same encoder grows its buffers again and encodes as a fresh one does
    err.clear();
    const bool ok_large = enc.encode(large.rows, large.plan, out, err);
    check("large picture after the room is back" + (ok_large ? std::string() : ": " + err), ok_large && same(out, ref_large));
    err.clear();
    const bool ok_small = enc.encode(small.rows, small.plan, out, err);
    check("small picture after the large one" + (ok_small ? std::string() : ": " + err), ok_small && same(out, ref_small));
    check("no CUDA error at the end", cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess);
    std::remove(path);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
