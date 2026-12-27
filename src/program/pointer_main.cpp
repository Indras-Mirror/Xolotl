// src/program/pointer_main.cpp - xolotl-pointer: the text half of a small "point and press" model (Dexter-1 0.8B, Steelman Labs,
// Apache-2.0: a Qwen3.5-0.8B that reads one instruction + the screen and answers with a mouse step from its hidden states, no text).
//
//   xolotl-pointer --native <Dexter-1-0.8B .gguf> [--context N]
//
// Resident on stdin / stdout.  READY <n_embd> <n_layer>, then per line
//   STEP <in> <out>   ->  OK <rows> <rows reused> <ms>   or   ERR <message>
//   QUIT
// <in>:  int32 {'XPT1', n, keep, n_embd}, int32 pos[n][3] (t, h, w), int32 id[n] (a token, or -1: the next given row), then the
//        given rows in order, float [count of -1][n_embd] (picture and state embeddings)
// <out>: float hidden[n - reused][n_embd], after the final norm: the rows this step read (the caller has the reused ones already).
// Rows [0, keep) are the part that stays while the screen does (instruction + frame): their state is kept, and a step whose first
// `keep` rows and positions are the bytes of the last one's reads only the rest.  Exact: the kept state is the one those rows left.
#include "strata/core/dense_model.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr int32_t kMagic = 0x31545058;   // 'XPT1'
using strata::core::DenseModel;
using Clock = std::chrono::steady_clock;

static_assert(DenseModel::kTapRing >= DenseModel::kPrefillMaxCols, "a piece must fit the ring its hidden rows are read from");

struct Pointer {
    DenseModel model;
    int E = 0;
    int64_t cells = 0;
    std::vector<float> norm;             // output_norm.weight
    std::vector<int32_t> table;          // the M-RoPE table's host copy
    int32_t* d_table = nullptr;
    std::vector<int32_t> pos, last_pos;  // this step's / the kept part's positions and rows
    std::vector<float> rows, last_rows, out;
    std::vector<const float*> ptr;
    std::vector<int32_t> ids, last_ids, at;   // at[i]: the given row of cell i, -1 for a token
    bool have = false;                   // checkpoint 0 holds the state after last_rows

    bool load(const std::string& path, int64_t context, std::string& err) {
        strata::core::DenseOptions o;
        o.prompt_chunk = DenseModel::kPrefillMaxCols;
        strata::GgufFile g(path);
        const auto* arch = g.get("general.architecture");
        const auto* nl = arch ? g.get(arch->s + ".block_count") : nullptr;
        if (!nl) { err = "not a model GGUF: " + path; return false; }
        o.taps = {(int) nl->num() - 1};  // the last layer's rows
        if (!model.load(path, context, err, o) || !model.prefill_setup(o.prompt_chunk, err) || !model.ckpt_init(1, err)) return false;
        E = model.config().n_embd;
        const auto* t = g.find("output_norm.weight");
        if (!t || t->type != 0 || t->shape.size() != 1 || (int) t->shape[0] != E) { err = "output_norm.weight is not F32 [n_embd]"; return false; }
        norm.resize((size_t) E);
        std::memcpy(norm.data(), g.tensor_data(*t), (size_t) E * 4);
        cells = model.max_context() + 64;
        table.resize((size_t) cells * 3);
        if (cudaMalloc((void**) &d_table, table.size() * 4) != cudaSuccess) { err = "no VRAM for the position table"; return false; }
        strata::kernels::mrope_table_set(d_table);
        return true;
    }

    // rows [from, to) through the model, their hidden rows to `dst`; a big screen goes in pieces of kPrefillMaxCols rows (the state carries on)
    bool feed(int64_t from, int64_t to, float* dst, std::string& err) {
        for (int64_t a = from; a < to; a += DenseModel::kPrefillMaxCols)
            if (!feed_piece(a, std::min(to, a + DenseModel::kPrefillMaxCols), dst + (size_t) (a - from) * E, err)) return false;
        return true;
    }

    bool feed_piece(int64_t from, int64_t to, float* dst, std::string& err) {
        const int64_t n = to - from, R = DenseModel::kTapRing;
        ptr.assign((size_t) to, nullptr);
        for (int64_t i = from; i < to; ++i) if (at[(size_t) i] >= 0) ptr[(size_t) i] = rows.data() + (size_t) at[(size_t) i] * E;
        std::vector<int32_t> tok(ids.begin() + from, ids.begin() + to);
        for (int32_t& t : tok) if (t < 0) t = 0;
        model.set_embd_rows(ptr.data(), to);
        const bool ok = model.prefill(tok.data(), n, strata::core::Logits::None, err) && model.sync(err);
        model.set_embd_rows(nullptr, 0);
        if (!ok) return false;
        for (int64_t i = 0; i < n;) {        // row p lies at p % R
            const int64_t at_ring = (from + i) % R, len = std::min(n - i, R - at_ring);
            if (cudaMemcpy(dst + (size_t) i * E, model.ring_taps() + (size_t) at_ring * E, (size_t) len * E * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "reading the hidden rows"; return false; }
            i += len;
        }
        for (int64_t i = 0; i < n; ++i) {
            float* h = dst + (size_t) i * E;
            double ss = 0;
            for (int j = 0; j < E; ++j) ss += (double) h[j] * h[j];
            const float k = (float) (1.0 / std::sqrt(ss / E + model.config().rms_eps));
            for (int j = 0; j < E; ++j) h[j] *= k * norm[(size_t) j];
        }
        return true;
    }

    bool step(const std::string& in, const std::string& to, int64_t& n, int64_t& reused, std::string& err) {
        FILE* f = std::fopen(in.c_str(), "rb");
        if (!f) { err = "cannot read " + in; return false; }
        int32_t h[4];
        size_t kept_given = 0;               // how many given rows lie in [0, keep)
        bool ok = std::fread(h, 4, 4, f) == 4 && h[0] == kMagic && h[3] == E && h[1] > 0 && h[1] <= model.max_context() && h[2] >= 0 && h[2] < h[1];
        if (ok) {
            pos.resize((size_t) h[1] * 3); ids.resize((size_t) h[1]); at.assign((size_t) h[1], -1);
            ok = std::fread(pos.data(), 4, pos.size(), f) == pos.size() && std::fread(ids.data(), 4, ids.size(), f) == ids.size();
            int32_t given = 0;
            for (size_t i = 0; ok && i < ids.size(); ++i) {
                if (ids[i] < 0) at[i] = given++;
                else if (ids[i] >= model.config().n_vocab) ok = false;
            }
            for (int32_t i = 0; i < h[2] && ok; ++i) if (at[(size_t) i] >= 0) kept_given = (size_t) at[(size_t) i] + 1;
            rows.resize((size_t) given * E);
            ok = ok && std::fread(rows.data(), 4, rows.size(), f) == rows.size();
        }
        std::fclose(f);
        if (!ok) { err = "bad step file"; return false; }
        n = h[1];
        const int64_t keep = h[2];
        const auto same_head = [](const auto& kept, const auto& now, size_t count) { return kept.size() == count && std::equal(kept.begin(), kept.end(), now.begin()); };
        const bool same = have && keep > 0 && same_head(last_ids, ids, (size_t) keep) && same_head(last_pos, pos, (size_t) keep * 3) && same_head(last_rows, rows, kept_given * E);
        std::memcpy(table.data(), pos.data(), pos.size() * 4);
        if (cudaMemcpy(d_table, table.data(), pos.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "writing the position table"; return false; }
        reused = same ? keep : 0;
        out.resize((size_t) (n - reused) * E);
        if (same) {
            if (!model.ckpt_restore(0, err)) return false;
        } else {
            have = false;
            model.reset();
            if (!feed(0, keep, out.data(), err)) return false;
            if (keep > 0) {
                if (!model.ckpt_save(0, err)) return false;
                last_pos.assign(pos.begin(), pos.begin() + keep * 3); last_rows.assign(rows.begin(), rows.begin() + (long) kept_given * E); last_ids.assign(ids.begin(), ids.begin() + keep);
                have = true;
            }
        }
        if (!feed(keep, n, out.data() + (size_t) (keep - reused) * E, err)) { have = false; return false; }
        f = std::fopen(to.c_str(), "wb");
        ok = f && std::fwrite(out.data(), 4, out.size(), f) == out.size();
        if (f) ok = std::fclose(f) == 0 && ok;
        if (!ok) err = "cannot write " + to;
        return ok;
    }
};
}  // namespace

int main(int argc, char** argv) {
    std::string path, err;
    int64_t context = 2048;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--native" && i + 1 < argc) path = argv[++i];
        else if (a == "--context" && i + 1 < argc) context = std::atoll(argv[++i]);
        else { std::fprintf(stderr, "usage: xolotl-pointer --native <model.gguf> [--context N]\n"); return 2; }
    }
    if (path.empty()) { std::fprintf(stderr, "xolotl-pointer: --native is missing\n"); return 2; }
    Pointer p;
    try {
        if (!p.load(path, context, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) { std::printf("ERR %s\n", e.what()); return 1; }
    std::printf("READY %d %d\n", p.E, p.model.config().n_layer);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") break;
        const size_t sp = line.rfind(' ');
        if (line.rfind("STEP ", 0) != 0 || sp <= 5) { std::printf("ERR expected: STEP <in> <out>\n"); std::fflush(stdout); continue; }
        const auto t0 = Clock::now();
        int64_t n = 0, reused = 0;
        err.clear();
        if (p.step(line.substr(5, sp - 5), line.substr(sp + 1), n, reused, err))
            std::printf("OK %lld %lld %.1f\n", (long long) n, (long long) reused, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        else std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
    }
    return 0;
}
