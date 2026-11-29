#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#endif

#include "bench_ds41_attn.cuh"
#include "ds41_attn_dispatch.hpp"
#include "ds41_ops.hpp"

#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cwchar>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ds41_attn;
constexpr int capacity = 131072;
constexpr int ring = window + 16;
constexpr int index_width = 128;
constexpr int index_heads = 32;
constexpr int flush_words = (128 << 20) / sizeof(uint32_t);
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

bool enabled(const char * name) {
    const auto * value = std::getenv(name);
    return value && std::string(value) == "1";
}

void require_5080_idle() {
#ifdef _WIN32
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    require(snapshot != INVALID_HANDLE_VALUE, "RTX 5080 refused: could not snapshot Windows processes");
    PROCESSENTRY32W entry = {};
    entry.dwSize = sizeof(entry);
    bool found = false;
    BOOL more = Process32FirstW(snapshot, &entry);
    const bool started = more != FALSE;
    for (; more; more = Process32NextW(snapshot, &entry)) {
        if (_wcsicmp(entry.szExeFile, L"ds41_generate.exe") == 0 ||
            _wcsicmp(entry.szExeFile, L"ds41_generate") == 0) {
            found = true;
            break;
        }
    }
    const DWORD status = found ? ERROR_SUCCESS : GetLastError();
    CloseHandle(snapshot);
    require(!found, "RTX 5080 refused: ds41_generate is running");
    require(started && status == ERROR_NO_MORE_FILES, "RTX 5080 refused: could not enumerate Windows processes");
#else
    require(false, "RTX 5080 refused: this mode requires a Windows process check");
#endif
}

constexpr int quick_repeats = 10;
constexpr double fp64_target = 1e-5;
constexpr int full_contexts[] = {4096, 32768, 65536, 131072};
constexpr int quick_contexts[] = {4096, 131072};
constexpr int full_rows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 128, 256, 512};
constexpr int quick_rows[] = {1, 4, 7, 16, 24, 32, 48, 64, 512};

template<typename F>
void sweep(bool quick, F run) {
    auto cases = [&](const auto & contexts, const auto & row_counts) {
        for (int occupied : contexts)
            for (int rows : row_counts)
                for (int ratio : {1, 2})
                    run(occupied, rows, ratio);
    };
    if (quick) cases(quick_contexts, quick_rows);
    else cases(full_contexts, full_rows);
}

struct Graphs {
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 128 + ggml_graph_overhead() * 16, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;

    ~Graphs() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_cgraph * graph(ggml_tensor * out) {
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        return graph;
    }
    void allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buffer != nullptr, "could not allocate ggml tensors");
    }
};

template<typename T>
void put(ggml_tensor * tensor, const std::vector<T> & data) {
    require(data.size() * sizeof(T) <= ggml_nbytes(tensor), "input exceeds tensor size");
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(T));
}
template<typename T>
std::vector<T> read(ggml_tensor * tensor) {
    std::vector<T> data(ggml_nbytes(tensor) / sizeof(T));
    ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    return data;
}
void compute(ggml_backend_t backend, ggml_cgraph * graph) {
    require(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph compute failed");
}

ggml_tensor * rope(ggml_context * c, ggml_tensor * x, ggml_tensor * positions, bool inverse = false) {
    auto rotate = inverse ? ggml_rope_ext_back : ggml_rope_ext;
    return ggml_rope_set_offset(rotate(c, x, positions, nullptr, 64, GGML_ROPE_TYPE_NORMAL, 65536,
                                      160000.0f, 1.0f / 16, 1, 1 / (1 + 0.1f * std::log(16.0f)), 32, 1),
                                int(x->ne[0]) - 64);
}

struct Samples {
    double median, p95;
};

struct Timer {
    cudaStream_t stream;
    uint32_t * eviction = nullptr;
    cudaEvent_t start = nullptr, finish = nullptr;

    explicit Timer(cudaStream_t stream) : stream(stream) {
        check(cudaMalloc(reinterpret_cast<void **>(&eviction), flush_words * sizeof(uint32_t)));
        check(cudaMemsetAsync(eviction, 0, flush_words * sizeof(uint32_t), stream));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&finish));
    }
    ~Timer() {
        cudaEventDestroy(start);
        cudaEventDestroy(finish);
        cudaFree(eviction);
    }
    template<typename F>
    Samples measure(F operation, int repeats, bool cold) {
        for (int i = 0; i < 3; ++i) operation();
        check(cudaStreamSynchronize(stream));
        std::vector<float> samples;
        for (int i = 0; i < repeats; ++i) {
            if (cold) flush(eviction, flush_words, stream);
            check(cudaEventRecord(start, stream));
            operation();
            check(cudaGetLastError());
            check(cudaEventRecord(finish, stream));
            check(cudaEventSynchronize(finish));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, start, finish));
            samples.push_back(elapsed * 1000);
        }
        std::sort(samples.begin(), samples.end());
        return {(samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2,
                samples[(95 * repeats + 99) / 100 - 1]};
    }
};

// Stable input across toolchains. Scale bands produce both small and large scores.
struct Fixture {
    uint32_t state = 0x6ad94bd7;
    float sample(float amplitude) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (int(state >> 22) - 512) * (amplitude / 512);
    }
    std::vector<float> values(size_t count, float amplitude) {
        std::vector<float> values(count);
        for (auto & value : values) value = sample(amplitude);
        return values;
    }
};

struct Error {
    double rel_l2 = 0, max_abs = 0;
    size_t nonfinite = 0;
};

template<typename T>
Error compare(const float * actual, const T * expected, size_t count) {
    Error error;
    double squares = 0, norm = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            ++error.nonfinite;
            continue;
        }
        const double diff = double(actual[i]) - expected[i];
        squares += diff * diff;
        norm += double(expected[i]) * expected[i];
        error.max_abs = std::max(error.max_abs, std::abs(diff));
    }
    error.rel_l2 = std::sqrt(squares / std::max(norm, 1e-30));
    return error;
}

// Compare each lane's path disagreement to CUR's error, without dividing by zero.
std::array<size_t, 6> rounding_bins(const float * cur, const float * fused, const double * ref, size_t count) {
    std::array<size_t, 6> bins = {};
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(cur[i]) || !std::isfinite(fused[i]) || !std::isfinite(ref[i])) continue;
        const double baseline = std::abs(double(cur[i]) - ref[i]);
        const double delta = std::abs(double(fused[i]) - cur[i]);
        if (baseline == 0) ++bins[delta == 0 ? 4 : 5];
        else if (delta <= 0.5 * baseline) ++bins[0];
        else if (delta <= baseline) ++bins[1];
        else if (delta <= 2 * baseline) ++bins[2];
        else ++bins[3];
    }
    return bins;
}

std::vector<int32_t> select_ids(const std::vector<float> & scores, const std::vector<float> & visibility,
                                int graph_cap, const std::vector<float> & candidate_scores) {
    const int rows = int(visibility.size());
    std::vector<int32_t> result(rows * selected);
    for (int t = 0; t < rows; ++t) {
        const int visible = int(visibility[t]);
        const float * score = scores.data() + size_t(t) * graph_cap;
        require(std::all_of(score, score + visible, [](float x) { return std::isfinite(x); }),
                "nonfinite score in visible index range");
        std::vector<int32_t> ids(visible);
        std::iota(ids.begin(), ids.end(), 0);
        if (!candidate_scores.empty() && visible > 2048 * 8) {
            // Candidate source fixture: rank eight-row blocks and pin the newest.
            const float * source = candidate_scores.data() + size_t(t) * graph_cap;
            require(std::all_of(source, source + visible, [](float x) { return std::isfinite(x); }),
                    "nonfinite candidate source score");
            std::vector<int32_t> blocks((visible + 7) / 8);
            std::iota(blocks.begin(), blocks.end(), 0);
            std::vector<float> rank(blocks.size());
            for (int block : blocks) {
                rank[block] = *std::max_element(source + block * 8, source + std::min(visible, (block + 1) * 8));
            }
            rank.back() = std::numeric_limits<float>::infinity();
            std::partial_sort(blocks.begin(), blocks.begin() + 2048, blocks.end(), [&](int a, int b) {
                return rank[a] == rank[b] ? a < b : rank[a] > rank[b];
            });
            ids.clear();
            for (int i = 0; i < 2048; ++i) {
                for (int id = blocks[i] * 8; id < std::min(visible, (blocks[i] + 1) * 8); ++id) ids.push_back(id);
            }
        }
        std::partial_sort(ids.begin(), ids.begin() + selected, ids.end(), [&](int a, int b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        });
        std::sort(ids.begin(), ids.begin() + selected);
        std::copy_n(ids.begin(), selected, result.begin() + t * selected);
    }
    return result;
}

bool run_case(ggml_backend_t backend, Timer & timer, int occupied, int rows, int ratio, int repeats, bool legacy,
              std::ostream & latency, std::ostream & errors, bool dispatch_test = false) {
    Graphs graphs;
    auto * c = graphs.ctx;
    const int pos0 = occupied - rows;
    const int occupied_comp = occupied / ratio;
    int graph_cap = 1;
    while (graph_cap < occupied_comp) graph_cap *= 2;
    auto * packed = ggml_new_tensor_2d(c, GGML_TYPE_NVFP4, width, capacity / ratio + 1);
    auto * index_cache = ggml_new_tensor_2d(c, GGML_TYPE_MXFP4, index_width, capacity / ratio + 1);
    auto * kv_in = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 1, occupied_comp);
    auto * index_in = ggml_new_tensor_3d(c, GGML_TYPE_F32, index_width, 1, occupied_comp);
    auto * comp_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, occupied_comp);
    auto * write_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, occupied_comp);
    auto * kv_quant = ggml_dsv41_fake_quant(c, rope(c, kv_in, comp_pos), int(strata::v41::Ds41Quant::FP4_E4M3_16));
    auto * index_quant = ggml_dsv41_fake_quant(c, rope(c, index_in, comp_pos), int(strata::v41::Ds41Quant::FP4_POW2_32));
    auto * writers = graphs.graph(ggml_set_rows(c, packed, ggml_reshape_2d(c, kv_quant, width, occupied_comp), write_ids));
    ggml_build_forward_expand(writers, ggml_set_rows(c, index_cache,
        ggml_reshape_2d(c, index_quant, index_width, occupied_comp), write_ids));

    auto * iq_in = ggml_new_tensor_3d(c, GGML_TYPE_F32, index_width, index_heads, rows);
    auto * iw = ggml_new_tensor_2d(c, GGML_TYPE_F32, index_heads, rows);
    auto * nvis = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, rows);
    auto * q_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, rows);
    // WMMA's production guard requires values representable exactly as normal FP16.
    auto * iq = ggml_dsv41_fake_quant(c, rope(c, iq_in, q_pos),
                                      int(strata::v41::Ds41Quant::FP4_POW2_32));
    auto * iq_graph = graphs.graph(iq);
    auto * ik = ggml_view_3d(c, index_cache, index_width, 1, graph_cap, index_cache->nb[1], index_cache->nb[1], 0);
    const auto iq_op = iq->op;
    iq->op = GGML_OP_NONE;
    auto * score = ggml_lightning_indexer(c, iq, ik, iw, nvis);
    auto * score_graph = graphs.graph(score);
    iq->op = iq_op;

    auto * raw_in = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 1, ring + rows);
    auto * raw_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, ring + rows);
    auto * raw_rotated = ggml_dsv41_fake_quant(c, rope(c, raw_in, raw_pos), int(strata::v41::Ds41Quant::FP8_POW2_32));
    auto * ring_bf16 = ggml_cast(c, ggml_view_2d(c, raw_rotated, width, ring, raw_rotated->nb[2], 0), GGML_TYPE_BF16);
    auto * pass = ggml_view_2d(c, raw_rotated, width, rows, raw_rotated->nb[2], ring * raw_rotated->nb[2]);
    auto * raw = ggml_concat(c, ggml_cast(c, ring_bf16, GGML_TYPE_F32), pass, 1);
    auto * raw_graph = graphs.graph(raw);
    const auto ring_op = ring_bf16->op;
    const auto pass_op = pass->op;
    ring_bf16->op = pass->op = GGML_OP_NONE;
    auto * window_prep_graph = graphs.graph(raw);
    ring_bf16->op = ring_op;
    pass->op = pass_op;
    auto * q_in = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, heads, rows);
    auto * q = rope(c, q_in, q_pos);
    auto * q_graph = graphs.graph(q);
    auto * wi = ggml_new_tensor_2d(c, GGML_TYPE_I32, window, rows);
    auto * ci = ggml_new_tensor_2d(c, GGML_TYPE_I32, selected, rows);
    auto * mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, padded, 1, 1, rows);
    auto * sinks = ggml_new_tensor_1d(c, GGML_TYPE_F32, heads);

    // Build compute-only graphs over the same resident tensors as the combined graph.
    const auto raw_op = raw->op;
    const auto q_op = q->op;
    raw->op = q->op = GGML_OP_NONE;
    auto * gathered = ggml_dsv41_kv_gather(c, raw, wi, packed, ci, padded - candidates);
    auto * gather_graph = graphs.graph(gathered);
    auto * kv = ggml_reshape_4d(c, gathered, width, padded, 1, rows);
    auto * q4 = ggml_permute(c, ggml_reshape_4d(c, q, width, heads, 1, rows), 0, 2, 1, 3);
    auto * cur = ggml_flash_attn_ext(c, q4, kv, kv, mask, scale, 0, 0);
    ggml_flash_attn_ext_add_sinks(cur, sinks);
    auto * current_graph = graphs.graph(cur);
    ggml_tensor * dispatch_out = nullptr;
    ggml_cgraph * dispatch_graph = nullptr;
#ifdef GGML_CUDA_CUSTOM_MAGIC
    if (dispatch_test) {
        dispatch_out = fused_graph(c, q, raw, packed, wi, ci, mask, sinks);
        dispatch_graph = graphs.graph(dispatch_out);
        for (int i = 0; i < ggml_graph_n_nodes(dispatch_graph); ++i) {
            const auto op = ggml_graph_node(dispatch_graph, i)->op;
            require(op != GGML_OP_DSV41_KV_GATHER && op != GGML_OP_FLASH_ATTN_EXT,
                    "fused graph unexpectedly materializes CUR attention");
        }
    }
#endif
    const auto gather_op = gathered->op;
    gathered->op = GGML_OP_NONE;
    auto * attention_graph = graphs.graph(cur);
    gathered->op = gather_op;
    raw->op = raw_op;
    q->op = q_op;

    auto * packed_diag = ggml_new_tensor_1d(c, GGML_TYPE_I8, int64_t(rows) * selected * packed_bytes);
    auto * unpacked_diag = ggml_new_tensor_1d(c, GGML_TYPE_F16, int64_t(rows) * selected * width);
    auto * fused_out = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, heads, rows);
    const int splits = legacy ? 1 : fused_splits(rows);
    auto * scratch = splits > 1
        ? ggml_new_tensor_1d(c, GGML_TYPE_F32, int64_t(rows) * splits * heads * (width + 1))
        : nullptr;
    auto * ref_out = ggml_dup_tensor(c, fused_out);
    auto * ref_lse = ggml_new_tensor_2d(c, GGML_TYPE_F32, heads, rows);
    auto * fused_lse = ggml_dup_tensor(c, ref_lse);
    const auto cur_op = cur->op;
    cur->op = GGML_OP_NONE;
    auto * back_cur = rope(c, ggml_reshape_3d(c, cur, width, heads, rows), q_pos, true);
    auto * back_fused = rope(c, fused_out, q_pos, true);
    auto * back_ref = rope(c, ref_out, q_pos, true);
    auto * inverse = graphs.graph(back_cur);
    ggml_build_forward_expand(inverse, back_fused);
    ggml_build_forward_expand(inverse, back_ref);
    cur->op = cur_op;

    graphs.allocate(backend);
    Fixture fixture;
    require(packed->nb[1] == packed_bytes && index_cache->nb[1] == 68, "unexpected packed row stride");
    std::vector<int32_t> physical(occupied_comp), positions(occupied_comp), query_pos(rows), window_pos(ring + rows);
    std::iota(physical.begin(), physical.end(), 0);
    for (int i = 0; i < occupied_comp; ++i) positions[i] = i * ratio;
    std::iota(query_pos.begin(), query_pos.end(), pos0);
    for (int i = pos0 - ring; i < pos0 + rows; ++i) {
        window_pos[i < pos0 ? i % ring : ring + i - pos0] = i;
    }
    put(comp_pos, positions);
    put(write_ids, physical);
    put(q_pos, query_pos);
    put(raw_pos, window_pos);
    put(kv_in, fixture.values(ggml_nelements(kv_in), 1.25f));
    put(index_in, fixture.values(ggml_nelements(index_in), 1.0f));
    put(raw_in, fixture.values(ggml_nelements(raw_in), 1.25f));
    put(q_in, fixture.values(ggml_nelements(q_in), 1.25f));
    put(iq_in, fixture.values(ggml_nelements(iq_in), 1.0f));
    put(iw, fixture.values(ggml_nelements(iw), 1.0f / 64));
    put(sinks, fixture.values(heads, 2.0f));
    std::vector<float> visibility(rows);
    std::vector<int32_t> window_ids(rows * window);
    std::vector<ggml_fp16_t> masks(rows * padded, ggml_fp32_to_fp16(neg_inf));
    for (int t = 0; t < rows; ++t) {
        visibility[t] = float((query_pos[t] + 1) / ratio);
        for (int j = 0; j < window; ++j) {
            const int pos = query_pos[t] - window + 1 + j;
            window_ids[t * window + j] = pos < pos0 ? pos % ring : ring + pos - pos0;
        }
        std::fill_n(masks.begin() + t * padded, candidates, ggml_fp32_to_fp16(0.0f));
        if (dispatch_test) {
            // Exercise both mask sources while leaving the physical IDs valid for CUR.
            masks[t * padded + t % window] = ggml_fp32_to_fp16(neg_inf);
            masks[t * padded + window + t % selected] = ggml_fp32_to_fp16(neg_inf);
        }
    }
    put(wi, window_ids);
    put(mask, masks);
    put(nvis, visibility);
    compute(backend, writers);
    compute(backend, raw_graph);
    compute(backend, q_graph);
    compute(backend, iq_graph);
    compute(backend, score_graph);
    check(cudaStreamSynchronize(timer.stream));
    std::vector<float> candidate_scores;
    if (ratio == 1 && occupied_comp > 2048 * 8) {
        candidate_scores = read<float>(score);
        put(iq_in, fixture.values(ggml_nelements(iq_in), 1.0f));
        put(iw, fixture.values(ggml_nelements(iw), 1.0f / 64));
        compute(backend, iq_graph);
        compute(backend, score_graph);
        check(cudaStreamSynchronize(timer.stream));
    }
    put(ci, select_ids(read<float>(score), visibility, graph_cap, candidate_scores));

    const Inputs in {ggml_get_data_f32(q), ggml_get_data_f32(raw), static_cast<const uint8_t *>(packed->data),
                     static_cast<const int32_t *>(wi->data), static_cast<const int32_t *>(ci->data),
                     static_cast<const half *>(mask->data), ggml_get_data_f32(sinks)};
    auto packed_gather = [&] { gather_packed(in, static_cast<uint8_t *>(packed_diag->data), rows, timer.stream); };
    auto diag_unpack = [&] { unpack(static_cast<const uint8_t *>(packed_diag->data),
                                    static_cast<half *>(unpacked_diag->data), rows, timer.stream); };
    auto fused_call = [&] {
        fused(in, ggml_get_data_f32(fused_out), ggml_get_data_f32(fused_lse),
              scratch ? ggml_get_data_f32(scratch) : nullptr, rows, legacy, timer.stream);
    };
    compute(backend, current_graph);
    packed_gather();
    diag_unpack();
    fused_call();
    reference(in, static_cast<const half *>(gathered->data), ggml_get_data_f32(ref_out),
              ggml_get_data_f32(ref_lse), rows, timer.stream);
    check(cudaGetLastError());
    compute(backend, inverse);
    check(cudaStreamSynchronize(timer.stream));

    auto gathered_host = read<uint16_t>(gathered);
    auto unpacked_host = read<uint16_t>(unpacked_diag);
    for (int t = 0; t < rows; ++t) {
        require(std::equal(unpacked_host.begin() + size_t(t) * selected * width,
                           unpacked_host.begin() + size_t(t + 1) * selected * width,
                           gathered_host.begin() + (size_t(t) * padded + window) * width),
                "standalone NVFP4 unpack differs from CUR");
    }
    auto a = read<float>(back_cur);
    auto b = read<float>(back_fused);
    auto ref = read<float>(back_ref);
    auto lse = read<float>(ref_lse);
    auto fused_lse_values = read<float>(fused_lse);
    const auto lse_error = compare(fused_lse_values.data(), lse.data(), lse.size());
    // Compare raw attention outputs here so FP32 inverse RoPE does not enter the FP64 error.
    const auto raw_cur = read<float>(cur);
    auto raw_fused = read<float>(fused_out);
    if (dispatch_test) {
        require(dispatch_graph != nullptr, "dispatch test requires the ggml CUDA custom-op hook");
        compute(backend, dispatch_graph);
        const auto graph_output = read<float>(dispatch_out);
        require(graph_output == raw_fused, "engine graph wrapper differs from the direct fused launch");
        raw_fused = graph_output;
    }
    std::vector<double> fp64(raw_cur.size());
    {
        void * allocation = nullptr;
        const size_t bytes = fp64.size() * sizeof(double);
        check(cudaMalloc(&allocation, bytes));
        auto * device_ref = static_cast<double *>(allocation);
        std::unique_ptr<double, decltype(&cudaFree)> buffer(device_ref, cudaFree);
        reference_fp64(in, static_cast<const half *>(gathered->data), device_ref, rows, timer.stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(fp64.data(), device_ref, bytes, cudaMemcpyDeviceToHost, timer.stream));
        check(cudaStreamSynchronize(timer.stream));
    }
    Error worst_fp64_cur, worst_fp64_fused;
    Error worst_ref_cur, worst_ref_fused, worst_parity, worst_raw_parity;
    auto merge = [](Error & total, const Error & row) {
        total.rel_l2 = std::max(total.rel_l2, row.rel_l2);
        total.max_abs = std::max(total.max_abs, row.max_abs);
        total.nonfinite += row.nonfinite;
    };
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < heads; ++h) {
            const size_t offset = size_t(t * heads + h) * width;
            const auto cur_error = compare(a.data() + offset, ref.data() + offset, width);
            const auto fused_error = compare(b.data() + offset, ref.data() + offset, width);
            const auto parity = compare(b.data() + offset, a.data() + offset, width);
            merge(worst_ref_cur, cur_error);
            merge(worst_ref_fused, fused_error);
            merge(worst_parity, parity);
            errors << occupied << ',' << rows << ',' << ratio << ',' << t << ',' << h << ','
                   << cur_error.rel_l2 << ',' << cur_error.max_abs << ',' << cur_error.nonfinite << ','
                   << fused_error.rel_l2 << ',' << fused_error.max_abs << ',' << fused_error.nonfinite << ','
                   << parity.rel_l2 << ',' << parity.max_abs << ',' << parity.nonfinite << ',' << lse[t * heads + h] << ',' << fused_lse_values[t * heads + h];
            const auto cur_fp64 = compare(raw_cur.data() + offset, fp64.data() + offset, width);
            const auto fused_fp64 = compare(raw_fused.data() + offset, fp64.data() + offset, width);
            const auto raw_parity = compare(raw_fused.data() + offset, raw_cur.data() + offset, width);
            merge(worst_raw_parity, raw_parity);
            merge(worst_fp64_cur, cur_fp64);
            merge(worst_fp64_fused, fused_fp64);
            for (const auto & metric : {cur_fp64, fused_fp64, raw_parity}) {
                errors << ',' << metric.rel_l2 << ',' << metric.max_abs << ',' << metric.nonfinite;
            }
            for (size_t count : rounding_bins(raw_cur.data() + offset, raw_fused.data() + offset,
                                              fp64.data() + offset, width)) errors << ',' << count;
            errors << '\n';
        }
    }
    // Different tile reduction and half probability rounding make bitwise equality inappropriate.
    constexpr double rounding_budget = 0.002;
    const bool correct = worst_ref_cur.nonfinite == 0 && worst_ref_fused.nonfinite == 0 &&
        worst_ref_cur.rel_l2 <= rounding_budget && worst_ref_fused.rel_l2 <= rounding_budget &&
        worst_parity.rel_l2 <= rounding_budget && worst_parity.max_abs <= rounding_budget &&
        lse_error.nonfinite == 0 && lse_error.max_abs <= rounding_budget;
    if (dispatch_test) {
        latency << rows << ',' << worst_raw_parity.rel_l2 << ',' << worst_fp64_cur.rel_l2 << ','
                << worst_fp64_fused.rel_l2 << '\n';
        return correct && worst_raw_parity.nonfinite == 0 && worst_fp64_cur.nonfinite == 0 &&
            worst_fp64_fused.nonfinite == 0 && worst_raw_parity.rel_l2 <= rounding_budget &&
            worst_fp64_cur.rel_l2 <= rounding_budget && worst_fp64_fused.rel_l2 <= rounding_budget;
    }
    const size_t comp_bytes = size_t(rows) * selected * packed_bytes;
    const size_t kv_bytes = size_t(rows) * padded * width * sizeof(half);
    const size_t window_bytes = size_t(rows) * window * width * sizeof(float);

    auto meets_target = [](const Error & e) { return e.nonfinite == 0 && e.rel_l2 <= fp64_target; };
    const bool cur_target = meets_target(worst_fp64_cur);
    const bool fused_target = meets_target(worst_fp64_fused);
    for (bool cold : {false, true}) {
        auto report = [&](const char * path, const char * stage, size_t bytes, auto operation, Error ref_error = {},
                          Error parity = {}, bool has_error = false) {
            const auto time = timer.measure(operation, repeats, cold);
            latency << occupied << ',' << rows << ',' << ratio << ',' << graph_cap << ',' << path << ',' << stage
                    << ',' << (cold ? "cold" : "warm") << ',' << time.median << ',' << time.p95 << ',' << bytes
                    << ',' << selected << ',';
            if (has_error) {
                latency << ref_error.rel_l2 << ',' << ref_error.max_abs << ',' << ref_error.nonfinite << ','
                        << parity.rel_l2 << ',' << parity.max_abs << ',' << parity.nonfinite << ',' << correct;
                const auto & fp64_error = std::string(path) == "CUR" ? worst_fp64_cur : worst_fp64_fused;
                latency << ',' << fp64_error.rel_l2 << ',' << fp64_error.max_abs << ',' << fp64_error.nonfinite
                        << ',' << meets_target(fp64_error);
            } else {
                latency << ",,,,,,,,,,";
            }
            latency << '\n';
        };
        report("DIAG", "window_cast_concat", size_t(width) * (ring * 14 + rows * 8),
               [&] { compute(backend, window_prep_graph); });
        report("DIAG", "packed_gather", 2 * comp_bytes, packed_gather);
        report("DIAG", "unpack", comp_bytes + size_t(rows) * selected * width * sizeof(half), diag_unpack);
        report("CUR", "gather_unpack_pad", comp_bytes + window_bytes + kv_bytes, [&] { compute(backend, gather_graph); });
        report("CUR", "mma_attention", kv_bytes, [&] { compute(backend, attention_graph); });
        report("CUR", "total", comp_bytes + window_bytes + 2 * kv_bytes,
               [&] { compute(backend, current_graph); }, worst_ref_cur, {}, true);
        report("FUSED", "total", comp_bytes + window_bytes, fused_call, worst_ref_fused, worst_parity, true);
        report("INDEXER", "mxfp4_scores_wmma", size_t(std::accumulate(visibility.begin(), visibility.end(), 0.0)) * 68 +
                   size_t(rows) * graph_cap * sizeof(float),
               [&] { compute(backend, score_graph); });
    }
    latency.flush();
    errors.flush();
    std::cerr << occupied << " occupied, " << rows << " rows, ratio " << ratio
              << ", worst CUR/FUSED rel L2 " << worst_parity.rel_l2 << ", " << (correct ? "PASS" : "FAIL")
              << ", CUR vs FP64 <= 1e-5: " << (cur_target ? "MET" : "NOT MET")
              << ", FUSED vs FP64 <= 1e-5: " << (fused_target ? "MET" : "NOT MET") << '\n';
    return correct;
}
}

// Host-only graph check over the same inputs as the GPU fixture.
static void dispatch_dry() {
    require(min_rows() == 0, "unset STRATA_ATTN_FUSED_MIN_ROWS for the dry check");
    Graphs graphs;
    auto * c = graphs.ctx;
    constexpr int rows = 64;
    auto * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, heads, rows);
    auto * raw = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, window + rows);
    auto * packed = ggml_new_tensor_2d(c, GGML_TYPE_NVFP4, width, selected);
    auto * wi = ggml_new_tensor_2d(c, GGML_TYPE_I32, window, rows);
    auto * ci = ggml_new_tensor_2d(c, GGML_TYPE_I32, selected, rows);
    auto * mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, padded, 1, 1, rows);
    auto * sinks = ggml_new_tensor_1d(c, GGML_TYPE_F32, heads);
    auto make_cur = [&] {
        auto * gathered = ggml_dsv41_kv_gather(c, raw, wi, packed, ci, padded - candidates);
        auto * kv = ggml_reshape_4d(c, gathered, width, padded, 1, rows);
        auto * q4 = ggml_permute(c, ggml_reshape_4d(c, q, width, heads, 1, rows), 0, 2, 1, 3);
        auto * out = ggml_flash_attn_ext(c, q4, kv, kv, mask, scale, 0, 0);
        ggml_flash_attn_ext_add_sinks(out, sinks);
        return out;
    };
    auto sequence = [](ggml_cgraph * graph) {
        std::vector<ggml_op> ops;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) ops.push_back(ggml_graph_node(graph, i)->op);
        return ops;
    };
    const auto cur = sequence(graphs.graph(make_cur()));
    require(!eligible(1, false, rows) && !eligible(1, false, 1), "decode or verify entered fused dispatch");
    require(!eligible(64, true, 48) && eligible(64, true, 64), "prefill threshold boundary failed");
#ifdef GGML_CUDA_CUSTOM_MAGIC
    auto * disabled = eligible(min_rows(), true, rows) ? fused_graph(c, q, raw, packed, wi, ci, mask, sinks) : make_cur();
    auto * enabled = eligible(rows, true, rows) ? fused_graph(c, q, raw, packed, wi, ci, mask, sinks) : make_cur();
    require(sequence(graphs.graph(disabled)) == cur, "disabled dispatch changed the call sequence");
    const auto fused_ops = sequence(graphs.graph(enabled));
    require(std::count(fused_ops.begin(), fused_ops.end(), GGML_OP_CUSTOM) == 1 &&
            std::count(fused_ops.begin(), fused_ops.end(), GGML_OP_DSV41_KV_GATHER) == 0 &&
            std::count(fused_ops.begin(), fused_ops.end(), GGML_OP_FLASH_ATTN_EXT) == 0,
            "enabled dispatch did not replace gather and flash attention");
    std::cout << "dispatch dry check passed\n";
#else
    require(false, "dispatch dry check requires the ggml CUDA custom-op hook");
#endif
}

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--dispatch-dry") { dispatch_dry(); return 0; }
        const bool dry = argc >= 2 && std::string(argv[1]) == "--dry-run";
        const bool dispatch_test = argc == 4 && std::string(argv[3]) == "--dispatch-test";
        const bool quick = argc >= 2 && std::string(argv[argc - 1]) == "--quick";
        const bool single = argc == 7 && !quick;
        const bool allow_5080 = enabled("BWL12_ALLOW_5080");
        require(!dispatch_test || !allow_5080, "dispatch test requires the RTX 5060 Ti");
        if (allow_5080) require_5080_idle();
        if (dry) {
            require(argc == (quick ? 3 : 2), "usage: bench_ds41_attn --dry-run [--quick]");
            std::cout << "occupied,rows,ratio,cache,repeats\n";
            sweep(quick, [&](int occupied, int rows, int ratio) {
                for (const char * cache : {"warm", "cold"})
                    std::cout << occupied << ',' << rows << ',' << ratio << ',' << cache << ','
                              << (quick ? quick_repeats : 20) << '\n';
            });
            return 0;
        }
        require(argc == 4 || single,
                "usage: bench_ds41_attn latency.csv errors.csv {--dispatch-test | --quick | repeats [occupied rows ratio]}");
        const int repeats = quick ? quick_repeats : dispatch_test ? 3 : std::stoi(argv[3]);
        const bool legacy = enabled("BWL12_FUSED_LEGACY");
        require(!legacy || single, "legacy FUSED requires a single profile case");
        require(repeats >= 3 && repeats <= 1000, "repeats must be 3 through 1000");
        const auto * visible = std::getenv("CUDA_VISIBLE_DEVICES");
        require(visible && std::string(visible) == (allow_5080 ? "0" : "1"),
                allow_5080 ? "RTX 5080 requires CUDA_VISIBLE_DEVICES=0" : "RTX 5060 Ti requires CUDA_VISIBLE_DEVICES=1");
#ifdef _WIN32
        const auto * token = std::getenv("BWL12_GPU_LOCK_TOKEN");
        std::ifstream lock("C:/AI/ds41-ista/gpu1.lock");
        std::string owner;
        const auto * fallback = std::getenv("BWL12_GPU_LOCK_FALLBACK");
        if (fallback && std::string(fallback) == "1") {
            // The runner checks GPU1 memory before setting this flag.
            require(!dispatch_test && !lock.is_open(), "requires ownership of the GPU1 benchmark lock");
        } else {
            require(token && *token && std::getline(lock, owner) && owner == token,
                    "requires ownership of the GPU1 benchmark lock");
        }
        lock.close();
#endif
        const auto * wmma = std::getenv("GGML_CUDA_MXFP4_WMMA");
        require(wmma && std::string(wmma) == "1" && !std::getenv("GGML_CUDA_INDEXER_VEC"),
                "set GGML_CUDA_MXFP4_WMMA=1 and unset GGML_CUDA_INDEXER_VEC");
        int count;
        check(cudaGetDeviceCount(&count));
        require(count == 1, "one CUDA device must be visible");
        cudaDeviceProp device;
        check(cudaGetDeviceProperties(&device, 0));
        const std::string expected = allow_5080 ? "RTX 5080" : "RTX 5060 Ti";
        require(device.name == expected || device.name == "NVIDIA GeForce " + expected,
                allow_5080 ? "opt-in requires an RTX 5080" : "default mode requires an RTX 5060 Ti");
        check(cudaSetDevice(0));
        check(configure_fused(legacy));
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend_handle(
            ggml_backend_cuda_init(0), ggml_backend_free);
        auto * backend = backend_handle.get();
        require(backend != nullptr, "could not initialize CUDA backend");
        std::ofstream latency(argv[1]), errors(argv[2]);
        require(latency.is_open() && errors.is_open(), "could not open CSV outputs");
        latency << std::setprecision(9);
        if (dispatch_test) latency << "rows,max_rel_l2_fused_cur,max_rel_l2_cur_fp64,max_rel_l2_fused_fp64\n";
        else latency << "occupied,rows,ratio,graph_cap,path,stage,cache,median_us,p95_us,logical_kv_bytes,selected,"
                   "max_rel_l2_ref,max_abs_ref,nonfinite_ref,max_rel_l2_cur,max_abs_cur,nonfinite_cur,pass,"
                   "max_rel_l2_fp64,max_abs_fp64,nonfinite_fp64,fp64_target_met\n";
        errors << std::setprecision(9)
               << "occupied,rows,ratio,query,head,cur_rel_l2_ref,cur_max_abs_ref,cur_nonfinite,"
                  "fused_rel_l2_ref,fused_max_abs_ref,fused_nonfinite,fused_rel_l2_cur,fused_max_abs_cur,"
                  "fused_nonfinite_cur,ref_lse,fused_lse,"
                  "cur_rel_l2_fp64,cur_max_abs_fp64,cur_nonfinite_fp64,"
                  "fused_rel_l2_fp64,fused_max_abs_fp64,fused_nonfinite_fp64,"
                  "raw_fused_rel_l2_cur,raw_fused_max_abs_cur,raw_fused_nonfinite_cur,"
                  "delta_le_half,delta_half_to_one,delta_one_to_two,delta_gt_two,"
                  "cur_exact_equal,cur_exact_different\n";
        bool passed = true;
        {
            Timer timer(static_cast<cudaStream_t>(ggml_backend_cuda_get_stream(backend)));
            if (dispatch_test) {
                for (int rows : {64, 128, 512})
                    passed &= run_case(backend, timer, 4096, rows, 1, repeats, false, latency, errors, true);
            } else if (single) {
                const int occupied = std::stoi(argv[4]), rows = std::stoi(argv[5]), ratio = std::stoi(argv[6]);
                require(occupied >= 4096 && occupied <= capacity && occupied % 2 == 0 &&
                        rows >= 1 && rows <= 512 && (ratio == 1 || ratio == 2), "invalid single-case geometry");
                passed = run_case(backend, timer, occupied, rows, ratio, repeats, legacy, latency, errors);
            } else {
                sweep(quick, [&](int occupied, int rows, int ratio) {
                    passed &= run_case(backend, timer, occupied, rows, ratio, repeats, legacy, latency, errors);
                });
            }
        }
        require(latency.good() && errors.good(), "CSV write failed");
        return passed ? 0 : 1;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
