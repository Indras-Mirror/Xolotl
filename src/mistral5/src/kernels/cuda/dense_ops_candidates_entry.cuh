// src/kernels/cuda/dense_ops_candidates_entry.cuh - the candidate path, the candidate tree, the compact tree and the
// tree verify sampling, with their entry points.
#pragma once

#include "dense_ops_candidates.cuh"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "philox.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {

void candidate_path(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, const CandidateDraw& draw,
                    void* stream, const float* u_scale, const float* c_scale, float* pairs, const SelectorRows& sel) {
    if (n <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pairs != nullptr && n <= 65535) {   // the positions are the pair launch's grid height
        launch_pdl(candidate_pairs_kernel, dim3((unsigned) top, (unsigned) n), dim3((unsigned) (std::min(top, 32) * 32)), 0, st,
                   lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, sel);
        launch_pdl(candidate_walk_kernel, dim3(1), dim3(kWalkThreads), 0, st, lp_rows, stride, top, anchor, n, (const float*) pairs, ids,
                   conf, draw, u_scale, c_scale);
    } else {
        candidate_path_kernel<<<1, rank, 0, st>>>(lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, draw,
                                                  u_scale, c_scale, 0, 0, 0, 0, sel);
    }
    check("candidate_path");
}

size_t candidate_path_pair_floats(int n, int top) { return (size_t) n * top * top; }

void candidate_path_slots(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred,
                          const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, int nslots,
                          int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot, void* stream,
                          const SelectorRows& sel, const CandidateDraw* draws) {
    if (n <= 0 || nslots <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path_slots: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    candidate_path_kernel<<<nslots, rank, 0, (cudaStream_t) stream>>>(
        lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, CandidateDraw{}, nullptr, nullptr, lp_slot, h_slot,
        anchor_slot, out_slot, sel, draws);
    check("candidate_path_slots");
}

// A candidate's edge score in the tree, us * logprob + cs * dot: the anchor's expansion as fma(cs, dot, us * logprob),
// every later one as fma(logprob, us, cs * dot). Both tree kernels round it here, with explicit intrinsics, so their
// trees agree bit for bit whatever the compiler contracts.
__device__ __forceinline__ float tree_edge(int p, float us, float lp, float cs, float v) {
    return p == 0 ? __fmaf_rn(cs, v, __fmul_rn(us, lp)) : __fmaf_rn(lp, us, __fmul_rn(cs, v));
}

__global__ void candidate_tree_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
                                      DraftTree* __restrict__ out, const float* __restrict__ u_scale,
                                      const float* __restrict__ c_scale) {
    extern __shared__ float ph[];   // [rank]
    __shared__ float edge_s[64];
    __shared__ float best_score[32];
    __shared__ int best_index[32];
    __shared__ float pool_score[32 * 64];
    __shared__ int32_t pool_tok[32 * 64];
    __shared__ uint8_t pool_active[32 * 64];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ int32_t node_tok[32];
    __shared__ int32_t node_par[32];
    __shared__ int32_t node_dep[32];
    __shared__ int32_t expand_tok;
    __shared__ int32_t expand_dep;
    __shared__ float expand_base;

    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    for (int i = r; i < n_nodes * top; i += blockDim.x) pool_active[i] = 0;
    if (r == 0) {
        node_tok[0] = *anchor;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
        expand_tok = node_tok[0];
        expand_dep = 0;
        expand_base = 0.0f;
    }
    __syncthreads();

    auto expand_node = [&](int node_idx) {
        const int p = expand_dep;
        const int32_t prev = expand_tok;
        const float* row = lp_rows + (size_t) p * stride;
        ph[r] = prev >= 0 ? __uint_as_float((uint32_t) pred[(size_t) prev * rank + r] << 16) * h[(size_t) p * rank + r] : 0.0f;
        __syncthreads();
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            float v = 0.0f;
            if (cand >= 0) {
                for (int i = lane; i < rank; i += 32)
                    v += ph[i] * __uint_as_float((uint32_t) succ[(size_t) cand * rank + i] << 16);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                const float us = u_scale ? u_scale[p] : 1.0f;
                const float cs = c_scale ? c_scale[p] : 1.0f;
                edge_s[k] = cand >= 0 ? tree_edge(p, us, row[3 + 2 * k], cs, v) : -INFINITY;
            }
        }
        __syncthreads();
        if (r == 0) {
            float m = -INFINITY;
            for (int k = 0; k < top; ++k)
                if (!isnan(edge_s[k]) && edge_s[k] > m) m = edge_s[k];
            float z = 0.0f;
            if (isfinite(m)) {
                for (int k = 0; k < top; ++k)
                    if (isfinite(edge_s[k])) z += expf(edge_s[k] - m);
            }
            const float lse = (isfinite(m) && z > 0.0f) ? m + logf(z) : 0.0f;
            const int base_idx = node_idx * top;
            for (int k = 0; k < top; ++k) {
                const int32_t cand = __float_as_int(row[2 + 2 * k]);
                if (cand >= 0 && isfinite(edge_s[k])) {
                    pool_score[base_idx + k] = expand_base + (edge_s[k] - lse);
                    pool_tok[base_idx + k] = cand;
                    pool_active[base_idx + k] = 1;
                } else {
                    pool_active[base_idx + k] = 0;
                }
            }
        }
        __syncthreads();
    };

    if (max_depth > 0 && n_nodes > 1) expand_node(0);

    for (int node = 1; node < n_nodes; ++node) {
        float score = -INFINITY;
        int index = -1;
        for (int idx = r; idx < node * top; idx += blockDim.x) {
            if (pool_active[idx] && pool_score[idx] > score) {
                score = pool_score[idx];
                index = idx;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_xor_sync(0xffffffffu, score, offset);
            const int other_index = __shfl_xor_sync(0xffffffffu, index, offset);
            if (other_index >= 0 && (other_score > score || (other_score == score && (index < 0 || other_index < index)))) {
                score = other_score;
                index = other_index;
            }
        }
        if (lane == 0) {
            best_score[warp] = score;
            best_index[warp] = index;
        }
        __syncthreads();
        if (r == 0) {
            int best_idx = -1;
            float best_s = -INFINITY;
            for (int w = 0; w < warps; ++w) {
                const int idx = best_index[w];
                if (idx >= 0 && (best_score[w] > best_s || (best_score[w] == best_s && (best_idx < 0 || idx < best_idx)))) {
                    best_s = best_score[w];
                    best_idx = idx;
                }
            }
            if (best_idx >= 0) {
                pool_active[best_idx] = 0;
                const int par = best_idx / top;
                node_tok[node] = pool_tok[best_idx];
                node_par[node] = par;
                node_dep[node] = node_dep[par] + 1;
                node_score[node] = best_s;
                node_edge_p[node] = expf(best_s - node_score[par]);
            } else {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_score[node] = -INFINITY;
                node_edge_p[node] = 0.0f;
            }
            expand_tok = node_tok[node];
            expand_dep = node_dep[node];
            expand_base = node_score[node];
        }
        __syncthreads();
        if (node + 1 < n_nodes && expand_dep < max_depth) expand_node(node);
    }

    if (r == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[32];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

// candidate_tree_kernel's tree from candidate_pairs_kernel's dots. First every row a node can expand (depth p after
// candidate k' of row p - 1, the anchor's at p = 0), a warp a row, in place in `pairs`: each candidate's score less the
// row's log-sum-exp, the same arithmetic as candidate_tree_kernel's expansion (its max, its sum in candidate order),
// -inf where that leaves the pool entry inactive. Then one warp grows the tree: a node's expansion is its score plus
// its row, each pool row keeps its best entry, and a pick is the best of those (the lowest pool index on a tie), as the
// argmax over the whole pool picks. An entry that can never be picked (-inf: inactive, picked, or under a node that
// found nothing) stands in for the inactive one.
constexpr int kTreeWarps = 8;
__global__ void __launch_bounds__(kTreeWarps * 32) candidate_tree_pairs_kernel(
    const float* __restrict__ lp_rows, int stride, int top, const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
    DraftTree* __restrict__ out, const float* __restrict__ u_scale, const float* __restrict__ c_scale, float* __restrict__ pairs) {
    pdl_wait();
    __shared__ float pool[32 * 64];
    __shared__ float rb_score[32];
    __shared__ int rb_k[32];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ int32_t node_tok[32];
    __shared__ int32_t node_par[32];
    __shared__ int32_t node_dep[32];
    __shared__ int32_t node_k[32];   // a node's candidate in its row (the anchor's: 0)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t a0 = *anchor;
    const int rows = max_depth > 0 ? 1 + (max_depth - 1) * top : 0;
    for (int rw = warp; rw < rows; rw += kTreeWarps) {
        const int p = rw == 0 ? 0 : 1 + (rw - 1) / top, kp = rw == 0 ? 0 : (rw - 1) % top;
        const int32_t prev = p == 0 ? a0 : __float_as_int(lp_rows[(size_t) (p - 1) * stride + 2 + 2 * kp]);
        if (p > 0 && prev < 0) continue;   // no node there
        const float* row = lp_rows + (size_t) p * stride;
        float* pr = pairs + ((size_t) p * top + kp) * top;
        const float us = u_scale ? u_scale[p] : 1.0f;
        const float cs = c_scale ? c_scale[p] : 1.0f;
        float e[2], m = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = lane + 32 * j;
            e[j] = -INFINITY;
            if (k < top) {
                const int32_t cand = __float_as_int(row[2 + 2 * k]);
                if (cand >= 0) {
                    const float v = prev >= 0 ? pr[k] : 0.0f;
                    e[j] = tree_edge(p, us, row[3 + 2 * k], cs, v);
                }
                if (!isnan(e[j]) && e[j] > m) m = e[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float t[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) t[j] = isfinite(m) && isfinite(e[j]) ? expf(e[j] - m) : 0.0f;
        float z = 0.0f;
        for (int k = 0; k < top; ++k) z += __shfl_sync(0xffffffffu, k < 32 ? t[0] : t[1], k & 31);   // in candidate order
        const float lse = (isfinite(m) && z > 0.0f) ? m + logf(z) : 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = lane + 32 * j;
            if (k < top) pr[k] = isfinite(e[j]) ? e[j] - lse : -INFINITY;
        }
    }
    __syncthreads();
    if (warp != 0) return;

    // row n's best entry into rb_score[n], rb_k[n] (-1: none)
    const auto row_best = [&](int n) {
        float b = -INFINITY;
        int bk = -1;
        for (int k = lane; k < top; k += 32)
            if (pool[n * top + k] > b) b = pool[n * top + k], bk = k;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, b, o);
            const int ok = __shfl_xor_sync(0xffffffffu, bk, o);
            if (ok >= 0 && (ob > b || (ob == b && (bk < 0 || ok < bk)))) b = ob, bk = ok;
        }
        if (lane == 0) rb_score[n] = b, rb_k[n] = bk;
        __syncwarp();
    };
    // node n's children into its pool row, when it has them
    const auto expand = [&](int n) {
        const int p = node_dep[n];
        const float* nr = pairs + ((size_t) p * top + node_k[n]) * top;
        for (int k = lane; k < top; k += 32) pool[n * top + k] = node_score[n] + nr[k];
        __syncwarp();
        row_best(n);
    };
    if (lane == 0) {
        node_tok[0] = a0;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_k[0] = 0;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
    }
    rb_k[lane] = -1;
    __syncwarp();
    if (max_depth > 0 && n_nodes > 1) expand(0);
    for (int node = 1; node < n_nodes; ++node) {
        int br = lane < node && rb_k[lane] >= 0 ? lane : -1;   // a row never expanded has no entries (nor a score)
        float b = br >= 0 ? rb_score[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, b, o);
            const int orr = __shfl_xor_sync(0xffffffffu, br, o);
            if (orr >= 0 && (ob > b || (ob == b && (br < 0 || orr < br)))) b = ob, br = orr;
        }
        if (br >= 0) {
            const int k = rb_k[br];
            __syncwarp();
            if (lane == 0) {
                pool[br * top + k] = -INFINITY;
                node_tok[node] = __float_as_int(lp_rows[(size_t) node_dep[br] * stride + 2 + 2 * k]);
                node_par[node] = br;
                node_dep[node] = node_dep[br] + 1;
                node_k[node] = k;
                node_score[node] = b;
                node_edge_p[node] = expf(b - node_score[br]);
            }
            __syncwarp();
            row_best(br);
            if (node + 1 < n_nodes && node_dep[node] < max_depth) expand(node);
        } else {
            if (lane == 0) {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_k[node] = 0;
                node_score[node] = -INFINITY;
                node_edge_p[node] = 0.0f;
            }
            __syncwarp();
        }
    }
    if (lane == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[32];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

void candidate_tree(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int max_depth, int n_nodes, DraftTree* out, void* stream,
                    const float* u_scale, const float* c_scale, float* pairs) {
    if (n_nodes <= 0 || n_nodes > 32 || top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_tree: invalid n_nodes=%d top=%d rank=%d", n_nodes, top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pairs != nullptr && max_depth > 0 && max_depth <= 65535) {   // the depths are the pair launch's grid height
        launch_pdl(candidate_pairs_kernel, dim3((unsigned) top, (unsigned) max_depth), dim3((unsigned) (std::min(top, 32) * 32)), 0,
                   st, lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, SelectorRows{});
        launch_pdl(candidate_tree_pairs_kernel, dim3(1), dim3(kTreeWarps * 32), 0, st, lp_rows, stride, top, anchor, max_depth,
                   n_nodes, out, u_scale, c_scale, pairs);
    } else {
        candidate_tree_kernel<<<1, rank, (size_t) rank * sizeof(float), st>>>(lp_rows, stride, top, h, pred, succ, rank, anchor,
                                                                               max_depth, n_nodes, out, u_scale, c_scale);
    }
    check("candidate_tree");
}

__global__ void compact_tree_rec_kernel(float* __restrict__ dacc, int H, float* __restrict__ rec_h,
                                        float* __restrict__ rec_qkv, float* __restrict__ rec_gate,
                                        float* __restrict__ rec_beta, int n_gdn, int batch_stride, int C, int HV,
                                        TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (bi < n_gdn) {
        const size_t bc = (size_t) bi * batch_stride * C;
        const size_t bv = (size_t) bi * batch_stride * HV;
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < C; i += blockDim.x) {
                    rec_h[bc + (size_t) k * C + i] = rec_h[bc + (size_t) src * C + i];
                    rec_qkv[bc + (size_t) k * C + i] = rec_qkv[bc + (size_t) src * C + i];
                }
                for (int i = tid; i < HV; i += blockDim.x) {
                    rec_gate[bv + (size_t) k * HV + i] = rec_gate[bv + (size_t) src * HV + i];
                    rec_beta[bv + (size_t) k * HV + i] = rec_beta[bv + (size_t) src * HV + i];
                }
            }
            __syncthreads();
        }
    } else if (dacc != nullptr) {
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < H; i += blockDim.x)
                    dacc[(size_t) k * H + i] = dacc[(size_t) src * H + i];
            }
            __syncthreads();
        }
    }
}

void compact_tree_rec(float* dacc, int H, float* rec_h, float* rec_qkv, float* rec_gate, float* rec_beta, int n_gdn,
                      int batch_stride, int C, int HV, TreePath path, void* stream) {
    if (path.len <= 1) return;
    compact_tree_rec_kernel<<<(unsigned) (n_gdn + 1), 256, 0, (cudaStream_t) stream>>>(
        dacc, H, rec_h, rec_qkv, rec_gate, rec_beta, n_gdn, batch_stride, C, HV, path);
    check("compact_tree_rec");
}

__global__ void compact_tree_kv_kernel(KvCompactPlan plan, int64_t pos0, TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    uint8_t* base = plan.ptr[bi];
    const size_t st = plan.stride[bi];
    const uint32_t nb = plan.bytes[bi];
    const bool aligned4 = (((uintptr_t) base | st | nb) & 3u) == 0;
    for (int k = 1; k < path.len; ++k) {
        const int src = path.idx[k];
        if (src != k) {
            uint8_t* dst_p = base + (size_t) (pos0 + k) * st;
            const uint8_t* src_p = base + (size_t) (pos0 + src) * st;
            if (aligned4) {
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst_p);
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src_p);
                const uint32_t n4 = nb >> 2;
                for (uint32_t i = (uint32_t) tid; i < n4; i += (uint32_t) blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = (uint32_t) tid; i < nb; i += (uint32_t) blockDim.x) dst_p[i] = src_p[i];
            }
        }
        __syncthreads();
    }
}

void compact_tree_kv(const KvCompactPlan& plan, int64_t pos0, TreePath path, void* stream) {
    if (path.len <= 1 || plan.n_planes <= 0) return;
    compact_tree_kv_kernel<<<(unsigned) plan.n_planes, 256, 0, (cudaStream_t) stream>>>(plan, pos0, path);
    check("compact_tree_kv");
}

__global__ void tree_verify_sample_kernel(const float* __restrict__ logits, int n_vocab, int T,
                                          const DraftTree* __restrict__ tree, const int32_t* __restrict__ fallback_picks,
                                          float temperature, uint64_t seed, uint64_t counter,
                                          TreeVerifyOut* __restrict__ out) {
    __shared__ float s_red[8];
    __shared__ int32_t s_children[32];
    __shared__ int32_t s_child_tok[32];
    __shared__ float s_child_q[32];
    __shared__ int32_t s_n_children;
    __shared__ int32_t s_cur;
    __shared__ int32_t s_acc_child;
    __shared__ int32_t s_done;
    __shared__ float s_max_l;
    __shared__ float s_inv_z;
    __shared__ float s_res_mass;
    __shared__ float s_thr;
    __shared__ int32_t s_bonus;
    __shared__ float s_thread_sum[256];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float inv_t = 1.0f / temperature;
    if (tid == 0) {
        s_cur = 0;
        s_done = 0;
        out->len = 0;
    }
    __syncthreads();

    for (int step = 0; step < T; ++step) {
        if (s_done) break;
        const int cur = s_cur;
        if (tid == 0) {
            out->path[step] = cur;
            int nc = 0;
            for (int c = cur + 1; c < T; ++c) {
                if (tree->parent[c] == cur) {
                    s_children[nc] = c;
                    s_child_tok[nc] = tree->tokens[c];
                    s_child_q[nc] = tree->edge_p[c];
                    ++nc;
                }
            }
            s_n_children = nc;
            if (nc == 0) {
                out->tokens[step] = fallback_picks[cur];
                out->len = step + 1;
                s_done = 1;
            }
        }
        __syncthreads();
        if (s_done) break;

        const float* row = logits + (size_t) cur * (size_t) n_vocab;
        float mx = -INFINITY;
        for (int i = tid; i < n_vocab; i += 256) mx = fmaxf(mx, row[i]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        if (tid == 0) {
            float m = -INFINITY;
            for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
            s_max_l = m;
        }
        __syncthreads();

        const float max_l = s_max_l;
        float z = 0.0f;
        for (int i = tid; i < n_vocab; i += 256) z += expf((row[i] - max_l) * inv_t);
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) s_red[warp] = z;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv_z = tot > 0.0f ? 1.0f / tot : 0.0f;
            const int nc = s_n_children;
            const uint64_t ctr = counter + (uint64_t) tree->depth[cur];
            int acc = -1;
            for (int j = 0; j < nc; ++j) {
                const int32_t tok = s_child_tok[j];
                const float p_c = expf((row[tok] - max_l) * inv_t) * s_inv_z;
                const float q_c = s_child_q[j];
                const float u = philox_uniform(seed, ctr, kPhiloxKeep + (uint32_t) j);
                if (q_c > 0.0f && (p_c >= q_c || u * q_c < p_c)) {
                    acc = s_children[j];
                    break;
                }
            }
            s_acc_child = acc;
            if (acc >= 0) {
                out->tokens[step] = tree->tokens[acc];
                out->len = step + 1;
                s_cur = acc;
            }
        }
        __syncthreads();
        if (s_acc_child >= 0) continue;

        // No child accepted: draw bonus token from residual max(p(i) - q_children(i), 0)
        const int nc = s_n_children;
        const float inv_z = s_inv_z;
        auto q_of = [&](int i) {
            float q = 0.0f;
            for (int j = 0; j < nc; ++j)
                if (s_child_tok[j] == i) q += s_child_q[j];
            return q;
        };
        float my_mass = 0.0f;
        for (int i = tid; i < n_vocab; i += 256) {
            const float p = expf((row[i] - max_l) * inv_t) * inv_z;
            my_mass += fmaxf(p - q_of(i), 0.0f);
        }
        s_thread_sum[tid] = my_mass;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int t = 0; t < 256; ++t) tot += s_thread_sum[t];
            s_res_mass = tot;
            const uint64_t ctr = counter + (uint64_t) tree->depth[cur];
            s_thr = philox_uniform(seed, ctr) * tot;
            s_bonus = fallback_picks[cur];
        }
        __syncthreads();
        if (s_res_mass > 0.0f) {
            if (tid == 0) {
                float prefix = 0.0f;
                int chosen_t = 255;
                for (int t = 0; t < 256; ++t) {
                    if (prefix + s_thread_sum[t] >= s_thr) { chosen_t = t; break; }
                    prefix += s_thread_sum[t];
                }
                float rem = s_thr - prefix;
                for (int i = chosen_t; i < n_vocab; i += 256) {
                    const float p = expf((row[i] - max_l) * inv_t) * inv_z;
                    const float r = fmaxf(p - q_of(i), 0.0f);
                    if (r > 0.0f) {
                        s_bonus = i;
                        if (rem <= r) break;
                        rem -= r;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            out->tokens[step] = s_bonus;
            out->len = step + 1;
            s_done = 1;
        }
        __syncthreads();
    }
}

void tree_verify_sample(const float* logits, int n_vocab, int T, const DraftTree* tree, const int32_t* fallback_picks,
                        float temperature, uint64_t seed, uint64_t counter, TreeVerifyOut* out, void* stream) {
    if (T <= 0 || T > 32) return;
    tree_verify_sample_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, T, tree, fallback_picks, temperature, seed, counter, out);
    check("tree_verify_sample");
}

}  // namespace basalt::kernels
