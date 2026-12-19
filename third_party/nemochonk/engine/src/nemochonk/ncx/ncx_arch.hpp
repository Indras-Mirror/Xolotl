// ncx_arch.hpp - ARCH FRAME: NVIDIA architecture classes and the per-class tuning table of the ncx runtime.
//
// Why: one set of kernel shapes does not fit every card (Strata keeps separate paths per class for Qwen4 / Inkling-2:
// core/nv_defaults.hpp, core/ink_sm120_table.hpp, inkling2/cuda/ink_rtx5090_cfg.cuh ...). This file is the small frame for
// NemoChonk: detect the class once at load, pick a ArchConfig from the table, let env variables override single fields.
// Rules (same as nv_defaults.hpp): a user override always wins; the table is used only when every visible device is in the
// same class; every entry says which card measured it - an entry with measured == false is a COPY of the PRO 6000 numbers
// waiting for its lane to measure and fill it in (tokens + golden must be checked per class before flipping `measured`).
//
//   BW_BIG    RTX 5090, RTX PRO 6000 (GB202, 170/188 SMs, 96-128 MB L2, 1.8 TB/s)        sm_120   -> measured: PRO 6000
//   BW_SMALL  5080, 5070 Ti, 5070, 5060 Ti, 5050, PRO 4000/5000 (fewer SMs, smaller L2)  sm_120   -> nc-vast
//   ADA       RTX 40 series / L40S / 6000 Ada                                            sm_89    -> nc-vast
//   AMPERE    RTX 30 series / A100 / A6000                                               sm_80/86 -> nc-sm86
//   GB10      DGX Spark (UMA)                                                            sm_121   -> nc-spark
//   TURING / VOLTA / PASCAL                                                              sm_75 / 70 / 60,61 -> nc-vast2
//   HOPPER    H100 / H200                                                                sm_90    (not a target, falls back to the AMPERE-like defaults)
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

namespace ncx {

enum class ArchClass : int { UNKNOWN = 0, BW_BIG, BW_SMALL, ADA, AMPERE, HOPPER, GB10, TURING, VOLTA, PASCAL, RDNA4, RDNA3, RDNA35, RDNA2 };

inline const char* arch_class_name(ArchClass c) {
    switch (c) {
        case ArchClass::BW_BIG: return "BW-big";
        case ArchClass::BW_SMALL: return "BW-small";
        case ArchClass::ADA: return "Ada";
        case ArchClass::AMPERE: return "Ampere";
        case ArchClass::HOPPER: return "Hopper";
        case ArchClass::GB10: return "GB10";
        case ArchClass::TURING: return "Turing";
        case ArchClass::VOLTA: return "Volta";
        case ArchClass::PASCAL: return "Pascal";
        case ArchClass::RDNA4: return "RDNA4";
        case ArchClass::RDNA3: return "RDNA3";
        case ArchClass::RDNA35: return "RDNA3.5";
        case ArchClass::RDNA2: return "RDNA2";
        default: return "unknown";
    }
}

struct ArchInfo {
    int dev = 0, sm = 0, sm_count = 0;
    size_t l2_bytes = 0, vram_bytes = 0;
    std::string name;
    bool integrated = false;
    ArchClass cls = ArchClass::UNKNOWN;
};

// kernel configs, launch shapes, graph policy, expert-pool policy and drafting policy of one class
struct ArchConfig {
    // --- expert kernels (launch shapes) ---
    int w1_rows_per_warp = 4;   // k_expert_w1: rows per warp {1,2,4}
    int w2_passes = 4;          // k_expert_w2: 8-row passes per block {1,2,4}
    bool expert_int8 = false;   // int8 activations + dp4a in the expert kernels (default off until golden-checked on the class)
    // --- graph policy ---
    bool graphs = true;         // capture position-independent layer runs as CUDA graphs
    int graph_max_t = 8;        // largest token count captured
    // --- expert pool (VRAM tier) policy ---
    int scratch_div = 8;        // scratch region = nslots / scratch_div ...
    int scratch_min = 16, scratch_max = 128;  // ... clamped to [min, max] slots
    double reserve_gib = 0.375; // VRAM kept free beyond the plan
    // --- drafting policy ---
    bool drafting_default_on = false;  // DMTP-5 is off by default until it measures faster than plain decode on this class
    // sp-draft: lossless speculative decode of `ncx serve` (verify windows, greedy output identical to plain). Lookup / predicted-output drafts are
    // on wherever the pool covers enough experts; the DMTP-5 chain (spec_mtp) only where its measured window cost pays.
    bool spec_mtp = false;       // serve: draft with the DMTP-5 chain (needs --dmtp5); NCX_SPEC_MTP=0|1
    int spec_max_t = 8;          // largest verify window (rows) of serve; NCX_SPEC_MAXT
    double spec_gate = 1.0;      // MTP is drafted every cycle while its measured rate ratio vs plain is >= this (0 = every cycle); NCX_SPEC_MTPGATE
    double spec_rho0 = 0.29;     // prior cost of one more window row as a share of a plain step (the policy measures the real one); NCX_SPEC_RHO
    float dcut = 0.22f;
    int max_draft_slots = 4;
    // --- expert kernels, int8 dp4a path (ncx_sm86_experts.cuh): activation quantised per 128-block, weights decoded to packed int8 ---
    float cpu_off_link_gbs = 18.f;  // CPU-expert auto policy (nc-vast): off when the measured pinned H2D bandwidth is at least this (GB/s); 0 = no probe
    double cpu_off_pool_frac = 0;  // > 0: no CPU experts for the misses when the VRAM pool holds at least this share of all experts (user --cpu-experts / NCX_CPU_EXPERTS win)
    bool trunk_dp = false;      // dp4a single-token trunk GEMV with 16-bit activation planes (ncx_sm86_trunk.cuh)
    bool dm_global = true;      // sp-trunk: the dp4a trunk GEMV reads its activation planes from global memory (k_dm_prep + k_gemv_q8dg); false = the shared-memory kernel (NCX_DM_SMEM=1)
    int expert_i8 = 0;          // 0 float kernels, 1 int8 activations, 2 16-bit activations (two int8 planes)
    // --- misc ---
    int grouped_i8 = 0;            // sp-pp: INT8 mma.sync m16n8k32 grouped prefill experts (ncx_expert_grouped_i8.inc): 0 = TF32 grouped, 1 = int8 activation plane, 2 = two planes; sm_80+ only
    bool grouped_f16 = false;      // sp-pp-old: FP16 wmma grouped prefill of the routed experts (ncx_oldtc_experts.cuh), Turing / Volta (no TF32 there); NCX_GROUPED_F16=0|1
    bool gdp_wy = true;            // chunked WY prefill of the gated delta product (hipBLAS strided sgemm + small kernels) for chunks >= 32 tokens; off = the per-token recurrence kernel (NCX_NO_WY=1 / NCX_WY=0|1)
    bool wmma_gemm = false;        // AMD: f16 WMMA GEMM of the int8 trunk for prefill chunks (ncx_hip_gemm.cuh); NCX_WMMA_GEMM overrides
    bool grouped_prefill = false;  // tensor-core prefill of the routed experts grouped by expert (ncx_expert_grouped.inc); off until measured on the class
    bool bw_experts = false;       // sp-pp-bw: sm_120 block-scaled MXFP4 MMA (kind::mxf8f6f4) for the MXFP4 experts of the grouped prefill path; NCX_BW=1/0 overrides
    double cpu_on_pool_frac = 0;  // > 0: CPU experts for the misses even below 16 host threads while the pool holds less than this share of the experts (sp-fleet: 2080 Ti +47% decode)
    int default_tmax = 512;     // prefill chunk (tokens) when --tmax is not given
    bool shortcut_overlap = false;  // nc-fastmtp: decode windows run the mixer on a 2nd stream beside the routed experts (ShortcutMoE: they read the pre-mixer residual)
    bool measured = false;      // true only for entries measured on a card of this class
    const char* source = "";    // which card measured the numbers (or what they were copied from)
};

inline ArchClass classify_arch(int sm, int sm_count, bool integrated) {
    if (sm == 121) return ArchClass::GB10;
    if (sm >= 100 && sm < 121) return (sm_count >= 160 ? ArchClass::BW_BIG : ArchClass::BW_SMALL);  // sm_120 reports 120
    if (sm == 120) return sm_count >= 160 ? ArchClass::BW_BIG : ArchClass::BW_SMALL;
    if (sm == 90) return ArchClass::HOPPER;
    if (sm == 89) return ArchClass::ADA;
    if (sm == 86 || sm == 87 || sm == 80) return ArchClass::AMPERE;
    if (sm == 75) return ArchClass::TURING;
    if (sm == 70 || sm == 72) return ArchClass::VOLTA;
    if (sm == 60 || sm == 61 || sm == 62) return ArchClass::PASCAL;
    (void)integrated;
    return ArchClass::UNKNOWN;
}

inline bool detect_arch(int dev, ArchInfo& a) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    a.dev = dev;
    a.sm = p.major * 10 + p.minor;
    a.sm_count = p.multiProcessorCount;
    a.l2_bytes = (size_t)p.l2CacheSize;
    a.vram_bytes = p.totalGlobalMem;
    a.name = p.name;
    a.integrated = p.integrated != 0;
    a.cls = classify_arch(a.sm, a.sm_count, a.integrated);
#if defined(STRATA_USE_HIP)
    // AMD: HIP reports gfx1201 as compute capability 12.0 and gfx1100 as 11.0, which the NVIDIA classes above would claim: classify by the gfx name
    {
        const std::string g = p.gcnArchName;  // "gfx1201:sramecc-:xnack-"
        if (g.rfind("gfx1201", 0) == 0 || g.rfind("gfx1200", 0) == 0) a.cls = ArchClass::RDNA4;
        else if (g.rfind("gfx1151", 0) == 0 || g.rfind("gfx1150", 0) == 0) a.cls = ArchClass::RDNA35;
        else if (g.rfind("gfx110", 0) == 0) a.cls = ArchClass::RDNA3;
        else if (g.rfind("gfx103", 0) == 0) a.cls = ArchClass::RDNA2;
        else a.cls = ArchClass::UNKNOWN;
        a.name += std::string(" (") + g.substr(0, g.find(':')) + ")";
    }
#endif
    if (const char* f = std::getenv("NCX_ARCH_CLASS")) {  // force a class (testing a table entry on another card)
        const struct { const char* n; ArchClass c; } m[] = {{"bw-big", ArchClass::BW_BIG}, {"bw-small", ArchClass::BW_SMALL}, {"ada", ArchClass::ADA},
                                                            {"ampere", ArchClass::AMPERE}, {"hopper", ArchClass::HOPPER}, {"gb10", ArchClass::GB10},
                                                            {"turing", ArchClass::TURING}, {"volta", ArchClass::VOLTA}, {"pascal", ArchClass::PASCAL},
                                                            {"rdna4", ArchClass::RDNA4}, {"rdna3", ArchClass::RDNA3}, {"rdna35", ArchClass::RDNA35}, {"rdna2", ArchClass::RDNA2}};
        for (auto& e : m) if (std::strcmp(f, e.n) == 0) a.cls = e.c;
    }
    return true;
}

// The table. Fill in a class by measuring on that card (ncx kbench / bench / golden), then set measured = true.
inline ArchConfig arch_table(ArchClass c) {
    ArchConfig k;  // defaults = what the PRO 6000 measured
    switch (c) {
        case ArchClass::BW_BIG:
            k.measured = true;
            k.shortcut_overlap = true;  // nc-fastmtp 12-18: measured on an RTX 5090 (Compact, pool mode)
            k.grouped_prefill = true;   // sp-trunk 12-19: TF32 tensor-core grouped experts for prefill (nc/spark ef143e83de): PRO 6000 Compact 4096 prefill 783 -> 2403 tok/s
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.bw_experts = false;       // sp-pp-bw 12-19: block-scaled MMA (mxf8f6f4) experts for the grouped prefill, see ncx_expert_bw.inc // sp-pp integrator: OFF by default (NCX_BW=1 turns it on); the INT8 grouped path is the sm_120 default (same-box e2e 4852 / 6233 vs 4770 / 6078)
            k.source = "RTX PRO 6000 Blackwell (188 SMs, 128 MB L2) 12-18: kbench + bench";
            // sp-moe 12-19: the dp4a expert path (ncx_sm86_experts.cuh, 16-bit activation planes) was Ampere-only; on the PRO 6000 it is 2x faster than the float
            // kernels per layer call (kbench T=1 mixed 70 -> 25.5 us, T=5 173 -> 64 us) and moves pool-mode decode (30 GiB cap, ~5090) 137 -> 172 tok/s, prefill 601 -> 1269.
            k.trunk_dp = true;  // sp-trunk 12-19: dp4a trunk GEMV (ncx_sm86_trunk.cuh) on BW-big: Compact decode 194 -> 200.8, Ultra 176.9 -> 210.8 tok/s (PRO 6000); decode-path golden (--tmax 1) Compact top-1 0.9305 KL 0.0673 vs 0.9291 / 0.0674 without
            k.default_tmax = 1024;  // sp-pp 12-19: kept at 1024: 5090 box (pool mode) prefill 4K / 32K tmax 1024 4833 / 6104 vs 4096 4329 / 6489, but decode 221.8 vs 202.2 (a bigger row scratch takes pool slots). PRO 6000 (full residency) can take 4096: not measured here. sp-trunk: PRO 6000 Compact prefill 4096: tmax 512 2454, 1024 2921, 2048 3196, 4096 3334 tok/s (decode unchanged in full mode); 5090 pool mode 1024 is the compromise (scratch grows with tmax and takes pool slots: 2048 cost 1.2 GiB of experts, decode -4..-8%)
            k.expert_i8 = 1;  // sp-moe 12-19: int8 activations (one dp4a plane) instead of 16-bit: golden unchanged (PRO 6000 36 prompts: Compact 0.9297 / KL 0.0675, Ultra 0.9730 / 0.0117 vs 0.9299 / 0.0675, 0.9736 / 0.0117), identity kept; 3090 +2.5% decode (87.7 vs 85.6), drafted +3%
            // sp-draft 12-19 (lossless drafting, greedy output identical to plain in every run): with the dp4a experts a verify row costs 0.12 of a step on the
            // 5090 / PRO 6000 (T2 6.3 ms vs T1 5.6), so ONE DMTP-5 draft per cycle pays: serve drafts it every cycle (gate 0) and does not run the 4-slot second
            // pass (dcut > 1: it costs 0.6 ms and its extra drafts are almost never accepted). Compact chat prompts, spec2 plain -> drafting: PRO 6000 181 -> 231,
            // 5090 152-174 -> 231, 5090 Ultra 135 -> 185 tok/s (tau 1.6); the default policy (rate-ratio gate, dcut 0.22) gave 196 / 195 / 161.
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 1.01f;
            k.source = "RTX PRO 6000 Blackwell (188 SMs, 128 MB L2) 12-18: kbench + bench; sp-moe 12-19: dp4a experts; sp-draft 12-19: one MTP draft per cycle";
            break;
        case ArchClass::BW_SMALL:
            // RTX 5080 / 5070 Ti / 5070 / 5060 Ti (Vast, nc-vast 12-18), Compact, bench 4096 prefill + 128 decode. Pool mode (16 GiB cards hold ~30% of the
            // experts), so time goes to expert copies/misses, not to launch shapes: W1R/W2P/scratch/reserve sweeps moved < 5% (noise) and stay at the defaults.
            // 5080: tmax 512/1024/2048/4096 = prefill 316/380/427/458 tok/s but decode 67/66/65/59 (a bigger chunk takes pool slots) -> 1024.
            // NCX_PIN_FRAC experiment (LRU never evicts the top-prior slots) lowered the hit rate (5080 0.829 -> 0.677 at 90%): not kept.
            k.measured = true;
            k.default_tmax = 2048;  // sp-fleet 07:36 chunk sweep (5080 / 5060 Ti: prefill 32K +15%, decode -2%); cards of <= 12 GiB keep 1024 (arch_vram_rules)
            k.expert_i8 = 1;  // sp-moe 12-19: dp4a experts as BW-big (same sm_120 ISA; golden per class below)
            k.grouped_prefill = true;  // sp-moe 12-19, see BW-big
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.bw_experts = false;      // sp-pp-bw 12-19, see BW-big // OFF by default, see BW-big
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.source = "RTX 5080/5070 Ti/5070/5060 Ti (Vast, nc-vast 12-18): pool mode is copy/miss bound; prefill chunk 1024; CPU experts only on slow host links; sp-moe 12-19: dp4a experts";
            break;
        case ArchClass::ADA:
            // RTX 4090 / 4070 Ti (Vast, nc-vast 12-18): same picture; 4090 tmax 512/1024/2048 prefill 577/575/684 decode 86/81/85, 4070 Ti 228/325/361 and 30.4/29.7/27.4 -> 1024
            k.measured = true;
            k.default_tmax = 2048;  // sp-fleet 07:36 chunk sweep (4060 Ti prefill +25%, decode 0%); >= 24 GiB: 4096 (4090 prefill 1846 -> 2314 / 2557 at decode -0.4 / -1.8%), <= 12 GiB: 1024 (arch_vram_rules)
            k.expert_i8 = 1;  // sp-moe 12-19: dp4a experts as Ampere / BW-big
            k.grouped_prefill = true;  // sp-moe 12-19, see BW-big
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.cpu_off_pool_frac = 0.35;  // 4090 (24 GiB): the pool holds 40% of the Compact experts and the copy path wins (93 vs 63 tok/s with CPU experts); its host-link probe varies 10-23 GB/s with the load of the shared host
            k.source = "RTX 4090/4070 Ti (Vast, nc-vast 12-18): pool mode is copy/miss bound; prefill chunk 1024; CPU experts only on slow host links";
            break;
        case ArchClass::AMPERE:
            // RTX 3090 (Vast, EPYC 7B12, PCIe4 x16), Compact + Ultra, 12-18: kbench layer-call 103-144 us -> 53-58 us with the dp4a expert path (16-bit activations,
            // golden unchanged); the launch shapes only matter for the float path (kept at the measured best 2 / 2); default_tmax is re-measured below.
            k.measured = true;
            k.source = "RTX 3090 sm_86 (82 SMs, 6 MiB L2, PCIe4 x16) nc-sm86 12-18";
            k.expert_i8 = 1;
            k.grouped_prefill = true;  // sp-moe 12-19: 3090 4096-token prefill 745 -> 1192 (tmax 1024), 1469 (tmax 4096); PCIe bound after that
            k.grouped_i8 = 1;  // sp-pp 12-19: INT8 mma.sync m16n8k32 grouped experts (ncx_expert_grouped_i8.inc), golden within noise of TF32
            k.trunk_dp = true;  // sp-fleet 12-19 (sp/moe 2b01da661b, each alone vs base, decode 400 tok): dp4a trunk GEMV +2..5% (3060 +5, 3090 +4, 4090 +4, 5080 +4, 5070 +2, 5060 Ti +3), golden prompt-path top-1/KL identical to base; NCX_TRUNK_DP=0 = off
            k.cpu_off_pool_frac = 0.35;  // 3090 Compact: pool 40% of the experts, copy path 90.7 tok/s vs CPU experts 83.7-85.5
            k.w1_rows_per_warp = 2;
            k.w2_passes = 2;
            k.default_tmax = 2048;  // sp-moe 12-19 with the grouped pool prefill (3090, 4096-token prefill / decode): tmax 1024 1192 / 91.2, 2048 1348 / 90.7, 4096 1469 / 89.5. Before: 3090 Compact prefill 4096: tmax 128 272, 256 369, 512 480, 1024 593, 2048 680 tok/s (decode 90.5 / 90.2 / 89.8 / 89.5 / 88.8)
            break;
        case ArchClass::GB10:  // DGX Spark, measured by nc-spark on a Vast GB10 (12-18); decode shapes: see the sweep in phaseA-tests/notes-nc-spark.md
            k.measured = true;
            k.w1_rows_per_warp = 2;    // decode sweep (Compact, 192 tokens): 34.7-35.3 tok/s for every shape, 2 x 2 best; LPDDR5X-bound, shapes hardly matter
            k.w2_passes = 2;
            k.grouped_prefill = true;  // TF32 tensor-core experts for prefill: 181 -> 884 tok/s (Compact, tmax 1024), golden unchanged
            k.default_tmax = 1024;     // 740 tok/s at 512, 884 at 1024
            // expert_int8 stays off: +4% decode (36.6 tok/s) but the greedy tokens change (4 prompts x 96 tokens differ), not golden-checked
            // graphs stay on: 35.1 vs 33.7 tok/s without
            k.drafting_default_on = false;  // DMTP-5 measured x1.0 to x1.06 here (cycle cost about 2 plain steps)
            k.source = "DGX Spark GB10 (48 SMs, UMA, 273 GB/s) 12-18: bench / longctx / golden (nc-spark)";
            break;
        // Measured by nc-vast2 on Vast rentals 12-18 (Compact pack, pool mode, bench prefill 2048 / decode 128, 2 repeats; golden = 10 teacher prompts, 1403 positions).
        // Expert-kernel shapes (W1R/W2P), graphs (pool mode never captures), scratch policy move decode by <= 3% on these cards: decode is bound by PCIe expert
        // fetches and the int8 trunk. What does move: the prefill chunk (tmax) and the int8-activation dp4a expert kernels. Golden with int8 experts:
        // top-1 91.9-92.0% / KL 0.085-0.086, same as without (91.95% / 0.0859).
        case ArchClass::TURING:
            k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.grouped_f16 = true;  // sp-pp-old 12-19: FP16 wmma grouped experts + FP16 cuBLAS trunk for prefill
            k.expert_i8 = 2;  // sp-fleet 05:15 (2080 Ti):16-bit-activation dp4a experts decode +6%, prefill +24%, golden 92.30 / 0.0846
            k.cpu_on_pool_frac = 0.40;  // sp-fleet 05:15: CPU experts (8 threads) decode +47% on a 12-thread host when the pool holds < 40% of the experts
            k.source = "RTX 2080 Ti 11 GB (Vast, PCIe 3.0) 12-18: tmax 1024 prefill +26% (decode -4%), int8 experts prefill +14% decode +4%; W1R/W2P/scratch flat; DMTP-5 x0.68 so off";
            break;
        case ArchClass::VOLTA:
            k.w1_rows_per_warp = 2; k.w2_passes = 2; k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.grouped_f16 = true;  // sp-pp-old 12-19: FP16 wmma grouped experts + FP16 cuBLAS trunk for prefill
            k.expert_i8 = 2;  // sp-fleet 05:15 (V100):decode +14%, prefill +54%, golden 92.09 / 0.0839; chunk 1024 (07:36: 2048 costs 3% decode, prefill flat)
            k.source = "Tesla V100-SXM2 16 GB (Vast, PCIe 3.0) 12-18: tmax 2048 + int8 experts prefill 109 -> 160 tok/s (+46%), decode +1-3%, W1R=2/W2P=2 +2%; DMTP-5 x0.74 so off";
            break;
        case ArchClass::PASCAL:
            k.w1_rows_per_warp = 2; k.default_tmax = 1024; k.expert_int8 = true; k.measured = true;
            k.source = "Tesla P40 24 GB (Vast, PCIe 3.0) 12-18: W1R=2 decode +6%, int8 experts decode +12% prefill +19%, tmax 1024 prefill +6%; GTX 1080 Ti checked for tokens; DMTP-5 x0.88 on the 1080 Ti so off";
            break;
        // AMD (nc-hip / sp-hip lane): their own entries so that no AMD card falls into an NVIDIA class by its reported compute capability.
        // The int8 dp4a expert + trunk kernels (ncx_sm86_*.cuh) run on v_dot4 (sudot4 on gfx11 / gfx12, sdot4 on gfx103x).
        case ArchClass::RDNA4:
            k.gdp_wy = false;  // sp-hip PP: the chunked WY prefill (hipBLAS strided sgemm) costs 2.9 ms/token on the R9700 (58%% of the prefill) vs 0.026 with the per-token recurrence kernel; equal or better on gfx1100 (0.128 vs 0.087)
            k.trunk_dp = true; k.expert_i8 = 2;
            k.grouped_prefill = true;  // sp-hip PP: f16 WMMA grouped experts for prefill chunks (ncx_expert_grouped_hip.inc): R9700 4K prefill 272 -> 343 tok/s. The int8 trunk GEMM (wmma_gemm, ncx_hip_gemm.cuh) is slower than dequant + hipBLAS on gfx12 (287 vs 343 with both) and stays off.  // v_dot4 (sudot4/sdot4) int8 experts with 16-bit activations: golden-checked per row before this entry says measured
            // sp-rdna4 12-19: lossless DMTP-5 drafting pays on this bandwidth-bound card: a 2-row verify window costs 15.9 ms against 12.9 ms for one row (the trunk is read once), so one
            // draft per cycle (BW-big policy: gate 0, dcut 1.01) at tau 1.58 gives spec2 plain 72.6 -> 101.5 tok/s (x1.40), outputs identical 4/4; the default gate / dcut gave x1.18.
            k.spec_mtp = true;
            k.spec_gate = 0.0;
            k.dcut = 1.01f;
            k.measured = true;  // R9700 (theompc, Windows) 12-19: Compact decode 47.5 -> 75.5 tok/s; the prefill chunk does not matter (tmax 512 / 1024 / 2048 / 4096: 260 / 253 / 266 / 262 prefill, 75.5 / 75.4 / 74.4 / 73.5 decode)
            k.source = "R9700 gfx1201 (theompc, sp-hip 12-19): int8 dot4 experts + trunk, pinned RAM tier on Windows"; break;
        case ArchClass::RDNA3:
            k.gdp_wy = false;  // sp-hip PP: the chunked WY prefill (hipBLAS strided sgemm) costs 2.9 ms/token on the R9700 (58%% of the prefill) vs 0.026 with the per-token recurrence kernel; equal or better on gfx1100 (0.128 vs 0.087)
            k.trunk_dp = true; k.expert_i8 = 2;
            k.grouped_prefill = true;  // v_dot4 (sudot4) int8 experts + trunk with 16-bit activations
            k.default_tmax = 2048;  // with the WMMA experts the prefill is bound by the 7.1 GB/s host link: one expert pass per chunk, so bigger chunks win (4K prefill: 1024 502, 2048 577, 4096 618 tok/s, decode 62.7 / 60.6 at 1024 / 2048). RX 7900 XT 12-19 (Compact, 4096-token prefill / decode 128, 19.6 GiB cap): tmax 512 350 / 63.4, 1024 480 / 62.7, 2048 558 / 60.6 tok/s
            k.measured = true;
            k.source = "RX 7900 XT gfx1100 (boxia, sp-hip 12-19): int8 dot4 experts + trunk, prefill chunk 1024"; break;
        case ArchClass::RDNA35:
            k.gdp_wy = false;  // sp-hip PP: the chunked WY prefill (hipBLAS strided sgemm) costs 2.9 ms/token on the R9700 (58%% of the prefill) vs 0.026 with the per-token recurrence kernel; equal or better on gfx1100 (0.128 vs 0.087)
            k.trunk_dp = true; k.expert_i8 = 2;
            k.grouped_prefill = true;  // v_dot4 (sudot4/sdot4) int8 experts with 16-bit activations: golden-checked per row before this entry says measured
            k.source = "sp-hip: int8 dot4 experts, not fully measured: Strix Halo gfx1151, UMA"; break;
        case ArchClass::RDNA2:
            k.gdp_wy = false;  // sp-hip PP: the chunked WY prefill (hipBLAS strided sgemm) costs 2.9 ms/token on the R9700 (58%% of the prefill) vs 0.026 with the per-token recurrence kernel; equal or better on gfx1100 (0.128 vs 0.087)
            // gfx1030 / 1031 / 1032 have v_dot4_i32_i8 (sdot4, no sudot4 / WMMA); hip_compat __dp4a picks it, other gfx103x fall back to the emulation.
            k.trunk_dp = true; k.expert_i8 = 2;
            // RX 6700 XT 12 GB (gfx1031, boxia, pinned H2D only 2.8 GB/s, so most experts are computed on the CPU / streamed): the prefill chunk decides how often an expert
            // is fetched: tmax 512 23.5 prefill / 19.8 decode, 1024 39 / 19.0, 2048 152 / 17.7, 4096 180 / 13.9 tok/s (4096-token prefill, 128 decode)
            k.default_tmax = 2048;
            k.measured = true;
            k.source = "RX 6700 XT gfx1031 (boxia, sp-hip 12-19): int8 sdot4 experts + trunk, prefill chunk 2048"; break;
        case ArchClass::HOPPER: k.expert_i8 = 2; k.source = "COPY of BW-big (PRO 6000), not measured (no Hopper lane); dp4a experts"; break;
        default: k.source = "unknown class: PRO 6000 defaults"; break;
    }
    return k;
}

// sp-fleet 07:36 prefill-chunk picks that depend on the card's VRAM inside a class (a bigger chunk takes expert slots from the pool: small cards lose decode)
inline void arch_vram_rules(ArchConfig& k, const ArchInfo& a) {
    const double gib = (double)a.vram_bytes / 1073741824.0;
    switch (a.cls) {
        case ArchClass::BW_SMALL: if (gib <= 12.5) k.default_tmax = 1024; break;
        case ArchClass::ADA: if (gib >= 22.0) k.default_tmax = 4096; else if (gib <= 12.5) k.default_tmax = 1024; break;
        case ArchClass::AMPERE: if (gib <= 8.5) k.default_tmax = 512; break;
        default: break;
    }
}

inline int env_int(const char* n, int dflt) {
    const char* v = std::getenv(n);
    return v ? std::atoi(v) : dflt;
}

// env overrides (a user setting always wins over the table)
inline void arch_apply_env(ArchConfig& k) {
    k.w1_rows_per_warp = env_int("NCX_W1R", k.w1_rows_per_warp);
    k.w2_passes = env_int("NCX_W2P", k.w2_passes);
    if (std::getenv("NCX_NO_GRAPH")) k.graphs = false;
    k.graph_max_t = env_int("NCX_GRAPH_MAX_T", k.graph_max_t);
    k.scratch_div = env_int("NCX_SCRATCH_DIV", k.scratch_div);
    k.scratch_max = env_int("NCX_SCRATCH_MAX", k.scratch_max);
    if (const char* v = std::getenv("NCX_RESERVE_GIB")) k.reserve_gib = std::atof(v);
    if (const char* v = std::getenv("NCX_DRAFT")) k.drafting_default_on = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_OVERLAP")) k.shortcut_overlap = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_DCUT")) k.dcut = (float)std::atof(v);
    if (const char* v = std::getenv("NCX_SPEC_MTP")) k.spec_mtp = std::atoi(v) != 0;
    k.spec_max_t = env_int("NCX_SPEC_MAXT", k.spec_max_t);
    if (k.spec_max_t < 1) k.spec_max_t = 1;
    if (k.spec_max_t > 8) k.spec_max_t = 8;
    if (const char* v = std::getenv("NCX_SPEC_RHO")) k.spec_rho0 = std::atof(v);
    if (const char* v = std::getenv("NCX_SPEC_MTPGATE")) k.spec_gate = std::atof(v);
    k.default_tmax = env_int("NCX_TMAX", k.default_tmax);
    k.expert_i8 = env_int("NCX_EXP_I8", k.expert_i8);
    if (const char* v = std::getenv("NCX_CPU_LINK_GBS")) k.cpu_off_link_gbs = (float)std::atof(v);
    k.trunk_dp = env_int("NCX_TRUNK_DP", k.trunk_dp ? 1 : 0) != 0;
    if (const char* v = std::getenv("NCX_DM_SMEM")) k.dm_global = std::atoi(v) == 0;
    if (const char* v = std::getenv("NCX_EXPERT_INT8")) k.expert_int8 = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_GROUPED_F16")) k.grouped_f16 = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_BW")) k.bw_experts = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_WY")) k.gdp_wy = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_WMMA_GEMM")) k.wmma_gemm = std::atoi(v) != 0;
    if (std::getenv("NCX_NO_GROUPED")) k.grouped_prefill = false;
    if (const char* v = std::getenv("NCX_GROUPED")) k.grouped_prefill = std::atoi(v) != 0;
    k.grouped_i8 = env_int("NCX_GROUPED_I8", k.grouped_i8);
    if (k.w1_rows_per_warp != 1 && k.w1_rows_per_warp != 2 && k.w1_rows_per_warp != 4) k.w1_rows_per_warp = 4;
    if (k.w2_passes != 1 && k.w2_passes != 2 && k.w2_passes != 4) k.w2_passes = 4;
}

inline void arch_print(const ArchInfo& a, const ArchConfig& k) {
    std::fprintf(stderr,
                 "[ncx] ARCH %s: sm_%d, %d SMs, L2 %.0f MiB, VRAM %.1f GiB (%s) -> class %s, table: %s%s | w1 rows/warp %d, w2 passes %d, graphs %s (T<=%d), "
                 "scratch 1/%d [%d..%d] slots, reserve %.3f GiB, drafting default %s, tmax %d\n",
                 a.name.c_str(), a.sm, a.sm_count, a.l2_bytes / 1048576.0, a.vram_bytes / 1073741824.0, a.integrated ? "UMA" : "discrete", arch_class_name(a.cls),
                 k.source, k.measured ? "" : " [UNMEASURED COPY]", k.w1_rows_per_warp, k.w2_passes, k.graphs ? "on" : "off", k.graph_max_t, k.scratch_div,
                 k.scratch_min, k.scratch_max, k.reserve_gib, k.drafting_default_on ? "on" : "off", k.default_tmax,
                 k.expert_i8 >= 2 ? "int8 dp4a, 16-bit activations" : (k.expert_i8 == 1 ? "int8 dp4a, int8 activations" : (k.expert_int8 ? "int8 (nc-cuda path)" : "float")));
}

}  // namespace ncx
