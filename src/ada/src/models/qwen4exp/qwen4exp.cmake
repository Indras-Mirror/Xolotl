# Qwen4 (Qwen3.8 Flash-Next and Qwen4-35B-A3B) targets. Per-file flags (--use_fast_math) are set in the cmake/ modules by source path.

# The model's CUDA kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, control vectors.
add_library(model_qwen4exp_kernels STATIC
  src/models/qwen4exp/kernels/ngram.cpp
  src/models/qwen4exp/kernels/dec_moe.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
  src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
  src/models/qwen4exp/kernels/dec_moe_vram.cu
  src/models/qwen4exp/kernels/pk_moe.cu
  src/models/qwen4exp/kernels/s_gemv.cu
  src/models/qwen4exp/kernels/router_top10.cu
  src/models/qwen4exp/kernels/rope.cu
  src/models/qwen4exp/kernels/s2_gemv_q8.cu
  src/models/qwen4exp/kernels/s2_expert_grouped.cu
  src/models/qwen4exp/kernels/shared_expert.cu
  src/models/qwen4exp/kernels/gr.cu
  src/models/qwen4exp/kernels/gdn.cu
  src/models/qwen4exp/kernels/qsa.cu
  src/models/qwen4exp/kernels/native_gr_norm.cu
  src/models/qwen4exp/kernels/native_moe.cu
  src/models/qwen4exp/kernels/native_gdn.cu
  src/models/qwen4exp/kernels/native_gr_postops.cu
  src/models/qwen4exp/kernels/native_router.cu
  src/models/qwen4exp/kernels/native_gdn_preprocess.cu
  src/models/qwen4exp/kernels/native_qsa.cu
  src/models/qwen4exp/kernels/native_rope.cu
  src/models/qwen4exp/kernels/native_ple_postops.cu
  src/models/qwen4exp/kernels/native_qsa_indexer.cu
  src/models/qwen4exp/kernels/ple.cu
  src/models/qwen4exp/kernels/ple_dev.cu
  src/models/qwen4exp/kernels/kv_q8.cu
  src/models/qwen4exp/kernels/kv_k8v5.cu
  src/models/qwen4exp/kernels/kv_stream.cu
  src/models/qwen4exp/kernels/kv_q4.cu
  src/models/qwen4exp/kernels/fused_gr.cu
  src/models/qwen4exp/kernels/cvec.cu
  src/models/qwen4exp/kernels/qsa_decode_attn.cu
  src/models/qwen4exp/kernels/qsa_dec_fused.cu
  src/models/qwen4exp/kernels/q5k_head.cu
  src/models/qwen4exp/kernels/q6k_head.cu
  src/models/qwen4exp/kernels/q80_proxy.cu
  src/models/qwen4exp/kernels/q80_vhead.cu
    src/models/qwen4exp/kernels/qsa_topk_part.cu
  src/models/qwen4exp/kernels/fused_gdn.cu
  src/models/qwen4exp/kernels/qsa_select.cu
  src/models/qwen4exp/kernels/qsa_select_wide.cu
  src/models/qwen4exp/kernels/verify_kernels.cu
  src/models/qwen4exp/kernels/l2_read.cu
  src/models/qwen4exp/kernels/dense_tc.cu
  src/models/qwen4exp/kernels/dense_w8a8.cu
  src/models/qwen4exp/kernels/i8p_head.cu
  src/models/qwen4exp/kernels/dense_sk.cu
  src/models/qwen4exp/kernels/dense_sk_q8.cu
  src/models/qwen4exp/kernels/mid_chain.cu
  src/models/qwen4exp/kernels/mid_chain_a3b.cu
  src/models/qwen4exp/kernels/qsa_mid.cu
  src/models/qwen4exp/kernels/hc_fused.cu
  src/models/qwen4exp/kernels/hc_fused_a3b.cu
  src/models/qwen4exp/kernels/hc8_gr.cu
  src/models/qwen4exp/kernels/dmtp_ops.cu
)
# the v3 prompt attention and the decode attention (its NVFP4 tile decode) build in their own small static library for the arch-specific target, so its NVFP4 codes
# convert with cvt.rn.f16x2.e2m1x2 (the pattern of the kernels_tile arch-specific target); model_qwen4exp_kernels
# links it PUBLIC, so qsa_prompt_attn_parity and the engine still find it. It links kernels and kernels_cpu;
# src is added to its includes for the shared fp4_cvt.cuh.
add_library(model_qwen4exp_prompt_attn STATIC src/models/qwen4exp/kernels/qsa_prompt_attn.cu
            src/models/qwen4exp/kernels/qsa_dec_attn.cu
            src/models/qwen4exp/kernels/qsa_prompt_union.cu)
set_target_properties(model_qwen4exp_prompt_attn PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_prompt_attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_qwen4exp_prompt_attn PUBLIC kernels kernels_cpu prefill_i8)
# the peer window kernel on the tensor-core experts: the a-variant architecture, its E2M1 codes convert with cvt.rn.f16x2.e2m1x2
add_library(model_qwen4exp_peer_tiles STATIC src/models/qwen4exp/kernels/dec_moe_peer_t_m0.cu
            src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu)
set_target_properties(model_qwen4exp_peer_tiles PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_peer_tiles PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_qwen4exp_peer_tiles PUBLIC kernels kernels_cpu)
# the 2048-wide hyper-connection read as NInfer's FP8 mix chain (FP8 block-scaled mma: the a-variant)
add_library(model_qwen4exp_hc_fp8_mix STATIC src/models/qwen4exp/kernels/hc_fp8_mix.cu)
set_target_properties(model_qwen4exp_hc_fp8_mix PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_hc_fp8_mix PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4exp_hc_fp8_mix PUBLIC fp8_tma $<LINK_ONLY:kernels>)   # native_quantize_q8_1 (not its compile flags)
target_link_libraries(model_qwen4exp_kernels PUBLIC kernels kernels_cpu model_qwen4exp_hc_fp8_mix prefill_i8
                      model_qwen4exp_prompt_attn model_qwen4exp_peer_tiles)

# The composed layer: layer and session, the verify windows, the MTP drafter, the conversation state.
add_library(model_qwen4exp_engine STATIC src/models/qwen4exp/decode/layer.cpp src/models/qwen4exp/decode/layer_ops.cpp src/models/qwen4exp/decode/layer_run.cpp src/models/qwen4exp/decode/expert_dispatch.cpp
  src/models/qwen4exp/decode/session.cpp
  src/models/qwen4exp/decode/session_graphs.cpp
  src/models/qwen4exp/decode/session_loop.cpp
  src/models/qwen4exp/decode/kv_arena.cpp
  src/models/qwen4exp/decode/layout.cpp
  src/models/qwen4exp/decode/native_head.cpp
  src/models/qwen4exp/decode/native_dense.cpp
  src/models/qwen4exp/decode/verify/batch_capture.cpp
  src/models/qwen4exp/decode/verify/batch_execution.cpp
  src/models/qwen4exp/decode/verify/batch_sessions.cpp
  src/models/qwen4exp/decode/verify/capture.cpp
  src/models/qwen4exp/decode/verify/commit.cpp
  src/models/qwen4exp/decode/verify/cpu_warm.cpp
  src/models/qwen4exp/decode/verify/diagnostics.cpp
  src/models/qwen4exp/decode/verify/execution.cpp
  src/models/qwen4exp/decode/verify/expert_execution.cpp
  src/models/qwen4exp/decode/verify/expert_plan.cpp
  src/models/qwen4exp/decode/verify/expert_resources.cpp
  src/models/qwen4exp/decode/verify/gdn_split.cpp
  src/models/qwen4exp/decode/verify/hc8.cpp
  src/models/qwen4exp/decode/verify/head_split.cpp
  src/models/qwen4exp/decode/verify/lifecycle.cpp
  src/models/qwen4exp/decode/verify/profile.cpp
  src/models/qwen4exp/decode/verify/projection.cpp
  src/models/qwen4exp/decode/verify/record.cpp
  src/models/qwen4exp/decode/verify/record_gdn.cpp
  src/models/qwen4exp/decode/verify/record_head.cpp
  src/models/qwen4exp/decode/verify/record_inputs.cpp
  src/models/qwen4exp/decode/verify/record_layer.cpp
  src/models/qwen4exp/decode/verify/record_moe.cpp
  src/models/qwen4exp/decode/verify/record_qsa.cpp
  src/models/qwen4exp/decode/verify/sampling.cpp
  src/models/qwen4exp/decode/mtp/helpers.cpp
  src/models/qwen4exp/decode/mtp/lifecycle.cpp
  src/models/qwen4exp/decode/mtp/tensors.cpp
  src/models/qwen4exp/decode/mtp/load.cpp
  src/models/qwen4exp/decode/mtp/head.cpp
  src/models/qwen4exp/decode/mtp/forward.cpp
  src/models/qwen4exp/decode/mtp/graphs.cpp
  src/models/qwen4exp/decode/mtp/branches.cpp
  src/models/qwen4exp/decode/mtp/conditional.cpp
  src/models/qwen4exp/decode/mtp/prefill.cpp
  src/models/qwen4exp/decode/dflash2.cpp
  src/models/qwen4exp/decode/dflash2_load.cpp
  src/models/qwen4exp/decode/dmtp.cpp
  src/models/qwen4exp/decode/dmtp_load.cpp
  src/models/qwen4exp/decode/mtp/context.cpp
  src/models/qwen4exp/decode/mtp/draft.cpp
  src/models/qwen4exp/decode/mtp/stores.cpp
  src/models/qwen4exp/decode/mtp/batching.cpp
  src/models/qwen4exp/decode/mtp/slots.cpp
  src/models/qwen4exp/conversation/conversation_snapshot.cpp
  src/models/qwen4exp/conversation/conversation_state.cpp)
if(BUILD_TESTING)
  option(XOLOTL_MTP_SLOT_CHECKS "Build the MTP slot comparison and fault-injection engine" OFF)
  if(XOLOTL_MTP_SLOT_CHECKS)
    target_sources(model_qwen4exp_engine PRIVATE src/models/qwen4exp/decode/mtp/slot_check.cpp)
    set_source_files_properties(
      src/models/qwen4exp/decode/mtp/draft.cpp
      src/models/qwen4exp/decode/mtp/lifecycle.cpp
      src/models/qwen4exp/decode/mtp/slots.cpp
      src/models/qwen4exp/serve/session.cpp
      PROPERTIES COMPILE_DEFINITIONS XOLOTL_MTP_SLOT_CHECKS)
  endif()
endif()
target_include_directories(model_qwen4exp_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4exp_engine PUBLIC core model tiers model_qwen4exp_kernels kernels_cpu window_gemm ${_gpu_runtime_target})

# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).
add_library(model_qwen4exp_prefill STATIC src/models/qwen4exp/prefill/gemm.cu src/models/qwen4exp/prefill/kernels.cu
  src/models/qwen4exp/prefill/lifecycle.cpp
  src/models/qwen4exp/prefill/layout.cpp
  src/models/qwen4exp/prefill/projection.cpp
  src/models/qwen4exp/prefill/draft_kv.cpp
  src/models/qwen4exp/prefill/peer.cpp
  src/models/qwen4exp/prefill/pipeline.cpp
  src/models/qwen4exp/prefill/statistics.cpp
  src/models/qwen4exp/prefill/run.cpp
  src/models/qwen4exp/prefill/inputs.cpp
  src/models/qwen4exp/prefill/ple.cpp
  src/models/qwen4exp/prefill/stream.cpp
  src/models/qwen4exp/prefill/ahead.cpp
  src/models/qwen4exp/prefill/layer.cpp
  src/models/qwen4exp/prefill/gdn.cpp
  src/models/qwen4exp/prefill/qsa.cpp
  src/models/qwen4exp/prefill/shared_expert.cpp
  src/models/qwen4exp/prefill/routing.cpp
  src/models/qwen4exp/prefill/cpu_experts.cpp
  src/models/qwen4exp/prefill/experts.cpp
  src/models/qwen4exp/prefill/expert_fused.cpp
  src/models/qwen4exp/prefill/expert_mmq.cpp
  src/models/qwen4exp/prefill/expert_fp4.cpp
  src/models/qwen4exp/prefill/expert_mx8.cpp
  src/models/qwen4exp/prefill/expert_fp16.cpp
  src/models/qwen4exp/prefill/peer_experts.cpp
  src/models/qwen4exp/prefill/expert_stream.cpp
  src/models/qwen4exp/prefill/combine.cpp
  src/models/qwen4exp/prefill/handoff.cpp)
target_include_directories(model_qwen4exp_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_engine prefill_mxfp8 cublas_library ${_gpu_runtime_target})

# Built when asked for: cmake --build BUILD --target exl3_mixed_parity
add_executable(exl3_mixed_parity EXCLUDE_FROM_ALL src/models/qwen4exp/exl3_mixed_parity.cpp)
target_link_libraries(exl3_mixed_parity PRIVATE model_qwen4exp_engine)
