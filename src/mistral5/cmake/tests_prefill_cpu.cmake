# cmake/tests_prefill_cpu.cmake - tests: the prompt-path GEMMs, the expert parity programs, the real-weight checks and the CPU kernels.
# Included from the top-level CMakeLists.txt at its place in the order.

if(BUILD_TESTING)
  if(XOLOTL_MODEL_QWEN4EXP)
  # the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
  add_executable(prefill_fused_moe_test tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp)
  target_link_libraries(prefill_fused_moe_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
  set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
  add_executable(prefill_fused_iq_test tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp)
  target_link_libraries(prefill_fused_iq_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
  set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
  add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
  target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
  xolotl_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
  set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  if(XOLOTL_PEER_ARCH_FLAGS)
    # its SwiGLU runs on the second card, which may be an older peer
    set_property(SOURCE tests/prefill/peer_share_parity.cu APPEND PROPERTY COMPILE_OPTIONS
                 ${XOLOTL_PEER_ARCH_FLAGS})
  endif()
  if(XOLOTL_MODEL_QWEN4EXP)
  add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
  target_include_directories(prefill_pinned_copy_test PRIVATE src)
  xolotl_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)
  add_executable(prefill_ple_warm_test tests/models/qwen4exp/prefill/prefill_ple_warm_test.cpp)
  target_include_directories(prefill_ple_warm_test PRIVATE src)
  target_link_libraries(prefill_ple_warm_test PRIVATE warnings Threads::Threads)
  xolotl_cpu_test(NAME prefill_ple_warm_test COMMAND prefill_ple_warm_test)
  # the warm-up blocks its caller and spawns no thread, and survives warm-ups beside driver traffic
  add_executable(prefill_ple_warm_race_test tests/models/qwen4exp/prefill/prefill_ple_warm_race_test.cpp)
  target_link_libraries(prefill_ple_warm_race_test PRIVATE model_qwen4exp_prefill platform ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_ple_warm_race_test COMMAND prefill_ple_warm_race_test)
  set_tests_properties(prefill_ple_warm_race_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  add_executable(prefill_cancel_stream_sync_test tests/models/qwen4exp/prefill/prefill_cancel_stream_sync_test.cpp)
  target_link_libraries(prefill_cancel_stream_sync_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_cancel_stream_sync_test COMMAND prefill_cancel_stream_sync_test)
  set_tests_properties(prefill_cancel_stream_sync_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  # the prompt path's routed-entry histogram against a host count
  add_executable(prefill_route_count_test tests/models/qwen4exp/prefill/prefill_route_count_test.cpp)
  target_link_libraries(prefill_route_count_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_route_count_test COMMAND prefill_route_count_test)
  set_tests_properties(prefill_route_count_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt path's buffer layout against its sizing (no device memory), once per expert layout
  add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
  target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  foreach(_mode nvfp4 mixed kquant q2)
    xolotl_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
    set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  # a stale residency entry in each fused path: the refusal, in the streamed walk's words
  add_executable(prefill_fused_refusal_test tests/models/qwen4exp/prefill/prefill_fused_refusal_test.cpp)
  target_include_directories(prefill_fused_refusal_test PRIVATE src)
  target_link_libraries(prefill_fused_refusal_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_fused_refusal_test COMMAND prefill_fused_refusal_test)
  set_tests_properties(prefill_fused_refusal_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the prompt path's product against a resident BF16 projection (a pack's QSA K/V) against bf16_w rounded and a
  # double-precision CPU product, rows bitwise at any chunk width
  add_executable(prefill_bf16_proj_test tests/models/qwen4exp/prefill/prefill_bf16_proj_test.cpp)
  target_link_libraries(prefill_bf16_proj_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_bf16_proj_test COMMAND prefill_bf16_proj_test --no-bench)
  set_tests_properties(prefill_bf16_proj_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # MMQ for the K-quant experts against the FP16 dequant + cuBLAS path and a double-precision reference (--bench: timings)
  add_executable(prefill_mmq_iq1s_test tests/cuda/prefill_mmq_iq1s_test.cpp)
  target_link_libraries(prefill_mmq_iq1s_test PRIVATE model_qwen4exp_prefill mmq kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_mmq_iq1s_test COMMAND prefill_mmq_iq1s_test)
  set_tests_properties(prefill_mmq_iq1s_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(prefill_mmq_kq_test tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp)
  target_link_libraries(prefill_mmq_kq_test PRIVATE model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_mmq_kq_test COMMAND prefill_mmq_kq_test)
  set_tests_properties(prefill_mmq_kq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a token's dense prompt product at its full window width against the same rows in narrower and wider batches (#132)
  add_executable(prefill_width_test tests/cuda/prefill_width_test.cpp)
  target_link_libraries(prefill_width_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_width_test COMMAND prefill_width_test)
  set_tests_properties(prefill_width_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
  # microbench line
  add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
  target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
  set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_mmq_mxfp4_test tests/cuda/prefill_mmq_mxfp4_test.cpp)
  target_link_libraries(prefill_mmq_mxfp4_test PRIVATE mmq ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_mmq_mxfp4_test COMMAND prefill_mmq_mxfp4_test --no-bench)
  set_tests_properties(prefill_mmq_mxfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # every MMQ kernel a launch can pick (20 formats, each tile width, plain and fallback tiles, both launch shapes, both
  # ways to address the weights) against a double-precision reference
  add_executable(prefill_mmq_tiles_test tests/cuda/prefill_mmq_tiles_test.cpp)
  target_link_libraries(prefill_mmq_tiles_test PRIVATE mmq ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_mmq_tiles_test COMMAND prefill_mmq_tiles_test)
  set_tests_properties(prefill_mmq_tiles_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  xolotl_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(XOLOTL_MODEL_QWEN4EXP)
if(BUILD_TESTING)
  # the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
  add_executable(prefill_hc_up_mix_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp)
  target_link_libraries(prefill_hc_up_mix_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_hc_up_mix_test COMMAND prefill_hc_up_mix_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the hc up product on 8-bit rows (FP8 and int8) fused with the mix, against a double-precision reference
  add_executable(prefill_hc_up_mix_q_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_q_test.cpp)
  target_link_libraries(prefill_hc_up_mix_q_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_hc_up_mix_q_test COMMAND prefill_hc_up_mix_q_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_q_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the TMA dense W4A4 product against a double reference, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the NVFP4 expert batch on the TMA kernels at 2048 / 512 against CPU references, rows bitwise under another routing
  add_executable(moe_fp4_tma_test tests/kernels/moe_fp4_tma_test.cpp)
  target_link_libraries(moe_fp4_tma_test PRIVATE prefill_fp4 ggml_quants ${_gpu_runtime_target})
  xolotl_gpu_test(NAME moe_fp4_tma_test COMMAND moe_fp4_tma_test)
  set_tests_properties(moe_fp4_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  xolotl_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_fp4_test tests/models/qwen4exp/prefill/prefill_fp4_test.cpp)
  target_link_libraries(prefill_fp4_test PRIVATE prefill_fp4 mmq ${_gpu_runtime_target})
  xolotl_gpu_test(NAME prefill_fp4_test COMMAND prefill_fp4_test --no-bench)
  set_tests_properties(prefill_fp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
endif()
if(BUILD_TESTING)
  add_executable(native_expert_parity
    tests/kernels/native_expert_parity.cpp
    tests/kernels/native_expert_parity_cpu.cpp
    tests/kernels/native_expert_parity_gpu_pair.cpp
    tests/kernels/native_expert_parity_mxfp4.cpp
    tests/kernels/native_expert_parity_gateless.cpp)
  target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  if(XOLOTL_BUILD_BENCH)
    add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  endif()
  # IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
  add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
  target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(iq1s_parity PRIVATE XOLOTL_IQ1S_GPU)
  target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  if(XOLOTL_MODEL_QWEN4EXP)
  add_executable(ds41_peer_parity tests/kernels/ds41_peer_parity.cpp)
  target_include_directories(ds41_peer_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_peer_parity PRIVATE model_qwen4exp_engine kernels kernels_cpu core ${_gpu_runtime_target})
  xolotl_gpu_test(NAME ds41_peer_parity COMMAND ds41_peer_parity)
  endif()
  xolotl_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
  set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
  xolotl_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the STQ-Trellis (PAIR1) codec and experts: the shipped fixture tiles, every ISA bit for bit, a double reference
  add_executable(stq_pair1_parity tests/kernels/stq_pair1_parity.cpp)
  target_link_libraries(stq_pair1_parity PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME stq_pair1_parity COMMAND stq_pair1_parity)
  set_tests_properties(stq_pair1_parity PROPERTIES TIMEOUT 300)
  # the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
  add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp)
  target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  xolotl_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
  set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
  if(XOLOTL_MODEL_QWEN4EXP)
  # DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
  add_executable(dec_moe_parity
    tests/models/qwen4exp/kernels/dec_moe_parity.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_support.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_two_card.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_window.cpp)
  target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ggml_quants ${_gpu_runtime_target})
  xolotl_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
  xolotl_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)   # the same at Qwen4-35B-A3B's widths, peer kernel included
  xolotl_gpu_test(NAME dec_moe_parity_a3b_mxfp8 COMMAND dec_moe_parity --a3b-mxfp8)   # MXFP8 experts at Qwen4-35B-A3B's widths, peer kernel included
  xolotl_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic K-quant and i-quant experts at the real geometry
  xolotl_gpu_test(NAME dec_moe_parity_a3b_kq COMMAND dec_moe_parity --a3b-kq)   # the K-quant pairs of the Unsloth Qwen4-35B-A3B files, CUDA0's tail
  # the peer window kernel's tensor-core experts (the f16 rows CUDA0 publishes) bitwise vs the main card's tile call
  add_executable(dec_moe_peer_tile_parity tests/models/qwen4exp/kernels/dec_moe_peer_tile_parity.cpp)
  target_include_directories(dec_moe_peer_tile_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_peer_tile_parity PRIVATE model_qwen4exp_kernels kernels kernels_cpu ${_gpu_runtime_target})
  xolotl_gpu_test(NAME dec_moe_peer_tile_parity COMMAND dec_moe_peer_tile_parity)
  set_tests_properties(dec_moe_peer_tile_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
  # reference, GPU dequantizers against to_float.
  foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    xolotl_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # Check both scale-tail layouts at the two expert geometries, including the guard on streamed down.
  foreach(_pair nvfp4/q8_0 q8_0/nvfp4)
    string(REPLACE "/" "_" _name "${_pair}")
    xolotl_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic
                    ${_pair}@2560:640 ${_pair}@2304:1152)
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # GLM-5.3-Flash's own expert geometry: IQ1_S gate/up and IQ3_XXS down at 4096x2048 with the SwiGLU clamp 10.
  # The tier sends a routed expert either to these device kernels or to the CPU pool's vec_dots, each over the
  # activation its own quantizer makes, so this pair's spread is how far the tier's choice can move a window.
  xolotl_gpu_test(NAME native_expert_parity_glm5next COMMAND native_expert_parity --synthetic "iq1_s/iq3_xxs@4096:2048#c10")
  set_tests_properties(native_expert_parity_glm5next PROPERTIES TIMEOUT 300)
  foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    xolotl_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
  endforeach()
  xolotl_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
  # Gemma 4's GELU experts, NVFP4 and MXFP8 (the padded down), CPU tier and GPU against a double reference
  xolotl_gpu_test(NAME native_expert_parity_gemma4 COMMAND native_expert_parity --gemma4)
  xolotl_gpu_test(NAME native_expert_parity_gateless COMMAND native_expert_parity --gateless)   # gateless squared-ReLU MXFP4 experts, CPU tier and GPU
  # the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
  xolotl_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
  # MXFP4 down experts at the deepseek41 geometry: dequantizer, the AVX-2/AVX-512 dots and one native expert
  xolotl_cpu_test(NAME native_expert_parity_mxfp4 COMMAND native_expert_parity --mxfp4)
  # the BF16 token embedding gathered and dequantized bit for bit
  xolotl_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
  # the Q6_K token embedding dequantized against ggml's reference
  xolotl_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
  # the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
  xolotl_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
  # NVFP4 on the CPU tier: AVX2/AVX-512 dots vs plain C, the expert with its tail scales vs a double reference
  xolotl_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4)
  set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)
endif()
# real-weight checks: test programs, not part of a release
if(BUILD_TESTING)
  if(XOLOTL_MODEL_QWEN4EXP)
  add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
  target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
  # a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent field-by-field decode (host, synthetic, no model)
  add_executable(ple_bf16_parity tests/kernels/ple_bf16_parity.cpp)
  target_include_directories(ple_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_bf16_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  xolotl_embed_manifest(ple_bf16_parity)
  xolotl_cpu_test(NAME ple_bf16_parity COMMAND ple_bf16_parity)
  # the gather pool under concurrent load: eight threads through gather_rows (ram/locked, n >= 1024) against the
  # single-row oracle, the capture-delay seam widening the cross-generation window (host, synthetic, no model).
  # The test compiles ngram.cpp itself with the seam macro set, the way xolotl-dequant compiles dequant.cpp with
  # its own: the executable's objects satisfy the symbols, the library's copy is never pulled in, and the shipping
  # build carries no seam state and no per-wake branch.
  add_executable(ple_gather_pool_test tests/kernels/ple_gather_pool_test.cpp
    src/models/qwen4exp/kernels/ngram.cpp)
  target_compile_definitions(ple_gather_pool_test PRIVATE XOLOTL_PLE_CAPTURE_SEAM)
  target_include_directories(ple_gather_pool_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_gather_pool_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  xolotl_embed_manifest(ple_gather_pool_test)
  xolotl_cpu_test(NAME ple_gather_pool_test COMMAND ple_gather_pool_test)
  set_tests_properties(ple_gather_pool_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  # a synthetic Q5_1 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent decode of the logical codes on the d/m grid (host, synthetic)
  add_executable(ple_q5_1_parity tests/kernels/ple_q5_1_parity.cpp)
  target_include_directories(ple_q5_1_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_q5_1_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  xolotl_cpu_test(NAME ple_q5_1_parity COMMAND ple_q5_1_parity)
  # the n-gram table's EXL3 rows (types 180 + K) against the format's decoder, through PleTable (host, synthetic)
  add_executable(exl3_ngram_parity tests/kernels/exl3_ngram_parity.cpp)
  target_include_directories(exl3_ngram_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_ngram_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  xolotl_cpu_test(NAME exl3_ngram_parity COMMAND exl3_ngram_parity)
  endif()
  add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
  target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(q5_projection_parity PRIVATE kernels artifact ggml_quants ${_gpu_runtime_target})
endif()

if(BUILD_TESTING)
  # Both programs test a Linux-only surface: the cgroup quota files and the Linux affinity backend's headers.
  # Neither exists on Windows, so neither is built or run there.
  if(NOT WIN32)
    add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
    target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
    xolotl_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
    xolotl_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the full model; run it by hand)
  add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
  target_link_libraries(dequant_bf16_test PRIVATE kernels artifact ${_gpu_runtime_target})

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  if(XOLOTL_BUILD_BENCH)
    add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
    target_link_libraries(avx_bench PRIVATE kernels_cpu)
  endif()

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  add_executable(mxfp4_cpu_rows_test tests/kernels/cpu/mxfp4_cpu_rows_test.cpp)
  target_link_libraries(mxfp4_cpu_rows_test PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME mxfp4_cpu_rows_test COMMAND mxfp4_cpu_rows_test)
  if(XOLOTL_ARM64)
    set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  # the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
  add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
  target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
  if(XOLOTL_ARM64)
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  add_executable(kq_cpu_rows_test tests/kernels/cpu/kq_cpu_rows_test.cpp)
  target_link_libraries(kq_cpu_rows_test PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME kq_cpu_rows_test COMMAND kq_cpu_rows_test)
  set_tests_properties(kq_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # one pool driven by several threads at once (the layer split's shared CPU budget); a hang fails it
  add_executable(pool_shared_test tests/kernels/cpu/pool_shared_test.cpp)
  target_link_libraries(pool_shared_test PRIVATE kernels_cpu platform)
  xolotl_cpu_test(NAME pool_shared_test COMMAND pool_shared_test)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  xolotl_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # Inkling 2's GSQ-RCO expert types (IQ gate/up over Q2_0 / IQ4_NL down, softcapped SwiGLU) on the pool against a double
  # reference of the dequantized blob, and batch independence
  add_executable(inkling2_native_expert_cpu_parity tests/models/inkling2/native_expert_cpu_parity.cpp)
  target_link_libraries(inkling2_native_expert_cpu_parity PRIVATE kernels_cpu platform)
  xolotl_cpu_test(NAME inkling2_native_expert_cpu_parity COMMAND inkling2_native_expert_cpu_parity)
  set_tests_properties(inkling2_native_expert_cpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test
    tests/kernels/cpu/iq_avx2_test.cpp
    tests/kernels/cpu/iq_avx2_checks.cpp
    tests/kernels/cpu/iq_avx2_rows.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  xolotl_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  add_executable(iq1_avx2_test tests/kernels/cpu/iq1_avx2_test.cpp)
  target_link_libraries(iq1_avx2_test PRIVATE kernels_cpu)
  xolotl_cpu_test(NAME iq1_avx2_test COMMAND iq1_avx2_test)
  set_tests_properties(iq1_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  xolotl_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile has a Linux backend and a Windows backend, and this test covers those two; macOS is not a platform
  # the engine builds for.
  if((UNIX AND NOT APPLE) OR WIN32)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE XOLOTL_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    xolotl_embed_manifest(direct_file_async_test)
    xolotl_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()
