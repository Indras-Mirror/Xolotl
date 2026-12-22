# cmake/cpu_prefill_libs.cmake - the speculation components, the CPU kernels, ggml's extracted parts and the prompt-path GEMM libraries.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp src/spec/draft_vocab.cpp)
target_include_directories(spec PUBLIC include)
target_link_libraries(spec PUBLIC platform)
if(BUILD_TESTING)
  add_executable(spec_tests
    tests/spec/spec_suite_main.cpp
    tests/spec/suffix_drafter_test.cpp
    tests/spec/controller_test.cpp
    tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  basalt_cpu_test(NAME spec_tests COMMAND spec_tests)
  add_executable(spec_draft_vocab_test tests/spec/draft_vocab_test.cpp)
  target_link_libraries(spec_draft_vocab_test PRIVATE spec)
  basalt_cpu_test(NAME spec_draft_vocab_test COMMAND spec_draft_vocab_test)
  add_executable(spec_draft_ctx_test tests/spec/draft_ctx_test.cpp)
  target_link_libraries(spec_draft_ctx_test PRIVATE spec)
  basalt_cpu_test(NAME spec_draft_ctx_test COMMAND spec_draft_ctx_test)
endif()
if(BUILD_TESTING)
  # header-only serve/program policy tests (CPU)
  add_executable(program_header_tests
    tests/program/program_header_suite_main.cpp
    tests/program/conv_cache_test.cpp
    tests/program/prefix_anchor_test.cpp
    tests/program/prompt_parts_test.cpp
    tests/program/batch_plan_test.cpp
    tests/program/media_cache_test.cpp)
  target_include_directories(program_header_tests PRIVATE src include)
  target_link_libraries(program_header_tests PRIVATE platform warnings)
  basalt_cpu_test(NAME program_header_tests COMMAND program_header_tests)
  # header-only kernel bit/rule tests (CPU)
  add_executable(kernels_header_tests
    tests/kernels/kernels_header_suite_main.cpp
    tests/kernels/bf16_bits_test.cpp
    tests/kernels/route_lossy_test.cpp
    tests/kernels/sampler_rows_batchable_test.cpp)
  target_include_directories(kernels_header_tests PRIVATE include)
  basalt_cpu_test(NAME kernels_header_tests COMMAND kernels_header_tests)
endif()

add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The reference quantizers round with nearest_int(), a float add of 1.5 * 2^23 to the scaled value. GNU C contracts
# that product and add into one FMA (-ffp-contract=fast) wherever the compile flags carry FMA (-march=native, x86-64-v3),
# and the single rounding gives other ties than the build without it: the Q8_K reference then differs from the AVX2
# quantizer it is the parity reference for (native_expert_parity_q8k_quant). Keep the rounding of the baseline build.
target_compile_options(ggml_quants PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx512.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq1_avx2.cpp src/kernels/cpu/iq1_avx2_vnni.cpp
                                         src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_avx2_vnni.cpp
                                         src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
                                         src/kernels/cpu/exl3_avx2_vnni.cpp src/kernels/cpu/exl3_avx512.cpp
                                         src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp
                                         src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it). MSVC compiles the
# intrinsics without a switch.
if(MSVC)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
else()
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
endif()
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
# the EXL3 experts' AVX2, AVX-VNNI and AVX-512 rows (called behind cpu_avx2_ok / cpu_avxvnni_ok / cpu_avx512_ok)
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BASALT_ARM64)
  basalt_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL basalt_arm64_disable avx_bench exl3_gpu_parity iq_avx2_test iq1_avx2_test iq_avx512_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
if(BUILD_TESTING)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity tests/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
  basalt_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
# appended: the PEER_ADA block above already set these files' options (the peer's sm_89 code)
set_property(SOURCE ${_mmq_fast_srcs} APPEND PROPERTY COMPILE_OPTIONS "--use_fast_math")
# MSVC's COFF object holds 65536 sections; the instantiated MMQ formats exceed that in one TU without /bigobj.
if(MSVC)
  target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp_prefill PUBLIC mmq peer_share prefill_i8 prefill_q8)
# the FP4 block-scaled tensor-core products (need the a-variant of the architecture)
# the fused prompt experts: on the MMQ device code, with its flags
add_library(model_qwen4exp_moe_fused STATIC src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(model_qwen4exp_moe_fused PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_moe_fused)
endif()
# a prompt chunk's products against FP8 E4M3 weights on the FP8 tensor cores (W8A8)
add_library(prefill_fp8 STATIC src/prefill/fp8_gemm.cu)
set_target_properties(prefill_fp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the block-scaled mma
target_include_directories(prefill_fp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the quantizer and product against CPU references, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp8_gemm_test tests/kernels/fp8_gemm_test.cpp)
  target_link_libraries(fp8_gemm_test PRIVATE prefill_fp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp8_gemm_test COMMAND fp8_gemm_test)
  set_tests_properties(fp8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the producers that round their rows to E4M3 for an F8 output projection: bitwise quantize's
  add_executable(e4m3_producers_test tests/kernels/e4m3_producers_test.cpp)
  target_link_libraries(e4m3_producers_test PRIVATE prefill_fp8 prefill_i8 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME e4m3_producers_test COMMAND e4m3_producers_test)
  set_tests_properties(e4m3_producers_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the prompt chunk's BF16 entry points against the FP32 kernels on the widened values
  add_executable(bf16_chunk_test tests/kernels/bf16_chunk_test.cpp)
  target_link_libraries(bf16_chunk_test PRIVATE prefill_fp8 prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME bf16_chunk_test COMMAND bf16_chunk_test)
  set_tests_properties(bf16_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# NInfer's row-scaled E4M3 W8A8 GEMM (the block-scaled FP8 mma needs the a-variant of the architecture); its device
# templates are include/basalt/kernels/fp8_tma/*.cuh
add_library(fp8_tma STATIC src/kernels/cuda/fp8_gemm.cu)
set_target_properties(fp8_tma PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(fp8_tma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fp8_tma PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the plain product at the hyper-connection down shape against a CPU product, the same bits at every call length;
  # --bench for us a call, --tiers for tile schedules through the same launcher
  add_executable(fp8_a8_gemm_test tests/kernels/fp8_a8_gemm_test.cu)
  set_target_properties(fp8_a8_gemm_test PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_link_libraries(fp8_a8_gemm_test PRIVATE fp8_tma ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp8_a8_gemm_test COMMAND fp8_a8_gemm_test)
  set_tests_properties(fp8_a8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC mmq ${_gpu_runtime_target})
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
# MMQ's MXFP8 products run on this GEMM
target_link_libraries(mmq PUBLIC prefill_mxfp8)
if(BUILD_TESTING)
  add_executable(moe_mxfp8_test tests/kernels/moe_mxfp8_test.cpp)
  target_link_libraries(moe_mxfp8_test PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
  set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(qwen4_mx8_prefill_parity tests/kernels/qwen4_mx8_prefill_parity.cpp)
  target_link_libraries(qwen4_mx8_prefill_parity PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen4_mx8_prefill_parity COMMAND qwen4_mx8_prefill_parity)
  set_tests_properties(qwen4_mx8_prefill_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# a prompt chunk's products against int8 planes (per-128 block scales) on the int8 tensor cores (W8A8)
add_library(prefill_i8 STATIC src/prefill/i8_gemm.cu)
set_target_properties(prefill_i8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_i8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_i8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the epilogues bit for bit: BF16 is Store's value rounded, Add adds it, on every path
  add_executable(i8_gemm_epilogue_test tests/kernels/i8_gemm_epilogue_test.cpp)
  target_link_libraries(i8_gemm_epilogue_test PRIVATE prefill_i8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME i8_gemm_epilogue_test COMMAND i8_gemm_epilogue_test)
  set_tests_properties(i8_gemm_epilogue_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
add_library(prefill_q8 STATIC src/prefill/q8_gemm.cu)
set_target_properties(prefill_q8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_q8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_q8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(q8_gemm_test tests/kernels/q8_gemm_test.cpp)
  target_link_libraries(q8_gemm_test PRIVATE prefill_q8 window_gemm kernels mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME q8_gemm_test COMMAND q8_gemm_test)
  set_tests_properties(q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BASALT_MODEL_QWEN4EXP)
  target_link_libraries(model_qwen4exp_prefill PUBLIC prefill_fp4)
endif()
