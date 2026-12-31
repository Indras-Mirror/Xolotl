# cmake/core_libs.cmake - the planner, the GPU runtime (core), the shared kernels, the expert tiers and the engine tests beside them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(XOLOTL_MODEL_QWEN4EXP)
add_executable(xolotl-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(xolotl-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/kv_reservoir.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp src/core/shared_vram.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})
# Xolotl Direct (Linux, opt-in): the user side of kernel/xolotl-direct; its RM calls are bound to one driver version, whose headers it needs
if(XOLOTL_DIRECT)
  if(NOT EXISTS "${XOLOTL_DIRECT_NVSRC}/src/common/sdk/nvidia/inc/nvos.h" OR NOT EXISTS "${XOLOTL_DIRECT_NVSRC}/version.mk")
    message(FATAL_ERROR "XOLOTL_DIRECT needs -DXOLOTL_DIRECT_NVSRC=<open-gpu-kernel-modules checkout of your driver's version>; see docs/XOLOTL_DIRECT.md")
  endif()
  file(STRINGS "${XOLOTL_DIRECT_NVSRC}/version.mk" _xd_ver REGEX "^NVIDIA_VERSION = ")
  string(REGEX REPLACE "^NVIDIA_VERSION = " "" _xd_ver "${_xd_ver}")
  set(_xd_dir ${CMAKE_CURRENT_SOURCE_DIR}/../../kernel/xolotl-direct/lib)
  add_library(xolp2p STATIC ${_xd_dir}/xolp2p.cpp)
  target_include_directories(xolp2p PUBLIC ${_xd_dir} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} PRIVATE ${XOLOTL_DIRECT_NVSRC}/src/common/sdk/nvidia/inc)
  target_compile_definitions(xolp2p PRIVATE XOLP2P_NV_VERSION="${_xd_ver}")
  target_link_libraries(xolp2p PUBLIC CUDA::cuda_driver)
  target_link_libraries(core PRIVATE xolp2p)
  target_compile_definitions(core PRIVATE XOLOTL_DIRECT=1)
  # the self-tests, one step at a time: NVMe to VRAM, and card to card
  add_executable(xolotl-direct-selftest EXCLUDE_FROM_ALL ${_xd_dir}/selftest_main.cpp)
  add_executable(xolotl-card-selftest EXCLUDE_FROM_ALL ${_xd_dir}/cardtest_main.cpp)
  target_link_libraries(xolotl-direct-selftest PRIVATE xolp2p)
  target_link_libraries(xolotl-card-selftest PRIVATE xolp2p)
  message(STATUS "Xolotl Direct: ON (driver ${_xd_ver})")
endif()

add_executable(xolotl-device src/program/device_main.cpp)
target_link_libraries(xolotl-device PRIVATE core)
xolotl_ship_to_bin(xolotl-device)   # xolotl-bench measures host-to-device speed through it; an unpacked release needs it beside the bench

if(XOLOTL_MODEL_QWEN4EXP)
add_executable(xolotl-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(xolotl-load PRIVATE core kernels)
xolotl_embed_manifest(xolotl-load)
endif()

# Peer-tier compilation: the expert-window decode kernels, the peer prefill mmq/iota kernels and the
# small utility kernels that run on the peer card additionally compile for sm_89 (Ada) or sm_86/sm_80 (Ampere),
# so a non-Blackwell card can serve as the expert tier. Both options may be on at once. Must be set
# BEFORE the targets that compile these files are defined.
set(XOLOTL_PEER_ARCH_FLAGS "")
if(PEER_VOLTA)
  if(NOT XOLOTL_CUDA_CC EQUAL 89 OR CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    message(FATAL_ERROR "PEER_VOLTA requires an Ada main card and CUDA 12.9")
  endif()
  add_compile_definitions(XOLOTL_PEER_VOLTA=1)
  set_property(SOURCE src/core/device.cu src/core/region_copy.cu
    src/kernels/cuda/iq_kernels.cu src/kernels/cuda/expert_plan.cu
    src/kernels/cuda/exl3_kernels.cu src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu src/kernels/cuda/elementwise.cu
    APPEND PROPERTY COMPILE_OPTIONS "--generate-code=arch=compute_70,code=sm_70")
endif()
if(PEER_ADA)
  add_compile_definitions(XOLOTL_PEER_ADA=1)
  if(NOT XOLOTL_CUDA_CC EQUAL 89)
    list(APPEND XOLOTL_PEER_ARCH_FLAGS "--generate-code=arch=compute_89,code=sm_89")
  endif()
endif()
if(PEER_AMPERE)
  add_compile_definitions(XOLOTL_PEER_AMPERE=1)
  if(NOT XOLOTL_CUDA_CC EQUAL 86)
    list(APPEND XOLOTL_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")
  endif()
  list(APPEND XOLOTL_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")
endif()
if(XOLOTL_PEER_ARCH_FLAGS)
  set_property(SOURCE
    src/core/device.cu
    src/core/region_copy.cu
    src/prefill/mmq/quantize_swiglu.cu
    src/models/qwen4exp/kernels/dec_moe.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
    src/models/qwen4exp/kernels/dec_moe_vram.cu
    src/models/qwen4exp/kernels/pk_moe.cu
    src/prefill/moe_mmq.cu
    src/prefill/mmq/mmq_host.cu
    src/prefill/mmq/quantize.cu
    src/prefill/mmq/instances/mmq_q2_0.cu
    src/prefill/mmq/instances/mmq_iq1_s.cu
    src/prefill/mmq/instances/mmq_iq1_m.cu
    src/prefill/mmq/instances/mmq_iq2_xxs.cu
    src/prefill/mmq/instances/mmq_iq2_xs.cu
    src/prefill/mmq/instances/mmq_iq2_s.cu
    src/prefill/mmq/instances/mmq_iq3_xxs.cu
    src/prefill/mmq/instances/mmq_iq3_s.cu
    src/prefill/mmq/instances/mmq_iq4_nl.cu
    src/prefill/mmq/instances/mmq_mxfp4.cu
    src/prefill/mmq/instances/mmq_iq4_xs.cu
    src/prefill/mmq/instances/mmq_q8_0.cu
    src/prefill/mmq/instances/mmq_q5_0.cu
    src/prefill/mmq/instances/mmq_q5_1.cu
    src/prefill/mmq/instances/mmq_q2_k.cu
    src/prefill/mmq/instances/mmq_q3_k.cu
    src/prefill/mmq/instances/mmq_q4_k.cu
    src/prefill/mmq/instances/mmq_q5_k.cu
    src/prefill/mmq/instances/mmq_q6_k.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu   # NVFP4 experts on the peer (integer per-16-scale dot, no FP4 tensor cores)
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/expert_plan.cu
    src/models/mistral5/kernels/peer.cu   # a decode window's exchange with a second card, whose chain runs these
    src/kernels/cuda/exl3_kernels.cu
    src/kernels/cuda/moe_ffn.cu           # dense::ExpertHelper (qwen35moe / MiniCPM-o) peer EXL3 expert path
    src/kernels/cuda/moe_tile.cu
    src/kernels/cuda/router.cu
    src/kernels/cuda/row_norm.cu
    src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    src/models/deepseek41/prefill_ffn.cu   # swiglu_split_clamped: the activation of DeepSeek's peer prompt share
    src/models/hy4flash/kernels/ops.cu     # swiglu_split_clamped: the activation of Hy4-flash's peer prompt share
    APPEND PROPERTY COMPILE_OPTIONS ${XOLOTL_PEER_ARCH_FLAGS})
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/zha.cu
    src/kernels/cuda/ablation.cu src/kernels/ablation_file.cpp src/kernels/cuda/lora.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_mx.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/q6k_vhead.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/mx_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/exl3_kernels.cu
                        src/ngram/ple_reader.cpp)
# the dense stack's decode-window experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu src/kernels/cuda/head_topk.cu src/kernels/cuda/q8_mma.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# the session core: what every model's session answers the same way (a head row's requests)
add_library(session_core STATIC src/core/head_draws.cpp)
target_include_directories(session_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(session_core PUBLIC kernels core warnings ${_gpu_runtime_target})
if(XOLOTL_MODEL_QWEN4EXP)
# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
if(BUILD_TESTING)
  add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
  target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
  xolotl_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
  set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the block-union prompt attention's union and split-D tiles vs FP64 (GPU, synthetic); --dump --bench: the microbench
  add_executable(qsa_prompt_union_parity tests/models/qwen4exp/kernels/qsa_prompt_union_parity.cpp)
  target_include_directories(qsa_prompt_union_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_union_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME qsa_prompt_union_parity COMMAND qsa_prompt_union_parity)
  set_tests_properties(qsa_prompt_union_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
if(BUILD_TESTING)
  add_executable(qsa_topk_active_parity tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp)
  target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_topk_active_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
  set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
endif()
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/native_mmvq_wide_q80.cu
    src/kernels/cuda/native_mmvq_wide_kquant.cu
    src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/q6k_vhead.cu
    src/kernels/cuda/q80_screen.cu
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
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The peer serves its share of the LM head: with two cards the head is split by vocabulary
# (src/models/qwen4exp/decode/verify/head_split.cpp) whenever the peer bandwidth earns a share - in the
# expert-tier mechanism too, not only a layer split - so these kernels need the peer architecture as
# well.  APPEND, and after the block above: COMPILE_OPTIONS is a single property, and a second
# set_source_files_properties on the same source replaces whatever the first one set.
if(XOLOTL_PEER_ARCH_FLAGS)
  set_property(SOURCE
      src/models/qwen4exp/kernels/q5k_head.cu
      src/models/qwen4exp/kernels/q80_vhead.cu
      src/models/qwen4exp/kernels/cvec.cu
      src/kernels/cuda/ablation.cu src/kernels/cuda/lora.cu
      src/kernels/cuda/native_mmvq.cu
      src/kernels/cuda/native_mmvq_mx.cu
      src/kernels/cuda/native_mmvq_wide_q80.cu   # wide (ncols > 8) MMVQ windows the peer's head split dispatches to
      src/kernels/cuda/native_mmvq_wide_kquant.cu
      APPEND PROPERTY COMPILE_OPTIONS ${XOLOTL_PEER_ARCH_FLAGS})
endif()

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_source_complement.cpp src/core/expert_source_homes.cpp src/core/arena_expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/peer_experts_run.cpp src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp src/core/conversation_store_write.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp src/core/expert_tier_lookup.cpp src/core/expert_tier_plan.cpp
  src/core/expert_tier_ram.cpp src/core/drive_reads.cpp src/core/tier_reports.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})
if(XOLOTL_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BUILD_TESTING)
  add_executable(zha_test tests/kernels/zha_test.cpp)
  target_include_directories(zha_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(zha_test PRIVATE kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME zha_test COMMAND zha_test)
  set_tests_properties(zha_test PROPERTIES SKIP_RETURN_CODE 77)
  if(XOLOTL_MODEL_QWEN4EXP)
  add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
  target_link_libraries(file_expert_source_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(file_expert_source_test)
  xolotl_cpu_test(NAME file_expert_source_test COMMAND file_expert_source_test)
  set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  # the victim quota reserve: prompt-lend experts left unbacked stay promotion victims (GPU)
  add_executable(victim_quota_test tests/core/victim_quota_test.cpp)
  target_link_libraries(victim_quota_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(victim_quota_test)
  xolotl_gpu_test(NAME victim_quota_test COMMAND victim_quota_test)
  set_tests_properties(victim_quota_test PROPERTIES TIMEOUT 60)
  endif()

  add_executable(peer_reassign_test tests/core/peer_reassign_test.cpp)
  target_link_libraries(peer_reassign_test PRIVATE tiers)
  xolotl_embed_manifest(peer_reassign_test)
  xolotl_gpu_test(NAME peer_reassign_test COMMAND peer_reassign_test)
  set_tests_properties(peer_reassign_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  xolotl_embed_manifest(host_registration_test)
  xolotl_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(XOLOTL_MODEL_QWEN4EXP)
# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
if(BUILD_TESTING)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_include_directories(expert_profile_save_test PRIVATE src/models/qwen4exp/serve)
  target_link_libraries(expert_profile_save_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(expert_profile_save_test)
  xolotl_cpu_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
  set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
endif()
endif()
if(BUILD_TESTING)
  if(XOLOTL_MODEL_QWEN4EXP)
  # the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
  add_executable(layout_check_test tests/core/layout_check_test.cpp)
  target_link_libraries(layout_check_test PRIVATE model_qwen4exp_engine core)
  xolotl_cpu_test(NAME layout_check_test COMMAND layout_check_test)
  # the WDDM eviction backing of a device allocation given back to the commit (a no-op off Windows)
  add_executable(platform_vram_backing_test src/platform/vram_backing_test.cpp)
  target_link_libraries(platform_vram_backing_test PRIVATE core ${_gpu_runtime_target})
  xolotl_embed_manifest(platform_vram_backing_test)
  xolotl_gpu_test(NAME platform_vram_backing_test COMMAND platform_vram_backing_test)
  # the expert layout text: real models' layouts and the refusals
  add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
  target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
  xolotl_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
  set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
  endif()
  # core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/conversation_cache_slots_test.cpp
    tests/core/resident_pack_room_test.cpp)
  target_link_libraries(core_header_tests PRIVATE platform)
  xolotl_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  xolotl_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  xolotl_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  xolotl_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  if(XOLOTL_MODEL_QWEN4EXP)
  add_executable(conversation_validation_test tests/core/conversation_validation_test.cpp)
  target_link_libraries(conversation_validation_test PRIVATE model_qwen4exp_engine)
  xolotl_cpu_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test
    tests/core/conversation_store_test.cpp
    tests/core/conversation_store_write_cases.cpp
    tests/core/conversation_store_tier_cases.cpp)
  target_link_libraries(conversation_store_test PRIVATE model_qwen4exp_engine)
  xolotl_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  # The tier and write cases do real file I/O. CI: 23 s on ubuntu-24.04, 27 s on windows-11-arm, and over the
  # two minutes this used to allow on the windows-2022 runner, which is the slowest of the three at new small files.
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 600)
  # The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls. The Windows
  # linker has no equivalent, so that one program is not built here; the same source builds the ordinary snapshot
  # test above, which does port.
  if(NOT WIN32)
    add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
    target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
    target_link_options(conversation_transfer_test PRIVATE
      -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
      -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
    target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
    xolotl_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
    set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  endif()
  add_executable(conversation_snapshot_test tests/core/conversation_snapshot_test.cpp)
  target_link_libraries(conversation_snapshot_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt-time layer split's state moves (a layer range into a prompt session, back, into a checkpoint)
  add_executable(prompt_split_state_test tests/core/prompt_split_state_test.cpp)
  target_link_libraries(prompt_split_state_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME prompt_split_state_test COMMAND prompt_split_state_test)
  set_tests_properties(prompt_split_state_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the .xolotl reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(model_file_test)
  xolotl_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  # a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
  add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
  target_link_libraries(native_dense_ple_key_test PRIVATE model_qwen4exp_engine models)
  xolotl_embed_manifest(native_dense_ple_key_test)
  xolotl_gpu_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
  set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # per-layer admission on a sized cache starts each layer in its own range
  add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
  target_link_libraries(expert_cache_per_layer_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
  set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
  target_link_libraries(expert_cache_segmented_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
  set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the shared tail is clear when a grow returns: a refill on another stream is never wiped
  add_executable(expert_cache_shared_tail_test tests/core/expert_cache_shared_tail_test.cpp)
  target_link_libraries(expert_cache_shared_tail_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME expert_cache_shared_tail_test COMMAND expert_cache_shared_tail_test)
  set_tests_properties(expert_cache_shared_tail_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the window dispatch's exit hygiene: job_of reset on every return, and a plan branch without a residency table
  add_executable(expert_dispatch_test tests/core/expert_dispatch_test.cpp)
  target_link_libraries(expert_dispatch_test PRIVATE model_qwen4exp_engine)
  xolotl_cpu_test(NAME expert_dispatch_test COMMAND expert_dispatch_test)
  set_tests_properties(expert_dispatch_test PROPERTIES TIMEOUT 60)
  # seg_start_below: the boundary kv_fit's retry shrinks to, pinned against shrink and slots_after_shrink
  add_executable(expert_cache_seg_start_test tests/core/expert_cache_seg_start_test.cpp)
  target_link_libraries(expert_cache_seg_start_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME expert_cache_seg_start_test COMMAND expert_cache_seg_start_test)
  set_tests_properties(expert_cache_seg_start_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(file_expert_homes_test tests/core/file_expert_homes_test.cpp)
  target_link_libraries(file_expert_homes_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(file_expert_homes_test)
  xolotl_gpu_test(NAME file_expert_homes_test COMMAND file_expert_homes_test)
  set_tests_properties(file_expert_homes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(file_expert_repin_test tests/core/file_expert_repin_test.cpp)
  target_link_libraries(file_expert_repin_test PRIVATE model_qwen4exp_engine)
  xolotl_embed_manifest(file_expert_repin_test)
  xolotl_gpu_test(NAME file_expert_repin_test COMMAND file_expert_repin_test)
  set_tests_properties(file_expert_repin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(kv_arena_test tests/core/kv_arena_test.cpp)
  target_link_libraries(kv_arena_test PRIVATE model_qwen4exp_engine)
  xolotl_gpu_test(NAME kv_arena_test COMMAND kv_arena_test)
  set_tests_properties(kv_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
endif()
