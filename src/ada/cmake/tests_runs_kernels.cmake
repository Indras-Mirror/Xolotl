# cmake/tests_runs_kernels.cmake - tests (BUILD_TESTING): real-engine runs on a model pack, and the GPU kernel parity programs.
# Included from the top-level CMakeLists.txt at its place in the order.

find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DXOLOTL_STDIN_STOP_MODEL=<pack>, with python3)
if(XOLOTL_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                          ${XOLOTL_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# --gpu-plan's memory section reads only a pack's header, metadata and small sections: each pack is copied that far into a
# sparse file and planned under read_guard.c, which ends the process on a read of any other byte (real packs:
# -DXOLOTL_PLAN_SPARSE_MODELS="<pack>;<pack>", with python3; Linux, where LD_PRELOAD reaches the engine's reads)
if(XOLOTL_PLAN_SPARSE_MODELS AND Python3_Interpreter_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(read_guard SHARED tests/platform/read_guard.c)
  target_link_libraries(read_guard PRIVATE ${CMAKE_DL_LIBS})
  xolotl_gpu_test(NAME gpu_plan_sparse_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gpu_plan_sparse_test.py
                          $<TARGET_FILE:xolotl> $<TARGET_FILE:read_guard> ${XOLOTL_PLAN_SPARSE_MODELS})
  set_tests_properties(gpu_plan_sparse_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# a conversation's next turn after a sleep gives the tokens it gave before it, its state held by the driver's process
# checkpoint meanwhile (runs the real engine on a model pack: -DXOLOTL_SLEEP_WAKE_MODEL=<pack>, with python3; on a
# card that holds only a part of the experts, -DXOLOTL_SLEEP_WAKE_ARGS="--expert-cache;N;--adapt-swaps;0")
if(XOLOTL_SLEEP_WAKE_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME sleep_wake_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sleep_wake_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_SLEEP_WAKE_MODEL} ${XOLOTL_SLEEP_WAKE_ARGS})
  set_tests_properties(sleep_wake_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DXOLOTL_GRAMMAR_MODEL=<pack>, with python3)
if(XOLOTL_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_GRAMMAR_MODEL} ${XOLOTL_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DXOLOTL_GRAMMAR_MODEL, with python3; -DXOLOTL_GRAMMAR_BATCH_ARGS=<server args>)
if(XOLOTL_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_GRAMMAR_MODEL} ${XOLOTL_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DXOLOTL_BATCH_IDENTITY_MODEL=/path/to/model.xolotl and optional -DXOLOTL_BATCH_IDENTITY_ARGS=...)
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# Qwen4 or Flash-Next: a request's bias follows its own rows in solo and shared windows.
if(XOLOTL_SLOT_BIAS_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME slot_logit_bias_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/slot_logit_bias_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_SLOT_BIAS_MODEL} ${XOLOTL_SLOT_BIAS_ARGS})
  set_tests_properties(slot_logit_bias_test PROPERTIES TIMEOUT 600)
endif()

# where batch invariance ends for a model with experts in RAM: a short request alone, then beside a conversation whose cache
# grow evicts card copies (configure with -DXOLOTL_COPY_EVICTION_MODEL=/path/to/inkling2.xolotl and optional
# -DXOLOTL_COPY_EVICTION_ARGS=...)
if(XOLOTL_COPY_EVICTION_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME copy_eviction_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/copy_eviction_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_COPY_EVICTION_MODEL} -- ${XOLOTL_COPY_EVICTION_ARGS})
  set_tests_properties(copy_eviction_test PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a conversation restored into a slot that served another continues as it did in place (same model variable as above;
# its args may hold a layer split's --gpu and --gpu-mode)
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME conversation_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/conversation_restore_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(conversation_restore_test PROPERTIES TIMEOUT 600)
endif()

# images on a layer split: the in-engine encoder lends the main card's expert-cache slots and gives them back, and the
# picture's rows go through the split prompt path (two cards; a pack with --vision dynamic, e.g. Qwen4-35B-A3B)
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME split_vision_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/split_vision_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} -- ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(split_vision_test PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)
endif()

# a sampled window queues its head sampling after the host serves its rings: with the stream's queue nearly full, a
# launch before that blocked in the driver while the window waited for the host (#1806). The test's fill (FILL=1019) is
# tuned to the ~1021-entry queue measured on Windows; XOLOTL_WINDOW_FILL sets another driver's
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME window_fill_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/window_fill_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} -- ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(window_fill_test PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(XOLOTL_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  xolotl_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:xolotl> ${XOLOTL_BATCH_IDENTITY_MODEL} ${XOLOTL_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()

# the route tail skip against a plain CPU rule: which entries it drops over random windows, tables and ranks at each MoE
# model's geometry (GPU, synthetic, no model; --bench times the window kernel)
add_executable(route_tail_skip_parity tests/kernels/route_tail_skip_parity.cpp)
target_include_directories(route_tail_skip_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_tail_skip_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME route_tail_skip_parity COMMAND route_tail_skip_parity)
set_tests_properties(route_tail_skip_parity PROPERTIES SKIP_RETURN_CODE 77)
if(XOLOTL_BUILD_BENCH)
  add_executable(dense_window_bench tests/kernels/dense_window_bench.cpp)
  target_link_libraries(dense_window_bench PRIVATE kernels mmq ${_gpu_runtime_target})
endif()
# the router at every expert count, a multiple of 32 or not (GPU, synthetic, no model)
add_executable(router_geometry_test tests/kernels/router_geometry_test.cpp)
target_include_directories(router_geometry_test PRIVATE ${_gpu_include_directories})
target_link_libraries(router_geometry_test PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME router_geometry_test COMMAND router_geometry_test)
set_tests_properties(router_geometry_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(lora_parity tests/kernels/lora_parity.cpp)
target_link_libraries(lora_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME lora_parity COMMAND lora_parity)
set_tests_properties(lora_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)
set_tests_properties(dense_ops_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(nvfp4_planes_test tests/kernels/nvfp4_planes_test.cpp)
target_link_libraries(nvfp4_planes_test PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME nvfp4_planes_test COMMAND nvfp4_planes_test)
set_tests_properties(nvfp4_planes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gdn_seg_split_parity tests/kernels/gdn_seg_split_parity.cpp)
target_link_libraries(gdn_seg_split_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gdn_seg_split_parity COMMAND gdn_seg_split_parity)
set_tests_properties(gdn_seg_split_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(moe_ffn_parity tests/kernels/moe_ffn_parity.cpp)
target_link_libraries(moe_ffn_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME moe_ffn_parity COMMAND moe_ffn_parity)
add_executable(moe_mxfp8_tile_parity tests/kernels/moe_mxfp8_tile_parity.cpp)
target_link_libraries(moe_mxfp8_tile_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME moe_mxfp8_tile_parity COMMAND moe_mxfp8_tile_parity)
set_tests_properties(moe_mxfp8_tile_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(expert_plan_cards_test tests/kernels/expert_plan_cards_test.cpp)
target_link_libraries(expert_plan_cards_test PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME expert_plan_cards_test COMMAND expert_plan_cards_test)
set_tests_properties(expert_plan_cards_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(peer_tile_parity tests/kernels/peer_tile_parity.cpp)
target_link_libraries(peer_tile_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME peer_tile_parity COMMAND peer_tile_parity)
set_tests_properties(peer_tile_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(q8_wide_window_test tests/kernels/q8_wide_window_test.cpp)
target_link_libraries(q8_wide_window_test PRIVATE window_gemm kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q8_wide_window_test COMMAND q8_wide_window_test)
add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels core ${_gpu_runtime_target})
xolotl_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)
set_tests_properties(window_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# a second card planned as the main card gives its window products bit for bit (two GPUs; skipped without)
add_executable(window_gemm_two_gpu tests/kernels/window_gemm_two_gpu.cpp)
target_link_libraries(window_gemm_two_gpu PRIVATE window_gemm kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME window_gemm_two_gpu COMMAND window_gemm_two_gpu)
set_tests_properties(window_gemm_two_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
xolotl_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gqa_attn_parity
    tests/kernels/gqa_attn_parity.cpp
    tests/kernels/gqa_attn_parity_window.cpp)
target_link_libraries(gqa_attn_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gqa_attn_parity COMMAND gqa_attn_parity)
set_tests_properties(gqa_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a cache split in two places (K/V streaming): every attention kernel and the cache writes bitwise their one-buffer launches
add_executable(gqa_far_parity tests/kernels/gqa_far_parity.cpp)
target_link_libraries(gqa_far_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gqa_far_parity COMMAND gqa_far_parity)
set_tests_properties(gqa_far_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the block drafters' window attention at the DSpark geometry (--bench times the full layer's call at 4K..160K cells)
add_executable(gqa_window_parity tests/kernels/gqa_window_parity.cpp)
target_link_libraries(gqa_window_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gqa_window_parity COMMAND gqa_window_parity)
set_tests_properties(gqa_window_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_embed_manifest(iq_parity)
# the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
# and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
# BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
# explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.

# the model registry: models by shape, quants by tensor format (CPU)
add_executable(model_registry_test tests/program/model_registry_test.cpp)
target_link_libraries(model_registry_test PRIVATE models engine_session platform warnings)
xolotl_embed_manifest(model_registry_test)
xolotl_cpu_test(NAME model_registry_test COMMAND model_registry_test)
set_tests_properties(model_registry_test PROPERTIES TIMEOUT 60)

# writing a community run file under docs/community/runs: formatting cases, and a byte comparison with
# tools/check_benchmarks.py (python3)
add_executable(community_row_test tests/program/community_row_test.cpp)
target_link_libraries(community_row_test PRIVATE engine_session platform warnings)
target_include_directories(community_row_test PRIVATE ${CMAKE_BINARY_DIR}/generated)
xolotl_embed_manifest(community_row_test)
xolotl_cpu_test(NAME community_row_test COMMAND community_row_test)
set_tests_properties(community_row_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
  if(XOLOTL_MODEL_QWEN4EXP)
  xolotl_gpu_test(NAME generate_prompt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                          --engine $<TARGET_FILE:xolotl>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen3.8-FN-NVFP4.xolotl)
  set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  if(XOLOTL_MODEL_HY4FLASH)
  # a long prompt's last-row logits in one chunk and in chunks of one attention step each
  xolotl_gpu_test(NAME hy4flash_prompt_steps_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/hy4flash/prompt_steps_test.py
                          --engine $<TARGET_FILE:xolotl>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Hy4-flash-NVFP4.xolotl)
  set_tests_properties(hy4flash_prompt_steps_test PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)
  endif()
  xolotl_cpu_test(NAME community_row_fix_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/community_row_fix_test.py
                          $<TARGET_FILE:community_row_test> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(community_row_fix_test PROPERTIES TIMEOUT 60)
  # a name a program test imports from a sibling module exists: the model-gated tests import only at run time
  xolotl_cpu_test(NAME program_import_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/program_import_test.py)
  set_tests_properties(program_import_test PROPERTIES TIMEOUT 60)
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  xolotl_embed_manifest(protocol_test)
  xolotl_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
  # the two flag tests start the executable, which cannot start on the hosted Windows runner (no cuBLAS runtime DLL,
  # as for version_flag_test); the Linux run covers the flags for every platform
  if(NOT WIN32)
    # the flags are read through the rows of data/flags.toml: each kind of value, and the models a flag is for
    xolotl_cpu_test(NAME flag_table_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/flag_table_test.py
                            $<TARGET_FILE:flag_dump>)
    set_tests_properties(flag_table_test PROPERTIES TIMEOUT 60)
    # --gap-warnings: its value is consumed and checked while parsing, with no model and no GPU
    xolotl_cpu_test(NAME gap_warnings_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gap_warnings_flag_test.py
                            $<TARGET_FILE:xolotl>)
    set_tests_properties(gap_warnings_flag_test PROPERTIES TIMEOUT 60)
    # --trace-ring: the bare flag means 10 s, a bad value is refused while parsing, with no model and no GPU
    xolotl_cpu_test(NAME trace_ring_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/trace_ring_flag_test.py
                            $<TARGET_FILE:xolotl>)
    set_tests_properties(trace_ring_flag_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DXOLOTL_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(XOLOTL_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  xolotl_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${XOLOTL_TOKENIZER_DIR} ${XOLOTL_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  if(WIN32)
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                python)
  else()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                /usr/bin/python3
                                python3)
  endif()
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  xolotl_cpu_test(NAME iq_parity_fixtures
           COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                   --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  # exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
  set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
  xolotl_gpu_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  # the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
  xolotl_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # keep OpenBLAS single-threaded so concurrent CTest jobs do not oversubscribe CPU cores
  set_tests_properties(convert_tests PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1" TIMEOUT 300)
  # the v1 -> v2 file migration on a tiny file
  xolotl_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "xolotl tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
                 "they need python3 with numpy and gguf-py")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
# native_mmvq's MXFP8 and BF16 tensor-core rows and MMQ's MXFP8 products against exact host sums, the columns bitwise
# alone and batched (synthetic, GPU, no model; --bench adds decode GB/s and prompt TFLOPS)
add_executable(mmvq_mx_parity tests/kernels/mmvq_mx_parity.cu)
target_include_directories(mmvq_mx_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_mx_parity PRIVATE kernels mmq ${_gpu_runtime_target})
xolotl_gpu_test(NAME mmvq_mx_parity COMMAND mmvq_mx_parity)
set_tests_properties(mmvq_mx_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# native_mmvq wide exact MMA path (ncols > 8) for Q8_0, Q6_K, Q5_K, Q4_K: bitwise vs T single-column calls,
# position/width invariance, CUDA Graph capture, and L2-cold microbench (--bench)
add_executable(mmvq_wide_parity tests/kernels/mmvq_wide_parity.cpp)
target_include_directories(mmvq_wide_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_wide_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mmvq_wide_parity COMMAND mmvq_wide_parity)
# the draft head screen (q80_screen) against native_mmvq's one-column logits and their argmax, and against a CPU reference
# (synthetic at the real width, GPU, no model; --bench adds the microbench)
add_executable(q80_screen_parity tests/kernels/q80_screen_parity.cpp)
target_include_directories(q80_screen_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_screen_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q80_screen_parity COMMAND q80_screen_parity)
add_executable(q6k_vhead_parity tests/kernels/q6k_vhead_parity.cpp)
target_include_directories(q6k_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_vhead_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q6k_vhead_parity COMMAND q6k_vhead_parity 65536 5 2560)
xolotl_gpu_test(NAME q6k_vhead_5120_parity COMMAND q6k_vhead_parity 65536 5 5120)
if(XOLOTL_MODEL_QWEN4EXP)
# the decode GDN block against the per-stage verify kernels, bitwise (synthetic, GPU, no model; --bench)
add_executable(dec_gdn_parity
    tests/models/qwen4exp/kernels/dec_gdn_parity.cpp
    tests/models/qwen4exp/kernels/dec_gdn_parity_wide.cpp)
target_include_directories(dec_gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME dec_gdn_parity COMMAND dec_gdn_parity)
set_tests_properties(dec_gdn_parity PROPERTIES SKIP_RETURN_CODE 77)
# a GDN layer split by key-head group across two cards against the whole layer and a CPU reference (synthetic, GPU,
# no model; --bench)
add_executable(gdn_head_split_parity tests/models/qwen4exp/kernels/gdn_head_split_parity.cpp)
target_include_directories(gdn_head_split_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_head_split_parity PRIVATE model_qwen4exp_kernels artifact ${_gpu_runtime_target})
xolotl_gpu_test(NAME gdn_head_split_parity COMMAND gdn_head_split_parity)
set_tests_properties(gdn_head_split_parity PROPERTIES SKIP_RETURN_CODE 77)
# the peer table update by kernel and the counter zeroing against the span copy and memset they replace, bitwise
# (GPU, synthetic, no model; --bench times each behind a burst of expert copies on another stream)
add_executable(dm_table_put_parity tests/models/qwen4exp/kernels/dm_table_put_parity.cpp)
target_include_directories(dm_table_put_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dm_table_put_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME dm_table_put_parity COMMAND dm_table_put_parity)
set_tests_properties(dm_table_put_parity PROPERTIES SKIP_RETURN_CODE 77)
# the residency-biased router against native_router (lambda 0, bitwise) and a double-precision CPU rule (GPU, synthetic,
# no model; --bench times it beside the native router)
add_executable(route_prior_parity tests/models/qwen4exp/kernels/route_prior_parity.cpp)
target_include_directories(route_prior_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_prior_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME route_prior_parity COMMAND route_prior_parity)
set_tests_properties(route_prior_parity PROPERTIES SKIP_RETURN_CODE 77)
# the router that plans its rows itself against the router and resident_plan, bitwise (GPU, synthetic, no model)
add_executable(route_plan_parity tests/models/qwen4exp/kernels/route_plan_parity.cpp)
target_include_directories(route_plan_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_plan_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME route_plan_parity COMMAND route_plan_parity)
set_tests_properties(route_plan_parity PROPERTIES SKIP_RETURN_CODE 77)
# the overlapped windows kernels: the list copy of a stage snapshot against a CPU copy, and the flag raised behind a
# stream writes (GPU, synthetic, no model; --bench)
add_executable(pair_snapshot_parity tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp)
target_include_directories(pair_snapshot_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(pair_snapshot_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME pair_snapshot_parity COMMAND pair_snapshot_parity)
set_tests_properties(pair_snapshot_parity PROPERTIES SKIP_RETURN_CODE 77)
# dense_tc (DEC_DTC) against native_mmvq: its columns' T contract bitwise, its error vs the dp4a kernels
add_executable(dense_tc_parity tests/models/qwen4exp/kernels/dense_tc_parity.cpp)
target_include_directories(dense_tc_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_tc_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
xolotl_gpu_test(NAME dense_tc_parity COMMAND dense_tc_parity)
set_tests_properties(dense_tc_parity PROPERTIES SKIP_RETURN_CODE 77)
# the DEC_COMMIT launches against the commit graph's per-layer calls, bitwise (synthetic, GPU; --bench)
add_executable(dec_commit_parity
    tests/models/qwen4exp/kernels/dec_commit_parity.cpp
    tests/models/qwen4exp/kernels/dec_commit_parity_finisher.cpp)
target_include_directories(dec_commit_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_commit_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME dec_commit_parity COMMAND dec_commit_parity)
xolotl_gpu_test(NAME dec_commit_finisher COMMAND dec_commit_parity --finisher)
xolotl_gpu_test(NAME dec_commit_lazy COMMAND dec_commit_parity --lazy)
endif()
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)
if(XOLOTL_MODEL_QWEN4EXP)
# the prompt path's chunked DeltaNet recurrence against the token-serial kernel before it and a double-precision
# CPU reference, output and state (GPU, synthetic, no model; --bench adds timings)
add_executable(gdn_chunk_parity tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
target_link_libraries(gdn_chunk_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
target_include_directories(gdn_chunk_parity PRIVATE ${CMAKE_SOURCE_DIR}/include)
xolotl_gpu_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
# the hyper-connection reads and prompt-path products on matrices held only as 8-bit copies
# against the bf16 ones (GPU, synthetic, no model; --bench adds timings)
add_executable(hc8_parity tests/models/qwen4exp/kernels/hc8_parity.cpp)
target_include_directories(hc8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc8_parity PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME hc8_parity COMMAND hc8_parity)
# native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the separate launches (GPU, synthetic,
# no model; --bench adds timings of a window's calls in a graph)
add_executable(native_grouped_parity tests/models/qwen4exp/kernels/native_grouped_parity.cpp)
target_include_directories(native_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME native_grouped_parity COMMAND native_grouped_parity)
# dec_moe_glue (plan built inside, gate/up pair kernel, SwiGLU, down) bitwise vs native_expert_grouped, every covered pair
xolotl_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)
set_tests_properties(native_grouped_parity_glue PROPERTIES TIMEOUT 300)
# a layer whose gate and up rows differ in type: the decode kernels per half bitwise vs the uniform ones, the persistent
# kernel vs grouped, the CPU tier vs its row kernels, all against a double reference
add_executable(mixed_gu_parity tests/models/qwen4exp/kernels/mixed_gu_parity.cpp)
target_include_directories(mixed_gu_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mixed_gu_parity PRIVATE model_qwen4exp_kernels kernels_cpu ${_gpu_runtime_target})
xolotl_gpu_test(NAME mixed_gu_parity COMMAND mixed_gu_parity)
set_tests_properties(mixed_gu_parity PROPERTIES TIMEOUT 300)
add_executable(shared_expert_parity tests/models/qwen4exp/kernels/shared_expert_parity.cpp)
target_include_directories(shared_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(shared_expert_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

# the MoE half of a decode layer: the engine's launch sequence against the persistent experts kernel (GPU, synthetic)
if(XOLOTL_BUILD_BENCH)
  add_executable(pk_moe_bench tests/models/qwen4exp/kernels/pk_moe_bench.cpp)
  target_include_directories(pk_moe_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(pk_moe_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
endif()

add_executable(hc_fused_parity tests/models/qwen4exp/kernels/hc_fused_parity.cpp)
target_include_directories(hc_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME hc_fused_parity COMMAND hc_fused_parity 20 1 8 --check-only --stress 200)
set_tests_properties(hc_fused_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(hc_fp8_mix_parity tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp)
target_include_directories(hc_fp8_mix_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fp8_mix_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME hc_fp8_mix_parity COMMAND hc_fp8_mix_parity)
# the 2048-wide hc read (hc_fp8_mix.cu, its engine library) against a CPU reference, width invariance bitwise (GPU,
# synthetic, no model; --bench adds timings)
add_executable(hc_fp8_mix_ref_parity tests/models/qwen4exp/kernels/hc_fp8_mix_ref_parity.cu)
set_target_properties(hc_fp8_mix_ref_parity PROPERTIES CUDA_ARCHITECTURES ${XOLOTL_CUDA_ARCH_A})
target_include_directories(hc_fp8_mix_ref_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fp8_mix_ref_parity PRIVATE model_qwen4exp_hc_fp8_mix $<LINK_ONLY:kernels> ${_gpu_runtime_target})
xolotl_gpu_test(NAME hc_fp8_mix_ref_parity COMMAND hc_fp8_mix_ref_parity)
set_tests_properties(hc_fp8_mix_ref_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(mid_chain_parity tests/models/qwen4exp/kernels/mid_chain_parity.cpp
    tests/models/qwen4exp/kernels/mid_chain_parity_a3b_bench.cpp)
target_include_directories(mid_chain_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mid_chain_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mid_chain_parity COMMAND mid_chain_parity 20)
set_tests_properties(mid_chain_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
xolotl_gpu_test(NAME mid_chain_parity_a3b COMMAND mid_chain_parity --a3b-parity)
set_tests_properties(mid_chain_parity_a3b PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
# mid_chain with one SM held (mid_chain_parity --hold), built with a short wait bound: below it the launch waits for the
# release and is bitwise, past it the waits give up through the abort word instead of trapping
add_executable(mid_chain_hold tests/models/qwen4exp/kernels/mid_chain_parity.cpp
    tests/models/qwen4exp/kernels/mid_chain_parity_a3b_bench.cpp src/models/qwen4exp/kernels/mid_chain.cu)
target_include_directories(mid_chain_hold PRIVATE ${_gpu_include_directories})
target_compile_definitions(mid_chain_hold PRIVATE MKB_NS=200000000ull)
target_link_libraries(mid_chain_hold PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mid_chain_hold COMMAND mid_chain_hold 1 --hold 50)
xolotl_gpu_test(NAME mid_chain_hold_abort COMMAND mid_chain_hold 1 --hold 600)
set_tests_properties(mid_chain_hold mid_chain_hold_abort PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
add_executable(qsa_mid_parity tests/models/qwen4exp/kernels/qsa_mid_parity.cpp)
target_include_directories(qsa_mid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_mid_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_mid_parity COMMAND qsa_mid_parity)
set_tests_properties(qsa_mid_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(gr_parity tests/models/qwen4exp/kernels/gr_parity.cpp)
target_include_directories(gr_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gr_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gr_parity COMMAND gr_parity --selftest)

add_executable(gdn_parity tests/models/qwen4exp/kernels/gdn_parity.cpp)
target_include_directories(gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME gdn_parity COMMAND gdn_parity --selftest)

add_executable(s2_gemv_q8_parity tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp)
target_include_directories(s2_gemv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_gemv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
endif()

add_executable(sampler_parity
    tests/kernels/sampler_parity.cpp
    tests/kernels/sampler_parity_ref.cpp
    tests/kernels/sampler_parity_selftest_a.cpp
    tests/kernels/sampler_parity_selftest_b.cpp
    tests/kernels/sampler_parity_split.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
xolotl_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
xolotl_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# the wide sampler with a seed and draw index of its own for every row against the one-row call of each row, the same
# tokens (GPU, synthetic; --bench times N one-row calls against one batched call)
add_executable(sampler_rows_wide_parity tests/kernels/sampler_rows_wide_parity.cpp)
target_include_directories(sampler_rows_wide_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_rows_wide_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME sampler_rows_wide_parity COMMAND sampler_rows_wide_parity)
set_tests_properties(sampler_rows_wide_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)
if(XOLOTL_MODEL_QWEN4EXP)
# the decode QSA top-k and the greedy argmax on thread-block clusters vs the one-CTA kernels, bitwise,
# captured in a graph too (GPU, synthetic, no model; skips without cluster support); --bench: per-call times
add_executable(decode_cluster_parity tests/models/qwen4exp/kernels/decode_cluster_parity.cpp)
target_include_directories(decode_cluster_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(decode_cluster_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
# the two-pass QSA block scores vs the 3xTF32 prompt scorer (the same ids, scored-again blocks bitwise) and vs a
# CPU reference (GPU, synthetic, no model); --bench: per-call times
add_executable(qsa_two_pass_parity tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp)
target_include_directories(qsa_two_pass_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_two_pass_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_two_pass_parity COMMAND qsa_two_pass_parity --selftest)

add_executable(rope_parity tests/models/qwen4exp/kernels/rope_parity.cpp)
target_include_directories(rope_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(rope_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME rope_parity COMMAND rope_parity --selftest)
endif()

add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
# its host transcription of ggml's Q8_K reference rounds through nearest_int as ggml does: no FMA contraction (see
# ggml_quants in cpu_prefill_libs.cmake), which C++ applies by default whenever the flags carry FMA
target_compile_options(quantize_act_parity PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
xolotl_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

if(XOLOTL_MODEL_QWEN4EXP)
# the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
add_executable(route_window_parity tests/models/qwen4exp/kernels/route_window_parity.cpp)
target_include_directories(route_window_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_window_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME route_window_parity COMMAND route_window_parity)

add_executable(router_top10_parity tests/models/qwen4exp/kernels/router_top10_parity.cpp)
target_include_directories(router_top10_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(router_top10_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

add_executable(s_gemv_parity tests/models/qwen4exp/kernels/s_gemv_parity.cpp)
target_include_directories(s_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
endif()

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

# the device layernorm of a row, and the fused rms_norm_rows + q8_1, against the host loop and the two calls they
# replace (bitwise; a one-ULP layernorm difference is reported with its distance)
add_executable(row_norm_parity tests/kernels/row_norm_parity.cpp)
target_include_directories(row_norm_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(row_norm_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME row_norm_parity COMMAND row_norm_parity)

if(BUILD_TESTING)
  add_executable(doorbell_abort_test tests/kernels/doorbell_abort_test.cu)
  target_link_libraries(doorbell_abort_test PRIVATE kernels ${_gpu_runtime_target})
  xolotl_gpu_test(NAME doorbell_abort_test COMMAND doorbell_abort_test)
  set_tests_properties(doorbell_abort_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# The red-control of the compute-sanitizer tail check: it plants a one-byte over-read past a 17-byte allocation, so a
# sanitizer run that cannot see the over-read is caught before a green parity run is believed.  The plain run reads
# inside the allocation and must stay clean.  tools/run_sanitizer.sh runs both under `--padding 65536`.
add_executable(red_control tests/kernels/red_control.cu)
target_include_directories(red_control PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels)
# `warnings` carries the project's warning policy, which under -DWERROR=ON turns a CUDA warning into an error.
target_link_libraries(red_control PRIVATE warnings ${_gpu_runtime_target})
xolotl_gpu_test(NAME red_control COMMAND red_control)
set_tests_properties(red_control PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(bf16_gemv_parity tests/kernels/bf16_gemv_parity.cpp)
target_include_directories(bf16_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(bf16_gemv_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

if(XOLOTL_MODEL_QWEN4EXP)
add_executable(s_gemv_q8k_parity tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp)
target_include_directories(s_gemv_q8k_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_q8k_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

add_executable(qsa_parity
    tests/models/qwen4exp/kernels/qsa_parity.cpp
    tests/models/qwen4exp/kernels/qsa_parity_decode.cpp
    tests/models/qwen4exp/kernels/qsa_parity_select.cpp)
target_include_directories(qsa_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_parity COMMAND qsa_parity --selftest)

# the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
# kernel's reach, with tied and with equal scores (synthetic, no model)
add_executable(qsa_scores_parity tests/models/qwen4exp/kernels/qsa_scores_parity.cpp)
target_include_directories(qsa_scores_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_scores_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)
endif()
add_executable(dequant_f16_parity tests/kernels/dequant_f16_parity.cpp)
target_include_directories(dequant_f16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dequant_f16_parity PRIVATE kernels artifact ${_gpu_runtime_target})
if(XOLOTL_MODEL_QWEN4EXP)
add_executable(qsa_topk_parity tests/models/qwen4exp/kernels/qsa_topk_parity.cpp)
target_include_directories(qsa_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

# ---- the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
# `ngram.cpp` is host-only but lives in `kernels` because `ple.cu` shares its geometry constants, and
# splitting them across two libraries would only add a layer.
#
# The dense section (extracted to a file), the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
# artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
# INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
# re-learning.
add_executable(ple_parity
    tests/models/qwen4exp/kernels/ple_parity.cpp
    tests/models/qwen4exp/kernels/ple_parity_table.cpp)
target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
set(PLE_FIXTURE_DIR "" CACHE PATH "Directory containing the ple_in.bin and ple_out.bin parity fixtures")
if(PLE_FIXTURE_DIR)
  xolotl_gpu_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${PLE_FIXTURE_DIR}/ple_in.bin" --out "${PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
add_executable(kv_q8_parity tests/models/qwen4exp/kernels/kv_q8_parity.cpp)
target_include_directories(kv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q8_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_q8_parity COMMAND kv_q8_parity)

# Decode attention for a few queries vs qsa_decode_attn_batch + the gate, bitwise (GPU, synthetic, no model).
add_executable(qsa_dec_attn_parity tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp)
target_include_directories(qsa_dec_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_dec_attn_parity COMMAND qsa_dec_attn_parity 20)
add_executable(qsa_dec_fused_parity tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp)
target_include_directories(qsa_dec_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_dec_fused_parity COMMAND qsa_dec_fused_parity 20)
xolotl_gpu_test(NAME qsa_dec_fused_fp4_parity COMMAND qsa_dec_fused_parity 20 0 1)
xolotl_gpu_test(NAME qsa_dec_fused_fp4_split_parity COMMAND qsa_dec_fused_parity 20 1 1)
# the QSA selection front (pair projection + qsa_dec_idx_post) vs the per-projection launches, bitwise
add_executable(qsa_front_parity tests/models/qwen4exp/kernels/qsa_front_parity.cpp)
target_include_directories(qsa_front_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_front_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_front_parity COMMAND qsa_front_parity 20)
add_executable(qsa_seg_parity tests/models/qwen4exp/kernels/qsa_seg_parity.cpp)
target_include_directories(qsa_seg_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_seg_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_seg_parity COMMAND qsa_seg_parity 20)
add_executable(qsa_verify_attn_parity tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp)
target_include_directories(qsa_verify_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_verify_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME qsa_verify_attn_parity COMMAND qsa_verify_attn_parity 0)
# the device PLE gather against the host's (needs a pack: not in ctest)
add_executable(ple_dev_parity tests/models/qwen4exp/kernels/ple_dev_parity.cpp)
target_include_directories(ple_dev_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_dev_parity PRIVATE model_qwen4exp_kernels model_file ${_gpu_runtime_target})
add_executable(ple_dev_q4_parity tests/models/qwen4exp/kernels/ple_dev_q4_parity.cpp)
target_include_directories(ple_dev_q4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_dev_q4_parity PRIVATE model_qwen4exp_kernels core ${_gpu_runtime_target})
xolotl_gpu_test(NAME ple_dev_q4_1_parity COMMAND ple_dev_q4_parity q4_1)
xolotl_gpu_test(NAME ple_dev_q4_0_parity COMMAND ple_dev_q4_parity q4_0)
add_executable(ple_win_parity tests/models/qwen4exp/kernels/ple_win_parity.cpp)
target_include_directories(ple_win_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_win_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME ple_win_parity COMMAND ple_win_parity 20)
add_executable(ple_key_rows_parity tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp)
target_include_directories(ple_key_rows_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_key_rows_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME ple_key_rows_parity COMMAND ple_key_rows_parity 20)
add_executable(mmvf_multi_parity tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp)
target_include_directories(mmvf_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvf_multi_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mmvf_multi_parity COMMAND mmvf_multi_parity 20)
add_executable(q5k_head_parity tests/models/qwen4exp/kernels/q5k_head_parity.cpp)
target_include_directories(q5k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q5k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q5k_head_parity COMMAND q5k_head_parity 20000 5)
add_executable(q80_proxy_parity tests/models/qwen4exp/kernels/q80_proxy_parity.cpp)
target_include_directories(q80_proxy_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_proxy_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q80_proxy_parity COMMAND q80_proxy_parity 100000 200)
add_executable(head_topk_parity tests/models/qwen4exp/kernels/head_topk_parity.cpp)
target_include_directories(head_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(head_topk_parity PRIVATE model_qwen4exp_kernels kernels_tile ${_gpu_runtime_target})
xolotl_gpu_test(NAME head_topk_parity COMMAND head_topk_parity)
add_executable(i8p_head_parity tests/models/qwen4exp/kernels/i8p_head_parity.cpp)
target_include_directories(i8p_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(i8p_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME i8p_head_parity COMMAND i8p_head_parity 20096 2)
set_tests_properties(i8p_head_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(q80_vhead_parity tests/models/qwen4exp/kernels/q80_vhead_parity.cpp)
target_include_directories(q80_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_vhead_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q80_vhead_parity COMMAND q80_vhead_parity 20000 3)
add_executable(q6k_head_parity tests/models/qwen4exp/kernels/q6k_head_parity.cpp)
target_include_directories(q6k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME q6k_head_parity COMMAND q6k_head_parity 20000 5)

# KV streaming: streamed vs resident attention, bitwise (GPU, synthetic, no model).
add_executable(kv_stream_parity tests/models/qwen4exp/kernels/kv_stream_parity.cpp)
target_include_directories(kv_stream_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_stream_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_stream_parity COMMAND kv_stream_parity)

# the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
add_executable(kv_hybrid_parity tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp)
target_include_directories(kv_hybrid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_hybrid_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
# the dense stack's K8V5 cache: prepare writes, decode/prompt readers and the output un-rotation (GPU, synthetic).
add_executable(dense_kv_k8v5_parity tests/kernels/dense_kv_k8v5_parity.cpp)
target_include_directories(dense_kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_kv_k8v5_parity PRIVATE kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME dense_kv_k8v5_parity COMMAND dense_kv_k8v5_parity)
# the K8V5 KV (rotated Q8_0 K + rotated Q5_1 V) vs host references (GPU, synthetic, no model).
add_executable(kv_k8v5_parity tests/models/qwen4exp/kernels/kv_k8v5_parity.cpp)
target_include_directories(kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_k8v5_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_k8v5_parity COMMAND kv_k8v5_parity)
# Q4_0 block quantization used by K8V4 V versus a host reference (GPU, synthetic, no model).
add_executable(kv_q4_parity tests/models/qwen4exp/kernels/kv_q4_parity.cpp)
target_include_directories(kv_q4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_q4_parity COMMAND kv_q4_parity)
# NVFP4 KV (E2M1 + E4M3/16) in the Q4_0 slots: the append, prompt batch, staging and gather against the CPU
# block reference (GPU, synthetic, no model).
add_executable(kv_nvfp4_parity tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp)
target_include_directories(kv_nvfp4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_nvfp4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME kv_nvfp4_parity COMMAND kv_nvfp4_parity)
add_executable(cvec_parity tests/models/qwen4exp/kernels/cvec_parity.cpp)
target_include_directories(cvec_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(cvec_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME cvec_parity COMMAND cvec_parity)

# The per-hit and grouped expert kernels vs the reference ones, bitwise (GPU, synthetic, no model).
# `--bench` adds timings on engine-like shapes.
add_executable(s2_expert_grouped_parity tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp)
target_include_directories(s2_expert_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_expert_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)
# The MTP draft layer's shared-weight kernels give a row in a several-row pass its bits alone (GPU, synthetic).
add_executable(mtp_rows_parity tests/models/qwen4exp/kernels/mtp_rows_parity.cpp)
target_include_directories(mtp_rows_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mtp_rows_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
xolotl_gpu_test(NAME mtp_rows_parity COMMAND mtp_rows_parity)
set_tests_properties(mtp_rows_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
# Mistral 5 Nano's routed experts at decode, L2-cold: the time a layer and the outputs' hash (synthetic, GPU, no model)
add_executable(m5_expert_bench tests/kernels/m5_expert_bench.cu)
target_include_directories(m5_expert_bench PRIVATE ${_gpu_include_directories})
target_link_libraries(m5_expert_bench PRIVATE kernels ${_gpu_runtime_target})
# Mistral 5 Nano's dense MXFP8 GEMVs at decode, L2-cold: the time a call, GB/s and the outputs' hash (synthetic, GPU)
add_executable(m5_mx_bench tests/kernels/m5_mx_bench.cu)
target_include_directories(m5_mx_bench PRIVATE ${_gpu_include_directories})
target_link_libraries(m5_mx_bench PRIVATE kernels ${_gpu_runtime_target})
