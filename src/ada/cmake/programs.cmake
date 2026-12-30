# cmake/programs.cmake - the programs: the engine (xolotl), its server and session libraries, the grammar and tokenizer, xolotl-bench and the image encoder sidecar.
# Included from the top-level CMakeLists.txt at its place in the order.

# `xolotl` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/batch_round.cpp
            src/program/serve/slot_window.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp src/program/serve/live_line.cpp
            src/program/serve/session_park.cpp
            src/program/serve/session_pool.cpp
            src/program/serve/session_request.cpp
            src/program/serve/session_request_read.cpp
            src/program/serve/session_swap.cpp
            src/program/serve/session_write.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

add_executable(xolotl src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
xolotl_ship_to_bin(xolotl)
# the executable links cuBLAS, whose runtime DLL the hosted Windows runner lacks (only the development files are installed),
# so it cannot start there; the Linux run covers the flag for every platform
if(BUILD_TESTING AND NOT WIN32)
  string(REPLACE "." "\\." _version_regex "${PROJECT_VERSION}")
  add_executable(flag_rules_test src/program/cli/flag_rules_test.cpp)
  target_include_directories(flag_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  xolotl_cpu_test(NAME flag_rules_test COMMAND flag_rules_test)
  # what an argument list parses to on a named model, so two builds of the parser can be compared
  add_executable(flag_dump tests/program/flag_dump.cpp src/program/cli/arguments.cpp)
  target_include_directories(flag_dump PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/cli)
  target_link_libraries(flag_dump PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
  add_executable(vram_reserve_test tests/models/vram_reserve_test.cpp)
  target_include_directories(vram_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  xolotl_cpu_test(NAME vram_reserve_test COMMAND vram_reserve_test ${CMAKE_CURRENT_SOURCE_DIR}/docs/configuration/index.md)
  xolotl_cpu_test(NAME version_flag_test COMMAND xolotl --version)
  set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}\r?\n$")
  # the server asks the binary for its flags; the list is one flag a line, with its own name among them
  xolotl_cpu_test(NAME list_flags_test COMMAND xolotl --list-flags)
  set_tests_properties(list_flags_test PROPERTIES PASS_REGULAR_EXPRESSION "(^|\n)--list-flags\r?\n")
  if(XOLOTL_MODELS STREQUAL "qwen4exp" AND _qwen4exp_cuobjdump)
    xolotl_cpu_test(NAME qwen4exp_kernel_stack COMMAND ${CMAKE_COMMAND}
      "-DCUOBJDUMP=${_qwen4exp_cuobjdump}" "-DBINARY=$<TARGET_FILE:xolotl>"
      "-DHEADER=${_qwen4exp_stack_header}" -P "${_qwen4exp_stack_script}")
  endif()
endif()
target_include_directories(xolotl PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(xolotl PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
xolotl_embed_manifest(xolotl)
include(${CMAKE_CURRENT_LIST_DIR}/doctor.cmake)   # `xolotl doctor` and its tests
# `xolotl serve` runs the Python server from the directory above bin/; the engine reads its expert profiles from data/profiles

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/xolotl_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, used by xolotl-bench
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform model_file kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
            src/program/grammar/schema.cpp src/program/grammar/schema_free_text.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
            src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_visit.cpp
            src/program/grammar/guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
if(BUILD_TESTING)
  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
                 src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_glm4.cpp
                 src/program/tokenizer/unicode_flags.cpp)
  if(XOLOTL_MODEL_DEEPSEEK41)
    target_sources(tokenizer_test PRIVATE src/models/deepseek41/tokenizer/pretok_joyai.cpp)
    target_compile_definitions(tokenizer_test PRIVATE XOLOTL_MODEL_DEEPSEEK41)
  endif()
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE warnings)
  xolotl_embed_manifest(tokenizer_test)
  if(XOLOTL_BUILD_BENCH)
    add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
    target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
    xolotl_embed_manifest(tokenizer_bench)
  endif()
  xolotl_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
  set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)
endif()
# xolotl-bench starts the engine, so it waits for it (add_dependencies below). Its sources are
# an object library, which does not wait: on a clean build they compile beside the engine's, not after its link.
add_library(xolotl_bench_objects OBJECT src/program/bench_main.cpp src/program/bench_options.cpp src/program/bench_report.cpp
            src/program/bench_sessions.cpp src/program/quality_suite.cpp)
add_executable(xolotl-bench)
target_link_libraries(xolotl-bench PRIVATE xolotl_bench_objects)
xolotl_ship_to_bin(xolotl-bench)
# the image encoder sidecar, bin/xolotl-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(XOLOTL_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
if(XOLOTL_MODEL_QWEN35 OR XOLOTL_MODEL_QWEN35MOE)
  target_link_libraries(dense PUBLIC vision_cuda)
endif()
if(BUILD_TESTING)
  # the host half of the vision library needs no GPU: the decode guard is checked here
  add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
  target_link_libraries(vision_preprocess_test PRIVATE vision_core)
  xolotl_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
  # the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
  add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
  target_include_directories(vision_resize_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
  xolotl_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
  # the CPU vision encoder GEMM (bf16 and fp32 weights): bit-exact 8-lane reference, edge shapes, and invariants
  add_executable(vision_gemm_cpu_test tests/vision/gemm_cpu_test.cpp)
  target_include_directories(vision_gemm_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_gemm_cpu_test PRIVATE vision_core warnings)
  xolotl_cpu_test(NAME vision_gemm_cpu_test COMMAND vision_gemm_cpu_test)
  if(XOLOTL_MODEL_HY4FLASH)
    xolotl_gpu_test(NAME hy4_encoder_parity COMMAND hy4_encoder_parity)
  endif()
  xolotl_gpu_test(NAME cls_encoder_parity COMMAND cls_encoder_parity)
  xolotl_gpu_test(NAME pool_encoder_parity COMMAND pool_encoder_parity)
  # FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
  add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
  target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
  xolotl_embed_manifest(ffmpeg_load_test)
  xolotl_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
  # video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
  # where this machine has FFmpeg
  add_executable(video_test tests/vision/video_test.cpp)
  target_link_libraries(video_test PRIVATE vision_core warnings)
  xolotl_embed_manifest(video_test)
  xolotl_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
  # a prompt's rotary positions with pictures and video groups against the reference's get_rope_index
  add_executable(mrope_positions_test tests/vision/mrope_positions_test.cpp)
  target_link_libraries(mrope_positions_test PRIVATE vision_core warnings)
  xolotl_cpu_test(NAME mrope_positions_test COMMAND mrope_positions_test)
  # the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
  find_path(XOLOTL_FFMPEG_HEADERS libavformat/avformat.h)
  if(XOLOTL_FFMPEG_HEADERS)
    add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
    target_include_directories(ffmpeg_abi_test PRIVATE include ${XOLOTL_FFMPEG_HEADERS})
    xolotl_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
    set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
add_dependencies(xolotl-bench xolotl xolotl-device)
add_dependencies(xolotl_bench_objects git_stamp)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_include_directories(xolotl_bench_objects PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(xolotl_bench_objects PUBLIC engine_session platform warnings ${CMAKE_DL_LIBS})
xolotl_embed_manifest(xolotl-bench)
target_compile_definitions(xolotl_bench_objects PRIVATE
  XOLOTL_BENCH_ENGINE="$<TARGET_FILE:xolotl>"
  XOLOTL_BENCH_DEVICE="$<TARGET_FILE:xolotl-device>"
  XOLOTL_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  XOLOTL_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  XOLOTL_BENCH_BUILD_TYPE="$<CONFIG>"
  XOLOTL_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")
