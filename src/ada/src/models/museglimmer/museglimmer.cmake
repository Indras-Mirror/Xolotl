# src/models/museglimmer/museglimmer.cmake - the Muse Glimmer model: its kernels, its library 
add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu
  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu)
target_include_directories(museglimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_kernels PUBLIC ${_gpu_runtime_target})
# EXL3 matrices: the main engine's kernels, one source for both
add_library(exl3_shared STATIC ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/cuda/exl3_gemv.cu)
target_include_directories(exl3_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(exl3_shared PUBLIC ${_gpu_runtime_target})
add_library(model_museglimmer STATIC src/models/museglimmer/exl3_mat.cpp src/models/museglimmer/adapter.cpp src/models/museglimmer/pack.cpp src/models/museglimmer/model.cpp
  src/models/museglimmer/native.cpp src/models/museglimmer/prompt.cpp src/models/museglimmer/session.cpp src/models/museglimmer/session_decode.cpp
  src/models/museglimmer/session_forward.cpp src/models/museglimmer/session_prompt.cpp src/models/museglimmer/session_state.cpp
  src/models/museglimmer/drafter.cpp src/models/museglimmer/drafter_load.cpp
  src/models/museglimmer/batch_draft.cpp)
target_include_directories(model_museglimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_museglimmer PUBLIC model tokenizer engine_session museglimmer_kernels exl3_shared session_core kernels window_gemm mmq prefill_fp4 cublas_library core
  ${_gpu_runtime_target})
include(src/models/museglimmer/vision/vision.cmake)
include(src/models/museglimmer/split.cmake)
