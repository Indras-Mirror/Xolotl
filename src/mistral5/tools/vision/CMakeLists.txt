# tools/vision - basalt-vision, the image encoder for the multimodal path, on Basalt's own kernels (no ggml or
# llama.cpp).  Built with the root project, or on its own:
#
#   cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-vision --target basalt-vision
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_basalt_cuda_arch_default ON)
  endif()
  project(basalt_vision CXX CUDA)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/target_arch.cmake)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CUDA_STANDARD 20)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
  endif()
  if(WIN32)
    file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
    get_filename_component(_cuda_host "${_cuda_host}" NAME)
    string(TOLOWER "${_cuda_host}" _cuda_host)
    if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
    endif()
  endif()
  # the root project's clang-fortify pass for .cu host compiles, from the one file both configurations read
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/cuda_host_flags.cmake)
  option(BUILD_TESTING "Build the parity programs" OFF)
  option(PEER_ADA "Compile vision kernels for sm_89 (Ada) in addition to sm_120" OFF)
  # the root project's `warnings` and `platform` targets, read from the one file both configurations include
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/platform.cmake)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(VISION_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)

# host side: preprocessing, FFmpeg loaded at run time, projector file, CPU encoder
add_library(vision_core STATIC
  ${VISION_ROOT}/src/vision/preprocess.cpp
  ${VISION_ROOT}/src/vision/preprocess_avx2.cpp
  ${VISION_ROOT}/src/vision/ffmpeg_api.cpp
  ${VISION_ROOT}/src/vision/video.cpp
  ${VISION_ROOT}/src/vision/mrope_positions.cpp
  ${VISION_ROOT}/src/vision/mmproj.cpp
  ${VISION_ROOT}/src/vision/cpu_pool.cpp
  ${VISION_ROOT}/src/vision/encoder_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp)
target_include_directories(vision_core PUBLIC ${VISION_ROOT}/include PRIVATE ${VISION_ROOT}/src/vision)
if(BASALT_ARM64)
  # the NEON matrix product in place of the AVX2 and AVX-512 BF16 ones; preprocess uses its scalar path on Arm64
  basalt_drop_sources(vision_core "(gemm_cpu(_avx512)?|preprocess_avx2)\\.cpp$")
  target_sources(vision_core PRIVATE ${VISION_ROOT}/src/vision/gemm_cpu_neon.cpp)
endif()
if(NOT BASALT_ARM64)
  if(MSVC)
    # /arch: selects the baseline; the intrinsics used below are available to a function that uses them either way.
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the AVX2 bicubic resampler is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/preprocess_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the AVX-512 BF16 file is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    # the AVX2 bicubic resampler is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/preprocess_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    # the AVX-512 BF16 file is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mfma")
  endif()
endif()
target_link_libraries(vision_core PUBLIC model_file platform Threads::Threads)

# device side
add_library(vision_cuda STATIC
  ${VISION_ROOT}/src/vision/encoder_cuda.cu
  ${VISION_ROOT}/src/vision/encoder_region.cpp
  ${VISION_ROOT}/src/vision/vision_kernels.cu)
target_include_directories(vision_cuda PUBLIC ${VISION_ROOT}/include ${VISION_ROOT}/src/vision)
# the root project has made cublas_library already; on its own this configuration makes it here
if(NOT TARGET cublas_library)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/cublas.cmake)
endif()
target_link_libraries(vision_cuda PUBLIC vision_core CUDA::cudart_static cublas_library)
if(PEER_ADA)
  target_compile_options(vision_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_89,code=sm_89>)
endif()

add_executable(basalt-vision vision.cpp)
target_compile_definitions(basalt-vision PRIVATE BASALT_VISION_CUDA)
target_link_libraries(basalt-vision PRIVATE vision_cuda)
basalt_ship_to_bin(basalt-vision)
# The image and projector paths arrive on the command line, so this program needs the same manifest as the engine:
# UTF-8 as the process code page and long paths. Built here directly rather than through the root project's helper,
# because this project also configures on its own.
if(MSVC)
  target_sources(basalt-vision PRIVATE ${VISION_ROOT}/src/platform/basalt.exe.manifest)
endif()

if(BUILD_TESTING)
  add_executable(vision_cpu_parity ${VISION_ROOT}/tests/vision/cpu_parity.cpp)
  target_link_libraries(vision_cpu_parity PRIVATE vision_core)
  add_executable(vision_cuda_parity ${VISION_ROOT}/tests/vision/cuda_parity.cu)
  target_link_libraries(vision_cuda_parity PRIVATE vision_cuda)
  # the parity program is outside src/vision and needs the private kernel header
  target_include_directories(vision_cuda_parity PRIVATE ${VISION_ROOT}/src/vision)
  # Hy4-flash's tower on random weights (the position table against torch, CUDA against the CPU encoder)
  add_executable(hy4_encoder_parity ${VISION_ROOT}/tests/vision/hy4_encoder_parity.cpp)
  target_link_libraries(hy4_encoder_parity PRIVATE vision_cuda)
  target_include_directories(hy4_encoder_parity PRIVATE ${VISION_ROOT}/src/vision)
  # the class-token tower on random weights (patch rows, the position table, the rotation, CUDA against the CPU encoder)
  add_executable(cls_encoder_parity ${VISION_ROOT}/tests/vision/cls_encoder_parity.cpp)
  target_link_libraries(cls_encoder_parity PRIVATE vision_cuda)
  target_include_directories(cls_encoder_parity PRIVATE ${VISION_ROOT}/src/vision)
  # the pooled tower on random weights (patch rows, positions, norms and turns, pooling, CUDA against a host reference)
  add_executable(pool_encoder_parity ${VISION_ROOT}/tests/vision/pool_encoder_parity.cpp)
  target_link_libraries(pool_encoder_parity PRIVATE vision_cuda)
  target_include_directories(pool_encoder_parity PRIVATE ${VISION_ROOT}/src/vision)
endif()
