# src/mistral5_hf/CMakeLists.txt - Xolotl's Mistral 5 engine (NemoChonk Nano-95B-A7B / Flash-422B-A24B).
#
# Derived from Strata's NemoChonk engine (Niko1221/Strata engine/src/nemochonk v0.2.35, MIT: LICENSE + NOTICE.md beside this
# file).  Layout: the engine sources here (nc_* = the base engine, ncx/ = the fast pack runtime), support/ = the few
# engine-tree files they use (S_K codecs, suffix drafter, safetensors_lite, three strata/ headers on a PRIVATE include path),
# the zstd decoder in third_party/zstd-dec and stb_image from third_party/stb.  NVIDIA CUDA only.
#
# Targets: xolotl-mistral-hf (HF safetensors / GGUF; CLI, --bench, --serve, OpenAI HTTP), xolotl-mistral-fast (.strata pack
# runtime: pool overlap, DMTP spec decode, vision), xolotl-mistral-hf-test, xolotl-mistral-fast-cpu-expert-test,
# xolotl-mistral-fast-vision-test.  Option XOLOTL_BUILD_MISTRAL_HF (top-level CMakeLists, ON for native CUDA builds).

set(_nc_src "${CMAKE_CURRENT_SOURCE_DIR}")
set(_nc_sup "${CMAKE_CURRENT_SOURCE_DIR}/support")
set(_nc_root "${PROJECT_SOURCE_DIR}")

if(NOT DEFINED NEMOCHONK_VERSION OR NEMOCHONK_VERSION STREQUAL "")
  set(NEMOCHONK_VERSION "0.1.85")   # upstream engine/CMakeLists project(strata VERSION 0.1.85), release v0.2.35
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
enable_language(C)   # mistral5_zstd (vendored zstd decoder) is plain C

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

# ---- mistral5_core: nc_* base engine (GDP, DSA, MoE, MTP) + the S_K codecs + suffix drafter ----
set(_nc_core_srcs
  ${_nc_src}/nc_cpu_mxfp4.cpp
  ${_nc_src}/nc_kernels.cu
  ${_nc_src}/nc_kquant_kernels.cu
  ${_nc_src}/nc_engine.cu
  ${_nc_src}/nc_exl3.cu
  ${_nc_src}/nc_abl.cu
  ${_nc_root}/src/kernels/cuda/exl3_gemv.cu   # strata::kernels::exl3 (EXL3 GPU decode kernels, the Glimmer / 1214 path)
  ${_nc_root}/src/dsv41/vendor/exl3_cpu.cpp   # strata::dsv41k::cpu (EXL3 CPU band kernels, AVX2 / AVX-512)
)
if(_nc_is_x86)
  # AVX2+FMA+F16C strictly isolated to runtime-dispatched x86 TUs (never compiled into the baseline TUs).
  list(APPEND _nc_core_srcs
    ${_nc_src}/nc_cpu_mxfp4_avx2.cpp
    ${_nc_src}/nc_sk_dispatch.cpp
    ${_nc_sup}/quant/sk_codecs_base.cpp
    ${_nc_sup}/quant/x86/sk_codecs_avx2.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_nc_sup}/quant/sk_codecs.cpp)
endif()

list(APPEND _nc_core_srcs ${_nc_sup}/spec/suffix_drafter.cpp)
add_library(mistral5_core STATIC ${_nc_core_srcs})
set_target_properties(mistral5_core PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(mistral5_core PUBLIC
  ${_nc_src}
  ${_nc_sup}/include
  ${_nc_root}                     # third_party/stb/stb_image.h (nc_mmproj.hpp)
  PRIVATE
  ${_nc_root}/include             # strata/kernels/exl3.hpp, strata/dsv41/exl3_cpu.hpp (EXL3 experts)
  ${_nc_sup}/quant
)
target_link_libraries(mistral5_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)
if(_nc_is_x86)
  target_compile_definitions(mistral5_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
  set_source_files_properties(${_nc_src}/nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_sup}/quant/sk_codecs_base.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_nc_sup}/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
endif()
target_compile_options(mistral5_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# ---- xolotl-mistral-hf-exl3-test: the EXL3 routed-expert lanes (GPU + CPU) on a real sidecar (EXCLUDE_FROM_ALL) ----
add_executable(xolotl-mistral-hf-exl3-test EXCLUDE_FROM_ALL ${_nc_src}/nc_exl3_test.cpp)
set_target_properties(xolotl-mistral-hf-exl3-test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_link_libraries(xolotl-mistral-hf-exl3-test PRIVATE mistral5_core)

# ---- xolotl-mistral-hf: upstream strata-nemochonk (HF safetensors or GGUF dir; CLI, --bench, --serve, OpenAI HTTP) ----
add_executable(xolotl-mistral-hf ${_nc_src}/nc_main.cpp)
set_target_properties(xolotl-mistral-hf PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_definitions(xolotl-mistral-hf PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_compile_options(xolotl-mistral-hf PRIVATE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
target_link_libraries(xolotl-mistral-hf PRIVATE mistral5_core)
if(WIN32)
  target_link_libraries(xolotl-mistral-hf PRIVATE ws2_32)
endif()

# ---- nc_unit_test: upstream's unit test binary (mostly GPU; the --peer-auto cases need no GPU) ----
add_executable(xolotl-mistral-hf-test ${_nc_src}/nc_unit_test.cpp)
set_target_properties(xolotl-mistral-hf-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(xolotl-mistral-hf-test PRIVATE mistral5_core)

# ---- ncx: .strata v3.1 pack runtime (fast engine: pool overlap, DMTP-5 spec decode, vision) ----
set(_ncx_zd "${_nc_root}/third_party/zstd-dec")
add_library(mistral5_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(mistral5_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(mistral5_zstd PRIVATE ZSTD_DISABLE_ASM=1)

add_executable(xolotl-mistral-fast
  ${_nc_src}/ncx/ncx_main.cu ${_nc_src}/ncx/ncx_peer.cu ${_nc_src}/ncx/ncx_kernels.cu
  ${_nc_src}/ncx/ncx_pack.cpp ${_nc_src}/ncx/ncx_vision.cu ${_nc_src}/ncx/ncx_vision_cpu.cpp
  ${_nc_src}/ncx/ncx_vision_img.cpp)
set_target_properties(xolotl-mistral-fast PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(xolotl-mistral-fast PRIVATE ${_nc_src}/ncx ${_nc_root}/third_party/stb)
target_link_libraries(xolotl-mistral-fast PRIVATE mistral5_core mistral5_zstd)
target_compile_options(xolotl-mistral-fast PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
target_compile_definitions(xolotl-mistral-fast PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")

# ---- mistral5_fast_vision: Pixtral vision encoder of the .strata Vision pack (GPU cuBLAS / CPU AVX2) ----
add_library(mistral5_fast_vision STATIC
  ${_nc_src}/ncx/ncx_vision.cu ${_nc_src}/ncx/ncx_vision_cpu.cpp ${_nc_src}/ncx/ncx_vision_img.cpp
  ${_nc_src}/ncx/ncx_kernels.cu ${_nc_src}/ncx/ncx_pack.cpp)
set_target_properties(mistral5_fast_vision PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(mistral5_fast_vision PUBLIC ${_nc_src}/ncx ${_nc_src} PRIVATE ${_nc_root}/third_party/stb)
target_link_libraries(mistral5_fast_vision PUBLIC CUDA::cudart CUDA::cublas Threads::Threads mistral5_zstd)
target_compile_options(mistral5_fast_vision PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)

add_executable(xolotl-mistral-fast-vision-test ${_nc_src}/ncx/ncx_vision_test.cpp)
set_target_properties(xolotl-mistral-fast-vision-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(xolotl-mistral-fast-vision-test PRIVATE mistral5_fast_vision)

# ---- mistral5_fast_cpuexp: CPU routed experts (compute VRAM-pool misses in place on the CPU from RAM slabs) ----
set(_ncx_cpuexp_srcs ${_nc_src}/ncx/ncx_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs
    ${_nc_src}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx2q.cpp
    ${_nc_src}/ncx/ncx_cpu_expert_avx512.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx512vnni.cpp)
endif()
add_library(mistral5_fast_cpuexp STATIC ${_ncx_cpuexp_srcs})
set_target_properties(mistral5_fast_cpuexp PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(mistral5_fast_cpuexp PUBLIC ${_nc_src}/ncx)
target_link_libraries(mistral5_fast_cpuexp PUBLIC Threads::Threads)
if(_nc_is_x86)
  target_compile_definitions(mistral5_fast_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
  target_compile_options(mistral5_fast_cpuexp PRIVATE -O3)
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx2q.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx512.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
else()
  target_compile_options(mistral5_fast_cpuexp PRIVATE -O3)
endif()
target_link_libraries(xolotl-mistral-fast PRIVATE mistral5_fast_cpuexp)

add_executable(xolotl-mistral-fast-cpu-expert-test
  ${_nc_src}/ncx/ncx_cpu_expert_test.cpp ${_nc_src}/ncx/ncx_kernels.cu ${_nc_src}/ncx/ncx_pack.cpp)
set_target_properties(xolotl-mistral-fast-cpu-expert-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(xolotl-mistral-fast-cpu-expert-test PRIVATE ${_nc_src}/ncx ${_nc_src})
target_link_libraries(xolotl-mistral-fast-cpu-expert-test PRIVATE mistral5_fast_cpuexp mistral5_zstd CUDA::cudart)
target_compile_options(xolotl-mistral-fast-cpu-expert-test PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>)
