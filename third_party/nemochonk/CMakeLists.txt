# third_party/nemochonk/CMakeLists.txt - vendored Strata NemoChonk engine (Mistral 5 Nano 95B-A7B).
#
# Sources under engine/ are verbatim copies of upstream Niko1221/Strata engine/src/nemochonk and the handful of
# engine-tree headers/TUs it needs (see README.md; MIT, NOTICE.md + LICENSE beside this file).  Upstream's own
# CMakeLists (engine/src/nemochonk/CMakeLists.txt) also builds HIP/SYCL/Metal; only the NVIDIA CUDA lane is
# vendored here.  Target names follow Xolotl (xolotl-nemochonk = upstream strata-nemochonk, xolotl-ncx = upstream ncx).
#
# Gated from the top-level CMakeLists by option XOLOTL_BUILD_NEMOCHONK (default OFF).

set(_nc_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/engine")
set(_nc_src "${_nc_engine_root}/src/nemochonk")

if(NOT DEFINED NEMOCHONK_VERSION OR NEMOCHONK_VERSION STREQUAL "")
  set(NEMOCHONK_VERSION "0.1.85")   # upstream engine/CMakeLists project(strata VERSION 0.1.85), release v0.2.35
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
enable_language(C)   # ncx_zstd (vendored zstd decoder) is plain C

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

# ---- nemochonk_core: nc_* base engine (GDP, DSA, MoE, MTP) + the S_K codecs + suffix drafter ----
set(_nc_core_srcs
  ${_nc_src}/nc_cpu_mxfp4.cpp
  ${_nc_src}/nc_kernels.cu
  ${_nc_src}/nc_kquant_kernels.cu
  ${_nc_src}/nc_engine.cu
)
if(_nc_is_x86)
  # AVX2+FMA+F16C strictly isolated to runtime-dispatched x86 TUs (never compiled into the baseline TUs).
  list(APPEND _nc_core_srcs
    ${_nc_src}/nc_cpu_mxfp4_avx2.cpp
    ${_nc_src}/nc_sk_dispatch.cpp
    ${_nc_engine_root}/src/quant/sk_codecs_base.cpp
    ${_nc_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_nc_engine_root}/src/quant/sk_codecs.cpp)
endif()

list(APPEND _nc_core_srcs ${_nc_engine_root}/src/spec/suffix_drafter.cpp)
add_library(nemochonk_core STATIC ${_nc_core_srcs})
set_target_properties(nemochonk_core PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(nemochonk_core PUBLIC
  ${_nc_src}
  ${_nc_engine_root}/include
  ${_nc_engine_root}              # third_party/stb/stb_image.h (nc_mmproj.hpp)
  PRIVATE
  ${_nc_engine_root}/src/quant
)
target_link_libraries(nemochonk_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
  set_source_files_properties(${_nc_src}/nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_nc_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
endif()
target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# ---- xolotl-nemochonk: upstream strata-nemochonk (HF safetensors or GGUF dir; CLI, --bench, --serve, OpenAI HTTP) ----
add_executable(xolotl-nemochonk ${_nc_src}/nc_main.cpp)
set_target_properties(xolotl-nemochonk PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_definitions(xolotl-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_compile_options(xolotl-nemochonk PRIVATE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
target_link_libraries(xolotl-nemochonk PRIVATE nemochonk_core)
if(WIN32)
  target_link_libraries(xolotl-nemochonk PRIVATE ws2_32)
endif()

# ---- nc_unit_test: upstream's unit test binary (mostly GPU; the --peer-auto cases need no GPU) ----
add_executable(xolotl-nc-unit-test ${_nc_src}/nc_unit_test.cpp)
set_target_properties(xolotl-nc-unit-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(xolotl-nc-unit-test PRIVATE nemochonk_core)

# ---- ncx: .strata v3.1 pack runtime (fast engine: pool overlap, DMTP-5 spec decode, vision) ----
set(_ncx_zd "${_nc_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)

add_executable(xolotl-ncx
  ${_nc_src}/ncx/ncx_main.cu ${_nc_src}/ncx/ncx_peer.cu ${_nc_src}/ncx/ncx_kernels.cu
  ${_nc_src}/ncx/ncx_pack.cpp ${_nc_src}/ncx/ncx_vision.cu ${_nc_src}/ncx/ncx_vision_cpu.cpp
  ${_nc_src}/ncx/ncx_vision_img.cpp)
set_target_properties(xolotl-ncx PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(xolotl-ncx PRIVATE ${_nc_src}/ncx ${_nc_engine_root}/third_party/stb)
target_link_libraries(xolotl-ncx PRIVATE nemochonk_core ncx_zstd)
target_compile_options(xolotl-ncx PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)
target_compile_definitions(xolotl-ncx PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")

# ---- ncx_vision: Pixtral vision encoder of the .strata Vision pack (GPU cuBLAS / CPU AVX2) ----
add_library(ncx_vision STATIC
  ${_nc_src}/ncx/ncx_vision.cu ${_nc_src}/ncx/ncx_vision_cpu.cpp ${_nc_src}/ncx/ncx_vision_img.cpp
  ${_nc_src}/ncx/ncx_kernels.cu ${_nc_src}/ncx/ncx_pack.cpp)
set_target_properties(ncx_vision PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(ncx_vision PUBLIC ${_nc_src}/ncx ${_nc_src} PRIVATE ${_nc_engine_root}/third_party/stb)
target_link_libraries(ncx_vision PUBLIC CUDA::cudart CUDA::cublas Threads::Threads ncx_zstd)
target_compile_options(ncx_vision PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>)

add_executable(xolotl-ncx-vision-test ${_nc_src}/ncx/ncx_vision_test.cpp)
set_target_properties(xolotl-ncx-vision-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(xolotl-ncx-vision-test PRIVATE ncx_vision)

# ---- ncx_cpuexp: CPU routed experts (compute VRAM-pool misses in place on the CPU from RAM slabs) ----
set(_ncx_cpuexp_srcs ${_nc_src}/ncx/ncx_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs
    ${_nc_src}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx2q.cpp
    ${_nc_src}/ncx/ncx_cpu_expert_avx512.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx512vnni.cpp)
endif()
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
set_target_properties(ncx_cpuexp PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(ncx_cpuexp PUBLIC ${_nc_src}/ncx)
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
if(_nc_is_x86)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
  target_compile_options(ncx_cpuexp PRIVATE -O3)
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_src}/ncx/ncx_cpu_expert_avx2q.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx512.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
  set_source_files_properties(${_nc_src}/ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
else()
  target_compile_options(ncx_cpuexp PRIVATE -O3)
endif()
target_link_libraries(xolotl-ncx PRIVATE ncx_cpuexp)

add_executable(xolotl-ncx-cpu-expert-test
  ${_nc_src}/ncx/ncx_cpu_expert_test.cpp ${_nc_src}/ncx/ncx_kernels.cu ${_nc_src}/ncx/ncx_pack.cpp)
set_target_properties(xolotl-ncx-cpu-expert-test PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(xolotl-ncx-cpu-expert-test PRIVATE ${_nc_src}/ncx ${_nc_src})
target_link_libraries(xolotl-ncx-cpu-expert-test PRIVATE ncx_cpuexp ncx_zstd CUDA::cudart)
target_compile_options(xolotl-ncx-cpu-expert-test PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>)
