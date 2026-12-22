# cmake/cublas.cmake - `cublas_library`, the one way Basalt code reaches cuBLAS and cuBLASLt, read by the root project and
# by the standalone `tools/vision` configuration.
#
# Nothing links cuBLAS itself. The library defines the cuBLAS and cuBLASLt functions Basalt calls, each forwarding through
# a table that src/platform/cublas_library.cpp fills from the shared libraries the first time one is called (the system
# loader's search on Linux, the executable's folder and PATH on Windows). A program therefore starts on a machine without
# cuBLAS, `basalt doctor` can say so, and a call made without it stops the process with one line naming the fix.
# Needs CUDAToolkit (for the headers and the library folder) and the `platform` target.
#
# On Linux a program built here also carries the toolkit's library folder as its RUNPATH, which glibc's dlopen searches
# for the program that calls it: a source build finds the cuBLAS of the toolkit it was built with, ld.so.conf or not.
# The release archives are built with -DBASALT_CUDA_RUNPATH=OFF (a build machine's folder means nothing elsewhere), and
# there the loader's own search decides.
add_library(cublas_library STATIC ${BASALT_CMAKE_ROOT}/src/platform/cublas_library.cpp)
# PUBLIC: the code that calls cuBLAS reads its headers through this target
target_include_directories(cublas_library PUBLIC ${BASALT_CMAKE_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(cublas_library PUBLIC platform warnings)

option(BASALT_CUDA_RUNPATH "Linux: give each program the CUDA toolkit's library folder as its RUNPATH, so it finds cuBLAS there" ON)
if(BASALT_CUDA_RUNPATH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # INTERFACE: every program that links cublas_library holds the dlopen call, so the path goes on the program;
  # --enable-new-dtags makes it a RUNPATH (searched after LD_LIBRARY_PATH), not an RPATH
  target_link_options(cublas_library INTERFACE "LINKER:--enable-new-dtags,-rpath,${CUDAToolkit_LIBRARY_DIR}")
endif()
