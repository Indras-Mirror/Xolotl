# The clang-fortify pass for .cu host compiles, read by the root project and the standalone tools/vision
# configuration alike. glibc's clang-fortify branch (bits/stdio2.h) uses __builtin___vfprintf_chk, which
# nvcc's front-end does not define: with a clang host at -O the .cu compiles fail. Drop fortify from the
# .cu host passes there.
#
# CMake 3.31 and later resolve CMAKE_CUDA_HOST_COMPILER_ID whatever the host is reached by — an explicit
# path, a name like `c++`, or the default with the variable unset — and the id decides. Below it, the
# project's minimum is 3.24, the path match stands in as a heuristic: it misses a host whose name hides
# the compiler, and matches a directory named *clang* that holds another one.
if(CMAKE_CUDA_HOST_COMPILER_ID)
  if(CMAKE_CUDA_HOST_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=-D_FORTIFY_SOURCE=0")
  endif()
elseif(CMAKE_CUDA_HOST_COMPILER MATCHES "clang")
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=-D_FORTIFY_SOURCE=0")
endif()
