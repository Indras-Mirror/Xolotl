# cmake/requirements.cmake - what a build needs, checked before anything compiles. Each check that fails stops the configure
# with one line: what is missing or too old, what was found, and where to get it.
#
#   xolotl_check_build_tools()     before project(): the generator and its build tool, and nvcc with its CUDA version
#   xolotl_check_host_compiler()   after project(): the C++ compiler
#
# The oldest CUDA a build takes is XOLOTL_CUDA_MIN below.

set(_xolotl_cuda_url "https://developer.nvidia.com/cuda-downloads")

# the arguments joined: one line of text
function(_xolotl_requirement_failed)
  string(JOIN "" _text ${ARGV})
  message(FATAL_ERROR "xolotl: ${_text}")
endfunction()

# XOLOTL_CUDA_MIN: major.minor of release.yml's CUDA_VERSION.
function(_xolotl_cuda_min)
  if(PEER_VOLTA)
    set(XOLOTL_CUDA_MIN "12.9" PARENT_SCOPE)
  else()
    set(XOLOTL_CUDA_MIN "13.0" PARENT_SCOPE)
  endif()
endfunction()

function(xolotl_check_build_tools)
  _xolotl_cuda_min()
  # The generator and the tool it runs. CMake's own errors for these come later and run over many lines.
  if(CMAKE_GENERATOR MATCHES "^Visual Studio ([0-9]+)")
    if(CMAKE_MATCH_1 LESS 17)
      _xolotl_requirement_failed("${CMAKE_GENERATOR} is too old: Xolotl builds with Visual Studio 2022 or newer and its "
                                 "\"Desktop development with C++\" workload (https://visualstudio.microsoft.com/downloads/)")
    endif()
  elseif(CMAKE_GENERATOR MATCHES "^Ninja")
    if(NOT CMAKE_MAKE_PROGRAM)
      find_program(XOLOTL_NINJA NAMES ninja ninja-build)
      if(NOT XOLOTL_NINJA)
        _xolotl_requirement_failed("the ${CMAKE_GENERATOR} generator needs ninja, which is not on PATH: install it "
                                   "(apt install ninja-build, dnf install ninja-build, or https://ninja-build.org)")
      endif()
    endif()
    if(CMAKE_HOST_WIN32 AND NOT DEFINED ENV{VCINSTALLDIR})
      _xolotl_requirement_failed("Ninja on Windows needs the Visual Studio environment, which this shell does not have: "
                                 "run `cmake --workflow --preset release` (it uses the Visual Studio generator), or "
                                 "configure from a Developer prompt for VS 2022 (vcvarsall.bat x64)")
    endif()
  elseif(NOT CMAKE_GENERATOR STREQUAL "Unix Makefiles")
    _xolotl_requirement_failed("the ${CMAKE_GENERATOR} generator is not supported: use Ninja (-G Ninja), or "
                               "`cmake --workflow --preset release`")
  endif()

  # nvcc: the one the configure will use. A Visual Studio generator takes it from the toolset's cuda= path (the release
  # preset sets it to CUDA_PATH) or from CUDA_PATH; the other generators from CMAKE_CUDA_COMPILER, CUDACXX, PATH,
  # CUDA_PATH or /usr/local/cuda, and the one found is the one CMake is given.
  if(CMAKE_GENERATOR MATCHES "^Visual Studio")
    if(CMAKE_GENERATOR_TOOLSET MATCHES "cuda=([^,]+)")
      set(_root "${CMAKE_MATCH_1}")
    elseif(DEFINED ENV{CUDA_PATH})
      set(_root "$ENV{CUDA_PATH}")
    else()
      _xolotl_requirement_failed("CUDA_PATH is not set, so there is no CUDA toolkit for Visual Studio: install CUDA "
                                 "${XOLOTL_CUDA_MIN} or newer (${_xolotl_cuda_url}) and open a new shell")
    endif()
    file(TO_CMAKE_PATH "${_root}" _root)
    set(_nvcc "${_root}/bin/nvcc.exe")
    if(NOT EXISTS "${_nvcc}")
      _xolotl_requirement_failed("no nvcc.exe in ${_root}/bin: install CUDA ${XOLOTL_CUDA_MIN} or newer "
                                 "(${_xolotl_cuda_url}) and point CUDA_PATH at it")
    endif()
    if(NOT IS_DIRECTORY "${_root}/extras/visual_studio_integration/MSBuildExtensions")
      _xolotl_requirement_failed("the CUDA toolkit in ${_root} has no Visual Studio integration "
                                 "(extras/visual_studio_integration): reinstall CUDA (${_xolotl_cuda_url}) with it selected")
    endif()
  else()
    if(CMAKE_CUDA_COMPILER)
      set(_nvcc "${CMAKE_CUDA_COMPILER}")
    elseif(DEFINED ENV{CUDACXX})
      set(_nvcc "$ENV{CUDACXX}")
    else()
      find_program(XOLOTL_NVCC nvcc HINTS ENV CUDA_PATH PATHS /usr/local/cuda PATH_SUFFIXES bin)
      if(NOT XOLOTL_NVCC)
        _xolotl_requirement_failed("nvcc (the CUDA compiler) is not on PATH, in CUDA_PATH or in /usr/local/cuda/bin: "
                                   "install CUDA ${XOLOTL_CUDA_MIN} or newer (${_xolotl_cuda_url}), or pass "
                                   "-DCMAKE_CUDA_COMPILER=/path/to/nvcc")
      endif()
      set(_nvcc "${XOLOTL_NVCC}")
      set(CMAKE_CUDA_COMPILER "${_nvcc}" CACHE FILEPATH "The CUDA compiler")
    endif()
  endif()
  execute_process(COMMAND "${_nvcc}" --version OUTPUT_VARIABLE _out ERROR_VARIABLE _out RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0 OR NOT _out MATCHES "release ([0-9]+\\.[0-9]+)")
    _xolotl_requirement_failed("${_nvcc} does not run (`nvcc --version` failed): reinstall CUDA ${XOLOTL_CUDA_MIN} or "
                               "newer (${_xolotl_cuda_url})")
  endif()
  if(CMAKE_MATCH_1 VERSION_LESS XOLOTL_CUDA_MIN)
    _xolotl_requirement_failed("${_nvcc} is CUDA ${CMAKE_MATCH_1}, and Xolotl needs CUDA ${XOLOTL_CUDA_MIN} or newer: "
                               "install it from ${_xolotl_cuda_url}")
  endif()
  message(STATUS "xolotl: nvcc ${_nvcc} (CUDA ${CMAKE_MATCH_1}, ${XOLOTL_CUDA_MIN} or newer needed)")
endfunction()

# The C++ compiler Xolotl is built and tested with: GCC 13+ on Linux, MSVC 19.44+ (VS 2022) on Windows. Clang is
# accepted as it is, untested.
function(xolotl_check_host_compiler)
  set(_id "${CMAKE_CXX_COMPILER_ID}")
  set(_ver "${CMAKE_CXX_COMPILER_VERSION}")
  if(_id STREQUAL "GNU")
    if(_ver VERSION_LESS 13)
      _xolotl_requirement_failed("${CMAKE_CXX_COMPILER} is GCC ${_ver}, and Xolotl needs GCC 13 or newer: install g++-13 "
                                 "and configure a new build folder with -DCMAKE_C_COMPILER=gcc-13 "
                                 "-DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13")
    endif()
  elseif(_id STREQUAL "MSVC")
    if(_ver VERSION_LESS 19.44)
      _xolotl_requirement_failed("${CMAKE_CXX_COMPILER} is MSVC ${_ver}, and Xolotl needs MSVC 19.44 or newer: update "
                                 "Visual Studio 2022 to 17.14 or later (https://visualstudio.microsoft.com/downloads/)")
    endif()
  elseif(NOT _id MATCHES "Clang")
    _xolotl_requirement_failed("${CMAKE_CXX_COMPILER} is ${_id} ${_ver}, which Xolotl does not build with: use GCC 13 "
                               "or newer on Linux, MSVC 19.44 or newer on Windows")
  endif()
endfunction()
