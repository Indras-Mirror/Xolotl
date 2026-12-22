# The `warnings` and `platform` targets in one file, read by the root project and by the standalone
# `tools/vision` configuration alike, so the platform source list and the warning flags are written once.
# Paths hang off this file's own directory, so either project can include it wherever it is configured.

get_filename_component(XOLOTL_CMAKE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# Link the MSVC C/C++ runtime statically so Windows executables start on a clean machine without a separate
# Visual C++ Redistributable install (matching static cudart and runtime-loaded cuBLAS).
if(MSVC AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Ninja matches /showIncludes byte for byte. With a UTF-8 console and a different system code page, CMake can
# decode cl's localized prefix in the latter and write a prefix Ninja never sees. Keep CMake's conversion for a
# legacy console: only take the raw prefix if it round-trips as UTF-8.
function(xolotl_ninja_includes)
  set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/xolotl-includes")
  file(WRITE "${probe}/probe.h" "\n")
  file(WRITE "${probe}/probe.c" "#include \"probe.h\"\n")
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /nologo /Zs /showIncludes probe.c
                  WORKING_DIRECTORY "${probe}" OUTPUT_VARIABLE includes RESULT_VARIABLE result ENCODING NONE)
  if(result EQUAL 0 AND includes MATCHES "(^|\n)([^\r\n]+: +)([^\r\n]*probe\\.h)")
    set(prefix "${CMAKE_MATCH_2}")
    file(WRITE "${probe}/prefix.txt" "${prefix}")
    file(STRINGS "${probe}/prefix.txt" utf8 ENCODING UTF-8)
    if(prefix STREQUAL utf8)
      set(CMAKE_CL_SHOWINCLUDES_PREFIX "${prefix}" PARENT_SCOPE)
    endif()
  elseif(result EQUAL 0)
    message(WARNING "xolotl_ninja_includes: cl /showIncludes did not report probe.h; keeping CMake's prefix")
  endif()
endfunction()
if(CMAKE_GENERATOR MATCHES "^Ninja" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
   AND CMAKE_CL_SHOWINCLUDES_PREFIX MATCHES "[^ -~]")
  xolotl_ninja_includes()
endif()

# Warnings live on an INTERFACE target the project's own C++ code links, NOT in add_compile_options: applied
# globally they would also hit the extracted ggml C and CUDA sources, whose warnings are not this project's to fix.
# The flags are guarded by COMPILE_LANGUAGE:CXX so nvcc never receives them as inputs, and by the compiler id:
# MSVC reads -Wall/-Wextra as /Wall and the invalid /Wextra, so it takes its own spellings. The sources are UTF-8,
# which MSVC only assumes when told (the Windows SDK's headers are not), hence /utf-8 for both languages.
add_library(warnings INTERFACE)
target_compile_options(warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>)
if(WERROR)
  target_compile_options(warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:SHELL:--Werror all-warnings>)
endif()

# The file, memory and process calls the engine makes, so the Win32 and POSIX spellings live in one place.
# Host-only: no CUDA runtime, which is why the header-only `artifact` target, the vision library, the bench and the
# standalone test programs can all link it.
add_library(platform STATIC
  ${XOLOTL_CMAKE_ROOT}/src/platform/file.cpp ${XOLOTL_CMAKE_ROOT}/src/platform/memory.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/memory_advise.cpp ${XOLOTL_CMAKE_ROOT}/src/platform/memory_available.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/direct_file.cpp ${XOLOTL_CMAKE_ROOT}/src/platform/process.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/mapped_file.cpp ${XOLOTL_CMAKE_ROOT}/src/platform/cpu.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/system.cpp ${XOLOTL_CMAKE_ROOT}/src/platform/dynlib.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/shared_memory.cpp
  ${XOLOTL_CMAKE_ROOT}/src/platform/vram_backing.cpp)
target_include_directories(platform PUBLIC ${XOLOTL_CMAKE_ROOT}/include)
# dlopen (DynLib) lives in libdl before glibc 2.34
target_link_libraries(platform PUBLIC warnings ${CMAKE_DL_LIBS})

if(WIN32)
  target_link_libraries(platform PUBLIC advapi32 dxgi)   # processor name and adapter memory budgets
endif()

# The .xolotl reader (host-only like `platform`): the engine's `core` and the vision programs, which open a section in
# place, link the one copy.
add_library(model_file STATIC ${XOLOTL_CMAKE_ROOT}/src/core/model_file.cpp)
target_include_directories(model_file PUBLIC ${XOLOTL_CMAKE_ROOT}/include)
target_link_libraries(model_file PUBLIC platform warnings)

# The executables a release ships go to <source>/bin for every generator. A plain RUNTIME_OUTPUT_DIRECTORY gets a
# per-configuration subdirectory (bin/Release) from the multi-config generators (Visual Studio, Ninja Multi-Config),
# and the engine finds data/ and its sibling programs relative to bin/; the generator expression stops that.
# XOLOTL_BIN_DIR redirects the shipped release binaries elsewhere (e.g. a CI/artifacts
# dir) without writing the source tree; it defaults to <source>/bin.
if(NOT DEFINED XOLOTL_BIN_DIR)
  set(XOLOTL_BIN_DIR "${XOLOTL_CMAKE_ROOT}/bin")
endif()
function(xolotl_ship_to_bin target)
  string(REGEX REPLACE "^xolotl" "xolotl-mistral" _ship_name ${target})
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${XOLOTL_BIN_DIR}>" OUTPUT_NAME ${_ship_name})
endfunction()
