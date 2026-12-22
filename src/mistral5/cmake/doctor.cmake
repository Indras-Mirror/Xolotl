# cmake/doctor.cmake - `xolotl doctor` (src/program/cli/doctor*.cpp), the checks `xolotl serve` also runs first, and its
# tests. Included after the `xolotl` target is made.
target_sources(xolotl PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_run.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/config_check.cpp)
target_link_libraries(xolotl PRIVATE cublas_library)

if(BUILD_TESTING)
  # the judgements over a made-up machine: driver versions, card tables
  add_executable(doctor_test ${CMAKE_CURRENT_LIST_DIR}/../tests/program/doctor_test.cpp
                             ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp)
  target_include_directories(doctor_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli)
  target_link_libraries(doctor_test PRIVATE warnings)
  xolotl_cpu_test(NAME doctor_test COMMAND doctor_test)
  add_executable(platform_cublas_library_test ${CMAKE_CURRENT_LIST_DIR}/../tests/platform/cublas_library_test.cpp)
  target_link_libraries(platform_cublas_library_test PRIVATE cublas_library)
  xolotl_embed_manifest(platform_cublas_library_test)
  xolotl_cpu_test(NAME platform_cublas_library_test COMMAND platform_cublas_library_test)
  # The program itself on a path that names no file: it starts whatever the machine has (no cuBLAS, no driver), and its
  # Python half (the interpreter `xolotl serve` would use) names the path with its fix; the exit code is 1.
  xolotl_cpu_test(NAME doctor_missing_model_test COMMAND xolotl doctor --model ${CMAKE_BINARY_DIR}/no-such.xolotl)
  set_tests_properties(doctor_missing_model_test PROPERTIES WILL_FAIL ON)
  xolotl_cpu_test(NAME doctor_missing_model_line_test COMMAND xolotl doctor --model ${CMAKE_BINARY_DIR}/no-such.xolotl)
  set_tests_properties(doctor_missing_model_line_test PROPERTIES PASS_REGULAR_EXPRESSION
    "xolotl doctor: error: model: file not found: [^\n]*no-such\\.xolotl \\(--model\\): give the path of an existing \\.xolotl model file")

  # A source build finds the cuBLAS of the toolkit it was built with through its RUNPATH (cmake/cublas.cmake): the
  # program carries the folder, and doctor loads cuBLAS from it with LD_LIBRARY_PATH unset and the loader's cache off
  # (the dynamic loader run by hand with --inhibit-cache), so ld.so.conf cannot be what found it.
  if(XOLOTL_CUDA_RUNPATH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" _cuda_lib_re "${CUDAToolkit_LIBRARY_DIR}")
    xolotl_cpu_test(NAME runpath_readelf_test COMMAND ${CMAKE_READELF} -d $<TARGET_FILE:xolotl>)
    set_tests_properties(runpath_readelf_test PROPERTIES PASS_REGULAR_EXPRESSION "\\(RUNPATH\\)[^\n]*\\[${_cuda_lib_re}\\]")
    find_file(XOLOTL_LD_SO NAMES ld-linux-x86-64.so.2 ld-linux-aarch64.so.1 PATHS /lib64 /lib /usr/lib64 /usr/lib
              NO_DEFAULT_PATH NO_CACHE)
    xolotl_cpu_test(NAME runpath_cublas_test
                    COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH
                            ${XOLOTL_LD_SO} --inhibit-cache $<TARGET_FILE:xolotl> doctor)
    set_tests_properties(runpath_cublas_test PROPERTIES PASS_REGULAR_EXPRESSION
      "xolotl doctor: cuBLAS [0-9.]+ \\(${_cuda_lib_re}/libcublas\\.so\\.[0-9]+\\)")
  endif()
endif()
