# The models a build contains. Adding a model is one word in XOLOTL_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace xolotl::models::<arch>, with make_adapter()), gated by
# `if(XOLOTL_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# This tree carries mistral5, deepseek41, qwen4exp, museglimmer and qwen35moe (MiniCPM-o); the list stays whole because the flag table numbers its models by it.
# Every model upstream ships: the architecture ids, as `general.architecture` names them.
set(XOLOTL_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next mistral5 museglimmer)

# XOLOTL_MODELS defaults to "all", which follows XOLOTL_BUILTIN_MODELS, so a build folder picks up a model added later. The
# cache keeps the word, not the list: a list would stay in the folder and leave every newer model out. A folder that
# already holds a value keeps it.
set(XOLOTL_MODELS "mistral5;deepseek41;qwen4exp;museglimmer;qwen35moe" CACHE STRING
    "Models to build: all (the default), or a semicolon list from: ${XOLOTL_BUILTIN_MODELS}")
string(REPLACE ";" ", " _xolotl_valid "${XOLOTL_BUILTIN_MODELS}")
if(NOT XOLOTL_MODELS)
  message(FATAL_ERROR "XOLOTL_MODELS is empty: leave it out to build every model, or give a semicolon list from: "
                      "${_xolotl_valid} (quote the list, as in \"-DXOLOTL_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(XOLOTL_MODELS STREQUAL "all")
  set(XOLOTL_MODELS ${XOLOTL_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES XOLOTL_MODELS)
foreach(_m IN LISTS XOLOTL_MODELS)
  if(NOT _m IN_LIST XOLOTL_BUILTIN_MODELS)
    message(FATAL_ERROR "XOLOTL_MODELS names '${_m}', which is not a Xolotl model. Valid: all, ${_xolotl_valid}")
  endif()
endforeach()

foreach(_m IN LISTS XOLOTL_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST XOLOTL_MODELS)
    set(XOLOTL_MODEL_${_up} ON)
  else()
    set(XOLOTL_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "xolotl: models ${XOLOTL_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_xolotl_registrations "")
foreach(_m IN LISTS XOLOTL_MODELS)
  string(APPEND _xolotl_registrations "XOLOTL_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_xolotl_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _xolotl_known "${XOLOTL_BUILTIN_MODELS}")
string(REPLACE ";" "," _xolotl_built "${XOLOTL_MODELS}")
