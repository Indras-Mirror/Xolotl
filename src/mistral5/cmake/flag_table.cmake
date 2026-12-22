# data/flags.toml declares every flag once. tools/flags/gen.py writes the engine's rows and help text from it
# (include/basalt/model/flag_table.inc, src/program/cli/flag_help.inc) and they are committed, so the build needs no
# Python. An engine built from rows older than the table would disagree with the server, which reads the table itself:
# the rows carry the table's SHA-256 and a table they were not written from stops the configure.
set(_flag_table ${CMAKE_CURRENT_SOURCE_DIR}/data/flags.toml)
set(_flag_rows ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/model/flag_table.inc)
file(SHA256 ${_flag_table} _flag_table_sha)
file(STRINGS ${_flag_rows} _flag_rows_stamp REGEX "^// table sha256 " LIMIT_COUNT 1)
if(NOT _flag_rows_stamp STREQUAL "// table sha256 ${_flag_table_sha}")
  message(FATAL_ERROR "include/basalt/model/flag_table.inc was not written from this data/flags.toml: "
                      "run python3 tools/flags/gen.py and commit what it writes")
endif()
# a row's masks hold a bit per model in the order of BASALT_BUILTIN_MODELS: rows written for another list are stale too
string(REPLACE ";" "," _flag_models "${BASALT_BUILTIN_MODELS}")
string(SHA256 _flag_models_sha "${_flag_models}")
file(STRINGS ${_flag_rows} _flag_models_stamp REGEX "^// models sha256 " LIMIT_COUNT 1)
if(NOT _flag_models_stamp STREQUAL "// models sha256 ${_flag_models_sha}")
  message(FATAL_ERROR "include/basalt/model/flag_table.inc was written for another list of models than "
                      "cmake/models.cmake's: run python3 tools/flags/gen.py and commit what it writes")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_flag_table} ${_flag_rows})
