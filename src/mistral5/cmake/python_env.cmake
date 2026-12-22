# cmake/python_env.cmake - the server's Python environment as part of the build: the `python_env` target runs
# `uv sync --locked --inexact` in the source tree, which makes .venv/ there with the packages uv.lock pins (and a Python
# 3.12-3.14 when the machine has none). `xolotl serve` runs the server with that interpreter. --inexact leaves packages
# someone added to .venv in place.
#
# uv is the one on PATH, or -DXOLOTL_UV=/path/to/uv. A machine without it gets the pinned release below, downloaded at
# configure time into the build folder and checked against its SHA256.
#
# -DXOLOTL_PYTHON_ENV=OFF leaves the environment to the caller (the release archives, which ship none).

option(XOLOTL_PYTHON_ENV "Make the server's Python environment (.venv in the source tree) with uv as part of the build" ON)

set(_xolotl_uv_version 0.12.19)
# SHA256 of each release archive, from the release's own .sha256 files.
set(_xolotl_uv_x86_64-unknown-linux-gnu  23bf5552d220e0842b65c862097b2ebaeba0064b74eda5e565e77fd25969d8c8)
set(_xolotl_uv_aarch64-unknown-linux-gnu 0804e9b164c64b6914182d5920c08551958a095986f10a3731056df701126436)
set(_xolotl_uv_x86_64-pc-windows-msvc    6dbb02d79e419522f1c500f0adb1cddcff0cda7d59b0d66ea7f5e3b4a1b2f5f0)
set(_xolotl_uv_aarch64-pc-windows-msvc   115b54cb823bc48260670f5782001add6067ac8d98d18c8263a833704e287de9)

# XOLOTL_UV: the uv on PATH, else the pinned release fetched into <build>/uv.
function(_xolotl_find_uv)
  find_program(XOLOTL_UV uv DOC "uv, which makes the server's Python environment")
  if(XOLOTL_UV)
    return()
  endif()
  if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_cpu x86_64)
  elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
    set(_cpu aarch64)
  else()
    message(FATAL_ERROR "xolotl: uv is not on PATH and has no release for a ${CMAKE_HOST_SYSTEM_PROCESSOR} host: install "
                        "uv (https://docs.astral.sh/uv/getting-started/installation/), or pass -DXOLOTL_PYTHON_ENV=OFF")
  endif()
  if(CMAKE_HOST_WIN32)
    set(_triple ${_cpu}-pc-windows-msvc)
    set(_archive uv-${_triple}.zip)
    set(_exe uv.exe)
  else()
    set(_triple ${_cpu}-unknown-linux-gnu)
    set(_archive uv-${_triple}.tar.gz)
    set(_exe uv-${_triple}/uv)
  endif()
  set(_dir "${CMAKE_BINARY_DIR}/uv/${_xolotl_uv_version}")
  if(NOT EXISTS "${_dir}/${_exe}")
    set(_url "https://github.com/astral-sh/uv/releases/download/${_xolotl_uv_version}/${_archive}")
    message(STATUS "xolotl: uv is not on PATH; downloading uv ${_xolotl_uv_version} (${_triple})")
    file(DOWNLOAD "${_url}" "${_dir}/${_archive}" EXPECTED_HASH SHA256=${_xolotl_uv_${_triple}} STATUS _status)
    list(GET _status 0 _code)
    if(NOT _code EQUAL 0)
      list(GET _status 1 _why)
      file(REMOVE "${_dir}/${_archive}")
      message(FATAL_ERROR "xolotl: uv is not on PATH and ${_url} did not download (${_why}): install uv "
                          "(https://docs.astral.sh/uv/getting-started/installation/), or pass -DXOLOTL_UV=/path/to/uv")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${_dir}/${_archive}" DESTINATION "${_dir}")
    file(REMOVE "${_dir}/${_archive}")
  endif()
  set(XOLOTL_UV "${_dir}/${_exe}" CACHE FILEPATH "uv, which makes the server's Python environment" FORCE)
endfunction()

if(XOLOTL_PYTHON_ENV)
  _xolotl_find_uv()
  message(STATUS "xolotl: Python environment ${CMAKE_SOURCE_DIR}/.venv, made by ${XOLOTL_UV}")
  # The stamp lives inside .venv, so deleting the environment makes the next build sync it again; a change to the
  # project's dependencies does too.
  set(_stamp "${CMAKE_SOURCE_DIR}/.venv/.xolotl-synced")
  add_custom_command(OUTPUT "${_stamp}"
    COMMAND ${CMAKE_COMMAND} -E env --unset=UV_PROJECT_ENVIRONMENT --unset=VIRTUAL_ENV
            "${XOLOTL_UV}" sync --locked --inexact --project "${CMAKE_SOURCE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E touch "${_stamp}"
    DEPENDS "${CMAKE_SOURCE_DIR}/pyproject.toml" "${CMAKE_SOURCE_DIR}/uv.lock"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Syncing the server's Python environment (.venv) with uv.lock"
    VERBATIM)
  add_custom_target(python_env ALL DEPENDS "${_stamp}")
endif()
