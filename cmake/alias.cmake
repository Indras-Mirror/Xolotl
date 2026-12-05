# cmake/alias.cmake - the second name of a built program: `cmake -DTHAT=<exe> -DALIAS=<path> -P cmake/alias.cmake`.
# A symlink on Linux / macOS, a copy where the filesystem has no symlinks (exFAT / NTFS build trees) - the alias must
# never fail a build, and `strata` itself stays the one file that runs.  Used by the xolotl / xolotl-vision aliases.
file(REMOVE "${ALIAS}")
file(CREATE_LINK "${THAT}" "${ALIAS}" SYMBOLIC COPY_ON_ERROR RESULT _alias_err)
if(_alias_err)
  message(FATAL_ERROR "alias ${ALIAS}: ${_alias_err}")
endif()
