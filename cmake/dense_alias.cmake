# strata-dense = the old name of xolotl-dense: a symlink where the build dir allows one, a copy where it does not
# (exFAT / NTFS mounts).  Run from the binary's directory: cmake -P dense_alias.cmake
file(REMOVE strata-dense)
file(CREATE_LINK xolotl-dense strata-dense COPY_ON_ERROR SYMBOLIC)
