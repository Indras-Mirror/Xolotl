// include/xolotl/platform/export.hpp - marks a C entry point exported from a shared library.
#pragma once

#if defined(_MSC_VER)
#define XOLOTL_DLL_EXPORT __declspec(dllexport)
#else
#define XOLOTL_DLL_EXPORT
#endif
