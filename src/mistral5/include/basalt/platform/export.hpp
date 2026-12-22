// include/basalt/platform/export.hpp - marks a C entry point exported from a shared library.
#pragma once

#if defined(_MSC_VER)
#define BASALT_DLL_EXPORT __declspec(dllexport)
#else
#define BASALT_DLL_EXPORT
#endif
