// include/xolotl/platform/format_check.hpp - lets the compiler check the printf-style arguments of a logging function.
#pragma once

// Marks a function whose argument `fmt` (1-based) is a printf format and whose arguments start at `first`.
#if defined(_MSC_VER)
#define XOLOTL_PRINTF_FORMAT(fmt, first)
#else
#define XOLOTL_PRINTF_FORMAT(fmt, first) __attribute__((format(printf, fmt, first)))
#endif
