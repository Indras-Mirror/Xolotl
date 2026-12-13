#pragma once
// Xolotl vendoring shim: TORCH_CHECK without libtorch (exllamav3 coop sources).  Throws std::runtime_error.
#include <sstream>
#include <stdexcept>
namespace exl3_coop_shim {
inline void cat(std::ostringstream&) {}
template <class T, class... R> inline void cat(std::ostringstream& o, const T& t, const R&... r) { o << t; cat(o, r...); }
}
#define TORCH_CHECK(cond, ...)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::ostringstream exl3_coop_o_;                                                       \
            exl3_coop_shim::cat(exl3_coop_o_, "exl3 coop check failed: " #cond " ", ##__VA_ARGS__); \
            throw std::runtime_error(exl3_coop_o_.str());                                          \
        }                                                                                          \
    } while (0)
