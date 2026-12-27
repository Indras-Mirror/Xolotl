// include/xolotl/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip. The
// build sets XOLOTL_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef XOLOTL_CUDA_CC
#define XOLOTL_CUDA_CC 120
#endif

namespace xolotl::core {

inline constexpr int kCudaCC = XOLOTL_CUDA_CC;          ///< 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// Whether this build carries peer cubins for a card of compute capability major.minor.
inline constexpr bool cuda_cc_peer_compiled(int major, int minor) {
    if (cuda_cc_is_ours(major, minor)) return true;
#if defined(XOLOTL_PEER_VOLTA)
    if (major == 7 && minor == 0) return true;
#endif
#if defined(XOLOTL_PEER_ADA)
    if (major == 8 && minor == 9) return true;
#endif
#if defined(XOLOTL_PEER_AMPERE)
    if (major == 8 && (minor == 6 || minor == 0)) return true;
#endif
    return false;
}

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

/// For a card of the project's other Blackwell (12.1 under a 12.0 build, 12.0 under a 12.1 build): what the card is, what the
/// build is for and which release package runs the card, as the rest of "<card> is ...". Empty for any other card.
/// build_cc is kCudaCC; the tests pass both.
inline std::string cuda_cc_package_hint(int major, int minor, int build_cc) {
    const int cc = major * 10 + minor;
    if (build_cc == 120 && cc == 121)
        return "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); use the arm64 package "
               "(xolotl-vX.Y.Z-linux-arm64 or -windows-arm64)";
    if (build_cc == 121 && cc == 120)
        return "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); use the x64 package "
               "(xolotl-vX.Y.Z-linux-x64 or -windows-x64)";
    return {};
}

}  // namespace xolotl::core
