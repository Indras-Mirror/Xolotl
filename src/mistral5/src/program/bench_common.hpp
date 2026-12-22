// src/program/bench_common.hpp - types, constants and small helpers the basalt-bench program's files share.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "basalt/platform/cpu.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/host_rates.hpp"
#include "basalt/program/engine_session.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"
#include "quality_suite.hpp"
#include "basalt_version.h"

#include <errno.h>
#include <optional>

#ifndef BASALT_BENCH_ENGINE
#define BASALT_BENCH_ENGINE ""
#endif
#ifndef BASALT_BENCH_FIXTURES
#define BASALT_BENCH_FIXTURES "data/bench"
#endif
#if __has_include("basalt_git.h")
#include "basalt_git.h"
#include "basalt/log.hpp"
#endif
#ifndef BASALT_BENCH_GIT
#define BASALT_BENCH_GIT "unknown"
#endif
#ifndef BASALT_BENCH_DIRTY
#define BASALT_BENCH_DIRTY 0
#endif
#ifndef BASALT_BENCH_BUILD_TYPE
#define BASALT_BENCH_BUILD_TYPE "unknown"
#endif
#ifndef BASALT_BENCH_CUDA
#define BASALT_BENCH_CUDA "unknown"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace basalt::program;

namespace bench_detail {

// Without --engine / --fixtures: the install's own (an unpacked release has them beside this program), else the build's.
inline std::string engine_default() { return default_engine(basalt::platform::module_path(), BASALT_BENCH_ENGINE); }
inline std::string fixtures_default() { return default_fixtures(basalt::platform::install_root(), BASALT_BENCH_FIXTURES); }

inline std::string fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s((size_t) std::max(n, 0), '\0');
    std::vsnprintf(s.data(), s.size() + 1, f, ap2);
    va_end(ap2);
    return s;
}

// ---------------------------------------------------------------------------------------------- fixtures

struct Fixture {
    const char* name;
    const char* file;
    long long max_new;
    double temperature;   // 0: greedy
    const char* grammar;  // nullptr: unconstrained; else compact ASCII JSON passed as grammar=...
};

// Compact JSON-object schema constraining conv.ids (B-tree vs LSM-tree) into a structured multi-field reply.
constexpr const char* kConvGrammar =
    R"({"kind":"json_schema","schema":{"type":"object","properties":{)"
    R"("topic":{"type":"string"},"summary":{"type":"string"},)"
    R"("comparison":{"type":"array","minItems":4,"items":{"type":"object","properties":{)"
    R"("dimension":{"type":"string"},"btree_behavior":{"type":"string"},)"
    R"("lsm_tree_behavior":{"type":"string"},)"
    R"("winner":{"type":"string","enum":["btree","lsm_tree","depends"]}},)"
    R"("required":["dimension","btree_behavior","lsm_tree_behavior","winner"],"additionalProperties":false}},)"
    R"("btree_worked_example":{"type":"string"},"lsm_tree_worked_example":{"type":"string"}},)"
    R"("required":["topic","summary","comparison","btree_worked_example","lsm_tree_worked_example"],)"
    R"("additionalProperties":false}})";

// Same content and order as the standard decode set; sampling keys as a server config sends them.
// "grammar" is opt-in (-t grammar) so default and --community runs stay comparable.
const Fixture kDecode[] = {
    {"conv", "conv.ids", 1200, 0.6, nullptr},
    {"struct", "struct.ids", 8192, 0.0, nullptr},
    {"prose", "prose.ids", 1200, 0.6, nullptr},
    {"grammar", "conv.ids", 2048, 0.0, kConvGrammar},
};
constexpr size_t kDecodeCount = std::size(kDecode);
constexpr long long kPrefillBase = 16384;   // the base body's depth in tokens
constexpr long long kCommunityPrefillShort = 16384, kCommunityPrefillLong = 65536;   // the community preset's depths
constexpr long long kPrefillBaseDecode = 32;

struct WinStats {
    bool present = false;
    long long windows = 0;
    double mean_t = 0, tokens_per_window = 0;
    std::array<double, 17> verify_ms{};   // median verify ms by window width T (0: none)
    std::array<double, 17> share{};       // share of the windows by T
    double mix = 0;                       // sum over T of share * median verify ms
};

struct GpuClock {
    std::string bus;
    int sm_mhz = -1, mem_mhz = -1;
};

struct Result {
    std::string name;   // conv, struct, prose, prefill
    int run = 0;
    long long depth = 0;   // prefill: requested depth in tokens
    Done d;
    int sm_mhz = -1, mem_mhz = -1;
    std::vector<GpuClock> gpu_clocks;
    WinStats win;
};

inline double tok_s(const Done& d) { return d.decode_ms > 0 ? (double) d.generated / (d.decode_ms / 1000.0) : 0.0; }
inline double prefill_engine_ts(const Done& d) {
    const long long n = d.prompt - d.reused;
    return d.prompt_ms > 0 && n > 0 ? (double) n / (d.prompt_ms / 1000.0) : 0.0;
}
inline double prefill_wall_ts(const Done& d) {
    const double w = d.first_token_s > 0 ? d.first_token_s : d.wall_s;
    return w > 0 ? (double) d.prompt / w : 0.0;
}
// windows the draft log did not show are estimated as tokens minus accepted drafts
inline double window_count(const Result& r) {
    return r.win.present ? (double) r.win.windows : (double) std::max<long long>(r.d.generated - r.d.accepted, 1);
}

struct KldGate {
    bool ran = false;
    std::string err;
    long long rows = 0, chunks = 0;
    double ppl = 0, ppl_err = 0, base_ppl = 0, ln_ratio = 0, kld_mean = 0, kld_median = 0, kld_p99 = 0, kld_max = 0;
    double top1_pct = 0, dlogp = 0, load_s = 0, run_s = 0, prompt_ms_chunk = 0, decode_ms_chunk = 0;
    int t = 3, n_chunks_asked = 0;
    std::string args;
};

struct Cleanup {
    std::string dir;
    bool on;
    ~Cleanup() {
        if (on) {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    }
};

}  // namespace bench_detail
using namespace bench_detail;
