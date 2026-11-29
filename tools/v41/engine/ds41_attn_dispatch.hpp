#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace ds41_attn {
inline int64_t min_rows() {
    static const int64_t value = []() -> int64_t {
        const char * env = std::getenv("STRATA_ATTN_FUSED_MIN_ROWS");
        if (!env) return 0;
        char * end;
        errno = 0;
        const auto n = std::strtoll(env, &end, 10);
        return errno != ERANGE && end != env && *end == '\0' && n > 0 ? n : 0;
    }();
    return value;
}

inline bool eligible(int64_t minimum, bool prefill, int64_t rows) {
    return minimum > 0 && prefill && rows >= minimum;
}

struct Stats {
    struct Bin { uint64_t fused = 0, cur = 0; };
    std::map<int64_t, Bin> rows;
    uint64_t fused = 0, cur = 0;

    static bool enabled() {
        static const bool on = [] {
            const char * env = std::getenv("STRATA_ATTN_STATS");
            return env && std::string(env) == "1";
        }();
        return on;
    }

    void print() const {
        std::string line = "ATTNSTATS {\"fused\":" + std::to_string(fused) +
            ",\"cur\":" + std::to_string(cur) + ",\"rows\":{";
        const char * comma = "";
        for (const auto & [n, bin] : rows) {
            line += std::string(comma) + "\"" + std::to_string(n) + "\":{\"fused\":" +
                    std::to_string(bin.fused) + ",\"cur\":" + std::to_string(bin.cur) + "}";
            comma = ",";
        }
        std::fprintf(stderr, "%s}}\n", line.c_str());
    }
};

struct StatsScope;
inline thread_local const StatsScope * stats_active = nullptr;

struct StatsScope {
    Stats * request;
    const std::vector<Stats *> * shared;
    const StatsScope * previous = stats_active;

    explicit StatsScope(Stats * single, const std::vector<Stats *> * batch = nullptr)
        : request(single), shared(batch) {
        if (Stats::enabled()) stats_active = this;
    }
    ~StatsScope() { stats_active = previous; }
    StatsScope(const StatsScope &) = delete;
    StatsScope & operator=(const StatsScope &) = delete;
};

inline void record(bool fused, int64_t rows) {
    auto add = [&](Stats & stats) {
        auto & bin = stats.rows[rows];
        ++(fused ? stats.fused : stats.cur);
        ++(fused ? bin.fused : bin.cur);
    };
    if (stats_active->request) add(*stats_active->request);
    if (stats_active->shared)
        for (auto * stats : *stats_active->shared) add(*stats);
}

struct RequestStats {
    Stats stats;
    bool deferred = false;
    ~RequestStats() { if (!deferred && Stats::enabled()) stats.print(); }
};
}
