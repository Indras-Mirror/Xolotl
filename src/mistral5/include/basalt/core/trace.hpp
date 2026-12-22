// include/basalt/core/trace.hpp - NVTX ranges and marks in the "basalt" domain for profiling tools.
// A Scope opens a range around a span of host code, mark drops a point event, and a Range is the NVTX push/pop
// alone (no ring event) for spans whose caller decides for itself what the flight recorder gets.  Everything is built only when
// BASALT_NVTX is on (CMake turns it off when the CUDA toolkit has no <nvtx3/nvToolsExt.h>); otherwise
// every call below compiles to nothing, except a Scope given an out_ms or a Scope/mark with the trace rings on,
// which still reads the clock.  Hot-path rules: no strings, allocation, locks, syscalls or formatting per call (the one-time
// domain creation and string/category registration happen inside a function-local static).  Never open a Scope
// inside a CUDA graph capture.
#pragma once

#include <chrono>
#include <cstdint>

#include "basalt/core/trace_ring.hpp"

#if defined(BASALT_NVTX) && BASALT_NVTX
#include <nvtx3/nvToolsExt.h>
#define BASALT_TRACE_NVTX 1
#else
#define BASALT_TRACE_NVTX 0
#endif

namespace basalt::core::trace {

using Clock = std::chrono::steady_clock;

/// steady_clock ns since its epoch, the form the ring events carry their times in
inline uint64_t ns_of(Clock::time_point tp) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
}

enum class Site : uint8_t { decode_window = 0, batch_window, prefill_chunk, emit, gap_over_bar,
                            gpu_wait, cpu_offload, launch, kGeneric,
                            kModel = 16,     // 16..31: a model's own sites
                            kReserved = 32,  // 32..47: reserved for extensions, unused here
                            kCount = 48 };

inline const char* site_name(Site s) {
    switch (s) {
        case Site::decode_window: return "decode_window";
        case Site::batch_window: return "batch_window";
        case Site::prefill_chunk: return "prefill_chunk";
        case Site::emit: return "emit";
        case Site::gap_over_bar: return "gap_over_bar";
        case Site::gpu_wait: return "gpu_wait";
        case Site::cpu_offload: return "cpu_offload";
        case Site::launch: return "launch";
        default: return "other";
    }
}

enum class Category : uint32_t { command = 1, kReserved = 16 };

#if BASALT_TRACE_NVTX
inline nvtxStringHandle_t* site_strings() {
    static nvtxStringHandle_t strings[(int) Site::kGeneric + 1] = {};
    return strings;
}

inline nvtxDomainHandle_t domain() {
    static nvtxDomainHandle_t d = [] {
        const nvtxDomainHandle_t h = nvtxDomainCreateA("basalt");
        for (int i = 0; i <= (int) Site::kGeneric; ++i) site_strings()[i] = nvtxDomainRegisterStringA(h, site_name((Site) i));
        nvtxDomainNameCategoryA(h, (uint32_t) Category::command, "command");
        return h;
    }();
    return d;
}

inline nvtxEventAttributes_t attrs(Site s, int64_t payload) {
    (void) domain();   // registers the site strings before the first handle is read
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = site_strings()[(int) s <= (int) Site::kGeneric ? (int) s : (int) Site::kGeneric];
    a.category = (uint32_t) Category::command;
    a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
    a.payload.llValue = payload;
    return a;
}
#endif

class Scope {
public:
    explicit Scope(Site s, double* out_ms = nullptr, int64_t payload = 0, int32_t slot = -1)
        : site(s), out_ms(out_ms), payload(payload), slot(slot), ring_(ring_on.load(std::memory_order_relaxed)) {
        if (out_ms != nullptr || ring_) t0 = Clock::now();
#if BASALT_TRACE_NVTX
        const nvtxEventAttributes_t a = attrs(s, payload);
        nvtxDomainRangePushEx(domain(), &a);
#endif
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
#if BASALT_TRACE_NVTX
        nvtxDomainRangePop(domain());
#endif
        if (out_ms == nullptr && !ring_) return;
        const Clock::time_point t1 = Clock::now();   // the one clock read, used for out_ms and the event alike
        if (out_ms != nullptr) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ring_) push_event(0, ns_of(t0), ns_of(t1), (uint8_t) site, payload, slot);
    }

private:
    Clock::time_point t0;
    Site site;
    double* out_ms;
    int64_t payload;
    int32_t slot;
    bool ring_;   // the ctor saw the rings on; a range opened before an enable pushes nothing (no unread t0)
};

/// an NVTX-only RAII range: pushes and pops the site's registered string in the basalt domain, touches no ring,
/// and compiles to nothing without BASALT_NVTX (window_clock's Timer uses it and pushes its own ring events)
class Range {
public:
    explicit Range(Site s) {
#if BASALT_TRACE_NVTX
        const nvtxEventAttributes_t a = attrs(s, 0);
        nvtxDomainRangePushEx(domain(), &a);
#else
        (void) s;
#endif
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    ~Range() {
#if BASALT_TRACE_NVTX
        nvtxDomainRangePop(domain());
#endif
    }
};

inline void mark(Site s, int64_t payload = 0, int32_t slot = -1) {
#if BASALT_TRACE_NVTX
    const nvtxEventAttributes_t a = attrs(s, payload);
    nvtxDomainMarkEx(domain(), &a);
#endif
    if (ring_on.load(std::memory_order_relaxed)) {
        const uint64_t t = now_ns();
        push_event(1, t, t, (uint8_t) s, payload, slot);
    }
}

}  // namespace basalt::core::trace
