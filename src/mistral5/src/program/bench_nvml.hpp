// src/program/bench_nvml.hpp - the NVML reader and the host hardware figures basalt-bench records.
#pragma once

#include "bench_common.hpp"

namespace bench_detail {

// ---------------------------------------------------------------------------------------------- NVML (dlopen)

class Nvml {
public:
    struct Snap {
        std::string name;
        double power_limit_w = -1, power_max_w = -1;
        double power_enforced_w = -1;   // the limit the driver applies now (the management limit when it cannot say)
        double effective_power_limit_w() const { return power_limit_w > 0 ? power_limit_w : power_enforced_w; }
        double vram_gib = -1;
        int sm_mhz = -1, mem_mhz = -1;
        int pcie_gen = -1, pcie_width = -1;   // the link's maximum generation and its current width: the generation drops at idle, the width does not, and the
                                          // maximum width is the card's, not the slot's
    };

    bool open() {
        lib_ = basalt::platform::DynLib::open_nvml();
        if (!lib_) return false;
        init_ = lib_.sym<int (*)()>("nvmlInit_v2");
        shut_ = lib_.sym<int (*)()>("nvmlShutdown");
        drv_ = lib_.sym<int (*)(char*, unsigned)>("nvmlSystemGetDriverVersion");
        cuda_ = lib_.sym<int (*)(int*)>("nvmlSystemGetCudaDriverVersion");
        count_ = lib_.sym<int (*)(unsigned*)>("nvmlDeviceGetCount_v2");
        handle_ = lib_.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
        name_ = lib_.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetName");
        plim_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetPowerManagementLimit");
        pcon_ = lib_.sym<int (*)(void*, unsigned*, unsigned*)>("nvmlDeviceGetPowerManagementLimitConstraints");
        clk_ = lib_.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetClockInfo");
        enf_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetEnforcedPowerLimit");
        mem_ = lib_.sym<int (*)(void*, MemInfo*)>("nvmlDeviceGetMemoryInfo");
        bus_ = lib_.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
        maxgen_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
        maxwid_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
        if (!init_ || !count_ || !handle_ || init_() != 0) return false;
        unsigned n = 0;
        if (count_(&n) != 0) return false;
        for (unsigned i = 0; i < n; ++i) {
            void* d = nullptr;
            if (handle_(i, &d) == 0) dev_.push_back(d);
        }
        ok_ = true;
        return true;
    }
    ~Nvml() {
        if (ok_ && shut_) shut_();
    }
    bool ok() const { return ok_; }
    size_t count() const { return dev_.size(); }
    std::string driver() const {
        char b[96] = {0};
        if (ok_ && drv_ && drv_(b, sizeof b) == 0) return b;
        return "unknown";
    }
    std::string cuda_driver() const {
        int v = 0;
        if (ok_ && cuda_ && cuda_(&v) == 0) return fmt("%d.%d", v / 1000, (v % 1000) / 10);
        return "unknown";
    }
    Snap snap(size_t i) const { return i < dev_.size() ? snap_of(dev_[i]) : Snap{}; }
    /// The card at a PCI bus id (as the CUDA runtime prints it); false when NVML does not know it.
    bool snap_bus(const std::string& id, Snap& out) const {
        void* h = nullptr;
        if (!ok_ || !bus_ || bus_(id.c_str(), &h) != 0) return false;
        out = snap_of(h);
        return true;
    }

private:
    struct MemInfo {
        unsigned long long total, free, used;
    };
    Snap snap_of(void* h) const {
        Snap s;
        if (!ok_ || h == nullptr) return s;
        char nm[128] = {0};
        if (name_ && name_(h, nm, sizeof nm) == 0) s.name = nm;
        unsigned mw = 0, lo = 0, hi = 0;
        if (plim_ && plim_(h, &mw) == 0) s.power_limit_w = mw / 1000.0;
        if (pcon_ && pcon_(h, &lo, &hi) == 0) s.power_max_w = hi / 1000.0;
        s.power_enforced_w = s.power_limit_w;
        if (enf_ && enf_(h, &mw) == 0) s.power_enforced_w = mw / 1000.0;
        MemInfo mi{};
        if (mem_ && mem_(h, &mi) == 0) s.vram_gib = (double) mi.total / (double) (1ull << 30);
        unsigned c = 0;
        if (clk_ && clk_(h, 1, &c) == 0) s.sm_mhz = (int) c;    // NVML_CLOCK_SM
        if (clk_ && clk_(h, 2, &c) == 0) s.mem_mhz = (int) c;   // NVML_CLOCK_MEM
        if (maxgen_ && maxgen_(h, &c) == 0) s.pcie_gen = (int) c;
        if (maxwid_ && maxwid_(h, &c) == 0) s.pcie_width = (int) c;
        return s;
    }
    basalt::platform::DynLib lib_;
    bool ok_ = false;
    std::vector<void*> dev_;
    int (*enf_)(void*, unsigned*) = nullptr;
    int (*mem_)(void*, MemInfo*) = nullptr;
    int (*bus_)(const char*, void**) = nullptr;
    int (*maxgen_)(void*, unsigned*) = nullptr;
    int (*maxwid_)(void*, unsigned*) = nullptr;
    int (*init_)() = nullptr;
    int (*shut_)() = nullptr;
    int (*drv_)(char*, unsigned) = nullptr;
    int (*cuda_)(int*) = nullptr;
    int (*count_)(unsigned*) = nullptr;
    int (*handle_)(unsigned, void**) = nullptr;
    int (*name_)(void*, char*, unsigned) = nullptr;
    int (*plim_)(void*, unsigned*) = nullptr;
    int (*pcon_)(void*, unsigned*, unsigned*) = nullptr;
    int (*clk_)(void*, int, unsigned*) = nullptr;
};

// ---------------------------------------------------------------------------------------------- hardware

// The host figures a community row records, measured while no engine runs.
struct Hardware {
    std::string cpu;
    double ram_gbps = 0;
    std::vector<std::pair<std::string, double>> h2d;   // PCI bus id as the runtime spells it, GB/s
    std::vector<std::string> integrated;               // normalized PCI bus ids of integrated GPUs

    bool is_integrated(const std::string& bus_id) const {
        const std::string k = basalt::program::normalize_bus_id(bus_id);
        return !k.empty() && std::find(integrated.begin(), integrated.end(), k) != integrated.end();
    }
};

inline double h2d_of(const Hardware& h, const std::string& bus_id) {
    const std::string k = basalt::program::normalize_bus_id(bus_id);
    for (const auto& x : h.h2d)
        if (basalt::program::normalize_bus_id(x.first) == k) return x.second;
    return 0;
}

inline std::string pcie_text(const Nvml::Snap& s) { return s.pcie_gen > 0 && s.pcie_width > 0 ? fmt("%d.0 x%d", s.pcie_gen, s.pcie_width) : ""; }

inline std::string short_card(std::string n) {
    for (const char* v : {"NVIDIA ", "GeForce "})
        if (n.rfind(v, 0) == 0) n.erase(0, std::strlen(v));
    return n;
}

// "hardware" block: one line each for the CPU, the RAM and every GPU in `cards` (bus id, snapshot, h2d).
inline std::string hardware_text(const Hardware& h, const std::vector<std::pair<std::string, Nvml::Snap>>& cards) {
    std::string t = "hardware (measured before the engine starts)\n";
    t += "  CPU   " + (h.cpu.empty() ? std::string("unknown") : h.cpu) + "\n";
    t += h.ram_gbps > 0 ? fmt("  RAM   read %.1f GB/s\n", h.ram_gbps) : std::string("  RAM   read speed not measured\n");
    for (const auto& c : cards) {
        const double g = h2d_of(h, c.first);
        const std::string link = pcie_text(c.second);
        // an integrated GPU has no PCIe link, whatever NVML answers for one
        const bool integrated = c.second.vram_gib <= 0 || h.is_integrated(c.first);
        const std::string where = integrated ? std::string("integrated")
                                             : "PCIe " + (link.empty() ? std::string("unknown") : link);
        t += "  GPU   " + short_card(c.second.name) + "  " + where +
             (g > 0 ? fmt("  host-to-device %.1f GB/s", g) : std::string("  host-to-device not measured")) + "\n";
    }
    return t;
}

}  // namespace bench_detail
