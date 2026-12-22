// src/core/kv_reservoir.cpp - the driver as a reservoir's page source (kv_reservoir.hpp).
#include "xolotl/core/kv_reservoir.hpp"
#include "xolotl/core/vmm.hpp"

namespace xolotl::core {

PageSource vmm_page_source() {
    PageSource s;
    s.create = [](uint64_t bytes, bool* oom) { return vmm::create(bytes, oom); };
    s.release = [](unsigned long long h) { vmm::release(h); };
    return s;
}

}  // namespace xolotl::core
