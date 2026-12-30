#include "gpu.hpp"

#include "xolotl/core/card_link.hpp"
#include "xolotl/kernels/wait_abort.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/multi_gpu.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/system.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/program/options.hpp"
#include "../generate/session_model.hpp"

#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>
#include <string>

namespace xolotl::program::cli {

std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter) {
    namespace bp = xolotl::program;
    bp::GpuSpec spec;
    bp::GpuMode mode = bp::GpuMode::One;
    std::string gerr;
    if (!bp::parse_gpu_spec(o.gpu, spec, gerr) || !bp::parse_gpu_mode(o.gpu_mode, mode, gerr)) {
        if (o.gpu_plan) {
            bp::GpuChoice bad;
            bad.error = gerr;
            std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
        } else {
            xolotl::log::error("xolotl", "%s", gerr.c_str());
        }
        return 2;
    }
    bool known = false;
    const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
    bp::GpuChoice choice = bp::choose_gpus(spec, mode, o.gpu_share, visible, known);
    if (choice.error.empty() && adapter != nullptr) choice.error = bp::check_gpu_modes(choice, o.model_name, adapter->gpu_modes(), visible);
#ifdef XOLOTL_PEER_VOLTA
    if (choice.error.empty() && adapter && mode == GpuMode::Peer && known) {
        for (size_t i = 1; i < choice.cards.size(); ++i)
            if (visible.at(choice.cards[i]).cc_major == 7 && std::string(adapter->arch()) != "deepseek41")
                choice.error = "Volta peer kernels are built for DeepSeek V4.1 only";
    }
#endif
    // the cards the load receives: with several (and for the dry run), each one's free memory before anything is loaded;
    // the shares as given
    auto take_cards = [&](bool read_free) -> bool {
        std::vector<int> cards = choice.cards;
        if (!o.live_senses.empty() && o.live_gpu >= 0) {   // the live conversation's card stands behind them, or is one of them
            const auto at = std::find(cards.begin(), cards.end(), o.live_gpu);
            const int place = (int) (at - cards.begin());
            if (at == cards.end()) cards.push_back(o.live_gpu);
            o.live_gpu = place;
        }
        bp::apply_gpus(visible, cards);
        int seen = 0;
        if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < (int) cards.size()) {
            (void) cudaGetLastError();
            choice.error = "gpu " + (o.gpu.empty() ? std::string("0") : o.gpu) + ": CUDA sees " + std::to_string(seen) + " of the " +
                           std::to_string(cards.size()) + " GPUs chosen";
            return false;
        }
        xolotl::model::GpuCards& gc = o.gpus;
        gc = {};
        gc.mode = choice.mode;
        gc.given = choice.shares;
        gc.diag_cut = o.diag_gpu_cut;
        gc.diag_same = o.diag_gpu_same;
        gc.main_first = adapter != nullptr && adapter->gpu_modes().split_main_first;
        for (size_t d = 0; d < choice.cards.size(); ++d) {
            const int i = choice.cards[d];
            xolotl::model::GpuCards::Card c;
            c.device = (int) d;
            c.info = (size_t) i < visible.size() ? visible[(size_t) i] : bp::GpuCard{};
            c.index = i;
            c.label = bp::gpu_label(visible, i);
            if (read_free) {   // with what the start replaces counted free (--plan-reclaim-mib), up to the card's memory
                const uint64_t free = xolotl::core::card_free_bytes((int) d), add = bp::reclaim_of(o.plan_reclaim, i);
                c.free = c.info.vram > free ? std::min(free + add, c.info.vram) : free + (c.info.vram ? 0 : add);
            }
            gc.cards.push_back(c);
            chosen_cards.push_back(c.info);
        }
        return true;
    };
    if (choice.error.empty() && !o.peer_reserves_mib.empty()) {
        const size_t peers = choice.cards.size() > 1 ? choice.cards.size() - 1 : 0;
        if (choice.mode != bp::GpuMode::Peer || peers == 0) {
            choice.error = "peer-reserve-mib: a per-peer list needs gpu-mode peer with two or more cards";
        } else if (o.peer_reserves_mib.size() != peers) {
            choice.error = "peer-reserve-mib: expected one value for every peer or one per peer (" +
                           std::to_string(peers) + (peers == 1 ? " peer" : " peers") + "), got " +
                           std::to_string(o.peer_reserves_mib.size());
        }
    }
    if (o.gpu_plan) {
        // the dry run of the start on the chosen cards: a context on each and its free memory, nothing allocated past them
        std::string memory;
        if (choice.error.empty() && adapter != nullptr && take_cards(true))
            memory = generate::memory_plan_json(o, *adapter);
        std::string lossy;
        for (const auto& f : o.lossy) lossy += (lossy.empty() ? "" : ",") + f.flag;
        std::printf("%s\n", bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context,
                                             o.model_name, lossy, o.community_kv,
                                             adapter != nullptr ? model::kv_formats_json(adapter->kv_formats()) : std::string(),
                                             memory).c_str());
        return choice.error.empty() ? 0 : 2;
    }
    if (!choice.error.empty()) { xolotl::log::error("xolotl", "%s", choice.error.c_str()); return 2; }
    for (const std::string& s : choice.notes) xolotl::log::info("xolotl", "%s", s.c_str());
    if (!choice.warning.empty()) xolotl::log::warn("xolotl", "%s", choice.warning.c_str());
    // (one card: no context made here)
    if (!take_cards(choice.cards.size() > 1)) { xolotl::log::error("xolotl", "%s", choice.error.c_str()); return 2; }
    xolotl::model::GpuCards& gc = o.gpus;
    int drv = 0, rt = 0;
    (void) cudaDriverGetVersion(&drv);
    (void) cudaRuntimeGetVersion(&rt);
    xolotl::log::info("xolotl", "system: %s, CUDA driver %d.%d / runtime %d.%d",
                      xolotl::platform::host_os_name().c_str(),
                      drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
    xolotl::log::info("xolotl", "%s", xolotl::model::gpu_start_line(gc).c_str());
    // An integrated GPU takes its memory from the system's: what the driver reports for it, beside the RAM the host has
    // and the reserve the planner keeps clear of that report.
    for (size_t d = 0; d < gc.cards.size(); ++d) {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int) d) != cudaSuccess || integrated == 0) {
            (void) cudaGetLastError();
            continue;
        }
        int prev = 0;
        (void) cudaGetDevice(&prev);
        size_t free_b = 0, total_b = 0;
        const bool read = cudaSetDevice((int) d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const std::string why = read ? "" : cudaGetErrorString(cudaGetLastError());
        (void) cudaSetDevice(prev);
        if (!read) {
            xolotl::log::warn("xolotl", "gpu %zu is an integrated GPU and its memory is not readable: %s", d,
                              why.c_str());
            continue;
        }
        xolotl::log::info("xolotl", "gpu %zu is integrated: cudaMemGetInfo %llu MiB free of %llu MiB; host RAM %llu MiB available "
                                    "of %llu MiB; --vram-reserve-mib %s",
                          d, (unsigned long long) (free_b >> 20), (unsigned long long) (total_b >> 20),
                          (unsigned long long) (xolotl::platform::available_memory() >> 20),
                          (unsigned long long) (xolotl::platform::total_physical_memory() >> 20),
                          o.vram_reserve_given ? std::to_string(o.vram_reserve_mib).c_str() : "unset (the model's default)");
    }
    // a split hands a window's activations from one card to the next and a peer reads its experts device to device: both
    // want peer access, which every pair opts into once per process
    if (gc.cards.size() > 1) {
        int tried = 0;
        const int pairs = xolotl::core::enable_peer_access((int) gc.cards.size(), tried);
        if (tried > 0) xolotl::log::info("xolotl", "peer access: %d of %d ordered pairs enabled", pairs, tried);
    }
    // Pre-allocate the 64-byte mapped wait-abort word on each chosen card before model loading claims VRAM/pinned RAM.
    // An opted-in model sets its stack limit before the load measures VRAM.
    const size_t stack_bytes = adapter != nullptr ? adapter->kernel_stack_limit_bytes() : 0;
    bool stack_set = stack_bytes != 0;
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (!have_prev) (void) cudaGetLastError();
    for (const auto& c : gc.cards) {
        if (cudaSetDevice(c.device) != cudaSuccess) {
            (void) cudaGetLastError();
            stack_set = false;
            continue;
        }
        (void) xolotl::kernels::wait_abort_try_init();
        if (!stack_bytes) continue;
        if (const cudaError_t e = cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes); e != cudaSuccess) {
            stack_set = false;
            xolotl::log::warn("xolotl", "gpu %d: stack limit %zu bytes refused: %s", c.device, stack_bytes,
                              cudaGetErrorString(e));
            (void) cudaGetLastError();
        }
    }
    if (have_prev) (void) cudaSetDevice(prev);
    if (stack_set) xolotl::log::info("xolotl", "gpu stack limit: %zu bytes a thread", stack_bytes);
    return std::nullopt;
}

}  // namespace xolotl::program::cli
