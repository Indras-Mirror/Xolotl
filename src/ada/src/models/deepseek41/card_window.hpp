// src/models/deepseek41/card_window.hpp - a piece of the main card's VRAM that the second card reads and writes over PCIe itself
// (Xolotl Direct, kernel/xolotl-direct: the p2pgate and xolcard modules), so what crosses between the cards does not stop in RAM.
// Only the second card starts transfers on it. Without the build option, the modules or a second card there is no window and the
// copies go through the driver as before. XOLOTL_CARD_LINK=0 turns it off, =N sets its size in MiB.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace xolotl::models::deepseek41 {

struct CardWindow {
    uint8_t* main = nullptr;     ///< as the main card addresses it
    uint8_t* peer = nullptr;     ///< the same bytes as the second card addresses them
    size_t x_bytes = 0;          ///< the first bytes: a layer's activations on their way to the second card
    size_t rows_bytes = 0;       ///< behind them: the rows the second card computed
    int peer_device = -1;
    std::shared_ptr<void> hold;  ///< keeps the window open
};

/// A piece of the main card's VRAM that the NVMe drive writes a file's bytes into itself (the p2pgate and xolp2p modules), so the
/// experts only the file has do not pass through RAM. `dma` is the target of read() alone: the CPU must not touch it.
struct FileWindow {
    uint8_t* dma = nullptr;      ///< [bytes] as read() takes it; decode_bytes more behind them
    uint8_t* dev = nullptr;      ///< the same bytes as the card addresses them
    size_t bytes = 0;
    size_t decode_bytes = 0;     ///< the rest of the piece: for the experts of a token being written (XOLOTL_NVME_DECODE=<MiB>)
    unsigned long long handle = 0;   ///< its physical allocation (core::vmm), which can lie under other addresses of the card too
    std::function<bool(uint64_t off, uint64_t len, uint8_t* dma)> read;   ///< all of them 4 KiB aligned; from any thread
    std::function<bool()> flush; ///< makes the reads that returned visible to the kernels launched after it
};

/// Null (with the reason logged) without the build option, the modules or a drive that can: XOLOTL_NVME_DIRECT=<MiB> asks for one.
/// Opened before a CardWindow. `check_at`: a file offset around which its reads are compared with ordinary ones.
std::unique_ptr<FileWindow> open_file_window(int device, const std::string& path, uint64_t check_at);

/// Null (with the reason logged) when the cards cannot share one.
std::unique_ptr<CardWindow> open_card_window(int main_device, int peer_device);

}  // namespace xolotl::models::deepseek41
