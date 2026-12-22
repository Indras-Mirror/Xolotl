// src/models/deepseek41/card_window.cpp - see card_window.hpp.
#include "models/deepseek41/card_window.hpp"

#include "xolotl/core/shared_vram.hpp"
#include "xolotl/log.hpp"

#if defined(XOLOTL_DIRECT)
#include "xolotl/core/on_device.hpp"
#include "xolp2p.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#endif

namespace xolotl::models::deepseek41 {

std::unique_ptr<CardWindow> open_card_window(int main_device, int peer_device) {
    constexpr int kDefaultMib = 96, kXMib = 32;   // 2048 tokens of activations, 4096 rows
    const int mib = core::card_link_mib(kDefaultMib);
    if (mib <= 0) return nullptr;
    std::string why;
    std::unique_ptr<core::SharedVram> v = core::share_vram(main_device, peer_device, (size_t) (mib > kXMib ? mib : 2 * kXMib) << 20, why);
    if (!v) {
        log::info("xolotl deepseek41", "card to card: off, copies between the cards go through RAM (%s)", why.c_str());
        return nullptr;
    }
    auto w = std::make_unique<CardWindow>();
    w->main = v->own;
    w->peer = v->other;
    w->x_bytes = (size_t) kXMib << 20;
    w->rows_bytes = v->bytes - w->x_bytes;
    w->peer_device = peer_device;
    w->hold = v->hold;
    log::info("xolotl deepseek41", "card to card: on, the second card reads and writes %zu MiB of the main card directly", v->bytes >> 20);
    return w;
}

#if defined(XOLOTL_DIRECT)
std::unique_ptr<FileWindow> open_file_window(int device, const std::string& path, uint64_t check_at) {
    const char* const e = std::getenv("XOLOTL_NVME_DIRECT");
    const int mib = e && *e ? std::atoi(e) : 0;
    if (mib <= 0) return nullptr;
    const char* const d = std::getenv("XOLOTL_NVME_DECODE");
    const int decode = d && *d ? std::max(std::atoi(d), 0) : 0;
    core::OnDevice here(device);
    void* touch = nullptr;
    if (cudaMalloc(&touch, 4) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    cudaFree(touch);
    std::string why;
    const auto off = [&]() -> std::unique_ptr<FileWindow> {
        log::warn("xolotl deepseek41", "NVMe direct: off, the file's experts go through RAM (%s)", why.c_str());
        return nullptr;
    };
    std::shared_ptr<xolp2p::RawFile> file = xolp2p::RawFile::open(path, &why);
    if (!file) return off();
    std::shared_ptr<xolp2p::Window> win = xolp2p::Window::open((size_t) (mib + decode) << 20, &why);
    if (!win) return off();
    // a few pieces read both ways: a wrong extent map or a driver that is not the one built for shows here
    constexpr size_t kPiece = 4u << 20;
    std::vector<uint8_t> a(kPiece), b(kPiece);
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    bool same = fd >= 0;
    const uint64_t last = (file->file_size() - kPiece) / 4096 * 4096;
    for (const uint64_t at : {std::min(check_at / 4096 * 4096, last), last / 2 / 4096 * 4096, last}) {
        same = same && ::pread(fd, a.data(), kPiece, (off_t) at) == (ssize_t) kPiece && file->read(at, kPiece, win->dma_target(), &why) &&
               xolp2p::flush() && cudaMemcpy(b.data(), (const void*) win->dev(), kPiece, cudaMemcpyDeviceToHost) == cudaSuccess &&
               std::memcmp(a.data(), b.data(), kPiece) == 0;
    }
    if (fd >= 0) ::close(fd);
    if (!same) {
        if (why.empty()) why = "the check read different bytes";
        return off();
    }
    auto w = std::make_unique<FileWindow>();
    w->dma = win->dma_target();
    w->dev = (uint8_t*) win->dev();
    w->bytes = (size_t) mib << 20;
    w->decode_bytes = win->size() - w->bytes;
    w->handle = win->handle();
    w->read = [file, win](uint64_t o, uint64_t n, uint8_t* to) { std::string err; return file->read(o, n, to, &err); };
    w->flush = [] { return xolp2p::flush(); };
    log::info("xolotl deepseek41", "NVMe direct: on, %s writes the file's experts into %zu MiB of the main card (%zu more while it writes)", file->device().c_str(), w->bytes >> 20,
              w->decode_bytes >> 20);
    return w;
}
#else
std::unique_ptr<FileWindow> open_file_window(int, const std::string&, uint64_t) { return nullptr; }
#endif

}  // namespace xolotl::models::deepseek41
