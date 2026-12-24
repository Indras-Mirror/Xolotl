// src/models/deepseek41/peer_ahead.hpp - the second cards' own experts that the main card computes in a long chunk, copied out to
// pinned RAM a layer ahead. Which experts lie there is known before the layer runs, so a slow slot (x4) works while the card computes
// the layer before, and the main card reads them like any expert in RAM.
#pragma once

#include "xolotl/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace xolotl::models::deepseek41 {

class PeerAhead {
public:
    struct Blob {
        int e = 0;
        const uint8_t* src = nullptr;   ///< on the second card
        uint64_t bytes = 0;
    };

    PeerAhead() = default;
    PeerAhead(const PeerAhead&) = delete;
    PeerAhead& operator=(const PeerAhead&) = delete;
    ~PeerAhead() {
        for (Card& c : cards_) {
            if (c.st) cudaStreamSynchronize(c.st);
            for (std::vector<cudaEvent_t>& h : c.ev)
                for (cudaEvent_t e : h) cudaEventDestroy(e);
            if (c.st) cudaStreamDestroy(c.st);
        }
        for (Half& h : half_)
            if (h.used) {
                cudaEventSynchronize(h.used);
                cudaEventDestroy(h.used);
            }
    }

    /// `buf` (pinned, `bytes`) stays the caller's; the current device is the main card.
    bool open(uint8_t* buf, uint64_t bytes) {
        if (!buf || bytes == 0) return false;
        cap_ = bytes / 2 / kAlign * kAlign;
        for (int i = 0; i < 2; ++i) {
            half_[i].buf = buf + (uint64_t) i * cap_;
            if (cudaEventCreateWithFlags(&half_[i].used, cudaEventDisableTiming) != cudaSuccess) return false;
        }
        open_ = true;
        return true;
    }
    bool is_open() const { return open_; }
    /// A new chunk: what was copied for another one may have moved since.
    void forget() { half_[0].layer = half_[1].layer = -1; }
    bool started(int layer) const { return half_[layer & 1].layer == layer; }

    /// Queues the copies of `blobs` of `layer`, which lie on card `index` (device `device`), as far as they fit.
    void start(int layer, int index, int device, const std::vector<Blob>& blobs) {
        Half& h = half_[layer & 1];
        h.layer = layer;
        h.card = index;
        h.held.clear();
        if (!open_ || blobs.empty()) return;
        core::OnDevice there(device);
        if ((size_t) index >= cards_.size()) cards_.resize((size_t) index + 1);
        Card& c = cards_[(size_t) index];
        if (!c.st && cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking) != cudaSuccess) return;
        std::vector<cudaEvent_t>& ev = c.ev[layer & 1];
        cudaStreamWaitEvent(c.st, h.used, 0);   // the main card has read what lay here
        uint64_t at = 0;
        for (const Blob& b : blobs) {
            if (at + b.bytes > cap_) continue;
            if (h.held.size() == ev.size()) {
                cudaEvent_t e = nullptr;
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) break;
                ev.push_back(e);
            }
            if (cudaMemcpyAsync(h.buf + at, b.src, (size_t) b.bytes, cudaMemcpyDeviceToHost, c.st) != cudaSuccess) break;
            cudaEventRecord(ev[h.held.size()], c.st);
            h.held.push_back({b.e, h.buf + at});
            at += (b.bytes + kAlign - 1) / kAlign * kAlign;
        }
        (void) cudaStreamQuery(c.st);   // submit now
    }
    /// The pinned copy of an expert of `layer` and the event it is whole at; null: not copied ahead.
    const uint8_t* find(int layer, int e, cudaEvent_t& ready) const {
        const Half& h = half_[layer & 1];
        if (h.layer != layer) return nullptr;
        for (size_t i = 0; i < h.held.size(); ++i)
            if (h.held[i].e == e) {
                ready = cards_[(size_t) h.card].ev[layer & 1][i];
                return h.held[i].at;
            }
        return nullptr;
    }
    /// `stream` (the main card's) has queued its last read of `layer`'s copies.
    void read_by(int layer, cudaStream_t stream) {
        Half& h = half_[layer & 1];
        if (h.layer == layer && !h.held.empty()) cudaEventRecord(h.used, stream);
    }

private:
    static constexpr uint64_t kAlign = 4096;
    struct Held {
        int e;
        const uint8_t* at;
    };
    struct Half {
        uint8_t* buf = nullptr;
        cudaEvent_t used = nullptr;
        int layer = -1, card = 0;
        std::vector<Held> held;
    } half_[2];
    struct Card {
        cudaStream_t st = nullptr;
        std::vector<cudaEvent_t> ev[2];
    };
    std::vector<Card> cards_;
    uint64_t cap_ = 0;
    bool open_ = false;
};

}  // namespace xolotl::models::deepseek41
