#pragma once

#include "basalt/core/conversation_buffer.hpp"

#include <atomic>
#include <memory>

namespace basalt::core {

// One producer publishes completed segments. The engine closes the list and takes ownership without waiting.
class ConversationPrefault {
    struct Ready {
        ConversationBuffer buffer;
        Ready* next = nullptr;
    };

public:
    explicit ConversationPrefault(size_t base) : base_(base), target_(base) {}
    explicit ConversationPrefault(std::vector<size_t> sizes,
                                 std::shared_ptr<std::atomic<size_t>> reservation = {})
        : base_(0), target_(sizes.size()), sizes_(std::move(sizes)), reservation_(std::move(reservation)) {
        for (size_t n : sizes_) limit_bytes_ += n;
        reserved_ = limit_bytes_;
        if (reservation_) reservation_->fetch_add(reserved_);
    }
    ~ConversationPrefault() {
        close();
        if (reservation_) reservation_->fetch_sub(reserved_);
    }

    void grow_to(size_t target) {
        if (target > target_.load()) target_.store(target);
    }
    size_t target() const { return target_.load(); }
    size_t filled_bytes() const { return made_bytes_; } // producer only

    // Called only by the worker. Admission includes this segment before any page is touched.
    template<class Admit>
    bool fill_one(Admit admit) {
        const size_t segment = sizes_.empty() || made_ >= sizes_.size()
            ? ConversationBuffer::segment_bytes : sizes_[made_];
        try {
            if (!open() || base_ + made_ >= target() || !admit(segment) || !open()) return false;
            auto entry = std::make_unique<Ready>();
            entry->buffer.resize_for_overwrite(segment);
            if (!entry->buffer.visit(0, segment, [&](uint8_t* p, size_t n, size_t) { return touch(p, n); }))
                return false;
            Ready* node = entry.release();
            Ready* head = ready_.load();
            do {
                if (head == &closed_) {
                    delete node;
                    return false;
                }
                node->next = head;
            } while (!ready_.compare_exchange_weak(head, node));
            ++made_;
            made_bytes_ += segment;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    bool full() const { return base_ + made_ == target(); } // producer only

    // With no destination, pressure or reset discards everything already published.
    size_t close(ConversationSegmentPool* destination = nullptr) {
        Ready* head = ready_.exchange(&closed_);
        // This job may supplement a compatible reserve retained from an older plan.
        const size_t destination_limit = destination && !sizes_.empty()
            ? destination->bytes() + limit_bytes_ : limit_bytes_;
        size_t released = 0;
        while (head && head != &closed_) {
            std::unique_ptr<Ready> entry(head);
            head = entry->next;
            released += entry->buffer.size();
            if (destination) destination->recycle(entry->buffer, sizes_.empty()
                ? target() * ConversationBuffer::segment_bytes : destination_limit, !sizes_.empty());
        }
        if (reservation_) {
            reserved_ -= released;
            reservation_->fetch_sub(released);
        }
        return released;
    }

private:
    bool open() const { return ready_.load() != &closed_; }
    bool touch(uint8_t* p, size_t n) const {
        constexpr size_t page = 4096;
        volatile uint8_t* bytes = p;
        if (!open()) return false;
        bytes[0] = 0;
        // The heap need not align the segment: include the final page in that case.
        for (size_t at = page - reinterpret_cast<uintptr_t>(p) % page; at < n; at += page) {
            if (!open()) return false;
            bytes[at] = 0;
        }
        return true;
    }

    const size_t base_;
    std::atomic<size_t> target_;
    const std::vector<size_t> sizes_;
    const std::shared_ptr<std::atomic<size_t>> reservation_;
    size_t reserved_ = 0;
    size_t limit_bytes_ = 0;
    size_t made_ = 0, made_bytes_ = 0;
    Ready closed_;
    std::atomic<Ready*> ready_{nullptr};
};

} // namespace basalt::core
