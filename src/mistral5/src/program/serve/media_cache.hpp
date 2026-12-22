// Immutable embedding records retained independently of requests (header-only, no GPU).
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <random>
#include <string>
#include <utility>

namespace basalt::program::serve {

// A block owns shared immutable float rows and the metadata needed to read them.
// A request keeps its ownership even when the cache evicts the handle.
template<class Block>
class MediaCache {
    struct Entry { std::string id; Block block; };
    std::list<Entry> entries_;
    size_t bytes_ = 0;
    size_t budget_;
    uint64_t serial_ = 0;
    std::string epoch_;
public:
    explicit MediaCache(size_t budget = 256ull << 20) : budget_(budget) {}

    std::string put(Block block) {
        const size_t bytes = block.rows->size() * sizeof(float);
        if (bytes > budget_) return {};
        if (epoch_.empty()) {
            std::random_device random;
            for (int i = 0; i < 4; ++i) epoch_ += std::to_string(random()) + "-";
        }
        while (bytes_ > budget_ - bytes && !entries_.empty()) {
            bytes_ -= entries_.back().block.rows->size() * sizeof(float);
            entries_.pop_back();
        }
        const std::string id = epoch_ + std::to_string(++serial_);
        entries_.push_front({id, std::move(block)});
        bytes_ += bytes;
        return id;
    }

    bool get(const std::string& id, Block& block) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->id != id) continue;
            block = it->block;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }
};

} // namespace basalt::program::serve
