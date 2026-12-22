// src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/log.hpp"

#include <algorithm>

namespace xolotl::core {

bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host) {
    const auto one = [&](uint8_t* h, uint8_t* d, size_t k) {
        return device_copy(to_host ? h : d, to_host ? d : h, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (cs == 0) return one(host, dev + at, n);
    const auto addr = [&](size_t x) { return dev + (x / row) * (size_t) cs + x % row; };
    if (at % row != 0) {   // the rest of a cell
        const size_t k = std::min(n, row - at % row);
        if (!one(host, addr(at), k)) return false;
        host += k, at += k, n -= k;
    }
    if (const size_t rows = n / row; rows > 0) {
        const cudaError_t e = to_host ? cudaMemcpy2D(host, row, addr(at), (size_t) cs, row, rows, cudaMemcpyDeviceToHost)
                                      : cudaMemcpy2D(addr(at), (size_t) cs, host, row, row, rows, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return false;
        host += rows * row, at += rows * row, n -= rows * row;
    }
    return n == 0 || one(host, addr(at), n);
}

bool SharedKvPool::open_reservoir(std::string& err) {
    const uint64_t gran = vmm::supported() ? vmm::granularity() : 0;
    if (gran == 0) {
        err = "the KV floor needs the driver's virtual memory management, which this card lacks";
        return false;
    }
    return reservoir.active() || reservoir.open(gran, vmm_page_source());
}

bool SharedKvPool::hold_floor(uint64_t bytes, std::string& err) {
    return open_reservoir(err) && reservoir.hold(bytes, reservoir.granule(), vmm_page_source(), err);
}

bool hold_kv_floor(SharedKvPool& shared, int64_t floor, const KvFloorShape& shape, uint64_t budget, std::string& err, bool defer) {
    const KvFloorPlan& plan = shape.plan;
    const std::string& label = shape.label;
    const uint64_t floor_bytes = plan.bytes(floor);
    if (floor == 0 || floor_bytes == 0) return true;
    size_t free_b = 0, total_b = 0;
    gpu_mem_info(&free_b, &total_b);
    // pages the reservoir already has (a model that opened it and backed cells while loading) are part of the floor
    const uint64_t room = kv_floor_room(budget, (uint64_t) free_b + shared.reservoir.owned_bytes(), shape.after);
    shared.floor_asked = floor;
    shared.floor_card = {label, plan, room};
    if (floor_bytes > room) {
        if (defer) return true;   // check_kv_floors refuses it, with the slots' buffers counted
        err = kv_floor_refusal(floor, {shared.floor_card});
        shared.floor_card.plan.conv = shared.floor_card.plan.first = nullptr;
        return false;
    }
    shared.floor_one_conv = plan.conv ? plan.conv(plan.context) : 0;
    if (!defer) shared.floor_card.plan.conv = shared.floor_card.plan.first = nullptr;   // the plan reads the start's state: check_kv_floors alone uses it
    std::string why;
    if (!shared.hold_floor(floor_bytes, why)) {
        err = card_prefix(label) + "--kv-pool " + kv_floor_text(floor) + ": the card could not give the " +
              std::to_string(floor_bytes >> 20) + " MiB of KV held from start (" + why + ")";
        return false;
    }
    xolotl::log::info("xolotl kv", "%s--kv-pool %s: %.2f GiB of KV held from start%s", card_prefix(label).c_str(), kv_floor_text(floor).c_str(),
                      (double) floor_bytes / 1073741824.0, floor == kKvFloorFull ? ", never trimmed" : ", elastic above it");
    return true;
}

bool check_kv_floors(const std::vector<KvFloorCheck>& cards, std::string& err) {
    std::vector<KvFloorCard> rooms;
    int64_t floor = 0;
    for (const KvFloorCheck& c : cards) {
        if (!c.shared || c.shared->floor_asked == 0 || !c.shared->floor_card.plan.conv) continue;
        floor = c.shared->floor_asked;
        KvFloorCard k = c.shared->floor_card;
        const uint64_t budget = c.shared->pool.budget(), left = budget > c.unmapped ? budget - c.unmapped : 0;
        k.room = std::min(k.room, left);
        rooms.push_back(std::move(k));
    }
    err = kv_floor_refusal(floor, rooms);
    for (const KvFloorCheck& c : cards)
        if (c.shared) c.shared->floor_card.plan.conv = c.shared->floor_card.plan.first = nullptr;   // its captures live only through the start
    return err.empty();
}

void* PooledKv::add(uint64_t per_cell, int64_t cells, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(per_cell * (uint64_t) cells, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    fixed_.push_back(0);
    return p;
}

int64_t PooledKv::add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err) {
    std::vector<uint64_t> off;
    uint64_t pos = 0;
    for (const uint64_t c : per_cell) {
        off.push_back(pos);
        pos += (c + 15) & ~(uint64_t) 15;
    }
    at.clear();
    if (pos == 0) return 0;
    uint8_t* base = static_cast<uint8_t*>(add(pos, cells, err));
    if (!base) return 0;
    if (stride_ == 0) stride_ = (int64_t) pos;
    for (const uint64_t o : off) at.push_back(base + o);
    return (int64_t) pos;
}

void* PooledKv::add_fixed(uint64_t bytes, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(bytes, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(0);
    fixed_.push_back(bytes);
    return p;
}

namespace {
// the bytes array i of a session backing `positions` positions maps
uint64_t want_bytes(uint64_t per_cell, uint64_t fixed, int64_t positions, uint64_t capacity) {
    return positions <= 0 ? 0 : per_cell > 0 ? std::min<uint64_t>((uint64_t) positions * per_cell, capacity) : fixed;
}
}  // namespace

bool PooledKv::back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free) {
    refused = false;
    if (arrays_.empty() || positions <= backed_) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t grow = backed_ == 0 ? unmapped_ : 0;
    const uint64_t extra = grow;
    for (size_t i = 0; i < arrays_.size(); ++i) grow += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    if (!shared.pool.take(grow)) {
        refused = true;
        err = "the KV pool has no room for " + std::to_string((long long) positions) + " positions (" +
              std::to_string(shared.pool.free() >> 20) + " MiB free, " + std::to_string(grow >> 20) + " MiB needed)";
        return false;
    }
    uint64_t got = 0;
    bool ok = true;
    size_t done = 0;   // the caches this call grew whole
    for (; done < arrays_.size(); ++done) {
        const uint64_t before = arrays_[done]->backed();
        ok = arrays_[done]->ensure(want_bytes(cell_[done], fixed_[done], positions, arrays_[done]->capacity()), keep_free, err, stream, &shared.reservoir);
        got += arrays_[done]->backed() - before;
        if (!ok) break;
    }
    if (got + extra < grow) shared.pool.give(grow - got - extra);
    if (!ok) {
        // the caches this call grew give their new pages back, so every cache backs `backed_` positions again (a failed
        // first back keeps nothing a trim would not reach)
        uint64_t undone = 0;
        for (size_t i = 0; i < done; ++i) {
            const uint64_t had = arrays_[i]->backed();
            arrays_[i]->trim(want_bytes(cell_[i], fixed_[i], backed_, arrays_[i]->capacity()), &shared.reservoir);
            undone += had - arrays_[i]->backed();
        }
        shared.pool.give(undone);
        if (backed_ == 0) shared.pool.give(extra);
        refused = true;
        err = "the KV cells could not be mapped (" + err + ")";
        return false;
    }
    backed_ = positions;
    return true;
}

void PooledKv::trim(int64_t positions, SharedKvPool& shared) {
    if (arrays_.empty() || positions >= backed_) return;
    if (positions < 0) positions = 0;
    const std::lock_guard<std::mutex> lk(shared.mu);
    uint64_t freed = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const uint64_t before = arrays_[i]->backed();
        arrays_[i]->trim(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()), &shared.reservoir);
        freed += before - arrays_[i]->backed();
    }
    shared.pool.give(freed + (positions == 0 ? unmapped_ : 0));
    backed_ = positions;
}

uint64_t PooledKv::backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->backed();
    return n;
}

uint64_t PooledKv::cell_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (cell_[i] > 0) n += arrays_[i]->backed();
    return n;
}

uint64_t PooledKv::fixed_bytes() const {
    uint64_t n = 0;
    for (uint64_t f : fixed_) n += f;
    return n;
}

uint64_t PooledKv::least_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], 1, arrays_[i]->capacity())) + arrays_[i]->backed();
    return n + unmapped_;
}

uint64_t PooledKv::growth(int64_t positions) const {
    uint64_t n = backed_ == 0 && positions > 0 ? unmapped_ : 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

uint64_t PooledKv::pages_growth(int64_t positions) const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) n += arrays_[i]->span(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

bool PooledKv::usable() const {
    for (const auto& a : arrays_)
        if (!a->usable()) return false;
    return true;
}

bool PooledKv::out_of_memory() const {
    for (const auto& a : arrays_)
        if (a->out_of_memory()) return true;
    return false;
}

uint64_t PooledKv::position_bytes() const {
    uint64_t n = 0;
    for (uint64_t c : cell_) n += c;
    return n;
}

}  // namespace xolotl::core
