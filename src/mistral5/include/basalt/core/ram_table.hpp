// include/basalt/core/ram_table.hpp - a range of the model file kept whole in RAM for the CPU to read: an n-gram table
// under `--ple-io ram`.
//
// open() takes the table's memory before the start sizes anything else: the region (2 MiB pages where the OS gives
// them) with every page backed, and held in physical memory (hold_ram), so each later reading of the free RAM and of a
// card's free memory already misses what the table and its hold take.  The bytes themselves are an item of the
// start's plan, a part of its one total under the table's own name: the start's pass reads them with everything else.
//
// When BASALT_RAM_TABLE_SHARE (or open_shared's `share_group`) is non-empty, replicas in the same group share one
// kernel-backed memory region: the first replica allocates and reads the file once, and the rest attach to the same
// physical pages without queueing a second read.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core {

class LoadPlan;

class RamTable {
public:
    /// The part of a start's total an n-gram table is (load_progress.hpp: `share`, `into`).
    static constexpr const char* kNgramPart = "n-gram table";

    RamTable();
    ~RamTable();
    RamTable(const RamTable&) = delete;
    RamTable& operator=(const RamTable&) = delete;

    /// Takes and holds the memory of `bytes` at `offset` of `path` and queues their read in `plan`, counted as `part`
    /// (a string that outlives the plan).  Call it on a thread whose current device is the main card.  The table reads
    /// as zeros until the plan has run.  False with `err` when the file does not hold the range or the memory is not
    /// there; a hold the OS or the driver refuses is a warning, and the table then stays resident but can be paged out.
    bool open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan, std::string& err);

    /// Same as open(), using `share_group` directly instead of reading BASALT_RAM_TABLE_SHARE (empty: private RAM).
    bool open_shared(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                     const std::string& share_group, std::string& err);
    void close();

    const uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }
    /// Whether every page of the table is held in physical memory.
    bool held() const { return held_; }
    /// Whether this table attached to another replica's shared RAM copy (no duplicate read queued).
    bool attached() const { return attached_; }
    /// The table as a card reads it, when the driver's registration holds it (held_ram_device); else nullptr.
    const uint8_t* device() const;

private:
    struct SharedImpl;

    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    void* mapping_base_ = nullptr;
    uint64_t mapping_bytes_ = 0;
    uint64_t hold_bytes_ = 0;   // of data_, which hold_ram holds and close() releases (0: none)
    bool held_ = false;
    bool attached_ = false;
    std::unique_ptr<SharedImpl> shared_;
};

}  // namespace basalt::core
