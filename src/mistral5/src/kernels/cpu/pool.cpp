// src/kernels/cpu/pool.cpp - the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/core/window_clock.hpp"
#include "xolotl/kernels/cpu/cpu_quota.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/kernels/cpu/pool_balance.hpp"
#include "xolotl/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include "xolotl/platform/compiler.hpp"
#include "xolotl/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

namespace xolotl::kernels::cpu {

struct ExpertPool::Exl3PoolBuf {
    Exl3Act g_act[MAXT];
    Exl3Act u_act[MAXT];
    Exl3Act d_act[MAXT];
    std::atomic<uint8_t> g_state[MAXT];   // 0 = idle, 1 = prepping, 2 = ready
    std::atomic<uint8_t> u_state[MAXT];
};

namespace {
constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}
}  // namespace

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

int auto_pool_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, PoolAffinity affinity) {
    int n = worker_cores;
    if (hybrid && affinity != PoolAffinity::All) {
        // The P-cores but the host's.  The auto affinity adds every E-core: they run the expert kernels slower, but a
        // layer's CPU share is split into many small tasks, so each one still shortens it.
        n = std::max(1, p_cores - 1);
        if (affinity == PoolAffinity::Auto) n = std::min(n + e_cores, worker_cores);   // never past the free cores
    }
    // A CPU quota throttles the whole group once spent: the workers and the host thread together must fit it.
    if (cpu_quota > 0) {
        const int fit = std::max(1, (int) cpu_quota - 1);
        if (fit < n) n = fit;
    }
    return std::max(1, n);
}

int auto_pool_low_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota) {
    const int low = auto_pool_workers(worker_cores, p_cores, e_cores / 2, hybrid, cpu_quota, PoolAffinity::Auto);
    return low < auto_pool_workers(worker_cores, p_cores, e_cores, hybrid, cpu_quota, PoolAffinity::Auto) ? low : 0;
}

PoolCount start_pool_workers(int given, bool affinity_given, PoolAffinity affinity) {
    if (given > 0) return {given};
    const CpuTopology topo = detect_cpu_topology(true);
    const PoolAffinity pick = !affinity_given || affinity == PoolAffinity::Auto ? PoolAffinity::Auto
                              : affinity == PoolAffinity::PCores               ? PoolAffinity::PCores
                                                                               : PoolAffinity::All;
    const int cores = (int) topo.worker_cores.size();
    const double quota = cgroup_cpu_quota();
    const int n = auto_pool_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota, pick);
    if (affinity_given) return {n};
    return {n, auto_pool_low_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota)};
}

namespace {
/// The clock of one wait: the time is read every 1024 spins, and `progress` (any number that changes when the wait is
/// getting somewhere) restarts it.  `expired` is true once ExpertPool::kStall has passed without any.  It is armed by its
/// first reading, so it does not depend on how many spins that takes to come round.
class StallClock {
public:
    bool expired(uint32_t progress) {
        if ((++spins_ & 1023u) != 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_ || progress != seen_) {
            armed_ = true;
            seen_ = progress;
            t0_ = now;
            return false;
        }
        return now - t0_ > ExpertPool::kStall;
    }

private:
    uint32_t spins_ = 0, seen_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), (uint32_t) (h >> 32), (uint32_t) h & 0xffffu,
                 (uint32_t) (h >> 16) & 0xffffu, done_.load(), parked_.load(), n_, sleepers_.load(), mode_);
    std::fprintf(f, "  expert pool active workers: %d\n", active_.load());
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, PoolAffinity affinity)
    : affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    n_ = n_workers;
    if (n_ < 1) n_ = 1;
    active_.store(n_);
    wstate_.reset(new std::atomic<int32_t>[(size_t) n_]);
    for (int i = 0; i < n_; ++i) wstate_[(size_t) i].store(kParked);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    xolotl::core::diag_pool_fn().store(&diag_active_pool);
    split_multi_.resize((size_t) kMaxSplitMulti);
    fused_.reset(new FusedExpert[(size_t) kMaxSplitMulti]);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        threads_.emplace_back([this, i] { worker(i); });
    }
    if (!topo_.is_hybrid && n_ > 1) {
        std::vector<int> allowed = topo_.worker_cores;
        if (topo_.host_core >= 0) allowed.push_back(topo_.host_core);
        const int hcpu = xolotl::platform::current_cpu();
        const auto plan = plan_l3_worker_groups(n_, hcpu >= 0 ? hcpu : topo_.host_core,
                                                xolotl::platform::cpu_l3_groups(), allowed);
        for (size_t i = 0; i < plan.size(); ++i)
            (void) xolotl::platform::pin_thread_to_cpus(threads_[i], plan[i]);
    }
}

ExpertPool::ExpertPool(PoolCount n, PoolAffinity affinity) : ExpertPool(n.workers, affinity) {
    if (n.low >= 1 && n.low < n_) {
        tune_low_ = n.low;
        xolotl::log::info("xolotl", "expert pool: comparing %d and %d workers over %d warm-up and %d measured "
                          "CPU decode batches", tune_low_, n_, kTuneRuns, kTuneRuns * kTuneBlocks);
    }
}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    idle_stop();
    stop_.store(true, std::memory_order_release);
    // wake the workers above the active count (they wait for a change of it, not of the epoch)
    active_.store(n_, std::memory_order_release);
    active_.notify_all();
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
    if (tune_low_ > 0)
        xolotl::log::info("xolotl", "expert pool: comparison unfinished at shutdown (%d of %d CPU decode batches)",
                          tune_run_, kTuneRuns * (1 + kTuneBlocks));
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint32_t seen = 0;
    // ARRIVE at the park before the first wait, so `parked_ == n_` is true from construction: a
    // `set_active_workers` before the first batch waits for `parked_ == n_` and would otherwise never return.
    parked_.fetch_add(1, std::memory_order_acq_rel);
    for (;;) {
        // Park: wait for work.  `_mm_pause` rather than a bare spin because it yields the pipeline to the sibling
        // hyperthread and draws little power, which leaves the package's budget to the cores still working;
        // `epoch_` is bumped once per LAYER, not once per expert, so most of these iterations are spent here with
        // nothing to do.
        //
        // **AND NOTHING ELSE HAPPENS IN HERE**: no counter is bumped per iteration (a locked read-modify-write, five
        // workers against one cache line, would make the workers invalidate each other's caches and the very line the
        // host writes to publish work).  See the note on the atomics in pool.hpp.
        //
        // Once every `kYieldEvery` the worker yields its core, and after `kSpinBeforeSleep` with no work it sleeps.
        // The clock is read once every 64 checks.
        const auto parked_at = std::chrono::steady_clock::now();
        auto yield_at = parked_at + kYieldEvery;
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            xolotl::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now - parked_at < spin_before_sleep_) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
                continue;
            }
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].store(kSleeping, std::memory_order_relaxed);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].store(kParked, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        // An inactive worker stays counted as parked and claims nothing.  It blocks until the active count reaches it:
        // spinning through every epoch would take power and cores from the active ones, and sleeping on `sleep_cv_`
        // would have every publish notify it.  Back in the park it joins the batches from the next epoch on.
        if (id >= active_.load(std::memory_order_acquire)) {
            for (int a; id >= (a = active_.load(std::memory_order_acquire)) && !stop_.load(std::memory_order_acquire);)
                active_.wait(a, std::memory_order_acquire);
            // Back to the park for the NEXT published epoch: with `seen` left at the epoch this worker went inactive
            // in, the park would pass at once and drain a batch already done while the host writes the next one.
            seen = epoch_.load(std::memory_order_acquire);
            continue;
        }
        parked_.fetch_sub(1, std::memory_order_acq_rel);   // leaving the park

        // Drain: one claim per iteration, so a slow worker takes fewer experts and a fast one takes more, with no
        // schedule made ahead.  Only this epoch's jobs: if the host has already moved on, the claims fail and the
        // worker parks again.
        wstate_[(size_t) id].store(kBetween, std::memory_order_relaxed);
        drain(id, seen);
        wstate_[(size_t) id].store(kParked, std::memory_order_relaxed);
        parked_.fetch_add(1, std::memory_order_acq_rel);   // back at the park
    }
}

int ExpertPool::claim(uint32_t epoch) {
    uint64_t h = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
    }
}

uint32_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        xolotl::log::error("xolotl", "expert pool batch of %d jobs is out of range", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    done_.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    publish();
    return e;
}

void ExpertPool::stalled() {
    // releases the GPU's wait on this layer's flag, then leaves: a fault report would hold the process and its device
    // memory while it is written
    xolotl::core::end_engine(xolotl::core::kStallExit);
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    while (parked_.load(std::memory_order_acquire) != (uint32_t) n_) {
        spin();
        if (clock.expired(parked_.load(std::memory_order_relaxed))) {
            xolotl::log::error("xolotl", "the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again",
                         what, parked_.load(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        spin();
        if (clock.expired(d)) {                                       // progress restarts the clock
            xolotl::log::error("xolotl", "the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again",
                         d, n, parked_.load(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_ready(int e) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            xolotl::log::error("xolotl", "the CPU expert pool stalled: the gate/up rows of expert %d of the batch did not finish "
                                 "(%u of %d tasks done, %u of %d workers parked) - stopping the engine so the server can "
                                 "start it again",
                         e, done_.load(), njobs_, parked_.load(), n_);
            stalled();
        }
    }
}

int ExpertPool::claim_from(std::atomic<uint64_t>& head, uint32_t epoch, uint32_t limit) {
    uint64_t h = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n || i >= limit) return -1;
        if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int) i;
    }
}

bool ExpertPool::split_by_groups(const std::vector<std::vector<int>>& groups) {
    const int G = (int) groups.size();
    if (G < 2 || G > kMaxGroups || n_ < G) return false;
    int max_cpu = 0;
    for (const auto& g : groups) {
        if (g.empty()) return false;
        for (int c : g) max_cpu = (std::max)(max_cpu, c);
    }
    std::vector<int> cg((size_t) max_cpu + 1, -1);
    for (int g = 0; g < G; ++g)
        for (int c : groups[(size_t) g]) cg[(size_t) c] = g;
    idle_stop();
    wait_parked("before pinning the workers to their groups");
    std::vector<int> wg((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        wg[(size_t) i] = i % G;
        if (!xolotl::platform::pin_thread_to_cpus(threads_[(size_t) i], groups[(size_t) (i % G)])) {
            xolotl::log::warn("xolotl", "expert pool: cannot pin worker %d to its L3 group", i);
            return false;
        }
    }
    cpu_group_ = std::move(cg);
    worker_group_ = std::move(wg);
    n_groups_ = G;
    return true;
}

int ExpertPool::group_here() const {
    const int c = xolotl::platform::current_cpu();
    return c >= 0 && c < (int) cpu_group_.size() && cpu_group_[(size_t) c] >= 0 ? cpu_group_[(size_t) c] : 0;
}

void ExpertPool::warm_clear() {
    idle_stop();
    for (int g = 0; g < n_groups_; ++g) {
        warm_[g].clear();
        warm_next_[g].store(0, std::memory_order_relaxed);
    }
}

void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob) {
    constexpr uint64_t kChunk = 64u << 10;   // a worker's claim
    const auto add = [&](int g, const uint8_t* p, uint64_t n) {
        for (uint64_t o = 0; o < n; o += kChunk) warm_[g].push_back({p + o, (uint32_t) (std::min)(kChunk, n - o)});
    };
    for (int g = 0; g < n_groups_; ++g) {
        int flo = 0, fhi = 0, dlo = 0, dhi = 0;
        group_rows(g, n_groups_, (int) f.n_ff, flo, fhi);
        group_rows(g, n_groups_, (int) f.n_embd, dlo, dhi);
        if (f.relu2_cap <= 0.f) add(g, blob + (size_t) flo * f.gu_row, (uint64_t) (fhi - flo) * f.gu_row);   // gateless: no gate rows
        add(g, blob + f.up_off + (size_t) flo * f.up_row, (uint64_t) (fhi - flo) * f.up_row);
        add(g, blob + f.down_off + (size_t) dlo * f.d_row, (uint64_t) (dhi - dlo) * f.d_row);
    }
}

void ExpertPool::warm_start() {
    if (n_groups_ > 0) idle_start(&ExpertPool::warm_work, this);
}

// A parked worker's warm work: its group's spans, a claim at a time, one load a cache line, until they run out or the
// pool stops the work (checked every 4 KiB).
void ExpertPool::warm_work(void* ctx, int, int, const std::atomic<bool>& stop) {
    ExpertPool& pool = *(ExpertPool*) ctx;
    const int g = pool.group_here();
    const std::vector<WarmSpan>& sp = pool.warm_[g];
    uint64_t acc = 0;
    for (;;) {
        const int i = pool.warm_next_[g].fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) sp.size()) break;
        const uint8_t* p = sp[(size_t) i].p;
        const uint32_t n = sp[(size_t) i].n;
        for (uint32_t o = 0; o < n; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) {
                pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
                return;
            }
            const uint32_t end = (std::min)(n, o + 4096);
            for (uint32_t q = o; q < end; q += 64) acc += *(const volatile uint8_t*) (p + q);
        }
    }
    pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

int ExpertPool::part_row_tail(int part, int parts, int rows, int tail) {
    const int small = (std::min)(tail, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

void ExpertPool::drain_groups(int id, uint32_t epoch) {
    const int G = n_groups_, mine = id >= 0 ? worker_group_[(size_t) id] : group_here();
    for (;;) {
        int g = 0, i = -1;
        for (int k = 0; k < G && i < 0; ++k) {
            g = (mine + k) % G;
            i = claim_from(ghead_[g].h, epoch, 0xffffu);
        }
        if (i < 0) break;
        if (id >= 0) wstate_[(size_t) id].store(i, std::memory_order_relaxed);
        else { hstate_.store(i, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        run_group_task(g, i, epoch);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::run_group_task(int g, int i, uint32_t epoch) {
    const int n = fused_n_, pg = group_gu_parts_, pd = group_d_parts_, G = n_groups_;
    if (i < n * pg) {
        const int e = i / pg, part = i % pg;
        int lo = 0, hi = 0;
        group_rows(g, G, (int) nfmt_->n_ff, lo, hi);
        native_gu_range(e, lo + part_row_tail(part, pg, hi - lo, group_tail_),
                        lo + part_row_tail(part + 1, pg, hi - lo, group_tail_));
        FusedExpert& fe = fused_[(size_t) e];
        if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            native_quantize(e);
            fe.ready.store(1, std::memory_order_release);
        }
        return;
    }
    const int k = i - n * pg, e = k / pd, part = k % pd;
    int lo = 0, hi = 0;
    group_rows(g, G, (int) nfmt_->n_embd, lo, hi);
    const int r0 = lo + part_row_tail(part, pd, hi - lo, group_tail_);
    const int r1 = lo + part_row_tail(part + 1, pd, hi - lo, group_tail_);
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0)
        help_until_ready(e, epoch, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row, (size_t) (r1 - r0) * jf.d_row);
    native_down_range(e, r0, r1);
}

void ExpertPool::help_until_ready(int e, uint32_t epoch, const uint8_t* down, size_t down_bytes) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    const uint32_t gu_tasks = (uint32_t) (fused_n_ * group_gu_parts_);
    bool loaded = false;
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        int g = 0, i = -1;
        for (; g < n_groups_ && i < 0; ++g) i = claim_from(ghead_[g].h, epoch, gu_tasks);
        if (i >= 0) {
            run_group_task(g - 1, i, epoch);
            done_.fetch_add(1, std::memory_order_release);
            continue;
        }
        if (!loaded) {   // nothing left to help with: this part's down rows into the cache meanwhile
            prefetch_until_ready(e, down, down_bytes);
            loaded = true;
            continue;
        }
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            xolotl::log::error("xolotl", "the CPU expert pool stalled: the gate/up rows of expert %d of the grouped batch did "
                                 "not finish (%u of %d tasks done) - stopping the engine so the server can start it again",
                         e, done_.load(), njobs_);
            stalled();
        }
    }
}

void ExpertPool::drain(int id, uint32_t epoch) {
    if (mode_ == 9) {
        drain_groups(id, epoch);
        return;
    }
    for (;;) {
        const int ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        if (id >= 0) wstate_[(size_t) id].store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        if (mode_ == 7) {
            idle_fn_(idle_ctx_, (int) i, active_.load(std::memory_order_relaxed), idle_halt_);
        } else {
            // a native layer in one batch: gate/up parts, then down parts, each down part after its expert's quantize
            const int n = fused_n_, pg = fused_gu_parts_, pd = fused_d_parts_;
            if ((int) i < n * pg) {
                const int e = (int) i / pg, part = (int) i % pg;
                native_gu_range(e, part_row_gran(part, pg, (int) nfmt_->n_ff, fused_gu_gran_),
                                part_row_gran(part + 1, pg, (int) nfmt_->n_ff, fused_gu_gran_));
                FusedExpert& fe = fused_[(size_t) e];
                if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    native_quantize(e);
                    fe.ready.store(1, std::memory_order_release);
                }
            } else {
                const int k = (int) i - n * pg, e = k / pd, part = k % pd;
                const int r0 = part_row_gran(part, pd, (int) nfmt_->n_embd, fused_d_gran_);
                const int r1 = part_row_gran(part + 1, pd, (int) nfmt_->n_embd, fused_d_gran_);
                // every gate/up task is claimed before any down task, so this waits only for tasks already running;
                // the wait would leave the memory bus idle, so it first pulls this part's down rows into the cache
                const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
                if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
                    prefetch_until_ready(e, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row,
                                         (size_t) (r1 - r0) * jf.d_row);
                    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) wait_ready(e);
                }
                native_down_range(e, r0, r1);
            }
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

int ExpertPool::part_row(int part, int parts, int rows) const {
    // the last fused_tail_ parts are a quarter of the others: the threads that finish early pick up short tasks, so
    // the wait for the slowest one before the down rows, and at the end of the layer, is a quarter of a task
    const int small = (std::min)(fused_tail_, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

int ExpertPool::part_row_gran(int part, int parts, int rows, int gran) const {
    if (gran <= 1 || rows % gran != 0) return part_row(part, parts, rows);
    const int nblk = rows / gran;
    if (parts >= nblk) return (std::min)(part, nblk) * gran;
    const int tail = (std::min)(fused_tail_, (std::max)(0, parts - 1));
    const int head = parts - tail;
    const int head_blks = nblk - tail;
    if (head <= 0 || head_blks < head) return (int) ((int64_t) nblk * part / parts) * gran;
    if (part <= head) return (int) ((int64_t) head_blks * part / head) * gran;
    return (head_blks + (part - head)) * gran;
}

void ExpertPool::prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const {
    // into L2 (a part is tens of KB, more than L1 holds) by a load a cache line, checking every 4 KB whether the wait is
    // already over: a software prefetch is a hint the core drops when its miss queue is full (on Zen 5 most of these were)
    uint64_t acc = 0;
    for (size_t o = 0; o < bytes; o += 64) {
        acc += *(const volatile uint8_t*) (p + o);
        if ((o & 4095) == 4032 && fused_[(size_t) e].ready.load(std::memory_order_relaxed) != 0) break;
    }
    warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

void ExpertPool::native_gu_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    bool have_act = q2_native_kernels(jf.gu_type) && jf.n_embd <= kActMaxWidth && j.nt > 0;
    for (int t = 0; have_act && t < j.nt; ++t) have_act = j.act[t] != nullptr;
    if (have_act) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then the layer's SwiGLU
        thread_local float gbuf[MAXT][kNativeMaxFF], ubuf[MAXT][kNativeMaxFF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (jf.n_embd / 64);
        q2_rows_any(j.blob, jf.gu_row, nbk, j.act, j.nt, gp, r0, r1);
        q2_rows_any(j.blob + jf.up_off, jf.gu_row, nbk, j.act, j.nt, up, r0, r1);
        const SwiGlu glu{jf.swiglu_limit, jf.gate_softcap, jf.up_softcap, jf.gelu};
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = swiglu(glu, gbuf[t][r], ubuf[t][r]);
        return;
    }
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* ga[MAXT];
        const Exl3Act* ua[MAXT];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) {
            gp[t] = sb.ff[t];
            up[t] = sb.exl3_u[t];
            ga[t] = &eb.g_act[t];
            ua[t] = &eb.u_act[t];
        }
        const auto prep_one = [&](int exp_idx, bool is_up, int t) -> bool {
            const ExpertJobMulti& jx = mjobs_[exp_idx];
            if (t >= jx.nt) return false;
            const NativeFmt& jfx = jx.fmt ? *jx.fmt : *nfmt_;
            const bool is_stq = stq_pair_supported(jfx.gu_type);
            if (!is_stq && !exl3_supported(jfx.gu_type)) return false;
            Exl3PoolBuf& ebx = *exl3_buf_[(size_t) exp_idx];
            auto& st = is_up ? ebx.u_state[t] : ebx.g_state[t];
            if (st.load(std::memory_order_acquire) != 0) return false;
            uint8_t expect = 0;
            if (!st.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) return false;
            const int nex = (int) jfx.n_embd, nfx = (int) jfx.n_ff;
            const uint8_t* vecx = jx.blob + jfx.bytes - jfx.tail;
            const bool gateless = jfx.relu2_cap > 0.f;
            if (gateless && !is_up) {   // no gate matrix: nothing to prepare
                st.store(2, std::memory_order_release);
                return false;
            }
            const uint8_t* suh = is_up && !gateless ? (vecx + 2 * (nex + nfx)) : vecx;
            const auto* const* xpx = (const float* const*) jx.nact;
            Exl3Act& dst = is_up ? ebx.u_act[t] : ebx.g_act[t];
            if (is_stq) stq_prep(isa, xpx[t], suh, nex, dst);
            else exl3_prep(isa, xpx[t], suh, nex, dst);
            st.store(2, std::memory_order_release);
            return true;
        };
        // Claim g and u preps of expert `e` in parallel first; while waiting for another thread to finish `e`'s
        // preps, help prep subsequent experts in this batch so later experts incur zero prep spin-wait.
        for (int t = 0; t < j.nt; ++t) {
            (void) prep_one(e, false, t);
            (void) prep_one(e, true, t);
        }
        int help_e = e + 1;
        for (int t = 0; t < j.nt; ++t) {
            YieldSpin spin(kYieldEvery);
            while (eb.g_state[t].load(std::memory_order_acquire) != 2 ||
                   eb.u_state[t].load(std::memory_order_acquire) != 2) {
                bool helped = false;
                while (help_e < fused_n_ && !helped) {
                    const int hnt = (std::min)(mjobs_[help_e].nt, MAXT);
                    for (int ht = 0; ht < hnt && !helped; ++ht)
                        helped = prep_one(help_e, false, ht) || prep_one(help_e, true, ht);
                    if (!helped) ++help_e;
                }
                if (!helped) spin();
            }
        }
        if (jf.relu2_cap > 0.f)
            exl3_gateless_up_prepped(isa, jf, j.blob, ua, j.nt, gp, r0, r1);
        else if (stq_pair_supported(jf.gu_type))
            stq_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        else exl3_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        return;
    }
    float* ff[MAXT];
    for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
    native_gu_rows(jf, j.blob, j.nact, j.nt, ff, r0, r1);
}

void ExpertPool::native_down_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < j.nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(j.blob + jf.down_off, jf.d_row, (int) (jf.n_ff / 64), a2, j.nt, j.out, r0, r1);
        return;
    }
    if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
        const Exl3Isa isa = exl3_isa();
        const Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* da[MAXT];
        for (int t = 0; t < j.nt; ++t) da[t] = &eb.d_act[t];
        if (stq_pair_supported(jf.d_type))
            stq_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        else exl3_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        return;
    }
    const void* hq[MAXT];
    for (int t = 0; t < j.nt; ++t) hq[t] = sb.hq[t];
    native_down_rows(jf, j.blob, hq, j.nt, j.out, r0, r1);
}

void ExpertPool::native_quantize(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) { gp[t] = sb.ff[t]; up[t] = sb.exl3_u[t]; }
        if (jf.relu2_cap > 0.f)
            exl3_gateless_finish(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp);
        else if (stq_pair_supported(jf.gu_type))
            stq_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        else exl3_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
            const int nf = (int) jf.n_ff;
            const uint8_t* suh_d = exl3_suh(jf, mjobs_[e].blob, 2);
            Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
            const bool d_stq = stq_pair_supported(jf.d_type);
            for (int t = 0; t < mjobs_[e].nt; ++t) {
                if (d_stq) stq_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
                else exl3_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
            }
            return;
        }
    }
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) act_quant_any(sb.ff[t], (int) jf.n_ff, sb.a2[t]);
        else native_quant_h(jf, sb.ff[t], sb.hq[t]);
}

int ExpertPool::set_active_workers(int k) {
    k = (std::min)((std::max)(k, 1), n_);
    // Between batches only: with a shared pool a batch may be in flight on the OTHER card's driver, and the workers
    // park at its end - the gate is the wait for that, so the count changes with everyone parked.
    batch_gate_.acquire();
    set_active_locked(k);
    batch_gate_.release();
    return k;
}

void ExpertPool::set_active_locked(int k) {
    idle_stop();
    wait_parked("before changing the active workers");
    active_.store(k, std::memory_order_release);
    active_.notify_all();
}

int ExpertPool::tune_count(int run, int low, int high) {
    const int b = run / kTuneRuns - 1;   // -1: the warm-up block
    if (b < 0) return high;
    if (b >= kTuneBlocks) return 0;
    return ((b + 1) >> 1) & 1 ? high : low;   // low, high, high, low, low, ...
}

int ExpertPool::tune_pick(int low, int high, double low_time, double high_time) {
    return low_time <= high_time * (1.0 + kTuneMargin) ? low : high;
}

void ExpertPool::tune_step(double ms, double bytes) {
    const int k = tune_count(tune_run_, tune_low_, n_);
    if (tune_run_ >= kTuneRuns) {
        tune_ms_[k == n_] += ms;
        tune_bytes_[k == n_] += bytes;
    }
    const int next = tune_count(++tune_run_, tune_low_, n_);
    if (next == 0) {
        const double t_low = tune_ms_[0] / tune_bytes_[0], t_high = tune_ms_[1] / tune_bytes_[1];
        const int pick = tune_pick(tune_low_, n_, t_low, t_high);
        xolotl::log::info("xolotl", "expert pool: %d active workers (measured %d: %.3f ms/GB, %d: %.3f ms/GB)", pick,
                          tune_low_, t_low * 1e9, n_, t_high * 1e9);
        tune_low_ = 0;
        if (pick != k) set_active_locked(pick);
    } else if (next != k) {
        set_active_locked(next);
    }
}

void ExpertPool::idle_start(IdleFn fn, void* ctx, int jobs) {
    if (n_ == 1 || fn == nullptr) return;
    // The gate, because `mode_` is plain and a worker reads it after claiming: a native batch's producer holds the
    // gate until its last job is done, so with the gate taken here the `mode_ = 7` write below can never race a
    // worker's successful claim of a NATIVE index (which would then be dispatched through idle_fn_ as a worker
    // index).  The previous batch's claims are dead when the gate is taken - its finish waited `done == n` before
    // releasing - and `idle_stop` below kills a live idle batch the same way before the write.
    batch_gate_.acquire();
    idle_stop();
    idle_fn_ = fn;
    idle_ctx_ = ctx;
    idle_halt_.store(false, std::memory_order_relaxed);
    mode_ = 7;
    njobs_ = jobs > 0 ? jobs : active_.load(std::memory_order_relaxed);
    begin_batch(njobs_);   // the host does not drain it
    idle_live_ = true;
    batch_gate_.release();
}

void ExpertPool::idle_stop() {
    if (!idle_live_) return;
    idle_halt_.store(true, std::memory_order_release);
    // no job of the idle batch can be claimed from here on (a late worker's claim fails), and the claimed ones end
    // before the next batch resets `done`
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t claimed = 0;
    for (;;) {
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        claimed = i < n ? i : n;
        if (i >= n || head_.compare_exchange_weak(h, (h & ~(uint64_t) 0xffffu) | n, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
            break;
    }
    wait_done((int) claimed);
    idle_live_ = false;
    mode_ = 0;
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    idle_stop();
    mode_ = mode;
    njobs_ = n_tasks;
    const uint32_t e = begin_batch(n_tasks);
    drain(-1, e);
    wait_done(n_tasks);
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

int ExpertPool::split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int nb, double& gu_share) {
    mjobs_ = jobs;
    nfmt_ = &f;
    bool any_exl3 = exl3_supported(f.gu_type) || stq_pair_supported(f.gu_type) ||
                    exl3_supported(f.d_type) || stq_pair_supported(f.d_type);
    bool any_stq = stq_pair_supported(f.gu_type) || stq_pair_supported(f.d_type);
    for (int e = 0; (!any_exl3 || !any_stq) && e < nb; ++e)
        if (jobs[e].fmt) {
            any_exl3 = any_exl3 || exl3_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->gu_type) ||
                       exl3_supported(jobs[e].fmt->d_type) || stq_pair_supported(jobs[e].fmt->d_type);
            any_stq = any_stq || stq_pair_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->d_type);
        }
    const int threads = active_.load(std::memory_order_relaxed) + 1;
    // ALU-bound STQ/EXL3 on hybrid P+E cores benefits from finer work-stealing slices so P-cores absorb more
    // chunks and E-core stragglers do not stall the per-layer barrier.
    const int tpt = any_exl3 ? 16 : (cpu_avx512_ok() ? kTasksPerThread : kTasksPerThreadAvx2);
    // One batch for the whole layer: an expert's down rows start once its own gate/up rows are done and quantized,
    // so there is no barrier between the three steps and the cores' speed differences cost one tail, not two.
    // The share of tasks follows the share of bytes of the two projections.
    gu_share = (double) f.down_off / (double) (f.down_off + f.d_row * (size_t) f.n_embd);
    fused_n_ = nb;
    fused_tail_ = threads;
    fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / nb)));
    fused_d_parts_ = (std::min)((int) f.n_embd, (std::max)(1, (int) std::lround(tpt * threads * (1.0 - gu_share) / nb)));
    fused_gu_gran_ = 1;
    fused_d_gran_ = 1;
    if (any_exl3) {
        fused_gu_gran_ = (any_stq && f.n_ff % 32 == 0) ? 32 : 16;
        fused_d_gran_ = kExl3Had;
        const int gu_blks = (std::max)(1, (int) f.n_ff / fused_gu_gran_);
        const int d_blks = (std::max)(1, (int) f.n_embd / fused_d_gran_);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, gu_blks);
        // Keep down-proj at 128-row Hadamard block granularity (<=40 blocks) so E-core stragglers never hold 256-512 rows.
        fused_d_parts_ = d_blks;
    }
    if (nb > 0 && nb * (fused_gu_parts_ + fused_d_parts_) > 0xffff) {
        const int cap = (std::max)(2, 0xffff / nb);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, (std::max)(1, cap / 2));
        fused_d_parts_ = (std::min)(fused_d_parts_, (std::max)(1, cap - fused_gu_parts_));
    }
    if (any_exl3) {
        if ((int) exl3_buf_.size() < nb) {
            const size_t prev = exl3_buf_.size();
            exl3_buf_.resize((size_t) nb);
            for (size_t i = prev; i < (size_t) nb; ++i) exl3_buf_[i].reset(new Exl3PoolBuf);
        }
        for (int e = 0; e < nb; ++e) {
            const int nt = (std::min)(jobs[e].nt, MAXT);
            for (int t = 0; t < nt; ++t) {
                exl3_buf_[(size_t) e]->g_state[t].store(0, std::memory_order_relaxed);
                exl3_buf_[(size_t) e]->u_state[t].store(0, std::memory_order_relaxed);
            }
        }
    }
    for (int e = 0; e < nb; ++e) {
        fused_[(size_t) e].gu_left.store(fused_gu_parts_, std::memory_order_relaxed);
        fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    return nb * (fused_gu_parts_ + fused_d_parts_);
}

bool ExpertPool::start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return false;
    // One driver at a time (a pool shared by the split's two tiers): the gate is ours until finish. A layer that runs
    // whole in start ends the batch there, and with it the hold. pend_tasks_ is only written under the gate so a
    // waiting driver never clears an active batch's count before acquiring.
    batch_gate_.acquire();
    pend_tasks_ = 0;
    batch_held_.store(true, std::memory_order_release);
    if (n > kMaxSplitMulti) {
        // the whole layer runs here (no start/finish split), so this is where the host drains its share
        core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
        run_split_multi_native_locked(f, jobs, n);
        batch_held_.store(false, std::memory_order_release);
        batch_gate_.release();
        return false;
    }
    pend_t0_ = std::chrono::steady_clock::now();
    int tasks = split_multi_batch(f, jobs, n, pend_gu_share_);
    idle_stop();
    if (n_groups_ > 0) {
        // each group's share of the rows in its own list, the same parts per expert in each
        const int G = n_groups_;
        group_gu_parts_ = (std::min)((int) f.n_ff / G, (std::max)(1, (fused_gu_parts_ + G - 1) / G));
        group_d_parts_ = (std::min)((int) f.n_embd / G, (std::max)(1, (fused_d_parts_ + G - 1) / G));
        group_tail_ = (std::max)(1, fused_tail_ / G);
        for (int e = 0; e < n; ++e) fused_[(size_t) e].gu_left.store(G * group_gu_parts_, std::memory_order_relaxed);
        const int per = n * (group_gu_parts_ + group_d_parts_);
        tasks = G * per;
        mode_ = 9;
        njobs_ = tasks;
        done_.store(0, std::memory_order_relaxed);
        const uint32_t ep = epoch_.load(std::memory_order_relaxed) + 1;
        head_.store(pack_head(ep, 0, 0), std::memory_order_relaxed);
        for (int g = 0; g < G; ++g) ghead_[g].h.store(pack_head(ep, (uint32_t) per, 0), std::memory_order_release);
        publish();
        pend_epoch_ = ep;
        pend_tasks_ = tasks;
        pend_n_ = n;
        return true;
    }
    mode_ = 8;
    njobs_ = tasks;
    pend_epoch_ = begin_batch(tasks);
    pend_tasks_ = tasks;
    pend_n_ = n;
    return true;
}

void ExpertPool::finish_split_multi_native() {
    // Only the driver whose start_split_multi_native returned true should call finish: pend_tasks_ is read under that
    // hold, and batch_held_ guards against a stray unshared finish releasing nothing.  The timer sits below that
    // check: a stray finish holds nothing and must time nothing.
    if (!batch_held_.load(std::memory_order_acquire)) return;
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    if (pend_tasks_ > 0) {
        drain(-1, pend_epoch_);
        wait_done(pend_tasks_);
        hstate_.store(kIdle, std::memory_order_relaxed);
        hstate_ms_.store(now_ms(), std::memory_order_relaxed);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pend_t0_).count();
        ms_multi_gu += ms * pend_gu_share_;
        ms_multi_down += ms * (1.0 - pend_gu_share_);
        multi_bytes += (int64_t) pend_n_ * (int64_t) nfmt_->bytes;
        mode_ = 0;
        pend_tasks_ = 0;
        if (tune_low_ > 0) tune_step(ms, (double) pend_n_ * (double) nfmt_->bytes);
    }
    if (batch_held_.exchange(false, std::memory_order_acq_rel)) batch_gate_.release();
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool decode) {
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    batch_gate_.acquire();   // one batch at a time, whoever drives the pool
    const auto t0 = std::chrono::steady_clock::now();
    run_split_multi_native_locked(f, jobs, n);
    if (decode && tune_low_ > 0 && n > 0)
        tune_step(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                  (double) n * (double) f.bytes);
    batch_gate_.release();
}

void ExpertPool::run_split_multi_native_locked(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        const auto a = std::chrono::steady_clock::now();
        double gu_share = 0;
        run_phase(8, split_multi_batch(f, jobs + b0, nb, gu_share));
        // the three steps are not timed apart: the batch's time is shared out by the bytes of the two projections
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        ms_multi_gu += ms * gu_share;
        ms_multi_down += ms * (1.0 - gu_share);
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_ = 0;
}

}  // namespace xolotl::kernels::cpu
