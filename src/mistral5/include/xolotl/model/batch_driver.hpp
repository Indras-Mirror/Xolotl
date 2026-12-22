// include/xolotl/model/batch_driver.hpp - decode_batch for any model (docs/architecture/batching.md). A model's session derives
// BatchSession and writes the hooks below: its rows' inputs to the card, the forward of a window of segments, each session's
// logits back and its draws. The driver does the rest: the checks, the segments, each session's head rows, the graph of each
// composition (its first window direct, then captured behind it; the most recently used kept), the order of the streams
// and one sync for the whole batch. A model whose host steers its forward between launches (experts placed by the host
// between per-layer graphs) runs its forward directly every window and keeps its own graphs (batch_captured false); a
// session that cannot batch (batch_ready false) has the batch's windows run in turn.
#pragma once

#include "xolotl/core/graph.hpp"
#include "xolotl/core/window_clock.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/model/batch_window.hpp"
#include "xolotl/model/beside.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xolotl::model {

class BatchSession;

/// Set while a prompt chunk reads beside the batch windows (on another thread): a window of a composition with no graph yet
/// runs as launched and is not captured, since building a graph waits for the work already on the card.
inline std::atomic<bool>& batch_capture_held() {
    static std::atomic<bool> held{false};
    return held;
}

/// A batch window in flight: its segments, its sessions (the leader, whose scratch and stream it runs on, first), their
/// requests and each one's head rows (the last `head[i]` rows of segment i take the head: every row for row_tokens, the
/// last for next_token or logits, none otherwise).
struct BatchView {
    const BatchWindow& w;
    BatchSession* const* ss;
    const DecodeRequest* reqs;
    const int* head;
    int n;
    cudaStream_t stream;
};

/// What every session of one model shares for its batch windows: the graphs by composition. A model keeps one beside its
/// shared forward scratch; sessions that return the same one batch together.
struct BatchShared {
    /// The graphs kept: kGraphsPerSlot a slot, up to kGraphs (what a start charges for them is graph_cap(slots) x a graph's bytes).
    static constexpr size_t kGraphs = 128;
    static constexpr size_t kGraphsPerSlot = 16;
    static constexpr size_t kSeen = 256;
    static constexpr size_t graph_cap(int slots) { return std::min<size_t>(kGraphs, kGraphsPerSlot * (size_t) (slots > 1 ? slots : 1)); }
    /// The start's slot count: every model sets it where it makes its sessions (before the first window).
    void set_slots(int slots) { graphs.set_cap(graph_cap(slots)); }
    GraphLru<core::CapturedGraph> graphs{kGraphs};
    /// `seen` values: a composition's windows so far ran direct once; or its graph found no device memory.
    static constexpr uint8_t kSeenOnce = 1, kGraphless = 2;
    GraphLru<uint8_t> seen{kSeen};
    bool graph_short_noted = false;
};

class BatchSession : public ModelSession {
public:
    Result decode_batch(ModelSession* const* peers, const DecodeRequest* reqs, int n) final {
        if (n == 1) return peers[0]->decode_window(reqs[0]);
        const std::string who = batch_name();
        std::vector<BatchSession*> ss;
        for (int i = 0; i < n; ++i) {
            BatchSession* s = dynamic_cast<BatchSession*>(peers[i]);
            if (s == nullptr || &s->batch_shared() != &batch_shared() || std::find(ss.begin(), ss.end(), s) != ss.end())
                return {Status::Error, who + ": a batch of sessions that are not distinct sessions of this model"};
            ss.push_back(s);
        }
        if (ss[0] != this) return {Status::Error, who + ": a batch runs on its first session"};
        if (std::any_of(ss.begin(), ss.end(), [](const BatchSession* s) { return !s->batch_ready(); })) {
            for (int i = 0; i < n; ++i)
                if (Result r = peers[i]->decode_window(reqs[i]); !r.ok()) return r;
            return {};
        }
        BatchWindow w;
        std::string err;
        if (!w.build(reqs, n, batch_capacity(), batch_context(), err)) return {Status::Error, who + ": " + err};
        const cudaStream_t st = batch_stream();
        // every session readies first (what each queues on its own stream runs side by side), then the shared scratch and
        // the caches are the leader's stream's: whatever another session queued has run
        for (int i = 0; i < n; ++i)
            if (!ss[(size_t) i]->batch_reserve(reqs[i], err)) return {Status::Refused, who + ": " + err};
        for (int i = 1; i < n; ++i) {
            core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // one per sync, not the loop
            if (cudaStreamSynchronize(ss[(size_t) i]->batch_stream()) != cudaSuccess) return {Status::Error, who + ": a session's stream failed"};
        }
        std::vector<int> head((size_t) n, 0);
        for (int i = 0; i < n; ++i) {
            const DecodeRequest& r = reqs[i];
            head[(size_t) i] = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
        }
        const BatchView v{w, ss.data(), reqs, head.data(), n, st};
        GraphLru<core::CapturedGraph>::Key key;
        if (!batch_stage(v, key, err)) return {Status::Error, who + ": " + err};
        struct End {   // every exit after the stage ends the window (batch_end): an early one here, the last after its sync
            BatchSession& s;
            bool open = true;
            ~End() {
                if (open) s.batch_end(std::nullopt);
            }
        } end{*this};
        if (batch_key_per_seg()) {
            for (int i = 0; i < n; ++i)
                key.insert(key.end(), {(uint64_t) (uintptr_t) ss[(size_t) i], (uint64_t) w.segs[(size_t) i].rows, (uint64_t) head[(size_t) i]});
        } else {
            if (batch_key_sessions())
                for (int i = 0; i < n; ++i) key.push_back((uint64_t) (uintptr_t) ss[(size_t) i]);
            key.push_back((uint64_t) w.rows);
        }
        BatchShared& sh = batch_shared();
        if (!batch_captured()) {
            if (!batch_forward(v, err)) {
                {
                    core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // the drain only
                    cudaStreamSynchronize(st);
                }
                return {Status::Error, who + ": " + err};
            }
        } else if (core::CapturedGraph* g = sh.graphs.find(key)) {
            if (!g->launch(st, err)) return {Status::Error, who + ": " + err};
        } else if (uint8_t* seen = sh.seen.find(key); seen == nullptr) {
            sh.seen.insert(std::move(key), uint8_t(BatchShared::kSeenOnce));
            if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
        } else if (*seen == BatchShared::kGraphless || batch_capture_held().load(std::memory_order_relaxed)) {
            if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
        } else {
            // a composition's first window runs as launched, then is captured for the next ones: the graph is built while
            // the card runs the window
            if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
            core::CapturedGraph fresh;
            if (!fresh.begin(st, err)) return {Status::Error, who + ": " + err};
            const auto drop = [&] {   // the stream leaves the capture before the window's end syncs it
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(st, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                cudaGetLastError();
            };
            bool ok = false;
            try {
                ok = batch_forward(v, err);
            } catch (...) {
                drop();
                throw;
            }
            if (!ok) {
                drop();
                return {Status::Error, who + ": " + err};
            }
            if (!fresh.end(st, err)) {
                // the graph's own device memory is what the card is short of: this window ran direct above and the
                // composition keeps running without a graph; any other failure fails the window
                if (fresh.status() != cudaErrorMemoryAllocation) return {Status::Error, who + ": " + err};
                (void) cudaGetLastError();
                err.clear();
                if (!sh.graph_short_noted) {
                    sh.graph_short_noted = true;
                    xolotl::log::warn("xolotl batch", "%s: a window's graph found no device memory: windows of its composition run without one",
                                      who.c_str());
                }
                *seen = BatchShared::kGraphless;
            } else {
                sh.graphs.insert(std::move(key), std::move(fresh));
            }
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
        // each session its rows back, then its draws, all queued; one sync, then the picks
        std::vector<const int32_t*> picks((size_t) n, nullptr);
        const bool together = batch_draw_together(v);
        for (int i = 0; i < n; ++i) {
            ss[(size_t) i]->batch_take(v, i);
            if (!together && head[(size_t) i] > 0 && (picks[(size_t) i] = ss[(size_t) i]->batch_draw(v, i, err)) == nullptr)
                return {Status::Error, who + ": " + err};
        }
        if (together && !batch_draw_all(v, picks.data(), err)) return {Status::Error, who + ": " + err};
        cudaError_t synced = cudaSuccess;
        {
            core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // the window's one sync
            synced = cudaStreamSynchronize(st);
        }
        end.open = false;
        if (!batch_end(synced) || synced != cudaSuccess)
            return {Status::Error, who + (synced == cudaSuccess ? ": the window was stopped" : ": the batch window failed")};
        for (int i = 0; i < n; ++i) {
            const DecodeRequest& r = reqs[i];
            const int h = head[(size_t) i];
            if (h == 0) continue;
            if (r.row_tokens) std::copy(picks[(size_t) i], picks[(size_t) i] + h, r.row_tokens);
            if (r.next_token) *r.next_token = picks[(size_t) i][h - 1];
        }
        return {};
    }

    bool split_pipeline_capable() const override { return batch_stage0_capable() && !batch_captured() && batch_ready(); }

    Result decode_batch_stage0(ModelSession* const* peers, const DecodeRequest* reqs, int n) final {
        if (n < 1) return {Status::Error, std::string(batch_name()) + ": empty split pipeline batch"};
        const std::string who = batch_name();
        if (!batch_stage0_capable() || batch_captured()) return {Status::NotImplemented, who + ": split pipeline not supported"};
        std::vector<BatchSession*> ss;
        ss.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            BatchSession* s = dynamic_cast<BatchSession*>(peers[i]);
            if (s == nullptr || &s->batch_shared() != &batch_shared() || std::find(ss.begin(), ss.end(), s) != ss.end())
                return {Status::Error, who + ": a batch of sessions that are not distinct sessions of this model"};
            ss.push_back(s);
        }
        if (ss[0] != this) return {Status::Error, who + ": a batch runs on its first session"};
        if (std::any_of(ss.begin(), ss.end(), [](const BatchSession* s) { return !s->batch_ready(); }))
            return {Status::NotImplemented, who + ": session not ready for split pipeline"};
        BatchWindow w;
        std::string err;
        if (!w.build(reqs, n, batch_capacity(), batch_context(), err)) return {Status::Error, who + ": " + err};
        const cudaStream_t st0 = batch_stream_stage0();
        for (int i = 0; i < n; ++i)
            if (!ss[(size_t) i]->batch_reserve_stage0(reqs[i], err)) return {Status::Refused, who + ": " + err};
        for (int i = 1; i < n; ++i)
            if (cudaStreamSynchronize(ss[(size_t) i]->batch_stream_stage0()) != cudaSuccess)
                return {Status::Error, who + ": a session's stream failed"};
        std::vector<int> head((size_t) n, 0);
        for (int i = 0; i < n; ++i) {
            const DecodeRequest& r = reqs[i];
            head[(size_t) i] = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
        }
        const BatchView v0{w, ss.data(), reqs, head.data(), n, st0};
        GraphLru<core::CapturedGraph>::Key key;
        if (!batch_stage(v0, key, err)) return {Status::Error, who + ": " + err};
        if (!batch_forward_stage0(v0, err)) {
            cudaStreamSynchronize(st0);
            return {Status::Error, who + ": " + err};
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
        split_stage_.w = std::move(w);
        split_stage_.ss = std::move(ss);
        split_stage_.head = std::move(head);
        split_stage_.active = true;
        return {};
    }

    Result decode_batch_stage1(ModelSession* const* peers, const DecodeRequest* reqs, int n) final {
        const std::string who = batch_name();
        if (!split_stage_.active || (int) split_stage_.ss.size() != n)
            return {Status::Error, who + ": stage 1 called without a matching stage 0"};
        for (int i = 0; i < n; ++i)
            if (split_stage_.ss[(size_t) i] != peers[i])
                return {Status::Error, who + ": stage 1 sessions do not match stage 0"};
        split_stage_.active = false;
        std::string err;
        const cudaStream_t st1 = batch_stream_stage1();
        struct End {
            BatchSession& s;
            bool open = true;
            ~End() {
                if (open) s.batch_end(std::nullopt);
            }
        } end{*this};
        for (int i = 0; i < n; ++i)
            if (!split_stage_.ss[(size_t) i]->batch_reserve_stage1(reqs[i], err)) return {Status::Refused, who + ": " + err};
        for (int i = 1; i < n; ++i)
            if (cudaStreamSynchronize(split_stage_.ss[(size_t) i]->batch_stream_stage1()) != cudaSuccess)
                return {Status::Error, who + ": a session's stage-1 stream failed"};
        const BatchView v1{split_stage_.w, split_stage_.ss.data(), reqs, split_stage_.head.data(), n, st1};
        if (!batch_forward_stage1(v1, err)) {
            cudaStreamSynchronize(st1);
            return {Status::Error, who + ": " + err};
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
        std::vector<const int32_t*> picks((size_t) n, nullptr);
        for (int i = 0; i < n; ++i) {
            split_stage_.ss[(size_t) i]->batch_take(v1, i);
            if (split_stage_.head[(size_t) i] > 0 &&
                (picks[(size_t) i] = split_stage_.ss[(size_t) i]->batch_draw(v1, i, err)) == nullptr)
                return {Status::Error, who + ": " + err};
        }
        const cudaError_t synced = cudaStreamSynchronize(st1);
        end.open = false;
        if (!batch_end(synced) || synced != cudaSuccess)
            return {Status::Error, who + (synced == cudaSuccess ? ": the window was stopped" : ": the batch window failed")};
        for (int i = 0; i < n; ++i) {
            const DecodeRequest& r = reqs[i];
            const int h = split_stage_.head[(size_t) i];
            if (h == 0) continue;
            if (r.row_tokens) std::copy(picks[(size_t) i], picks[(size_t) i] + h, r.row_tokens);
            if (r.next_token) *r.next_token = picks[(size_t) i][h - 1];
        }
        return {};
    }

protected:
    // ---- the hooks a model writes (docs/architecture/batching.md, "Adding batching to a model")

    /// The error messages' prefix: the model's name.
    virtual const char* batch_name() const = 0;
    /// The positions a session holds.
    virtual int64_t batch_context() const = 0;
    /// The model's shared batch state (the same object for every session of one model).
    virtual BatchShared& batch_shared() = 0;
    /// The stream this session's work runs on; a batch runs on its leader's.
    virtual cudaStream_t batch_stream() const = 0;
    /// Room for the request's positions in this session's caches, and whatever the session queues on its own stream before
    /// a window (the last window's commit); every session's runs before the driver waits on any (false: the batch is
    /// refused).
    virtual bool batch_reserve(const DecodeRequest& r, std::string& err) = 0;
    /// On the leader: every row's token and position to the card, outside the graph (v.w.tokens, v.w.positions). `key`
    /// takes whatever else the forward's launches depend on (a launch bound); the driver adds the composition.
    virtual bool batch_stage(const BatchView& v, GraphLru<core::CapturedGraph>::Key& key, std::string& err) = 0;
    /// On the leader: every row through the layers on the shared scratch, each segment's stateful kernels reading and
    /// writing v.ss[i]'s state, then the head over at least each segment's head rows, and whatever per-segment state the
    /// window leaves (a drafter's context). Launches only while batch_captured(): a composition's first window runs it
    /// twice, as launched and then captured. False with `err`: the window failed (the driver drains the stream and reports
    /// it).
    virtual bool batch_forward(const BatchView& v, std::string& err) = 0;
    /// True: batch_forward only launches and the driver captures a graph per composition. False: the host steers the
    /// forward (it reads results between launches), so the driver runs it directly every window and the model keeps its
    /// own graphs of the stretches between.
    virtual bool batch_captured() const { return true; }
    /// False when batch_forward's launches depend only on the total row count (segment boundaries read from device memory).
    virtual bool batch_key_per_seg() const { return true; }
    /// False when batch_forward's launches do not bake any session pointers (every session address read from device memory).
    virtual bool batch_key_sessions() const { return true; }
    /// False while this session holds state its batch path does not cover: the batch's windows run in turn.
    virtual bool batch_ready() const { return true; }
    /// On session i, queued on v.stream: segment i's head rows into its own logits (what row_logprobs, copy_logits and
    /// resample_row read next), its r.logits, and its host bookkeeping (history).
    virtual void batch_take(const BatchView& v, int i) = 0;
    /// On session i, queued on v.stream: its draws of its head rows with its own sampler; the host array of the picks it
    /// returns is read after the batch's sync (null with `err`: the draw failed).
    virtual const int32_t* batch_draw(const BatchView& v, int i, std::string& err) = 0;
    /// On the leader, a host check before the window's takes: true when batch_draw_all draws every session's pick of this
    /// window in one call. The default is false: each session draws on its own right after its take.
    virtual bool batch_draw_together(const BatchView&) { return false; }
    /// On the leader, after every session's batch_take, queued on v.stream: every session's draw in one call. Sets picks[i]
    /// to the host array of session i's picks (read after the batch's sync); false with `err` set: the draw failed.
    virtual bool batch_draw_all(const BatchView&, const int32_t**, std::string&) { return false; }
    /// On the leader, once on every exit after a successful batch_stage: `synced` holds the status of the batch's stream
    /// sync after every take and draw, and is empty on an earlier exit. False: the window was stopped and nothing of it
    /// is taken.
    virtual bool batch_end(std::optional<cudaError_t> synced) { return synced == cudaSuccess; }

    // ---- optional 2-card split-pipeline hooks (host-steered split models)
    virtual bool batch_stage0_capable() const { return false; }
    virtual cudaStream_t batch_stream_stage0() const { return batch_stream(); }
    virtual cudaStream_t batch_stream_stage1() const { return batch_stream(); }
    virtual bool batch_reserve_stage0(const DecodeRequest& r, std::string& err) { return batch_reserve(r, err); }
    virtual bool batch_reserve_stage1(const DecodeRequest&, std::string&) { return true; }
    virtual bool batch_forward_stage0(const BatchView&, std::string&) { return false; }
    virtual bool batch_forward_stage1(const BatchView&, std::string&) { return false; }

private:
    struct SplitStageState {
        bool active = false;
        BatchWindow w;
        std::vector<BatchSession*> ss;
        std::vector<int> head;
    } split_stage_;
};

}  // namespace xolotl::model
