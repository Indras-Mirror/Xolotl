// src/model/batch_check.cpp - the batch conformance check (batch_check.hpp): solo windows against the same windows batched.
#include "basalt/model/batch_check.hpp"
#include "basalt/model/beside.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>

namespace basalt::model {

namespace {

struct Win {
    std::vector<int32_t> tokens, picks;
    std::vector<float> logits;
    DecodeRequest req() {
        DecodeRequest r;
        r.tokens = tokens.data();
        r.n_tokens = (int) tokens.size();
        r.row_tokens = picks.data();
        r.logits = logits.data();
        return r;
    }
};

}  // namespace

namespace {

struct WinRec {
    std::vector<int32_t> tokens, picks;   ///< the window's rows and the pick after each
    uint64_t sum = 0;                     ///< FNV-1a of the window's logits buffer, bit for bit
    int64_t pos = 0;
};

uint64_t logits_sum(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

}  // namespace

std::string BatchCheck::summary() const {
    return "batch check: " + std::to_string(compared) + " windows compared, " + std::to_string(differ) + " differ, " +
           std::to_string(unstable) + " not repeatable alone, " + std::to_string(staged_differ) +
           " differ in the staged pass, " + std::to_string(overlap_differ) + " differ in the overlapped pass, " +
           std::to_string(control_differ) + " differ in the control pass: " +
           (failed() ? "FAILED" : "PASSED") + "\n";
}

Result check_batch(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, BatchCheck& out) {
    if (n < 2) return {Status::Error, "the batch check needs at least two sessions (--max-running 2)"};
    const int cap = ss[0]->batch_rows();
    if (cap <= 0) return {Status::Error, "this model's sessions do not batch (batch_rows 0)"};
    const int skip = 7;
    if ((int64_t) prompt.size() < (int64_t) skip * n + 8) return {Status::Error, "the batch check needs a longer prompt"};
    for (int i = 0; i < n; ++i)
        if (Result r = ss[i]->kv_back((int64_t) prompt.size() + steps * 4 + 64); !r.ok() || !(r = ss[i]->prepare()).ok()) return r;
    // A session's state moves with every window it runs (history a drafter or a recurrent layer keeps), so a window can only
    // be compared with one that had the same history: each session's windows are fixed by its own index, run alone from a
    // fresh start (a prompt read from position 0, as a request starts) and then again in company from a fresh start.
    const auto rows_of = [&](int i, int k) { return 1 + (k + i) % 3; };
    std::vector<std::vector<int>> orders;   // which sessions batch, the leader first
    std::vector<int> all((size_t) n);
    for (int i = 0; i < n; ++i) all[(size_t) i] = i;
    orders.push_back(all);
    std::reverse(all.begin(), all.end());
    orders.push_back(all);
    for (int i = 0; i + 1 < n; ++i) orders.push_back({i, i + 1});
    // the plan: each round, each order, the sessions that fit the cap, each with its next window
    struct Part {
        int session, k;
    };
    struct Call {
        int round;
        std::vector<Part> parts;
    };
    std::vector<Call> plan;
    std::vector<int> count((size_t) n, 0);
    for (int round = 0; round < steps; ++round)
        for (const std::vector<int>& order : orders) {
            Call c;
            c.round = round;
            int sum = 0;
            for (int i : order) {
                const int r = rows_of(i, count[(size_t) i]);
                if (sum + r > cap) continue;
                sum += r;
                c.parts.push_back({i, count[(size_t) i]++});
            }
            if (c.parts.size() < 2) {   // (a lone window is not a batch: its session's window index does not advance)
                for (const Part& p : c.parts) --count[(size_t) p.session];
                continue;
            }
            plan.push_back(std::move(c));
        }
    const auto read_prompt = [&](int i, std::vector<int32_t>& seq) -> Result {
        seq.assign(prompt.begin() + (ptrdiff_t) i * skip, prompt.end());
        PrefillRequest p;
        p.tokens = seq.data();
        p.n_tokens = (int) seq.size() - 1;
        p.total_tokens = p.n_tokens;
        Result r = ss[i]->prefill_chunk(p);
        ss[i]->end_prompt();
        return r;
    };
    // each session alone, twice from a fresh start: the reference windows, and proof the session repeats itself alone
    std::vector<std::vector<WinRec>> ref((size_t) n);
    for (int i = 0; i < n; ++i) {
        std::vector<WinRec> pass[2];
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<int32_t> seq;
            if (Result r = read_prompt(i, seq); !r.ok()) return r;
            for (int k = 0; k < count[(size_t) i]; ++k) {
                WinRec w;
                w.tokens.push_back(seq.back());
                for (int j = 1; j < rows_of(i, k); ++j) w.tokens.push_back(prompt[(size_t) (k * 5 + j * 3 + i) % prompt.size()]);
                w.picks.assign(w.tokens.size(), -1);
                w.pos = (int64_t) seq.size() - 1;
                std::vector<float> logits(w.tokens.size() * (size_t) n_vocab, 0.f);   // room for every row: a model may write them all
                DecodeRequest r;
                r.tokens = w.tokens.data();
                r.n_tokens = (int) w.tokens.size();
                r.pos = w.pos;
                r.row_tokens = w.picks.data();
                r.logits = logits.data();
                if (Result e = ss[i]->decode_window(r); !e.ok()) return e;
                ModelSession* self = ss[i];
                const int one = 1;   // keeps its first pick, as a verify that rejects the drafts does
                if (Result e = ss[i]->decode_kept(&self, &one, 1); !e.ok()) return e;
                w.sum = logits_sum(logits);
                seq.push_back(w.picks[0]);
                pass[rep].push_back(std::move(w));
            }
        }
        int bad = 0, first = -1;
        for (size_t k = 0; k < pass[0].size(); ++k)
            if (pass[0][k].picks != pass[1][k].picks || pass[0][k].sum != pass[1][k].sum) {
                ++bad;
                if (first < 0) first = (int) k;
            }
        if (bad) {
            out.unstable += bad;
            out.report += "session " + std::to_string(i) + " alone, twice from a fresh start: " + std::to_string(bad) + " of " +
                          std::to_string(pass[0].size()) + " windows differ (first: window " + std::to_string(first) +
                          "); a model whose routed experts compute differently by where they run (cache contents, history) is not "
                          "bitwise repeatable, and batch identity holds only with every expert on one side\n";
        }
        ref[(size_t) i] = std::move(pass[0]);
    }
    // A company pass: all sessions read the prompt from their starts (a fresh start), then the planned calls run in order. Each
    // window's picks and logits hash are kept in call order, so later passes compare bitwise with this one. vs_alone: this is the
    // company pass compared with the solo windows (per-call lines, the solo rule). staged: each call runs as stage 0 then stage 1.
    struct Pass {
        std::vector<std::vector<int32_t>> picks;
        std::vector<uint64_t> sums;
        std::vector<std::string> name;   ///< "round R session S:window K" of each window
        int compared = 0, differ = 0;
        std::string first;               ///< the first differing window's name, or empty
    };
    const auto company = [&](bool staged, bool vs_alone, Pass& ps) -> Result {
        std::vector<std::vector<int32_t>> seq((size_t) n);
        for (int i = 0; i < n; ++i)
            if (Result r = read_prompt(i, seq[(size_t) i]); !r.ok()) return r;
        for (const Call& c : plan) {
            std::vector<std::vector<int32_t>> picks;
            std::vector<std::vector<float>> logits;
            std::vector<DecodeRequest> reqs;
            std::vector<ModelSession*> peers;
            for (const Part& p : c.parts) {
                const WinRec& w = ref[(size_t) p.session][(size_t) p.k];
                picks.emplace_back(w.tokens.size(), -1);
                logits.emplace_back(w.tokens.size() * (size_t) n_vocab, 0.f);
                DecodeRequest r;
                r.tokens = w.tokens.data();
                r.n_tokens = (int) w.tokens.size();
                r.pos = w.pos;
                r.row_tokens = picks.back().data();
                r.logits = logits.back().data();
                reqs.push_back(r);
                peers.push_back(ss[p.session]);
            }
            if (staged) {
                if (Result e = peers[0]->decode_batch_stage0(peers.data(), reqs.data(), (int) peers.size()); !e.ok()) return e;
                if (Result e = peers[0]->decode_batch_stage1(peers.data(), reqs.data(), (int) peers.size()); !e.ok()) return e;
            } else if (Result e = peers[0]->decode_batch(peers.data(), reqs.data(), (int) peers.size()); !e.ok()) {
                return e;
            }
            const std::vector<int> ones(peers.size(), 1);
            if (Result e = peers[0]->decode_kept(peers.data(), ones.data(), (int) peers.size()); !e.ok()) return e;
            std::string line = "round " + std::to_string(c.round) + ", session:window x rows:";
            int bad = 0;
            for (size_t k = 0; k < c.parts.size(); ++k) {
                const Part& p = c.parts[k];
                const WinRec& w = ref[(size_t) p.session][(size_t) p.k];
                const std::string name = "round " + std::to_string(c.round) + " session " + std::to_string(p.session) + ":window " +
                                         std::to_string(p.k);
                line += " " + std::to_string(p.session) + ":" + std::to_string(p.k) + "x" + std::to_string(w.tokens.size());
                ps.picks.push_back(picks[k]);
                ps.sums.push_back(logits_sum(logits[k]));
                ps.name.push_back(name);
                if (!vs_alone) continue;
                ++out.compared;
                ++ps.compared;
                if (picks[k] != w.picks || logits_sum(logits[k]) != w.sum) {
                    ++bad;
                    ++out.differ;
                    ++ps.differ;
                    if (ps.first.empty()) ps.first = name;
                    line += std::string("(DIFFERS: ") + (picks[k] != w.picks ? "picks" : "logits only") + ")";
                }
            }
            if (vs_alone) out.report += line + (bad ? ": DIFFERS\n" : ": identical\n");
        }
        return {};
    };
    // the passes after the solo comparison: each compared bitwise with the company pass, window by window
    const auto compare = [](const Pass& base, Pass& other) {
        for (size_t k = 0; k < base.picks.size() && k < other.picks.size(); ++k) {
            ++other.compared;
            if (base.picks[k] != other.picks[k] || base.sums[k] != other.sums[k]) {
                ++other.differ;
                if (other.first.empty()) other.first = base.name[k];
            }
        }
    };
    const auto pass_line = [](const char* what, const Pass& p) {
        return std::string(what) + ": " + std::to_string(p.compared) + " windows compared, " + std::to_string(p.differ) +
               " differ, first differing window: " + (p.first.empty() ? std::string("none") : p.first) + "\n";
    };
    Pass company_p, control_p, staged_p;
    if (Result r = company(false, true, company_p); !r.ok()) return r;
    out.report += pass_line("company pass", company_p);
    // control: the same company pass again, from a fresh start; must be bitwise the first one
    if (Result r = company(false, false, control_p); !r.ok()) return r;
    compare(company_p, control_p);
    out.control_differ = control_p.differ;
    out.report += pass_line("control pass (company again)", control_p);
    // staged: the same company windows through the two split-pipeline stages; must be bitwise the company pass
    if (ss[0]->split_pipeline_capable()) {
        if (Result r = company(true, false, staged_p); !r.ok()) return r;
        compare(company_p, staged_p);
        out.staged_differ = staged_p.differ;
        out.report += pass_line("staged pass (stage 0 then stage 1 per call)", staged_p);
    } else {
        out.report += "staged pass: not run (the sessions have no split pipeline)\n";
    }
    // overlapped: two groups of sessions that share none take turns ({0,1} and {2,3}, then {0} and {1}), each session with its
    // next alone window. A call's stage 0 runs here while the call before it runs its stage 1 on a second thread, then that
    // call's kept rows are taken: the serve scheduler's order. Every window must be bitwise the session's alone window.
    if (ss[0]->split_pipeline_capable() && ss[0]->split_pipeline_overlap_check()) {
        struct Job {
            std::vector<Part> parts;
            std::vector<std::vector<int32_t>> picks;
            std::vector<std::vector<float>> logits;
            std::vector<DecodeRequest> reqs;
            std::vector<ModelSession*> peers;
            Result res;
        };
        std::vector<std::unique_ptr<Job>> jobs;
        std::vector<int> used((size_t) n, 0);
        const auto room = [&](const std::vector<int>& g) {
            return std::all_of(g.begin(), g.end(), [&](int i) { return used[(size_t) i] < count[(size_t) i]; });
        };
        const auto add = [&](const std::vector<int>& g) {
            auto j = std::make_unique<Job>();
            for (int i : g) j->parts.push_back({i, used[(size_t) i]++});
            jobs.push_back(std::move(j));
        };
        if (n >= 4 && cap >= 6) {   // (a window holds at most 3 rows)
            const std::vector<int> a{0, 1}, b{2, 3};
            const int half = std::min(std::min(count[0], count[1]), std::min(count[2], count[3])) / 2;
            for (int k = 0; k < half && room(a) && room(b); ++k) {
                add(a);
                add(b);
            }
        }
        if (cap >= 3) {
            const std::vector<int> a{0}, b{1};
            while (room(a) && room(b)) {
                add(a);
                add(b);
            }
        }
        Pass ps;
        const auto fill = [&](Job& j) {   // the call's buffers (made late and dropped early: a row's logits are large)
            for (const Part& p : j.parts) {
                const WinRec& w = ref[(size_t) p.session][(size_t) p.k];
                j.picks.emplace_back(w.tokens.size(), -1);
                j.logits.emplace_back(w.tokens.size() * (size_t) n_vocab, 0.f);
                DecodeRequest r;
                r.tokens = w.tokens.data();
                r.n_tokens = (int) w.tokens.size();
                r.pos = w.pos;
                r.row_tokens = j.picks.back().data();
                r.logits = j.logits.back().data();
                j.reqs.push_back(r);
                j.peers.push_back(ss[p.session]);
            }
        };
        const auto finish = [&](Job& j) -> Result {   // after its stage 1 was joined: the kept rows, then the comparison
            if (!j.res.ok()) return j.res;
            const std::vector<int> ones(j.peers.size(), 1);
            if (Result e = j.peers[0]->decode_kept(j.peers.data(), ones.data(), (int) j.peers.size()); !e.ok()) return e;
            for (size_t k = 0; k < j.parts.size(); ++k) {
                const Part& p = j.parts[k];
                const WinRec& w = ref[(size_t) p.session][(size_t) p.k];
                ++ps.compared;
                if (j.picks[k] != w.picks || logits_sum(j.logits[k]) != w.sum) {
                    ++ps.differ;
                    if (ps.first.empty()) ps.first = "session " + std::to_string(p.session) + ":window " + std::to_string(p.k);
                }
            }
            return {};
        };
        if (jobs.size() >= 2) {
            std::vector<std::vector<int32_t>> seq((size_t) n);
            for (int i = 0; i < n; ++i)
                if (Result r = read_prompt(i, seq[(size_t) i]); !r.ok()) return r;
            std::thread th;
            for (size_t j = 0; j < jobs.size(); ++j) {
                Job& cur = *jobs[j];
                fill(cur);
                const Result r0 = cur.peers[0]->decode_batch_stage0(cur.peers.data(), cur.reqs.data(), (int) cur.peers.size());
                if (th.joinable()) th.join();   // (joined before any return below)
                if (j > 0) {
                    if (Result e = finish(*jobs[j - 1]); !e.ok()) return e;
                    jobs[j - 1].reset();
                }
                if (!r0.ok()) return r0;
                Job* const cj = &cur;
                th = std::thread([cj] {
                    cj->res = cj->peers[0]->decode_batch_stage1(cj->peers.data(), cj->reqs.data(), (int) cj->peers.size());
                });
            }
            th.join();
            if (Result e = finish(*jobs.back()); !e.ok()) return e;
            out.overlap_differ = ps.differ;
            out.report += pass_line("overlapped pass (stage 0 beside the call before's stage 1)", ps);
        } else {
            out.report += "overlapped pass: not run (too few windows or rows)\n";
        }
    }
    return {};
}

Result check_mixed(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int64_t n_vocab, BatchCheck& out) {
    if (n < 3) return {Status::Error, "the mixed-step check needs at least three sessions (--max-running 3)"};
    const int cap = ss[0]->batch_rows();
    const int chunk = ss[0]->prefill_window_rows();
    if (cap <= 0 || chunk <= 0) return {Status::Error, "this model's sessions do not batch or read no prompt chunks"};
    const int skip = 7;
    if ((int64_t) prompt.size() < (int64_t) skip * n + 8) return {Status::Error, "the mixed-step check needs a longer prompt"};
    for (int i = 0; i < n; ++i)
        if (Result r = ss[i]->kv_back((int64_t) prompt.size() + 256); !r.ok() || !(r = ss[i]->prepare()).ok()) return r;
    // the long prompt: two and a half chunks and a few rows, so its read ends in a part chunk
    std::vector<int32_t> lp;
    while ((int) lp.size() < 2 * chunk + chunk / 2 + 3) lp.insert(lp.end(), prompt.begin(), prompt.end());
    lp.resize((size_t) (2 * chunk + chunk / 2 + 3));
    const auto read_long = [&](ModelSession* s, const std::function<void()>& beside) -> Result {
        Result res;
        std::atomic<bool> done{false};
        std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
            for (int64_t at = 0; at < (int64_t) lp.size() - 1 && res.ok();) {   // chunk by chunk, as a batch admission reads
                const int64_t end = std::min<int64_t>((int64_t) lp.size() - 1, (at / chunk + 1) * chunk);
                PrefillRequest p;
                p.tokens = lp.data() + at;
                p.n_tokens = (int) (end - at);
                p.pos = at;
                p.total_tokens = (int) ((int64_t) lp.size() - 1 - at);
                p.more = end < (int64_t) lp.size() - 1;
                p.beside = beside != nullptr;
                res = s->prefill_chunk(p);
                at = end;
            }
            done.store(true);
        });
        while (!done.load()) {
            if (beside) beside();
            else std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        worker.join();
        if (res.ok()) s->end_prompt();
        return res;
    };
    const auto first_window = [&](ModelSession* s, Win& w) -> Result {
        w.tokens = {lp.back()};
        w.picks.assign(1, -1);
        w.logits.assign((size_t) n_vocab, 0.f);
        DecodeRequest r = w.req();
        r.pos = (int64_t) lp.size() - 1;
        return s->decode_window(r);
    };
    basalt::model::beside_credit().store(INT64_MAX / 2);   // the check's rounds run beside the chunks unpaced
    if (Result r = read_long(ss[0], nullptr); !r.ok()) return r;
    Win alone;
    if (Result r = first_window(ss[0], alone); !r.ok()) return r;
    std::vector<std::vector<int32_t>> seq((size_t) n);
    for (int i = 1; i < n; ++i) {
        std::vector<int32_t>& s = seq[(size_t) i];
        s.assign(prompt.begin() + (ptrdiff_t) i * skip, prompt.end());
        PrefillRequest p;
        p.tokens = s.data();
        p.n_tokens = (int) s.size() - 1;
        p.total_tokens = p.n_tokens;
        if (Result r = ss[i]->prefill_chunk(p); !r.ok()) return r;
        ss[i]->end_prompt();
    }
    const auto same = [&](const Win& a, const Win& b) {
        return a.picks == b.picks && std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
    };
    Result failed;
    int round = 0, beside_rounds = 0;
    const auto rounds = [&] {   // the other sessions' windows alone, then batched, then each keeps its first pick
        if (!failed.ok()) return;
        std::vector<Win> solo, batch;
        std::vector<DecodeRequest> reqs;
        std::vector<ModelSession*> peers;
        int sum = 0;
        for (int i = 1; i < n; ++i) {
            const int rows = std::min(1 + (round + i) % 3, cap - sum - (n - 1 - i));
            if (rows < 1) break;
            sum += rows;
            const std::vector<int32_t>& s = seq[(size_t) i];
            Win w;
            w.tokens.push_back(s.back());
            for (int j = 1; j < rows; ++j) w.tokens.push_back(prompt[(size_t) (round * 5 + j * 3 + i) % prompt.size()]);
            w.picks.assign((size_t) rows, -1);
            w.logits.assign((size_t) rows * (size_t) n_vocab, 0.f);
            batch.push_back(w);
            solo.push_back(w);
            DecodeRequest r = solo.back().req();
            r.pos = (int64_t) s.size() - 1;
            if (Result e = ss[i]->decode_window(r); !e.ok()) { failed = e; return; }
            peers.push_back(ss[i]);
        }
        for (size_t k = 0; k < peers.size(); ++k) {
            DecodeRequest r = batch[k].req();
            r.pos = (int64_t) seq[k + 1].size() - 1;
            reqs.push_back(r);
        }
        if (Result e = peers[0]->decode_batch(peers.data(), reqs.data(), (int) peers.size()); !e.ok()) { failed = e; return; }
        const std::vector<int> ones(peers.size(), 1);
        if (Result e = peers[0]->decode_kept(peers.data(), ones.data(), (int) peers.size()); !e.ok()) { failed = e; return; }
        int bad = 0;
        for (size_t k = 0; k < peers.size(); ++k) {
            ++out.compared;
            if (!same(solo[k], batch[k])) {
                ++bad;
                ++out.differ;
            }
            seq[k + 1].push_back(solo[k].picks[0]);
        }
        if (bad) out.report += "mixed round " + std::to_string(round) + ": " + std::to_string(bad) + " windows DIFFER\n";
        ++round;
        ++beside_rounds;
    };
    if (Result r = read_long(ss[0], rounds); !r.ok()) return r;
    if (!failed.ok()) return failed;
    Win mixed;
    if (Result r = first_window(ss[0], mixed); !r.ok()) return r;
    ++out.compared;
    const bool ok = same(alone, mixed);
    if (!ok) ++out.differ;
    out.report += "mixed: a prompt of " + std::to_string(lp.size()) + " tokens read beside " + std::to_string(beside_rounds) +
                  " rounds of " + std::to_string(n - 1) + " sessions; its first window " + (ok ? "identical" : "DIFFERS") +
                  " to the read alone\n";
    if (beside_rounds == 0) return {Status::Error, "the mixed-step check ran no round beside the prompt read"};
    return {};
}

}  // namespace basalt::model
