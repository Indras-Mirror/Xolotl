// src/models/qwen4exp/decode/mtp/slot_check.cpp - draft_slots' check mode (--exp mtp_slot_pass 2 and up): the passes
// run as a shadow beside the slot-by-slot reference from the same start and are compared with it; the fault modes plant
// a fault the check must count.
#include "common.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace xolotl::core {

using namespace mtp_detail;

bool MtpDrafter::slot_check(const SlotDraft* s0, int n, std::string& err, int mode) {
    // The passes (the shadow: their outputs into copies, no PLE rows, no launch hook) from a start in which every cell
    // either path may write holds a pattern, then draft_seq slot by slot (the reference, which the run goes on from)
    // from the untouched start.  The shadow's pages must equal its start with the cells the reference wrote taken from
    // the reference (a cell one path leaves unwritten differs); the reference's must equal the untouched start outside
    // the cells it wrote.  mode 2: every other round on the head's tier 1 (forced before both paths); 3-6: a planted
    // fault, counted with the ones the check catches (5 and 6 with every slot's threshold 0, the host's the slots' and
    // every cap the chain's limit on both paths, so every slot reaches the first chain step; 6 stops the drafter).
    // Every third round the passes take three slots each.
    static uint64_t checked = 0;
    const uint64_t round_no = checked++;
    if (mode == 2 && (round_no & 1) != 0) tier2_recent_ = std::max(tier2_recent_, n);
    int fault = mode >= 3 ? mode : 0;
    check_mode_ = mode;
    planted_failure_ = false;
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    // a round in which the fault cannot be planted is counted and said once
    auto unplanted = [&](const char* why) {
        ++check_fault_[0];
        static bool said = false;
        if (!said) xolotl::log::warn("xolotl mtp", "slot pass check: fault %d not planted (%s)", fault, why);
        said = true;
    };
    std::vector<SlotDraft> sv(s0, s0 + n);
    if (fault >= 5) {
        for (SlotDraft& d : sv) { d.cum_th = 0.0f; d.cap = 0; }
        const char* why = max_steps < 2 ? "no chain step" : !chains_ok(sv.data(), n) ? "the passes do not take the chains" : nullptr;
        if (why != nullptr) {   // the round unfaulted
            unplanted(why);
            sv.assign(s0, s0 + n);
            fault = 0;
        }
    }
    // 5 and 6: the host waits by the slots' threshold too, so that both paths chain alike whichever graphs they run
    struct HostTh {
        float& th;
        const float was;
        ~HostTh() { th = was; }
    } host_back{host_th_, host_th_};
    if (fault >= 5) host_th_ = -1.0f;
    const SlotDraft* s = sv.data();
    const xolotl::kernels::QsaShapes sh = shapes_of(*g_);
    const int64_t ps = sh.page_size, heads = sh.n_head_kv;
    struct Pg { int id; int64_t page; };   // a store's page by its cell index / ps
    struct Span { int id; int64_t lo, hi; };   // cells [lo, hi) either path may write
    std::vector<Pg> pgs;
    std::vector<Span> spans, deferred((size_t) n);
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        const int cap = d.cap > 0 ? std::min(max_steps, d.cap) : max_steps;
        const int64_t ke = kept_end(d.id), c0 = ke >= 0 ? pend_cell0_[(size_t) d.id] : d.p;
        deferred[(size_t) i] = {d.id, c0, ke >= 0 ? ke : c0};
        if (ke >= 0) spans.push_back({d.id, c0, ke});   // the deferred rows
        spans.push_back({d.id, d.p, d.p + d.T});        // the window
        if (cap > 1) spans.push_back({d.id, d.p + d.a + 1, d.p + d.a + cap});   // the chain's steps
        const int64_t hi = std::max({ke, d.p + d.T, d.p + d.a + cap});
        for (int64_t pg = std::min(c0, d.p) / ps; pg <= (hi - 1) / ps; ++pg) pgs.push_back({d.id, pg});
    }
    size_t pb = 0, at_arr[4] = {};
    for (int a = 0; a < 4; ++a) { at_arr[a] = pb; pb += (size_t) view_pb_[a]; }
    auto page_of = [&](int id, int64_t pg) {
        for (size_t k = 0; k < pgs.size(); ++k)
            if (pgs[k].id == id && pgs[k].page == pg) return k;
        return pgs.size();
    };
    auto pages = [&](std::vector<uint8_t>& img, bool write) {   // on cs_, drained before anything reads them
        img.resize(pgs.size() * pb);
        for (size_t k = 0; k < pgs.size(); ++k)
            for (int a = 0; a < 4; ++a) {
                uint8_t* dev = store_at(pgs[k].id, a, pgs[k].page % store_ring_[(size_t) pgs[k].id]);
                uint8_t* host = img.data() + k * pb + at_arr[a];
                if (cudaMemcpyAsync(write ? dev : host, write ? host : dev, (size_t) view_pb_[a],
                                    write ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, cs_) != cudaSuccess)
                    return false;
            }
        return cudaStreamSynchronize(cs_) == cudaSuccess;
    };
    // what a reader of the drafter sees after the round: the mapped picks and their probabilities, the round record
    // with its rule and cap, the chain's steps, where draft_more stops, the device's pick
    auto pub = [&](std::vector<int32_t>& v) {
        v.clear();
        int valid = 0;
        for (int j = 0; j < max_steps; ++j) {
            const int32_t t = ((volatile int32_t*) h_out_)[j];
            v.push_back(t);
            if (t >= 0 && valid == j) ++valid;
        }
        for (int j = 0; j < valid; ++j) {
            const float p = ((volatile float*) h_prob_)[j];
            int32_t w = 0;
            std::memcpy(&w, &p, 4);
            v.push_back(w);
        }
        for (int j = 0; j < 5 + kDraftRuleWords; ++j) v.push_back(h_row_[j]);
        v.push_back(chain_steps_);
        int32_t more[kMtpChainMax + 1] = {};
        float mp[kMtpChainMax + 1] = {};
        v.push_back(draft_more(1, more, mp));
        int32_t tok = 0;
        const bool ok = cudaMemcpyAsync(&tok, tok_, 4, cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
                        cudaStreamSynchronize(cs_) == cudaSuccess;
        v.push_back(tok);
        return ok;
    };
    auto each_cell = [&](const Span& sp, auto&& f) {   // f(byte offset in an image, bytes) per cell, head and array
        for (int64_t c = sp.lo; c < sp.hi; ++c) {
            const size_t k = page_of(sp.id, c / ps);
            for (int a = 0; a < 4; ++a) {
                const size_t per = (size_t) view_pb_[a] / (size_t) (heads * ps);
                for (int64_t h = 0; h < heads; ++h) f(k * pb + at_arr[a] + (size_t) (h * ps + c % ps) * per, per);
            }
        }
    };
    RoundState start;
    round_take(start);
    std::vector<uint8_t> p0, pp, pc, pr;
    if (!pages(p0, false)) { err = "mtp: reading the slots' K/V failed"; return false; }
    pp = p0;
    for (const Span& sp : spans) each_cell(sp, [&](size_t o, size_t b) { std::memset(pp.data() + o, 0x5a, b); });
    if (!pages(pp, true)) { err = "mtp: writing the slots' K/V failed"; return false; }
    // the shadow, into copies of the session's arrays
    const int Dm = max_t_;
    constexpr int D = kMtpChainMax;
    std::vector<SlotDraft> c(s, s + n);
    std::vector<int32_t> cd((size_t) n * Dm);
    std::vector<float> cp((size_t) n * Dm);
    std::vector<int> cn((size_t) n);
    for (int i = 0; i < n; ++i) { c[i].drafts = cd.data() + (size_t) i * Dm; c[i].probs = cp.data() + (size_t) i * Dm; c[i].n_drafts = &cn[i]; }
    std::vector<int32_t> outs((size_t) n * D), pub_c, pub_r;
    std::vector<float> probs((size_t) n * D);
    std::vector<int> nd((size_t) n), nh((size_t) n), made_r((size_t) n);
    std::vector<int64_t> lim_c((size_t) n), lim_r((size_t) n);
    std::vector<int> tier_c((size_t) n), tier_r((size_t) n);
    pass_slots_ = round_no % 3 == 2 ? 3 : kPassSlots;
    const bool ok_c = slots_run(c.data(), n, outs.data(), probs.data(), nd.data(), nh.data(), lim_c.data(), tier_c.data(), err,
                                fault, true) &&
                      slots_publish(c.data(), n, outs.data(), probs.data(), nd.data(), nh.data(), err, true) && pub(pub_c);
    pass_slots_ = kPassSlots;
    if (!ok_c || !pages(pc, false)) {   // the untouched start back before the drafter stops
        if (err.empty()) err = "mtp: the slot pass failed";
        planted_failure_ = !ok_c && fault == 6 && fault_planted_;
        if (round_put(start)) (void) pages(p0, true);
        return false;
    }
    if (fault == 6) unplanted("no two slots past a chain depth in a pass");
    const int shape[4] = {run_shape_[0], run_shape_[1], run_shape_[2], run_shape_[3]};
    // fault 5: planted when the substituted projection differs from slot 0's own and the step consumed one
    const bool planted5 = fault == 5 && fault_planted_ && !probe_used_.empty();
    if (fault == 5 && !planted5) unplanted("the substituted step input projects as slot 0's own");
    RoundState after_c;
    round_take(after_c);
    // back to the untouched start, then the reference (into the session's arrays, its counts kept)
    if (!round_put(start) || !pages(p0, true)) { err = "mtp: putting the slots' K/V back failed"; return false; }
    std::vector<SlotDraft> rs(s, s + n);
    std::vector<int> rn((size_t) n);
    for (int i = 0; i < n; ++i)
        if (rs[i].n_drafts == nullptr) rs[i].n_drafts = &rn[i];
    // each slot on the graphs its shadow turn took (a capture failure is sticky: a later slot's must not reach an earlier
    // one); fault 5: the reference's own step input for slot 0, read between its first draft and its first step (on the
    // step graphs, where the host sees that point)
    const bool cond_end = cond_off_;
    std::vector<uint8_t> mode_r(run_host_);
    if (planted5) {
        probe_ref_.assign(probe_used_.size(), 0.0f);
        probe_ok_ = false;
        probe_id_ = s[0].id;
        mode_r.assign((size_t) n, 1);
    }
    const bool ok_r = slots_one_by_one(rs.data(), n, lim_r.data(), tier_r.data(), made_r.data(), mode_r.data(), err);
    cond_off_ = cond_end;   // as the shadow left it: the reference's graphs were all captured by then
    probe_id_ = -1;
    if (!ok_r) return false;
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        cs_busy_ = false;
    }
    RoundState after_r;
    round_take(after_r);
    if (!pub(pub_r) || !pages(pr, false)) { err = "mtp: reading the slots' K/V failed"; return false; }
    // the comparison: every valid draft and probability, the cells of every touched page, the state, the outputs
    int rows_all = 0;
    bool chain = false;
    for (int i = 0; i < n; ++i) rows_all += s[i].T;
    ++check_count_[0];
    check_count_[1] += (uint64_t) n;
    ++check_rows_[rows_all <= 4 ? 0 : rows_all <= 16 ? 1 : rows_all <= 31 ? 2 : 3];
    for (int k = 0; k < 4; ++k) check_shape_[k] += shape[k] > 0;
    uint64_t d_drafts = 0, d_probs = 0, d_cells = 0;
    bool state = round_same(after_c, after_r);
    // the drafts and probabilities with their zeroed tails, the chain the device made; the cells the reference wrote:
    // its deferred rows, window and the steps its device made
    std::vector<uint8_t> ec = pp, er = p0;
    for (int i = 0; i < n; ++i) {
        ++check_tier_[tier_r[i] != 0];
        const int nr = *rs[i].n_drafts, mr = made_r[(size_t) i];
        if (mr < 1) {   // the reference's device made no draft: nothing to compare its chain with
            ++check_nochain_;
            static bool said = false;
            if (!said) xolotl::log::error("xolotl mtp", "slot pass check: a reference chain made no draft");
            said = true;
        }
        chain = chain || mr > 1 || nd[(size_t) i] > 1;
        const size_t w = (size_t) (max_t_ - 1);
        d_drafts += cn[i] != nr || nd[(size_t) i] != mr || std::memcmp(c[i].drafts, s[i].drafts, w * 4) != 0;
        d_probs += s[i].probs && std::memcmp(c[i].probs, s[i].probs, w * 4) != 0;
        state = state && lim_c[i] == lim_r[i] && tier_c[i] == tier_r[i];
        const SlotDraft& d = s[i];
        const Span wr[3] = {deferred[(size_t) i], {d.id, d.p, d.p + d.T}, {d.id, d.p + d.a + 1, d.p + d.a + std::max(nr, mr)}};
        for (const Span& sp : wr)
            each_cell(sp, [&](size_t o, size_t b) {
                std::memcpy(ec.data() + o, pr.data() + o, b);
                std::memcpy(er.data() + o, pr.data() + o, b);
            });
    }
    check_count_[7] += chain;
    bool short_host = false;
    for (int i = 0; i < n; ++i) short_host = short_host || *rs[i].n_drafts < made_r[(size_t) i];
    check_short_ += short_host;
    for (size_t k = 0; k < pgs.size(); ++k)
        d_cells += std::memcmp(pc.data() + k * pb, ec.data() + k * pb, pb) != 0 ||
                   std::memcmp(pr.data() + k * pb, er.data() + k * pb, pb) != 0;
    const bool d_pub = pub_c != pub_r;
    check_count_[2] += d_drafts;
    check_count_[3] += d_probs;
    check_count_[4] += d_cells;
    check_count_[5] += !state;
    check_count_[6] += d_pub;
    const bool differs = d_drafts + d_probs + d_cells > 0 || !state || d_pub;
    // a planted fault: the appends always (their cells keep the pattern); the limit when the slot saw a context row;
    // the chain input when slot 0 and another slot with a different residual reached the first chain step
    // fault 5 is judged on the step input itself: the projection the batched step consumed against the reference
    // step's, with slot 0's own projection against the reference's as the control
    // a round without the reference's projection, or whose control differs, tests nothing: an error, not a catch
    bool caught5 = false;
    if (planted5) {
        const size_t b = probe_used_.size() * 4;
        const bool control = probe_ok_ && std::memcmp(probe_own_.data(), probe_ref_.data(), b) == 0;
        caught5 = control && std::memcmp(probe_used_.data(), probe_ref_.data(), b) != 0;
        if (!control) {
            ++check_fault_[1];
            static bool said = false;
            if (!said)
                xolotl::log::error("xolotl mtp", "slot pass check: fault 5 %s",
                                   probe_ok_ ? "control differs from the reference's" : "has no reference step input");
            said = true;
        }
    }
    const bool planted = fault == 3 || (fault == 4 && lim_r[0] > 0) || planted5;
    check_count_[8] += planted;
    check_count_[9] += planted && (fault == 5 ? caught5 : differs);
    static bool told = false;   // the first round that differs, then every 256 rounds
    if (check_count_[0] % 256 == 0 || (differs && !told && fault == 0)) {
        told = told || differs;
        slot_check_line();
    }
    return true;
}

void MtpDrafter::slot_check_line() const {
    xolotl::log::info("xolotl mtp", "slot pass check: %llu rounds, %llu slot drafts (tier 0 %llu, tier 1 %llu; rounds of "
                      "1-4 rows %llu, 5-16 %llu, 17-31 %llu, 32+ %llu; with a chain %llu, chain passes %llu, a chain on "
                      "the step graphs %llu (of a slot before the last %llu), a depth in several passes %llu): drafts "
                      "differ %llu, probabilities %llu, K/V cells %llu, drafter state %llu, published outputs %llu; "
                      "planted faults %llu, caught %llu, rounds the fault was not planted %llu, step-input checks in "
                      "error %llu; rounds where a slot's host took fewer drafts than its device made %llu; reference chains "
                      "without a draft %llu",
                      (unsigned long long) check_count_[0], (unsigned long long) check_count_[1],
                      (unsigned long long) check_tier_[0], (unsigned long long) check_tier_[1],
                      (unsigned long long) check_rows_[0], (unsigned long long) check_rows_[1],
                      (unsigned long long) check_rows_[2], (unsigned long long) check_rows_[3],
                      (unsigned long long) check_count_[7], (unsigned long long) check_shape_[0],
                      (unsigned long long) check_shape_[1], (unsigned long long) check_shape_[3],
                      (unsigned long long) check_shape_[2],
                      (unsigned long long) check_count_[2], (unsigned long long) check_count_[3],
                      (unsigned long long) check_count_[4], (unsigned long long) check_count_[5],
                      (unsigned long long) check_count_[6], (unsigned long long) check_count_[8],
                      (unsigned long long) check_count_[9], (unsigned long long) check_fault_[0],
                      (unsigned long long) check_fault_[1], (unsigned long long) check_short_,
                      (unsigned long long) check_nochain_);
}

}  // namespace xolotl::core
