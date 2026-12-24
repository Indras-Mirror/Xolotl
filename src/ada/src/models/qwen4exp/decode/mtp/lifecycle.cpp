// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/xolotl/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace xolotl::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    if (cs3_) cudaStreamSynchronize(cs3_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (view_pages_ > 0 && view_count_[0] + view_count_[1] + view_count_[2] + view_count_[3] > 0)
        xolotl::log::info("xolotl mtp", "slot drafts with the store in place: %llu; through the working K/V: %llu held "
                          "there, %llu with cells the store lacks, %llu past its backed pages",
                          (unsigned long long) view_count_[0], (unsigned long long) view_count_[1],
                          (unsigned long long) view_count_[2], (unsigned long long) view_count_[3]);
    if (pass_count_[0] + pass_count_[2] + pass_count_[3] + pass_count_[4] + pass_count_[5] > 0)
        xolotl::log::info("xolotl mtp", "slot drafts in one pass: %llu rounds, %llu drafts; chain passes of 2 slots %llu, "
                          "3-4 %llu, 5-8 %llu, 9+ %llu; chains on the step graphs %llu; rounds slot by slot: %llu the "
                          "layer's paths, %llu a slot not in place, %llu a chain the passes do not take, %llu more "
                          "slots than a pass takes; %.1f ms of checked rounds put back; rounds where a slot's host took "
                          "fewer drafts than its device made %llu (%llu drafts not taken)",
                          (unsigned long long) pass_count_[0], (unsigned long long) pass_count_[1],
                          (unsigned long long) chain_count_[0], (unsigned long long) chain_count_[1],
                          (unsigned long long) chain_count_[2], (unsigned long long) chain_count_[3],
                          (unsigned long long) chain_count_[4], (unsigned long long) pass_count_[2],
                          (unsigned long long) pass_count_[3], (unsigned long long) pass_count_[4],
                          (unsigned long long) pass_count_[5], ms_put_back_, (unsigned long long) pass_host_[0],
                          (unsigned long long) pass_host_[1]);
#ifdef XOLOTL_MTP_SLOT_CHECKS
    if (check_count_[0] > 0) slot_check_line();
    if (check_mode_ == 6 && !dead_)   // the planted failure ends the drafter: a run it never reached tested nothing
        xolotl::log::error("xolotl mtp", "slot pass check: fault 6 was never planted; the failure path is untested");
#endif
    if (pass_arena_) cudaFree(pass_arena_);
    for (KvArena* a : store_arena_) delete a;   // the stores in place before the ranges they borrow
    delete view_work_;
    delete view_ranges_;
    if (view_tabs_) cudaFree(view_tabs_);
    if (view_live_) cudaFree(view_live_);
    if (rstage_) cudaFree(rstage_);
    if (rkeep_) cudaFree(rkeep_);
    if (own_R_) cudaFree(own_R_);
    if (relay_) cudaFree(relay_);
    for (float* r : pend_R_) if (r) cudaFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (cs3_) cudaStreamDestroy(cs3_);
    if (ev_pf_) cudaEventDestroy(ev_pf_);
    if (ev_pfj_) cudaEventDestroy(ev_pfj_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (dense_) cudaFree(dense_);
    if (experts_) cudaFree(experts_);
    qsa_state_release(st_);
    if (expert_ptrs_) cudaFree(expert_ptrs_);
    if (experts_host_) cudaFreeHost(experts_host_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (dhead_) cudaFree(dhead_);
    if (q4_) cudaFree(q4_);
    if (screen_) cudaFree(screen_);
    if (screen_scr_) cudaFree(screen_scr_);
    if (dvocab_) cudaFree(dvocab_);
    if (dxids_) cudaFree(dxids_);
    if (top_scratch_) cudaFree(top_scratch_);
    if (proxy_) cudaFree(proxy_);
    if (proxy_scratch_) cudaFree(proxy_scratch_);
    if (gstamp_) cudaFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, diag_, h_pout_, h_ehits_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}


}
