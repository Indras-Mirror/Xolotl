// src/program/serve/session_engine.cpp - the session server's start: its model and slots, the info lines, the memory
// commands, and run_session.
#include "session_runtime.hpp"

namespace xolotl::program::serve {

int SessionRuntime::init_before_input() {
    if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
        xolotl::log::error("xolotl serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
        return 1;
    }
    // one policy for the solo windows and one for the batch windows, whose rounds cost differently; --reproducible
    // prices the windows by the prior shape alone, so the picks follow the drafts' outcomes
    const double off_card = session().off_card_expert_share();
    policy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
    bpolicy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
    if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
    if (o.batch > 0) {
        bs.resize((size_t) o.batch);
        slot_sampling.resize((size_t) o.batch);
    }
    conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots,
                          o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value);
    if (o.conversation_cache_mib > 0 && o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value)
        xolotl::log::info("xolotl serve", "conversation cache: value eviction, the least expected prefill saved per MiB leaves first");
    // Parked conversations are the one host region here nothing else pins, so left alone the OS compresses them
    // and every restore is paid for in major faults.
    conversations->enable_default_lock();
    if (o.conversation_cache_disk_mib > 0) {
        const auto t0 = Clock::now();
        std::string text = "xolotl conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
        if (const std::string rope = xolotl::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
        // the bank steers every row the state holds: its whole contents join the identity, so a conversation
        // saved under another bank, or under none, is never restored; the whole file is hashed, since the sampled
        // helper leaves bytes between its windows unhashed in a large enough bank. A bank that
        // does not read in full has no identity, and a cache opened under a partial one could hand back state
        // another bank steered, so the disk tier stays off.
        bool bank_hashed = true;
        if (!o.ablate_file.empty()) {
            const std::optional<uint64_t> bank = xolotl::core::conversation_store_hash_file_full(o.ablate_file, 2);
            bank_hashed = bank.has_value();
            if (bank_hashed) text += " ablate " + std::to_string(*bank);
        }
        if (const uint64_t mix = session().weights_identity(); mix != 0) text += " weights " + std::to_string(mix);
        const uint64_t identity = xolotl::core::conversation_store_hash_file(
            o.model, xolotl::core::conversation_store_hash(text.data(), text.size(), 1));
        std::string de;
        disk.set_row_cells(session().disk_row_cells());
        if (!bank_hashed) {
            xolotl::log::warn("xolotl serve", "conversation cache on disk off: the direction bank %s did not read in full",
                              o.ablate_file.c_str());
        } else if (o.prompt_cache <= 0) {
            xolotl::log::warn("xolotl serve", "conversation cache on disk off: --prompt-cache 0");
        } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
            xolotl::log::warn("xolotl serve", "conversation cache on disk off: %s", de.c_str());
        } else {
            conversations->set_spill(true);
            const auto st = disk.stats();
            xolotl::log::info("xolotl serve", "conversation cache on disk: %s, %zu conversations of this model "
                              "(%.2f GiB), budget %lld MiB, at most %lld MiB of RAM on their way to it, indexed in "
                              "%.0f ms", o.conversation_cache_dir.c_str(), st.files, (double) st.bytes / 1073741824.0,
                              (long long) o.conversation_cache_disk_mib, (long long) o.conversation_cache_disk_queue_mib,
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
        std::vector<uint8_t> vj, tj;
        std::string gerr;
        xolotl::program::grammar::PackVocab pv;
        std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
        if (!xolotl::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
            !xolotl::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
            !xolotl::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                       std::string_view((const char*) tj.data(), tj.size()),
                                                       (size_t) n_vocab, ends, pv, gerr)) {
            xolotl::log::error("xolotl serve", "--grammar on: %s", gerr.c_str());
            return 2;
        }
        vocab_ = std::move(pv);
    }
    {
        auto sv = std::make_shared<xolotl::program::ScriptVocab>();
        if (vocab_ && vocab_->vocab) {
            sv->build(*vocab_->vocab);
        } else {
            std::vector<uint8_t> vj, tj;
            std::string serr;
            std::vector<std::string> bytes;
            xolotl::program::grammar::PackVocab markers;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (xolotl::core::read_range(model_file.range("tokenizer/vocab.json"), vj, serr) &&
                xolotl::core::read_range(model_file.range("tokenizer/token_type.json"), tj, serr) &&
                xolotl::program::grammar::decode_pack_bytes(std::string_view((const char*) vj.data(), vj.size()),
                                                            std::string_view((const char*) tj.data(), tj.size()),
                                                            (size_t) n_vocab, ends, bytes, markers, serr)) {
                sv->build(bytes, ends);
            }
        }
        if (!sv->empty()) script_vocab = std::move(sv);
    }
    return 0;
}

// the pack's quantization label (the model registry's, from its tensor formats) and the PCI bus ids of the cards this engine computes on, primary first: what a
// benchmark row records
std::string SessionRuntime::identity_words() const {
    std::string ids;
    for (const xolotl::model::GpuCards::Card& c : o.gpus.cards) {
        const int d = c.device;
        std::string bus;
        if (xolotl::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
    }
    const std::string quant = xolotl::program::identify_pack(model_file).quant;
    return "quant=" + quant + " gpus=" + ids + " ";
}

int SessionRuntime::init_after_input() {
    if (!reserve_checkpoints()) return 1;
    for (auto& s : sessions_)
        if (const xolotl::model::Result r = s->prepare(); !r.ok()) {
            xolotl::log::error("xolotl serve", "%s", r.message.c_str());
            return 1;
        }
    if (live_ != nullptr) {
        const int64_t context = std::min(o.live_context, o.max_context);
        if (const xolotl::model::Result r = live_->attach(*live_session_, model_.desc(), o.gpus.cards.empty() ? 0 : o.gpus.cards[0].device, context, o.model,
                                                          [](char kind, const void* p, size_t n) { live_line(kind, p, n); }); !r.ok()) {
            xolotl::log::error("xolotl serve", "--live: %s", r.message.c_str());
            return 1;
        }
        std::printf("INFO live_context=%lld live_rate=%d live_sees=%d\n", (long long) context, live_->sample_rate(), live_->sees() ? 1 : 0);
    }
    note_free_vram();
    start_guard();
    // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches or its own
    if (o.vision_in_engine && (sessions_[0]->reads_patches() || sessions_[0]->reads_video() || (live_ != nullptr && live_->reads_video()))) std::printf("%s\n", xolotl::vision::video_line().c_str());
    std::printf("INFO %s%s\n", (identity_words() + sessions_[0]->info_words()).c_str(),
                sessions_[0]->prefill_yieldable() ? " prefill_yield_media=1 media_cache=1" : " media_cache=1");
    kv_ceiling_note();
    std::printf("READY %lld stop\n", (long long) o.max_context);
    std::fflush(stdout);
    xolotl::core::progress_at("idle");
    return 0;
}

void SessionRuntime::print_info() {
    // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
    // the solo window), so no request moves between the solo session and a slot
    const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
    const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                          : std::string();
    const std::string resident = o.resident_budget_given
        ? " resident_budget_requested_bytes=" + std::to_string(o.resident_budget) : std::string();
    std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=%d%s%s engine=" XOLOTL_VERSION "\n",
                (long long) n_vocab, (long long) o.max_context, o.spec, o.mtp_max_t, lookup_on() ? o.suffix_draft : 0,
                slots.c_str(), resident.c_str());
}

bool SessionRuntime::prompt_window_ready() {
    if (halted() || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_window_queue(in_lines, bs);
}

/// A window during a prompt read, beside a chunk or between two (prompt_read_queue).
bool SessionRuntime::read_window_ready() {
    if (halted() || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_read_queue(in_lines, bs);
}

// VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
bool SessionRuntime::vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) {
    char* end = nullptr;
    const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
    if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve >= 0) {
        const int floor = vram_floor_mib();
        if (reserve < floor) {
            e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
            return false;
        }
        if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
            e = "VRAM reserve is too large";
            return false;
        }
    }
    int64_t slots = 0;
    if (const xolotl::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
        e = r.message;
        return false;
    }
    return model_reply(reserve, slots, reply);
}

void SessionRuntime::sleep_command(bool down, std::string& e, std::string& reply) {
    int64_t slots = -1;
    if (const xolotl::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
        e = r.message;
        return;
    }
    model_reply(-1, slots, &reply);
}

int run_session(CommonOptions& o, xolotl::core::ModelFile& file, const xolotl::model::ModelAdapter& adapter,
                xolotl::model::Started& started, xolotl::model::Live* live, xolotl::model::ModelSession* live_session) {
    xolotl::core::progress_at("starting the session");
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const xolotl::core::GpuLeftRunningExit left_running;
    runtime.live_ = live;
    runtime.live_session_ = live_session;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace xolotl::program::serve
