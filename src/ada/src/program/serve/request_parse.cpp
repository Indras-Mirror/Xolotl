// src/program/serve/request_parse.cpp - request parse operations.
#include "request.hpp"
#include "xolotl/core/progress.hpp"
#include "../cli/tokens.hpp"
#include "logprobs.hpp"

#include <algorithm>

namespace xolotl::program::serve {

Flow Request::parse() {
    runtime_.stop_req.store(false);   // a STOP that arrived between requests is stale
    {
        std::lock_guard<std::mutex> lock(runtime_.ram_stop_mu);
        runtime_.ram_stop_reason.clear();
    }
    runtime_.ram_trim_ms.store(-1);   // each request gets its own trim and grace window at RamLevel::Critical
    runtime_.err.clear();
    if (!parse_begin()) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }   // (batch windows swap the draft K/V)
    geni = runtime_.line.rfind("GENI ", 0) == 0;
    if (!geni && runtime_.line.rfind("GEN ", 0) != 0) {
        std::printf("ERR expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text\n");
        return Flow::next;
    }
    endp = nullptr;
    max_new = std::strtoll(runtime_.line.c_str() + (geni ? 5 : 4), &endp, 10);
    // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
    // only).  Absent keys keep today's behavior: greedy, no penalties.
    req_temperature = 0.0f;
    req_think_temperature = -1.0f;
    req_think_close = -1;
    req_think_close_seq[0] = req_think_close_seq[1] = req_think_close_seq[2] = req_think_close_seq[3] = -1;
    req_think_close_seq_n = 0;
    req_top_p = 1.0f;
    req_top_k = 0;    // absent: no top-k limit (the whole vocabulary)
    req_seed = 0;
    req_seed_given = false;   // absent: a seed from the clock
    req_min_p = 0.0f;
    req_penalty_repeat = 1.0f;
    req_penalty_freq = 0.0f;
    req_penalty_present = 0.0f;
    req_penalty_last_n = 0;
    // the horde/koboldcpp filters (tfs/typical/top_a/xtc) and the temperature stage (dynatemp + smoothing):
    // every one off by default; dynatemp is off while dyna_low == dyna_high
    req_tfs = 0.0f;
    req_typical = 0.0f;
    req_top_a = 0.0f;
    req_xtc_prob = 0.0f;
    req_xtc_thresh = 0.1f;
    req_dyna_low = 0.0f;
    req_dyna_high = 0.0f;
    req_dyna_exp = 1.0f;
    req_smooth_factor = 0.0f;
    req_smooth_curve = 1.0f;
    req_bias_present = false;
    req_reply = -1;         // reply=N: the ids past the first N are the reply this request continues, the server's close tokens included
    req_gprompt = -1;       // gprompt=N: the first N ids are the prompt, the rest tokens the request has already generated
    req_cvec = 1;   // cvec=0|1: a loaded control vector for this request (on when absent)
    req_steer = -1.0f;   // steer=S: the steering strength of this request (absent: the engine's)
    req_relax = default_relax();   // relax=P: this request's --relaxed-drafting (0 = exact)
    // ppl=K [ppl_t=T]: quality gate (xolotl/program/ppl_gate.hpp) - chunk K of --ppl-base, the rest of
    // the chunk teacher-forced through verify windows of T tokens, every token committed; ppl_score=0 forces
    // the same tokens through the same windows without scoring or writing rows (a timing mode); ppl_force=1
    // drafts and sizes the windows as decoding does and judges the drafts against the chunk's tokens, so every
    // drafting rule writes the same text (a timing mode for drafting, rows not scored)
    req_ppl = -1;
    req_ppl_t = 3;
    req_ppl_score = 1;
    req_ppl_force = 0;
    // score=N [score_top=K]: the ids are a token stream scored from position N on (xolotl/program/ppl_gate.hpp)
    req_score = -1;
    req_score_top = 20;
    req_logprobs = -1;   // logprobs=K (0..20): each sent pick's log probability and the row's K likeliest tokens
    req_clip = 0;   // clip=1: the cap follows the room left after tokenizing or respelling the prompt
    auto req_script_filter = runtime_.o.script_filter;
    bool steer_ok = true;
    if (endp != nullptr) {   // GENI takes the same keys (image requests were always greedy); its
                             // embedding file path is the first token without an =
        for (;;) {
            while (*endp == ' ') ++endp;
            const char* start = endp;
            while (*endp != '\0' && *endp != ' ') ++endp;
            if (endp == start) break;
            const std::string tok(start, (size_t) (endp - start));
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
            const std::string key = tok.substr(0, eq);
            const float fv = std::strtof(tok.c_str() + eq + 1, nullptr);
            if (key == "logit_bias") { req_bias_text = tok.substr(eq + 1); req_bias_present = true; }
            else if (key == "grammar") req_grammar_text = tok.substr(eq + 1);
            else if (key == "script_filter") {
                const std::string val = tok.substr(eq + 1);
                if (val == "off") req_script_filter = xolotl::program::CommonOptions::ScriptFilter::off;
                else if (val == "auto") req_script_filter = xolotl::program::CommonOptions::ScriptFilter::auto_mode;
                else if (val == "ban-cjk") req_script_filter = xolotl::program::CommonOptions::ScriptFilter::ban_cjk;
                else if (val == "ban-latin") req_script_filter = xolotl::program::CommonOptions::ScriptFilter::ban_latin;
                else { std::printf("ERR script_filter: expected off, auto, ban-cjk or ban-latin\n"); return Flow::next; }
            }
            else if (key == "reply") req_reply = std::atoll(tok.c_str() + eq + 1);
            else if (key == "gprompt") req_gprompt = std::atoll(tok.c_str() + eq + 1);
            else if (key == "cvec") req_cvec = std::atoi(tok.c_str() + eq + 1);
            else if (key == "temperature") req_temperature = fv;
            else if (key == "think_temp") req_think_temperature = fv;
            else if (key == "think_close") req_think_close = std::atoi(tok.c_str() + eq + 1);
            else if (key == "think_close_seq") {
                const char* c = tok.c_str() + eq + 1;
                req_think_close_seq_n = 0;
                while (*c != 0 && req_think_close_seq_n < 4) {
                    req_think_close_seq[req_think_close_seq_n++] = (int32_t) std::atoi(c);
                    while (*c != 0 && *c != 44) ++c;   // 44: ,
                    if (*c == 44) ++c;
                }
            }
            else if (key == "top_p") req_top_p = fv;
            else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);
            else if (key == "min_p") req_min_p = fv;
            else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(tok.c_str() + eq + 1);
            else if (key == "penalty_repeat") req_penalty_repeat = fv;
            else if (key == "penalty_freq") req_penalty_freq = fv;
            else if (key == "penalty_present") req_penalty_present = fv;
            else if (key == "tfs") req_tfs = fv;
            else if (key == "typ") req_typical = fv;
            else if (key == "top_a") req_top_a = fv;
            else if (key == "xtc_p") req_xtc_prob = fv;
            else if (key == "xtc_t") req_xtc_thresh = fv;
            else if (key == "dyna_lo") req_dyna_low = fv;
            else if (key == "dyna_hi") req_dyna_high = fv;
            else if (key == "dyna_exp") req_dyna_exp = fv;
            else if (key == "sm_f") req_smooth_factor = fv;
            else if (key == "sm_c") req_smooth_curve = fv;
            else if (key == "seed") { req_seed = std::strtoull(tok.c_str() + eq + 1, nullptr, 10); req_seed_given = true; }
            else if (key == "relax") req_relax = fv;
            else if (key == "steer") { req_steer = fv; if (!(fv >= 0.0f && fv <= 2.0f)) steer_ok = false; }
            else if (key == "logprobs") req_logprobs = std::atoi(tok.c_str() + eq + 1);
            else if (key == "clip") req_clip = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl") req_ppl = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_t") req_ppl_t = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_score") req_ppl_score = std::atoi(tok.c_str() + eq + 1);
            else if (key == "ppl_force") req_ppl_force = std::atoi(tok.c_str() + eq + 1);
            else if (key == "score") req_score = std::atoll(tok.c_str() + eq + 1);
            else if (key == "score_top") req_score_top = std::atoi(tok.c_str() + eq + 1);
            // unknown keys are skipped: the ids start at the first token without '='
        }
    }

    // a sampling value out of range is refused, never changed (the server refuses it first: config.checked_sampling)
    const char* bad = nullptr;
    if (!std::isfinite(req_temperature) || req_temperature < 0.0f) bad = "temperature: a number >= 0";
    else if (!std::isfinite(req_think_temperature) || req_think_temperature < -1.0f) bad = "think_temp: a number >= -1";
    else if (req_think_close < -1) bad = "think_close: an integer >= -1";
    else if (!(req_top_p > 0.0f && req_top_p <= 1.0f)) bad = "top_p: 0 < top_p <= 1";
    else if (req_top_k < -1) bad = "top_k: an integer >= 0 (0 or -1 = off)";
    else if (!(req_min_p >= 0.0f && req_min_p <= 1.0f)) bad = "min_p: 0 <= min_p <= 1";
    else if (req_penalty_last_n < 0 || req_penalty_last_n > runtime_.kPenaltyWindowCap)
        bad = "penalty_last_n: 0 to the engine's penalty window (4096)";
    else if (!std::isfinite(req_penalty_repeat) || req_penalty_repeat <= 0.0f) bad = "penalty_repeat: a number > 0";
    else if (!std::isfinite(req_penalty_freq) || !std::isfinite(req_penalty_present))
        bad = "penalty_freq, penalty_present: numbers";
    else if (!std::isfinite(req_tfs) || req_tfs < 0.0f || req_tfs > 1.0f) bad = "tfs: 0 <= tfs <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_typical) || req_typical < 0.0f || req_typical > 1.0f)
        bad = "typ: 0 <= typical <= 1 (0 or 1 = off)";
    else if (!std::isfinite(req_top_a) || req_top_a < 0.0f || req_top_a > 1.0f) bad = "top_a: 0 <= top_a <= 1";
    else if (!std::isfinite(req_xtc_prob) || req_xtc_prob < 0.0f || req_xtc_prob > 1.0f)
        bad = "xtc_p: 0 <= xtc_p <= 1";
    else if (!std::isfinite(req_xtc_thresh) || req_xtc_thresh < 0.0f || req_xtc_thresh > 0.5f)
        bad = "xtc_t: 0 <= xtc_t <= 0.5";
    else if (!std::isfinite(req_dyna_low) || !std::isfinite(req_dyna_high) || req_dyna_low < 0.0f || req_dyna_high < 0.0f)
        bad = "dyna_lo, dyna_hi: numbers >= 0";
    else if (!std::isfinite(req_dyna_exp) || req_dyna_exp < 0.0f) bad = "dyna_exp: a number >= 0";
    else if (!std::isfinite(req_smooth_factor) || req_smooth_factor < 0.0f) bad = "sm_f: a number >= 0";
    else if (!std::isfinite(req_smooth_curve)) bad = "sm_c: a number";
    else if (!runtime_.o.more_samplers &&
             ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
              req_xtc_prob > 0.0f || req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f))
        bad = "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    else if ((req_tfs > 0.0f && req_tfs < 1.0f) || (req_typical > 0.0f && req_typical < 1.0f) || req_top_a > 0.0f ||
             req_xtc_prob > 0.0f) {
        // the list filters run on the top_k survivors (koboldcpp's chain applies them after top_k too); the
        // wide path (top_k off or over 64) does not carry them
        if (req_top_k <= 0 || req_top_k > xolotl::kernels::kSamplerNarrowMax)
            bad = "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64";
    } else if (req_dyna_low != req_dyna_high || req_smooth_factor > 0.0f) {
        // dynatemp and smoothing reshape the list the pick softmaxes; the engine implements them on the
        // narrow path only (the same list scope), so they are refused on the wide path too
        if (req_top_k <= 0 || req_top_k > xolotl::kernels::kSamplerNarrowMax)
            bad = "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    }
    else if (!(req_relax >= 0.0f && req_relax <= 1.0f)) bad = "relax: 0..1";
    else if (!steer_ok) bad = "steer: 0..2";
    else if (req_logprobs < -1 || req_logprobs > kMaxTopLogprobs) bad = "logprobs: 0 to 20 alternatives";
    if (bad != nullptr) {
        std::printf("ERR sampling %s\n", bad);
        return Flow::next;
    }

    if (req_bias_present) {
        std::string bias_error;
        const bool slots_ok = runtime_.o.batch <= 0 || runtime_.slot_logit_bias();
        if (!slots_ok) bias_error = "continuous batching is not supported";
        const bool ok = slots_ok && xolotl::core::parse_logit_bias(req_bias_text, (int) runtime_.n_vocab, req_bias, bias_error);
        if (!ok) { std::printf("ERR logit_bias: %s\n", bias_error.c_str()); return Flow::next; }
    }

    if (geni && endp != nullptr) {
        while (*endp == ' ') ++endp;
        // the path may contain spaces; the ids after it are one comma-separated token, so the last space separates them
        char* gap = std::strrchr(endp, ' ');
        if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
    }

    ids_ok = false;
    from_text = false;   // the ids came from a GENT request's text
    if (endp != nullptr) {
        while (*endp == ' ') ++endp;
        if (*endp == '@') {
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            const auto it = runtime_.gent_ids.find(std::strtoull(endp + 1, nullptr, 10));
            if (it != runtime_.gent_ids.end()) {
                ids.assign(it->second.begin(), it->second.end());
                runtime_.gent_ids.erase(runtime_.gent_ids.begin(), std::next(it));
                ids_ok = from_text = true;
            } else {
                pe = "the tokenized prompt is gone";
            }
        } else if (*endp == '#') {   // a prompt held by handle, then the ids this request adds after it
            char* after = nullptr;
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            const auto it = runtime_.prompts.find(std::strtoull(endp + 1, &after, 10));
            if (it == runtime_.prompts.end()) {
                pe = "the held prompt is gone";
            } else {
                ids.assign(it->second.ids.begin(), it->second.ids.end());
                std::vector<int64_t> more;
                ids_ok = *after != '+' || cli::parse_i64_list(after + 1, more, pe);
                // what follows the held prompt is the reply so far, unless reply=N says it began earlier (the held
                // prompt of a pass after a thinking budget holds the reply before the pass)
                if (!more.empty() && req_reply < 0) req_reply = (int64_t) it->second.ids.size();
                ids.insert(ids.end(), more.begin(), more.end());
            }
        } else {
            ids_ok = cli::parse_i64_list(endp, ids, pe);
        }
    }
    if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !ids_ok || ids.empty()) {
        const char* why = !pe.empty() ? pe.c_str() : (max_new >= 1 && ids_ok && ids.empty() ? "prompt is empty" : "max_new");
        std::printf("ERR bad request: %s\n", why);
        return Flow::next;
    }
    n = (int64_t) ids.size();

    if (!req_grammar_text.empty() && runtime_.grammar_vocab) {
        std::string gerr;
        gguard = std::make_unique<xolotl::program::grammar::Guard>(*runtime_.grammar_vocab);
        const size_t gp = req_gprompt > 0 && (size_t) req_gprompt < ids.size() ? (size_t) req_gprompt : ids.size();
        if (!gguard->begin(req_grammar_text, ids.data(), gp, gerr)) gguard.reset();
        else if (gp < ids.size() && gguard->on()) {
            const std::vector<int32_t> done(ids.begin() + (std::ptrdiff_t) gp, ids.end());
            constexpr int kScanChunk = 4096;
            bool bad = false;
            for (int off = 0; off < (int) done.size(); off += kScanChunk) {
                const int n_chunk = (std::min)(kScanChunk, (int) done.size() - off);
                if (gguard->scan(done.data() + off, n_chunk, 0) >= 0) {
                    bad = true;
                    break;
                }
                xolotl::core::progress_beat();
            }
            if (bad) {
                gerr = "the tokens already generated do not satisfy the grammar";
                gguard.reset();
            }
        }
        else if (!gguard->on()) gguard.reset();
        if (!gerr.empty()) { std::printf("ERR grammar: %s\n", gerr.c_str()); return Flow::next; }
    } else if (!req_grammar_text.empty()) {
        xolotl::log::warn("xolotl grammar", "the request has a grammar but this engine runs with --grammar off; ignored");
    }
    size_t sg_start = ids.size() > 512 ? ids.size() - 512 : 0;
    uint16_t sys_scripts = 0;
    if (runtime_.o.turn_token >= 0) {
        for (size_t i = ids.size(); i-- > 0;) {
            if (ids[i] != runtime_.o.turn_token) continue;
            const int64_t next = (i + 1 < ids.size()) ? ids[i + 1] : -1;
            if ((runtime_.o.reply_role_token >= 0 && next == runtime_.o.reply_role_token) ||
                (runtime_.o.system_role_token >= 0 && next == runtime_.o.system_role_token))
                continue;
            sg_start = i;
            break;
        }
        if (runtime_.o.system_role_token >= 0 && runtime_.script_vocab) {
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                if (ids[i] != runtime_.o.turn_token || ids[i + 1] != runtime_.o.system_role_token) continue;
                size_t sys_end = ids.size();
                for (size_t j = i + 2; j < ids.size(); ++j) {
                    if (ids[j] == runtime_.o.turn_token) { sys_end = j; break; }
                }
                sys_scripts |= runtime_.script_vocab->prompt_scripts(ids.data() + i, sys_end - i);
            }
        }
    }
    script_guard.begin(req_script_filter, runtime_.script_vocab.get(), ids.data() + sg_start, ids.size() - sg_start,
                       sys_scripts);

    grammar_resamples = 0;
    grammar_dead = false;
    runtime_.req_imgs.clear();
    if (geni && !runtime_.o.vision) { std::printf("ERR this engine was started without --vision or --vision-external\n"); return Flow::next; }

    return Flow::proceed;
}

}  // namespace xolotl::program::serve
