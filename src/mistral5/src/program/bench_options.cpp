// src/program/bench_options.cpp - basalt-bench usage text and command-line parsing.

#include "bench_options.hpp"

#include "bench_help.inc"   // the option lines of the usage text, from data/flags.toml

namespace bench_detail {

void usage(const std::string& engine) {
    std::printf(
        "basalt-bench - the standard benchmark: decode fixtures, prefill depths, quality suite, wikitext KLD gate\n"
        "\n"
        "usage: basalt-bench (--model FILE.basalt | --config FILE) [options] [-- ENGINE ARGS...]\n"
        "\n"
        "what to run (default: -p 16384 -t conv,struct,prose; giving one of -p / -t runs only what is given)\n"
        BASALT_BENCH_HELP_RUN
        "\n"
        "community row\n"
        BASALT_BENCH_HELP_COMMUNITY
        "\n"
        BASALT_BENCH_HELP_HARDWARE
        "\n"
        "engine\n"
        BASALT_BENCH_HELP_ENGINE
        "  -- ARGS...         the same engine arguments, after --: replacing and adding flags\n"
        "  built in (only what the measurement needs, each replaced by giving the flag): --max-context sized\n"
        "  to the fixtures\n"
        "\n"
        "output\n"
        BASALT_BENCH_HELP_OUTPUT
        "  progress goes to stderr\n"
        "\n"
        "fixtures (--fixtures DIR, default %s)\n"
        "  conv.ids struct.ids prose.ids   one line each: the comma-separated token ids of the chat-templated\n"
        "                                  prompt (thinking off, generation prompt added)\n"
        "  prefill.ids                     three lines: the ids before the body, the body, the ids after the body;\n"
        "                                  the body is the 16384-token depth, cut or repeated to the asked depth,\n"
        "                                  and 4 random ids are inserted before it so the prompt cache cannot match\n"
        "  Prompts: conv  \"Explain how a B-tree differs from an LSM tree, with a worked example of\n"
        "  each. About 600 words.\" (1200 tokens, temperature 0.6); struct  the JSON-array prompt (up to 8192 tokens,\n"
        "  temperature 0); prose  \"Write an essay on the Odyssey.\" (1200 tokens,\n"
        "  temperature 0.6); prefill  40000 characters of filler as the body, then \"In one sentence, what is this\n"
        "  document?\".\n"
        "  Make the files once, on a machine with the model, with the server's own tokenizer and template:\n"
        "    python3 -c \"import sys; sys.path[:0]=['.','tools']; from tokenizer import Tokenizer;\n"
        "      from serve.frontend import ChatTemplate; t=Tokenizer.from_gguf(GGUF_SHARD_1);\n"
        "      c=ChatTemplate.from_file('serve/chat_template.jinja'); r=lambda p: t.encode(c.render(\n"
        "      [{'role':'user','content':p}], enable_thinking=False), parse_special=True)\n"
        "      print(','.join(map(str, r(PROMPT))))\"\n"
        "  (for prefill, render with a marker in place of the body and split the ids around it)\n",
        fixtures_default().c_str());
    // the engine's flags are defined once, in the engine: print its own help
    std::string bin = engine.empty() ? engine_default() : engine;
    if (!bin.empty() && fs::exists(bin)) {
        std::printf("\nEngine flags (passed to basalt):\n");
        std::fflush(stdout);
        if (const auto help = basalt::platform::capture_output({bin, "--help"}, true)) std::fputs(help->c_str(), stdout);
    }
}

// The --submitter a community row needs, as the table checker accepts it; empty when fine, else the message (also in err).
std::string community_submitter_error(const Options& o, std::string& err) {
    std::string who = o.submitter;
    for (char& c : who) c = (char) std::toupper((unsigned char) c);
    if (who.find_first_not_of(" \t") == std::string::npos || who == "YOUR_NAME")
        err = "--community needs --submitter NAME, the name shown in the table";
    else if (o.submitter.size() > 40) err = "--submitter must be at most 40 characters";
    else
        for (unsigned char c : o.submitter)
            if (c < 0x20 || c == 0x7f || std::isspace(c)) err = "--submitter must be one name with no spaces or control characters";
    return err;
}

bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { err = std::string(what) + " needs a value"; return ""; }
            return argv[++i];
        };
        if (a == "--") {
            for (++i; i < argc; ++i) o.passthrough.push_back(argv[i]);
        } else if (a == "--help" || a == "-h") {
            std::string engine;
            for (int k = 1; k + 1 < argc; ++k)
                if (std::string(argv[k]) == "--engine") engine = argv[k + 1];
            usage(engine);
            std::exit(0);
        } else if (a == "--model") o.model = next("--model");
        else if (a == "--config" || a.rfind("--config=", 0) == 0) {
            if (!o.config.empty()) { err = "give --config only once"; return false; }
            o.config = a == "--config" ? next("--config") : a.substr(9);
            if (o.config.empty() || o.config.rfind("--", 0) == 0) { err = "--config needs a file"; return false; }
        } else if (a == "--engine") o.engine = next("--engine");
        else if (a == "--spec") o.spec = next("--spec");
        else if (a == "--community") o.community = true;
        else if (a == "--gpu") o.gpu = next("--gpu");
        else if (a == "--gpu-mode") o.gpu_mode = next("--gpu-mode");
        else if (a == "--gpu-share") o.gpu_share = next("--gpu-share");
        else if (a == "--hardware") o.hardware = true;
        else if (a == "--submitter") o.submitter = next("--submitter");
        else if (a == "--community-dir") o.community_dir = next("--community-dir");
        else if (a == "--fixtures") o.fixtures = next("--fixtures");
        else if (a == "-o") o.format = next("-o");
        else if (a == "--power-label") o.power_label = next("--power-label");
        else if (a == "--logs") o.logs = next("--logs");
        else if (a == "--kld-base") { o.kld_base = next("--kld-base"); o.quality_mod_set = true; }
        else if (a == "--no-windows") o.no_windows = true;
        else if (a == "-r") o.reps = std::atoi(next("-r").c_str());
        else if (a == "--seed") {
            const std::string v = next("--seed");
            if (!all_digits(v.c_str()) || std::strtoull(v.c_str(), nullptr, 10) == 0) { err = "--seed needs an integer >= 1"; return false; }
            o.seed = std::strtoull(v.c_str(), nullptr, 10);
        } else if (a == "--kld-t") { o.kld_t = std::atoi(next("--kld-t").c_str()); o.quality_mod_set = true; }
        else if (a == "--smoke") { o.smoke = true; o.quality_mod_set = true; }
        else if (a == "--quality-top") { o.quality_top = std::atoi(next("--quality-top").c_str()); o.quality_mod_set = true; }
        else if (a == "--quality-role") {
            const std::string r = next("--quality-role");
            if (err.empty() && !basalt::program::quality::parse_role_filter(r, o.quality_role)) {
                err = "--quality-role takes assistant, other, or all";
                return false;
            }
            o.quality_mod_set = true;
        } else if (a == "--quality-max-context") {
            o.quality_max_context = std::atoi(next("--quality-max-context").c_str());
            o.quality_max_context_set = true;
            o.quality_mod_set = true;
        } else if (a == "--quality-boot") {
            o.quality_boot = std::atoi(next("--quality-boot").c_str());
            o.quality_mod_set = true;
        }
        else if (a == "-p") {
            o.sel_prefill = true;
            for (const auto& d : split(next("-p"), ',')) {
                long long t = 0;
                if (!parse_depth(d, t)) { err = "-p: bad depth " + d; return false; }
                o.depths.push_back(t);
            }
        } else if (a == "-t") {
            o.sel_decode = true;
            o.decode = split(next("-t"), ',');
        } else if (a == "--quality") {
            o.quality = true;
            o.quality_ref = next("--quality");
        } else if (a == "--kld") {
            o.kld = true;
            if (i + 1 < argc && all_digits(argv[i + 1])) o.kld_chunks = std::atoi(argv[++i]);
        } else if (a == "--set") {
            const std::vector<std::string> w = split(next("--set"), ' ');
            if (w.size() % 2 != 0) { err = "--set takes FLAG VALUE pairs"; return false; }
            for (size_t k = 0; k < w.size(); k += 2) o.sets.emplace_back(w[k], w[k + 1]);
        } else if (a == "--print-command") o.print_command = true;
        else if (a.rfind("--", 0) == 0) {
            // any other long flag is the engine's, with its value when one follows; a following option
            // (anything starting with '-' that is not a negative number) means the flag is a switch
            o.passthrough.push_back(a);
            if (i + 1 < argc) {
                const std::string v = argv[i + 1];
                const bool option = !v.empty() && v[0] == '-' &&
                                    !(v.size() > 1 && (std::isdigit(static_cast<unsigned char>(v[1])) || v[1] == '.'));
                if (!option) o.passthrough.push_back(argv[++i]);
            }
        } else {
            err = "unknown argument " + a + " (see --help)";
        }
        if (!err.empty()) return false;
    }
    if (o.community) {
        const char* bad = o.sel_decode || o.sel_prefill ? "-t / -p" : o.reps != 1 ? "-r"
                        : !o.config.empty() ? "--config"
                        : o.quality ? "--quality" : o.kld ? "--kld" : o.quality_mod_set ? "--quality / --kld options"
                        : !o.spec.empty() ? "--spec" : !o.engine.empty() ? "--engine"
                        : o.seed ? "--seed" : o.no_windows ? "--no-windows"
                        : o.format != "md" ? "-o" : nullptr;   // engine flags (--set, others) are refused in main, which can ask the engine
        if (bad != nullptr) {
            err = std::string("--community runs the fixed preset: ") + bad + " would make the row incomparable";
            return false;
        }
        if (o.model.empty()) { err = "--community needs --model FILE"; return false; }
        // an engine flag is refused first (in main, which asks the engine whether it is lossy): a run with one needs no submitter
        if (o.passthrough.empty() && o.sets.empty() && !community_submitter_error(o, err).empty()) return false;
    }
    if (!o.community_dir.empty() && !o.community) { err = "--community-dir needs --community"; return false; }
    if (o.reps < 1) { err = "-r needs N >= 1"; return false; }
    if (o.format != "md" && o.format != "json") { err = "-o takes md or json"; return false; }
    if (o.kld_chunks < 1 || o.kld_t < 1) { err = "--kld and --kld-t need values >= 1"; return false; }
    if (o.quality_top < 1 || o.quality_top > 256) { err = "--quality-top needs a value in 1..256"; return false; }
    if (o.quality_max_context < 2) { err = "--quality-max-context needs a value >= 2"; return false; }
    if (o.quality_boot < 0) { err = "--quality-boot needs a value >= 0"; return false; }
    for (const auto& s : o.decode)
        if (s != "conv" && s != "struct" && s != "prose" && s != "grammar") {
            err = "-t: unknown fixture " + s + " (conv, struct, prose, grammar)";
            return false;
        }
    if (o.hardware && !o.config.empty()) { err = "--hardware does not take --config"; return false; }
    if (o.model.empty() && o.config.empty() && o.passthrough.empty() && !o.hardware) {
        err = "give --model FILE, --config FILE or engine arguments after --";
        return false;
    }
    return true;
}

// The server's parser returns NUL-separated words. A command-line option replaces the whole group,
// including switches and flags with more than one value. The GPU options have their own fields.
bool config_defaults(const Options& o, const std::string& engine, std::vector<std::string>& args, std::string& err) {
    if (has_arg(args, "--model")) {
        err = "the config file names the model; do not give --model";
        return false;
    }
    const std::string root = basalt::platform::install_root();
    const std::string python = basalt::platform::python_interpreter(root);
    const auto reply = basalt::platform::capture_output(
        {python, "-I", "-S", root + "/serve/config.py", o.config, fs::absolute(engine).string()}, true);
    if (!reply || !reply->starts_with("--model") || !reply->ends_with(std::string("\0\0", 2))) {
        err = reply && !reply->empty() ? *reply : "cannot read the config with " + python + " and serve/config.py";
        return false;
    }
    bool keep = false;
    for (const auto& word : split(*reply, '\0')) {
        if (word.starts_with("--"))
            keep = !has_arg(args, word) && !(word == "--gpu" && !o.gpu.empty()) &&
                   !(word == "--gpu-mode" && !o.gpu_mode.empty()) && !(word == "--gpu-share" && !o.gpu_share.empty());
        if (keep) args.push_back(word);
    }
    return true;
}

}  // namespace bench_detail
