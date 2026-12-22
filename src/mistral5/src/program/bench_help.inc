// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.
#define XOLOTL_BENCH_HELP_RUN \
    "  -t LIST            decode fixtures, any of conv,struct,prose,grammar (grammar is opt-in: runs struct.ids\n" \
    "                     under a matching JSON-array schema and passes --grammar on unless overridden); they\n" \
    "                     always run in that order, because draft state carries across requests: one fixture\n" \
    "                     alone does not match a full run\n" \
    "  -p LIST            prefill depths in tokens (16384,32768,65536,131072; 32k style also accepted)\n" \
    "  -r N               repetitions of the whole set (default 1); with N > 1 the table shows mean +- stddev\n" \
    "                     and the first repetition is the cold one\n" \
    "  --quality FILE     the quality suite against a stored BF16 .safetensors reference: KLD / top-1 / PPL\n" \
    "                     with conversation-level bootstrap error bars. Alone it runs only the quality suite;\n" \
    "                     with -p / -t it runs after them\n" \
    "  --smoke            quality suite: fixed smoke slice (every 20th conversation shorter than 5000 tokens)\n" \
    "  --quality-top K    quality suite: top-K ids written per row by the engine (default 256, 1..256)\n" \
    "  --quality-role R   quality suite: rows to score: assistant (default), other, or all\n" \
    "  --quality-max-context N  quality suite: --max-context N for the engine (unless overridden after --)\n" \
    "                     and skip conversations longer than N (default 5120)\n" \
    "  --quality-boot B   quality suite: conversation bootstrap resamples, fixed seed 0 (default 2000)\n" \
    "  --kld [N]          the wikitext KLD gate on N chunks (default 20): PPL / KLD / top-1 against --kld-base,\n" \
    "                     through the decode path, adaptation off, --spec 5. Alone it runs\n" \
    "                     only the gate; with -p / -t it runs after them\n" \
    "  --kld-base FILE    llama.cpp KL-divergence base for the wikitext KLD gate\n" \
    "  --kld-t T          tokens per verify window in the wikitext KLD gate (default 3)\n" \
    "  --seed N           sampling seed (N >= 1) sent with every decode request, so the sampled fixtures\n" \
    "                     (conv, prose) give the same text on every run; without it each request is seeded\n" \
    "                     from the clock\n"
#define XOLOTL_BENCH_HELP_COMMUNITY \
    "  --community        the fixed preset \"community-1\" for the public benchmark table: the three decode\n" \
    "                     fixtures, a 16384-token prefill and a 65536-token prefill, once each, with int8 KV cache\n" \
    "                     where the model takes it, else the KV format the model's adapter names for community rows, else its own default (the row records the model and the\n" \
    "                     KV format used), and the engine's own defaults otherwise (no warm-up, no repetition, drafting at its\n" \
    "                     default). The decode fixtures and each prefill run in their own fresh engine process, so\n" \
    "                     every number is cold. Prints the table, writes the row to its own file, runs/MODEL/ID.json, and prints it; the ID is a hash of the\n" \
    "                     setup (submitter, model, quant, GPUs, CPU, RAM, system), so a run of the same setup overwrites its file and keeps its notes. prefill_16k_tps and\n" \
    "                     prefill_64k_tps = engine tokens/s of those requests; the row also records the CPU, the RAM read speed and, per GPU, the\n" \
    "                     PCIe link (maximum generation and width) and the pinned host-to-device copy speed, measured before the engine starts; decode_tps = tokens / decode time\n" \
    "                     summed over conv, struct and prose (token-weighted); the per-fixture decode speeds, acceptance and draft length and the engine\n" \
    "                     arguments are recorded too. Needs NVML for the GPU names, VRAM and enforced power limits. Only\n" \
    "                     --model, --submitter, --community-dir, --fixtures, --logs and --print-command may be given with it:\n" \
    "                     any other option or engine flag would make rows incomparable and is refused\n" \
    "  --submitter NAME   the name shown in the table, written into the row (required with --community)\n" \
    "  --community-dir DIR  the community folder the run file is written under, DIR/runs/MODEL/ID.json (default: docs/community\n" \
    "                     of the checkout this build came from); when it cannot be written the row is printed instead\n"
#define XOLOTL_BENCH_HELP_HARDWARE \
    "  --hardware         measure and print this machine's CPU, RAM read speed and, per GPU, PCIe link and\n" \
    "                     host-to-device copy speed (the figures --community records), then exit; no model, no engine\n"
#define XOLOTL_BENCH_HELP_ENGINE \
    "  --model FILE       a .xolotl model file\n" \
    "  --config FILE      read the model, GPUs and engine flags from a single-model serve config (needs Python).\n" \
    "                     Command-line flags win. Cannot be used with --model, --community or --hardware\n" \
    "  --gpu A,B,..|all   the GPUs, as for the server and the engine (default: GPU 0 alone); --gpu-mode MODE and\n" \
    "                     --gpu-share A,B,.. as for the engine (two or more GPUs need a mode; --community takes all three). Every\n" \
    "                     other --flag is an engine flag, passed on as given (same names as `xolotl`; the engine\n" \
    "                     rejects a bad one at startup); --print-command shows the command and exits\n" \
    "  --engine BIN       engine binary (default: xolotl beside this program, else the build's)\n" \
    "  --set \"F V ...\"    FLAG VALUE pairs that replace or add engine arguments (repeatable)\n" \
    "  --spec N           speculation window for the engine (--spec N, e.g. 7; also --spec after --); without it\n" \
    "                     the engine default (speculation with the pack drafter, window 8); --spec 0 is a\n" \
    "                     plain-decode baseline\n"
#define XOLOTL_BENCH_HELP_OUTPUT \
    "  -o md|json         a markdown table (default), or the full detail as JSON on stdout: per-repetition\n" \
    "                     values, tokens, drafted, accepted, ms/window, verify ms by window width, GPU names,\n" \
    "                     driver, clocks, model, expert tiers, engine arguments, lossy flags\n" \
    "  --power-label W    the power limit to print, instead of the one read from the GPU\n" \
    "  --logs DIR         keep the engine log, the draft log and the quality rows there\n" \
    "  --no-windows       do not ask the engine for the per-window log (no window statistics)\n"
