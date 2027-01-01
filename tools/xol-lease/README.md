# xol-lease: let a local model use the GPU it is running on

An agent on a big local model has a problem: the model fills both cards and most of the RAM, so the agent cannot render a picture, train, build or
start a second model without choking the PC. `xol-lease` runs such a job in a **frame**:

1. the model steps off the cards (VRAM and RAM are freed, new requests are held off),
2. the job runs,
3. whatever it left on the cards is waited for or stopped,
4. the model comes back, and the agent reads how it went.

```bash
xol-lease --goal "then crop the best one" --expect "out/*.png" --fail-on "Traceback|OutOfMemory" -- python render.py
```

The caller says what the job should look like (a file that must exist, a test that must stay true, an error that must not appear, a time limit).
As soon as that no longer holds, or nothing moves any more, the frame is closed, the model returns, and it is told why. Frames nest, and several jobs can each have their own conditions in one swap.

With DeepSeek-V4.1-Flash-1214 (155 GB pack, RTX 4090 + 3060, 110 GB of RAM, 22 Dec 2026) stepping off takes 7 to 10 s and coming back 30 to 40 s.

## Set up

Linux with a systemd user session, `nvidia-smi`, Python 3.9+, and a model served by Xolotl ([Xolotl-Ada](../../src/ada/README.md), or the older `serve.server`).

```bash
ln -s "$PWD"/tools/xol-lease/{xol-lease,xol-cardmap} ~/.local/bin/       # links, not copies: they use the hook file beside them
xol-lease --status                                  # finds the engine on 127.0.0.1:8xxx; else --url or $XOL_URL
```

**More than one card: look first.** `xol-cardmap` shows who is on which card, which one your model holds, the services that listen on one, and where GPU work would go now. For example:

```text
your engine: http://127.0.0.1:8166, on card(s) 0
card 0  NVIDIA GeForce RTX 3060        1.2 of  12.0 GiB free   <- your engine
card 1  NVIDIA GeForce RTX 4090       20.9 of  24.0 GiB free
--> card 1 has 21 GiB free: GPU work runs there beside your model, no frame.
```

`xol-cardmap --wait 12 -- python train.py` waits until a card the model does not hold has 12 GiB free and starts the job there. `--json` is for scripts.

**Keep the conversation warm.** Start Xolotl-Ada with `--conversation-cache-disk-mib 8192 --conversation-cache-dir DIR` and the chat is saved when
the model leaves (71 MB for 73K tokens) and read back when it returns: the next turn took 2.6 s instead of 47 s. The files hold your
conversations, so choose the folder accordingly.

**The skill.** [SKILL.md](SKILL.md) teaches an agent when a swap is worth it and how to set the conditions. For Claude Code:
`mkdir -p ~/.claude/skills/xol-lease && cp tools/xol-lease/SKILL.md ~/.claude/skills/xol-lease/`.

**The hook (optional).** `xol-lease-hook` is a `PreToolUse` hook for `Bash`: it recognises GPU work (training, torch scripts, ComfyUI, nvenc, a second
engine, a big build when RAM is short), decides where it runs, and refuses commands that would stop the model's own engine. Nothing happens unless `XOL_RELEASE=1` is set.

| The cards now | What the hook does |
|---|---|
| a card the model does not hold has room (6 GiB, or what the job needs) | the job runs there, the model stays loaded |
| the job talks to a service on such a card (ComfyUI, a llama-server ...) | untouched: the service uses its own memory, even on a full card |
| the room has to come from the model's own card, or there is only one card | a frame |
| somebody else holds the bigger card | refused, with who holds it and the ways out: a frame would only free the smaller card |

`XOL_NEED_GIB=8` in front of a command says what it needs. With the `PostToolUse` entry it also learns: a program that ran out of card memory is remembered
(`~/.local/share/xol-lease/gpu-programs.json`), and next time it goes only where there is more room. With `SessionStart` the model is told once which card it is on.

```json
{ "hooks": {
  "PreToolUse":  [ { "matcher": "Bash", "hooks": [ { "type": "command", "command": "/path/to/Xolotl/tools/xol-lease/xol-lease-hook" } ] } ],
  "PostToolUse": [ { "matcher": "Bash", "hooks": [ { "type": "command", "command": "/path/to/Xolotl/tools/xol-lease/xol-lease-hook" } ] } ],
  "SessionStart": [ { "hooks": [ { "type": "command", "command": "/path/to/Xolotl/tools/xol-lease/xol-lease-hook" } ] } ] } }
```

**Card numbers.** `nvidia-smi` counts by PCI slot, CUDA by itself puts the fastest card first, so `CUDA_VISIBLE_DEVICES=0` can mean another card than `nvidia-smi`'s 0. The
hook reads a number typed on the command line as `nvidia-smi`'s and sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` for it. A script of yours has to set it itself.

```bash
XOL_RELEASE=1 ANTHROPIC_BASE_URL=http://127.0.0.1:8150 BASH_MAX_TIMEOUT_MS=18000000 your-agent
```

The format is Claude Code's; we run it in an agent of our own that takes the same hooks and have not tested it in Claude Code itself. `XOL_RELEASE_DEBUG=1`
says why a command was left alone. The hook reads a Python program by its syntax tree, so version checks, `pip`, torch on the CPU and a mention in a
string are left alone; `XOL_RELEASE=0` in front of a command runs it without a frame. An agent that moves a long command to the background sends its next request while the model is away: Xolotl-Ada answers
503 with `Retry-After` until the frame closes, so give the command a long timeout.

## What it takes care of

- **Jobs that cannot work.** Before the model steps off, the command is checked: it parses, the scripts and JSON files it names exist and parse, there is disk space, and your own
  `--check CMD` succeeds. Otherwise it is refused within a second and the model stays. The same job is also refused after it failed twice in two hours without a change. `--force` overrides both.
- **Jobs that fail quietly.** A script that swallows its error ends with 0. The report names the errors seen in the output, a failed ComfyUI node with its reason, and the new files.
  With errors and no file it says `PROBABLY FAILED`.
- **Killed jobs and closed windows.** Agents stop a command with SIGKILL, so a trap would never run. A guard in a systemd unit of its own brings the model back.
- **Things left behind.** The job runs in a systemd scope, so everything it started is known. A ComfyUI with an empty queue is stopped; one that was
  open before stays and only drops its models, or is left alone when it runs on a card the model does not hold; work in the background is
  waited for while it is busy, and everything else the job started (servers, watchers) is stopped when the frame closes. `--leave` keeps it.
- **Overload.** The job may use the free RAM less 8 GB. The model loads only when the memory is really free again, and gets what is left if another program holds some.
- **Two jobs at once** wait for each other. A frame inside a frame of the same engine is a step: its own conditions, no second swap.
- `serve.server` has no pause, so another client's request can load the model back early there; Xolotl-Ada refuses it.

Services a job starts with `systemd-run` are outside its scope: name them `something-f$XOL_FRAME` and they are stopped with the frame.

## Tests

```bash
python3 tools/xol-lease/tests/test_hook.py          # seconds
python3 tools/xol-lease/tests/test_cards.py         # half a minute: beside, service, frame or refused, on fake cards
python3 tools/xol-lease/tests/test_back.py          # half a minute: bringing the model back by hand
python3 tools/xol-lease/tests/test_checks.py        # a minute: what is refused, and what the report says
python3 tools/xol-lease/tests/test_frames.py        # a minute; all of them run against fakes and leave the cards alone
```

MIT, like the rest of Xolotl.
