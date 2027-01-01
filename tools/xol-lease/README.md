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
ln -s "$PWD/tools/xol-lease/xol-lease" ~/.local/bin/
xol-lease --status                                  # finds the engine on 127.0.0.1:8xxx; else --url or $XOL_URL
```

**Keep the conversation warm.** Start Xolotl-Ada with `--conversation-cache-disk-mib 8192 --conversation-cache-dir DIR` and the chat is saved when
the model leaves (71 MB for 73K tokens) and read back when it returns: the next turn took 2.6 s instead of 47 s. The files hold your
conversations, so choose the folder accordingly.

**The skill.** [SKILL.md](SKILL.md) teaches an agent when a swap is worth it and how to set the conditions. For Claude Code:
`mkdir -p ~/.claude/skills/xol-lease && cp tools/xol-lease/SKILL.md ~/.claude/skills/xol-lease/`.

**The hook (optional).** `xol-lease-hook` is a `PreToolUse` hook for `Bash`: it recognises GPU work (training, torch scripts, ComfyUI, nvenc, a second
engine, a big build when RAM is short), puts it in a frame, and refuses commands that would stop the model's own engine. Nothing happens unless `XOL_RELEASE=1` is set.

```json
{ "hooks": { "PreToolUse": [ { "matcher": "Bash", "hooks": [ { "type": "command", "command": "/path/to/Xolotl/tools/xol-lease/xol-lease-hook" } ] } ] } }
```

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
  open before stays and only drops its models; work in the background is
  waited for while it is busy, and everything else the job started (servers, watchers) is stopped when the frame closes. `--leave` keeps it.
- **Overload.** The job may use the free RAM less 8 GB. The model loads only when the memory is really free again, and gets what is left if another program holds some.
- **Two jobs at once** wait for each other. A frame inside a frame of the same engine is a step: its own conditions, no second swap.
- `serve.server` has no pause, so another client's request can load the model back early there; Xolotl-Ada refuses it.

Services a job starts with `systemd-run` are outside its scope: name them `something-f$XOL_FRAME` and they are stopped with the frame.

## Tests

```bash
python3 tools/xol-lease/tests/test_hook.py          # seconds
python3 tools/xol-lease/tests/test_back.py          # half a minute: bringing the model back by hand
python3 tools/xol-lease/tests/test_checks.py        # a minute: what is refused, and what the report says
python3 tools/xol-lease/tests/test_frames.py        # a minute; all of them run against fakes and leave the cards alone
```

MIT, like the rest of Xolotl.
