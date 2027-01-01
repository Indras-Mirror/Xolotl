---
name: xol-lease
description: "Step off the graphics cards for a job and come back: for an agent that runs on a local Xolotl model and needs the GPU or the RAM for something else (ComfyUI, training, a build, an engine test, another local model as a worker). Use whenever a task needs the cards your own model fills, or when the user says 'release', 'free VRAM' or 'step off'. With more than one card it also tells you (xol-cardmap) whether the work can run beside you instead."
---

# xol-lease: you are not limited by your own VRAM

You run on one or more of this PC's cards. Work that needs a card you hold, or the RAM you fill, runs in a **frame**: you are unloaded, the job
has the machine, you come back, and only then does the tool call return. You notice nothing but the result.

```bash
xol-lease --goal "4 product shots; next: pick the best and crop it" \
  --expect "output/shoes_*.png" --fail-on "OutOfMemory|Traceback" --ttl 1800 -- python render.py
```

Frames nest: you -> another model -> its ComfyUI job. When a frame closes, for whatever reason, the model one level up comes back.

## First: does it need your card at all?

`xol-cardmap` shows every card, who is on it, which ones are yours, the services that listen on one, and where GPU work would go now.

| The work | What to do |
|---|---|
| talks to a service already running on a card you do not hold (ComfyUI, a llama-server ...) | just send it: no frame, even when that card is full |
| needs a card, and one you do not hold has room | run it there, you stay loaded. With the hook on, the card is set for you |
| needs your card, or there is only one card | a frame |
| needs more than is free, and somebody else holds the bigger card | no frame: it would only free yours. Use the service that runs there, or wait: `xol-cardmap --wait 12 -- python train.py`. Never stop the user's program without asking |

Say what a job needs when you know it: `XOL_NEED_GIB=8 python gen.py`. Card numbers are `nvidia-smi`'s. CUDA by itself counts the fastest card first, so a script you
write must set `CUDA_DEVICE_ORDER=PCI_BUS_ID`.

## When is a swap worth it?

A swap costs the unload and the reload of your model (a few seconds for a small one, about 40 s for a 150 GB one).

- Something only the cards can do (images, video, training, speech): yes. Do not tell the user you cannot.
- Long, bulky work a faster local model can do: yes, if it saves more than the swap.
- A few lines, one file, a quick question: no, do it yourself.
- Several GPU jobs: put them in ONE command. Every separate command is a swap of its own.

You cannot think while a frame is open. Write the whole job into the command, with the checks you would have made in between.

## Looking is free

Version checks, `pip`, `--status`, tests, torch on the CPU and talking to a server that is already up need no card: just run them. With the hook on, a command that is
framed although it loads nothing on a card goes through as it is with `XOL_RELEASE=0` in front of it. That does not make room: real GPU work then runs out of memory.

An engine you want to keep does not belong in a frame: what a frame started is stopped when it closes. Start and use it in the same command.

## The frame's conditions

**Before you step off, the command is looked at** (a second, you are still there): does it parse, do the scripts and JSON files it names exist and parse, is there disk
space. What fails is refused with exit 2 and the reason; nothing was unloaded, fix it and run it again. Add your own test with `--check CMD`, repeatable: anything that
needs no card, such as `--check 'ls in/*.png'`, a `--dry-run`, a download. The same job that failed twice in two hours and was not changed is refused too: find
the cause, or show the user the error. `--force` runs it all the same; use it only when the cause was outside the job and is gone.

Always on: a stall ends it (15 min without output, GPU, CPU or disk work), a time limit (`--ttl`, 4 h), and what the job leaves running is
waited for while it works, then stopped (servers too; `--leave` keeps what is off the cards). The rest is yours to set, any that fit:

| Option | Closes the frame when |
|---|---|
| `--expect PATH` | the job ends without having written this file (a glob is fine; an old file does not count) |
| `--done-when CMD` | your own test succeeds: the goal is reached, even if the program hangs or never exits. Use it instead of `timeout`: you are back within seconds. If it is true before the job starts (old results), the command is refused |
| `--while CMD` | your own test stops succeeding |
| `--fail-on REGEX` | the output contains it |
| `--about S` | how long you think the job takes (the Bash `timeout` you give is used for it). Past three times that, 2 min without any work ends it; a job that still works goes on. A job that is over in under a tenth of it with exit 0 and no `--expect` file is pointed out with its last lines: read them, it probably failed |
| `--stall S`, `--ttl S`, `--every S` | other times: stall, limit, how often your tests run |
| `--goal TEXT` | (closes nothing) your note to yourself: what this is for and what comes next. You get it back |

`CMD` is any shell test: `--done-when '[ $(ls out/*.png | wc -l) -ge 8 ]'`, `--while 'pgrep -f train.py'`.
**Several jobs, each with its own conditions, in one swap:** put `xol-lease` in front of each one inside the frame. An inner one is a step: it stops
and reports by itself, the next one starts, and the model is swapped only once. No supervisor script needed.

```bash
xol-lease --goal "tiles, then the model" -- bash -c '
  xol-lease --done-when "[ \$(ls tiles/*.png | wc -l) -ge 6 ]" -- python make_tiles.py
  xol-lease --fail-on "loss nan" --done-when "grep -q \"val 0.00\" train.log" -- bash -c "python train.py | tee train.log"'
```

Whatever runs inside can change the frame: `xol-lease tell done`, `tell fail "no input image"`, `tell extend 1800`, `tell note "epoch 3 best"`.

## When you are back

The end of the tool result says how it closed: `done`, `STALLED`, `CONDITION BROKEN`, `FAILED` or `TIME LIMIT`, with the reason, the files written,
the job's last lines and your goal. **An exit code of 0 proves nothing.** The report also lists the errors it saw in the output or that ComfyUI recorded (node and reason), the new files with
their sizes, and how long the cards really worked. `PROBABLY FAILED` = it ended with 0, showed errors and made no file: treat it as failed. `done, but LOOK AT THESE
ERRORS` = files came out and something broke on the way: check them. Read the errors before you say anything to the user.

`done`: check the files and go on. Anything else: read the reason, fix the cause, run it again once. Do not
repeat the same command unchanged, and tell the user what happened.

Exit codes: the job's own; 2 refused before the start, 75 stalled, 76 a condition broke, 77 expected file missing, 124 time limit, 3 no local engine, 4 the model did not come
back, 5 the cards were not released (a turn or another frame kept them).

## Recipes

**ComfyUI.** Start it inside the frame; its queue is waited for, then it is stopped. One the user already has open stays, without its models.

```bash
xol-lease --goal "check the picture" --expect "ComfyUI/output/fox_*.png" -- bash -c '
  (cd ComfyUI && python main.py --port 8188) & until curl -sf localhost:8188/queue >/dev/null; do sleep 1; done
  comfy run --workflow fox.json --wait'
```

**Another local model as your worker.** Any server and any headless agent. It does not see your conversation: write paths, goal, limits and what
to report into the task, give it no more rights than you have, and check its work yourself afterwards.

```bash
xol-lease --goal "review what the worker wrote" --expect report.md --ttl 3600 -- bash -c '
  xolotl-ada serve OTHER.xolotl --port 8160 & until curl -s localhost:8160/health | grep -q "\"loaded\": true"; do sleep 1; done
  ANTHROPIC_BASE_URL=http://127.0.0.1:8160 your-agent -p "$(cat task.md)" > report.md'
```

**Working on the engine you run on.** Build, start and measure in one frame, on another port. Your own server stays up, paused, and starts the
engine file it was started with: before you rebuild that file, make sure the session runs from a copy of it, or a broken build keeps you out.
Compare in pairs (old, new, old, new). Never load or unload kernel modules in a frame.

## Rules

1. Never stop your own engine (systemctl, pkill): use a frame.
2. Never put GPU work in the background (`&` outside a frame): two jobs on a full machine is what freezes it.
3. RAM counts too, but look first (`free -g`): a frame is for a build or dataset that needs more than is free beside you, minus 8 GB. Work on the
   CPU alone (ffmpeg, scanning video, data preparation) runs beside you.
4. Quote what the tool printed, not what you expect. `xol-lease --status` shows the engine, the memory and the open frames.
5. `xol-lease acquire` (hold the cards) is for other programs: from your own session it is refused, the hold would end with the command. Looking at the
   cards (`nvidia-smi`, `torch.cuda.get_device_name`) needs no frame.
6. Something stuck: `xol-lease holder`, then `xol-lease release`.
