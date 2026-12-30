# GPUs

Three settings say how a run uses its cards. The engine never picks a mode or a cut for you: `gpu-mode` decides, `gpu-share` sets
the proportions, and a mode the model cannot run, or a card that would hold nothing, is refused with the reason before the load.

They mean the same in the server (`"gpu"`, `"gpu-mode"` and `"gpu-share"` in a model entry, or `--gpu`, `--gpu-mode`, `--gpu-share`),
in `xolotl` itself and in `xolotl-bench`. The server also supports `gpu-mode pool`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | a number (`0`), a list (`0,1`, `1,0,2`) or `all` | GPU 0 alone; one warning at start names the other visible cards (only when `gpu` is unset) |
| `gpu-mode` | `peer`, `split`, `pool` (server); `tensor` parses but every model refuses it | none; required when `gpu` names two or more cards, an error with one |
| `gpu-share` | one positive number per card, in the order of `gpu` (`3,1`) | by the mode ([shares](#shares)); an error with one card |

- Cards are numbered as `nvidia-smi` numbers them. The first card listed is the main card; `all` is every visible card in order, so
  GPU 0 is the main card. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list.
- The main card can be Blackwell (sm_120) or Ada (sm_89, depending on the build). A later card must match the main card, except a
  peer or helper card of sm_89 (Ada) in a build with `-DPEER_ADA=ON`, or of sm_86 / sm_80 (Ampere, such as an RTX 3060 or RTX 3090)
  in one with `-DPEER_AMPERE=ON` ([older peer card](#an-older-peer-card)).
- A number past the visible cards or a card listed twice stops the start with an error.
- **Idle cards:** with `gpu` unset and more cards visible, every model warns once at start (`GPU 1 (RTX 5060 Ti) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`), in the CLI, the server and the bench. It is a warning, not an error. Naming a
  card (`gpu 0`) is a choice and prints nothing.
- **Refused values:** `gpu: auto`, a `gpu` list without a `gpu-mode`, and per-card tuning flags are errors, with the
  valid forms in the message ([upgrading](../changelog/0.5.7.md#upgrading)).

```
gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 (bandwidth)
```

The start prints this line before the load and each card's part after it. The direct engine's `--gpu-plan` checks the model's modes,
prints the choice and shares as one JSON object, and exits. The `xolotl serve` subcommand starts the Python server.

### What fits: the plan's memory section

`--gpu-plan` also dry-runs the start's memory on the chosen cards: it opens a context on each card to read its free memory, reads
the pack's header, metadata and small sections (`dense.index`, `experts.layout`, the tokenizer), and lays out what the start
would place there with the same sizes the start uses. No weight is read, so the plan works on a pack that holds only those
ranges. Pass the flags you would start with (`--max-context`, `--kv`, `--gpu`, `--gpu-mode`, `--ple-io`, `--vram-reserve-mib`,
`--expert-cache`); the plan answers for them, and for every `--kv` value gives the largest context that starts and the largest that
keeps all routed experts on the cards with the whole context in use.

To plan the dynamic image reader, add the bare engine switch `--vision`. The server launcher spells it `--vision dynamic`.

```
xolotl --model pack.xolotl --serve --kv int8 --max-context 262144 --gpu 1 --gpu-plan
```

The memory section of that answer on a 16 GB card, two of its five `largest_context` entries kept (bytes throughout):

```json
"memory": {
  "kv": "int8", "context": 262144, "verdict": "ram", "why": "",
  "experts": {"total": 10240, "bytes": 18119557120},
  "cards": [{
    "device": 0, "visible": 1, "role": "main", "free": 16516710400, "total": 16660430848,
    "reserve": 570425344, "weights": 2732589056,
    "kv": {"bytes": 123153408, "per_token": 12100, "full": 3245534208},
    "workspace": 235979936, "runtime": 494385984, "vision": 0,
    "experts": {"count": 6984, "full": 5219, "bytes": 12359780352, "share": 0.682},
    "used": 15945888736
  }],
  "host": {"experts": 5021, "expert_bytes": 18119557120, "ple_mode": "direct", "ple": 0,
           "pinned": 1264386048, "total": 19383943168, "available": 122246189056},
  "largest_context": {"fp16": {"starts": 537600, "fits": 0}, "int8": {"starts": 977920, "fits": 0}}
}
```

| Field | Meaning |
| --- | --- |
| `kv`, `context` | The `--kv` value and context planned: the flags', or the model's defaults. |
| `verdict` | `fits`: it starts with all routed experts on the cards, and they stay there with the whole context in use. The amounts listed under `host`, including an in-RAM n-gram table, can still take RAM. `ram`: it starts, with routed experts in RAM (at start, or once the context's KV has taken their room). `no`: the start refuses. |
| `why` | For `no`, what is short, in the start's own words. |
| `experts` | The model's routed experts and their bytes (0 for a dense model). |
| `cards[]` | Each card in the start's order: `device` (the start's CUDA number, 0 the main card), `visible` (its place in the plan's `cards` list), `role` (`main`, `peer` for a card that holds experts beside it, `split` for a card that runs later layers). |
| `free`, `total` | The card's memory as read before the start, `free` with `reclaimed`. |
| `reclaimed` | What `--plan-reclaim-mib` counted free on the card on top of the driver's figure (0 without it). |
| `reserve` | What the start keeps free on it: the VRAM reserve, and for a KV pool the spare it leaves beside it. |
| `weights` | Dense weights and the copies the start makes of them: int8 and FP8 forms, the head, the drafter, the decode windows' copies. |
| `kv.bytes`, `kv.per_token`, `kv.full` | The KV and recurrent state the start backs, what one more position adds, and the whole context's. A KV pool backs nothing at start and grows as a conversation does; an elastic KV backs its first cells and takes the rest from the expert cache's last slots. With `--kv-pool full` or a count of tokens (and `--max-running` slots) the start holds the floor up front, so `kv.bytes` is that floor on each card, laid out as the start lays it out: `full` is every slot at the whole context (`kv.full` for one slot), a count is whole conversations of the context and the rest in one. The experts, the verdict and `largest_context` are counted after it, and a floor the card cannot hold is verdict `no` with the start's own refusal and the count of tokens that does fit. |
| `workspace` | The prompt and decode-window buffers held beside the caches. |
| `runtime` | What the start allocates after it sizes the expert cache: graphs, the CUDA runtime's own memory, the mapping of page-locked RAM, what the first requests add. |
| `vision` | The image encoder on the card. |
| `experts.count`, `experts.full`, `experts.share` | Routed experts on the card at start, once the whole context is in use, and the share of all of them. |
| `used` | The card's memory the start takes: `weights`, `kv.bytes`, `workspace`, `runtime`, `vision` and the experts. |
| `host.experts` | Routed experts no card holds once the whole context is in use: the CPU reads them from RAM. |
| `host.expert_bytes` | RAM that holds experts. The `qwen4exp` page-locked copy is sized up to the whole expert set, and the start refuses a machine whose RAM cannot hold it. |
| `host.ple_mode`, `host.ple` | For a model with an n-gram table: `--ple-io` (`direct` reads rows from the drive, `ram` holds the table in RAM) and the RAM it takes. |
| `host.pinned`, `host.total`, `host.available` | Other page-locked buffers (the token embedding, codebooks, the checkpoint pool), the sum, and the RAM available before the start. |
| `largest_context` | For each `--kv` value the model takes: the largest context (in steps of 1024) that starts, and the largest that is `fits`. 0: none. |

A model whose start sizes its memory as it allocates, without a dry run, answers `"memory": null` with `"memory_reason"` beside it.
The dry run covers:

- Qwen4 and Flash-Next (`qwen4exp`): one card; peer with any number of peers, the experts the main card's cache leaves out and copies
  of its coldest dealt over the peers by their free memory, as the start deals them; split over any number of cards, at the cut the
  start picks, each card's layers, weights, KV and expert cache of its own layers.
- Qwen3.5/3.6/3.8 (`qwen35`, `qwen35moe`): one card, and split over any number of cards at the start's cut, each card's layers,
  weights and cells.
- Gemma 4: one card.
- Muse Glimmer 1.5: one card, and split over any number of cards at the start's cut (the main card filled first), each card's
  layers, weights and cells.
- Mistral 5 Nano: one card, and peer with up to five cards (experts, a block of layers each); split is refused. A decode or batch
  window's pairs for the second cards go from card to card, with no host step, when every second card can reach the main card in
  both directions; otherwise they go through the host. Prompt chunks and the drafter always use the host.
- Inkling 2: one card (the experts that leave for RAM, as the start picks them); peer, those experts dealt to the second card;
  split at the start's cut, each card with every expert of its layers.
- DeepSeek V4.1 Flash, Hy4-flash and ERNIE 5.5 Flash: one card, and peer with any number of peers. The expert tier's placement as
  the start sizes it: the homes each card holds through a prompt at the whole context, the copies beside a short prompt at start,
  the second cards' blocks of layers, and what the RAM tier and the file hold.

The other modes and models answer `null` with the reason, Qwen3.8-27B's peer mode (prompt layers on the second card) among them.
The plan of a split is the start's cut: a card's `kv` is the cells the cut makes room for, which the start backs as conversations
use them.

#### A start that replaces a running server

A server already running on the cards holds memory that its own restart frees. To plan the start that replaces it, pass that
memory per card with `--plan-reclaim-mib`, in MiB and by `--gpu` number; the plan counts it as free everywhere it reads a card's
free memory (the cards' figures, the verdict, `largest_context`, the split's cut), up to the card's total, and reports it per card
as `reclaimed`. The memory a server's processes hold is in `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory`.

```
xolotl --model pack.xolotl --serve --kv int8 --gpu 0,1 --gpu-mode peer --plan-reclaim-mib 0:21504,1:3100 --gpu-plan
```

A card the plan does not use is left out; the flag is refused without `--gpu-plan`.

## Modes

- **peer:** the main card runs every layer and decodes; the other cards help. What they do depends on the model: hold and compute
  experts of a mixture of experts, read the last layers of a long prompt, or both.
- **split:** the layers are divided between the cards in order; each card holds its layers' weights and their KV cache and
  recurrent state, and a window or prompt chunk crosses from one card to the next. The cut follows the shares.
- **tensor:** every layer sharded across the cards. The name is reserved; no model runs it.

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#memory) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [DeepSeek-V4.1-Flash](../models/deepseek41.md#cards) | up to 5 cards: experts, a block of layers each | 2 cards | refused |
| [Hy4-flash](../models/hy4-flash.md#cards) | up to 4 cards: experts, a block of layers each | 2 cards: layers up to a cut, the rest with the head | refused |
| [Qwen3.8-27B](../models/qwen38-27b.md#cards) | 2 cards: the last layers of long prompts | up to 8 cards | refused |
| [Inkling 2 Mini](../models/inkling2.md#two-cards) | 2 cards: the experts that spill from the main card | 2 cards | refused |
| [ERNIE-5.5-Flash](../models/ernie55.md#cards) | up to 6 cards: experts, a block of layers each | 2 cards | refused |
| [Mistral 5 Nano](../models/mistral5.md#two-cards) | up to 6 cards: experts, a block of layers each; an sm_86 peer with `-DPEER_AMPERE=ON` | refused | refused |
| [GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards) | 2 cards: experts, a block of layers sized to the peer's room; an sm_89 peer with `-DPEER_ADA=ON` | refused | refused |
| [MiniCPM-o 5.5](../models/minicpm-o-5.5.md#two-cards) | 2 cards: the least used EXL3 experts of every layer, one conversation at a time; an sm_86 peer with `-DPEER_AMPERE=ON` | refused | refused |

A mode a model refuses is an error that names the modes it runs, for example `gpu-mode split: DeepSeek-V4.1-Flash does not run it; it runs
peer`. More cards than a mode takes is refused with the most it takes. One mode per run.

## Request pooling

With `xolotl serve --gpu 0,1 --gpu-mode pool`, the server runs one single-GPU engine per selected card. In a config file
set `"gpu": "0,1", "gpu-mode": "pool"` in the model entry. `gpu: all` uses every visible card. Each card needs room for
its own model and KV cache. The slot limit `max-running` applies per replica; a list gives each card its own, in the
order of `gpu` (`"max-running": "16,8"` runs 16 slots on the first card and 8 on the second), for cards of different
sizes. Pool mode has no `gpu-share` setting.

Clients use the same model alias for every request. The server sends each request to the least full replica (its
outstanding requests over its slots; with equal slots, the one with the fewest) when it has no affinity. A session ID keeps the conversation on the last replica that served it.
Without a session ID, the default is to prefer the replica with the longest recently seen prompt prefix. Both preferences use a
less busy replica when the preferred replica is full and the other has room. Replicas tied on both load and slot count take turns receiving new session IDs.

With `--pool-spread` (config `"pool-spread": true` in `server`), requests without a session ID go to the replica
with the fewest outstanding requests. If loads are equal, the longest shared prefix still wins. Session routing
uses the same policy with or without this option. Spreading can require reading a prompt again on a colder replica.

Each response is generated on one GPU. `/metrics` reports the aggregate generation rate and each replica's GPU and
state. When the router switches to another configured model, it waits for requests on every replica to finish.

## Shares

Shares are normalized to sum to 1 and stay fixed for the run. What a share divides depends on the mode:

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start |
| peer, experts | the experts the main card does not hold, dealt hottest first to the peers; the main card fills first. Flash-Next and Qwen4-35B-A3B then deal copies of the main card's coldest experts until the peers' room is gone | the peers' measured host links when the model measured every peer, otherwise their free VRAM |
| peer, prompt layers | the layers of a long prompt's chunk: the main card reads the first part, each card the next by share | memory bandwidth |
| peer, the main card's hot share | only with `gpu-share`: Flash-Next interleaves the hottest experts between the main card and a peer by share | off: the main card keeps the hottest |

A part that still does not fit its card is refused with the numbers (what it needs, what is free); lower that card's `gpu-share`,
`max-context` or `max-running`. A split cut that already fits is left as the share of every byte. Without `gpu-share`, one that does
not fit moves layers onto a card with room before the refusal. A peer that would hold nothing (the main card holds every expert,
or its room is gone) is refused too, with `use gpu 0`. Flash-Next and Qwen4-35B-A3B refuse a peer only when its room is gone: beside a
main card that holds every expert a peer holds copies only.

## Peer mode

- **Experts (Flash-Next, DeepSeek, Hy4-flash, Inkling, ERNIE-5.5, GLM-5.3-Flash).** Each peer holds experts the main card does not and computes their rows in
  every decode window, following the conversation like the main card's cache. The rows are the main card's kernels' rows, so where an
  expert sits does not change them. Flash-Next and Inkling deal the experts one by one, hottest first; DeepSeek, Hy4-flash, ERNIE-5.5 and
  GLM-5.3-Flash give each peer a contiguous block of layers, sized to its room - for one GLM peer that is the whole model, holding as
  many experts of every layer as its VRAM pays for (`expert homes of 288 per layer: main card 0, second card 49, RAM 239`).
- **Prompt rows.** A peer also computes its experts' share of each prompt chunk: any chunk on a peer as fast as the main card,
  chunks up to 2,559 rows on a slower one (a slower card costs a longer chunk more than the experts it saves the main card's link).
  A model whose session reads no prompt stages has no share to take, and its peer computes expert rows only - GLM-5.3-Flash is that
  model, and it asks for no prompt-staging buffers at all. Inkling prices each layer's take with the shared `peer_take` price. At
  load, an estimated row distribution decides which layers the peer prefill arena holds host copies of (filled at load); at prompt
  time, the take of a chunk is computed from that chunk's real routed rows, and the second card computes that share of the layer's
  rows; the main card runs the rest (from the spill arena where the layer is held, from its own copies otherwise). The arena is
  taken for a layer only when the second card's host link is the slower of the two and the arena's future is clearly faster; a layer
  that declines crosses to the second card as it does without it. The second card's prompt lane and its page-locked row buffers are
  opened once, on the first layer of a read that needs a non-zero share, and stay open for every read after them, until the prompt
  path is torn down; a read whose shares are all zero never opens them. If the lane cannot be opened for a layer the arena does not
  cover, the whole prompt read fails (a `xolotl::log::warn` line with the reason is the operator's clue) - a large prompt can fail
  on a card that is out of room rather than run slower.
- **Prompt layers (Flash-Next, Qwen3.8-27B).** A long fresh part of a prompt is read as a pipeline over the cards while no other
  conversation decodes: the main card reads the first layers of a chunk and hands it on, a peer reads the next layers while the cards
  before it read the next chunks, and the main card reads the last chunk whole. Decode never uses the stage.
  - Flash-Next's cuts come from the shares over layers 2 to the last. With two cards and no `gpu-share`, the share's cut is the most
    layers the stage reads: after each long read the cut moves toward the main card when the stage was the pipeline's long pole
    (a `prompt split:` line says so), so a card slower than its memory bandwidth suggests does not hold the read back. A given
    `gpu-share` is kept exactly. A part shorter than a chunk, a chunk under 4,096 tokens, a
    chunk short enough to be read routed-only on a slower peer, and a prompt that arrives while other slots decode stay on the main
    card.
  - A peer's weights, prompt state and buffers go into its tier's last slots for the read, so outside a prompt decode does not change.
  - A loaded control vector is copied to every stage card.
- **Per-operation splits (Flash-Next).** A peer whose memory is faster than the main card's takes a share of each GDN mixer and of the
  head ([the GDN split](../precision/qwen38-flash-next.md#gdn-split-across-two-cards)). The head share prices its two crossings
  at the peer card measured host link rate and the solo window width, so a peer on a narrow link takes no head share.
- **Copies of the main card's experts (Flash-Next, Qwen4-35B-A3B).** A peer fills the room left after the experts the main card
  does not hold (all of it, beside a main card that holds every expert) with copies of the main card's experts, coldest first. The
  elastic KV takes the main card's coldest slots as a context grows, in steps of any size; an expert with a copy stays on a GPU,
  where without one it would be read from RAM, and its rows are computed on the peer in the next window. A copy serves no route
  while the main card holds its expert, so an idle peer costs a window nothing, and it is the first to give its slot to an expert
  the adaptive rounds or the KV move to the peer. When the KV gives its cells back, the main card takes experts a peer holds into
  its slots again, at a lower weight than ones nothing holds. The start line says how many there are (`peer GPU 1: N experts, ...
  M of them copies`). Copies come from the RAM copy, so there are none with `peer-exclusive`. A peer shared with another service
  needs a larger `peer-reserve-mib`, since the start fills the card to it.
- **Tuning:** `peer-reserve-mib` (default 600) is the VRAM each peer keeps free beside its experts and prompt buffers: one value
  for every peer, or a comma-separated list (a JSON array in a config file) with one value per peer in `gpu` order. `peer-exclusive`
  keeps the peer's experts out of RAM when RAM is short. For Qwen4-35B-A3B, `no-prompt-split` reads long prompts entirely on the
  main card while the peer still computes its experts' rows. This helps when the peer takes longer to read its share of the layers.
  `gpu 0` keeps everything on the main card.

What a peer does and does not change:

- **Qwen3.8-27B:** a long prefill reads faster than on one card; decode stays on the main card.
- **Inkling 2 Mini:** a peer helps only when experts spill beyond what the main card's elastic copies cover. At default settings one
  card is fastest, and a peer is refused when the main card holds every expert
  ([Inkling](../models/inkling2.md#two-cards)).
- **GLM-5.3-Flash:** over the perplexity gate's real text a GeForce RTX 4070 Ti SUPER peer took 51.6% of the main tier's expert lookups
  and ran the gate 28% faster (422.4 against 586.5 s), with perplexity inside the tier's own run-to-run band - 5.5328 against 5.5217,
  where two one-card runs of the same rows agree on 92.55% of the picks. Nothing pinned, which is what a user runs,
  `xolotl-bench` over two 1,200-token fixtures in alternating arms reads 15.2 against **20.1** tok/s over `conv` and
  16.8 against **23.2** over `prose` (+32% and +38%), the peer taking 48% of the lookups off the host's path. With the
  tier frozen, so the peer computes only the experts it holds, a decode run is 12.5% faster - the frozen arm
  understates the peer by 3x ([GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards)).
- **MiniCPM-o 5.5 (`qwen35moe`).** The second card holds the least used EXL3 experts of every layer, by default only what the main card
  has no room for; `gpu-share` (`3,1`: a quarter) sets it. One conversation at a time (`--max-running 1`). For each layer the main card
  sends the rows, the expert numbers and the router's weights through pinned RAM, the second card sums its experts' part and sends one
  row a token back. NVFP4 experts stay on the main card. An RTX 30 card needs a build with `-DPEER_AMPERE=ON`
  ([MiniCPM-o 5.5](../models/minicpm-o-5.5.md#two-cards)).
- **Rounding:** a peer's prompt reads differ from one card's at summation-order rounding, the
  same as any reordering of the experts' sum. `--diag-main-card-bits` makes Flash-Next's other cards compute the main card's bits,
  and the prompt stages are then bitwise ([diagnostics](diagnostics.md)).

## Split mode

Each card runs a block of layers, one after another, with the window handed to the next card once. The cut is made at start by the
shares, before any weight is placed; every card holds only the dense weights of its own layers, and its leftover VRAM goes to that
model's experts or caches.

- **Flash-Next:** the experts no card holds are read from one pinned RAM copy that all stages share, and each card's adaptive swaps stay
  within its own layers.
- **Flash-Next and Qwen4-35B-A3B:** with a layer split on two cards and two or more chats decoding, the engine runs two chains of windows. One
  chat's window can run beside the other chain's. A single chat runs as before. The pipeline is on by rule, with no flag. It
  starts only when every expert of both cards fits in VRAM with its reserve. If they do not fit, the start log says
  `pipe batch: off: experts would leave VRAM`, and the split runs as before. A new chat's prompt read drains the pipeline first.
  In reproducible mode the second chain is not built, and the pipeline is off. The batch line reports it: `pipelined N (chain A a, chain B b)` counts the windows run
  through the pipeline, and `drains D (K for upkeep)` counts the drains, K of them from upkeep, which runs every 256 jobs.
  Measured on Qwen4-35B-A3B only, on two 16 GB cards: the batch identity check gave identical tokens at 2 and 4 slots. When the KV needs room for an expert slot, the second chain gives its VRAM back, and the pipeline stays off until a restart (the log line `pipe batch: off: chain B gave its VRAM to the KV` reports it).
- **Hy4-flash:** two cards divide the layers (dense weights, KV caches, and one expert tier per card) over one shared CPU expert pool,
  including with several slots. On two equal-sized, equal-speed smaller cards (such as two 16 GB Blackwell cards), splitting raises
  per-layer expert VRAM residency and can beat `peer` on decode; on strongly asymmetric pairs (such as a 32 GB main card with a 16 GB
  second card) or where one card already holds most experts, `peer` (or one card) stays faster because the slower card paces the
  split ([Hy4-flash](../models/hy4-flash.md#cards)).
- **Qwen3.8-27B:** the output is the main card's alone to the bit ([27B](../models/qwen38-27b.md#cards)).
- **Inkling 2 Mini:** a split holds every expert of its layers on its card; it is slower than one card at the contexts where
  one card holds or copies back its experts ([Inkling](../models/inkling2.md#two-cards)).
- A split costs a fixed part of a window per crossing: use it for a model or context that does not fit one card (or for Hy4-flash on
  two symmetric 16 GB cards), and a peer where one card is much larger or faster.

## Two 16 GB cards

`gpu "0,1"` with `gpu-mode "peer"` on two cards of 16 GB (two RTX 5080s, say) has each card hold experts in what its VRAM has left. The
engine sizes the second card to leave room for its prompt buffers (about 200 MiB, computed) and `peer-reserve-mib` more (default
600 MiB, at least 128). If the start prints `prefill peer: the peer's buffers do not fit`, raise `peer-reserve-mib` (a display or
another program may be using the card) and its experts shrink by the same amount. `peer GPU 1: N experts` says how many it holds, and on
Flash-Next and Qwen4-35B-A3B how many of them are copies of the main card's experts.
For Hy4-flash on two equal 16 GB Blackwell cards, `gpu-mode "split"` is an alternative that splits both the layers' dense/KV footprint
and the expert tiers across both cards.

## An older peer card

Two older architectures can be built for the peer's kernels, each beside an sm_120 main card: sm_89 (Ada) with the
`-DPEER_ADA=ON` build flag and sm_86 or sm_80 (Ampere) with `-DPEER_AMPERE=ON` (both off by default to keep build times down). Without it, or for any other pre-Blackwell card, the card is refused at the start.
What such a peer does:

- It holds experts and computes their rows with the standard-CUDA kernels (Q8_1/Q2_0, NVFP4 and the GGUF i-quant rows, dp4a
  arithmetic), in a decode window and in a prompt's expert blocks alike. Its rows reach the main card over the host: no
  consumer card can read another card's memory, and the tier scatters them into the pinned block the main card already
  reads. A model that stages its prompts lets the peer read its experts' share of a prompt chunk too, under the
  slower-card rule (chunks up to 2,559 rows); a model that states no prompt chunk gives its peer no staging buffers.
- It does not run the main card's work: the dense weights, the KV cache, the drafter, TMA and the FP4 tensor-core expert kernels stay
  on the Blackwell card. Flash-Next's and Hy4-flash's NVFP4 experts run on the peer through the integer NVFP4 rows (the per-16-scale
  dot of `mmq_nvfp4`); another model's NVFP4 experts are main-card only. From 1,024 rows Flash-Next's main card reads its NVFP4
  experts on the FP4 tensor cores, so beside it the peer's share binds a chunk sooner: Flash-Next's peer takes NVFP4 chunks up to
  767 rows (RTX 5090 with an RTX 4080 peer: x1.36 at 512 rows; with 2,559 rows the share was x0.85 at 1,000 rows and x0.69 at 2,048).
- Flash-Next's two-stage verify head gives the peer its share of the vocabulary (`q80p_vhead`), as on an sm_120 peer.
- Flash-Next, GLM-5.3-Flash, DeepSeek and Hy4-flash take an sm_89 or sm_86 peer (DeepSeek and Hy4-flash stage their prompt-share
  activation there too); the 27B and Inkling refuse the card (`gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89; Qwen3.8-27B runs peer on sm_120 cards`).
  Split and tensor need sm_120 cards
  (`gpu-mode split: GPU 1 (RTX 4060 Ti) is sm_89; split and tensor run on sm_120 cards`).

Three or more cards are community-tested: the path is checked on two cards. Reports from machines with three to six cards
are welcome ([community](../community.md)).
