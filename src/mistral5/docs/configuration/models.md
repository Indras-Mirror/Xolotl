# Models and the router

Several models share one server. A request's `model` field picks one, and one is loaded at a time unless
[`max-loaded-models`](#several-models-loaded-at-once) allows more. A swap ends one engine process and starts the next, or
[parks](#parking-models-in-ram) it.

```json
{
  "version": 2,
  "engine": { "conversation-cache-disk-mib": 32768, "conversation-cache-disk-queue-mib": 16384,
              "idle-sleep": 300, "vram-reserve-mib": 500 },
  "models": [
    { "alias": "Flash-Next", "model": "flash-next.basalt", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144, "max-running": 4,
      "vision": "dynamic" },
    { "alias": "DeepSeek", "model": "deepseek.basalt", "gpu": "all", "gpu-mode": "peer", "max-context": 1048576, "vision": "dynamic",
      "conversation-cache-disk-queue-mib": 4096 }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- `models`: each entry has a `model` (relative to the file) and an optional `alias`, the name the API reports.
- `engine`: applies to every model that takes it. An entry's own value wins. Here both models have a 32 GiB disk
  budget. Flash Next inherits the 16 GiB [write queue](../running.md#conversations-on-disk---conversation-cache-disk-mib)
  limit and DeepSeek overrides it with 4 GiB.
- `server`: shared by the whole server: `host`, `port`, `web-host`, `web-port`, `allowed-host`, `cors-origin`,
  `image-url-host`, `image-dir`, `image-remote-only`, `max-payload-mib`, `model-cache-mib`, `max-loaded-models`, `max-queue`,
  `queue-timeout`, `lazy`, `open`, `debug`, `request-lines`.
- An entry takes engine flags and these server options: `gpu`, `vision`, `max-running`, `kv-pool`, `idle-sleep`,
  `idle-unload`, `min-free-vram-mib`, `fit-max-tokens`, `grammar`, `video-max-tokens`, the reasoning settings and the sampling
  defaults.
- `version` is `2`. A file in the old shape (no `models`) is refused.
- The command line wins for every model.

## Checks at start

Each entry is checked before anything loads, by the engine's own rules:

| | Model entry or command line | Top-level `engine` |
|---|---|---|
| Flag the model does not have | stops the start | left out for that model; a start line says so |
| Value the model refuses (`max-context` past its maximum) | stops the start | stops the start |
| Unknown name | stops the start | stops the start |

`kv` takes each model's own values (`fp8` or `fp16` for DeepSeek); another value stops the start with the model's accepted values named. Two aliases that are the same, or two entries sharing a cache
directory, stop the start too.

What the settings alone can say (a malformed file, a missing model file, a taken port) is checked first and exits at once. The server then
listens, and the checks that ask the engine run in the background, all models at once. Until a model is checked, `/v1/models` lists it
from the config with the status `starting`, `/v1/status` has a `startup` object (`state`, `total`, `checked`, `failed`) and the page shows
how many models are checked. A request for a model not checked yet waits for it, up to a minute, then gets a 503 with `Retry-After`. A
model whose check fails is left out: it is named in the log and listed as `failed` with the reason, requests for it get a 503 with that
reason, and the others serve. The server exits with status 2 only when no model passes. The table above says which checks stop a model.

## Requests and turns

A request's `model` is the alias or the file's name on every API. Any other name is a 404, and so is no name at all while several
models are configured. With one model configured, a request may leave `model` out or send it as null and that model answers.
`/v1/models` shows `loaded`, `loading`, `unloaded` or `failed`. A checked model's row also names its context as `context_length`
(beside `meta.n_ctx`) and the reasoning effort tiers its template takes as `reasoning.supported_efforts`, the two fields following
OpenRouter's /models shape: the tiers run highest first and `none` (thinking off) last, so a client already parsing OpenRouter's
listing reads the row as is. The tiers are read from the model's own template: client tiers it renders the same are one level,
named by the dialect's own tier name where it is a client tier (a Qwen4 row lists `xhigh`, `high`, `low`, `none`, a Muse
Glimmer 1.5 row lists `xhigh`, `high`, `medium`, `low`, `none`, and an ERNIE 5.5 row lists `high`, `medium`, `low`,
`none`; aliased tiers like `max` or Qwen4's `medium` are still accepted on requests), and `minimal` is listed only
where the template has that level. `reasoning.default_effort` is the level a request naming no effort gets, one of the listed tiers
(`--reasoning-effort` when set, else the template's own default), `none` when thinking is off by default and `null` for a model with
no effort levels, whose only tier is `none`. The KV cache formats the model takes for `kv` are the row's `kv` object: `supported` lists them
with the default first, `default` names the default and `experimental` lists the supported ones that are experimental (empty for none), as in
`"kv": {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]}`. A model that takes no `kv` has no such
field. Each model declares its list once in the engine, and the `kv` row of [the settings table](index.md#context-and-kv-cache) matches
it. A row of a model not checked yet carries the config's context alone.

Clients wait through a swap; they do not get a 503 for it. A streamed response sends keep-alive comments every 10 s while it waits.

- A request for the loaded model runs at once while nothing waits. Once a request for another model waits, later arrivals queue behind it.
- The head of the queue picks the next model; its swap starts when the running requests finish. The model takes every request queued
  for it at that moment, in one batch.
- With [several models loaded at once](#several-models-loaded-at-once), a request waits only behind a request that needs its
  model gone.
- A failed load answers its batch with a 503 naming the model, and the queue goes on. A load tries twice. With one model, a failed start
  load ends the server.

## Several models loaded at once

`max-loaded-models` (server section or command line, default `1`) is the most models loaded at the same time.

```json
{
  "version": 2,
  "models": [
    { "alias": "Qwen4", "model": "qwen4-35b-a3b.basalt", "gpu": "0" },
    { "alias": "Gemma", "model": "gemma-4-31b.basalt", "gpu": "1" },
    { "alias": "Qwen3.6", "model": "qwen3.6-35b-a3b.basalt", "gpu": "0" }
  ],
  "server": { "max-loaded-models": 2 }
}
```

- A request for a loaded model runs at once, whatever the other models are doing, loads included.
- A request for a model that is not loaded loads it. The models on any of its cards end first (or [park](#parking-models-in-ram)).
  With the count still full, the least recently used idle model ends too. A busy model is never ended mid-request: when one has to
  go, its running requests finish first, and its new requests wait behind the one that needs it gone.
- Two loaded models never share a card, as no engine setting caps how much of a card's VRAM an engine takes: a second engine would
  take the room the first needs for its requests. A model's cards are its `gpu` cards (every card of a `pool`) and a numbered
  `vision` card. A setting above `1` with no two models on separate cards stops the start. `min-free-vram-mib` still applies to
  each load.
- One model loads at a time; the others serve meanwhile. The console prints `[server] swap A -> C (1 waiting)` for a load that ends
  `A`, and `[server] loading C` for one that ends nothing.
- `/v1/models` shows each model's own `status`, `running` (its requests granted, running or waiting for a slot) and `queued`
  (its requests waiting for a swap). `/health`, `/v1/status` and `/metrics` add `loaded_models`, the loaded models from
  the least recently used to the most; the rest of `/health` describes the model used last.
- `/metrics` describes the model used last, with `live.tok_s` the generation rate of every loaded model together (as a pool's
  is its replicas'); `/metrics?model=NAME` is that model's alone. The Console's decode figure is the combined one. The
  Prometheus series stay one per model. With two or more loaded, `/metrics` adds `live.models` (each loaded model's
  `state`, `tok_s`, `generated` and `elapsed_s`) and `loaded_requests` (their recent requests, newest first, each with
  its `model`): the Console's Requests table shows one Running row per generating model and a Model column.
- `POST /sleep` and `POST /wake` with `{}` take and return every loaded model's cards at once. With `{"model": NAME}` they
  sleep or wake that model alone, as `idle-sleep` does: its next request wakes it and the others keep serving (see
  [running](../running.md#one-model-post-sleep-and-post-wake-with-model-name)). `POST /v1/vram` applies the reserve to every
  loaded model; its answer is the model used last's, with each loaded model's in `models`.
- `idle-sleep` and `idle-unload` apply to each model on its own. `POST /v1/unload` ends the model it names and keeps the others.

## Queue limits

Requests that wait for their model's turn (a swap, or a model that must finish first) queue without a limit by default.

- `max-queue` (server section or command line) is the most requests waiting. One more is answered at once with a `429` and
  `Retry-After`.
- `queue-timeout` is the most seconds a request waits. Then it leaves the queue and is answered with a `503` and `Retry-After`. A
  streamed request that already got keep-alive comments ends with an error event instead.
- The error is OpenAI's shape (`"code": "rate_limit_exceeded"` or `"queue_timeout"`), and Anthropic's on `/v1/messages`
  (`rate_limit_error` or `overloaded_error`). The console prints `[server] queue    full: ...` or `[server] queue    timeout: ...`.
- `/v1/status` and `/metrics` show `queue_limits` (the limits, the requests waiting, and the requests each limit answered), and the
  Prometheus output `basalt_queue_refused_total{reason="full"|"timeout"}`.

## What a swap keeps

| | Across a swap |
|---|---|
| Conversations on disk | kept in each model's folder |
| Conversations in RAM and slots | written to disk at exit when `conversation-cache-disk-mib` is on; otherwise lost |
| Sleeping engine | wakes on the next request for it |
| `POST /v1/vram` | the machine's; applies to each model that can resize its tier |
| Metrics | per model (`GET /metrics?model=NAME`) |

`POST /v1/load` with `{"model": NAME}` swaps ahead of a request. `/health` and `/metrics` show the swap's progress. The console prints
`[server] swap: Flash-Next -> DeepSeek, 2 waiting`.

## Parking models in RAM

`model-cache-mib` (server section or command line, off by default) keeps a model the router switches away from in RAM. Its engine is
put to sleep as `idle-sleep` does it: the VRAM is freed, the process, its RAM copy of the experts and its conversations stay, and the
driver holds the rest of its GPU state in RAM. Its next turn wakes it, a RAM-to-VRAM copy in place of a load from the SSD, with the
same state it had. A swap pays for the model it parks (the driver copies its GPU state to RAM) and for the one it wakes (the copy
back), so parking gains most for a model that loads slowly, such as one with many experts to read, and little for one a fast drive
loads in seconds. The budget counts what each parked model holds in RAM (its process and the GPU state the driver moved), not the
size of its file.

- A swap parks the model it leaves when its state fits: within the budget, with 8 GiB of RAM still free once the state is held (as
  for `idle-sleep`), and above the floor, which is the highest `ram-reserve-mib` of any model plus 1 GiB. Otherwise that model is
  ended as without the setting, and the console says why (`not parked: ...`).
- Parked models over the budget end least recently used first. A model that alone holds more than the budget is never parked.
- While models are parked, the server checks the available RAM every 2 s; under the floor it ends the least recently used one
  (`unparked ...`). The engines' own RAM guard then never has to act for the parked ones.
- Ending a parked model drops the conversations it held only in RAM; those on disk (`conversation-cache-disk-mib`) stay. A parked
  model that is stopped with the server writes its disk conversations as an engine does at exit.
- Parked RAM is not free for the loaded model: engines size their RAM tiers from what is free when they load.
- It needs two or more models. Windows (and any machine whose driver cannot suspend a process) refuses the setting at the start
  (`idle-sleep` only warns there). The start prints `parking`; `/v1/models` shows `parked_mib` for each model when it is on.
