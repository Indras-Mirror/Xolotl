# Sampling and thinking

A request's sampling fields win. A field it leaves out takes the server option of the same name, then the model file's `sampling`
default, then the engine's. A greedy request (`temperature` 0) takes no penalty from those defaults, only its own. `/props`
reports what is in effect. An out-of-range value is a 400 that names the field.

If sampled replies drift into unrelated languages or incoherent text after raising `repetition_penalty`, try
`top_p=0.95` or `top_k=40`. Penalizing recent tokens leaves more probability for unlikely tokens. The server warns
when the defaults raise the penalty with all three of `top_k`, `top_p` and `min_p` off. Request overrides still win.

| Field | Type, values | What it does |
| --- | --- | --- |
| `temperature` | number >= 0 | `0` is greedy. Greedy requests stay exact under every other setting. |
| `logit_bias` | token IDs mapped to numbers from -100 to 100 | Add a bias before penalties and sampling. `{"123": -100}` bans token 123. On Qwen4 and Flash-Next each request keeps its own map, including when several requests decode together. |
| `top_p` | (0, 1] | Keep the smallest set reaching this probability. `1` is off. |
| `top_k` | integer >= -1 | Keep the K likeliest tokens. `0` or `-1` is off. |
| `min_p` | [0, 1] | Drop tokens below `min_p` times the top token's probability. |
| `repetition_penalty` | > 0 | Multiplicative penalty on tokens in the window. `1` is off. |
| `presence_penalty`, `frequency_penalty` | number | Flat, and count-based, penalties. `0` is off. |
| `penalty_last_n` | 0..4096 | Window for the penalties (default 64). |
| `seed` | integer | Fixes the draw for a reproducible sampled reply on Qwen3.8-27B; on Flash-Next the same seeded request repeats run to run for the same session history (the same requests in the same order, one at a time; see [adaptive tier](adaptive.md)). Without one, a request with `top_k` 1 to 64 on a model with a block drafter (Qwen3.8-27B) draws its drafts and keeps them by speculative sampling ([precision](../precision/qwen38-27b.md#sampling-with-drafts)): the same distribution, more drafts kept, but the text then depends on the windows the draft policy picks. |
| `relaxed_drafting` | [0, 1] or `false` | This request's relaxed-drafting threshold. `false` or `0` forces exact sampling. |
| `focus` | `true`, `false` or [0, 2] | DeepSeek with [Xolotl Focus](../models/deepseek41.md#xolotl-focus-shorter-thinking) loaded: the strength for this request. `false` or `0` is off, `true` or `1` the file as it is. Without a loaded file, anything but off is an error. |
| `tfs` | [0, 1] | Tail-free sampling (koboldcpp's `sample_tail_free`): cut the list where its normalized second-derivative mass passes `tfs`. `0` or `1` is off. Needs `top_k` 1..64. |
| `typical` | [0, 1] | Locally typical sampling: keep the smallest set of tokens whose shifted score holds `typical` of the mass. `0` or `1` is off. Needs `top_k` 1..64. |
| `top_a` | [0, 1] | Keep tokens with p >= `top_a` * p_max². `0` is off. Needs `top_k` 1..64. |
| `xtc_probability`, `xtc_threshold` | [0, 1], [0, 0.5] | XTC (llama.cpp's): with chance `xtc_probability`, drop the top tokens at or above `xtc_threshold` and keep the tail - an anti-repetition cut drawn from its own random stream, so toggling it does not shift the picks. Needs `top_k` 1..64. |
| `dynatemp_min`, `dynatemp_max`, `dynatemp_exponent` | numbers >= 0 | Koboldcpp's dynamic temperature: the temperature becomes `min + (max - min) * (the surviving list's normalized entropy)^exponent`. Off while min = max (the default). Needs `top_k` 1..64. |
| `smoothing_factor`, `smoothing_curve` | >= 0, number | Koboldcpp's smoothing: the divided logits reshape to `-(k*sf*(l-h)²) + (s*sf*(l-h)³) + h`, h their maximum, k = (3-curve)/2, s = (curve-1)/2. `smoothing_factor` 0 is off (the default); curve 1 is the linear-cubic default shape. Needs `top_k` 1..64. |
| `thinking_temperature` | number >= 0 | The temperature of the reply's thinking block; `temperature` applies from the `</think>` tag on, and a request that sets this without `temperature` answers greedily. `0` is greedy thinking. The tag is read as one added token or as the ordinary tokens that spell it. |
| `mirostat` | 0 | Not supported: mirostat's state spans the reply, which the speculative decode windows cannot follow. A request with `mirostat` > 0 is a 400. |
| `samplers_order` | list | Only the default `rep_pen, top_k, top_a, tfs, typical, top_p, temp` is accepted (the engine's chain is fixed); anything else is a 400. |

Also read: `max_tokens` / `max_completion_tokens` (`0` or `-1` = the rest of the context), `stop`, `reasoning_effort`,
`enable_thinking`, `reasoning_budget_tokens` (`0` = no thinking budget). Anthropic's `thinking.budget_tokens` is the same budget.

llama.cpp clients also work: `POST /tokenize` (`content`, `parse_special`) and `/detokenize` (`tokens`) use the model's tokenizer, `/props` reports `chat_template_caps` for the model (tool calls, parallel calls, reasoning effort,
system role, preserve reasoning), `chat_template_kwargs.preserve_reasoning` keeps earlier turns' thinking in the prompt, and
`reasoning_budget` is read on the chat endpoint: `0` is thinking off, `-1` is no cap at the highest effort, and N > 0 is an N-token
budget at the level it names (up to 2048 low, up to 8192 medium, else high; DeepSeek renders medium as high, 75 of 100; Hy4-flash renders low and medium as high). When fields disagree, off from any of them wins, then
`chat_template_kwargs.reasoning_effort`, then `reasoning_effort`, then the level a `reasoning_budget` implies, and last the entry's
`reasoning-effort` (unset: the template's default). For the token
cap, `reasoning_budget_tokens` wins over `thinking_budget_tokens`, then `reasoning_budget`, then `thinking.budget_tokens`.

A conversation whose last message is the assistant's own text (no tool calls), with thinking off, is a prefill: the reply goes on
from that text, as llama.cpp's server and Anthropic's Messages API continue it. With thinking on, or on a template whose thinking
off still opens a short thinking block, such a message stays a finished turn and the reply starts after it.

For Edit and Continue on Qwen4, send the edited text as the final assistant message and set
`"enable_thinking": false` or `"reasoning_effort": "none"` on that request. Append only the newly streamed text to the edit.

### Varying the thinking budget in a Qwen4 conversation

The Qwen4 encoder puts the effort before your system message. Switching from `high` to `low`
changes the start of the prompt, so even an unchanged history can require a full read.
To limit thinking on shorter turns while keeping the same prefix, keep `reasoning_effort` fixed
and vary `reasoning_budget_tokens`. For example, send `"reasoning_effort": "high"` with
`"reasoning_budget_tokens": 512` for a lookup and `8192` for an edit. This caps the number
of thinking tokens. It does not change the effort instruction. If you need different instructions,
keep a separate conversation for each level.

## Prompt progress

A streamed Chat Completions request with `return_progress: true` (llama.cpp's field) gets `prompt_progress` on the chunks sent
while the prompt is read: `{total, cache, processed, time_ms}`. `total` is the prompt's tokens, `cache` the ones taken from the
conversation cache, `processed` the ones read so far including the cache, and `time_ms` the milliseconds spent reading. The overall
progress is `processed / total`, the timed progress `(processed - cache) / (total - cache)`. As in llama.cpp, such a chunk has the
delta `{"role": "assistant", "content": null}`; the last one has `processed` equal to `total`. Without the field, or when it is
`false`, the stream is unchanged; a value that is not a boolean is a 400.

## Logprobs

A request can ask for each generated token's log probability and the likeliest tokens at its place. The engine computes them
on the GPU from the row's full head logits: the natural log of the token's probability under the model's own distribution,
before temperature, penalties, `logit_bias`, top-k/top-p and any grammar mask. The reply's tokens are the same with or without
them, and decode speed stays within a few percent.

- **Chat Completions:** `logprobs: true` and `top_logprobs` (0 to 20). `choices[0].logprobs.content` has one entry per answer
  token, `{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}]}`, likeliest first. Streaming: each chunk carries the
  entries of its tokens.
- **Thinking and tool calls:** Xolotl adds `logprobs.reasoning_content` (the thinking's tokens) and `logprobs.tool_calls`
  (`[{index, content}]`, each call's tokens as the model wrote them, markup included): the least likely token of a call is where
  the model guessed.
- **Responses:** `include: ["message.output_text.logprobs"]` with `top_logprobs` fills `output_text.logprobs` and each
  `response.output_text.delta`; Xolotl adds `logprobs` to reasoning and call items (and to the thinking's delta events, `response.reasoning_text.delta`
  or `response.reasoning_summary_text.delta`, and to `response.function_call_arguments.delta`).
- **Anthropic Messages** (a Xolotl extension; the API has no such field): the same `logprobs` and `top_logprobs`. Each
  `content_block_delta` carries `logprobs`, the entries of its tokens; the message, or else `message_delta`, carries the
  `logprobs` object above.
- **Uses:** with `response_format` set to a schema whose field is an `enum`, the `top_logprobs` at the value's first
  token give each label's probability (a classifier); in an agent, a tool call whose least likely token sits far below
  its alternative is one the model was unsure of.
- Tokens the server writes itself (the close of a thinking budget) have none.

## Thinking

- **Budget:** `answer-room` keeps output tokens for the answer by limiting the thinking to the cap minus the reserve and minus the
  wrap-up sentence the server writes at the limit, so the answer keeps the whole reserve. A cap too small to hold the wrap-up past the
  reserve closes the thinking with the bare close instead. A smaller budget (the request's, else the entry's
  `reasoning-budget-tokens`) still wins. Reserved space does not guarantee a complete answer.
  - `auto` (the default): the reserve is `min(max(512, cap // 4), cap // 2)`. An 8,192-token cap keeps 2,048 for the answer; a
    700-token cap keeps 350. A cap under 32 tokens is left as it is.
  - A whole number `N`: a fixed reserve at any cap, larger or smaller than `auto`'s, so thinking is limited to `cap - N` less the
    wrap-up. `0` reserves nothing. An `N` of the cap or more leaves thinking one token.
  - In a config file the value is `"auto"` or a whole number, written `100` or `"100"`; on the command line, `--answer-room auto` or
    `--answer-room 100`. A negative number, `true`, `false` or any other text is refused at start.
  Examples: `"answer-room": "auto"`, `"answer-room": 2048` (think longer at large caps), `"answer-room": 0` (no reserve).
  - A request's explicit budget of 0 or less opts out in every mode.
- **Budget close:** `--reasoning-wrap-up bare` closes thinking with the model's closing marker when a budget is reached.
  The default, `model`, uses the model's wrap-up sentence when it defines one and there is room for it. In a config file use
  `"reasoning-wrap-up": "bare"` under `engine` or in a model entry.

## Answer now

A client can end a reply's thinking while it runs: `POST /v1/answer_now` closes the thinking and the reply goes on to its answer
in the same response. The engine finishes the decode window under way, so a few more thinking tokens may arrive first; the close
then follows them, the way the budget closes, and the engine reads only the close, however long the thinking was. It works on
`/v1/chat/completions`, `/v1/messages` and `/v1/responses`, streaming or not, and with several slots. A request nobody asks
runs unchanged.

- **Naming the request:** every chat response carries `X-Request-Id`, the response's own id (`chatcmpl-...`, `msg_...`, `resp_...`,
  also the `id` of a stream's chunks). Send `{"request_id": "<id>"}`. A client that sends `x-client-request-id` with its request can
  use that value instead, before any reply arrives. Or name the session: `{"session_id": "<id>"}` or the request's
  [session header](../running.md#session-affinity) on the call, which picks the session's newest running request.
- **Reply:** `200 {"object": "answer_now", "request_id": "...", "state": "thinking"}`. A request still `queued` or reading its
  `prompt` takes it too, and closes its thinking at its first token.
- **Refusals:** `409` with `error.code` `not_thinking` and `error.state` `answering` or `finished`, or a message naming thinking off;
  `404` with `unknown_request` or `unknown_session`; `400` `no_target` without a request id or session.

```sh
curl -s localhost:8080/v1/answer_now -H 'Content-Type: application/json' -d '{"request_id": "chatcmpl-..."}'
```

The call takes the API key like every `/v1` route. A page on another origin reads `X-Request-Id` through `--cors-origin`.

### Detecting Xolotl

`/props` (llama.cpp's route, unchanged for its clients) carries one extra key, `xolotl`: `{"version": "...", "capabilities":
["answer_now", "logprobs", "documents"]}`. A client that finds `xolotl` there talks to Xolotl; `"answer_now" in xolotl.capabilities` says the
endpoint above is served, `"logprobs"` that logprobs come back on all three APIs with the thinking's and tool calls' tokens
([logprobs](#logprobs)), `"documents"` that messages may carry PDF and text documents ([documents](documents.md)), and `"video"` (only
while video is on) that this model takes video parts (image input on, a model that reads video, FFmpeg found:
[video](../running.md#video)).

## The optional samplers and raw grammars

`tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*` and `smoothing_factor` are off until the server is started with
`--more-samplers on`: without it, a request on any API that switches one on gets a 400 naming the flag. The values
that switch nothing (`tfs` 1, `top_a` 0, `smoothing_factor` 0, `dynatemp_min` = `dynatemp_max`...) pass either way.

With `--gbnf-grammar on` a request on any generation API may hold its text to a grammar of its own: `grammar` is
GBNF (llama.cpp's syntax), `grammar_schema` a JSON schema. It takes the place of what the request's response format
asks for, and a request cannot hold both tools and a grammar. Without the flag such a request gets a 400. The grammar
of tool calls and of `response_format` on the chat APIs is `--grammar`'s.

For tag-delimited tool parameters with one shared value opener, a union of plain text and structured objects accepts
unquoted text or a schema-checked JSON object. A leading `{` followed by `"` or `}`, ignoring whitespace around the
brace, selects the object grammar; a string that starts that way can use a quoted JSON string. Other constrained value
unions keep their existing grammar.

Qwen raw parameter values can contain a literal `</parameter>`. A following parameter or function close makes the tag
structural even across ASCII whitespace. Unicode spaces such as a nonbreaking space remain part of the value.
While required parameters remain, the grammar also restricts closing tags on their own lines.

`POST /v1/completions` and the KoboldCpp API (`POST /api/v1/generate`, `POST /api/extra/generate/stream`) continue the
prompt as plain text: no chat template, no thinking, no tool parsing, so a grammar there is held from the first
generated token.

## Thinking loops

- **Repeated text:** when one token repeats 256 times inside the thinking, or a passage repeats word for word over at least 256
  tokens and two whole further copies, the server closes the thinking and the model answers (`thinking-loop-tokens`, `0` turns
  it off). A phrase of 12 tokens is caught after about 270, a passage of 1,000 after its fourth copy. A loop that changes a
  word or a number each time is not caught. Only the thinking is watched. `finish_reason` stays honest.
- **Repeated code-block drafts:** `thinking-max-codeblocks` (default `0`, off; e.g. `6` to `8`) closes the thinking once it completes
  that many fenced code blocks (` ``` `), stopping runaway draft-rewrite loops. The counter resets whenever the parser leaves
  the thinking state.

## Loops in the answer

An answer that repeats itself runs to its token cap. `answer-loop-tokens` (default `0`, off; e.g. `1024`) applies the rule for
repeated text above to the answer and to the arguments of its calls, and ends the reply there. `finish_reason` is `length`, as at the
cap, so a client can tell the reply is not whole. It is off by default because an answer may have to repeat itself: a long run of
zeros in a data file, or a line the request asked for many times. The raw completion endpoints are not watched.

## The model file's defaults

The model's GGUF metadata keys `general.sampling.temp`, `top_p`, `top_k`, `min_p`, `penalty_repeat` and `penalty_last_n` are the defaults of
the matching fields. A bad value stops the start. The defaults in effect print on the model's line (`temp=1.0 top_p=0.95 ...`).
