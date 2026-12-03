# Think-less edits: Concept's weight-space programming, Looped-Qwen, and our ports (Dec 2026)

Three ways to change how long a reasoning model thinks, all served by Xolotl at run time with no requant. All of them
are opt-in: the engines load an edit only when you pass its file (`--lora`, `--looped`, `XOLOTL_INKLING_OVERRIDE`,
`--control-vector-scaled`); without one, nothing changes.

| model | edit | how it loads | AIME25 (greedy, 32K cap) |
|---|---|---|---|
| Qwen3.8-27B (our Swift-1.5 XQ) | Concept Country's rank-1 `down_proj` edit, as a LoRA | `xolotl-dense --lora qwen38-27b-concept-r1-lora.gguf` | first 12: base 11/12, mean 4809 tokens -> **12/12, 3132 tokens, 5.7 vs 8.7 min** |
| Qwen3.8-27B | Looped-Qwen3.8-27B retrofit adapter, core layers 24-39 run 3 times | `xolotl-dense --looped looped-v31-T3.gguf` | first 12: 12/12, 5520 tokens, 23.2 min |
| Qwen3.8-27B | both stacked | `--looped looped-v31-T3.gguf --lora qwen38-27b-concept-r1-lora.gguf` | first 12: 12/12, 3708 tokens, 15.8 min |
| Inkling-2-Mini (XQT) | our WSP fit: 4 `attn_output` steering biases on loop layers 10-16 | `XOLOTL_INKLING_OVERRIDE=wsp-inkling-loop.gguf` | **all 30: base 24/30 -> 26/30, mean tokens 9616 -> 6940 (-28 %)** |
| Qwen3.8-Flash-Next (QFN45) | our WSP fit: control vector on layers 24-36, half strength | `--control-vector-scaled wsp-qfn-b07.gguf:1.0 --control-vector-layer-range 1 47 --cvec-mode add` | all 30: 27/30 both, mean tokens 12342 -> 10090 (-18 %), wall -21 % |

n is small (12 or 30 problems, greedy), so read these as strong hints, not benchmarks.

## Concept Country's edit (weight-space programming)

Concept Country's paper ([Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B](https://concept.country/research/weight-space-programming),
code [conceptcountry/weight-space-programming](https://github.com/conceptcountry/weight-space-programming), weights
[conceptcountry/qwen-concept-27b](https://huggingface.co/conceptcountry/qwen-concept-27b), Apache 2.0) reads a direction
off the model's own residual stream and writes it into nine `down_proj` matrices as a rank-one term:

- capture residuals on the model's own reasoning traces;
- `cc` direction per layer = mean residual over the last 48 thinking tokens before `</think>` minus the mean over the
  other thinking tokens;
- `W_down += alpha * n_w * d u^T / |u|^2` (u = mean `down_proj` input on thinking tokens, n_w = mean `|down_proj` output|),
  alpha 0.1, layers 32-48 even.

`tools/concept/concept_lora_gguf.py` turns their released deltas into a rank-1 llama.cpp LoRA GGUF (the residual after
rank 1 is BF16 rounding noise), so the edit loads on any Qwen3.8-27B GGUF, our XQ quants included.

### Reproducing it ourselves

`xolotl-dense --wsp-capture <model.gguf> <traces.txt> <out.bin>` runs each trace through the batched prefill once and
sums, per layer, the residual over thinking / pre-`</think>` positions, the `down_proj` input and `|down_proj output|`.
`tools/wsp/`:

```sh
python tools/wsp/gen_traces.py PORT MODEL traces.jsonl          # on-policy traces from a running server (T=1, 4K cap)
python tools/wsp/make_capture.py traces.jsonl TOKDIR traces.txt  # id:cat lines (cat 1 think, 2 pre-</think>)
xolotl-dense --wsp-capture model.gguf traces.txt cap.bin          # ~2,400 tok/s on a 4090
python tools/wsp/wsp_fit.py cap.bin wsp-27b --ref <concept delta dir>   # -> wsp-27b.gguf (rank-1 LoRA) + report
```

On our Swift-1.5-27B XQ (an abliterated 4-bit quant, not the stock BF16 model): with 64 traces our direction matches
Concept's published one at cos 0.91-0.92 on all nine layers; with 320 traces 0.92-0.94, and the edit size lands within
0.2-9 %. AIME first 12: our 320-trace LoRA 11/12, mean 3210 tokens, 5.8 min (Concept's own 12/12, 3132, 5.7 min).
So about 300 traces is enough, and the recipe ports to models nobody has published an edit for.

## Looped-Qwen3.8-27B

[sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (MIT, code
[jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)) re-runs layers 24-39 T times with per-pass LoRA
deltas and small mixers. `xolotl-dense --looped <adapter.gguf>` (converter `tools/looped/looped_to_gguf.py`) runs it on
the layer-schedule machinery: every pass has its own KV and DeltaNet state. A zero adapter is bit-exact with stock;
the hook matches a numpy reference to 5e-8. `--lora` adapters now stack on a projection the loop also adapts, so
Concept + looped runs as one model.

On the 27B, Concept alone gave the best trade (same accuracy as T=3, 3x less wall time): each looped token costs
16 extra layers per pass. Whether T=3 makes the model smarter on harder problems is an open question (the first 12
AIME problems are near the ceiling for the base model).

On harder problems (AIME25 #13-18, n = 6): base 5/6, 69.5K tokens, 12.4 min; Concept alone 5/6, 36.3K, 5.9 min (it
fixed the base's miss and lost another); looped x3 + Concept 6/6, 46.1K, 19.2 min. The looping's edge is one problem
for 3x the wall time of Concept alone. Each looped token runs 32 extra layers at T=3, so wall time is the cost.

## Inkling-2-Mini and Qwen3.8-Flash-Next ports

Both are MoE (the routed experts change per token), so the edit goes where every token passes:

- **Inkling-2-Mini**: an `attn_output` bias (added after the post-conv on every visit of the layer) of size
  `beta * (mean_pre - mean_other)`, beta 0.14 (Concept's `alpha * n_w / |diff|` measured on the 27B is 0.13-0.15),
  averaged over the three loop passes. Capture: `xolotl-inkling --dump` with `XOLOTL_INKLING_TAP_ROWS`
  (`tools/wsp/inkling/`). Loop layers 10-16 help; coda layers 18-22 hurt (10/12 vs 11/12).
- **Qwen3.8-Flash-Next**: a llama.cpp control vector (add mode, added to every hyper-connection stream after the
  layer's FFN write). Capture: `STRATA_WSP_CAPTURE=out.bin STRATA_WSP_CATS=cats.txt strata --max-new 1 ...` (the
  prefill taps, mean of the hc streams; `--dump-layers` cannot run a native pack), `tools/wsp/qfn/`. Half strength
  (beta 0.07) is the clean one; full strength lost a problem and did not shorten the hard ones. A served engine can
  switch it off per request with `"experimental_speed_projection": false`.

Credits: Concept Country (Justin Bennington et al.) for the method, the control design and the released edit;
sliderforthewin / Jason Titus for Looped-Qwen; Qwen (Alibaba) for Qwen3.8; Thinking Machines Lab for Inkling-2-Mini.
