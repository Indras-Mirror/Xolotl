# xolotl-pointer: a small model that moves the mouse

[Dexter-1 0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) by Steelman Labs (Apache-2.0) reads one instruction ("Click the Copy button in the
Okafor row") and the screen, and answers with a mouse step. A large model plans, this one finds the exact spot and presses. It is a Qwen3.5-0.8B
with four extra rows at the end of its input and a few small layers that read the answer from its hidden states, so it writes no text.

Here it runs on Xolotl at 8 bit, without torch, behind the server code of its authors.

## Parts

| File | What it does |
|---|---|
| `src/program/pointer_main.cpp` (`xolotl-pointer`) | the text half on the dense engine: embedding rows in, hidden rows out. Keeps the state after instruction + frame, so a step on an unchanged screen reads only the crop and the mouse history |
| `tools/vision/strata_vision.cpp` (`PAIR a b out`) | the pictures, through llama.cpp's mtmd. `PAIR` reads two frames 200 ms apart as one video patch |
| `tools/pointer/pointer_model.py` | the layout of the input, the zoomed crop round the cursor and the readout, in numpy |
| `tools/pointer/pointer_server.py` | `ws://127.0.0.1:8765/ws`, the same protocol as `dexter-server`: any Dexter client works. This machine only |
| `tools/pointer/split_checkpoint.py` | the checkpoint -> a Qwen3.5 folder for the GGUF converter + the small extra layers |

## Set up

```bash
ninja -C build-xolotl xolotl-pointer        # and strata-vision: tools/vision/CMakeLists.txt, with -DSTRATA_VISION_CUDA=ON
git clone https://github.com/Steelman-Labs/dexter
hf download SteelmanLabs/Dexter-1-0.8B --local-dir dexter-hf
python tools/pointer/split_checkpoint.py dexter-hf model                                             # needs torch
C="python third_party/llama.cpp/convert_hf_to_gguf.py model/hf --outtype q8_0"
$C --outfile model/Dexter-1-0.8B-Q8_0.gguf; $C --mmproj --outfile model/mmproj-Dexter-1-0.8B-Q8_0.gguf
python tools/pointer/pointer_server.py --model model --engine build-xolotl/xolotl-pointer --vision build-vision/bin/strata-vision --dexter dexter/src
```

The server needs numpy, pillow, websockets, msgpack, tokenizers and safetensors. It stops after 15 minutes without use (`--idle-stop-min`).
Set `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` to choose the card.

## Measured (22 and 23 December 2026, RTX 3060 12 GB, busy PC, one run each)

Against the authors' server in torch, same tests, same card. The tests are two forms on a 1280x800 virtual screen:

| | torch | Xolotl, 8 bit |
|---|---|---|
| Video memory | 2.7 GB | 1.6 GB |
| Files | 4.2 GB | 0.93 GB |
| Right clicks, whole screen given, planner's guess exact | 24 of 24 | 24 of 24 |
| The same, planner's guess about 50 px off | 24 of 24 | 24 of 24 |
| Model call, click forms (median) | 192 and 194 ms | 124 and 130 ms |
| Model call, double click, drag and scroll tasks (median) | 195 ms | 222 ms |
| Time per click, start to release (median) | 0.9 s | 0.8 to 1.0 s |

- A call is faster while the screen stays the same (the state after the frame is reused, about 125 ms) and slower when it changed (two pictures
  and the whole text, about 230 ms). A finished click takes about the same time with both, since it includes the mouse movement itself.
- 32 recorded inputs: tokens, positions and buttons equal in all of them. The pointer is off by 0.8 px in the median and 4 px at the 90th percentile.
  One case is off by 158 px, a first look that lies between two table rows. Rounding the weights to 8 bit in torch gives the same: 0.5, 2.3 and 159 px.
- 4 bit is not worth it for this size: 3.7 px in the median, 24 px at the 90th percentile with only the text half at 4 bit.
- Two different frames as a pair: the picture rows match torch with a mean cosine of 0.9986 to 0.9997 (8 cases). The pointer was within 1.4 px in 7 of
  them and 41 px off in one.

What does not work well, with either server: dragging a slider to a value (0 of 6), and a double click as the first action (1 to 2 of 3).
Wording matters: "the menu button showing Open" was pressed 3 of 3 times, "the Status menu button" 0 of 3, because it pressed the label.

## Only "where is it": a pointer of our own, and Sky-JEPA

`tools/pointer/point_server.py` answers one question over HTTP: where on this picture is the thing the instruction means? It reads the whole screen
at 32 px a token (a 3440x1440 screen is about 4,900 tokens) and does not move the mouse. The model is the first 20 layers of Dexter-1 with weights
trained further on Linux desktops and web pages, and a small head that gives a point and a box. The weights are not published yet.

```bash
python tools/pointer/trained_checkpoint.py model/hf point.pt pointer                                  # needs torch; model/hf from split_checkpoint.py
python third_party/llama.cpp/convert_hf_to_gguf.py pointer/hf --no-mtp --outtype q8_0 --outfile pointer/pointer-Q8_0.gguf
cp model/mmproj-Dexter-1-0.8B-Q8_0.gguf pointer/mmproj-Q8_0.gguf
python tools/pointer/point_server.py --model pointer --engine build-xolotl/xolotl-pointer --vision build-vision/bin/strata-vision
curl 127.0.0.1:8766/point -d '{"path": "/tmp/screen.png", "do": ["Click the Save button"]}'
```

**Sky-JEPA** is an encoder trained from scratch on Linux desktops: one vector for every 16x16 pixels that says what is there. `xolotl-sky`
(`tools/vision/sky_eye.cpp`, `ninja -C build-vision xolotl-sky`) runs it on ggml, on the CPU or with `--gpu`. `sky_checkpoint.py` writes its file.
With `--sky FILE --sky-engine build-vision/bin/xolotl-sky` the server above also answers `POST /sky` with those vectors. Nothing in the desktop
agent uses them yet. On five desktop pictures the vectors match torch with a cosine of 1.0000 (CPU).

## Credits

The model, its input layout, readout and session code are Steelman Labs' work ([github.com/Steelman-Labs/dexter](https://github.com/Steelman-Labs/dexter),
Apache-2.0). `pointer_model.py` follows their `prefix.py`, `policy.py` and `episode.py`; the server imports their session code from the checkout.
