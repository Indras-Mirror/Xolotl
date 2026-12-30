# MiniCPM-o 5.5: talk to it in the browser

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) by OpenBMB is a 35B MoE (3B active) with ears, eyes and a voice around it. It takes in a second of sound and a picture at a time and decides
every second whether to listen or to speak, so you can talk to it while it talks.

Xolotl-Ada runs all of it. The text core is the `qwen35moe` family, and hearing, eyes, voice and the sound maker are in `src/models/minicpmo`. It needs an RTX 40 card, and a second card (an RTX 3060 for example)
can take the small models and some of the experts.

**State, 30 Dec 2026: early.** Our two files are on [Hugging Face](https://huggingface.co/IndrasMirror/MiniCPM-o-5.5-XQ-EXL3-Uncensored), so you can start right away. Linux is tested, Windows is not.

## Files

| File | Size | What |
| --- | ---: | --- |
| `MiniCPM-o-5.5-XQ-EXL3-18GB.xolotl` | 18.0 GB | the text core, every expert in EXL3 at its own bitrate |
| `MiniCPM-o-5.5-XQ-EXL3-16GB.xolotl` | 16.0 GB | the same, smaller: all 262K of context fit on a 24 GB card |
| `MiniCPM-o-5.5-senses.safetensors` | 2.9 GB | hearing, eyes, voice and the sound maker, as released |
| `voice-en.safetensors`, `voice-zh.safetensors` | 0.5 MB | the voices it speaks with, made from OpenBMB's recordings |
| `MiniCPM-o-5.5-uncensor.abl3` | 0.7 MB | optional, for `--ablate`: takes the refusals out while the model runs |

You need one of the first two and the senses and voice files. All of them are on the Hugging Face page.

### Or make them yourself

This gives you the text core with NVFP4 experts (21.2 GB). Download OpenBMB's release into a folder (`MiniCPM-o-5_5` below) and run these in `src/ada`. The first needs about 25 GB of free space, the last two need PyTorch, and the last one also `onnxruntime`, `s3tokenizer`, `torchaudio`,
`librosa` and `soundfile`.

```sh
python tools/convert/convert.py --checkpoint MiniCPM-o-5_5 --out MiniCPM-o-5.5-NVFP4.xolotl --name "MiniCPM-o 5.5 NVFP4"
python tools/convert/minicpmo_sound.py senses MiniCPM-o-5_5 MiniCPM-o-5.5-senses.safetensors
python tools/convert/minicpmo_sound.py voice MiniCPM-o-5_5/assets/token2wav_causal_vocoder MiniCPM-o-5_5/assets/ref_audio_en.wav voice-en.safetensors
```

`ref_audio_en.wav` is the voice OpenBMB ships, `ref_audio_zh.wav` a Chinese one. Any recording of 2.2 to 15 seconds of one person works in its place. Use your own voice or one you have the permission for.

## Run it

One engine does everything: text requests with tools on the usual API, and one live conversation beside them. It sees the camera and the screen in the live conversation. With `--vision dynamic` text requests take pictures too: one at a time is read whole and, when it is large, again in up to nine parts, so a 1920 x 1080 screenshot takes about 600 tokens and 0.9 s on an RTX 3060. A text request takes video files and sound clips with `--live` as well: a video (`video_url`) is read as one picture a second, 64 pictures at most for a clip over 64 s, with its sound heard and dealt to each second's picture; a sound clip (`input_audio` or `audio_url`) is heard alone. Both need FFmpeg on the machine (the video's sound and the clip) and the live conversation loaded, whose ears do the hearing. As the release's omni form, nothing stands between a video's frames, its sound and the text that follows them.

It thinks before it answers unless a request turns that off (`reasoning_effort` `none`, or `enable_thinking` false). The model's own template is the other way round. In our agentic coding test the 18 GB file scores 4.4 of 6 with thinking (3 runs) and 2.0 without (5 runs).

```sh
# RTX 4090 + a second card: the text core on card 0, hearing, eyes and voice on card 1
xolotl-ada serve MiniCPM-o-5.5-XQ-EXL3-18GB.xolotl --max-context 262144 --kv int8 --kv-resident 131072 --max-running 1 --gpu 0 \
  --live MiniCPM-o-5.5-senses.safetensors --live-voice voice-en.safetensors --live-gpu 1 --live-context 32768 --vision dynamic
```

`--kv-resident` is how much of the text context stays on the main card, the rest goes to normal RAM. With the 16 GB file use 261888. Measured on an RTX 4090 (24 GB) with an RTX 3060, the live conversation loaded beside it:

| | 18 GB, 131072 | 16 GB, 261888 |
| --- | ---: | ---: |
| Reads a prompt | 4,400 to 5,600 tok/s | 4,600 to 6,400 tok/s |
| Writes at 29K of context | 174 tok/s | 178 tok/s |
| Writes at about 120K | 137 tok/s | 134 tok/s |
| Writes at 248K | 14 tok/s | 102 tok/s |
| Free on the 4090 | 1.8 GB | 2.5 GB |

Open <http://127.0.0.1:8080/live> (the port the server prints), press Start and speak. Camera and Screen show it a picture a second. The browser takes the echo of its voice out of the microphone, headphones still sound cleaner. One person talks at a time.

- **From another PC or a laptop:** browsers only give the microphone to pages on the same PC or over https. Open a tunnel there, `ssh -L 8080:127.0.0.1:8080 YOUR_PC`, and go to the same address. That works with Windows and Mac clients too.
  With `--api-key` the page wants it as `/live#key=YOUR_KEY`.
- **Memory of the conversation:** `--live-context`. A second takes 17 positions and its words, a picture about 70 more, so 8192 is four to eight minutes of talk, and about a minute and a half with the camera on. Each 8192 more take about 80 MB with `--kv int8`.
  When it is full, the page says so and you start again.
- **Several voices:** other `voice-*.safetensors` files in the same folder can be picked too.
- While someone talks, a long prompt is read in parts and the conversation gets its seconds in between.

`xolotl-ada-omni` is the conversation alone as a pipe: raw FP32 sound at 16 kHz in, 24 kHz out ([`talk.cpp`](../../src/models/minicpmo/talk.cpp)).

## A program of your own

`ws://127.0.0.1:8080/v1/live` is a WebSocket, with `?key=` when the server has an API key. JSON goes as text, sound and pictures as binary. The conversation's time is the time of the sound you send, so send silence when the microphone is muted.

| You send | |
| --- | --- |
| `{"type": "open"}` | a new conversation. Optional: `voice`, `prompt`, `seed`, `temperature`, `above` (how sure it has to be before it speaks, 0.3), `detail` (1 to 9, usual 1: a picture that has changed is also read in up to that many parts, at most every five seconds, so that small text can be read; up to 700 positions a look instead of 70), `motion` (0 or 1, usual 0: send several pictures a second, five are enough. The first is the second's picture, up to four of the others go on one sheet beside it, so that short movements are seen; about 80 positions more a second) |
| `{"type": "open", "agent": true, "task": "..", "tools": [..]}` | one that calls tools while it talks. `tools` are OpenAI function definitions |
| `{"type": "tool", "id": "call_1", "status": "started"}` | the call runs |
| `{"type": "tool", "id": "call_1", "status": "result", "text": ".."}` | what it gave. The model hears of it with its next second |
| `{"type": "note", "text": ".."}` | something that happened by itself |
| `{"type": "interrupt"}`, `{"type": "close"}` | stop speaking, end |
| `a` + sound | FP32, mono, 16 kHz, any length |
| `p` + int32 width + int32 height + RGB | a picture, seen every second until the next one. 0 x 0 takes it away |

| You get | |
| --- | --- |
| sound | FP32, mono, 24 kHz |
| `state` | first: `context`, `sees`, `voices` |
| `open` | the conversation has started |
| `second` | one for every second: `speaks`, `text`, `ends` (the turn is over), `ms` it took, `behind`, `position` |
| `call` | `id`, `name`, `arguments` |
| `refused` | a call that could not be read. The model has been told |
| `closed`, `error` | with `text` |

## Two cards

`--live-gpu` is the card for the small models. An RTX 30 card works there in the normal build.

With EXL3 experts the second card can also hold experts, the least used ones of every layer: `--gpu 0,1 --gpu-mode peer --max-running 1`. An RTX 30 card needs a build with `-DPEER_AMPERE=ON` for this, an RTX 40 card beside an RTX 50 one
`-DPEER_ADA=ON`. On a small test model both ways give the same answers (the log probabilities differ by 0.0035, 0.56 between two bitrates). It has not run with a full EXL3 pack yet.

The main card has to be an RTX 40. A 3060 by itself is too small and the text core has no code for it.

## How close it is

Measured on an RTX 4090 with an RTX 3060 against OpenBMB's own code and the BF16 weights. The rows below the first were measured with the NVFP4 pack.

| | |
| --- | --- |
| Text, KL to the BF16 model | 18 GB 0.014, 16 GB 0.022, NVFP4 (21 GB) 0.011. Two more texts swing a lot with every file, with them it is 0.049, 0.076 and 0.059 |
| Listens or speaks in the same seconds as the BF16 model | 99.3 % of the seconds of five conversations with sound and pictures |
| Hearing, eyes, sound maker | within 0.1 % of the release |
| Voice | the same sound codes |
| Our own test: 52 spoken questions, some with noise, pictures or interruptions | 52 right |

## What is different from the release

- It says nothing until it has heard a voice for the first time. The model by itself likes to talk into the silence.
- `--ablate MiniCPM-o-5.5-uncensor.abl3` takes the refusals out while the model runs, without changing the weights. Without it you have the plain model.
- A message with several sound clips (or a video and a clip) has each heard on its own; the release hears the message's sound as one stream.
- A video without sound gets no extra position between two pictures (`mrope_canvas.py` puts one there when frames hold no sound); with sound the positions are the release's exactly.
- The live conversation's memory is its own KV; when it fills, the server opens the conversation again with the last of the model's own words (the `reopened` event) instead of ending it.
