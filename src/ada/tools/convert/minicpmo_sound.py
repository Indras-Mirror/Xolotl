#!/usr/bin/env python3
"""minicpmo_sound.py - MiniCPM-o's small models and its speakers as the engine reads them (src/models/minicpmo).

  minicpmo_sound.py senses CHECKPOINT OUT.safetensors       hearing, eyes and voice in BF16 as they are, and the vocoder: all xolotl-ada-omni
                                                            needs beside the pack and a speaker
  minicpmo_sound.py vocoder ASSETS OUT.safetensors          the vocoder alone; ASSETS: the checkpoint's assets/token2wav_causal_vocoder
  minicpmo_sound.py voice ASSETS SAMPLE.wav OUT.safetensors [--seconds N]
                                                            a speaker from a recording (2 to 15 s; the two ONNX models run here, once,
                                                            so the engine needs neither). Needs onnxruntime, s3tokenizer, torchaudio, soundfile.

The vocoder: `flow.*` in FP16, `hift.*` in FP32 with the weight norms folded in, convolutions as [out][width][in]. The flow runs at ten fixed
times, so what its blocks take from the time is computed here (`flow.mod`, `flow.mod_final`) and the weights it comes from stay out.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

STEPS = 10
RATE = 24000
HOP = 480


def times():
    """The Euler steps' times 0 .. 1, close together at the start."""
    return 1 - torch.cos(torch.linspace(0, 1, STEPS + 1, dtype=torch.float64) * 0.5 * math.pi)


def modulation(flow):
    """(steps, blocks, 9, width) and (steps, 2, width): shifts, 1 + scales and gates, as the kernels take them."""
    silu = torch.nn.functional.silu
    at = lambda name: flow["decoder.estimator." + name].double()
    t = times()[:STEPS] * 1000
    freqs = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float64) / 128)
    args = t[:, None] * freqs[None]
    e = torch.cat([torch.cos(args), torch.sin(args)], -1)
    e = silu(e @ at("t_embedder.mlp.0.weight").T + at("t_embedder.mlp.0.bias"))
    e = silu(e @ at("t_embedder.mlp.2.weight").T + at("t_embedder.mlp.2.bias"))
    depth = 1 + max(int(k.split(".")[3]) for k in flow if k.startswith("decoder.estimator.blocks."))
    rows = [e @ at(f"blocks.{b}.adaLN_modulation.1.weight").T + at(f"blocks.{b}.adaLN_modulation.1.bias") for b in range(depth)]
    mod = torch.stack(rows, 1).reshape(STEPS, depth, 9, -1)
    mod[:, :, [1, 4, 7]] += 1
    last = (e @ at("final_layer.adaLN_modulation.1.weight").T + at("final_layer.adaLN_modulation.1.bias")).reshape(STEPS, 2, -1)
    last[:, 1] += 1
    return mod.float(), last.float()


def vocoder(assets):
    flow = torch.load(assets / "flow.pt", map_location="cpu", weights_only=True)
    hift = torch.load(assets / "hift.pt", map_location="cpu", weights_only=True)
    tensors = {}
    for name, w in flow.items():
        if "adaLN" in name or "t_embedder" in name:
            continue
        w = w.permute(0, 2, 1) if w.ndim == 3 else w
        if w.abs().max() > 60000:
            raise SystemExit(f"{name}: too large for FP16")
        tensors["flow." + name.replace("decoder.estimator.", "dit.")] = w.half().contiguous()
    tensors["flow.mod"], tensors["flow.mod_final"] = modulation(flow)
    tensors["flow.times"] = times().float()
    for name, w in hift.items():
        if name.endswith("original1"):
            stem = name.removesuffix(".parametrizations.weight.original1")
            length = hift[stem + ".parametrizations.weight.original0"].double()
            w = w.double()
            w = (w * length / w.flatten(1).norm(dim=1).reshape(length.shape)).float()
            name = stem + ".weight"
        elif name.endswith("original0"):
            continue
        tensors["hift." + name] = (w.permute(0, 2, 1) if w.ndim == 3 else w).float().contiguous()
    return tensors


def senses(checkpoint):
    from safetensors import safe_open
    from checkpoint_minicpmo import PARTS
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = vocoder(checkpoint / "assets/token2wav_causal_vocoder")
    for shard in sorted({f for name, f in index.items() if name.startswith(PARTS)}):
        with safe_open(checkpoint / shard, "pt") as f:
            tensors.update({name: f.get_tensor(name) for name, at in index.items() if at == shard and name.startswith(PARTS)})
    return tensors


def write(tensors, out):
    save_file(tensors, out)
    print(f"{out}: {len(tensors)} tensors, {Path(out).stat().st_size / 1e6:.0f} MB")


def mel_24k(audio):
    """[samples] at 24 kHz to [frames, 80], as the flow was trained on."""
    from librosa.filters import mel as basis
    y = torch.nn.functional.pad(audio[None, None], (720, 720), mode="reflect")[0]
    spec = torch.view_as_real(torch.stft(y, 1920, HOP, 1920, torch.hann_window(1920), center=False, return_complex=True))
    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    mel = torch.from_numpy(basis(sr=RATE, n_fft=1920, n_mels=80, fmin=0, fmax=8000)).float() @ spec
    return torch.log(mel.clamp(min=1e-5))[0].T


def voice(assets, wav, out, seconds):
    import onnxruntime
    import s3tokenizer
    import soundfile
    import torchaudio
    from torchaudio.compliance import kaldi
    x, rate = soundfile.read(wav, dtype="float32", always_2d=True)
    x = torch.from_numpy(x)
    if seconds:
        x = x[: int(seconds * rate)]
    length = len(x) / rate
    if not 2.2 <= length <= 15:
        raise SystemExit(f"{wav}: {length:.1f} s; a speaker takes 2.2 to 15 s (--seconds N keeps the first N)")
    at = lambda y, r: y if rate == r else torchaudio.transforms.Resample(rate, r)(y)
    wave16, wave24 = at(x[:, 0], 16000), at(x.mean(1), RATE)
    tokenizer = s3tokenizer.load_model(str(assets / "speech_tokenizer_v2_25hz.onnx")).eval()
    mels, lens = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(wave16)])
    with torch.no_grad():
        codes = tokenizer.quantize(mels, lens)[0][0].int()
    fbank = kaldi.fbank(wave16[None], num_mel_bins=80, dither=0, sample_frequency=16000)
    fbank = fbank - fbank.mean(0, keepdim=True)
    print_model = onnxruntime.InferenceSession(str(assets / "campplus.onnx"), providers=["CPUExecutionProvider"])
    speaker = print_model.run(None, {print_model.get_inputs()[0].name: fbank[None].numpy()})[0][0]
    mel = mel_24k(wave24)
    want = 2 * len(codes)
    mel = torch.cat([mel, mel[-1:].expand(max(0, want - len(mel)), -1)])[:want]   # two frames a code
    save_file({"speaker": torch.from_numpy(np.ascontiguousarray(speaker)).float(), "codes": codes.contiguous(), "mel": mel.contiguous(),
               "wave16": wave16.contiguous()}, out)
    print(f"{out}: {length:.1f} s, {len(codes)} codes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="job", required=True)
    c = sub.add_parser("senses")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("out")
    v = sub.add_parser("vocoder")
    v.add_argument("assets", type=Path)
    v.add_argument("out")
    s = sub.add_parser("voice")
    s.add_argument("assets", type=Path)
    s.add_argument("wav")
    s.add_argument("out")
    s.add_argument("--seconds", type=float)
    a = p.parse_args()
    if a.job == "voice":
        voice(a.assets, a.wav, a.out, a.seconds)
    else:
        write(senses(a.checkpoint) if a.job == "senses" else vocoder(a.assets), a.out)
