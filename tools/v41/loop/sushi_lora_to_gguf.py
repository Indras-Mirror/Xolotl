#!/usr/bin/env python3
"""Single-pass sushi-dsv41-loop-v1 checkpoint -> llama.cpp LoRA adapter GGUF for ds41_generate --lora.

For loop checkpoints whose LoRA is meant to run in ONE pass (no loop, entry gates unused), e.g.
JordiHugging/spark-ds41f-loop-adapter checkpoints/simple-candidate-1 ("pure single-pass L30-37 LoRA").
The loop entry (entry.safetensors) is NOT converted: --lora runs the base model's single pass with
y += alpha / r * B (A x) on the adapted projections.  Use --loop-adapter (dsv41_loop_to_gguf.py) for looped ones.

  sushi a [in, r], b [r, out]  ->  blk.L.<weight>.weight.lora_a (numpy [r, in] = ggml ne [in, r]),
                                    blk.L.<weight>.weight.lora_b (numpy [out, r] = ggml ne [r, out]),
  adapter.lora.alpha = lora_scale * rank (the engine multiplies B by S * alpha / r).

usage: sushi_lora_to_gguf.py <checkpoint dir with loop.json> <out.gguf>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'third_party', 'llama.cpp', 'gguf-py'))
import gguf  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

SITES = {'wq_a': 'attn_q_a', 'wq_b': 'attn_q_b', 'wkv': 'attn_kv', 'wo_b': 'attn_output_b',
         'shexp_w1': 'ffn_gate_shexp', 'shexp_w3': 'ffn_up_shexp', 'shexp_w2': 'ffn_down_shexp'}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, 'loop.json')))
    if cfg.get('format') != 'sushi-dsv41-loop-v1':
        sys.exit(f'{src}: not sushi-dsv41-loop-v1')
    rank, scale = int(cfg['lora_rank']), float(cfg['lora_scale'])
    w = gguf.GGUFWriter(dst, 'deepseek4')
    w.add_string('general.type', 'adapter')
    w.add_string('adapter.type', 'lora')
    w.add_float32('adapter.lora.alpha', scale * rank)
    w.add_string('general.source.url', src)
    n = 0
    for part, info in cfg['adapters'].items():
        t = load_file(os.path.join(src, part, 'adapter.safetensors'))
        for L in info['layers']:
            for tgt in info['targets']:
                if tgt not in SITES:
                    sys.exit(f'{part} L{L}: target {tgt} has no --lora site')
                ka = (f'blocks.{L}.ffn.shared_experts.{tgt[6:]}.lora_a' if tgt.startswith('shexp_')
                      else f'blocks.{L}.attn.linears.{tgt}.lora_a')
                if ka not in t:
                    sys.exit(f'{part} L{L} {tgt}: {ka} missing')
                a, b = t[ka].astype(np.float32), t[ka[:-len('lora_a')] + 'lora_b'].astype(np.float32)
                if a.shape[1] != rank or b.shape[0] != rank:
                    sys.exit(f'{ka}: rank {a.shape} {b.shape} != {rank}')
                base = f'blk.{L}.{SITES[tgt]}.weight'
                w.add_tensor(base + '.lora_a', np.ascontiguousarray(a.T))   # [r, in]
                w.add_tensor(base + '.lora_b', np.ascontiguousarray(b.T))   # [out, r]
                n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'{dst}: {n} LoRA projections, rank {rank}, alpha {scale * rank} (scale {scale}); entry not used (single pass)')


if __name__ == '__main__':
    main()
