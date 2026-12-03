#!/usr/bin/env python3
"""dsv41_loop_to_gguf.py ADAPTER_DIR OUT.gguf [--entry FILE]

Converts jasontitus's looped DeepSeek-V4.1-Flash adapter (dsv41-loop-eval release: loop.json, entry.safetensors,
core/adapter.safetensors, coda/adapter.safetensors) into one GGUF that ds41_generate --loop-adapter reads.

Every matrix is stored ready for ggml_mul_mat (no transposes at load):
  loop.entry.p{q}.at   [r, 2D]  = entry a^T      loop.entry.p{q}.bt  [D, r] = entry b^T
  loop.entry.p{q}.tgs  [HC, D]  = tanh(gs)       loop.entry.p{q}.gm  [HC, D]
  loop.blk.{L}.{site}.at [r, in] = lora_a^T      loop.blk.{L}.{site}.bt [out, r] = (scale * lora_b)^T
  wo_a: loop.blk.{L}.wo_a.at [G, r, in_g], .bt [G, out_g, r] (one batch per head group)
sites: wq_a wkv wq_b wo_a wo_b shexp_w1 (gate) shexp_w3 (up) shexp_w2 (down).
Math = dsv41_loop/math_ops.py (entry_apply, lora_delta, grouped_wo_a_lora_delta); scale = lora_scale (alpha / rank).
"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'third_party', 'llama.cpp', 'gguf-py'))
import gguf


def load_st(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            assert v['dtype'] == 'F32', (k, v['dtype'])
            a, b = v['data_offsets']
            f.seek(base + a)
            out[k] = np.frombuffer(f.read(b - a), dtype=np.float32).reshape(v['shape']).copy()
    return out


def lora_pair(t, pfx):
    for sa, sb, tr in (('.lora_a', '.lora_b', False), ('.lora_A.weight', '.lora_B.weight', True)):
        if pfx + sa in t and pfx + sb in t:
            a, b = t[pfx + sa], t[pfx + sb]
            return (a.T, b.T) if tr else (a, b)   # -> a [in, r], b [r, out]
    return None


SITES = {'wq_a': 'attn.linears.wq_a', 'wkv': 'attn.linears.wkv', 'wq_b': 'attn.linears.wq_b', 'wo_b': 'attn.linears.wo_b',
         'shexp_w1': 'ffn.shared_experts.w1', 'shexp_w3': 'ffn.shared_experts.w3', 'shexp_w2': 'ffn.shared_experts.w2'}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    entry_path = sys.argv[sys.argv.index('--entry') + 1] if '--entry' in sys.argv else os.path.join(src, 'entry.safetensors')
    cfg = json.load(open(os.path.join(src, 'loop.json')))
    scale = float(cfg['lora_scale'])
    D, HC = int(cfg['hidden']), int(cfg['hc_mult'])
    w = gguf.GGUFWriter(dst, 'deepseek41-loop')
    w.add_uint32('loop.core_lo', cfg['core'][0]); w.add_uint32('loop.core_hi', cfg['core'][1])
    w.add_uint32('loop.coda_lo', min(cfg['coda'])); w.add_uint32('loop.coda_hi', max(cfg['coda']) + 1)
    w.add_uint32('loop.trained_passes', cfg['passes']); w.add_float32('loop.lora_scale', scale)
    w.add_string('loop.source', json.dumps(cfg.get('source', {})))
    ent = load_st(entry_path)
    np_ = 0
    for q in range(1, cfg['passes']):
        p = f'entry.p{q}.'
        a, b, gs, gm = ent[p + 'a'], ent[p + 'b'], ent[p + 'gs'], ent[p + 'gm']
        assert a.shape[0] == 2 * D and b.shape[1] == D and gs.shape == (HC, D), (a.shape, b.shape, gs.shape)
        w.add_tensor(f'loop.entry.p{q}.at', np.ascontiguousarray(a.T))
        w.add_tensor(f'loop.entry.p{q}.bt', np.ascontiguousarray(b.T))
        w.add_tensor(f'loop.entry.p{q}.tgs', np.tanh(gs).astype(np.float32))
        w.add_tensor(f'loop.entry.p{q}.gm', np.ascontiguousarray(gm))
        np_ += 1
    nt = 0
    for part in ('core', 'coda'):
        t = load_st(os.path.join(src, part, 'adapter.safetensors'))
        for L in cfg['adapters'][part]['layers']:
            pre = f'blocks.{L}.'
            for site, name in SITES.items():
                pr = lora_pair(t, pre + name)
                if pr is None:
                    continue
                a, b = pr
                w.add_tensor(f'loop.blk.{L}.{site}.at', np.ascontiguousarray(a.T))
                w.add_tensor(f'loop.blk.{L}.{site}.bt', np.ascontiguousarray((scale * b).T))
                nt += 1
            gp = [lora_pair(t, pre + f'attn.linears.wo_a.g{g}') for g in range(64)]
            gp = [x for x in gp if x is not None]
            if gp:
                w.add_tensor(f'loop.blk.{L}.wo_a.at', np.ascontiguousarray(np.stack([a.T for a, _ in gp])))           # [G, r, in]
                w.add_tensor(f'loop.blk.{L}.wo_a.bt', np.ascontiguousarray(np.stack([(scale * b).T for _, b in gp])))  # [G, out, r]
                nt += 1
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f'{dst}: {np_} entry slots, {nt} LoRA sites, scale {scale}, core {cfg["core"]}, coda {cfg["coda"]}')


if __name__ == '__main__':
    main()
