# G0 (CPU): the ggml patch's generic dequantize_row_tqp_impl(K) re-written in numpy, vs heal/tqp_torch.decode (bit-identical
# to libtqp/ggml for TQP3-7), on real Zac TQP3 (L00 gate) and TQP4 (L38 gate) bytes.
import sys, numpy as np, torch
sys.path.insert(0, "/home/mal/.quetza-data/qwen4/heal")
import tqp_torch as TQ, ggufraw
Z = "/media/mal/Team CX2/qwen4-35b/xq-clean/out/Qwen4-35B-A3B-XQ-zac7GB.gguf"
T = ggufraw.tensors(Z)
L = TQ.lut("cpu").numpy() if hasattr(TQ.lut("cpu"), "numpy") else np.asarray(TQ.lut("cpu"))
def c_impl(raw, K, nblk):
    bsz = 2 + 8 * K; nbq = 8 * K; out = np.empty(nblk * 128, np.float32)
    lut16 = L.astype(np.float32).reshape(-1)
    for ib in range(nblk):
        x = raw[ib * bsz:(ib + 1) * bsz]
        d = np.frombuffer(bytes(x[:2]), np.float16)[0].astype(np.float32); qs = x[2:]
        for t in range(64):
            off = (63 - t) * K; i0 = off >> 3; i1 = i0 + 1 if i0 + 1 < nbq else 0; i2 = i1 + 1 if i1 + 1 < nbq else 0
            w = int(qs[i0]) | (int(qs[i1]) << 8) | (int(qs[i2]) << 16); s = (w >> (off & 7)) & 0x7fff
            p = ((s * 0x9e3779b1) & 0xffffffff) >> 21
            out[ib * 128 + 2 * t] = d * lut16[2 * p]; out[ib * 128 + 2 * t + 1] = d * lut16[2 * p + 1]
    return out
for name in ["blk.0.ffn_gate_exps.weight", "blk.38.ffn_gate_exps.weight", "blk.11.ffn_up_exps.weight"]:
    ty, dims, _, nbytes = T[name]
    K = {151: 3, 150: 4, 149: 7, 148: 6, 147: 5}.get(ty)
    if K is None: print(name, "type", ty, "skip"); continue
    raw = np.asarray(ggufraw.raw(Z, name)).reshape(-1)
    nblk = 64
    ref = TQ.decode(torch.from_numpy(raw[: nblk * (2 + 8 * K)].copy()), K).reshape(-1).float().numpy()[: nblk * 128]
    got = c_impl(raw, K, nblk)
    print(name, "type", ty, "K", K, "max|diff|", float(np.abs(ref - got).max()), "bit-identical", bool(np.array_equal(ref, got)))
