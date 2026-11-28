import numpy as np
from gguf import GGUF
p=__import__("os").environ["BONSAI_GGUF"]
gg=GGUF(p)

def decode_q2_row(buf, n0):
    # buffer: n0/64 blocks x 18 bytes: fp16 d + 16 bytes 2-bit
    nb=n0//64
    b=np.frombuffer(buf, dtype=np.uint8).reshape(nb,18)
    d=np.frombuffer(b[:,0:2].tobytes(), dtype=np.float16).astype(np.float32)
    q=b[:,2:]
    codes=(q[:,:,None] >> (np.arange(4,dtype=np.uint8)*2)) & 3
    codes=codes.reshape(nb,64)  # byte j holds elements 4j..4j+3
    return (codes.astype(np.float32)-1.0)*d[:,None], codes, d

def stats(name, nrows=2):
    buf,n0,n1,tt,row_bytes=gg.raw(name, max_bytes=gg.tensors[name][2]*0 if False else None)
    nb=n0//64
    f=gg.f
    print(f'== {name} dims=({n0},{n1}) type={tt} row_bytes={row_bytes}')
    hist=np.zeros(4,dtype=np.int64); zero=0; tot=0; d_all=[]
    rows=[]
    for r in range(nrows):
        f.seek(gg.data_off+gg.tensors[name][2]+r*row_bytes)
        w,codes,d=decode_q2_row(f.read(row_bytes), n0)
        rows.append((w,d))
        hist+=np.bincount(codes.reshape(-1),minlength=4)
        zero+=int((codes==1).sum()); tot+=codes.size; d_all.append(d)
    print('   code histogram {0,1,2,3} =', hist.tolist(), ' zero-trit fraction = %.4f'%(zero/tot))
    print('   scale d: min %.4g max %.4g mean %.4g cv %.3f'%(np.concatenate(d_all).min(),np.concatenate(d_all).max(),np.concatenate(d_all).mean(),np.concatenate(d_all).std()/np.concatenate(d_all).mean()))
    w,d=rows[0]
    print('   per-64 max|w|/d == 1?', bool(np.allclose(np.abs(w).reshape(-1,64).max(1)/d,1,rtol=1e-3,atol=0)))
    # per-128 amax spread within one row
    a128=np.abs(w).reshape(-1,128).max(1)
    print('   per-128 amax across row: n=%d min %.4g max %.4g cv %.4f max/min %.3f'%(len(a128),a128.min(),a128.max(),a128.std()/a128.mean(),a128.max()/a128.min()))
    print('   kurtosis %.3f'%float(((w-w.mean())**4).mean()/((w-w.mean())**2).mean()**2))
    return rows

for nm in ['blk.0.ffn_gate.weight','blk.0.ffn_down.weight','blk.0.attn_qkv.weight','blk.0.ssm_out.weight','token_embd.weight','output.weight']:
    stats(nm, 1 if nm in ('token_embd.weight','output.weight') else 2)
