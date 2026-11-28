import numpy as np
from gguf import GGUF
exec(open('hmath.py').read().split("n=1024")[0])  # reuse fwht
p=__import__("os").environ["BONSAI_GGUF"]
gg=GGUF(p); sv=gg.kv['prism.hadamard.sign_values'].astype(np.float64)
widths=[int(x) for x in gg.kv['prism.hadamard.sign_widths']]
Dmap={w:sv[sum(widths[:i]):sum(widths[:i+1])] for i,w in enumerate(widths)}
name='blk.0.ffn_down.weight'; dims,tt,off=gg.tensors[name]; n0=dims[0]; rb=n0//64*18
gg.f.seek(gg.data_off+off)
b=np.frombuffer(gg.f.read(rb),dtype=np.uint8).reshape(-1,18)
d=np.frombuffer(b[:,:2].tobytes(),dtype=np.float16).astype(np.float64)
q=((b[:,2:].reshape(-1,16)[:,None,:] >> (np.arange(4)*2)[None,:,None]) & 3).reshape(-1,64)
w=((q-1)*d[:,None]).reshape(-1)
Dw=Dmap[n0]
orig=np.empty_like(w)
for i in range(0,n0,1024): orig[i:i+1024]=fwht(w[i:i+1024])*Dw[i:i+1024]

def tern_quant(v, group=128):
    out=np.empty_like(v)
    for i in range(0,len(v),group):
        blk=v[i:i+group]; s=np.abs(blk).max()
        out[i:i+group]=np.round(blk/s)*s if s>0 else 0
    return out

def rotate(v):
    out=np.empty_like(v)
    for i in range(0,len(v),1024): out[i:i+1024]=fwht(v[i:i+1024]*Dw[i:i+1024])
    return out
def unrotate(v):
    out=np.empty_like(v)
    for i in range(0,len(v),1024): out[i:i+1024]=fwht(v[i:i+1024])*Dw[i:i+1024]
    return out

# (a) ternary g128 straight in the recovered original basis
qa=tern_quant(orig)
# (b) rotate -> ternary g128 -> unrotate
qb=unrotate(tern_quant(rotate(orig)))
def relerr(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(a)
print('row W (surrogate dense, n=%d)'%n0)
print('  original-basis ternary g128 : relRMSE %.4f  zero frac %.3f'%(relerr(qa,orig),(qa==0).mean()))
print('  rotated-basis ternary g128  : relRMSE %.4f  zero frac %.3f'%(relerr(qb,orig),(qb==0).mean()))
# functional error on random inputs
rng=np.random.default_rng(11)
for trial in range(3):
    x=rng.standard_normal(n0); x/=np.linalg.norm(x)
    y=orig@x
    print('  functional rel err  original-basis %.4f   rotated %.4f'%(np.linalg.norm(qa@x-y)/abs(y), np.linalg.norm(qb@x-y)/abs(y)))
