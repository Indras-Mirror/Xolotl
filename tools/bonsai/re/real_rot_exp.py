import numpy as np, struct
from gguf import GGUF
exec(open('hmath.py').read().split("n=1024")[0])  # fwht()

gg=GGUF(__import__("os").environ["BONSAI_GGUF"])

def read_q4_0_row(name, r):
    dims,tt,off=gg.tensors[name]; n0=dims[0]; assert tt==2
    nb=n0//32; rb=nb*18
    gg.f.seek(gg.data_off+off+r*rb)
    b=np.frombuffer(gg.f.read(rb),dtype=np.uint8).reshape(nb,18)
    d=np.frombuffer(b[:,:2].tobytes(),dtype=np.float16).astype(np.float64)
    q=b[:,2:]
    lo=(q & 0x0F).astype(np.int64); hi=(q>>4).astype(np.int64)
    v=np.empty((nb,32)); v[:,:16]=lo-8; v[:,16:]=hi-8
    return (v*d[:,None]).reshape(-1)

def tern(v, g=128):
    o=np.empty_like(v)
    for i in range(0,len(v),g):
        b=v[i:i+g]; s=np.abs(b).max(); o[i:i+g]=np.round(b/s)*s if s>0 else 0
    return o
def rot(v,D):
    o=np.empty_like(v)
    for i in range(0,len(v),1024): o[i:i+1024]=fwht(v[i:i+1024]*D[i:i+1024])
    return o
def unrot(v,D):
    o=np.empty_like(v)
    for i in range(0,len(v),1024): o[i:i+1024]=fwht(v[i:i+1024])*D[i:i+1024]
    return o
def rel(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)

rng=np.random.default_rng(42)
print('REAL non-ternary transformer rows (Bonsai MTP block, stored Q4_0), g128 ternary:')
for name in ['blk.64.ffn_gate.weight','blk.64.ffn_down.weight','blk.64.attn_q.weight']:
    dims,tt,off=gg.tensors[name]; n0=dims[0]
    D=rng.integers(0,2,n0)*2.0-1
    for r in (0,):
        w=read_q4_0_row(name,r)
        qa=tern(w)                      # plain ternary
        qb=unrot(tern(rot(w,D)),D)      # rotate -> ternary -> unrotate
        x=rng.standard_normal(n0); x/=np.linalg.norm(x)
        y=w@x
        print('  %-26s n=%5d  plain: relRMSE %.4f out_err %.4f | rotated: relRMSE %.4f out_err %.4f  zeros plain %.2f rot %.2f'%(
            name,n0,rel(qa,w),np.linalg.norm(qa@x-y)/abs(y),rel(qb,w),np.linalg.norm(qb@x-y)/abs(y),(qa==0).mean(),(qb==0).mean()))
