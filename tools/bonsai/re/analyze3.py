import numpy as np
from gguf import GGUF
p=__import__("os").environ["BONSAI_GGUF"]
gg=GGUF(p)
def scales_of(name, nrows=3):
    dims,tt,off=gg.tensors[name]; n0=dims[0]; nb=n0//64; rb=nb*18
    out=[]
    for r in range(nrows):
        gg.f.seek(gg.data_off+off+r*rb)
        b=np.frombuffer(gg.f.read(rb),dtype=np.uint8).reshape(nb,18)
        d=np.frombuffer(b[:,:2].tobytes(),dtype=np.float16).astype(np.float32)
        out.append(d)
    return np.concatenate(out)
for nm in ['blk.0.ffn_gate.weight','blk.17.ffn_up.weight','blk.40.attn_qkv.weight']:
    d=scales_of(nm)
    g=d.reshape(-1,2)  # two 64-blocks per 128 group
    eq=(g[:,0]==g[:,1])
    print(nm, 'groups',len(g), 'both-halves-equal %.4f'%eq.mean(), 'unique scale values in sample', len(np.unique(d)))
    print('   sample scales:', d[:6])
    # ratio to power of two
    lg=np.log2(d); print('   log2 d frac closeness to integer: max |x-round(x)| = %.4f'%np.max(np.abs(lg-np.round(lg))))
# total byte budget from tensor table
TOT={0:(1,4),8:(32,34),42:(64,18),143:(128,28),34:(256,54),142:(128,34),35:(256,66)}
sum_b=0; nparams=0; per={}
for n,(dims,tt,off) in gg.tensors.items():
    n0=dims[0]; n1=np.prod(dims[1:]) if len(dims)>1 else 1
    bs,ts=TOT[tt]
    b=(n0//bs)*ts*n1
    sum_b+=b; nparams+=int(n0*n1); per[tt]=per.get(tt,0)+b
print('tensor bytes total %.4f GB (%.4f GiB)'%(sum_b/1e9, sum_b/2**30))
print('params (all stored tensors) %.4f B'%(nparams/1e9))
print('bytes by ggml type:', {k:round(v/1e9,3) for k,v in per.items()})
print('bpw overall (tensor bytes / params): %.4f'%(sum_b*8/nparams))
# hypothetical PTQ1_0 repack of the same ternary weights
# every matmul weight tensor, including embeddings/output, at 28 bytes/128
ptq=sum((dims[0]//128)*28*(np.prod(dims[1:]) if len(dims)>1 else 1) for n,(dims,tt,off) in gg.tensors.items() if tt==42)
print('same tensors at PTQ1_0: %.4f GB'%(ptq/1e9))
