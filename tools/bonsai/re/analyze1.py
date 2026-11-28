import numpy as np, sys, collections
from gguf import GGUF
p=__import__("os").environ["BONSAI_GGUF"]
gg=GGUF(p)
sv=gg.kv['prism.hadamard.sign_values'].astype(np.int64)
widths=[int(x) for x in gg.kv['prism.hadamard.sign_widths']]
print('sign_values: n=%d  +1=%d  -1=%d  dtype=%s'%(len(sv),(sv==1).sum(),(sv==-1).sum(),sv.dtype))
off=0
for w in widths:
    v=sv[off:off+w]; off+=w
    print(f'  width {w}: +1={int((v==1).sum())} ({100*(v==1).mean():.2f}%)  blocks of 1024 exact-balance={int(sum(abs(blk.sum())==0 for blk in v.reshape(-1,1024)))}/{w//1024}')
    # autocorrelation at small lags
    ac=[float(np.mean(v[:-l]*v[l:])) for l in (1,2,3,4,7,8,16,31,32,64,128,1024)]
    print('    autocorr lags 1,2,3,4,7,8,16,31,32,64,128,1024 =', ' '.join(f'{a:+.3f}' for a in ac))
    print('    runs: mean run length %.3f  max run %d'%(np.mean(np.diff(np.flatnonzero(np.diff(v)!=0)) if len(np.flatnonzero(np.diff(v)!=0))>1 else [1]), 0))
    # run-length stats
    d=np.flatnonzero(np.diff(v)!=0)+1
    runs=np.diff(np.concatenate(([0],d,[len(v)])))
    print('    runlen mean %.3f max %d;  5-gram repeats %d'%(runs.mean(),runs.max(), 0))
# is the sign vector maybe a Hadamard row sign? check if D equals product of two independent-looking random sequences: just print first 32
print('first 32 signs of width 5120:', ''.join('+' if x==1 else '-' for x in sv[:32]))
# distinct structure: correlation between widths
a,b,c=sv[:5120],sv[5120:5120+6144],sv[5120+6144:]
print('mean product 5120 vs first 5120 of 6144: %+.4f'%np.mean(a*b[:5120]))
print('mean product first 5120 of 6144 vs 17408: %+.4f'%np.mean(b[:5120]*c[:5120]))
# is it derived from a simple hash of index? test parity patterns
idx=np.arange(5120)
for name,seq in [('bit0',((idx>>0)&1)),('bit1',((idx>>1)&1)),('bit5',((idx>>5)&1)),('popcount-parity',np.array([bin(i).count('1')&1 for i in range(5120)]))]:
    s=np.where(seq==1,1,-1)
    print('  match', name, float(np.mean(s==a)))
