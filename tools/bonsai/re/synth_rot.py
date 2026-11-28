import numpy as np
exec(open('hmath.py').read().split("n=1024")[0])
rng=np.random.default_rng(0)
n=17408
# LLM-like row: Gaussian body + sparse outliers + a few large channels
w=rng.standard_normal(n)
w[rng.choice(n, size=int(0.01*n), replace=False)] *= 10.0
w[rng.choice(n, size=64, replace=False)] *= 20.0
D=rng.integers(0,2,n)*2.0-1
def tern(v,g=128):
    o=np.empty_like(v)
    for i in range(0,len(v),g):
        b=v[i:i+g]; s=np.abs(b).max(); o[i:i+g]=np.round(b/s)*s if s>0 else 0
    return o
def rot(v):
    o=np.empty_like(v)
    for i in range(0,n,1024): o[i:i+1024]=fwht(v[i:i+1024]*D[i:i+1024])
    return o
def unrot(v):
    o=np.empty_like(v)
    for i in range(0,n,1024): o[i:i+1024]=fwht(v[i:i+1024])*D[i:i+1024]
    return o
def rel(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)
qa=tern(w)                      # no rotation
qb=unrot(tern(rot(w)))          # rotate -> ternary g128 -> unrotate
print('synthetic dense row (Gaussian + 1%% 10x outliers + 64 channels 20x), g128 ternary:')
print('  no rotation : relRMSE %.4f, zero %.3f'%(rel(qa,w),(qa==0).mean()))
print('  rotated     : relRMSE %.4f, zero %.3f'%(rel(qb,w),(qb==0).mean()))
x=rng.standard_normal(n); x/=np.linalg.norm(x)
print('  output relerr no-rotation %.4f  rotated %.4f'%(np.linalg.norm(qa@x-w@x)/abs(w@x), np.linalg.norm(qb@x-w@x)/abs(w@x)))
# amax spread
for nm,v in [('orig',w),('rotated',rot(w))]:
    a=np.abs(v).reshape(-1,128).max(1); print('  per-128 amax %-8s cv %.3f max/min %.2f'%(nm,a.std()/a.mean(),a.max()/a.min()))
