import numpy as np
from gguf import GGUF

def fwht(x):
    x=np.array(x,dtype=np.float64); n=len(x); assert n&(n-1)==0
    x=x/np.sqrt(n)
    ln=1
    while ln<n:
        for i in range(0,n,2*ln):
            u=x[i:i+ln].copy(); v=x[i+ln:i+2*ln].copy()
            x[i:i+ln]=u+v; x[i+ln:i+2*ln]=u-v
        ln*=2
    return x

n=1024
# explicit Sylvester, as load_tensors_hadamard builds it: (-1)^popcount(row & col) / sqrt(n)
r=np.arange(n)[:,None]; c=np.arange(n)[None,:]
par=(r & c)
pc=np.zeros_like(par)
for k in range(10): pc ^= (par>>k)&1
H=np.where(pc&1,-1.0,1.0)/np.sqrt(n)
print('H symmetric:', np.array_equal(H,H.T), '| H H^T = I:', np.allclose(H@H.T,np.eye(n),atol=1e-12))
X=np.random.default_rng(7).standard_normal((4,n))
Y=X@H.T  # column form: mul_mat(H, x^T)
Yb=np.stack([fwht(row) for row in X])
print('butterfly == explicit matrix mul_mat:', np.allclose(Y,Yb,atol=1e-12), 'max diff %.2e'%np.max(np.abs(Y-Yb)))

# fold identity: W_f = W D H ; runtime reads H(D x)
W=np.random.default_rng(3).standard_normal((7,n))
D=np.where(np.random.default_rng(4).integers(0,2,n)==1,1.0,-1.0)
Wf=W@np.diag(D)@H        # np.diag(D)@H == D*H rows scaled? careful: W D H means scale columns of W by D then right-multiply H
x=np.random.default_rng(5).standard_normal(n)
y_direct=W@x
y_folded=Wf@(H@(D*x))
print('fold identity W x == W_f (H (D x)): max |diff| %.3e (abs scale %.1f)'%(np.abs(y_direct-y_folded).max(), np.abs(y_direct).max()))

# real row: per-128 amax spread in stored (rotated) vs recovered original basis
gg=GGUF(__import__("os").environ["BONSAI_GGUF"])
sv=gg.kv['prism.hadamard.sign_values'].astype(np.float64); widths=[int(x) for x in gg.kv['prism.hadamard.sign_widths']]
Dmap={w:sv[sum(widths[:i]):sum(widths[:i+1])] for i,w in enumerate(widths)}
name='blk.0.ffn_down.weight'; dims,tt,off=gg.tensors[name]; n0=dims[0]; rb=n0//64*18
gg.f.seek(gg.data_off+off)
b=np.frombuffer(gg.f.read(rb),dtype=np.uint8).reshape(-1,18)
d=np.frombuffer(b[:,:2].tobytes(),dtype=np.float16).astype(np.float64)
codes=np.stack([(b[:,2+j:3+j].reshape(-1) if False else ((b[:,2+(np.arange(64)//4)]>>((np.arange(64)%4)*2))&3)) for j in range(0)],axis=0) if False else None
q=((b[:,2:].reshape(-1,16)[:,None,:] >> (np.arange(4)*2)[None,:,None]) & 3).reshape(-1,64)
w=((q-1)*d[:,None]).reshape(-1)  # stored rotated row, 17408 values
a_rot=np.abs(w).reshape(-1,128).max(1)
print('stored (rotated) row: kurtosis %.3f, zero frac %.4f, per-128 amax cv %.4f max/min %.3f'%(
    ((w-w.mean())**4).mean()/((w-w.mean())**2).mean()**2, (w==0).mean(), a_rot.std()/a_rot.mean(), a_rot.max()/a_rot.min()))
# inverse: row vector e -> e H then * D, per 1024 block
Dw=Dmap[n0]
orig=np.empty_like(w)
for i in range(0,n0,1024):
    orig[i:i+1024]=fwht(w[i:i+1024])*Dw[i:i+1024]
a_orig=np.abs(orig).reshape(-1,128).max(1)
print('recovered (original basis) row: kurtosis %.3f, per-128 amax cv %.4f max/min %.3f, corr(rot,orig)=%.4f'%(
    ((orig-orig.mean())**4).mean()/((orig-orig.mean())**2).mean()**2, a_orig.std()/a_orig.mean(), a_orig.max()/a_orig.min(), np.corrcoef(np.abs(w),np.abs(orig))[0,1]))
print('  per-128 amax: rotated min/max %.5f/%.5f | original %.5f/%.5f'%(a_rot.min(),a_rot.max(),a_orig.min(),a_orig.max()))
