import numpy as np
from gguf import GGUF
gg=GGUF(__import__("os").environ["BONSAI_GGUF"])
sv=gg.kv['prism.hadamard.sign_values'].astype(np.int64)
N=len(sv); target=sv.astype(np.int8)
found=[]
def chk(name, seed, seq):
    if len(seq)>=N and np.array_equal(seq[:N].astype(np.int8),target): found.append((name,seed))
for seed in range(3000):
    chk('default_rng.integers', seed, np.random.default_rng(seed).integers(0,2,N)*2-1)
    chk('RandomState.randint', seed, np.random.RandomState(seed).randint(0,2,N)*2-1)
    chk('default_rng.choice', seed, np.random.default_rng(seed).choice(np.array([-1,1],dtype=np.int8),N))
    chk('RandomState.choice', seed, np.random.RandomState(seed).choice(np.array([-1,1],dtype=np.int8),N))
    # splitmix64 bit -> sign
    z=(np.arange(N,dtype=np.uint64)+np.uint64(seed)*np.uint64(0x9E3779B97F4A7C15))
    z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    z=z^(z>>np.uint64(31))
    chk('splitmix64.bit0', seed, (z&np.uint64(1)).astype(np.int64)*2-1)
    chk('splitmix64.bit63', seed, ((z>>np.uint64(63))&np.uint64(1)).astype(np.int64)*2-1)
print('matches:', found if found else 'none in 3000 seeds x 6 constructions')
# also check whether the three width vectors are consecutive slices of one stream (already are)
print('first 16:', target[:16].tolist())
