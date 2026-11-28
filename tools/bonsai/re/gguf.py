import struct, numpy as np, json, sys

T_NAMES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',30:'BF16',34:'TQ1_0',35:'TQ2_0',42:'Q2_0',142:'PQ2_0',143:'PTQ1_0'}
TYPE_SIZE = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),30:(1,2),34:(256,54),35:(256,66),42:(64,18),142:(128,34),143:(128,28)}

class GGUF:
    def __init__(self, path):
        self.f = open(path,'rb')
        f=self.f
        magic, ver, n_tensors, n_kv = struct.unpack('<4sIQQ', f.read(24))
        assert magic==b'GGUF' and ver==3
        self.kv={}
        for _ in range(n_kv):
            k=self._str(); t,=struct.unpack('<I', f.read(4)); self.kv[k]=self._val(t)
        self.tensors={}
        order=[]
        for _ in range(n_tensors):
            name=self._str(); nd,=struct.unpack('<I', f.read(4))
            dims=struct.unpack('<'+'Q'*nd, f.read(8*nd))
            tt,=struct.unpack('<I', f.read(4)); off,=struct.unpack('<Q', f.read(8))
            self.tensors[name]=(dims, tt, off); order.append(name)
        al=int(self.kv.get('general.alignment',32)); t=f.tell(); self.data_off=t+((al-t%al)%al)
        self.order=order
    def _str(self):
        n,=struct.unpack('<Q', self.f.read(8)); return self.f.read(n).decode('utf-8','replace')
    def _val(self,t):
        if t==8: return self._str()
        if t==9:
            et,n=struct.unpack('<IQ', self.f.read(12))
            if et==8: return [self._str() for _ in range(n)]
            fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[et]
            a=np.frombuffer(self.f.read(struct.calcsize('<'+fmt)*n), dtype=np.dtype(fmt)).copy()
            return a
        fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t]
        v,=struct.unpack('<'+fmt, self.f.read(struct.calcsize('<'+fmt))); return v
    def raw(self, name, max_bytes=None):
        dims,tt,off=self.tensors[name]
        n0,n1 = dims[0], dims[1] if len(dims)>1 else 1
        bs,ts=TYPE_SIZE[tt]
        assert n0%bs==0, (name,n0,tt)
        row_bytes = n0//bs*ts
        total = row_bytes*n1
        if max_bytes: total=min(total,max_bytes)
        self.f.seek(self.data_off+off); return self.f.read(total), n0, n1, tt, row_bytes

if __name__=='__main__':
    gg=GGUF(sys.argv[1])
    print('n tensors', len(gg.tensors), 'data_off', gg.data_off)
    print('file type', gg.kv.get('general.file_type'))
    wl=gg.kv['prism.hadamard.weight_names']
    print('folded weights:', len(wl))
    import collections
    c=collections.Counter(n.split('.',2)[-1] if n.startswith('blk.') else n for n in wl)
    for k,v in sorted(c.items()): print(' ', k, v)
    sv=gg.kv['prism.hadamard.sign_values']
    print('sign_values len', len(sv), 'dtype', sv.dtype, 'counts', np.bincount(sv.astype(np.int64)))
    widths=gg.kv['prism.hadamard.sign_widths']; print('widths', widths)
    print('per-width balance:', [(int(w), int((sv[sum(widths[:i]):sum(widths[:i+1])]==1).sum())) for i,w in enumerate(widths)])
    tok=[n for n in gg.tensors if not n.endswith('_norm.weight') and len(gg.tensors[n][0])>1]
    print('num matmul tensors', len(tok))
    tt=collections.Counter(gg.tensors[n][1] for n in tok); print('matmul types', tt)
    # folded width -> count
    wc=collections.Counter()
    for n in wl:
        d=gg.tensors[n][0]; wc[(n.split('.',2)[-1], int(d[0]))]+=1
    for k,v in sorted(wc.items()): print(' fold', k, v)
