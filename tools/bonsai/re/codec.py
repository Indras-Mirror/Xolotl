import numpy as np, math

def lroundf(v):  # C lroundf: round half away from zero
    return int(math.floor(abs(v)+0.5))*(1 if v>=0 else -1)

def f16(x): return np.float16(x)

def enc_ptq(x):  # x: 128 floats -> 28 bytes
    x=np.asarray(x,dtype=np.float32)
    d=float(np.max(np.abs(x))); id_=1.0/d if d else 0.0
    qs=bytearray(24); qh=bytearray(2)
    j=0; xo=0
    for c in (32,16,8):
        while j+c<=24:
            for m in range(c):
                q=0
                for n in range(5):
                    xi=lroundf(float(x[xo+m+n*c])*id_)+1
                    q=(q*3+xi)&0xFF
                q=((q*256)+242)//243
                qs[j+m]=q
            j+=c; xo+=5*c
    for h in range(2):
        q=0
        for m in range(4):
            xi=lroundf(float(x[xo+h+m*2])*id_)+1
            q=q*3+xi
        q=q*3
        q=((q*256)+242)//243
        qh[h]=q
    return bytes(qs)+bytes(qh)+struct_half(d)

def struct_half(d):
    import struct
    return struct.pack('<e', d)

def dec_ptq(blk):
    import struct
    qs=blk[:24]; qh=blk[24:26]; d=struct.unpack('<e',blk[26:28])[0]
    d=np.float32(d); out=[]
    pow3=[1,3,9,27,81,243]
    j=0
    for c in (32,16,8):
        while j+c<=24:
            for n in range(5):
                for m in range(c):
                    q=(qs[j+m]*pow3[n])&0xFF
                    xi=((q*3)&0xFFFF)>>8
                    out.append(np.float32(xi-1)*d)
            j+=c
    for n in range(4):
        for h in range(2):
            q=(qh[h]*pow3[n])&0xFF
            xi=((q*3)&0xFFFF)>>8
            out.append(np.float32(xi-1)*d)
    return np.array(out,dtype=np.float32)

def enc_q2(x):  # 64 floats -> 18 bytes
    x=np.asarray(x,dtype=np.float32)
    d=float(np.max(np.abs(x))); id_=np.float32(1.0/np.float32(d)) if d>0 else np.float32(0.0)
    qs=bytearray(16)
    for j in range(64):
        v=np.float32(x[j])*id_; q=int(math.floor(abs(float(v))+0.5))*(1 if v>=0 else -1)+1
        q=max(0,min(3,q))
        qs[j//4] |= q << ((j%4)*2)
    return struct_half(d)+bytes(qs)  # block_q2_0: d first, then qs

if __name__=='__main__':
    # parse C output
    lines=open('c_out.txt').read().splitlines()
    hexa=[l for l in lines if l.startswith('PTQ_A')][0].split()[2]
    hexd=[l for l in lines if l.startswith('Q2_D')][0].split()[2]
    dqa=[]
    idx=lines.index([l for l in lines if l.startswith('DQ_A')][0])
    for l in lines[idx+1:]:
        if l.startswith(('DQ_B','DQ_D','PTQ_A','Q2_D','TERN_')): break
        dqa+= [float(x) for x in l.split()]
    dqd=[]
    idx=lines.index([l for l in lines if l.startswith('DQ_D')][0])
    for l in lines[idx+1:]:
        if l.startswith(('DQ_B','DQ_D','PTQ_A','Q2_D','TERN_')): break
        dqd+= [float(x) for x in l.split()]
    a=np.array([0.6*np.sin(0.37*j)+0.25*np.cos(1.13*j)+0.05*np.sin(2.7*j) for j in range(512)],dtype=np.float32)
    d0=np.array([0.5*np.sin(0.11*j)+0.3*np.cos(0.7*j) for j in range(512)],dtype=np.float32)
    py_ptq=b''.join(enc_ptq(a[i*128:(i+1)*128]) for i in range(4))
    py_q2=b''.join(enc_q2(d0[i*64:(i+1)*64]) for i in range(8))
    print('PTQ1_0 bytes identical to C:', py_ptq.hex()==hexa, '| blocks', len(hexa)//56)
    print('Q2_0   bytes identical to C:', py_q2.hex()==hexd, '| blocks', len(hexd)//36)
    py_dq=np.concatenate([dec_ptq(py_ptq[i*28:(i+1)*28]) for i in range(4)])
    print('PTQ1_0 dequant identical to C: ', np.array_equal(py_dq, np.array(dqa,dtype=np.float32)), 'maxdiff', float(np.max(np.abs(py_dq-np.array(dqa,dtype=np.float32)))))
    py_dqd=np.concatenate([dec_ptq if False else dec_ptq for _ in []]) if False else None
    # Q2_0 decode
    def dec_q2(b):
        import struct
        d=np.float32(struct.unpack('<e',b[0:2])[0]); out=np.empty(64,np.float32)
        for j in range(64):
            q=(b[2+j//4]>>((j%4)*2))&3
            out[j]=np.float32(q-1)*d
        return out
    py_qd=np.concatenate([dec_q2(py_q2[i*18:(i+1)*18]) for i in range(8)])[:128]
    print('Q2_0 dequant identical to C: ', np.array_equal(py_qd, np.array(dqd,dtype=np.float32)))
