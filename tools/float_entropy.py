"""Bit-preserving float exponent separation and adaptive tensor encoding experiment."""
from pathlib import Path
import sys,struct,zlib,hashlib,time
import numpy as np
from pack_model import model_ranges, unpack
BLOCK=1<<20

def encode(block,mode):
    if mode==0:return block
    u=np.frombuffer(block,dtype='<u4')
    if mode in (2,4):
        u=(u&0x007fffff)|((u>>8)&0x00800000)|((u<<1)&0xff000000)
    if mode in (3,4):
        b=np.unpackbits(u.view(np.uint8).reshape(-1,4),axis=1,bitorder='little').T.copy()
        # Bit plane packing without padding: leave remainder untransformed.
        return np.packbits(b,axis=None,bitorder='little').tobytes()
    return u.view(np.uint8).reshape(-1,4).T.copy().tobytes()

def decode(block,mode):
    if mode==0:return block
    n=len(block)//4
    if mode in (3,4):
        bits=np.unpackbits(np.frombuffer(block,dtype=np.uint8),bitorder='little').reshape(32,n).T.copy()
        u=np.packbits(bits,axis=1,bitorder='little').reshape(-1).view('<u4')
    else:u=np.frombuffer(block,dtype=np.uint8).reshape(4,-1).T.copy().reshape(-1).view('<u4')
    if mode in (2,4):
        u=(u&0x007fffff)|((u&0x00800000)<<8)|((u&0xff000000)>>1)
    return u.tobytes()

def pack(p):
    raw=p.read_bytes();out=bytearray(raw);selected=[];count=[0]*5;gain=[0]*5
    for o,n in model_ranges(p,raw):
        b=raw[o:o+n]
        cand=[]
        for mode in range(5):
            c=b''.join(encode(b[a:a+BLOCK],mode) for a in range(0,n,BLOCK))
            cand.append((len(zlib.compress(c,6))+(0 if mode==0 else 12),mode,c))
        score,mode,c=min(cand,key=lambda it:it[0])
        count[mode]+=1;gain[mode]+=cand[0][0]-score
        if mode:
            out[o:o+n]=c;selected.append((o,n,mode))
    payload=struct.pack('<4sIII',b'BPE2',len(raw),BLOCK,len(selected))+b''.join(struct.pack('<III',o,n,mode) for o,n,mode in selected)+out
    return payload,count,gain

def restore(p):
    magic,size,block,count=struct.unpack_from('<4sIII',p)
    assert magic==b'BPE2' and 0<size<=64<<20 and 0<block<=BLOCK and block%4==0 and count<=4096
    start=16+12*count;assert len(p)==start+size
    out=bytearray(p[start:]);prev=0
    for i in range(count):
        o,n,mode=struct.unpack_from('<III',p,16+12*i)
        assert prev<=o and n>0 and n%4==0 and o+n<=size and 1<=mode<=4
        for a in range(o,o+n,block):
            e=min(a+block,o+n);out[a:e]=decode(p[start+a:start+e],mode)
        prev=o+n
    return bytes(out)

if __name__=='__main__':
    for k in ('det','rec'):
        p=Path('work_common/models')/k/'inference.onnx'
        t=time.monotonic();out,count,gain=pack(p)
        assert restore(out)==p.read_bytes()
        dest=Path('work_common/lossless_lab')/f'{k}.bpe'
        dest.write_bytes(out)
        print(k,'compressed bytes',len(zlib.compress(out,6)),'modes',count,'gain',gain,'sha',hashlib.sha256(restore(out)).hexdigest(),'s',round(time.monotonic()-t,2),flush=True)
