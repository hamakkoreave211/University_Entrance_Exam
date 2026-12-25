"""BPE3 storage codec: BPE2 byte/bit planes + exact IEEE FP16 storage.
Per-block transforms bound the decoder scratch space; no quantization occurs.
"""
from pathlib import Path
import struct,sys,zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from float_entropy import encode,decode,restore,BLOCK
from bpe3_research import plane_pack,plane_unpack

def transform(raw,mode):
    if mode<=4:return encode(raw,mode)
    h=np.frombuffer(raw,dtype='<f4').astype('<f2')
    assert h.astype('<f4').tobytes()==raw
    if mode==5:return h.view(np.uint8).reshape(-1,2).T.copy().tobytes()
    if mode==6:return plane_pack(h.view('<u2').astype(np.uint32),16)
    raise ValueError(mode)
def inverse(payload,mode,n):
    if mode<=4:return decode(payload,mode)
    count=n//4
    if mode==5:h=np.frombuffer(payload,np.uint8).reshape(2,count).T.copy().reshape(-1).view('<f2')
    elif mode==6:h=plane_unpack(payload,count,16).astype('<u2').view('<f2')
    else:raise ValueError(mode)
    return h.astype('<f4').tobytes()
def encode_bpe3(raw,segments):
    entries=[];body=[];pos=0;modes=[0]*7
    for o,n in segments:
        assert pos<=o and o+n<=len(raw) and n>0 and n%4==0
        body.append(raw[pos:o]);chunk=raw[o:o+n]
        values=np.frombuffer(chunk,dtype='<f4')
        with np.errstate(over='ignore',invalid='ignore'):
            half=values.astype('<f2')
            half_exact=np.isfinite(half).all() and half.astype('<f4').tobytes()==chunk
        choices=[]
        for mode in range(7 if half_exact else 5):
            data=b''.join(transform(chunk[a:a+BLOCK],mode) for a in range(0,n,BLOCK))
            choices.append((len(zlib.compress(data,6)),mode,data))
        _,mode,data=min(choices,key=lambda x:x[0]);modes[mode]+=1
        entries.append((o,n,mode,len(data)));body.append(data);pos=o+n
    body.append(raw[pos:])
    return struct.pack('<4sII',b'BPE3',len(raw),len(entries))+b''.join(struct.pack('<IIII',*e) for e in entries)+b''.join(body),modes

def decode_bpe3(data):
    magic,size,count=struct.unpack_from('<4sII',data)
    assert magic==b'BPE3' and 0<size<=64<<20 and count<=4096
    pos=0;read=12+16*count;out=[]
    for i in range(count):
        o,n,mode,stored=struct.unpack_from('<IIII',data,12+16*i)
        assert pos<=o and n>0 and n%4==0 and o+n<=size and 0<=mode<=6
        assert stored==(n if mode<=4 else n//2) and read+o-pos+stored<=len(data)
        out.append(data[read:read+o-pos]);read+=o-pos
        for a in range(0,n,BLOCK):
            length=min(BLOCK,n-a);stored_block=length if mode<=4 else length//2
            out.append(inverse(data[read:read+stored_block],mode,length));read+=stored_block
        pos=o+n
    assert len(data)-read==size-pos;out.append(data[read:])
    result=b''.join(out);assert len(result)==size;return result

def from_bpe2(payload):
    magic,size,block,count=struct.unpack_from('<4sIII',payload);assert magic==b'BPE2' and block==BLOCK
    segments=[struct.unpack_from('<III',payload,16+12*i)[:2] for i in range(count)]
    raw=restore(payload);p,modes=encode_bpe3(raw,segments)
    assert decode_bpe3(p)==raw
    return raw,p,modes
