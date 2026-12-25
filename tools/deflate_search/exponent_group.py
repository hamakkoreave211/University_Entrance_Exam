"""Bit-exact experiment: stable exponent bucket ordering of sign/mantissa.
Only used at build time. New decoder would be required if adopted.
"""
import sys,struct,hashlib,json,pathlib,zipfile,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'deflate_native'))
from float_entropy import encode,decode,restore,BLOCK
from measure_deflate import compress

def split_planes(u,width):
    # Serialize exactly n*width bits, including non-multiple-of-eight lengths.
    bits=((u[None,:]>>np.arange(width,dtype=np.uint32)[:,None])&1).astype(np.uint8)
    return np.packbits(bits,bitorder='little').tobytes()

def join_planes(x,n,width):
    p=np.unpackbits(np.frombuffer(x,np.uint8),bitorder='little')[:n*width].reshape(width,n)
    return np.bitwise_or.reduce(p.astype(np.uint32)<<np.arange(width,dtype=np.uint32)[:,None],axis=0)

def group(raw,mode):
    assert mode in (5,6,7)
    u=np.frombuffer(raw,'<u4')
    e=((u>>23)&255).astype(np.uint8)
    m=(u&0x7fffff)|((u>>8)&0x800000)
    order=np.argsort(e,kind='stable')
    sorted_m=m[order]
    if mode==5:
        b=sorted_m.astype('<u4').view(np.uint8).reshape(-1,4)[:,:3].T.copy().tobytes()
        return e.tobytes()+b
    if mode==6:
        return e.tobytes()+split_planes(sorted_m,24)
    return split_planes(e.astype(np.uint32),8)+split_planes(sorted_m,24)

def ungroup(data,mode):
    n=len(data)//4
    if mode==7:e=join_planes(data[:n],n,8).astype(np.uint8)
    else:e=np.frombuffer(data[:n],np.uint8)
    if mode==5:
        b=np.zeros((n,4),np.uint8);b[:,:3]=np.frombuffer(data[n:],np.uint8).reshape(3,n).T
        sm=b.view('<u4').reshape(-1)
    else:sm=join_planes(data[n:],n,24)
    m=np.empty(n,np.uint32);m[np.argsort(e,kind='stable')]=sm
    u=(m&0x7fffff)|(e.astype(np.uint32)<<23)|((m&0x800000)<<8)
    return u.astype('<u4').tobytes()

def transformed(raw,mode):
    return b''.join((encode if mode<=4 else group)(raw[a:a+BLOCK],mode) for a in range(0,len(raw),BLOCK))

def original(payload):
    magic,size,block,count=struct.unpack_from('<4sIII',payload)
    assert magic==b'BPE2' and block==BLOCK
    return restore(payload),[struct.unpack_from('<III',payload,16+12*i) for i in range(count)]

def repack(payload, modes=(5,6,7)):
    raw,segments=original(payload);out=bytearray(raw);chosen=[];counts=[0]*8
    for offset,n,old_mode in segments:
        b=raw[offset:offset+n]
        old=transformed(b,old_mode)
        score=len(compress(old,6));best=old_mode;data=old
        for mode in modes:
            c=transformed(b,mode)
            cost=len(compress(c,6))
            if cost<score:
                best=mode;data=c;score=cost
        out[offset:offset+n]=data
        counts[best]+=1;chosen.append((offset,n,best))
    result=struct.pack('<4sIII',b'BPE4',len(raw),BLOCK,len(chosen))+b''.join(struct.pack('<III',*s) for s in chosen)+out
    return result,counts

def unpack(payload):
    magic,size,block,count=struct.unpack_from('<4sIII',payload);assert magic==b'BPE4' and block==BLOCK
    start=16+12*count;assert len(payload)==start+size
    out=bytearray(payload[start:]);last=0
    for i in range(count):
        o,n,mode=struct.unpack_from('<III',payload,16+12*i)
        assert last<=o and n>0 and n%4==0 and o+n<=size and 1<=mode<=7
        for a in range(o,o+n,BLOCK):
            e=min(a+BLOCK,o+n);b=payload[start+a:start+e];out[a:e]=(decode if mode<=4 else ungroup)(b,mode)
        last=o+n
    return bytes(out)

def main(apk,out):
    rng=np.random.default_rng(17)
    for n in (1,3,8,11,257,65537):
        raw=rng.integers(0,2**32,n,dtype=np.uint32).tobytes()
        for mode in (5,6,7):assert ungroup(group(raw,mode),mode)==raw
    rows=[]
    with zipfile.ZipFile(apk) as z:
        for i in z.infolist():
            if not i.filename.endswith('.ort.bpe'):continue
            p=z.read(i);t=time.monotonic();new,counts=repack(p);raw=restore(p)
            assert unpack(new)==raw
            oldsize=len(compress(p,12));newsize=len(compress(new,12))
            row={'entry':i.filename,'bpe2_deflate12_bytes':oldsize,'bpe4_deflate12_bytes':newsize,'saved':oldsize-newsize,'new_mode_counts':counts,'original_fp32_ort_sha256':hashlib.sha256(raw).hexdigest(),'total_seconds':round(time.monotonic()-t,2)}
            rows.append(row);print(row,flush=True);out.write_text(json.dumps(rows,indent=2))
            if newsize<oldsize:
                pathlib.Path('model-lab',pathlib.PurePosixPath(i.filename).parent.name+'-group.bpe').write_bytes(new)
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:3]))
