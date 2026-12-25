"""Lossless storage-only codec comparison. Never changes float values.
Uses known BPE2 ranges from tested APK; raw gaps remain exact. Research format.
"""
import hashlib, json, pathlib, struct, sys, zipfile, zlib, time, math
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from float_entropy import encode,decode,restore,BLOCK

def plane_pack(x,width):
    # concatenate least-significant bit planes, no padding between planes
    return np.packbits(((x[None,:]>>np.arange(width,dtype=np.uint32)[:,None])&1).astype(np.uint8).reshape(-1),bitorder='little').tobytes()
def plane_unpack(b,n,width):
    bits=np.unpackbits(np.frombuffer(b,dtype=np.uint8),bitorder='little',count=n*width).reshape(width,n)
    out=np.zeros(n,dtype=np.uint32)
    for k in range(width):out|=bits[k].astype(np.uint32)<<k
    return out

def options(raw):
    u=np.frombuffer(raw,dtype='<u4')
    # Same four reversible BPE2 alternatives plus raw.
    for mode in range(5):
        yield mode,b''.join(encode(raw[a:a+BLOCK],mode) for a in range(0,len(raw),BLOCK))
    f=u.view('<f4')
    if np.isfinite(f).all():
        with np.errstate(over='ignore',invalid='ignore'):
            h=f.astype('<f2')
            restored=h.astype('<f4')
        if restored.tobytes()==raw:
            b=h.view(np.uint8).reshape(-1,2)
            yield 5,b.T.copy().tobytes()
            yield 6,plane_pack(h.view('<u2').astype(np.uint32),16)
    # Exact dictionary coding on repeated 32-bit patterns only.
    values,inv,counts=np.unique(u,return_inverse=True,return_counts=True)
    if 1<=len(values)<=65536 and len(values)*4<len(raw)//3:
        width=max(1,(len(values)-1).bit_length())
        for mode in (7,8):
            if mode==7:
                table=values;idx=inv.astype(np.uint32)
            else:
                order=np.argsort(-counts,kind='stable');table=values[order];remap=np.empty(len(order),dtype=np.uint32);remap[order]=np.arange(len(order),dtype=np.uint32);idx=remap[inv]
            yield mode,struct.pack('<I',len(table))+table.astype('<u4').tobytes()+plane_pack(idx,width)
    all_bits=int(np.bitwise_or.reduce(u))
    zeros=(all_bits&-all_bits).bit_length()-1 if all_bits else 31
    if zeros>=3:
        yield 9,bytes([zeros])+plane_pack(u>>zeros,32-zeros)

def inverse(mode,payload,length):
    if 0<=mode<=4:
        assert len(payload)==length
        return b''.join(decode(payload[a:a+BLOCK],mode) for a in range(0,length,BLOCK))
    n=length//4
    if mode==5:
        h=np.frombuffer(payload,np.uint8).reshape(2,n).T.copy().reshape(-1).view('<f2')
        return h.astype('<f4').tobytes()
    if mode==6:
        h=plane_unpack(payload,n,16).astype('<u2').view('<f2')
        return h.astype('<f4').tobytes()
    if mode in (7,8):
        count,=struct.unpack_from('<I',payload);assert 1<=count<=65536
        table=np.frombuffer(payload,dtype='<u4',count=count,offset=4)
        idx=plane_unpack(payload[4+count*4:],n,max(1,(count-1).bit_length()))
        assert (idx<count).all()
        return table[idx].astype('<u4').tobytes()
    if mode==9:
        zeros=payload[0];assert 3<=zeros<=31
        return (plane_unpack(payload[1:],n,32-zeros)<<zeros).astype('<u4').tobytes()
    raise ValueError(mode)

def pack(raw,segments):
    entries=[];body=[];pos=0;stats={}
    for o,n in segments:
        assert pos<=o and o+n<=len(raw)
        body.append(raw[pos:o]);chunk=raw[o:o+n]
        mode,payload=min(options(chunk),key=lambda m:len(zlib.compress(m[1],6)))
        assert inverse(mode,payload,n)==chunk
        entries.append((o,n,mode,len(payload)));body.append(payload);pos=o+n
        stats[str(mode)]=stats.get(str(mode),0)+1
    body.append(raw[pos:])
    return struct.pack('<4sII',b'BPE3',len(raw),len(entries))+b''.join(struct.pack('<IIII',*e) for e in entries)+b''.join(body),stats

def unpack(data):
    magic,size,count=struct.unpack_from('<4sII',data);assert magic==b'BPE3' and 0<size<=64<<20 and count<=4096
    pos=0;read=12+16*count;out=[]
    for i in range(count):
        o,n,mode,stored=struct.unpack_from('<IIII',data,12+16*i)
        assert pos<=o and n>0 and n%4==0 and o+n<=size and read+o-pos+stored<=len(data)
        out.append(data[read:read+o-pos]);read+=o-pos
        out.append(inverse(mode,data[read:read+stored],n));read+=stored;pos=o+n
    assert len(data)-read==size-pos;out.append(data[read:])
    result=b''.join(out);assert len(result)==size;return result

def main(apk,dest):
    result={}
    with zipfile.ZipFile(apk) as z:
        for name in z.namelist():
            if not name.startswith('assets/models/') or not name.endswith('.bpe'):continue
            prev=z.read(name);magic,sz,block,count=struct.unpack_from('<4sIII',prev)
            assert magic==b'BPE2' and block==BLOCK
            segments=[struct.unpack_from('<III',prev,16+12*i)[:2] for i in range(count)]
            raw=restore(prev);assert len(raw)==sz
            t=time.monotonic();candidate,modes=pack(raw,segments)
            enc_ms=round((time.monotonic()-t)*1000,2)
            t=time.monotonic();assert unpack(candidate)==raw;dec_ms=round((time.monotonic()-t)*1000,2)
            old=len(zlib.compress(prev,6));new=len(zlib.compress(candidate,6))
            result[name]={'original_model_sha256':hashlib.sha256(raw).hexdigest(),'bpe2_deflate6':old,'bpe3_deflate6':new,'saved':old-new,'bpe2_stream_bytes':len(prev),'bpe3_stream_bytes':len(candidate),'modes':modes,'host_encode_ms':enc_ms,'host_decode_ms':dec_ms,'exact_restore':True}
            print(name,result[name],flush=True)
    dest.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))
