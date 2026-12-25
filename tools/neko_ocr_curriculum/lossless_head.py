"""Lossless full-vocabulary Q5 bitplane format. Identical quantized model,
seven separately compressed streams, fixed dimensions and bounded decoding."""
from pathlib import Path
import sys,struct,zlib,zipfile,hashlib,json,itertools
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'v3'))
from head_codec import unpack,pack
N,D=18710,120;PLANE=(N*D+7)//8;HEADER=struct.Struct('<4sII7I')
def compress_best(raw):
 candidates=[]
 for mem in (8,9):
  for strategy in (zlib.Z_DEFAULT_STRATEGY,zlib.Z_FILTERED,zlib.Z_RLE,zlib.Z_HUFFMAN_ONLY):
   c=zlib.compressobj(9,zlib.DEFLATED,15,mem,strategy);v=c.compress(raw)+c.flush();candidates.append((len(v),mem,strategy,v))
 return min(candidates,key=lambda z:z[:3])
def old_read(blob):
 raw=zlib.decompress(blob);magic,n,d,bits,g=struct.unpack_from('<4sIIII',raw)
 assert (magic,n,d,bits,g)==(b'NKH1',N,D,5,D)
 assert len(raw)==20+N*6+PLANE*5
 sc=raw[20:20+2*N];b=raw[20+2*N:20+6*N];q=unpack(raw[20+6*N:],5,N*D).reshape(N,D)
 assert np.all(np.abs(q)<=15)
 return sc,b,q
def encode(blob):
 sc,b,q=old_read(blob);u=np.where(q<0,-2*q-1,2*q).astype('u1').ravel()
 streams=[np.frombuffer(sc,'u1').reshape(N,2).T.tobytes(),np.frombuffer(b,'u1').reshape(N,4).T.tobytes()]+[np.packbits((u>>i)&1,bitorder='little').tobytes() for i in range(5)]
 stats=[compress_best(x) for x in streams]
 payload=HEADER.pack(b'NKH2',N,D,*(t[0] for t in stats))+b''.join(t[3] for t in stats)
 s,b0,q0=decode(payload);assert s==sc and b0==b and np.array_equal(q0,q)
 return payload,[{'bytes':i,'memory_level':m,'strategy':st} for i,m,st,_ in stats]
def decode(data):
 assert len(data)>=HEADER.size;m,n,d,*lengths=HEADER.unpack_from(data)
 assert (m,n,d)==(b'NKH2',N,D) and all(0<k<=2_000_000 for k in lengths) and sum(lengths)+HEADER.size==len(data)
 parts=[];off=HEADER.size
 for length,expected in zip(lengths,[2*N,4*N]+[PLANE]*5):
  de=zlib.decompressobj();a=de.decompress(data[off:off+length],expected+1)
  assert len(a)==expected and de.eof and not de.unconsumed_tail and not de.unused_data
  parts.append(a);off+=length
 sc=np.frombuffer(parts[0],'u1').reshape(2,N).T.tobytes();b=np.frombuffer(parts[1],'u1').reshape(4,N).T.tobytes()
 u=np.zeros(N*D,'u1')
 for i,p in enumerate(parts[2:]):u|=np.unpackbits(np.frombuffer(p,'u1'),bitorder='little')[:N*D]<<i
 assert (u<=30).all()
 q=np.where(u&1,-((u.astype('i2')+1)//2),u//2).astype('i1').reshape(N,D)
 return sc,b,q
def main():
 src=R/'ci-v3-refined/v3-refined-recognition-weights.zip';out=R/'local-results/v3-head-lossless.nkh2'
 with zipfile.ZipFile(src) as z:old=z.read('head.nkh')
 new,stats=encode(old);out.write_bytes(new);sc,b,q=decode(new);raw=zlib.decompress(old)
 assert raw==struct.pack('<4sIIII',b'NKH1',N,D,5,D)+sc+b+pack(q,5)
 saved=len(old)-len(new)
 report={'scope':'lossless encoding of actual trained V3.1 Q5 classifier, unchanged every integer weight and all bias/scale bits; not APK','old_bytes':len(old),'new_bytes':len(new),'saved_bytes':saved,'sha256':hashlib.sha256(new).hexdigest(),'weight_count':q.size,'scales':N,'biases':N,'raw_original_reconstruction_identical':True,'streams':stats}
 (R/'local-results/v3-lossless-head.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
