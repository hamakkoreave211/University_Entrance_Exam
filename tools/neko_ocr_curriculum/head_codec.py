"""Read-only full-rank class-head bit packing and verified reversible integer coding."""
import numpy as np
import zlib,struct
def pack(q,bits):
 u=(q.astype(np.int16)+(2**(bits-1)-1)).astype(np.uint8).ravel()
 if bits==4:
  if len(u)%2:u=np.pad(u,(0,1))
  return (u[::2]|(u[1::2]<<4)).tobytes()
 if bits==8:return u.tobytes()
 return np.packbits(((u[:,None]>>np.arange(bits,dtype='uint8'))&1).flatten(),bitorder='little').tobytes()
def unpack(raw,bits,n):
 u=np.frombuffer(raw,'u1')
 if bits==4:
  v=np.empty(len(u)*2,'u1');v[::2]=u&15;v[1::2]=u>>4
 elif bits==8:v=u
 else:v=(np.unpackbits(u,bitorder='little')[:n*bits].reshape(-1,bits)*(1<<np.arange(bits,dtype='uint16'))).sum(1).astype('u1')
 return (v[:n].astype('i2')-(2**(bits-1)-1)).astype('i1')
def quant(w,b,bits,group):
 a=w.reshape(len(w),-1,group);mx=2**(bits-1)-1
 sc=np.maximum(np.max(np.abs(a),axis=-1,keepdims=True)/mx,1e-8).astype('<f2')
 q=np.clip(np.rint(a/sc.astype('f4')),-mx,mx).astype('i1')
 raw=pack(q,bits);assert np.array_equal(unpack(raw,bits,q.size).reshape(q.shape),q)
 rebuilt=(q.astype('f4')*sc.astype('f4')).reshape(w.shape)
 raw=struct.pack('<4sIIII',b'NKH1',len(w),w.shape[1],bits,group)+sc.tobytes()+b.astype('<f4').tobytes()+raw
 payload=zlib.compress(raw,9);assert zlib.decompress(payload)==raw
 return rebuilt,payload
