"""Read the pinned ORT teacher graph and initialise a compact classifier from its SVD.
Minimal FlatBuffers reader for the ORT v1.21 schema (read-only; no model editing).
Reference: Microsoft ONNX Runtime v1.21.0 onnxruntime/core/flatbuffers/schema/ort.fbs, MIT.
"""
from pathlib import Path
import hashlib, struct, json, sys
import numpy as np
EXPECTED='b217018928595b65219a0ec8ac6beb6590d0e85f0300ae763f2fac3043d090cc'
class Flat:
 def __init__(self,b):self.b=b;assert b[4:8]==b'ORTM'
 def u32(self,p):return struct.unpack_from('<I',self.b,p)[0]
 def field(self,p,i):
  v=p-struct.unpack_from('<i',self.b,p)[0];n=struct.unpack_from('<H',self.b,v)[0];o=4+2*i
  k=struct.unpack_from('<H',self.b,v+o)[0] if o+2<=n else 0
  return p+k if k else 0
 def ref(self,p,i):
  v=self.field(p,i);return v+self.u32(v) if v else 0
 def text(self,p,i):
  v=self.ref(p,i);return self.b[v+4:v+4+self.u32(v)].decode('utf-8') if v else ''
 def table_vector(self,p,i):
  v=self.ref(p,i)
  return [q+self.u32(q) for q in range(v+4,v+4+4*self.u32(v),4)] if v else []
 def strings(self,p,i):
  return [self.b[v+4:v+4+self.u32(v)].decode('utf-8') for v in self.table_vector(p,i)]
 def vector(self,p,i,dtype):
  v=self.ref(p,i);return np.frombuffer(self.b,dtype,count=self.u32(v),offset=v+4) if v else np.empty(0,dtype)
 def int32(self,p,i):
  v=self.field(p,i);return self.u32(v) if v else 0
def head(path):
 raw=Path(path).read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED
 f=Flat(raw);g=f.ref(f.ref(f.u32(0),1),7)
 tensors={}
 for p in f.table_vector(g,0):
  name=f.text(p,0);dims=tuple(int(i) for i in f.vector(p,2,'<i8'));typ=f.int32(p,3)
  if typ==1:
   b=f.vector(p,4,'u1');assert b.nbytes==4*np.prod(dims,dtype='int64')
   tensors[name]=b.view('<f4').reshape(dims)
 nodes=[{'name':f.text(p,0),'op':f.text(p,5),'inputs':f.strings(p,8),'outputs':f.strings(p,9)} for p in f.table_vector(g,2)]
 # inspect actual final graph rather than presume an initializer name
 out=f.strings(g,6);trace=[];prod={v:n for n in nodes for v in n['outputs']};v=out[0]
 while v in prod and len(trace)<10:
  n=prod[v];trace.append(n);v=n['inputs'][0]
 matrices=[(k,a) for k,a in tensors.items() if a.ndim==2 and 18710 in a.shape]
 report={'sha256':EXPECTED,'weight_shapes':{k:list(a.shape) for k,a in matrices},'final_graph':trace}
 assert len(matrices)==1,report
 k,a=matrices[0]
 assert any(k in n['inputs'] and n['op'] in ('MatMul','Gemm','FusedMatMul') for n in trace),report
 w=a.T.copy() if a.shape[1]==18710 else a.copy()
 bias=[(k,a) for k,a in tensors.items() if a.shape==(18710,) and any(k in n['inputs'] for n in trace)]
 assert len(bias)==1,(report,bias)
 report['bias']=bias[0][0]
 return w,bias[0][1].copy(),report
def factorize(w,b,rank):
 # Center across classes, since a shared offset has no effect on softmax.
 center=w-w.mean(0)
 cov=center.T@center
 vals,vec=np.linalg.eigh(cov);basis=vec[:,::-1][:,:rank].copy()
 e=center@basis
 recon=e@basis.T
 info={'rank':rank,'original_shape':list(w.shape),'svd_energy_retained':float((np.square(e).sum(dtype=np.float64))/(np.square(center).sum(dtype=np.float64))),'relative_error':float(np.linalg.norm(center-recon)/np.linalg.norm(center))}
 # Per-class 8-bit weight storage estimate, actual float dequantization.
 sc=np.maximum(np.abs(e).max(1,keepdims=True)/127,1e-10);q=np.clip(np.rint(e/sc),-127,127).astype(np.int8)
 info['estimated_q8_weight_bytes']=q.nbytes+sc.nbytes+b.nbytes
 return e,b.copy(),basis,info
if __name__=='__main__':
 w,b,report=head(sys.argv[1])
 report['ranks']=[factorize(w,b,r)[-1] for r in (16,24,32,48,64,80)]
 print(json.dumps(report,ensure_ascii=False,indent=2))
