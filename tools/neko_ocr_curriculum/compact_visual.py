"""Compact reversible visual tensors and complete recognition dictionary.
NKV2: one zlib stream, no ZIP/NPY per-tensor headers, bounded metadata."""
import io,json,zipfile,struct,zlib,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];HDR=struct.Struct('<4sII');MAX_RAW=2_000_000
DTYPES={1:np.dtype('i1'),2:np.dtype('<f4'),3:np.dtype('<i8')}
def encode(source):
 with zipfile.ZipFile(source) as z:
  assert z.testzip() is None
  arrays={n[:-4]:np.load(io.BytesIO(z.read(n)),allow_pickle=False) for n in z.namelist() if n.endswith('.npy')}
  labels=json.loads(z.read('labels.json'));manifest=json.loads(z.read('manifest.json'))
  assert len(labels)==18710
  actual={name.rsplit('.',1)[0] for name in arrays if name not in ('mean','std')}
  assert actual==set(manifest['visual_weights'])
 return encode_arrays(arrays,labels,b'NKV2'),arrays,labels
def encode_arrays(arrays,labels,magic):
 body=bytearray(struct.pack('<II',len(arrays),len(labels)))
 for name,a in sorted(arrays.items()):
  k=name.encode('ascii');a=np.ascontiguousarray(a) if a.ndim else a
  code=next(c for c,d in DTYPES.items() if a.dtype==d)
  assert len(k)<=255 and a.ndim<=4
  body+=struct.pack('<BBBB',len(k),code,a.ndim,0)+k+struct.pack('<'+'I'*a.ndim,*a.shape)+a.tobytes()
 for text in labels:
  b=text.encode('utf8');assert len(b)<=65535;body+=struct.pack('<H',len(b))+b
 payload=zlib.compress(body,9);out=HDR.pack(magic,len(body),len(payload))+payload
 dec,l=decode(out)
 assert l==labels and dec.keys()==arrays.keys()
 for k,v in arrays.items(): assert dec[k].shape==v.shape and dec[k].dtype==v.dtype and dec[k].tobytes()==v.tobytes(),k
 return out
def decode(blob):
 assert len(blob)>=HDR.size;magic,n,z=HDR.unpack_from(blob);assert magic in (b'NKV2',b'NKD2') and 0<n<=MAX_RAW and z==len(blob)-HDR.size
 dz=zlib.decompressobj();raw=dz.decompress(blob[HDR.size:],n+1);assert len(raw)==n and dz.eof and not dz.unconsumed_tail and not dz.unused_data
 pos=0
 def read(k):
  nonlocal pos
  assert 0<=k<=len(raw)-pos
  b=raw[pos:pos+k];pos+=k;return b
 m,l=struct.unpack('<II',read(8));assert 0<m<256 and l==(18710 if magic==b'NKV2' else 0);arrays={}
 for _ in range(m):
  ln,dt,nd,pad=struct.unpack('<BBBB',read(4));assert ln>0 and dt in DTYPES and nd<=4 and pad==0
  k=read(ln).decode('ascii');assert k not in arrays
  sh=struct.unpack('<'+'I'*nd,read(nd*4));total=__import__('math').prod(sh);assert 0<total<=MAX_RAW
  a=np.frombuffer(read(total*DTYPES[dt].itemsize),DTYPES[dt]).reshape(sh);arrays[k]=a
 labels=[]
 for _ in range(l):labels.append(read(struct.unpack('<H',read(2))[0]).decode('utf8'))
 assert pos==len(raw)
 return arrays,labels
def main():
 source=R/'ci-v3-refined/v3-refined-recognition-weights.zip';out=R/'local-results/v3-visual-lossless.nkv2'
 v,a,l=encode(source);out.write_bytes(v)
 with zipfile.ZipFile(source) as z:old_head=z.read('head.nkh')
 new_head=R/'local-results/v3-head-lossless.nkh2';new_size=len(v)+new_head.stat().st_size
 report={'scope':'lossless full V3.1 recognition assets, raw array/dictionary byte equality, no APK','source_zip_bytes':source.stat().st_size,'source_head_bytes':len(old_head),'source_remaining_zip_bytes':source.stat().st_size-len(old_head),'compact_visual_bytes':len(v),'compact_head_bytes':new_head.stat().st_size,'compact_total_bytes':new_size,'total_saved_bytes':source.stat().st_size-new_size,'tensor_count':len(a),'labels':len(l),'sha256':hashlib.sha256(v).hexdigest(),'all_arrays_and_labels_exact':True}
 (R/'local-results/v3-compact-assets.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
