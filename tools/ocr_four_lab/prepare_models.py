"""Download only public pinned official models; pack FP32 ORT losslessly."""
import sys, pathlib, json, shutil, subprocess, hashlib, urllib.request, zipfile, re
import numpy as np
import onnxruntime as ort
import yaml
ROOT=pathlib.Path.cwd()
THIS=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(THIS),str(ROOT/'tools'),str(ROOT/'tools/deflate_native')]
from exact_sparse_pack import pack,restore
from measure_deflate import compress
# exact revisions and publicly published SHA256 pointers.
SOURCES={
 'det':('PP-OCRv6_tiny_det_onnx','529682ea7926e803ad2bf951365914ceddf68863','193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8'),
 'rec':('PP-OCRv6_tiny_rec_onnx','2612ab37152ae0a677521bae4e1e3d4fb4cf7c30','9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(url,p):
 p.parent.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen(url,timeout=120) as r,p.open('wb') as f:shutil.copyfileobj(r,f)
def main(out):
 assert ort.__version__=='1.21.1'
 raw=out/'source';raw.mkdir(parents=True,exist_ok=True);manifest={'sources':{},'models':{}}
 for kind,(name,rev,digest) in SOURCES.items():
  p=raw/f'{kind}.onnx';fetch(f'https://huggingface.co/PaddlePaddle/{name}/resolve/{rev}/inference.onnx',p)
  assert sha(p)==digest,kind
  manifest['sources'][kind]={'name':name,'revision':rev,'onnx_sha256':digest,'onnx_bytes':p.stat().st_size}
 name,rev,_=SOURCES['rec'];p=raw/'rec.yml'
 fetch(f'https://huggingface.co/PaddlePaddle/{name}/resolve/{rev}/inference.yml',p)
 cfg=yaml.safe_load(p.read_text());assert cfg['Global']['model_name']=='PP-OCRv6_tiny_rec'
 rec_resize=next(x['RecResizeImg']['image_shape'] for x in cfg['PreProcess']['transform_ops'] if 'RecResizeImg' in x)
 assert rec_resize==[3,48,320],rec_resize
 labels=cfg['PostProcess']['character_dict'];assert isinstance(labels,list) and len(labels)>100 and all(isinstance(s,str) for s in labels)
 manifest['rec_config_sha256']=sha(p);manifest['rec_dict_count']=len(labels)
 import ast
 tree=ast.parse((THIS/'fixtures.py').read_text());DATA=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DATA' for t in n.targets))
 chars=sorted(set(''.join(t for group in DATA.values() for rows in group for t in rows))-{' '})
 manifest['fixture_character_absent_from_tiny_dict']=[c for c in chars if c not in labels]
 print('Tiny dictionary count:',len(labels),'fixture chars not represented:',manifest['fixture_character_absent_from_tiny_dict'],flush=True)
 for arch in ('arm','amd64'):
  dest=out/arch
  subprocess.run([sys.executable,'-m','onnxruntime.tools.convert_onnx_models_to_ort',str(raw),'--output_dir',str(dest),'--optimization_style','Fixed','--enable_type_reduction','--target_platform',arch],check=True)
  manifest['models'][arch]={}
  for kind in ('det','rec'):
   model=dest/f'{kind}.ort';b=model.read_bytes();assert b[4:8]==b'ORTM'
   packed,modes,_=pack(model);assert restore(packed)==b
   f=dest/f'{kind}.ort.bpe';f.write_bytes(packed)
   manifest['models'][arch][kind]={'ort_sha256':sha(model),'packed_sha256':sha(f),'pack_type':packed[:4].decode(),'compressed_model_bytes':len(compress(packed,12)),'ort_bytes':len(b),'modes':modes}
  # Validate the tiny ONNX I/O and CTC dictionary (host sessions, no shape assumptions).
  if arch=='amd64':
   for kind in ('det','rec'):
    s=ort.InferenceSession(str(raw/f'{kind}.onnx'),providers=['CPUExecutionProvider'])
    x=np.zeros((1,3,48,320) if kind=='rec' else (1,3,320,320),np.float32)
    v=s.run(None,{s.get_inputs()[0].name:x})[0];assert np.isfinite(v).all()
    if kind=='rec':assert v.ndim==3 and v.shape[-1]==len(labels)+2,(v.shape,len(labels))
    else:assert v.shape==(1,1,320,320),v.shape
    manifest['models'][arch][kind]['onnx_smoke_shape']=list(v.shape)
  shutil.copyfile(raw/'rec.yml',dest/'rec.yml')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
