"""Rebuild screened weight plan with a float32 graph and preserve exact rounding.
No real learner data, no signing. Original source hashes remain pinned.
"""
from pathlib import Path
import json, shutil, subprocess, sys
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime_lab import SOURCES, fetch, checked, sha
from hybrid_weights import eligible

def main(out):
    assert ort.__version__=='1.21.1'
    original=out/'original'; candidate=out/'fp32-candidates'/'adaptive'
    plan=json.loads(Path(__file__).with_name('precision-plan.json').read_text())
    meta={}
    for kind,name,revision,file,digest in SOURCES:
        p=original/kind/file
        fetch(f'https://huggingface.co/PaddlePaddle/{name}/resolve/{revision}/{file}',p)
        checked(p,digest)
    for kind in ('det','rec'):
        source=original/kind/'inference.onnx'
        model=onnx.load(str(source))
        records=eligible(model); selected=plan[kind]
        assert set(selected)<=set(records)
        replacements={}
        for name,precision in selected.items():
            a,axis,(q,s,shape,error,block)=records[name]
            if precision=='fp16':
                rebuilt=a.astype(np.float16).astype(np.float32)
            elif precision=='int8':
                rebuilt=np.moveaxis((q.astype(np.float32)*s).reshape(shape),0,axis)
            else:raise ValueError(precision)
            assert rebuilt.shape==a.shape and np.isfinite(rebuilt).all()
            replacements[name]=numpy_helper.from_array(np.ascontiguousarray(rebuilt),name)
        for t in model.graph.initializer:
            if t.name in replacements:t.CopyFrom(replacements[t.name])
        onnx.checker.check_model(model)
        target=candidate/kind/'inference.onnx'; target.parent.mkdir(parents=True,exist_ok=True)
        onnx.save(model,str(target))
        meta[kind]={'onnx_sha256':sha(target.read_bytes()),'plan':{'fp16':sum(p=='fp16' for p in selected.values()),'int8':sum(p=='int8' for p in selected.values())}}
    for arch in ('arm','amd64'):
        d=out/'ort-candidates'/arch/'adaptive'
        subprocess.run([sys.executable,'-m','onnxruntime.tools.convert_onnx_models_to_ort',str(candidate),'--output_dir',str(d),'--optimization_style','Fixed','--enable_type_reduction','--target_platform',arch],check=True)
        m={'original':{f'{k}/{file}':h for k,_,_,file,h in SOURCES},
           'adaptation':{'source':'screening run 51721843694, frozen precision plan','plan_sha256':sha(Path(__file__).with_name('precision-plan.json').read_bytes()),'weights':meta,'lossless':False},'converted':{},'ort_version':ort.__version__,'target_platform':arch}
        for k in ('det','rec'):
            p=d/k/'inference.ort'; assert p.read_bytes()[4:8]==b'ORTM'
            m['converted'][f'{k}/inference.ort']=sha(p.read_bytes())
        m['converted']['rec/inference.yml']=SOURCES[2][-1]
        shutil.copyfile(original/'rec/inference.yml',d/'rec/inference.yml')
        (d/'manifest.json').write_text(json.dumps(m,indent=2))
    (out/'adaptation.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
