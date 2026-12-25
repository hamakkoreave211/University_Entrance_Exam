"""Research-only, layer-sensitive FP32 mantissa rounding.
No training data, release APK or user information. Independent holdout mandatory.
"""
from pathlib import Path
import collections, copy, json, sys
import numpy as np
import onnx
from onnx import numpy_helper
from scipy.ndimage import label
import compare as bench
from hybrid_weights import eligible

def round_mantissa(a,keep):
    assert a.dtype==np.float32 and 0<keep<=23 and np.isfinite(a).all()
    if keep==23:return a.copy()
    drop=23-keep
    u=np.ascontiguousarray(a).view(np.uint32)
    mask=np.uint32((1<<drop)-1)
    # IEEE round-to-nearest, ties-to-even; keep sign and natural exponent.
    rounded=(u+np.uint32((1<<(drop-1))-1)+((u>>drop)&np.uint32(1)))&~mask
    out=rounded.view(np.float32)
    return np.where(np.isfinite(out),out,a).astype(np.float32)

def recognized(path):
    r=bench.session(path);out=[]
    for _,_,tensor in bench.sample:
        v=r.run(None,{'x':tensor})[0][0].argmax(axis=-1)
        pred=''.join(bench.labels[int(x)] for i,x in enumerate(v) if int(x)!=0 and (i==0 or x!=v[i-1]))
        out.append(bench.clean(pred))
    return out

def detected(path):
    d=bench.session(path);maps=[]
    for t in bench.pages:
        v=d.run(None,{'x':t})[0][0,0];assert np.isfinite(v).all()
        maps.append(v>.3)
    return maps

def assessment(kind,baseline,candidate):
    if kind=='rec':
        same=sum(x==y for x,y in zip(baseline,candidate))
        return {'pass':same==len(baseline)==len(candidate),'identical':same,'total':len(baseline)}
    overlaps=[];equal=True
    for x,y in zip(baseline,candidate):
        union=int((x|y).sum())
        overlaps.append(float((x&y).sum()/union) if union else 1.)
        equal=equal and int(label(x)[1])==int(label(y)[1])
    minimum=min(overlaps)
    return {'pass':len(baseline)==len(candidate) and equal and minimum>=.995,'iou_min':minimum,'components_equal':equal}

def build(model,records,plan,dst):
    out=copy.deepcopy(model)
    for t in out.graph.initializer:
        if t.name in plan:t.CopyFrom(numpy_helper.from_array(round_mantissa(records[t.name][0],plan[t.name]),t.name))
    onnx.checker.check_model(out);dst.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(out,str(dst))

def split_by_bytes(names,records):
    total=sum(records[n][0].nbytes for n in names);size=0
    for i,n in enumerate(names[:-1],1):
        size+=records[n][0].nbytes
        if size>=total/2:return names[:i],names[i:]
    return names[:-1],names[-1:]

def search(kind,source,dest,trial):
    model=onnx.load(str(source));records=eligible(model)
    check=recognized if kind=='rec' else detected
    baseline=check(source);plan={};history=[]
    for bits in (12,10,8,6,4):
        # Start with a whole-network proposal and split only failed groups.
        # Keep the previously accepted per-layer precision for rejected groups.
        names=sorted(records,key=lambda n:(-records[n][0].nbytes,n))
        todo=collections.deque([names]); attempts=0
        while todo and attempts<16:
            batch=todo.popleft()
            if not batch:continue
            attempts+=1;candidate={**plan,**{n:bits for n in batch}}
            build(model,records,candidate,trial)
            result=assessment(kind,baseline,check(trial))
            history.append({'bits':bits,'layers':len(batch),'weight_bytes':sum(records[n][0].nbytes for n in batch),**result})
            print(kind,bits,attempts,len(batch),result,flush=True)
            if result['pass']:plan=candidate
            elif len(batch)>1:todo.extend(split_by_bytes(batch,records))
    build(model,records,plan,dest)
    final=assessment(kind,baseline,check(dest));assert final['pass'],final
    histogram=collections.Counter()
    for n,v in records.items():histogram[str(plan.get(n,23))]+=v[0].nbytes
    return {'plan':plan,'histogram_original_bytes':dict(histogram),'history':history,'final':final}

def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    candidate=out/'candidates'/'mantissa'
    report={'scope':'synthetic calibration; acceptance requires independent holdout and Android','results':{}}
    for kind in ('det','rec'):
        report['results'][kind]=search(kind,root/kind/'inference.onnx',candidate/kind/'inference.onnx',out/f'{kind}-trial.onnx')
        (out/'mantissa-plan.json').write_text(json.dumps(report,indent=2))
        (out/f'{kind}-trial.onnx').unlink()
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
