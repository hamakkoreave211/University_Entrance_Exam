"""Data-driven group sensitivity search. Original models stay read-only.

Uses 414-line synthetic calibration, then a separate held-out comparison.
Any proposed group causing a regression is split or discarded; no release APK.
"""
import sys, json, pathlib, time, collections
import numpy as np
from scipy.ndimage import label
import onnx
import compare as bench
from hybrid_weights import eligible,convert,archive_size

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
        v=d.run(None,{'x':t})[0][0,0]
        assert np.isfinite(v).all()
        maps.append(v>.3)
    return maps

def assessment(kind,baseline,candidate):
    if kind=='rec':
        same=sum(x==y for x,y in zip(baseline,candidate))
        return {'pass':same==len(baseline)==len(candidate),'identical':same,'total':len(baseline)}
    iou=[];eq=True
    for x,y in zip(baseline,candidate):
        union=int((x|y).sum());iou.append(float((x&y).sum()/union) if union else 1.)
        eq=eq and int(label(x)[1])==int(label(y)[1])
    minimum=min(iou)
    return {'pass':len(baseline)==len(candidate) and eq and minimum>=.995,'iou_min':minimum,'components_equal':eq}

def divide(names,records):
    total=sum(records[n][0].nbytes for n in names);size=0
    for i,n in enumerate(names[:-1],1):
        size+=records[n][0].nbytes
        if size>=total/2:return names[:i],names[i:]
    return names[:-1],names[-1:]

def search(kind,src,dst,trial_dir,budget=24):
    model=onnx.load(str(src));records=eligible(model)
    check=recognized if kind=='rec' else detected
    baseline=check(src);plan={};trials=[]
    for precision in ('fp16','int8'):
        # Try all layers first, then bisect failed groups by weight bytes.
        names=sorted(records,key=lambda n:(records[n][2][3],-records[n][0].nbytes,n))
        todo=collections.deque([names]);attempts=0
        while todo and attempts<budget:
            batch=todo.popleft()
            if not batch:continue
            attempts+=1
            candidate={**plan,**{n:precision for n in batch}}
            temp=trial_dir/f'{kind}-trial.onnx'
            try:
                convert(src,temp,0,candidate,(model,records))
                outcome=assessment(kind,baseline,check(temp))
            except Exception as e:outcome={'pass':False,'error':str(e)[:240]}
            trials.append({'precision':precision,'attempt':attempts,'layers':len(batch),
                           'weight_bytes':sum(records[n][0].nbytes for n in batch),**outcome})
            print(kind,precision,attempts,len(batch),outcome,flush=True)
            if outcome['pass']:plan=candidate
            elif len(batch)>1:
                first,second=divide(batch,records)
                # Larger groups first to get more useful reduction in bounded time.
                todo.extend([first,second])
        print(kind,precision,'accepted',sum(v==precision for v in plan.values()),flush=True)
    converted=convert(src,dst,0,plan,(model,records))
    final=assessment(kind,baseline,check(dst));assert final['pass'],final
    return {'plan':plan,'trials':trials,'final':final,'onnx_bytes':dst.stat().st_size,
            'storage_counts':converted['storage_counts']}

def main():
    root=pathlib.Path(sys.argv[1]);candidates=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3])
    candidates.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    scratch=out/'trials';scratch.mkdir(exist_ok=True)
    summary={'scope':'synthetic calibration only; heldout and Android still required','results':{}}
    for kind in ('det','rec'):
        summary['results'][kind]=search(kind,root/kind/'inference.onnx',candidates/'adaptive'/kind/'inference.onnx',scratch)
        (out/'calibration.json').write_text(json.dumps(summary,indent=2))
    size=archive_size(candidates/'adaptive',root/'rec/inference.yml')
    sizes={'original':{'compressed_model_bytes':archive_size(root,root/'rec/inference.yml')},
           'adaptive':{'compressed_model_bytes':size}}
    (candidates/'storage-sizes.json').write_text(json.dumps(sizes,indent=2))
    print('Adaptive candidate compressed model bytes:',size,flush=True)
if __name__=='__main__':main()
