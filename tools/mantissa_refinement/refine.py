"""Repair a frozen mantissa plan using previous screening + previous stress
corpora ONLY. Fresh holdout is never read by this calibration.
"""
from pathlib import Path
import copy,importlib.util,json,sys
import numpy as np
import onnx
from onnx import numpy_helper
from hybrid_weights import eligible
from scipy.ndimage import label

def round_mantissa(a,keep):
    if keep==23:return a.copy()
    drop=23-keep;u=np.ascontiguousarray(a).view(np.uint32);mask=np.uint32((1<<drop)-1)
    rounded=(u+np.uint32((1<<(drop-1))-1)+((u>>drop)&np.uint32(1)))&~mask
    out=rounded.view(np.float32)
    return np.where(np.isfinite(out),out,a).astype(np.float32)
def write(model,records,plan,p):
    m=copy.deepcopy(model)
    for t in m.graph.initializer:
        if t.name in plan:
            t.CopyFrom(numpy_helper.from_array(round_mantissa(records[t.name][0],plan[t.name]),t.name))
    onnx.checker.check_model(m);p.parent.mkdir(parents=True,exist_ok=True);onnx.save(m,str(p))

def load_bench(original,out,name,flags):
    old=sys.argv
    assert '--fresh' not in flags
    try:
        sys.argv=['compare.py',str(original),str(out/'candidates'),str(out/'calibration-data'),*flags]
        spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('compare.py'))
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    finally:sys.argv=old

def rec_outputs(path,items,benches):
    session=benches[0].session(path);out=[]
    for corpus,i in items:
        b=benches[corpus];t=b.sample[i][2]
        v=session.run(None,{'x':t})[0][0].argmax(axis=-1)
        out.append(''.join(b.labels[int(x)] for j,x in enumerate(v) if int(x)!=0 and (j==0 or x!=v[j-1])))
    return out

def main(root,out):
    out.mkdir(parents=True,exist_ok=True);original=root
    benches=[load_bench(original,out,'calibration_regular',['--extended','--strict-whitespace']),
             load_bench(original,out,'calibration_stress',['--extended','--stress','--strict-whitespace'])]
    items=[(c,i) for c,b in enumerate(benches) for i in range(len(b.sample))]
    initial=json.loads(Path(__file__).with_name('precision-plan.json').read_text())
    candidate=out/'candidates'/'adaptive';trial=out/'trial-rec.onnx'
    rec=onnx.load(str(root/'rec/inference.onnx'));records=eligible(rec);plan=initial['rec']
    baseline=rec_outputs(root/'rec/inference.onnx',items,benches)
    write(rec,records,plan,trial)
    now=rec_outputs(trial,items,benches)
    failing=[i for i,(a,b) in enumerate(zip(baseline,now)) if a!=b]
    report={'scope':'regular + previous stress calibration; fresh holdout not used','samples':len(items),'initial_differences':len(failing),'attempts':[]}
    print('Initial differences',len(failing),flush=True)
    selected=None
    # First check the smallest single-layer precision increases; fast failing
    # line screening is followed by exact full-calibration validation.
    choices=[]
    for n,bits in plan.items():
        for high in sorted({min(23,bits+2),min(23,bits+4),23}-{bits}):
            choices.append((records[n][0].nbytes*(high-bits),n,high))
    for cost,n,high in sorted(choices)[:120] if failing else []:
        proposal={**plan,n:high};write(rec,records,proposal,trial)
        quick=rec_outputs(trial,[items[i] for i in failing],benches)
        fast=all(x==baseline[i] for x,i in zip(quick,failing))
        full=False
        if fast:full=rec_outputs(trial,items,benches)==baseline
        report['attempts'].append({'layer':n,'bits':high,'cost_proxy':cost,'failing_rows_fixed':fast,'full_calibration_pass':full})
        print('Try',n,high,fast,full,flush=True)
        if full:selected=proposal;break
    if not failing:selected=plan
    if selected is None:
        # A deterministic bounded restoration fallback. Start with all exact
        # then binary search a prefix of the least costly restores.
        names=sorted(plan,key=lambda n:(records[n][0].nbytes*(23-plan[n]),n))
        lo=0;hi=len(names)
        while lo<hi:
            mid=(lo+hi)//2;proposal={**plan,**{n:23 for n in names[:mid]}}
            write(rec,records,proposal,trial);ok=rec_outputs(trial,items,benches)==baseline
            report['attempts'].append({'restored_prefix':mid,'full_calibration_pass':ok})
            if ok:hi=mid
            else:lo=mid+1
        selected={**plan,**{n:23 for n in names[:lo]}}
    write(rec,records,selected,candidate/'rec/inference.onnx')
    assert rec_outputs(candidate/'rec/inference.onnx',items,benches)==baseline
    # Detector already passed previous screen and stress; keep its frozen plan.
    det=onnx.load(str(root/'det/inference.onnx'));write(det,eligible(det),initial['det'],candidate/'det/inference.onnx')
    report['plan']={'det':initial['det'],'rec':selected}
    report['changes']={n:{'old':plan[n],'new':selected[n]} for n in plan if plan[n]!=selected[n]}
    report['final_differences']=0
    (out/'refinement.json').write_text(json.dumps(report,indent=2));print('Final changes',report['changes'],flush=True)
    trial.unlink(missing_ok=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
