"""Screen experimental variants, not a declaration of release accuracy."""
import json,sys
from pathlib import Path

base=Path(sys.argv[1]);out=Path(sys.argv[2])
sizes=json.loads((base/'candidates/storage-sizes.json').read_text())
sets={k:json.loads((base/k/'results.json').read_text()) for k in ('screen','holdout')}
result={'scope':'synthetic line recognition and threshold-mask screening; not an Android or real-answer acceptance test','variants':{}}
for name,row in sizes.items():
    if name=='original':continue
    checks={}
    for label,records in sets.items():
        r=records.get(name,{});b=records['original']
        if 'error' in r or not r:
            checks[label]={'pass':False,'error':r.get('error','result missing')};continue
        checks[label]={'baseline_same':r['baseline_same'],'samples':r['samples'],
                       'candidate_errors':r['errors'],'baseline_errors':b['errors'],
                       'regressions_count':r['regressions_count'],'det_iou_min':r['det_mask_iou_min'],
                       'components_equal':all(a==b for a,b in r['det_component_counts'])}
        c=checks[label]
        c['pass']=c['baseline_same']==c['samples'] and c['regressions_count']==0 and c['candidate_errors']<=c['baseline_errors'] and c['det_iou_min']>=0.995 and c['components_equal']
    result['variants'][name]={'compressed_model_bytes':row['compressed_model_bytes'],'checks':checks,
                              'screen_pass':all(v['pass'] for v in checks.values())}
out.write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,ensure_ascii=False,indent=2))
