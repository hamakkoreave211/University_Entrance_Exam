"""Reject any regression in frozen-plan FP32 and x86 ORT screening."""
import json,sys
from pathlib import Path
reports={}
for name in sys.argv[2:]:
    r=json.loads(Path(name).read_text())
    ref=r['original']; a=r['adaptive']
    checks={
        'samples':a['samples'],'identical':a['baseline_same'],
        'no_regressions':a['regressions_count']==0 and a['errors']<=ref['errors'],
        'minimum_detection_iou':a['det_mask_iou_min'],
        'components_equal':all(x==y for x,y in a['det_component_counts'])
    }
    checks['pass']=checks['samples']==checks['identical'] and checks['no_regressions'] and checks['minimum_detection_iou']>=.995 and checks['components_equal']
    reports[name]=checks
Path(sys.argv[1]).write_text(json.dumps(reports,indent=2))
assert all(x['pass'] for x in reports.values()),reports
print(reports)
