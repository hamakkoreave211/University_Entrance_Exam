"""Require total size reduction versus previous slim APK with exact non-native payloads."""
from pathlib import Path
import zipfile,json,hashlib,sys
base,new,abi,out=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4])
with zipfile.ZipFile(base) as a,zipfile.ZipFile(new) as b:
    x=set(a.namelist());y=set(b.namelist());assert x==y
    diff=sorted(n for n in x if a.read(n)!=b.read(n))
    permitted={f'lib/{abi}/libopencv_java4.so',f'lib/{abi}/libc++_shared.so'}
    assert f'lib/{abi}/libopencv_java4.so' in diff and set(diff)<=permitted,diff
    assert b.testzip() is None
    report={'baseline_bytes':base.stat().st_size,'candidate_bytes':new.stat().st_size,
     'saved_bytes':base.stat().st_size-new.stat().st_size,'changed_payloads':diff,
     'all_other_payloads_identical':True,'sha256':hashlib.sha256(new.read_bytes()).hexdigest()}
    report['pass']=report['saved_bytes']>0
    out.write_text(json.dumps(report,indent=2));print(report);assert report['pass']
