"""Verify unchanged ABI/link dependencies and actual APK JNI exports."""
import pathlib,subprocess,sys,json,re
from pathlib import Path
old,new,bin,out=map(Path,sys.argv[1:5])
def exports(p):
    s=subprocess.check_output([str(bin/'llvm-nm'),'-D','--defined-only',str(p)],text=True)
    return {l.split()[-1].split('@')[0] for l in s.splitlines() if l.split()}
def deps(p):
    s=subprocess.check_output([str(bin/'llvm-readelf'),'-d',str(p)],text=True)
    return set(re.findall(r'\(NEEDED\).*?\[(.*?)\]',s))
a,b=exports(old),exports(new)
r={'old_bytes':old.stat().st_size,'new_bytes':new.stat().st_size,'saved':old.stat().st_size-new.stat().st_size,'missing_exports':sorted(a-b),'unexpected_deps':sorted(deps(new)-deps(old))}
r['pass']=not r['missing_exports'] and not r['unexpected_deps'] and r['saved']>0
out.write_text(json.dumps(r,indent=2));print(r);assert r['pass']
