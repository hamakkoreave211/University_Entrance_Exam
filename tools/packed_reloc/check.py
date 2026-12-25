"""Check compatible ELF ABI and Android API28 private RELR tags, before testing."""
import argparse, json, pathlib, re, struct, subprocess, sys
from build_cpp import symtable, needed, sha
def facts(path):
    b=path.read_bytes()
    assert b[:4]==b'\x7fELF' and b[5]==1
    wide=b[4]==2
    eh=struct.Struct('<16sHHIQQQIHHHHHH' if wide else '<16sHHIIIIIHHHHHH').unpack_from(b)
    ph=struct.Struct('<IIQQQQQQ' if wide else '<IIIIIIII')
    tags={};segments=[]
    for n in range(eh[10]):
        p=ph.unpack_from(b,eh[5]+n*eh[9])
        if wide: typ,flags,off,va,pa,filesz,memsz,align=p
        else: typ,off,va,pa,filesz,memsz,flags,align=p
        if typ==1:
            assert align>=4096 and off%align==va%align
            segments.append([flags,align])
        if typ==2:
            d=struct.Struct('<QQ' if wide else '<II')
            for at in range(off,off+filesz,d.size):
                tag,val=d.unpack_from(b,at)
                if tag==0:break
                tags[tag]=val
    assert segments
    return {'machine':eh[2],'class':b[4],'type':eh[1],'flags':eh[7],'android_relr':hex(0x6fffe000) if 0x6fffe000 in tags else None,
       'android_relr_size':tags.get(0x6fffe001,0),'android_relr_ent':tags.get(0x6fffe003,0),
       'standard_relr':36 in tags,'load_segments':segments}
def check(old,new,readelf):
    a,b=facts(old),facts(new)
    assert all(a[k]==b[k] for k in ('machine','class','type','flags'))
    assert min(p[1] for p in b['load_segments'])>=min(p[1] for p in a['load_segments'])
    assert b['android_relr'] and b['android_relr_size']>0 and not b['standard_relr'], b
    assert b['android_relr_ent']==(8 if b['class']==2 else 4),b
    def surface(p):
        d=symtable(readelf,p)
        return {k:(v['raw'],v['type'],v['bind'],v['vis'],v['size'] if v['type'] in ('OBJECT','TLS') else None)
                for k,v in d.items() if v['index']!='UND' and v['bind'] in ('GLOBAL','WEAK','UNIQUE') and v['vis'] in ('DEFAULT','PROTECTED')}
    x,y=surface(old),surface(new)
    missing=sorted(x.keys()-y.keys()); extra=sorted(y.keys()-x.keys())
    incompatible=sorted(k for k in x.keys()&y.keys() if x[k]!=y[k])
    dep0,dep1=needed(readelf,old),needed(readelf,new)
    rr={'old':a,'new':b,'missing':missing,'extra':extra,'changed_abi':incompatible,'deps_removed':sorted(dep0-dep1),'deps_added':sorted(dep1-dep0),'baseline_bytes':old.stat().st_size,'candidate_bytes':new.stat().st_size,'saved_bytes':old.stat().st_size-new.stat().st_size,'sha256':sha(new)}
    rr['pass']=not (missing or extra or incompatible or dep0!=dep1) and rr['saved_bytes']>0
    return rr
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('old',type=pathlib.Path);p.add_argument('new',type=pathlib.Path);p.add_argument('readelf',type=pathlib.Path);p.add_argument('report',type=pathlib.Path);a=p.parse_args()
    r=check(a.old,a.new,a.readelf);a.report.write_text(json.dumps(r,indent=2));print(r);assert r['pass']
