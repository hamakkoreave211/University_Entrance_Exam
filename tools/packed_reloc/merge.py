"""Merge only exact audited native substitutions onto one original BPS6 APK."""
import argparse,json,pathlib,zipfile
from repack import main as repack,sha,offset
from check import check
def verified_source(base,other,allowed):
    with zipfile.ZipFile(base) as a,zipfile.ZipFile(other) as b,base.open('rb') as fa,other.open('rb') as fb:
        assert a.testzip() is None and b.testzip() is None
        assert len(a.namelist())==len(set(a.namelist()))==len(b.namelist())
        assert set(a.namelist())==set(b.namelist())
        assert {n for n in a.namelist() if a.read(n)!=b.read(n)}==set(allowed)
        for n in a.namelist():
            if n in allowed:continue
            x,y=a.getinfo(n),b.getinfo(n)
            assert x.compress_type==y.compress_type
            fa.seek(offset(fa,x));fb.seek(offset(fb,y))
            assert fa.read(x.compress_size)==fb.read(y.compress_size),n
def main(a):
    a.work.mkdir(parents=True,exist_ok=True)
    names=[f'lib/{a.abi}/{n}' for n in ['libopencv_java4.so','libc++_shared.so','libonnxruntime.so']]
    verified_source(a.base,a.cv,names[:2])
    if a.ort_apk is not None:verified_source(a.base,a.ort_apk,names[2:])
    changes=[];audit={}
    with zipfile.ZipFile(a.base) as b,zipfile.ZipFile(a.cv) as cv:
        for n in names:
            name=pathlib.Path(n).name
            original=a.work/('old-'+name);original.write_bytes(b.read(n))
            candidate=a.work/name
            if n in names[:2]:raw=cv.read(n)
            elif a.ort_apk:
                with zipfile.ZipFile(a.ort_apk) as ort:raw=ort.read(n)
            else:raw=a.ort_so.read_bytes()
            candidate.write_bytes(raw)
            r=check(original,candidate,a.readelf);assert r['pass'],r
            audit[n]=r;changes.append((n,str(candidate)))
    (a.work/'native-audit.json').write_text(json.dumps(audit,indent=2))
    repack(a.base,a.output,a.work/'combined-result.json',changes)
    assert a.output.stat().st_size<a.cv.stat().st_size
    if a.ort_apk:assert a.output.stat().st_size<a.ort_apk.stat().st_size
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('base','cv','output','work','readelf'):p.add_argument(n,type=pathlib.Path)
    p.add_argument('abi')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--ort-apk',type=pathlib.Path);g.add_argument('--ort-so',type=pathlib.Path)
    main(p.parse_args())
