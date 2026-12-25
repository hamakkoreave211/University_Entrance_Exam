"""Only the bridge asset and compiled code may differ from the slim baseline."""
import pathlib,zipfile,json,sys,hashlib
old,new,out=map(pathlib.Path,sys.argv[1:4])
with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as b:
    names=lambda z:{n for n in z.namelist() if n.startswith(('assets/','lib/')) and not n.startswith('assets/dexopt/')}
    x,y=names(a),names(b)
    diff=sorted((x^y)|{n for n in x&y if a.read(n)!=b.read(n)})
    assert a.read('assets/study-ocr.js')!=b.read('assets/study-ocr.js')
    assert diff==['assets/study-ocr.js'],diff
    assert b.testzip() is None
    report={'only_changed_asset_or_native':diff[0],'unchanged_assets_natives':len(x)-1,
       'baseline_bytes':old.stat().st_size,'candidate_bytes':new.stat().st_size,
       'apk_sha256':hashlib.sha256(new.read_bytes()).hexdigest(),'pass':True}
    out.write_text(json.dumps(report,indent=2));print(report)
