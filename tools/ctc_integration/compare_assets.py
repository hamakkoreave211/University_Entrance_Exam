"""Only a single CTC JNI helper may be added to the assets/native payload."""
import pathlib,zipfile,json,sys,hashlib
old,new,out=map(pathlib.Path,sys.argv[1:4])
with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as b:
    names=lambda z:{n for n in z.namelist() if n.startswith(('assets/','lib/')) and not n.startswith('assets/dexopt/')}
    x,y=names(a),names(b)
    diff=sorted((x^y)|{n for n in x&y if a.read(n)!=b.read(n)})
    abi={n.split('/')[1] for n in x if n.startswith('lib/')};assert len(abi)==1;abi=abi.pop()
    expected=[f'lib/{abi}/libneko_ctc.so']
    assert diff==expected,diff
    assert y-x==set(expected) and not x-y
    assert b.getinfo(expected[0]).compress_type==0
    assert b.testzip() is None
    report={'only_added_native':diff[0],'unchanged_assets_natives':len(x),'helper_bytes':b.getinfo(diff[0]).file_size,
       'baseline_bytes':old.stat().st_size,'candidate_bytes':new.stat().st_size,
       'apk_sha256':hashlib.sha256(new.read_bytes()).hexdigest(),'pass':True}
    report['added_bytes']=report['candidate_bytes']-report['baseline_bytes']
    assert report['added_bytes']<=32768,report
    out.write_text(json.dumps(report,indent=2));print(report)
