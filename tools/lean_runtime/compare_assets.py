import pathlib,zipfile,json,sys,hashlib,re
old,new,out=map(pathlib.Path,sys.argv[1:4])
with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as b:
 assert a.testzip() is None and b.testzip() is None
 entry=lambda n: bool(re.fullmatch(r"classes(?:[0-9]+)?\.dex",n))
 x=set(a.namelist());y=set(b.namelist())
 changed=sorted((x^y)|{n for n in x&y if a.read(n)!=b.read(n)})
 allowed_metadata={"META-INF/version-control-info.textproto","assets/dexopt/baseline.prof","assets/dexopt/baseline.profm"}
 assert all(entry(n) or n in allowed_metadata for n in changed),changed
 assert changed and any(entry(n) for n in y)
 olddex=sum(a.getinfo(n).file_size for n in x if entry(n))
 newdex=sum(b.getinfo(n).file_size for n in y if entry(n))
 r={"only_changed_payloads":changed,"all_non_dex_non_generated_metadata_identical":True,"baseline_bytes":old.stat().st_size,"candidate_bytes":new.stat().st_size,"baseline_dex":olddex,"candidate_dex":newdex,"sha256":hashlib.sha256(new.read_bytes()).hexdigest()}
 r["size_gate"]=new.stat().st_size<=old.stat().st_size
 out.write_text(json.dumps(r,indent=2));print(r)
 assert r["size_gate"],r
