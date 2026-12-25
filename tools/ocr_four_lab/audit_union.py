"""ABI and JNI compatibility required even if union core is larger than baseline."""
import pathlib,sys,json,zipfile
sys.path.insert(0,str(pathlib.Path.cwd()/'tools/packed_reloc'))
from check import check
base,core,readelf,out=map(pathlib.Path,sys.argv[1:5]);abi=sys.argv[5]
old=out.with_suffix('.baseline.so')
with zipfile.ZipFile(base) as z:old.write_bytes(z.read(f'lib/{abi}/libonnxruntime.so'))
r=check(old,core,readelf);r['pass']=not(r['missing'] or r['extra'] or r['changed_abi'] or r['deps_removed'] or r['deps_added'])
out.write_text(json.dumps(r,indent=2));old.unlink();assert r['pass'],r
