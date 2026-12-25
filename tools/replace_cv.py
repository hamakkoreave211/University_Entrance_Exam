"""Replace only OpenCV native file in already configured candidate AAR."""
from pathlib import Path
import sys,zipfile
from runtime_lab import ROOT,rewzip
abi=sys.argv[1];data=Path(sys.argv[2]).read_bytes()
p=ROOT/'app/libs/cv-reduced.aar';q=p.with_name('cv-minimal-temp.aar')
key=f'jni/{abi}/libopencv_java4.so'
assert data[:4]==b'\x7fELF'
with zipfile.ZipFile(p) as z: assert len(data)<len(z.read(key))
rewzip(p,q,{key:data},lambda n:False)
q.replace(p)
