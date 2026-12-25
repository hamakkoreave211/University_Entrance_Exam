"""Compare native dynamic relocation metadata. Reject unsupported/unchanged packing."""
import sys,pathlib,zipfile,tempfile,subprocess,re,json,hashlib
old,new,abi,readelf,out=sys.argv[1:6]
def read(z,n,work):
 p=work/n;p.write_bytes(z.read('lib/'+abi+'/'+n))
 d=subprocess.check_output([readelf,'-d',str(p)],text=True)
 s=subprocess.check_output([readelf,'-W','-S',str(p)],text=True)
 sections={}
 for line in s.splitlines():
  m=re.search(r'\]\s+(\S+)\s+\S+\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)',line,re.I)
  if m and any(k in m[1] for k in ('.rel.', '.rela.', '.relr.', '.android.rel')):sections[m[1]]=int(m[2],16)
 # Android-specific RELR tags are required at API28/29, not standard DT_RELR.
 tags=[l.strip() for l in d.splitlines() if 'REL' in l or 'ANDROID' in l]
 return {'bytes':p.stat().st_size,'relocation_sections_bytes':sections,'total_relocation_bytes':sum(sections.values()),'dynamic_tags':tags,'packed':('.android.rel' in s or '.relr.' in s),'api28_relr_android_tags':('ANDROID_RELR' in d or '0x000000006fffe000' in d or '0x6fffe000' in d),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
r={}
with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as b,tempfile.TemporaryDirectory() as tmp:
 w=pathlib.Path(tmp)
 for n in ('libopencv_java4.so','libc++_shared.so'):
  x,y=read(a,n,w),read(b,n,w)
  r[n]={'old':x,'new':y,'saved':x['bytes']-y['bytes']}
  assert y['packed'],y
  assert y['api28_relr_android_tags'],y
  assert y['total_relocation_bytes']<x['total_relocation_bytes'],r[n]
p=pathlib.Path(out);p.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
