"""Repack the exact approved unsigned APK: change only index and add 2 WebP files."""
import pathlib,sys,zipfile,struct,json,zlib
from transform import transform,sha
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'deflate_native'))
from repack_deflate import H,C,E,offsets,padding,signature
from measure_deflate import compress
def make(src,dest,report):
 central=[];expected={}
 with zipfile.ZipFile(src) as z,src.open('rb') as f,dest.open('wb') as w:
  assert z.testzip() is None and not any(signature(i.filename) for i in z.infolist())
  old=z.read('assets/index.html');new,assets,r=transform(old)
  assets={'assets/'+k:v for k,v in assets.items()}
  assert not set(assets)&set(z.namelist())
  def add(i,raw,packed):
   name=i.filename.encode();flag=0x800 if not i.filename.isascii() else 0
   crc=zlib.crc32(raw)&0xffffffff;year,month,day,hour,minute,sec=i.date_time
   date=((year-1980)<<9)|(month<<5)|day;clock=(hour<<11)|(minute<<5)|(sec//2)
   pos=w.tell();align=16384 if i.filename.startswith('lib/') and i.filename.endswith('.so') else 4
   extra=padding(pos+H.size+len(name),align) if i.compress_type==0 else b''
   assert (raw if i.compress_type==0 else zlib.decompress(packed,-15))==raw
   w.write(H.pack(0x04034b50,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),len(extra)));w.write(name);w.write(extra)
   if i.compress_type==0:assert w.tell()%align==0
   w.write(packed)
   central.append(C.pack(0x02014b50,(i.create_system<<8)|20,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),0,0,0,i.internal_attr,i.external_attr,pos)+name)
   expected[i.filename]=sha(raw)
  for i in z.infolist():
   raw=z.read(i);f.seek(offsets(f,i));packed=f.read(i.compress_size)
   if i.filename=='assets/index.html':
    raw=new;assert i.compress_type==8;packed=compress(raw,12)
   add(i,raw,packed)
  for name,raw in assets.items():
   i=zipfile.ZipInfo(name,(2026,12,25,0,0,0));i.compress_type=0;add(i,raw,raw)
  pos=w.tell()
  for c in central:w.write(c)
  w.write(E.pack(0x06054b50,0,0,len(central),len(central),w.tell()-pos,pos,0))
 with zipfile.ZipFile(src) as a,zipfile.ZipFile(dest) as b,dest.open('rb') as f:
  assert b.testzip() is None
  assert expected=={n:sha(b.read(n)) for n in b.namelist()}
  assert set(b.namelist())-set(a.namelist())==set(assets)
  assert [n for n in a.namelist() if a.read(n)!=b.read(n)]==['assets/index.html']
  for i in b.infolist():
   if i.compress_type==0:assert offsets(f,i)%(16384 if i.filename.startswith('lib/') and i.filename.endswith('.so') else 4)==0
 r.update({'input_apk_bytes':src.stat().st_size,'output_apk_bytes':dest.stat().st_size,'saved_apk_bytes':src.stat().st_size-dest.stat().st_size,'apk_sha256':sha(dest.read_bytes()),'all_other_payloads_identical':True,'alignment':True})
 pathlib.Path(report).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
 assert r['saved_apk_bytes']>0,r
if __name__=='__main__':make(*map(pathlib.Path,sys.argv[1:4]))
