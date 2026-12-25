"""Replace only official model assets in unsigned, audited APK; preserve non-target raw/deflate streams."""
import pathlib,sys,zipfile,zlib,json,hashlib,struct
ROOT=pathlib.Path.cwd();sys.path[:0]=[str(pathlib.Path(__file__).parent),str(ROOT/'tools'),str(ROOT/'tools/deflate_native'),str(ROOT/'tools/packed_reloc')]
from exact_sparse_pack import restore
from measure_deflate import compress
from repack import H,C,E,offset,pad,align,signature
def sha(b):return hashlib.sha256(b).hexdigest()
def build(base,dest,replacements):
 expected={};streams={};central=[]
 with zipfile.ZipFile(base) as a,base.open('rb') as f,dest.open('wb') as w:
  assert a.testzip() is None and len(a.infolist())==len(set(a.namelist()))
  assert set(replacements)<=set(a.namelist()) and not any(signature(n) for n in a.namelist())
  f.seek(a.start_dir-16);assert f.read(16)!=b'APK Sig Block 42'
  for i in a.infolist():
   n=i.filename;name=n.encode();flag=0x800 if not n.isascii() else 0
   raw=a.read(i);f.seek(offset(f,i));packed=f.read(i.compress_size)
   if n in replacements:
    raw=replacements[n]
    packed=raw if i.compress_type==0 else compress(raw,12)
   assert (raw if i.compress_type==0 else zlib.decompress(packed,-15))==raw
   expected[n]=sha(raw);streams[n]=sha(packed)
   crc=zlib.crc32(raw)&0xffffffff
   y,m,d,hh,mm,ss=i.date_time;date=((y-1980)<<9)|(m<<5)|d;clock=(hh<<11)|(mm<<5)|(ss//2)
   pos=w.tell();extra=pad(pos+H.size+len(name),align(i)) if i.compress_type==0 else b''
   w.write(H.pack(0x04034b50,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),len(extra)));w.write(name);w.write(extra)
   if i.compress_type==0:assert w.tell()%align(i)==0
   w.write(packed);central.append(C.pack(0x02014b50,(i.create_system<<8)|20,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),0,0,0,i.internal_attr,i.external_attr,pos)+name)
  start=w.tell()
  for c in central:w.write(c)
  w.write(E.pack(0x06054b50,0,0,len(central),len(central),w.tell()-start,start,0))
 with zipfile.ZipFile(base) as a,zipfile.ZipFile(dest) as b,dest.open('rb') as f:
  assert b.testzip() is None and set(a.namelist())==set(b.namelist())
  assert {n for n in a.namelist() if a.read(n)!=b.read(n)}=={n for n in replacements if a.read(n)!=replacements[n]}
  for i in b.infolist():
   assert sha(b.read(i))==expected[i.filename]
   pos=offset(f,i);f.seek(pos);assert sha(f.read(i.compress_size))==streams[i.filename]
   if i.compress_type==0:assert pos%align(i)==0
  model=sum(i.compress_size for i in b.infolist() if i.filename.startswith('assets/models/'))
  return {'apk_bytes':dest.stat().st_size,'apk_sha256':sha(dest.read_bytes()),'model_compressed_bytes':model,'changed':sorted(replacements),'crc_and_alignment':True}
def main(base,models,out,abi,core=None):
 out.mkdir(parents=True,exist_ok=True);arch='amd64' if abi=='x86_64' else 'arm';src=models/arch
 manifest=json.loads((models/'manifest.json').read_text())
 rows={}
 with zipfile.ZipFile(base) as z:
  assert z.testzip() is None
  rows['small']={'apk_bytes':base.stat().st_size,'apk_sha256':sha(base.read_bytes()),'model_compressed_bytes':sum(i.compress_size for i in z.infolist() if i.filename.startswith('assets/models/'))}
 shutil=__import__('shutil');shutil.copyfile(base,out/'small.apk')
 for c in ('tiny','mixed'):
  replace={}
  for k in ('det','rec') if c=='tiny' else ('rec',):
   p=src/f'{k}.ort.bpe';data=p.read_bytes();assert sha(data)==manifest['models'][arch][k]['packed_sha256'];assert sha(restore(data))==manifest['models'][arch][k]['ort_sha256'];replace[f'assets/models/{k}/inference.ort.bpe']=data
  rec=(src/'rec.yml').read_bytes();assert sha(rec)==manifest['rec_config_sha256'];replace['assets/models/rec/inference.yml']=rec
  if core:replace[f'lib/{abi}/libonnxruntime.so']=core.read_bytes()
  rows[c]=build(base,out/f'{c}.apk',replace)
  # verify that source fixture change was actually installed in the APK payload.
  with zipfile.ZipFile(out/f'{c}.apk') as z:
   for k in ('rec',) if c=='mixed' else ('det','rec'):
    assert sha(restore(z.read(f'assets/models/{k}/inference.ort.bpe')))==manifest['models'][arch][k]['ort_sha256']
 (out/'paddle-sizes.json').write_text(json.dumps(rows,indent=2));print(rows)
if __name__=='__main__':main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]),sys.argv[4],pathlib.Path(sys.argv[5]) if len(sys.argv)>5 else None)
