"""Repack only a single stored native DSO; keep every other ZIP compressed stream verbatim."""
import pathlib,sys,struct,zipfile,zlib,json,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'deflate_native'))
from repack_deflate import H,C,E,offsets,padding,signature,sha
def main(src,abi,native,dest,report):
    name=f'lib/{abi}/libopencv_java4.so';new=native.read_bytes();cent=[];expected={}
    with zipfile.ZipFile(src) as z,src.open('rb') as f,dest.open('wb') as w:
        assert z.testzip() is None and not any(signature(i.filename) for i in z.infolist())
        assert z.getinfo(name).compress_type==0 and new[:4]==b'\x7fELF'
        for i in z.infolist():
            n=i.filename;fn=n.encode('utf-8');flag=0x800 if not n.isascii() else 0
            raw=z.read(i);f.seek(offsets(f,i));packed=f.read(i.compress_size)
            if n==name:raw=new;packed=new
            expected[n]=sha(raw)
            assert (raw if i.compress_type==0 else zlib.decompress(packed,-15))==raw
            crc=zlib.crc32(raw)&0xffffffff;year,month,day,hour,minute,sec=i.date_time
            date=((year-1980)<<9)|(month<<5)|day;clock=(hour<<11)|(minute<<5)|(sec//2)
            pos=w.tell();align=16384 if n.startswith('lib/') and n.endswith('.so') else 4
            extra=padding(pos+H.size+len(fn),align) if i.compress_type==0 else b''
            w.write(H.pack(0x04034b50,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(fn),len(extra)));w.write(fn);w.write(extra)
            if i.compress_type==0:assert w.tell()%align==0
            w.write(packed)
            cent.append(C.pack(0x02014b50,(i.create_system<<8)|20,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(fn),0,0,0,i.internal_attr,i.external_attr,pos)+fn)
        start=w.tell()
        for c in cent:w.write(c)
        length=w.tell()-start
        w.write(E.pack(0x06054b50,0,0,len(cent),len(cent),length,start,0))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and expected=={n:sha(z.read(n)) for n in z.namelist()}
    result={'baseline_bytes':src.stat().st_size,'candidate_bytes':dest.stat().st_size,'saved_bytes':src.stat().st_size-dest.stat().st_size,'only_changed_payload':name,'all_other_payloads_identical':True,'sha256':sha(dest.read_bytes())}
    assert result['saved_bytes']>0
    report.write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main(pathlib.Path(sys.argv[1]),sys.argv[2],*map(pathlib.Path,sys.argv[3:6]))
