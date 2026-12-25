"""Rebuild unsigned APK from exact ZIP payloads; change only standard DEFLATE streams.
No model, executable, resource, manifest or JNI bytes are altered.
"""
import hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path
from measure_deflate import compress
H=struct.Struct('<IHHHHHIIIHH')
C=struct.Struct('<IHHHHHHIIIHHHHHII')
E=struct.Struct('<IHHHHIIH')

def sha(b):return hashlib.sha256(b).hexdigest()

def signature(n):
    return n.startswith('META-INF/') and (n.upper().endswith(('.RSA','.DSA','.EC','.SF')) or n.upper()=='META-INF/MANIFEST.MF')

def offsets(f,i):
    f.seek(i.header_offset)
    h=H.unpack(f.read(H.size));assert h[0]==0x04034b50
    return i.header_offset+H.size+h[-2]+h[-1]

def padding(start,align):
    if start%align==0:return b''
    # Android APK alignment extra field: header + alignment value + zero padding.
    length=(-start)%align
    while length<6:length+=align
    return struct.pack('<HHH',0xd935,length-4,align)+bytes(length-6)

def make(src,dest,report):
    rows=[];others=[];central=[];old={}
    with zipfile.ZipFile(src) as z,src.open('rb') as f,dest.open('wb') as w:
        assert z.testzip() is None
        assert len(z.infolist())==len(set(z.namelist()))
        assert not any(signature(i.filename) for i in z.infolist()),'only unsigned APK input'
        for i in z.infolist():
            assert i.compress_type in (0,8) and not i.flag_bits&1
            name=i.filename.encode('utf-8');flag=0x800 if not i.filename.isascii() else 0
            raw=z.read(i);old[i.filename]=sha(raw)
            f.seek(offsets(f,i));packed=f.read(i.compress_size)
            assert len(packed)==i.compress_size
            if i.compress_type==8:
                better=compress(raw,12)
                assert zlib.decompress(better,-15)==raw
                if len(better)<len(packed):packed=better
                (rows if i.filename.endswith('.ort.bpe') else others).append({'entry':i.filename,'original_compressed':i.compress_size,'new_compressed':len(packed),'sha256':sha(raw)})
            assert (raw if i.compress_type==0 else zlib.decompress(packed,-15))==raw
            dataCRC=zlib.crc32(raw)&0xffffffff
            year,month,day,hour,minute,sec=i.date_time
            date=((year-1980)<<9)|(month<<5)|day;clock=(hour<<11)|(minute<<5)|(sec//2)
            pos=w.tell();align=16384 if i.filename.startswith('lib/') and i.filename.endswith('.so') else 4
            extra=padding(pos+H.size+len(name),align) if i.compress_type==0 else b''
            w.write(H.pack(0x04034b50,20,flag,i.compress_type,clock,date,dataCRC,len(packed),len(raw),len(name),len(extra)))
            w.write(name);w.write(extra)
            if i.compress_type==0:assert w.tell()%align==0
            w.write(packed)
            central.append(C.pack(0x02014b50,(i.create_system<<8)|20,20,flag,i.compress_type,clock,date,dataCRC,len(packed),len(raw),len(name),0,0,0,i.internal_attr,i.external_attr,pos)+name)
        start=w.tell()
        for item in central:w.write(item)
        length=w.tell()-start;count=len(central)
        w.write(E.pack(0x06054b50,0,0,count,count,length,start,0))
    with zipfile.ZipFile(dest) as z,dest.open('rb') as f:
        assert z.testzip() is None
        assert old=={i.filename:sha(z.read(i)) for i in z.infolist()}
        for i in z.infolist():
            if i.compress_type==0:
                align=16384 if i.filename.startswith('lib/') and i.filename.endswith('.so') else 4
                assert offsets(f,i)%align==0
    result={'input_apk_bytes':src.stat().st_size,'output_apk_bytes':dest.stat().st_size,'saved':src.stat().st_size-dest.stat().st_size,'all_entries_sha256_equal':True,'entry_count':len(old),'local_alignment_verified':True,'apk_sha256':sha(dest.read_bytes()),'models':rows,'other_entries':others}
    assert result['saved']>0
    report.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':make(*map(Path,sys.argv[1:4]))
