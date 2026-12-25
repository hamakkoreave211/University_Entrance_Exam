"""Exact ZIP-stream repacker; optionally replace verified stored native libraries.
Fill existing page-alignment gaps with small original DEFLATE entries; no
compression changes, no payload deletion, no ELF byte patching.
"""
import argparse, hashlib, json, struct, zipfile, zlib
from pathlib import Path
H=struct.Struct('<IHHHHHIIIHH')
C=struct.Struct('<IHHHHHHIIIHHHHHII')
E=struct.Struct('<IHHHHIIH')
def sha(b): return hashlib.sha256(b).hexdigest()
def signature(n):
    return n.upper().startswith('META-INF/') and (n.upper().endswith(('.RSA','.DSA','.EC','.SF')) or n.upper()=='META-INF/MANIFEST.MF')
def offset(f,i):
    f.seek(i.header_offset);h=H.unpack(f.read(H.size))
    assert h[0]==0x04034b50
    return i.header_offset+H.size+h[-2]+h[-1]
def align(i):
    return 16384 if i.filename.startswith('lib/') and i.filename.endswith('.so') else 4
def pad(start,a):
    n=(-start)%a
    if not n:return b''
    while n<6:n+=a
    return struct.pack('<HHH',0xd935,n-4,a)+bytes(n-6)
def length(i):return H.size+len(i.filename.encode())+i.compress_size
def best_fit(pool,available):
    # Each entry is used at most once. Exact subset-sum within page gap.
    dp={0:()}
    for i in pool:
        w=length(i)
        for v,selected in list(dp.items()):
            if v+w<=available and v+w not in dp:dp[v+w]=selected+(i,)
    return dp[max(v for v in dp if available-v==0 or available-v>=6)]
def main(src,dst,report,replacements=()):
    changed=dict(replacements);central=[];rows=[];expected={}; streams={}
    with zipfile.ZipFile(src) as z,src.open('rb') as f,dst.open('wb') as w:
        infos=z.infolist()
        assert z.testzip() is None and len(infos)==len(set(z.namelist()))
        assert not any(signature(i.filename) for i in infos)
        # v2/v3 signing block is invisible to zipfile; reject it as well.
        f.seek(z.start_dir-16); assert f.read(16)!=b'APK Sig Block 42'
        old_padding=sum(offset(f,i)-i.header_offset-H.size-len(i.filename.encode()) for i in infos)
        assert set(changed)<=set(z.namelist())
        for i in infos:
            assert i.compress_type in (0,8) and not i.flag_bits&1
            assert not i.filename.endswith('/')
        # Move only small, already compressed metadata/asset streams. Keep
        # executable, models, native order and resources. No startup dependency
        # on physical ZIP order is assumed for shipping without emulator test.
        last_native=max(i.header_offset for i in infos if align(i)==16384)
        pool=[i for i in infos if i.header_offset>last_native and i.compress_type==8
              and length(i)<=16384 and not i.filename.startswith('assets/models/')
              and i.filename!='AndroidManifest.xml']
        def emit(i):
            n=i.filename;name=n.encode();flag=0x800 if not n.isascii() else 0
            raw=z.read(i); f.seek(offset(f,i));packed=f.read(i.compress_size)
            if n in changed:
                assert i.compress_type==0 and n.startswith('lib/') and n.endswith('.so')
                original=raw;raw=Path(changed[n]).read_bytes();packed=raw
                assert raw[:20]==original[:20] and raw[:4]==b'\x7fELF'
                assert len(raw)<len(original),(n,len(original),len(raw))
            assert raw==(packed if i.compress_type==0 else zlib.decompress(packed,-15))
            expected[n]=sha(raw);streams[n]=sha(packed)
            crc=zlib.crc32(raw)&0xffffffff
            y,m,d,hh,mm,ss=i.date_time;date=((y-1980)<<9)|(m<<5)|d;clock=(hh<<11)|(mm<<5)|(ss//2)
            pos=w.tell(); a=align(i);extra=pad(pos+H.size+len(name),a) if i.compress_type==0 else b''
            w.write(H.pack(0x04034b50,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),len(extra)))
            w.write(name);w.write(extra)
            if i.compress_type==0: assert w.tell()%a==0
            w.write(packed)
            rows.append({'entry':n,'alignment_padding':len(extra),'changed':n in changed})
            central.append(C.pack(0x02014b50,(i.create_system<<8)|20,20,flag,i.compress_type,clock,date,crc,len(packed),len(raw),len(name),0,0,0,i.internal_attr,i.external_attr,pos)+name)
        moved=set()
        for i in infos:
            if i in moved: continue
            if align(i)==16384 and pool:
                gap=len(pad(w.tell()+H.size+len(i.filename.encode()),16384))
                if gap:
                    for item in best_fit(pool,gap):
                        emit(item);pool.remove(item);moved.add(item)
            emit(i)
        start=w.tell()
        for c in central:w.write(c)
        w.write(E.pack(0x06054b50,0,0,len(central),len(central),w.tell()-start,start,0))
    with zipfile.ZipFile(dst) as z,dst.open('rb') as f:
        assert z.testzip() is None and set(z.namelist())==set(expected)
        for i in z.infolist():
            assert sha(z.read(i))==expected[i.filename]
            at=offset(f,i);f.seek(at)
            assert sha(f.read(i.compress_size))==streams[i.filename]
            if i.compress_type==0:assert at%align(i)==0
    with zipfile.ZipFile(src) as a,zipfile.ZipFile(dst) as b:
        assert set(a.namelist())==set(b.namelist())
        assert {n for n in a.namelist() if a.read(n)!=b.read(n)}==set(changed)
    result={'baseline_bytes':src.stat().st_size,'candidate_bytes':dst.stat().st_size,
      'saved_bytes':src.stat().st_size-dst.stat().st_size,'original_padding_bytes':old_padding,
      'candidate_padding_bytes':sum(r['alignment_padding'] for r in rows),'changed_native':sorted(changed),
      'all_other_payloads_and_compressed_streams_identical':True,'crc_and_alignment_verified':True,
      'sha256':sha(dst.read_bytes()),'entries':rows}
    report.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='entries'})
    assert result['saved_bytes']>0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('report',type=Path)
    p.add_argument('--replace',nargs=2,action='append',default=[])
    a=p.parse_args();main(a.source,a.destination,a.report,a.replace)
