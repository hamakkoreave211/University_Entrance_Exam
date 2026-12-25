#!/usr/bin/env python3
"""BPS6: exact zero masks and frequent-word tables; standard ZIP DEFLATE.
No approximation: decoded ORT bytes must match the original byte for byte.
Place this in tools/ (existing float_entropy.py, deflate_search/, deflate_native/).
"""
import argparse, hashlib, json, struct, sys, time, zipfile
from pathlib import Path
import numpy as np
from float_entropy import encode, decode, restore as restore_bpe2, BLOCK
from deflate_search.exponent_group import group, ungroup, unpack as restore_bpe4, repack
from deflate_native.measure_deflate import compress
MAX=64<<20; MAX_SEGMENTS=4096; DICTIONARY=21
def sha(data):return hashlib.sha256(data).hexdigest()
def transform(raw,mode):
    return group(raw,5) if mode==5 else encode(raw,mode)
def reverse(raw,mode):
    return ungroup(raw,5) if mode==5 else decode(raw,mode)
def mask_bytes(mask):
    return np.packbits(mask,bitorder='little').tobytes()
def read_mask(data,count):
    size=(count+7)//8
    if len(data)<size or count%8 and data[size-1]>>(count%8):raise ValueError('bad mask')
    return np.unpackbits(np.frombuffer(data[:size],np.uint8),count=count,bitorder='little').astype(bool),size
def sparse(raw,mode):
    u=np.frombuffer(raw,'<u4');mask=u!=0
    return mask_bytes(mask)+transform(u[mask].astype('<u4').tobytes(),mode)
def dictionary(raw,table):
    # Frequency-order table, exact bits. Search uses a separately sorted view.
    if not 1<=len(table)<=256:raise ValueError('dictionary size')
    u=np.frombuffer(raw,'<u4');sort=np.argsort(table);sv=table[sort]
    j=np.searchsorted(sv,u);valid=j<len(sv);j=np.minimum(j,len(sv)-1)
    hit=valid&(sv[j]==u);codes=sort[j[hit]].astype(np.uint8)
    other=transform(u[~hit].astype('<u4').tobytes(),5)
    return struct.pack('<II',len(table),len(codes))+table.astype('<u4').tobytes()+mask_bytes(hit)+codes.tobytes()+other
def restore_block(p,mode,n):
    if 0<=mode<=5:
        if len(p)!=n:raise ValueError('plain length')
        return reverse(p,mode)
    if 8<=mode<=13:
        mask,off=read_mask(p,n//4);nn=int(mask.sum())*4
        if len(p)-off!=nn:raise ValueError('sparse length')
        out=np.zeros(n//4,'<u4');out[mask]=np.frombuffer(reverse(p[off:],mode-8),'<u4')
        return out.tobytes()
    if mode==DICTIONARY:
        if len(p)<8:raise ValueError('dictionary header')
        k,c=struct.unpack_from('<II',p)
        if not 1<=k<=256 or c>n//4 or 8+4*k>len(p):raise ValueError('dictionary range')
        table=np.frombuffer(p,'<u4',k,8);off=8+4*k
        mask,ml=read_mask(p[off:],n//4);off+=ml
        if int(mask.sum())!=c or len(p)-off!=c+4*(n//4-c):raise ValueError('dictionary length')
        codes=np.frombuffer(p[off:off+c],np.uint8)
        if len(codes) and int(codes.max())>=k:raise ValueError('dictionary code')
        out=np.empty(n//4,'<u4');out[mask]=table[codes];out[~mask]=np.frombuffer(reverse(p[off+c:],5),'<u4')
        return out.tobytes()
    raise ValueError('unsupported mode')
def restore(p):
    if p[:4]==b'BPE2':return restore_bpe2(p)
    if p[:4]==b'BPE4':return restore_bpe4(p)
    if len(p)<12:raise ValueError('header truncated')
    magic,size,count=struct.unpack_from('<4sII',p)
    if magic!=b'BPS6' or not 0<size<=MAX or count>MAX_SEGMENTS or len(p)<12+16*count:raise ValueError('header')
    out=bytearray(size);pos=0;rd=12+16*count
    for i in range(count):
        o,n,m,c=struct.unpack_from('<IIII',p,12+16*i)
        if not(pos<=o<=size and 0<n<=BLOCK and n%4==0 and o+n<=size and m in (*range(1,6),*range(8,14),DICTIONARY) and c<=n+(n//4+7)//8+1032 and rd+o-pos+c<=len(p)):raise ValueError('range')
        out[pos:o]=p[rd:rd+o-pos];rd+=o-pos
        out[o:o+n]=restore_block(p[rd:rd+c],m,n);rd+=c;pos=o+n
    if len(p)-rd!=size-pos:raise ValueError('trailing')
    out[pos:]=p[rd:];return bytes(out)
def select(raw,old):
    # Use existing exact transform as baseline. Only new modes with actual
    # DEFLATE12 gains selected, including local extra descriptor overhead.
    b=transform(raw,old);baseline=len(compress(b,12))
    best=(baseline+(16 if old else 0),old,b)
    u=np.frombuffer(raw,'<u4');ratio=float((u==0).mean())
    # Original BPE4 mode is retained unless a genuinely smaller candidate exists.
    for m in ((1,2,3,4,5) if old==0 else (0,old)):
        if m==old:continue
        c=transform(raw,m);cost=len(compress(c,12))+(16 if m else 0)
        if cost<best[0]:best=(cost,m,c)
    if ratio>=0.005:
        for m in range(6):
            c=sparse(raw,m);cost=len(compress(c,12))+16
            if cost<best[0]:best=(cost,8+m,c)
    # Rec output-weight tensor contains many repeated exact 32-bit words.
    if len(raw)>=128*1024 and ratio<0.02:
        vals,freq=np.unique(u,return_counts=True)
        if 1-len(vals)/len(u)>.03:
            idx=np.lexsort((vals,-freq))
            for k in (64,128,256):
                take=idx[:k];table=vals[take[freq[take]>=2]]
                if not len(table):continue
                c=dictionary(raw,table);cost=len(compress(c,12))+16
                if cost<best[0]:best=(cost,DICTIONARY,c)
    assert restore_block(best[2],best[1],len(raw))==raw
    return best[1],best[2],baseline
def pack_from_bpe4(old):
    if old[:4]!=b'BPE4':raise ValueError('requires verified BPE4')
    raw=restore_bpe4(old);_,size,block,count=struct.unpack_from('<4sIII',old)
    assert block==BLOCK and size==len(raw)
    ranges=[];pos=0
    for i in range(count):
        o,n,m=struct.unpack_from('<III',old,16+12*i)
        if o-pos>=4096:ranges.append((pos,(o-pos)//4*4,0))
        ranges.append((o,n,m));pos=o+n
    if len(raw)-pos>=4096:ranges.append((pos,(len(raw)-pos)//4*4,0))
    entries=[];body=[];pos=0;stats={}
    for o,n,mode in ranges:
        assert o>=pos
        body.append(raw[pos:o]);pos=o
        for start in range(o,o+n,BLOCK):
            end=min(start+BLOCK,o+n);r=raw[start:end]
            m,p,b=select(r,mode)
            body.append(p)
            if m:entries.append((start,len(r),m,len(p)))
            stats[str(m)]=stats.get(str(m),0)+1;pos=end
    body.append(raw[pos:])
    if len(entries)>MAX_SEGMENTS:raise ValueError('too many blocks')
    result=struct.pack('<4sII',b'BPS6',len(raw),len(entries))+b''.join(struct.pack('<IIII',*r) for r in entries)+b''.join(body)
    assert restore(result)==raw
    return result,stats
def pack(path):
    from float_entropy import pack as pack_bpe2
    bpe2,counts,gain=pack_bpe2(path)
    base,counts4=repack(bpe2,(5,));raw=path.read_bytes()
    candidate,counts6=pack_from_bpe4(base)
    choices=[(len(compress(p,12)),p,counts) for p,counts in [(bpe2,counts),(base,counts4),(candidate,counts6)]]
    choices.sort(key=lambda x:x[0]);size,p,modes=choices[0]
    assert restore(p)==raw
    print('Exact BPS6 comparison:',[(x[1][:4].decode(),x[0]) for x in choices],flush=True)
    return p,modes,[choices[-1][0]-size]
def main():
    p=argparse.ArgumentParser();p.add_argument('apk',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    with zipfile.ZipFile(a.apk) as z:
        for i in z.infolist():
            if not i.filename.endswith('.ort.bpe'):continue
            t=time.monotonic();kind=Path(i.filename).parent.name;old=z.read(i);raw=restore(old)
            new,stats=pack_from_bpe4(old);cp=compress(new,12)
            assert restore(new)==raw and __import__('zlib').decompress(cp,-15)==new
            assert len(cp)<i.compress_size
            (a.out/(kind+'.old.deflate')).write_bytes(compress(old,12));(a.out/(kind+'.new.deflate')).write_bytes(cp)
            (a.out/(kind+'.bps6')).write_bytes(new);(a.out/(kind+'.ort')).write_bytes(raw);(a.out/(kind+'.bpe4')).write_bytes(old)
            row=dict(model=kind,baseline_bytes=i.compress_size,candidate_bytes=len(cp),saved=i.compress_size-len(cp),raw_model_bytes=len(raw),old_stream_bytes=len(old),new_stream_bytes=len(new),mode_counts=stats,ort_sha256=sha(raw),encode_seconds=time.monotonic()-t)
            rows.append(row);print(row,flush=True)
    a.report.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
