"""List the exact JNI symbols for native methods retained in a final APK's DEX.
Accept only standard DEX, never silently ignore malformed input.
"""
import argparse,json,re,struct,subprocess,zipfile
from pathlib import Path
def u16(b,p):return struct.unpack_from('<H',b,p)[0]
def u32(b,p):return struct.unpack_from('<I',b,p)[0]
def uleb(b,p):
    v=0
    for i in range(5):
        x=b[p];p+=1;v|=(x&127)<<(7*i)
        if x&128==0:return v,p
    raise ValueError('Invalid ULEB128')
def mangle(s):
    result=[]
    for char in s:
        if char.isascii() and char.isalnum():result.append(char)
        elif char=='/':result.append('_')
        elif char=='_':result.append('_1')
        elif char==';':result.append('_2')
        elif char=='[':result.append('_3')
        else:
            for offset in range(0,len(char.encode('utf-16-be')),2):
                unit=int.from_bytes(char.encode('utf-16-be')[offset:offset+2],'big')
                result.append(f'_0{unit:04x}')
    return ''.join(result)
def dex(b):
    assert b[:4]==b'dex\n' and u32(b,32)==len(b) and u32(b,40)==0x12345678
    so,sc=u32(b,60),u32(b,56);to,tc=u32(b,68),u32(b,64)
    po,pc=u32(b,76),u32(b,72);mo,mc=u32(b,92),u32(b,88)
    co,cc=u32(b,100),u32(b,96)
    strings=[]
    for i in range(sc):
        p=u32(b,so+4*i);_,p=uleb(b,p)
        # JNI class and method names of interest are ASCII. Keep remaining strings as escaped MUTF-8.
        end=b.index(0,p);strings.append(b[p:end].decode('utf-8','surrogateescape'))
    types=[strings[u32(b,to+4*i)] for i in range(tc)]
    params=[]
    for i in range(pc):
        p=u32(b,po+12*i+8)
        params.append(''.join(types[u16(b,p+4+2*j)] for j in range(u32(b,p))) if p else '')
    out=[]
    for i in range(cc):
        p=u32(b,co+32*i+24)
        if not p:continue
        cl=types[u32(b,co+32*i)]
        counts=[]
        for k in range(4):
            n,p=uleb(b,p);counts.append(n)
        for j in range(counts[0]+counts[1]):
            _,p=uleb(b,p);_,p=uleb(b,p)
        for n in counts[2:]:
            idx=0
            for j in range(n):
                d,p=uleb(b,p);idx+=d
                access,p=uleb(b,p);_,p=uleb(b,p)
                if access&0x100:
                    assert idx<mc
                    ch,proto,ni=struct.unpack_from('<HHI',b,mo+8*idx)
                    assert cl==types[ch]
                    name=strings[ni];arg=params[proto]
                    if cl.startswith('Lorg/opencv/'):
                        stem='Java_'+mangle(cl[1:-1])+'_'+mangle(name)
                        out.append((cl,name,arg,stem,stem+'__'+mangle(arg)))
    return out

def apk_methods(apk):
    with zipfile.ZipFile(apk) as z:
        for name in z.namelist():
            if re.fullmatch(r'classes\d*\.dex',name):yield from dex(z.read(name))

def exports(library,nm):
    raw=subprocess.check_output([nm,'-D','--defined-only',str(library)],text=True)
    return {line.split()[-1].split('@')[0] for line in raw.splitlines() if line.split()}

def main():
    p=argparse.ArgumentParser();p.add_argument('apk',type=Path);p.add_argument('library',type=Path);p.add_argument('out',type=Path);p.add_argument('--nm',default='nm');p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    methods=list(apk_methods(a.apk));all_exports=exports(a.library,a.nm)
    retain=set();missing=[]
    for cl,name,args,short,long in methods:
        ok={short,long}&all_exports
        if ok:retain|=ok
        else:missing.append([cl,name,args])
    for k in ('JNI_OnLoad','JNI_OnUnload'):
        if k in all_exports:retain.add(k)
    a.out.mkdir(parents=True,exist_ok=True)
    report={'retained_methods':len(methods),'matching_exports':len(retain),'missing_methods':missing,'total_cv_jni_exports':sum(s.startswith('Java_org_opencv_') for s in all_exports),'symbols':sorted(retain)}
    (a.out/'dex-jni.json').write_text(json.dumps(report,indent=2))
    (a.out/'cv.exports').write_text('{ global:\n'+''.join(f'    {s};\n' for s in sorted(retain))+'  local: *; };\n')
    print({k:v for k,v in report.items() if k not in ('symbols','missing_methods')},'missing',len(missing))
    assert methods and retain
    if a.strict:assert not missing,missing
if __name__=='__main__':main()
