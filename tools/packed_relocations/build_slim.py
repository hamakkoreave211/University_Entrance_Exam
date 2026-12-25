"""Diagnostic: one C++ runtime, relink same pinned NDK static archive.
Retain all application imports, ABI helpers, RTTI/vtables, and literal symbol references.
Do not ship merely because it links: verify all exports and Android OCR/storage.
"""
import argparse,hashlib,json,os,pathlib,re,subprocess,zipfile

def run(*args):return subprocess.check_output([str(x) for x in args],text=True,stderr=subprocess.STDOUT)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def symtable(readelf,p):
    syms={}
    for line in run(readelf,'--dyn-syms','--wide',p).splitlines():
        fields=line.strip().split()
        if len(fields)<8 or not fields[0].endswith(':') or not fields[0][:-1].isdigit():continue
        name=fields[7].split('@')[0]
        if name:syms[name]={'raw':fields[7],'size':int(fields[2]),'type':fields[3],'bind':fields[4],'vis':fields[5],'index':fields[6]}
    return syms
def needed(readelf,p):return set(re.findall(r'\(NEEDED\).*?\[(.*?)\]',run(readelf,'-d',p)))
def build_id(readelf,p):
    m=re.search(r'Build ID:\s*([0-9a-f]+)',run(readelf,'-n',p));return m.group(1) if m else None
def main(apk,abi,work,report):
    work.mkdir(parents=True,exist_ok=True)
    ndk=pathlib.Path(os.environ['ANDROID_HOME'])/'ndk/27.2.12479018'
    bin=ndk/'toolchains/llvm/prebuilt/linux-x86_64/bin'
    triple={'arm64-v8a':'aarch64-linux-android','armeabi-v7a':'arm-linux-androideabi','x86_64':'x86_64-linux-android'}[abi]
    target=triple if abi!='armeabi-v7a' else 'armv7a-linux-androideabi'
    readelf=bin/'llvm-readelf'
    with zipfile.ZipFile(apk) as z:
        native=[n for n in z.namelist() if n.startswith(f'lib/{abi}/') and n.endswith('.so')]
        assert len(native)==4
        for n in native:(work/pathlib.PurePosixPath(n).name).write_bytes(z.read(n))
    original=work/'libc++_shared.so';ndk_shared=bin.parent/'sysroot/usr/lib'/triple/'libc++_shared.so'
    assert ndk_shared.is_file()
    assert sha(original)==sha(ndk_shared) or (build_id(readelf,original) is not None and build_id(readelf,original)==build_id(readelf,ndk_shared)),'NDK version/build identity mismatch'
    table=symtable(readelf,original);exports={k:v for k,v in table.items() if v['index']!='UND' and v['bind'] in ('GLOBAL','WEAK','UNIQUE') and v['vis'] in ('DEFAULT','PROTECTED')}
    clients=[p for p in work.glob('*.so') if p!=original]
    required={};literal=set()
    for p in clients:
        s=symtable(readelf,p);imports={k for k,v in s.items() if v['index']=='UND'}
        required[p.name]=sorted(imports&exports.keys())
        data=p.read_bytes()
        literal|={k for k in exports if (k+'\0').encode() in data}
    demanded=set().union(*map(set,required.values()))
    # Public C++ ABI symbols, exception helpers, type identities and vtables
    # are retained conservatively as well; do not guess they are unnecessary.
    abi_prefix=('__cxa','_Unwind','__gxx','__emutls','__aeabi_unwind','__gnu_unwind','_ZTI','_ZTS','_ZTV','_Zn','_Zd')
    retain=demanded|literal|{k for k in exports if k.startswith(abi_prefix)}
    assert demanded and retain and all(re.fullmatch(r'[A-Za-z0-9_.$]+',k) for k in retain)
    assert all('@' not in exports[k]['raw'] for k in retain),'versioned symbol needs explicit ABI handling'
    result={'abi':abi,'original_cpp_bytes':original.stat().st_size,'original_sha256':sha(original),'original_export_count':len(exports),'client_imports':{k:len(v) for k,v in required.items()},'explicit_client_symbols':len(demanded),'retained_symbols':len(retain),'gate':False}
    report.write_text(json.dumps(result,indent=2))
    version=work/'exports.map';version.write_text('{ global:\n'+''.join('    '+k+';\n' for k in sorted(retain))+'  local: *; };\n')
    anchor=work/'anchor.cpp';anchor.write_text('extern "C" void __neko_runtime_anchor() {}\n')
    dest=work/'slim';dest.mkdir(exist_ok=True);candidate=dest/'libc++_shared.so'
    argv=[str(bin/'clang++'),f'--target={target}28','-fPIC','-shared','-static-libstdc++','-Wl,--gc-sections','-Wl,--pack-dyn-relocs=android+relr','-Wl,--use-android-relr-tags','-Wl,--no-undefined','-Wl,-soname,libc++_shared.so','-Wl,-z,max-page-size=16384',f'-Wl,--version-script={version.resolve()}']
    argv += [f'-Wl,--undefined={k}' for k in sorted(retain)]
    argv += [str(anchor.resolve()),'-o',str(candidate.resolve()),'-ldl','-lm','-latomic']
    try:
        log=run(*argv);(work/'link.log').write_text(log)
    except subprocess.CalledProcessError as e:
        result['link_error']=e.output[-12000:];report.write_text(json.dumps(result,indent=2));raise
    run(bin/'llvm-strip','--strip-unneeded',candidate)
    actual=symtable(readelf,candidate);defined={k:v for k,v in actual.items() if v['index']!='UND' and v['bind'] in ('GLOBAL','WEAK','UNIQUE') and v['vis'] in ('DEFAULT','PROTECTED')}
    missing=sorted(retain-defined.keys())
    bad=[]
    for k in sorted(retain&defined.keys()):
        a,b=exports[k],defined[k]
        if a['type']!=b['type'] or (a['type'] in ('OBJECT','TLS') and a['size']!=b['size']) or a['vis']!=b['vis']:
            bad.append({'symbol':k,'original':a,'candidate':b})
    dep_extra=sorted(needed(readelf,candidate)-needed(readelf,original))
    result.update({'candidate_cpp_bytes':candidate.stat().st_size,'saved_bytes':original.stat().st_size-candidate.stat().st_size,'candidate_export_count':len(defined),'missing':missing,'incompatible':bad,'unexpected_dependencies':dep_extra,'candidate_sha256':sha(candidate)})
    result['gate']=not missing and not bad and not dep_extra and result['saved_bytes']>0
    report.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['gate']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('apk',type=pathlib.Path);p.add_argument('abi');p.add_argument('work',type=pathlib.Path);p.add_argument('report',type=pathlib.Path);a=p.parse_args();main(a.apk,a.abi,a.work,a.report)
