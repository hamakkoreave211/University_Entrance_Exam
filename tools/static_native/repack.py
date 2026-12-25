"""Isolated static-runtime experiment: never changes application/model bytes.
Requires Android SDK zipalign and NDK readelf/nm. No production signing.
"""
import argparse, hashlib, json, pathlib, re, subprocess, zipfile

def run(*args):
    return subprocess.check_output([str(x) for x in args], text=True)

def native_name(abi, name):
    return f'lib/{abi}/{name}'

def sig(name):
    return name.startswith('META-INF/') and (name.upper().endswith(('.RSA','.DSA','.EC','.SF')) or name.upper()=='META-INF/MANIFEST.MF')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def inventory(file):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        return {n:digest(z.read(n)) for n in z.namelist() if not sig(n) and not n.startswith('lib/')}

def exports(nm, path):
    return {line.split()[-1].split('@')[0] for line in run(nm,'-D','--defined-only',path).splitlines() if line.split()}

def needed(readelf,path):
    return re.findall(r'\(NEEDED\).*?\[(.*?)\]', run(readelf,'-d',path))

def main(a):
    old=a.old; out=a.out; abi=a.abi; report=a.report
    a.work.mkdir(parents=True,exist_ok=True)
    libs=('libonnxruntime.so','libonnxruntime4j_jni.so','libopencv_java4.so')
    shared='libc++_shared.so'
    detail={}
    with zipfile.ZipFile(old) as z:
        original={n for n in z.namelist() if n.startswith('lib/') and n.endswith('.so')}
        assert original == {native_name(abi,n) for n in (*libs,shared)},original
        for lib in libs:
            p=a.work/lib;p.write_bytes(z.read(native_name(abi,lib)))
            q=a.new/lib
            assert q.is_file()
            before,after=exports(a.nm,p),exports(a.nm,q)
            deps=needed(a.readelf,q)
            unexpected=sorted(set(deps)-set(needed(a.readelf,p)))
            lost=sorted(before-after)
            runtime_export=sorted(x for x in after-before if x.startswith(('_Z','__cxa_','_Unwind_')))
            detail[lib]={'before':p.stat().st_size,'after':q.stat().st_size,'needed':deps,'missing_exports':lost,'unexpected_needed':unexpected,'new_cpp_exports':runtime_export}
        old_bytes=sum(z.getinfo(n).file_size for n in original)
    new_bytes=sum((a.new/n).stat().st_size for n in libs)
    result={'abi':abi,'before_native_bytes':old_bytes,'after_native_bytes':new_bytes,'saved_native_bytes':old_bytes-new_bytes,'libraries':detail}
    result['gate']=all(not v['missing_exports'] and not v['unexpected_needed'] and not v['new_cpp_exports'] and shared not in v['needed'] for v in detail.values()) and new_bytes<old_bytes
    report.write_text(json.dumps(result,indent=2))
    assert result['gate'],result
    # Preserve all original application/data entries, storing native ELF uncompressed.
    with zipfile.ZipFile(old) as z,zipfile.ZipFile(out,'w',allowZip64=False) as w:
        for info in z.infolist():
            name=info.filename
            if sig(name) or name==native_name(abi,shared):continue
            data=z.read(info)
            if name in original:data=(a.new/pathlib.PurePosixPath(name).name).read_bytes()
            ni=zipfile.ZipInfo(name,info.date_time)
            ni.compress_type=info.compress_type
            ni.external_attr=info.external_attr
            w.writestr(ni,data,compresslevel=6)
    assert inventory(old)==inventory(out),'non-native payload mismatch'
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert {n for n in z.namelist() if n.startswith('lib/') and n.endswith('.so')}=={native_name(abi,n) for n in libs}
        for n in libs:
            assert z.read(native_name(abi,n))==(a.new/n).read_bytes()
            assert z.getinfo(native_name(abi,n)).compress_type==zipfile.ZIP_STORED
    result.update({'non_native_sha256_identical':True,'before_apk_bytes':old.stat().st_size,'unaligned_apk_bytes':out.stat().st_size})
    report.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('old','new','out','work','report','nm','readelf'):
        p.add_argument('--'+name,required=True,type=pathlib.Path)
    p.add_argument('--abi',choices=['arm64-v8a','armeabi-v7a','x86_64'],required=True)
    main(p.parse_args())
