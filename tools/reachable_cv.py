"""Isolated R8/JNI reduction of OpenCV. Keep native names and JVM callback classes."""
import pathlib,sys,hashlib,urllib.request,shutil,zipfile,json
from runtime_lab import ROOT,rewzip
def prune():
    p=ROOT/'app/proguard-rules.pro'
    s=p.read_text();old='-keep class org.opencv.** { *; }'
    assert s.count(old)==1
    s=s.replace(old,'''-keep,allowshrinking class org.opencv.** { *; }
# Native exception translation and named JNI data fields.
-keep class org.opencv.core.CvException { *; }
-keepclassmembers class org.opencv.core.Mat {
    long nativeObj;
    <init>(long);
}''')
    p.write_text(s)
def apply(abi,native,cpp):
    libs=ROOT/'app/libs';libs.mkdir(parents=True,exist_ok=True)
    official=libs/'cv-official.aar'
    url='https://repo.maven.apache.org/maven2/org/opencv/opencv/4.11.0/opencv-4.11.0.aar'
    with urllib.request.urlopen(url,timeout=120) as r,official.open('wb') as f:shutil.copyfileobj(r,f)
    data=native.read_bytes();assert data[:4]==b'\x7fELF'
    key=f'jni/{abi}/libopencv_java4.so'
    with zipfile.ZipFile(official) as z:assert len(data)<len(z.read(key))
    rewzip(official,libs/'cv-reachable.aar',{key:data,f'jni/{abi}/libc++_shared.so':cpp.read_bytes()},lambda n:n.startswith('jni/') and n.split('/')[1]!=abi)
    official.unlink()
    p=ROOT/'app/build.gradle';s=p.read_text()
    old="implementation 'org.opencv:opencv:4.11.0'"
    assert s.count(old)==1;s=s.replace(old,"implementation files('libs/cv-reachable.aar')")
    p.write_text(s)
def inspect(apk,abi,out):
    with zipfile.ZipFile(apk) as z:
        assert z.testzip() is None
        libs={i.filename:i.file_size for i in z.infolist() if i.filename.startswith('lib/') and i.filename.endswith('.so')}
        assert {n.split('/')[1] for n in libs}=={abi}
        assert all(z.getinfo(n).compress_type==zipfile.ZIP_STORED for n in libs)
        result={'abi':abi,'apk_bytes':apk.stat().st_size,'native':libs,'sha256':hashlib.sha256(apk.read_bytes()).hexdigest()}
    out.write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
    if sys.argv[1]=='prune':prune()
    elif sys.argv[1]=='apply':apply(sys.argv[2],pathlib.Path(sys.argv[3]),pathlib.Path(sys.argv[4]))
    elif sys.argv[1]=='inspect':inspect(pathlib.Path(sys.argv[2]),sys.argv[3],pathlib.Path(sys.argv[4]))
    else:raise SystemExit('prune | apply ABI LIB | inspect APK ABI OUT')
