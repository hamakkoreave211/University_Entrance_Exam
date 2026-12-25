"""Experimental exact-weight reduced native Android build. Never signs or publishes a release."""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, urllib.request, zipfile

ROOT=pathlib.Path.cwd()
SOURCES=[
 ("det","PP-OCRv6_small_det_onnx","28fe5895c24fd108c19eb3e8479f4ab385fbfc62","inference.onnx","d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
 ("rec","PP-OCRv6_small_rec_onnx","b8f84f0b80c529de40b4fbb3544b84fa7233a513","inference.onnx","5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
 ("rec","PP-OCRv6_small_rec_onnx","b8f84f0b80c529de40b4fbb3544b84fa7233a513","inference.yml","ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
]
ABIS=("arm64-v8a","armeabi-v7a","x86_64")
def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(url,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(url,timeout=120) as r,dst.open("wb") as f:shutil.copyfileobj(r,f)
def checked(p,expected):
    b=p.read_bytes()
    if sha(b)!=expected:raise ValueError(f"SHA-256 mismatch: {p}")
    return b
def prepare(out):
    import onnxruntime as ort
    assert ort.__version__=="1.21.1"
    raw=out/"original"
    for k,name,rev,file,h in SOURCES:
        p=raw/k/file
        fetch(f"https://huggingface.co/PaddlePaddle/{name}/resolve/{rev}/{file}",p)
        checked(p,h)
    for arch in ("arm","amd64"):
        d=out/arch
        subprocess.run([sys.executable,"-m","onnxruntime.tools.convert_onnx_models_to_ort",str(raw),"--output_dir",str(d),"--optimization_style","Fixed","--enable_type_reduction","--target_platform",arch],check=True)
        manifest={"original":{f"{k}/{file}":h for k,_,_,file,h in SOURCES},"converted":{},"ort_version":ort.__version__,"target_platform":arch}
        for k in ("det","rec"):
            p=d/k/"inference.ort"; b=p.read_bytes()
            assert b[4:8]==b"ORTM" and len(b)>100000
            manifest["converted"][f"{k}/inference.ort"]=sha(b)
        manifest["converted"]["rec/inference.yml"]=SOURCES[2][-1]
        shutil.copyfile(raw/"rec/inference.yml",d/"rec/inference.yml")
        (d/"manifest.json").write_text(json.dumps(manifest,indent=2))
def rewzip(src,dst,replace,remove):
    with zipfile.ZipFile(src) as a,zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as b:
        assert a.testzip() is None
        for info in a.infolist():
            name=info.filename
            if name in replace or remove(name):continue
            b.writestr(info,a.read(name))
        for name,data in replace.items():b.writestr(name,data)
    with zipfile.ZipFile(dst) as z:assert z.testzip() is None
def patch(abi,models,native):
    assert abi in ABIS
    libs=ROOT/"app/libs";libs.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((models/"manifest.json").read_text())
    assert manifest["target_platform"]==("amd64" if abi=="x86_64" else "arm")
    original=libs/"ppocr-sdk-release.aar"
    with zipfile.ZipFile(original) as z:
        for k,_,_,file,h in SOURCES:assert sha(z.read(f"assets/models/{k}/{file}"))==h
    replacement={f"assets/models/{p}":checked(models/p,h) for p,h in manifest["converted"].items()}
    candidate=libs/"ppocr-sdk-ort.aar"
    rewzip(original,candidate,replacement,lambda n:n.startswith("assets/models/") and n.endswith(".onnx"))
    maven="https://repo.maven.apache.org/maven2"
    for label,rel,names in [
      ("ort","com/microsoft/onnxruntime/onnxruntime-android/1.21.1/onnxruntime-android-1.21.1.aar",["libonnxruntime.so","libonnxruntime4j_jni.so"]),
      ("cv","org/opencv/opencv/4.11.0/opencv-4.11.0.aar",["libopencv_java4.so","libc++_shared.so"]),
    ]:
        orig=libs/f"{label}-official.aar"
        fetch(f"{maven}/{rel}",orig)
        updates={}
        with zipfile.ZipFile(orig) as z:
            for name in names:
                k=f"jni/{abi}/{name}"
                assert k in z.namelist(),k
                p=native/label/name;data=p.read_bytes()
                assert data[:4]==b"\x7fELF" and len(data)>10000
                if name!="libc++_shared.so":assert len(data)<len(z.read(k)),f"Native library did not shrink: {name}"
                updates[k]=data
        rewzip(orig,libs/f"{label}-reduced.aar",updates,lambda n:n.startswith("jni/") and n.split("/")[1]!=abi)
        orig.unlink()
    gradle=ROOT/"app/build.gradle"
    s=gradle.read_text()
    pairs=[
        ("rootProject.file('tools/prepare_ppocr.py').absolutePath, '--verify'","rootProject.file('tools/runtime_lab.py').absolutePath, 'verify'"),
        ("implementation files('libs/ppocr-sdk-release.aar')","implementation files('libs/ppocr-sdk-ort.aar')"),
        ("implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.21.1'","implementation files('libs/ort-reduced.aar')"),
        ("implementation 'org.opencv:opencv:4.11.0'","implementation files('libs/cv-reduced.aar')"),
    ]
    for a,b in pairs:
        assert s.count(a)==1,a;s=s.replace(a,b)
    gradle.write_text(s)
    src=ROOT/"app/src/main/java/jp/nekoasuka/studyocr/StudyOcrBridge.kt"
    s=src.read_text()
    for k in ("det","rec"):
        a=f"models/{k}/inference.onnx";b=f"models/{k}/inference.ort"
        assert s.count(a)==1;s=s.replace(a,b)
    src.write_text(s)
    (ROOT/"runtime-model-manifest.json").write_text(json.dumps(manifest,indent=2))
    verify()
def verify():
    manifest=json.loads((ROOT/"runtime-model-manifest.json").read_text())
    with zipfile.ZipFile(ROOT/"app/libs/ppocr-sdk-ort.aar") as z:
        for p,h in manifest["converted"].items():assert sha(z.read(f"assets/models/{p}"))==h,p
        assert not any(p.startswith("assets/models/") and p.endswith(".onnx") for p in z.namelist())
    print("PASS: original SHA-256 verified before conversion, derived FP32 model manifest verified.")
def inspect(apk,abi,out):
    manifest=json.loads((ROOT/"runtime-model-manifest.json").read_text())
    with zipfile.ZipFile(apk) as z:
        assert z.testzip() is None
        for p,h in manifest["converted"].items():assert sha(z.read(f"assets/models/{p}"))==h,p
        assert not any(p.startswith("assets/models/") and p.endswith(".onnx") for p in z.namelist())
        natives={i.filename:i.file_size for i in z.infolist() if i.filename.startswith("lib/") and i.filename.endswith(".so")}
        assert {p.split("/")[1] for p in natives}=={abi},natives
        for name in ("libonnxruntime.so","libonnxruntime4j_jni.so","libopencv_java4.so","libc++_shared.so"):
            assert f"lib/{abi}/{name}" in natives
        assert all(z.getinfo(p).compress_type==zipfile.ZIP_STORED for p in natives)
        assert not any(n.lower().endswith((".p12",".jks",".keystore")) for n in z.namelist())
        result={"abi":abi,"apk_bytes":apk.stat().st_size,"native":natives,"compressed_model_bytes":sum(i.compress_size for i in z.infolist() if i.filename.startswith("assets/models/")),"sha256":sha(apk.read_bytes())}
    out.write_text(json.dumps(result,indent=2));print(result)
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("out",type=pathlib.Path)
    a=s.add_parser("patch");a.add_argument("abi");a.add_argument("models",type=pathlib.Path);a.add_argument("native",type=pathlib.Path)
    s.add_parser("verify")
    a=s.add_parser("inspect");a.add_argument("apk",type=pathlib.Path);a.add_argument("abi");a.add_argument("out",type=pathlib.Path)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.out)
    elif a.cmd=="patch":patch(a.abi,a.models,a.native)
    elif a.cmd=="verify":verify()
    else:inspect(a.apk,a.abi,a.out)
if __name__=="__main__":main()
