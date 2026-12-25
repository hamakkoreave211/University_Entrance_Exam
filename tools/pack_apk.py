"""Experimental, bit-exact model storage layer using the original FP32 ONNX bytes."""
import hashlib, pathlib, sys, zipfile, tempfile, json
from pack_model import pack, unpack
ROOT=pathlib.Path.cwd()
SDK=ROOT/"app/libs/ppocr-sdk-release.aar"
CAND=SDK.with_name("ppocr-sdk-lossless.aar")
PINS={
 "det/inference.onnx":"d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
 "rec/inference.onnx":"5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
 "rec/inference.yml":"ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
}
def sha(b):return hashlib.sha256(b).hexdigest()
def prepare():
    p=ROOT/"tools/prepare_ppocr.py";s=p.read_text()
    marker='    assets=sdk/"ppocr-sdk/src/main/assets/models"'
    assert s.count(marker)==1
    injected='''    java=sdk/"ppocr-sdk/src/main/java/com/paddle/ocr"
    decoder=ROOT/"tools/ModelByteShuffle.java"
    shutil.copyfile(decoder,java/"util/ModelByteShuffle.java")
    manager=java/"engine/ORTSessionManager.kt"
    code=manager.read_text()
    old="context.assets.open(assetPath).use { it.readBytes() }"
    new="context.assets.open(assetPath).use { if (assetPath.endsWith(\\\".bps\\\")) com.paddle.ocr.util.ModelByteShuffle.decode(it) else it.readBytes() }"
    assert code.count(old)==1
    manager.write_text(code.replace(old,new))
'''
    p.write_text(s.replace(marker,injected+marker))
def verify():
    with zipfile.ZipFile(SDK) as z,zipfile.ZipFile(CAND) as c:
        for path,h in PINS.items():
            key="assets/models/"+path
            assert sha(z.read(key))==h,key
            if path.endswith(".onnx"):
                assert key not in c.namelist()
                assert sha(unpack(c.read(key+".bps")))==h,key
            else:assert sha(c.read(key))==h,key
    print("PASS: candidate model assets reconstruct exactly to pinned official FP32 ONNX and dictionary SHA-256")
def candidate():
    with zipfile.ZipFile(SDK) as z,zipfile.ZipFile(CAND,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as c,tempfile.TemporaryDirectory() as temp:
        for item in z.infolist():
            name=item.filename
            data=z.read(name)
            if name.startswith("assets/models/") and name.endswith(".onnx"):
                path=name.removeprefix("assets/models/")
                assert sha(data)==PINS[path],name
                local=pathlib.Path(temp)/"inference.onnx";local.write_bytes(data)
                payload=pack(local)
                assert unpack(payload)==data
                c.writestr(name+".bps",payload)
            else:c.writestr(item,data)
    verify()
    gradle=ROOT/"app/build.gradle";s=gradle.read_text()
    for a,b in [
        ("rootProject.file('tools/prepare_ppocr.py').absolutePath, '--verify'","rootProject.file('tools/pack_apk.py').absolutePath, 'verify'"),
        ("implementation files('libs/ppocr-sdk-release.aar')","implementation files('libs/ppocr-sdk-lossless.aar')"),
        ("versionCode 4","versionCode 5"),("versionName '1.0.3'","versionName '1.0.4'")]:
        assert s.count(a)==1,a;s=s.replace(a,b)
    gradle.write_text(s)
    src=ROOT/"app/src/main/java/jp/nekoasuka/studyocr/StudyOcrBridge.kt";s=src.read_text()
    for kind in ("det","rec"):
        a=f"models/{kind}/inference.onnx";assert s.count(a)==1;s=s.replace(a,a+".bps")
    src.write_text(s)
def inspect(apk,abi,out):
    with zipfile.ZipFile(apk) as z:
        assert z.testzip() is None
        for path,h in PINS.items():
            name="assets/models/"+path
            if path.endswith(".onnx"):
                assert name not in z.namelist()
                assert sha(unpack(z.read(name+".bps")))==h
            else:assert sha(z.read(name))==h
        natives={i.filename:i.file_size for i in z.infolist() if i.filename.startswith("lib/") and i.filename.endswith(".so")}
        assert {p.split("/")[1] for p in natives}=={abi}
        assert not any(n.lower().endswith((".p12",".jks",".keystore")) for n in z.namelist())
        assert all(z.getinfo(p).compress_type==zipfile.ZIP_STORED for p in natives)
        result={"abi":abi,"apk_bytes":apk.stat().st_size,"native":natives,"compressed_model_bytes":sum(i.compress_size for i in z.infolist() if i.filename.startswith("assets/models/")),"sha256":sha(apk.read_bytes()),"restored_original_sha256":PINS}
    out.write_text(json.dumps(result,indent=2));print(result)
if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="candidate":candidate()
    elif sys.argv[1]=="verify":verify()
    elif sys.argv[1]=="inspect":inspect(pathlib.Path(sys.argv[2]),sys.argv[3],pathlib.Path(sys.argv[4]))
    else:raise SystemExit("prepare | candidate | verify | inspect APK ABI OUT")
