"""Combine pinned, reduced Android runtimes and bit-exact FP32 ORT model storage.
Isolated candidate only; no release signing or user data.
"""
import json, pathlib, sys, tempfile, zipfile
from runtime_lab import ROOT, sha, patch as runtime_patch, rewzip
from fast_group_pack import pack, restore

def prepare():
    path=ROOT/'tools/prepare_ppocr.py'
    s=path.read_text()
    anchor='    assets=sdk/"ppocr-sdk/src/main/assets/models"'
    assert s.count(anchor)==1
    code='''    java=sdk/"ppocr-sdk/src/main/java/com/paddle/ocr"
    shutil.copyfile(ROOT/"tools/ModelEntropy.java",java/"util/ModelEntropy.java")
    manager=java/"engine/ORTSessionManager.kt"
    original=manager.read_text()
    old="context.assets.open(assetPath).use { it.readBytes() }"
    new='context.assets.open(assetPath).use { if (assetPath.endsWith(".bpe")) com.paddle.ocr.util.ModelEntropy.decode(it) else it.readBytes() }'
    assert original.count(old)==1
    assert hashlib.sha256(manager.read_bytes()).hexdigest()=="edc1b780d5277bcef93d052f3f1bddcad49830dcfa0a3b13ae63e18300e6f394"
    top=ROOT/"tools/ctc_top1"
    manager.write_bytes((top/"ORTSessionManager.kt").read_bytes())
    for name,digest in (("engine/RecognitionEngine.kt","00e683a56ec2741a0daca0ff8f2ceb001ae690f30e03dc6118cd49828b747396"),("postprocess/CTCDecoder.kt","ae5ee6c3bd3e5993e80f20f2e35e90c7b50801d0b84fd9caff74966af4337a1f")):
        target=java/name
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest,name
        target.write_bytes((top/target.name).read_bytes())
    helper=sdk/"ppocr-sdk/src/main/java/ai/onnxruntime"
    helper.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(top/"ExactTop1.java",helper/"ExactTop1.java")
    settings=sdk/"settings.gradle.kts"
    lines=settings.read_text().splitlines(keepends=True)
    assert sum("https://maven.aliyun.com/repository/" in line for line in lines)==5
    settings.write_text("".join(line for line in lines if "https://maven.aliyun.com/repository/" not in line))
'''
    path.write_text(s.replace(anchor,code+anchor))

def patch(abi,models,native):
    runtime_patch(abi,models,native)
    p=ROOT/'app/libs/ppocr-sdk-ort.aar'
    manifest=json.loads((ROOT/'runtime-model-manifest.json').read_text())
    replacements={}; packed={}
    with zipfile.ZipFile(p) as z, tempfile.TemporaryDirectory() as t:
        for name,digest in manifest['converted'].items():
            key='assets/models/'+name
            raw=z.read(key); assert sha(raw)==digest
            if name.endswith('.ort'):
                f=pathlib.Path(t)/'inference.ort';f.write_bytes(raw)
                payload,counts,gain=pack(f);assert restore(payload)==raw
                replacements[key+'.bpe']=payload
                packed[name]={'sha256':sha(payload),'restored_sha256':digest,'modes':counts}
    c=p.with_name('ppocr-sdk-combined.aar')
    rewzip(p,c,replacements,lambda n:n.startswith('assets/models/') and n.endswith('.ort'))
    (ROOT/'combined-model-manifest.json').write_text(json.dumps({'runtime':manifest,'packed':packed},indent=2))
    g=ROOT/'app/build.gradle';s=g.read_text()
    for a,b in [
        ("rootProject.file('tools/runtime_lab.py').absolutePath, 'verify'","rootProject.file('tools/combined_lab.py').absolutePath, 'verify'"),
        ("implementation files('libs/ppocr-sdk-ort.aar')","implementation files('libs/ppocr-sdk-combined.aar')"),
        ('versionCode 4','versionCode 5'),("versionName '1.0.3'","versionName '1.0.4'")]:
        assert s.count(a)==1,a;s=s.replace(a,b)
    g.write_text(s)
    p=ROOT/'app/src/main/java/jp/nekoasuka/studyocr/StudyOcrBridge.kt';s=p.read_text()
    for k in ('det','rec'):
        a=f'models/{k}/inference.ort';assert s.count(a)==1;s=s.replace(a,a+'.bpe')
    assert s.count('.put("elapsedMs", output.totalTimeMs)')==1
    s=s.replace('.put("elapsedMs", output.totalTimeMs)', '.put("elapsedMs", output.totalTimeMs).put("ctcNativeRuns", ai.onnxruntime.ExactTop1.getNativeRuns())')
    p.write_text(s)
    verify()

def verify_archive(archive):
    m=json.loads((ROOT/'combined-model-manifest.json').read_text())
    with zipfile.ZipFile(archive) as z:
        for name,digest in m['runtime']['converted'].items():
            key='assets/models/'+name
            if name.endswith('.ort'):
                assert key not in z.namelist()
                data=z.read(key+'.bpe');assert sha(data)==m['packed'][name]['sha256']
                assert sha(restore(data))==digest
            else:assert sha(z.read(key))==digest
        assert not any(n.startswith('assets/models/') and n.endswith(('.onnx','.ort')) for n in z.namelist())
    return m

def verify():
    verify_archive(ROOT/'app/libs/ppocr-sdk-combined.aar')
    print('PASS: original pinned model converted to FP32 ORT; compressed bytes restore to exact converted model SHA')

def inspect(apk,abi,out):
    m=verify_archive(apk)
    with zipfile.ZipFile(apk) as z:
        assert z.testzip() is None
        native={i.filename:i.file_size for i in z.infolist() if i.filename.startswith('lib/') and i.filename.endswith('.so')}
        assert {n.split('/')[1] for n in native}=={abi}
        assert all(z.getinfo(n).compress_type==zipfile.ZIP_STORED for n in native)
        assert not any(n.endswith(('.p12','.jks','.keystore')) for n in z.namelist())
        assert f'lib/{abi}/libopencv_java4.so' in native and f'lib/{abi}/libonnxruntime.so' in native
        result={'abi':abi,'apk_bytes':apk.stat().st_size,'native':native,'compressed_model_bytes':sum(i.compress_size for i in z.infolist() if i.filename.startswith('assets/models/')),'sha256':sha(apk.read_bytes()),'manifest':m}
    out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='manifest'})
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='patch':patch(sys.argv[2],pathlib.Path(sys.argv[3]),pathlib.Path(sys.argv[4]))
    elif cmd=='verify':verify()
    elif cmd=='inspect':inspect(pathlib.Path(sys.argv[2]),sys.argv[3],pathlib.Path(sys.argv[4]))
    else:raise SystemExit('prepare | patch ABI MODELS NATIVES | verify | inspect APK ABI OUT')

