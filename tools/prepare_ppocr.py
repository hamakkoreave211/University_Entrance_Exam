"""Build only the official PaddleOCR 3.7 Android SDK, with pinned small models."""
import hashlib, os, pathlib, shutil, subprocess, sys, tempfile, urllib.request, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = ROOT / ("android/app" if (ROOT / "android/app").is_dir() else "app")
TARGET = APP / "libs/ppocr-sdk-release.aar"
MODELS = [
    ("det", "PP-OCRv6_small_det_onnx", "28fe5895c24fd108c19eb3e8479f4ab385fbfc62", "inference.onnx", "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
    ("rec", "PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513", "inference.onnx", "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
    ("rec", "PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513", "inference.yml", "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
]

def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)

def verify(aar):
    with zipfile.ZipFile(aar) as z:
        for kind, _, _, file, expected in MODELS:
            data=z.read(f"assets/models/{kind}/{file}")
            if expected and hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError(f"{kind} model SHA-256 mismatch")
            if file.endswith(".yml") and (len(data)<10000 or b"PP-OCRv6_small_rec" not in data):
                raise ValueError("Unexpected recognition config")
        assert "classes.jar" in z.namelist()

if len(sys.argv)>1 and sys.argv[1]=="--verify":
    verify(TARGET)
    print("Official small detection/recognition model assets verified")
    sys.exit(0)
with tempfile.TemporaryDirectory(prefix="ppocr-build-") as temp:
    repo=pathlib.Path(temp)/"PaddleOCR"
    run("git","clone","--depth","1","--branch","v3.7.0","--filter=blob:none","--sparse","https://github.com/PaddlePaddle/PaddleOCR.git",str(repo))
    run("git","sparse-checkout","set","deploy/ppocr-android",cwd=repo)
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if not sha.startswith("b03f464"):
        raise RuntimeError("Unexpected official v3.7.0 commit")
    sdk=repo/"deploy/ppocr-android"
    settings=sdk/"settings.gradle.kts"
    lines=settings.read_text().splitlines(keepends=True)
    assert sum("https://maven.aliyun.com/repository/" in line for line in lines)==5
    settings.write_text("".join(line for line in lines if "https://maven.aliyun.com/repository/" not in line))
    assets=sdk/"ppocr-sdk/src/main/assets/models"
    if assets.exists(): shutil.rmtree(assets)
    for kind,model,revision,file,digest in MODELS:
        target=assets/kind/file
        target.parent.mkdir(parents=True,exist_ok=True)
        url=f"https://huggingface.co/PaddlePaddle/{model}/resolve/{revision}/{file}"
        local = os.environ.get("PPOCR_MODELS_DIR")
        if local:
            shutil.copyfile(pathlib.Path(local) / kind / file, target)
        else:
            with urllib.request.urlopen(url,timeout=120) as response, target.open("wb") as f:
                shutil.copyfileobj(response,f)
        if digest and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f"Unexpected SHA-256: {model}")
    run("bash","gradlew","--no-daemon",":ppocr-sdk:assembleRelease",cwd=sdk)
    result=sdk/"ppocr-sdk/build/outputs/aar/ppocr-sdk-release.aar"
    verify(result)
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(result,TARGET)
    print("Verified official PP-OCRv6 small AAR:", TARGET)
