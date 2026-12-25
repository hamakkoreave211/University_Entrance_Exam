"""Inspect actual ZIP entries in the compiled Android application."""
import sys, hashlib, zipfile, pathlib
apk=pathlib.Path(sys.argv[1])
checks = {
    "assets/models/det/inference.onnx":"d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    "assets/models/rec/inference.onnx":"5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    "assets/models/rec/inference.yml":"ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
}
with zipfile.ZipFile(apk) as z:
    assert z.testzip() is None, "ZIP integrity failed"
    for name, expected in checks.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==expected, name
    html=z.read("assets/index.html").decode()
    assert "study-ocr.js" in html and "PP-OCRv6 small" in html and "tesseract" not in html.lower()
    assert z.read("assets/study-ocr.js")==pathlib.Path("app/src/main/assets/study-ocr.js").read_bytes()
    expected_abi = sys.argv[2]
    assert expected_abi in ("arm64-v8a","armeabi-v7a","x86_64")
    abis = {n.split("/")[1] for n in z.namelist() if n.startswith("lib/") and n.endswith(".so")}
    assert abis == {expected_abi}, abis
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist() if i.filename.startswith("lib/") and i.filename.endswith(".so")), "Native libraries must load directly without extraction"
    for abi in (expected_abi,):
        for lib in ("onnxruntime","opencv_java4"):
            assert f"lib/{abi}/lib{lib}.so" in z.namelist(), f"{abi}/{lib}"
    assert any(n.startswith("classes") and n.endswith(".dex") for n in z.namelist())
    assert not any(n.lower().endswith((".p12",".jks",".keystore")) for n in z.namelist())
print("PASS: APK ZIP, pinned model bytes, compiled DEX, single-ABI direct-load inference libraries, OCR HTML and JS, no signing-key files")
