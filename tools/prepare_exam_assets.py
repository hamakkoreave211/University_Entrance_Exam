"""Generate Android-only assets without modifying the formal HTML or browser PWA."""
from pathlib import Path
import hashlib
import shutil

root = Path(__file__).resolve().parents[1]
source = root / "index.html"
raw = source.read_bytes()
html = raw.decode("utf-8")
# Refuse unexpected source or duplicated hooks; update hooks deliberately if the master changes.
head = "<head><meta charset=\"utf-8\">"
sw = 'if("serviceWorker" in navigator && location.protocol==="https:"){'
assert html.count(head) == 1 and html.count(sw) == 1
# Native app assets are bundled and should never be shadowed by a PWA cache.
native = html.replace(head, head + '<script src="native-bridge.js"></script><script src="study-ocr.js"></script>', 1).replace(sw, 'if(!window.ExamNative && "serviceWorker" in navigator && location.protocol==="https:"){', 1)
# Keep browser/PWA master byte-for-byte unchanged; only Android uses PaddleOCR.
native = native.replace("OCRは無料のTesseract.jsを使用（初回は通信が必要）", "OCRはPP-OCRv6 smallを使用（端末内処理）")
native = native.replace("OCRエンジン・日本語辞書を読み込み中（初回は数分かかる場合があります）", "PP-OCRv6 smallを準備中")
import re
native, count = re.subn(r"workerPath:'https://cdn\.jsdelivr\.net/npm/tesseract\.js@5\.1\.1/dist/worker\.min\.js',corePath:'https://cdn\.jsdelivr\.net/npm/tesseract\.js-core@5\.1\.1',langPath:'https://tessdata\.projectnaptha\.com/4\.0\.0',", "", native)
assert count == 1
native, count = re.subn(r"^async function createExamOCR\(options=\{\}\)\{.*?\}$", "async function createExamOCR(options={}){await loadExamOCR();return window.StudyOcr.createWorker(options);}", native, flags=re.M)
assert count == 1
native, count = re.subn(r"^function loadExamOCR\(\)\{.*?\}$", "function loadExamOCR(){return window.StudyOcr?Promise.resolve():Promise.reject(Error('端末内OCRを利用できません。Android System WebViewを更新してください。'));}", native, flags=re.M)
assert count == 1 and "tesseract" not in native.lower()
# Runtime handover text, without touching the stored DB or source data.
handover = "state.handover=applyOfficialHandover(state.handover);"
note = "【Android OCR改修 1.0.1】教材画像・採点画像のOCRをPP-OCRv6 smallによる端末内処理に変更。原画像照合・手入力・既存保存形式を維持。"
assert native.count(handover) >= 1
native = native.replace(handover, handover + " {const n=" + repr(note) + ";if(!state.handover.includes(n))state.handover+='\\n'+n;}", 1)
assets = root / "app/src/main/assets"
assets.mkdir(parents=True, exist_ok=True)
(assets / "index.html").write_bytes(native.encode("utf-8"))
for name in ("icon-192.png", "icon-512.png", "manifest.webmanifest"):
    shutil.copyfile(root / name, assets / name)
drawable = root / "app/src/main/res/drawable-nodpi"
drawable.mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / "icon-192.png", drawable / "exam_icon.png")
assert source.read_bytes() == raw
print("Master source SHA256:", hashlib.sha256(raw).hexdigest())
