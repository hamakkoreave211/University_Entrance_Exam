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
native = html.replace(head, head + '<script src="native-bridge.js"></script>', 1).replace(sw, 'if(!window.ExamNative && "serviceWorker" in navigator && location.protocol==="https:"){', 1)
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
