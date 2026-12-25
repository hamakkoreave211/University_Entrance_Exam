"""Device-side smoke test: minified debug app via its WebView DevTools socket.
Synthetic test only; no learner data. Measures app readiness and OCR round trip.
"""
import json, pathlib, subprocess, sys, time, urllib.request
import websocket

PACKAGE = "jp.nekoasuka.universityexam"
APK = pathlib.Path("app/build/outputs/apk/debug/app-debug.apk")
PORT = 9223

def adb(*args):
    return subprocess.check_output(["adb", *args], text=True).strip()

class Page:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=15, suppress_origin=True)
        self.seq = 0

    def evaluate(self, expression):
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": "Runtime.evaluate",
            "params": {"expression": expression, "returnByValue": True}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.seq:
                if "error" in msg or "exceptionDetails" in msg.get("result", {}):
                    raise RuntimeError("WebView evaluation failed")
                return msg["result"]["result"].get("value")

    def close(self):
        self.ws.close()

def main():
    print(adb("install", "-r", str(APK)))
    adb("shell", "am", "force-stop", PACKAGE)
    start = time.monotonic()
    print(adb("shell", "am", "start", "-W", "-n", PACKAGE + "/.MainActivity"))
    conn = None
    try:
        end = time.monotonic() + 90
        while time.monotonic() < end:
            try:
                pid = adb("shell", "pidof", "-s", PACKAGE)
                if not pid:
                    raise RuntimeError("waiting for app process")
                adb("forward", f"tcp:{PORT}", f"localabstract:webview_devtools_remote_{pid}")
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2) as response:
                    targets = json.load(response)
                page = next(x for x in targets if x.get("type") == "page" and "appassets.androidplatform.net" in x.get("url",""))
                conn = Page(page["webSocketDebuggerUrl"])
                break
            except (OSError, RuntimeError, StopIteration, subprocess.CalledProcessError, ValueError, websocket.WebSocketException):
                time.sleep(1)
        assert conn, "WebView debug socket not available"
        end = time.monotonic() + 90
        while time.monotonic() < end:
            if conn.evaluate("window.examBootReady===true && !!window.StudyOcr && location.origin==='https://appassets.androidplatform.net'"):
                break
            time.sleep(.25)
        else:
            raise AssertionError("Master and native bridge not ready")
        ready_ms = round((time.monotonic()-start)*1000)
        ocr_start = time.monotonic()
        conn.evaluate("""(function(){window.__ocrSmoke=null;const c=document.createElement('canvas');c.width=720;c.height=160;const x=c.getContext('2d');x.fillStyle='white';x.fillRect(0,0,720,160);x.fillStyle='black';x.font='bold 72px sans-serif';x.fillText('85/100',35,108);window.StudyOcr.recognize(c).then(r=>window.__ocrSmoke={ok:true,engine:r.engine,text:r.text}).catch(e=>window.__ocrSmoke={ok:false,error:String(e)});return true;})()""")
        end = time.monotonic()+260
        while time.monotonic() < end:
            result = conn.evaluate("window.__ocrSmoke")
            if result:
                break
            time.sleep(.25)
        else:
            raise AssertionError("OCR timed out")
        assert result.get("ok") and result.get("engine") == "PP-OCRv6 small", result
        assert "85/100" in "".join(result.get("text","").split()), result
        metrics = {"emulator": "Android 34 x86_64 minified debug", "master_ready_ms": ready_ms,
                   "ocr_synthetic_round_trip_ms": round((time.monotonic()-ocr_start)*1000), "test": "PASS"}
        pathlib.Path("exam-performance.txt").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")
        print(metrics)
    finally:
        if conn: conn.close()
        subprocess.run(["adb", "forward", "--remove", f"tcp:{PORT}"], check=False)
        subprocess.run(["adb","shell","am","force-stop",PACKAGE], check=False)

if __name__ == "__main__":
    main()
