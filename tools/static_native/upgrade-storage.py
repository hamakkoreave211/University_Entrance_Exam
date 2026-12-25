"""Verify Android in-place update keeps WebView storage. Synthetic emulator data only."""
import json, pathlib, subprocess, sys, time, urllib.request
import websocket
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/"tests"))
import test_webview_cdp as d

def connect():
    d.adb("shell","am","start","-W","-n",d.PACKAGE+"/.MainActivity")
    end=time.monotonic()+90
    while time.monotonic()<end:
        try:
            pid=d.adb("shell","pidof","-s",d.PACKAGE)
            d.adb("forward",f"tcp:{d.PORT}",f"localabstract:webview_devtools_remote_{pid}")
            with urllib.request.urlopen(f"http://127.0.0.1:{d.PORT}/json",timeout=2) as r:
                target=next(x for x in json.load(r) if x.get("type")=="page" and "appassets.androidplatform.net" in x.get("url",""))
            p=d.Page(target["webSocketDebuggerUrl"])
            while time.monotonic()<end:
                if p.evaluate("window.examBootReady===true && !!window.StudyOcr"):return p
                time.sleep(.25)
            p.close()
        except (OSError,RuntimeError,StopIteration,ValueError,subprocess.CalledProcessError,websocket.WebSocketException):
            time.sleep(1)
    raise AssertionError("Master not ready")
def wait(p):
    end=time.monotonic()+30
    while time.monotonic()<end:
        data=p.evaluate("window.__upgradeProbe")
        if data is not None:return data
        time.sleep(.2)
    raise AssertionError("Storage probe timed out")
def close(p):
    if p:p.close()
    subprocess.run(["adb","forward","--remove",f"tcp:{d.PORT}"],check=False)
    d.adb("shell","am","force-stop",d.PACKAGE)

def main(base,candidate,out):
    # Uninstall only the synthetic emulator package before starting the test.
    subprocess.run(["adb","uninstall",d.PACKAGE],check=False)
    d.adb("install",str(base))
    p=None
    try:
        p=connect()
        p.evaluate("""(()=>{window.__upgradeProbe=null;localStorage.setItem('__exam_upgrade_probe','keep-20261225');const r=indexedDB.open('__exam_upgrade_probe',1);r.onupgradeneeded=()=>r.result.createObjectStore('answers');r.onerror=()=>window.__upgradeProbe={error:'open'};r.onsuccess=()=>{const db=r.result;const tx=db.transaction('answers','readwrite');tx.objectStore('answers').put({answer:'test',score:85},'synthetic');tx.oncomplete=()=>{db.close();window.__upgradeProbe={ok:true}};tx.onerror=()=>window.__upgradeProbe={error:'write'}};return true})()""")
        assert wait(p)=={"ok":True}
    finally:close(p)
    # No pm clear or uninstall between baseline and candidate installs.
    d.adb("install","-r",str(candidate))
    p=None
    try:
        p=connect()
        p.evaluate("""(()=>{window.__upgradeProbe=null;const ls=localStorage.getItem('__exam_upgrade_probe');const r=indexedDB.open('__exam_upgrade_probe',1);r.onerror=()=>window.__upgradeProbe={error:'open'};r.onupgradeneeded=()=>r.transaction.abort();r.onsuccess=()=>{const db=r.result;const q=db.transaction('answers','readonly').objectStore('answers').get('synthetic');q.onsuccess=()=>{window.__upgradeProbe={local:ls,record:q.result};db.close()};q.onerror=()=>window.__upgradeProbe={error:'read'}};return true})()""")
        result=wait(p)
        assert result=={"local":"keep-20261225","record":{"answer":"test","score":85}},result
        report={"pass":True,"package":d.PACKAGE,"storage":["localStorage","IndexedDB"],"scope":"synthetic markers; debug emulator in-place update only"}
        out.write_text(json.dumps(report,indent=2));print(report)
    finally:close(p)

if __name__=="__main__":main(*map(pathlib.Path,sys.argv[1:4]))
