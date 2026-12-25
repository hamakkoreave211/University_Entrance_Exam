"""Android emulator-only persistence control: wait, restart, self-update, candidate-update.
Use synthetic seed/state only. Never run on a physical device or user data.
"""
import hashlib,json,pathlib,subprocess,sys,time,urllib.request
import websocket
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/'tests'))
import test_webview_cdp as d
PACKAGE=d.PACKAGE
EXPECTED={'origin':'https://appassets.androidplatform.net','local_marker':True,'local_actual':True,'indexed_marker':True,'indexed_actual':True,'boot_actual':True,'problem_data_intact':True}
MARK='__SYNTHETIC_STORAGE_CONTROL_20261225__'
SETUP="""(async()=>{try{
 const marker='__SYNTHETIC_STORAGE_CONTROL_20261225__',key='neko_exam_master_v1';
 const restored=await window.examBootState,db=restored.db;
 const q=await new Promise((ok,no)=>{const r=db.transaction('data').objectStore('data').get(key);r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)});
 const value=q||JSON.parse(document.getElementById('exam-ledger-data').textContent);
 if(!value?.subjects||value.format!=='ネコ飛鳥流大学受験マスター')throw Error('missing seed/state');
 const data=JSON.parse(JSON.stringify(value));data.handover=String(data.handover||'')+'\\n'+marker;
 // Mark the actual app storage record plus separate generic keys, with synthetic data only.
 const tx=db.transaction('data','readwrite');
 tx.objectStore('data').put(data,key);tx.objectStore('data').put({marker},marker);
 await new Promise((ok,no)=>{tx.oncomplete=ok;tx.onerror=()=>no(tx.error);tx.onabort=()=>no(tx.error)});
 localStorage.setItem(key,JSON.stringify(data));localStorage.setItem(marker,marker);
 const bytes=new TextEncoder().encode(JSON.stringify(data.subjects));
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
 window.__storageControl={ok:true,subjects_hash:hash};
 }catch(e){window.__storageControl={error:String(e)}}})()"""
READ="""(async()=>{try{
 const marker='__SYNTHETIC_STORAGE_CONTROL_20261225__',key='neko_exam_master_v1';
 const restored=await window.examBootState,db=restored.db;
 const get=k=>new Promise((ok,no)=>{const r=db.transaction('data').objectStore('data').get(k);r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)});
 const actual=await get(key),generic=await get(marker);
 const raw=localStorage.getItem(key),local=raw?JSON.parse(raw):null;
 const hash=async data=>data?.subjects?Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify(data.subjects)))),x=>x.toString(16).padStart(2,'0')).join(''):null;
 window.__storageControl={origin:location.origin,local_marker:localStorage.getItem(marker)===marker,local_actual:!!local?.handover?.includes(marker),indexed_marker:generic?.marker===marker,indexed_actual:!!actual?.handover?.includes(marker),boot_actual:!!restored.old?.handover?.includes(marker),local_subjects_hash:await hash(local),indexed_subjects_hash:await hash(actual)};
 }catch(e){window.__storageControl={error:String(e)}}})()"""

def connect():
    d.adb('shell','am','start','-W','-n',PACKAGE+'/.MainActivity')
    end=time.monotonic()+100
    while time.monotonic()<end:
        p=None
        try:
            pid=d.adb('shell','pidof','-s',PACKAGE)
            if not pid:raise RuntimeError('process not started')
            d.adb('forward',f'tcp:{d.PORT}',f'localabstract:webview_devtools_remote_{pid}')
            with urllib.request.urlopen(f'http://127.0.0.1:{d.PORT}/json',timeout=3) as r:
                target=next(x for x in json.load(r) if x.get('type')=='page' and 'appassets.androidplatform.net' in x.get('url',''))
            p=d.Page(target['webSocketDebuggerUrl'])
            while time.monotonic()<end:
                if p.evaluate("window.examBootReady===true && !!window.StudyOcr && location.origin==='https://appassets.androidplatform.net'"):return p
                time.sleep(.3)
        except (OSError,RuntimeError,StopIteration,ValueError,subprocess.CalledProcessError,websocket.WebSocketException):
            time.sleep(1)
        finally:
            # Returned connections stay open; failed connections are closed below.
            pass
        if p:
            try:p.close()
            except Exception:pass
    raise AssertionError('Master not ready')

def evaluate(p,code):
    p.evaluate('window.__storageControl=null')
    p.evaluate(code+'; true')
    end=time.monotonic()+30
    while time.monotonic()<end:
        v=p.evaluate('window.__storageControl')
        if v is not None:return v
        time.sleep(.25)
    raise AssertionError('Storage probe timed out')

def close(p):
    if p:p.close()
    subprocess.run(['adb','forward','--remove',f'tcp:{d.PORT}'],check=False)

def cold_stop():
    # Give background Chromium storage commit time, then force-stop. Deliberately
    # verify persistence by reopening the *same* installed APK before changing it.
    d.adb('shell','input','keyevent','KEYCODE_HOME')
    time.sleep(8)
    d.adb('shell','am','force-stop',PACKAGE)

def probe(name,report,subject_hash,out,boot=True):
    p=connect()
    try:
        v=evaluate(p,READ)
        v['problem_data_intact']=v.get('local_subjects_hash')==subject_hash and v.get('indexed_subjects_hash')==subject_hash
        # window.examBootState.old snapshots the record from the initial boot,
        # so only evaluate boot_actual after a reopen, not the original write.
        expected={k:x for k,x in EXPECTED.items() if boot or k!='boot_actual'}
        v['pass']=all(v.get(k)==x for k,x in expected.items())
        report['stages'][name]=v
        out.write_text(json.dumps(report,indent=2,ensure_ascii=False));print(name,v,flush=True)
        assert v['pass'],f'{name}: {v}'
    finally:close(p)

def main(base,candidate,out):
    # Guard against accidental physical-device use. CI uses x86_64 emulator.
    assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
    assert d.adb('shell','getprop','ro.product.cpu.abi')=='x86_64'
    report={'pass':False,'scope':'synthetic Android x86_64 emulator only','stages':{}}
    try:
        subprocess.run(['adb','uninstall',PACKAGE],check=False)
        d.adb('install',str(base))
        p=connect()
        try:
            v=evaluate(p,SETUP)
            assert v.get('ok') and v.get('subjects_hash'),v
            subject_hash=v['subjects_hash']
            # Wait for asynchronous localStorage batching while WebView is alive.
            time.sleep(12)
            report['stages']['write']=v
        finally:close(p)
        probe('before_first_restart',report,subject_hash,out,boot=False)
        cold_stop()
        probe('baseline_cold_restart',report,subject_hash,out)
        cold_stop()
        d.adb('install','-r',str(base))
        probe('same_apk_reinstall_control',report,subject_hash,out)
        cold_stop()
        d.adb('install','-r',str(candidate))
        probe('candidate_in_place_update',report,subject_hash,out)
        cold_stop()
        probe('candidate_cold_restart',report,subject_hash,out)
        report['pass']=True
    except BaseException as e:
        report['failure']=str(e);raise
    finally:
        out.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        subprocess.run(['adb','shell','am','force-stop',PACKAGE],check=False)

if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
