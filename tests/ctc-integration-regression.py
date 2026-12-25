"""Full Android OCR pipeline baseline/candidate comparison using synthetic canvas pages."""
import json, pathlib, sys, time, statistics
sys.path.insert(0,str(pathlib.Path(__file__).parent))
# Original CDP driver is unchanged except this runner supplies multiple canvases.
import test_webview_cdp as driver
import subprocess,urllib.request,websocket
CASES=[
 ["85/100"],["98/100","合格"],["数学","二次方程式"],["物理","運動方程式"],
 ["英語","The result depends on x."],["x²+2x+1=0"],["F=ma","E=mc²"],
 ["次の問いに答えよ。","第1問（2）"],["選択肢 A B C D"],["72.5点","配点 100点"],
 ["2026/12/25","京都大学 理学部"],["日本語・English 123"],["1/3 + 2/5 = 11/15"],
 ["単振動の周期","重力加速度 9.8 m/s²"],["sin θ + cos θ"],["2026年12月25日","学習記録"],
 ["答案用紙","問1","解答 ①"],["TOEIC 800","English grammar"],["ABCD 0123456789"],
 ["判定：合格","正解と解説","得点 85 点"],
 ["∫ x dx = x²/2 + C","0 ≤ x ≤ 1"],
 ["lim x→0 sin(x)/x = 1"],
 ["二条城・上賀茂神社","京都市上京区"],
 ["力学的エネルギー保存則","1/2 mv² + mgh = E"],
 ["Let f(x) = x³ − 3x.","Find the derivative."],
 ["問3（ア）（イ）（ウ）","答え：②"],
 ["漢字の読み方","鬱・薔薇・麗・繋"],
 ["採点結果","得点 93.5 / 100","改善点：符号に注意"],
 ["A B C D E F G","abcdefg 0123456789"],
 ["平行四辺形 ABCD","∠ABC = 60°"],
 ["せんたくし ひらがな カタカナ"],
 ["There is no such thing as a free lunch."],
 ["水素イオン濃度 pH = 7","Na⁺ + Cl⁻"],
 ["進捗率 76.2%","2026年12月25日"],
 ["数学・物理・化学・英語","学習時間 3時間15分"],
 ["x = (−b ± √(b²−4ac)) / 2a"],
 ["数学 重要例題","x² + 3x + 2 = 0"],["京都大学 理学部","2026年12月25日"],
 ["運動量保存則","mv = Mv′"],["英語の学習","The result follows."],
 ["回答用紙 第3問","85/100点"],["単振り子","T = 2π√(l/g)"],
]
def run(apk,out):
    driver.adb("install","-r",str(apk))
    driver.adb("shell","pm","clear",driver.PACKAGE) # test emulator only; reset cache for each build
    driver.adb("shell","am","force-stop",driver.PACKAGE)
    start=time.monotonic()
    driver.adb("shell","am","start","-W","-n",driver.PACKAGE+"/.MainActivity")
    conn=None
    try:
        end=time.monotonic()+90
        while time.monotonic()<end:
            try:
                pid=driver.adb("shell","pidof","-s",driver.PACKAGE)
                driver.adb("forward",f"tcp:{driver.PORT}",f"localabstract:webview_devtools_remote_{pid}")
                with urllib.request.urlopen(f"http://127.0.0.1:{driver.PORT}/json",timeout=2) as r:
                    page=next(x for x in json.load(r) if x.get("type")=="page" and "appassets.androidplatform.net" in x.get("url",""))
                conn=driver.Page(page["webSocketDebuggerUrl"]);break
            except (OSError,RuntimeError,StopIteration,subprocess.CalledProcessError,ValueError,websocket.WebSocketException):time.sleep(1)
        assert conn
        end=time.monotonic()+90
        while time.monotonic()<end:
            if conn.evaluate("window.examBootReady===true && !!window.StudyOcr"):break
            time.sleep(.25)
        else:raise AssertionError("Master not ready")
        ready=round((time.monotonic()-start)*1000)
        results=[]
        for i,rows in enumerate(CASES):
            payload=json.dumps(rows,ensure_ascii=False)
            code="""(function(){window.__ocrCase=null;const lines=PAYLOAD;const c=document.createElement('canvas');c.width=1280;c.height=100+lines.length*100;const x=c.getContext('2d');x.fillStyle='white';x.fillRect(0,0,c.width,c.height);x.fillStyle='INK';x.font='FONT SIZEpx sans-serif';ROTATE;for(let i=0;i<lines.length;i++)x.fillText(lines[i],42,88+i*100);window.StudyOcr.recognize(c).then(r=>window.__ocrCase={ok:true,engine:r.engine,text:r.text,lines:r.lines,ctcNativeRuns:r.ctcNativeRuns}).catch(e=>window.__ocrCase={ok:false,error:String(e)});return true;})()"""
            code=code.replace("PAYLOAD",payload).replace("FONT","bold" if i%2==0 else "normal").replace("SIZE", "36" if i>=20 and i%3==0 else "52").replace("INK", "#626262" if i>=20 and i%4==0 else "black").replace("ROTATE","x.translate(12,12);x.rotate(0.015)" if i%3==1 else "")
            if i>=36:
                # Explicitly exercise the exact JPEG byte path used by the 16MB
                # PNG fallback, using the same deterministic rendered test page.
                old="window.StudyOcr.recognize(c)"
                jpeg="""new Promise((resolve,reject)=>{c.toBlob(blob=>{if(!blob)return reject(Error('JPEG failed'));const rd=new FileReader();rd.onerror=()=>reject(Error('JPEG read failed'));rd.onload=()=>{const port=window.StudyOcrPort,previous=port.onmessage,id='jpeg-'+Date.now();let timer;const done=()=>{clearTimeout(timer);port.onmessage=previous;};timer=setTimeout(()=>{done();reject(Error('JPEG timeout'));},120000);port.onmessage=e=>{let m;try{m=JSON.parse(e.data)}catch(_){return}if(m.id!==id){previous?.(e);return}done();m.ok?resolve(m.value):reject(Error(m.error));};try{port.postMessage(JSON.stringify({id,op:'recognize',data:String(rd.result).split(',')[1]}));}catch(e){done();reject(e);}};rd.readAsDataURL(blob);},'image/jpeg',.92);})"""
                assert old in code;code=code.replace(old,jpeg)
            t=time.monotonic();conn.evaluate(code)
            until=time.monotonic()+150
            while time.monotonic()<until:
                result=conn.evaluate("window.__ocrCase")
                if result:break
                time.sleep(.20)
            else:raise AssertionError(f"OCR timed out case {i}")
            assert result.get("ok") and result.get("engine")=="PP-OCRv6 small",result
            assert isinstance(result.get("text"),str),result
            result["elapsed_ms"]=round((time.monotonic()-t)*1000);result["input"]=rows;result["codec"]="jpeg" if i>=36 else "png/default"
            results.append(result);print(i,result["text"],result["elapsed_ms"],flush=True)
        assert "85/100" in "".join(results[0]["text"].split()),results[0]
        # Also inspect private app data in debug build; only generated data is present.
        try: data_kib=int(driver.adb("shell","run-as",driver.PACKAGE,"du","-sk",".").split()[0])
        except Exception:data_kib=None
        out.write_text(json.dumps({"ready_ms":ready,"app_data_kib":data_kib,"apk_bytes":apk.stat().st_size,"cases":results,"warm_median_ms":statistics.median(r["elapsed_ms"] for r in results[1:])},ensure_ascii=False,indent=2))
    finally:
        if conn:conn.close()
        subprocess.run(["adb","forward","--remove",f"tcp:{driver.PORT}"],check=False)
        subprocess.run(["adb","shell","am","force-stop",driver.PACKAGE],check=False)
def compare(a,b,out):
    x=json.loads(a.read_text());y=json.loads(b.read_text())
    assert len(x["cases"])==len(y["cases"])==len(CASES)
    diffs=[{"case":i,"baseline":u["text"],"candidate":v["text"]} for i,(u,v) in enumerate(zip(x["cases"],y["cases"])) if u["text"]!=v["text"]]
    confidence_delta=0.0;line_diff=[]
    for i,(u,v) in enumerate(zip(x["cases"],y["cases"])):
        if [l["text"] for l in u["lines"]]!=[l["text"] for l in v["lines"]]:line_diff.append(i)
        else:
            for p,q in zip(u["lines"],v["lines"]):confidence_delta=max(confidence_delta,abs(float(p["confidence"])-float(q["confidence"])))
    result={"jpeg_cases":6,"line_differences":line_diff,"max_confidence_delta":confidence_delta,"total":len(CASES),"identical":len(CASES)-len(diffs),"differences":diffs,"baseline_size":x["apk_bytes"],"candidate_size":y["apk_bytes"],"baseline_warm_median_ms":x["warm_median_ms"],"candidate_warm_median_ms":y["warm_median_ms"],"baseline_ready_ms":x["ready_ms"],"candidate_ready_ms":y["ready_ms"],"baseline_app_data_kib":x["app_data_kib"],"candidate_app_data_kib":y["app_data_kib"],"candidate_cold_ocr_ms":y["cases"][0]["elapsed_ms"]}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    assert not diffs and not line_diff and confidence_delta<=1e-6,result
    print(result)
if __name__=="__main__":
    if sys.argv[1]=="run":run(pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]))
    elif sys.argv[1]=="compare":compare(*map(pathlib.Path,sys.argv[2:5]))
    else:raise SystemExit("run APK OUT | compare BASE CAND OUT")
