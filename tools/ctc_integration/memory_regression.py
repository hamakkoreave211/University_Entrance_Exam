"""Controlled emulator OCR comparison: AB/BA, text+confidence, sampled main-process memory."""
import importlib.util,json,pathlib,re,statistics,subprocess,sys,threading,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/'tests'))
import test_webview_cdp as d
spec=importlib.util.spec_from_file_location('ocr_compare',pathlib.Path(__file__).resolve().parents[2]/'tests/ctc-integration-regression.py')
ocr=importlib.util.module_from_spec(spec);spec.loader.exec_module(ocr)
def sample(stop,results):
    while not stop.is_set():
        try:
            pid=d.adb('shell','pidof','-s',d.PACKAGE)
            if pid.isdigit():
                content=d.adb('shell','run-as',d.PACKAGE,'cat',f'/proc/{pid}/status')
                vals={k:int(v) for k,v in re.findall(r'^(VmRSS|VmHWM|VmSize):\s+(\d+)\s+kB',content,re.M)}
                if vals:results.append(vals)
        except (OSError,subprocess.CalledProcessError,ValueError):pass
        stop.wait(.35)
def one(apk,name):
    stop=threading.Event();data=[];monitor=threading.Thread(target=sample,args=(stop,data),daemon=True);monitor.start()
    p=pathlib.Path(name+'.json')
    try:ocr.run(apk,p)
    finally:stop.set();monitor.join(timeout=5)
    m=json.loads(p.read_text())
    m['memory_samples']=len(data)
    m['peak_main_process_hwm_kib']=max((v.get('VmHWM',0) for v in data),default=0) or None
    m['peak_sampled_rss_kib']=max((v.get('VmRSS',0) for v in data),default=0) or None
    p.write_text(json.dumps(m,ensure_ascii=False,indent=2))
    return m
def compare(a,b):
    assert len(a['cases'])==len(b['cases'])
    diff=[];max_conf=0
    for i,(x,y) in enumerate(zip(a['cases'],b['cases'])):
        xl,yl=x['lines'],y['lines']
        if x['text']!=y['text'] or [v['text'] for v in xl]!=[v['text'] for v in yl]:diff.append(i);continue
        for p,q in zip(xl,yl):max_conf=max(max_conf,abs(float(p['confidence'])-float(q['confidence'])))
    return {'cases':len(a['cases']),'text_differences':diff,'max_confidence_delta':max_conf,'pass':not diff and max_conf==0}
def main(base,candidate,out):
    assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
    report={'pass':False,'scope':'synthetic x86_64 Android main process only','runs':{},'comparisons':[]}
    metrics={}
    try:
        for name,apk in [('baseline1',base),('candidate1',candidate),('candidate2',candidate),('baseline2',base)]:
            m=one(apk,name);metrics[name]=m
            report['runs'][name]={k:v for k,v in m.items() if k!='cases'}
            out.write_text(json.dumps(report,indent=2))
        for b,c in [('baseline1','candidate1'),('baseline2','candidate2')]:
            report['comparisons'].append(compare(metrics[b],metrics[c]))
        for prefix in ('baseline','candidate'):
            runs=[metrics[prefix+'1'],metrics[prefix+'2']]
            report[prefix]={'hwm_kib':statistics.median([r['peak_main_process_hwm_kib'] for r in runs]) if all(r['peak_main_process_hwm_kib'] is not None for r in runs) else None,
                            'cold_ocr_ms':statistics.median([r['cases'][0]['elapsed_ms'] for r in runs]),
                            'warm_ocr_ms':statistics.median([r['warm_median_ms'] for r in runs])}
        ref,new=report['baseline'],report['candidate']
        report['quality_gate']=all(r['pass'] for r in report['comparisons'])
        report['warm_speed_gate']=new['warm_ocr_ms']<=ref['warm_ocr_ms']*1.05
        report['cold_speed_gate']=new['cold_ocr_ms']<=ref['cold_ocr_ms']*1.05
        report['memory_gate']=ref['hwm_kib'] is not None and new['hwm_kib'] is not None and new['hwm_kib']<ref['hwm_kib']
        report['native_runs']=[int(metrics[p]['cases'][-1].get('ctcNativeRuns',0)) for p in ('candidate1','candidate2')]
        report['native_gate']=all(v>0 for v in report['native_runs'])
        report['pass']=all(report[k] for k in ('quality_gate','warm_speed_gate','cold_speed_gate','memory_gate','native_gate'))
        assert report['pass'],report
    finally:
        out.write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
