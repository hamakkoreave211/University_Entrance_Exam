"""AB/BA emulator comparison of optimized OpenCV; preserve exact text and confidence."""
import pathlib,sys,statistics,json,importlib.util
p=pathlib.Path(__file__).resolve().parents[2]/'tests'
sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location('decode',p/'decode-regression.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
base,new,out=map(pathlib.Path,sys.argv[1:4])
results={};report={'pass':False,'scope':'x86_64 emulator, not ARM device'}
try:
    for name,apk in [('baseline1',base),('candidate1',new),('candidate2',new),('baseline2',base)]:
        target=pathlib.Path(name+'.json');driver.run(apk,target);results[name]=json.loads(target.read_text())
    comparisons=[]
    for b,c in [('baseline1','candidate1'),('baseline2','candidate2')]:
        x,y=results[b],results[c];diff=[];confidence=0
        assert len(x['cases'])==len(y['cases'])==42
        for i,(a,z) in enumerate(zip(x['cases'],y['cases'])):
            if a['text']!=z['text'] or [l['text'] for l in a['lines']]!=[l['text'] for l in z['lines']]:diff.append(i)
            else:
                for aa,zz in zip(a['lines'],z['lines']):confidence=max(confidence,abs(float(aa['confidence'])-float(zz['confidence'])))
        comparisons.append({'cases':len(x['cases']),'jpeg_cases':sum(v['codec']=='jpeg' for v in x['cases']),'text_differences':diff,'max_confidence_delta':confidence,'pass':not diff and confidence==0})
    report['comparisons']=comparisons
    for prefix in ('baseline','candidate'):
        x=[results[prefix+'1'],results[prefix+'2']]
        report[prefix]={'warm_median_ms':statistics.median([v['warm_median_ms'] for v in x]),'cold_ms':statistics.median([v['cases'][0]['elapsed_ms'] for v in x])}
    report['quality_gate']=all(x['pass'] for x in comparisons)
    report['speed_gate']=all(report['candidate'][k]<=1.05*report['baseline'][k] for k in ('warm_median_ms','cold_ms'))
    report['pass']=report['quality_gate'] and report['speed_gate']
    assert report['pass'],report
finally:
    out.write_text(json.dumps(report,indent=2));print(report)
