"""Four-way real WebView/Android experiment; synthetic-only, same bytes, 2 balanced passes."""
import pathlib,sys,json,time,statistics,hashlib,base64,urllib.request,subprocess,math
sys.path.insert(0,str(pathlib.Path.cwd()/'tests'))
import test_webview_cdp as driver
from websocket import WebSocketException
def edit(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a):
  cur=[i+1]
  for j,y in enumerate(b):cur.append(min(cur[-1]+1,prev[j+1]+1,prev[j]+(x!=y)))
  prev=cur
 return prev[-1]
def compact(s):return ''.join(s.split())
def stats(cases):
 chars=sum(len(compact('\n'.join(x['truth']))) for x in cases)
 errors=sum(x['errors'] for x in cases)
 return {'pages':len(cases),'characters':chars,'errors':errors,'cer':errors/chars if chars else None,'page_exact':sum(x['errors']==0 for x in cases),'strict_errors':sum(x['strict_errors'] for x in cases),'line_count_exact':sum(x['line_count_exact'] for x in cases)}
def connect():
 d=driver;start=time.monotonic();d.adb('shell','am','start','-W','-n',d.PACKAGE+'/.MainActivity')
 end=time.monotonic()+90;conn=None
 while time.monotonic()<end:
  try:
   pid=d.adb('shell','pidof','-s',d.PACKAGE);d.adb('forward',f'tcp:{d.PORT}',f'localabstract:webview_devtools_remote_{pid}')
   with urllib.request.urlopen(f'http://127.0.0.1:{d.PORT}/json',timeout=2) as r:
    pg=next(x for x in json.load(r) if x.get('type')=='page' and 'appassets.androidplatform.net' in x.get('url',''))
   conn=d.Page(pg['webSocketDebuggerUrl']);break
  except (OSError,RuntimeError,StopIteration,subprocess.CalledProcessError,ValueError,WebSocketException):time.sleep(.5)
 if conn is None:raise RuntimeError('No WebView socket')
 try:
  end=time.monotonic()+90
  while time.monotonic()<end:
   if conn.evaluate('window.examBootReady===true && !!window.StudyOcr'):return conn,round((time.monotonic()-start)*1000)
   time.sleep(.25)
  raise RuntimeError('Master not ready')
 except:conn.close();raise
def run(name,apk,fixtures,manifest,out):
 d=driver;assert d.adb('shell','getprop','ro.kernel.qemu')=='1' and d.adb('shell','getprop','ro.product.cpu.abi')=='x86_64'
 report={'configuration':name,'apk_sha256':hashlib.sha256(apk.read_bytes()).hexdigest(),'apk_signed_bytes':apk.stat().st_size,'cases':[],'complete':False};conn=None
 try:
  # Emulator-only and synthetic data only: avoid versionCode downgrade across independently built APKs.
  # ADB uninstall is permitted only after the explicit qemu/x86_64 guard above.
  subprocess.run(['adb','uninstall',d.PACKAGE],check=False,capture_output=True,text=True)
  d.adb('install','-r',str(apk));d.adb('shell','pm','clear',d.PACKAGE);d.adb('shell','am','force-stop',d.PACKAGE)
  conn,report['startup_ready_ms']=connect()
  for item in manifest:
   raw=(fixtures/item['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['sha256']
   b64=base64.b64encode(raw).decode()
   # Both codecs through the actual user-facing WebView preprocessing path.
   code="""(()=>{window.__four=null;const data=DATA,kind=KIND;const start=performance.now();window.StudyOcr.recognize(new Blob([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],{type:'image/'+kind})).then(v=>window.__four={ok:true,value:v,ms:performance.now()-start,grade:window.StudyOcr.gradeCandidates(v.text)}).catch(e=>window.__four={ok:false,error:String(e)});return true})()""".replace('DATA',json.dumps(b64),1).replace('KIND',json.dumps(item['codec']),1)
   start=time.monotonic();conn.evaluate(code);end=start+250
   while time.monotonic()<end:
    v=conn.evaluate('window.__four')
    if v:break
    time.sleep(.10)
   else:raise RuntimeError('OCR timeout case '+str(item['id']))
   if not v['ok']:raise RuntimeError('OCR failure case '+str(item['id'])+': '+v.get('error',''))
   vout=v['value'];expected='ML Kit Japanese' if name=='mlkit' else 'PP-OCRv6 small'
   assert vout['engine']==expected and isinstance(vout['text'],str) and isinstance(vout['lines'],list),vout
   assert all(isinstance(l['text'],str) and math.isfinite(l['confidence']) and 0<=l['confidence']<=1 for l in vout['lines'])
   truth='\n'.join(item['truth']);case=dict(item,text=vout['text'],lines=[l['text'] for l in vout['lines']],engine_api_label=vout['engine'],grade=v.get('grade'),truth_grade=conn.evaluate('window.StudyOcr.gradeCandidates('+json.dumps(truth)+')'),errors=edit(compact(truth),compact(vout['text'])),strict_errors=edit(truth,vout['text']),line_count_exact=len(item['truth'])==len(vout['lines']),elapsed_ms=v['ms'],wall_ms=round((time.monotonic()-start)*1000))
   report['cases'].append(case);out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
   print(name,item['id'],'errors',case['errors'],'ms',round(case['elapsed_ms']),flush=True)
  report['complete']=True;report['statistics']=stats(report['cases']);report['first_ocr_ms']=report['cases'][0]['elapsed_ms'];report['warm_median_ms']=statistics.median(x['elapsed_ms'] for x in report['cases'][1:]);report['warm_p95_ms']=sorted(x['elapsed_ms'] for x in report['cases'][1:])[math.ceil(.95*(len(report['cases'])-1))-1]
  report['by_group']={g:stats([x for x in report['cases'] if x['group']==g]) for g in sorted(set(x['group'] for x in report['cases']))}
 except Exception as e:report['error']=str(e);print(name,'ERROR',str(e),flush=True)
 finally:
  if conn:conn.close()
  subprocess.run(['adb','forward','--remove',f'tcp:{d.PORT}'],check=False);subprocess.run(['adb','shell','am','force-stop',d.PACKAGE],check=False)
  out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
 return report
def compare(base,cand):
 assert len(base['cases'])==len(cand['cases'])
 regressions=[];critical=[];line_regressions=[];grade_regressions=[]
 for a,b in zip(base['cases'],cand['cases']):
  assert a['sha256']==b['sha256'] and a['truth']==b['truth']
  if b['errors']>a['errors'] or b['strict_errors']>a['strict_errors']:
   entry={'id':a['id'],'group':a['group'],'truth':a['truth'],'small':a['text'],'candidate':b['text'],'small_errors':a['errors'],'candidate_errors':b['errors']}
   regressions.append(entry)
   if a['critical']:critical.append(entry)
  if a['line_count_exact'] and not b['line_count_exact']:line_regressions.append(a['id'])
  if a['grade']==a['truth_grade'] and b['grade']!=b['truth_grade']:grade_regressions.append(a['id'])
 return {'no_page_regression':not regressions,'critical_regressions':critical,'regressions':regressions,'line_count_regressions':line_regressions,'grade_regressions':grade_regressions,'same_output_pages':sum(x['text']==y['text'] for x,y in zip(base['cases'],cand['cases']))}
def main(apks,fixtures,out):
 d=driver;out.mkdir(parents=True,exist_ok=True);assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
 # Fresh installs under airplane mode; no network required for bundled ML Kit, or Paddle.
 d.adb('shell','cmd','connectivity','airplane-mode','enable');d.adb('shell','svc','wifi','disable');d.adb('shell','svc','data','disable')
 assert d.adb('shell','settings','get','global','airplane_mode_on')=='1'
 manifest=json.loads((fixtures/'manifest.json').read_text());results={}
 order=['small','tiny','mixed','mlkit']
 for n,seq in enumerate([order,list(reversed(order))],1):
  for name in seq:
   p=apks/f'{name}-signed.apk'
   if p.exists():results[f'{name}{n}']=run(name,p,fixtures,manifest,out/f'{name}{n}.json')
   else:results[f'{name}{n}']={'complete':False,'error':'candidate APK missing'}
   (out/'progress.json').write_text(json.dumps({k:{'complete':v['complete'],'error':v.get('error')} for k,v in results.items()},indent=2))
 summary={'scope':'49 synthetic textbook-like pages, x86_64 Android emulator only; no genuine handwriting; paired two-pass runs; airplane mode enabled','airplane_mode':True,'configurations':{}}
 for name in order:
  a=[results[f'{name}{i}'] for i in (1,2)]
  entry={'complete':all(x['complete'] for x in a)}
  if entry['complete']:
   entry.update({'cer_passes':[x['statistics']['cer'] for x in a],'strict_errors_passes':[x['statistics']['strict_errors'] for x in a],'warm_median_ms':statistics.median(x['warm_median_ms'] for x in a),'cold_ocr_median_ms':statistics.median(x['first_ocr_ms'] for x in a),'startup_median_ms':statistics.median(x['startup_ready_ms'] for x in a),'signed_apk_bytes':a[0]['apk_signed_bytes']})
   if name!='small' and all(results[f'small{i}']['complete'] for i in (1,2)):
    pairs=[compare(results[f'small{i}'],results[f'{name}{i}']) for i in (1,2)];entry['pairs']=pairs
    entry['synthetic_accuracy_gate']=all(x['no_page_regression'] and not x['critical_regressions'] and not x['line_count_regressions'] and not x['grade_regressions'] for x in pairs)
    baseline=statistics.median(results[f'small{i}']['warm_median_ms'] for i in (1,2))
    entry['warm_speed_gate']=entry['warm_median_ms']<=1.05*baseline
  else:entry['errors']=[x.get('error') for x in a]
  summary['configurations'][name]=entry
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False))
 # Gate tests are reporting-only for research; a failed candidate is never chosen.
 assert all(x['complete'] for x in summary['configurations'].values()),'incomplete four-way comparison'
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
