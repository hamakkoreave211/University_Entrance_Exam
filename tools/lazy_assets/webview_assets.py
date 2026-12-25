"""Synthetic Android WebView integration: lazy image load, genuine PNG,
standalone HTML export with exact image SHA and same initial data."""
import sys,pathlib,subprocess,json,time,urllib.request,websocket,re,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/'tests'))
import test_webview_cdp as d
def wait(page,expr,timeout=45):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  r=page.evaluate(expr)
  if r:return r
  time.sleep(.15)
 raise AssertionError('Timed out: '+expr)
def main(apk,manifest,out):
 assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
 expected=json.loads(manifest.read_text())
 d.adb('install','-r',str(apk));d.adb('shell','pm','clear',d.PACKAGE)
 start=time.monotonic();d.adb('shell','am','start','-W','-n',d.PACKAGE+'/.MainActivity')
 conn=None;report={'pass':False}
 try:
  until=time.monotonic()+90
  while time.monotonic()<until:
   try:
    pid=d.adb('shell','pidof','-s',d.PACKAGE)
    assert pid.isdigit()
    d.adb('forward',f'tcp:{d.PORT}',f'localabstract:webview_devtools_remote_{pid}')
    with urllib.request.urlopen(f'http://127.0.0.1:{d.PORT}/json',timeout=2) as r:
     p=next(x for x in json.load(r) if 'appassets.androidplatform.net' in x.get('url','') and x.get('type')=='page')
    conn=d.Page(p['webSocketDebuggerUrl']);break
   except (AssertionError,OSError,RuntimeError,StopIteration,subprocess.CalledProcessError,ValueError,websocket.WebSocketException):time.sleep(1)
  assert conn
  wait(conn,'window.examBootReady===true && !!window.StudyOcr',90)
  report['ready_ms']=round((time.monotonic()-start)*1000)
  report['initial_static_requests']=conn.evaluate("performance.getEntriesByType('resource').filter(e=>e.name.includes('/exam-static/')).length")
  assert report['initial_static_requests']==0
  conn.evaluate("""(()=>{window.__saved={};const oldURL=URL.createObjectURL.bind(URL),oldClick=HTMLAnchorElement.prototype.click;
   URL.createObjectURL=b=>{const u=oldURL(b);window.__saved[u]=b;return u;};
   HTMLAnchorElement.prototype.click=function(){if(this.download&&window.__saved[this.href]){window.__latestBlob=window.__saved[this.href];window.__latestName=this.download;return;}return oldClick.call(this);};
   Array.from(document.querySelectorAll('#tabs button')).find(x=>x.textContent.trim()==='引き継ぎメッセージ').click();
   const detail=Array.from(document.querySelectorAll('details')).find(x=>x.querySelector('summary')?.textContent.includes('正式採点方式（見本画像）'));detail.open=true;return true;})()""")
  report['grade_image_dimensions']=wait(conn,"(()=>{const i=document.querySelector('img[alt=\"正式採点方式のスクリーンショット\"]');return i?.complete&&i.naturalWidth?[i.naturalWidth,i.naturalHeight]:null;})()")
  conn.evaluate("""(()=>{Array.from(document.querySelectorAll('a')).find(x=>x.textContent==='採点見本PNGを保存').click();return true;})()""")
  wait(conn,"window.__latestName?.endsWith('.png') && !!window.__latestBlob")
  conn.evaluate("""(()=>{window.__pngInfo=null;window.__latestBlob.arrayBuffer().then(b=>window.__pngInfo={type:window.__latestBlob.type,head:Array.from(new Uint8Array(b).slice(0,8)),bytes:b.byteLength});return true;})()""")
  report['png']=wait(conn,'window.__pngInfo')
  assert report['png']['type']=='image/png' and report['png']['head']==[137,80,78,71,13,10,26,10]
  conn.evaluate("""(()=>{Array.from(document.querySelectorAll('#tabs button')).find(x=>x.textContent.trim()==='数学ⅠAⅡBⅢC').click();
    const it=Array.from(document.querySelectorAll('.exam-category-head')).find(x=>x.firstElementChild?.textContent.trim()==='完成記念メッセージ');if(!it)throw Error('completion category missing');it.click();return true;})()""")
  report['completion_image_dimensions']=wait(conn,"(()=>{const i=document.querySelector('img[alt=\"完成記念メッセージ\"]');return i?.complete&&i.naturalWidth?[i.naturalWidth,i.naturalHeight]:null;})()")
  conn.evaluate("""(()=>{window.__latestBlob=null;window.__latestName=null;document.getElementById('exportBtn').click();return true;})()""")
  wait(conn,"window.__latestName?.endsWith('.html') && !!window.__latestBlob")
  conn.evaluate("""(()=>{window.__exportInfo=null;window.__latestBlob.text().then(async html=>{
   const d=new DOMParser().parseFromString(html,'text/html'),rows={};
   for(const id of ['exam-completion-image','exam-grading-image']){
    const node=d.getElementById(id);const data=node.textContent.trim();
    const raw=Uint8Array.from(atob(data.split(',')[1]),c=>c.charCodeAt(0));
    const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw))).map(x=>x.toString(16).padStart(2,'0')).join('');
    rows[id]={sha,bytes:raw.length,embedded:!node.hasAttribute('data-asset')};}
   window.__exportInfo={images:rows,seed:!!d.getElementById('exam-ledger-data'),bytes:html.length};}).catch(e=>window.__exportInfo={error:String(e)});return true;})()""")
  report['html_export']=wait(conn,'window.__exportInfo')
  for id,k in [('exam-completion-image','exam-static/completion.webp'),('exam-grading-image','exam-static/grading.webp')]:
   a=report['html_export']['images'][id];b=expected['assets'][k]
   assert a['embedded'] and a['sha']==b['sha256'] and a['bytes']==b['bytes'],a
  assert report['html_export']['seed']
  report['pass']=True
 finally:
  out.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report)
  if conn:conn.close()
  subprocess.run(['adb','forward','--remove',f'tcp:{d.PORT}'],check=False)
  subprocess.run(['adb','shell','am','force-stop',d.PACKAGE],check=False)
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
