"""Real WebView completion-image regression on disposable x86_64 emulator only."""
import pathlib,json,sys,time,importlib.util
root=pathlib.Path(__file__).resolve().parents[2];p=root/'tools/storage_control/upgrade-storage-controlled.py'
spec=importlib.util.spec_from_file_location('storage',p);storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)
d=storage.d
EXPECTED='471cabdc3d88c576eb180e37acfeded5401c49b8d8111883f2b946fec36f822e'
OPEN="""(()=>{const t=[...document.querySelectorAll('#tabs button')].find(e=>e.textContent==='数学ⅠAⅡBⅢC');if(!t)throw Error('math tab missing');t.click();const c=[...document.querySelectorAll('.exam-category-head')].find(e=>e.querySelector('span')?.textContent==='完成記念メッセージ');if(!c)throw Error('completion category missing');c.click();return true})()"""
def wait(p,expression,timeout=40):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        x=p.evaluate(expression)
        if x:return x
        time.sleep(.25)
    raise AssertionError(expression)
def inspect(p,count,external=False):
    # Before navigation, built-in image must not have been requested.
    if external:assert not p.evaluate("performance.getEntriesByType('resource').some(e=>e.name.endsWith('/exam-completion.webp'))")
    assert p.evaluate(OPEN)
    wait(p,f"document.querySelectorAll('img[alt=\"完成記念メッセージ\"]').length==={count} && [...document.querySelectorAll('img[alt=\"完成記念メッセージ\"]')].every(i=>i.complete&&i.naturalWidth>0)")
    p.evaluate("""window.__completion=null;(async()=>{try{const imgs=[...document.querySelectorAll('img[alt="完成記念メッセージ"]')];const list=[];for(const i of imgs){const a=await (await fetch(i.src)).arrayBuffer();const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),x=>x.toString(16).padStart(2,'0')).join('');list.push({hash,w:i.naturalWidth,h:i.naturalHeight,external:i.src.includes('/exam-completion.webp')})}window.__completion={list}}catch(e){window.__completion={error:String(e)}}})();true""")
    v=wait(p,'window.__completion');assert 'list' in v,v
    assert v['list'][0]['hash']==EXPECTED and v['list'][0]['external']==external,v
    return v['list']
def add(p,count):
    # Synthetic 1x1 PNG generated in WebView. Exercise the real input handler.
    assert p.evaluate("""(()=>{const c=document.createElement('canvas');c.width=1;c.height=1;const ctx=c.getContext('2d');ctx.fillStyle='#369';ctx.fillRect(0,0,1,1);c.toBlob(blob=>{const input=document.querySelector('.exam-category-body input[type=file]');if(!input)throw Error('image input missing');const t=new DataTransfer();t.items.add(new File([blob],'synthetic.png',{type:'image/png'}));input.files=t.files;input.dispatchEvent(new Event('change',{bubbles:true}));},'image/png');return true})()""")
    wait(p,f"document.querySelectorAll('img[alt=\"完成記念メッセージ\"]').length==={count} && [...document.querySelectorAll('img[alt=\"完成記念メッセージ\"]')].every(i=>i.complete&&i.naturalWidth>0)")
def main(base,candidate,out):
    assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
    assert d.adb('shell','getprop','ro.product.cpu.abi')=='x86_64'
    report={'pass':False,'synthetic_only':True};p=None
    try:
        d.adb('install','-r',str(base));d.adb('shell','pm','clear',storage.PACKAGE)
        p=storage.connect();report['original']=inspect(p,1)
        add(p,2);# switch tabs by reconnecting through restart before inspecting
        storage.close(p);p=None;storage.cold_stop()
        p=storage.connect();report['original_with_custom']=inspect(p,2)
        storage.close(p);p=None;storage.cold_stop()
        d.adb('install','-r',str(candidate));p=storage.connect()
        report['updated_with_custom']=inspect(p,2,True)
        assert report['original_with_custom'][1]==report['updated_with_custom'][1]
        a,b=report['original'][0],report['updated_with_custom'][0]
        assert all(a[k]==b[k] for k in ('hash','w','h'))
        add(p,3);storage.close(p);p=None;storage.cold_stop()
        p=storage.connect();report['updated_reopened']=inspect(p,3,True)
        assert report['updated_reopened'][1]==report['original_with_custom'][1]
        assert report['updated_reopened'][2]['hash']==report['updated_reopened'][1]['hash']
        report['pass']=True
    finally:
        if p:storage.close(p)
        out.write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
