(function () {
  'use strict';
  const port = window.StudyOcrPort;
  if (!port || typeof port.postMessage !== 'function') return;
  let sequence=0;
  let transportPromise, handleCapability;
  // Old packages or WebViews still receive the original string protocol.
  function supportsBinary() {
    if (!transportPromise) transportPromise=new Promise(resolve=>{
      let timer;
      const finish=value=>{clearTimeout(timer);handleCapability=null;resolve(value);};
      handleCapability=value=>finish(value==='binary-v1');
      timer=setTimeout(()=>finish(false),350);
      try { port.postMessage('ocr-transport-v1'); } catch (_) { finish(false); }
    });
    return transportPromise;
  }
  const pending=new Map();
  port.onmessage=event=>{
    let m;
    try { m=JSON.parse(event.data); } catch (_) { return; }
    if (m.transportCapability) { handleCapability?.(m.transportCapability); return; }
    const job=pending.get(m.id);
    if (!job) return;
    pending.delete(m.id); clearTimeout(job.timer);
    if (m.ok && m.value?.engine==='PP-OCRv6 small') job.resolve(m.value);
    else job.reject(Error(m.error||'PP-OCRv6 smallの応答が不正です。'));
  };
  const toBlob=canvas=>new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('画像変換失敗')),'image/png'));
  async function prepare(input) {
    let bitmap, canvas;
    try {
      if (input instanceof Blob) bitmap=await createImageBitmap(input);
      else if (input instanceof HTMLCanvasElement) bitmap=input;
      else throw Error('対応していない画像形式です。');
      const w=bitmap.width,h=bitmap.height;
      if (!w||!h) throw Error('画像が空です。');
      const scale=Math.min(1,6000/Math.max(w,h),Math.sqrt(12000000/(w*h)));
      canvas=document.createElement('canvas');
      canvas.width=Math.max(1,Math.floor(w*scale));
      canvas.height=Math.max(1,Math.floor(h*scale));
      const ctx=canvas.getContext('2d',{alpha:false});
      ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
      ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);
      let blob=await toBlob(canvas);
      if(blob.size>16*1024*1024)blob=await new Promise((r,j)=>canvas.toBlob(b=>b?r(b):j(Error('画像変換失敗')),'image/jpeg',.92));
      if(blob.size>16*1024*1024)throw Error('画像サイズが上限を超えています。');
      return blob;
    } finally { if(bitmap&&bitmap!==input)bitmap.close();if(canvas)canvas.width=canvas.height=0; }
  }
  const toBase64=blob=>new Promise((resolve,reject)=>{
    const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);
    reader.onerror=()=>reject(Error('画像読み込み失敗'));reader.readAsDataURL(blob);
  });
  async function recognize(input) {
    // Start feature negotiation alongside the unchanged image preparation.
    const binary=supportsBinary(), blob=await prepare(input);
    if(sequence>=0xffffffff)throw Error('画面を開き直してください。');
    const id=String(++sequence);
    let frame;
    if(await binary) {
      const header=new ArrayBuffer(8), view=new DataView(header);
      view.setUint32(0,0x4f435231);view.setUint32(4,Number(id)); // OCR1, request ID (BE).
      frame=await new Blob([header,blob]).arrayBuffer();
    }
    const postLegacy=async()=>{const data=await toBase64(blob);if(pending.has(id))port.postMessage(JSON.stringify({id,op:'recognize',data}));};
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{pending.delete(id);reject(Error('認識がタイムアウトしました。'));},240000);
      pending.set(id,{resolve,reject,timer});
      async function send() {
        try {
          if(frame) {
            try { port.postMessage(frame); return; }
            catch (_) { transportPromise=Promise.resolve(false); }
          }
          await postLegacy();
        } catch(e) { if(pending.delete(id)){clearTimeout(timer);reject(e);} }
      }
      send();
    });
  }
  // Compat shape for the existing university textbook and grade-image workflows.
  // Do not emulate character whitelists by discarding OCR text: that could fake a score.
  function createWorker(options={}) {
    let stopped=false;
    return {
      async setParameters(){ if(stopped)throw Error('認識は中断されました。'); },
      async recognize(input){
        if(stopped)throw Error('認識は中断されました。');
        options.logger?.({status:'PP-OCRv6 smallで認識中',progress:0});
        const r=await recognize(input);
        if(stopped)throw Error('認識は中断されました。');
        options.logger?.({status:'認識完了',progress:1});
        return {data:{text:r.text,confidence:r.confidence,lines:r.lines}};
      },
      async terminate(){stopped=true;}
    };
  }
  // Only unambiguous score/date candidates; user must confirm before any grade save.
  function gradeCandidates(raw) {
    const text=String(raw||'').normalize('NFKC');
    const scoreLines=[...text.matchAll(/(?:^|[^\d])(\d{1,4})\s*\/\s*(\d{1,4})\s*点/g)]
      .map(m=>[Number(m[1]),Number(m[2])]).filter(([a,b])=>b>0&&a<=b);
    const unique=[...new Set(scoreLines.map(x=>x.join('/')))];
    const dates=[...new Set([...text.matchAll(/(?:^|[^\d])(20\d{2})[-/.年]\s*(\d{1,2})[-/.月]\s*(\d{1,2})日?/g)].map(m=>[m[1],m[2].padStart(2,'0'),m[3].padStart(2,'0')].join('-')))].filter(v=>{const d=new Date(v+'T00:00:00Z');return !isNaN(d)&&d.toISOString().slice(0,10)===v;});
    const verdicts=[...new Set(text.match(/部分点|不正解|正解|採点保留/g)||[])];
    const pair=unique.length===1?unique[0].split('/').map(Number):null;
    let verdict=verdicts.length===1?verdicts[0]:'';
    if(pair&&((verdict==='正解'&&pair[0]!==pair[1])||(verdict==='不正解'&&pair[0]!==0)))verdict='';
    return {date:dates.length===1?dates[0]:'',score:pair?.[0],max:pair?.[1],verdict};
  }
  window.StudyOcr=Object.freeze({recognize,createWorker,gradeCandidates});
})();
