const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const master = fs.readFileSync('index.html','utf8');
const generated = fs.readFileSync('app/src/main/assets/index.html','utf8');
const crypto=require('node:crypto');
assert.equal(crypto.createHash('sha256').update(master).digest('hex'), '43912c6478d557895ae470d733095d16bcccd8475cc09bd19def97baa0f3e326');
assert.ok(generated.includes('study-ocr.js') && generated.includes('window.StudyOcr.createWorker') && !/tesseract/i.test(generated));
assert.equal(generated.match(/<script id="exam-ledger-data"[^>]*>([\s\S]*?)<\/script>/)?.[1],master.match(/<script id="exam-ledger-data"[^>]*>([\s\S]*?)<\/script>/)?.[1]);
assert.ok(master.includes('neko_exam_master_db') && master.includes('neko_exam_master_v1'));
for(const match of generated.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)) {
  if (/type=["']application\/json["']/i.test(match[0].split('>')[0])) JSON.parse(match[1]);
  else if(match[1].trim()) new vm.Script(match[1]);
}
const events = {};
const messages = [];
const port = {postMessage(raw) {
  const data=JSON.parse(raw);messages.push(data);
  queueMicrotask(()=>this.onmessage({data:JSON.stringify({id:data.id,ok:true,value:data.op==='readClipboard'?{type:'text/plain',text:'synthetic test'}:null})}));
}};
class Anchor { click() {} }
const context = {HTMLAnchorElement:Anchor,fetch,window:{ExamAndroid:port},navigator:{},document:{addEventListener:(n,f)=>events[n]=f},console,Blob,Uint8Array,Map,Promise,setTimeout,clearTimeout,atob,alert:e=>{throw new Error(e)},Element:class{},FileReader:class{
  readAsDataURL(blob){blob.arrayBuffer().then(b=>{this.result='data:'+blob.type+';base64,'+Buffer.from(b).toString('base64');this.onload()})}
}};
vm.createContext(context);
vm.runInContext(fs.readFileSync('app/src/main/assets/native-bridge.js','utf8'),context);
(async()=>{
 assert.equal(context.window.ExamNative,true);
 await context.navigator.clipboard.writeText('テスト');
 assert.equal(messages.at(-1).op,'copyText');
 assert.equal(await context.navigator.clipboard.readText(),'synthetic test');
 const blob=new Blob([new Uint8Array([137,80,78,71])],{type:'image/png'});
 await context.navigator.clipboard.write([new context.window.ClipboardItem({'image/png':Promise.resolve(blob)})]);
 assert.equal(messages.at(-1).op,'copyPng');
 assert.equal(messages.at(-1).data,'iVBORw==');
 assert.equal(typeof events.click,'function');
 const a = new Anchor(); a.hasAttribute = n=>n==='download'; a.href='data:image/png;base64,iVBORw=='; a.download='answer.png';
 a.click();
 await new Promise(r=>setTimeout(r,50));
 assert.equal(messages.at(-1).op,'saveFile');
 assert.equal(messages.at(-1).filename,'answer.png');
 console.log('PASS: original master preserved, inline JS syntax, local bridge clipboard text/PNG and read mock');
})().catch(e=>{console.error(e);process.exitCode=1});
