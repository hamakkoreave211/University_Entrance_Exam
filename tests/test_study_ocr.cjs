const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = process.argv[2];
const messages=[];
let engine='PP-OCRv6 small';
let responseError=null;
const port={postMessage(raw){
  const m=JSON.parse(raw);messages.push(m);
  queueMicrotask(()=>this.onmessage({data:JSON.stringify({id:m.id,ok:!responseError,error:responseError,value:{engine,text:'2026/12/25\n85/100点\n部分点',confidence:91,lines:[]}})}));
}};
class Canvas {
  constructor(){this.width=8;this.height=4}
  getContext(){return {fillRect(){},drawImage(){}}}
  toBlob(fn){fn(new Blob(['test image'],{type:'image/png'}))}
}
const context={window:{StudyOcrPort:port},HTMLCanvasElement:Canvas,document:{createElement:()=>new Canvas()},Blob,
  createImageBitmap:async()=>({width:8,height:4,close(){}}),
  FileReader:class{readAsDataURL(b){b.arrayBuffer().then(v=>{this.result='data:image/png;base64,'+Buffer.from(v).toString('base64');this.onload()})}},
  setTimeout,clearTimeout,console,Date,Error,Map,Promise
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path,'utf8'),context);
const ocr=context.window.StudyOcr;
const p=s=>JSON.parse(JSON.stringify(ocr.gradeCandidates(s)));
(async()=>{
 assert.deepEqual(p('2026/12/25\n85/100点\n部分点'),{date:'2026-12-25',score:85,max:100,verdict:'部分点'});
 assert.deepEqual(p('２０２６年１２月２５日\n１００／１００点\n正解'),{date:'2026-12-25',score:100,max:100,verdict:'正解'});
 assert.deepEqual(p('2026/02/30\n85/100点\n90/100点\n正解\n不正解'),{date:'',verdict:''});
 assert.deepEqual(p('100/80点'),{date:'',verdict:''});
 assert.deepEqual(p('85/100点 正解'),{date:'',score:85,max:100,verdict:''});
 assert.deepEqual(p('70/100点 70/100点'),{date:'',score:70,max:100,verdict:''});
 assert.deepEqual(p('2026/12/24 2026/12/25'),{date:'',verdict:''});
 const worker=ocr.createWorker();
 const result=await worker.recognize(new Blob(['image'],{type:'image/png'}));
 assert.equal(result.data.confidence,91);
 assert.equal(messages.at(-1).op,'recognize');
 assert.equal(messages.at(-1).data,Buffer.from('test image').toString('base64'));
 await worker.setParameters({tessedit_char_whitelist:'0123456789/'});
 await worker.terminate();
 await assert.rejects(worker.recognize(new Canvas()),/中断/);
 engine='other';
 await assert.rejects(ocr.recognize(new Canvas()),/応答が不正/);
 engine='PP-OCRv6 small';responseError='認識失敗';
 await assert.rejects(ocr.recognize(new Canvas()),/認識失敗/);
 console.log('PASS: 7 grade-candidate checks, request/response, canceled worker, wrong engine and failed recognition');
})().catch(e=>{console.error(e);process.exitCode=1});
