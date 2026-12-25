const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto');
const src=fs.readFileSync(process.argv[2],'utf8');
const image=crypto.randomBytes(4*1024*1024); // synthetic, never a user image
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const expected=hash(image);
async function test(mode) {
  let capabilityRequests=0,readAsDataURL=0,binaryAttempts=0,received=[];
  const port={postMessage(raw) {
    if(raw==='ocr-transport-v1'){
      capabilityRequests++;
      if(mode==='old')throw Error('old string protocol');
      if(mode==='timeout')return;
      queueMicrotask(()=>this.onmessage({data:JSON.stringify({transportCapability:mode==='legacy'?'base64-v1':'binary-v1'})}));
      return;
    }
    let id, transport, payload, wire;
    if(typeof raw==='string') {
      const m=JSON.parse(raw);id=m.id;assert.equal(m.op,'recognize');payload=Buffer.from(m.data,'base64');transport='base64-v1';wire=Buffer.byteLength(raw,'utf8');
    } else {
      binaryAttempts++;
      if(mode==='throws')throw Error('binary not supported');
      const b=Buffer.from(raw);assert.equal(b.readUInt32BE(0),0x4f435231);id=String(b.readUInt32BE(4));payload=b.subarray(8);transport='binary-v1';wire=b.length;
    }
    assert.equal(hash(payload),expected);
    received.push({id,transport,wire,sha256:hash(payload)});
    queueMicrotask(()=>this.onmessage({data:JSON.stringify({id,ok:true,value:{engine:'PP-OCRv6 small',transport,text:'合成OCR試験',confidence:98,lines:[]}})}));
  }};
  class Canvas {constructor(){this.width=8;this.height=4}getContext(){return {fillRect(){},drawImage(){}}}toBlob(fn){fn(new Blob([image],{type:'image/png'}))}}
  const ctx={window:{StudyOcrPort:port},HTMLCanvasElement:Canvas,document:{createElement:()=>new Canvas()},Blob,ArrayBuffer,DataView,
    createImageBitmap:async()=>({width:8,height:4,close(){}}),
    FileReader:class {readAsDataURL(blob){readAsDataURL++;blob.arrayBuffer().then(x=>{this.result='data:image/png;base64,'+Buffer.from(x).toString('base64');this.onload()})}},
    setTimeout,clearTimeout,console,Date,Error,Map,Promise};
  vm.createContext(ctx);vm.runInContext(src,ctx);
  const input=new Canvas();
  const first=await ctx.window.StudyOcr.recognize(input);
  const second=await ctx.window.StudyOcr.recognize(input);
  assert.equal(first.text,second.text);assert.equal(capabilityRequests,1);assert.equal(received.length,2);
  assert.equal(received[0].id,'1');assert.equal(received[1].id,'2');
  if(mode==='binary'){
    assert.equal(readAsDataURL,0);assert.equal(binaryAttempts,2);assert.equal(received[0].wire,image.length+8);
    assert.ok(received.every(x=>x.transport==='binary-v1'));
  } else {
    assert.equal(readAsDataURL,2);assert.equal(binaryAttempts,mode==='throws'?1:0);
    assert.ok(received.every(x=>x.transport==='base64-v1'));
  }
  return {mode,capabilityRequests,binaryAttempts,readAsDataURL,received};
}
(async()=>{
  const results=[];
  for(const mode of ['binary','legacy','old','timeout','throws'])results.push(await test(mode));
  const binary=results[0].received[0].wire,legacy=results[1].received[0].wire;
  console.log(JSON.stringify({pass:true,payload_bytes:image.length,binary_wire_bytes:binary,legacy_wire_bytes:legacy,reduction_percent:100*(1-binary/legacy),results},null,2));
})().catch(e=>{console.error(e);process.exitCode=1});
