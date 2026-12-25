// Host-only controlled test of the exact original and transformed render function.
// Runs only the function snippet with synthetic state and a DOM mock; no network.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const [base,cand,asset]=process.argv.slice(2);
const html0=fs.readFileSync(base,'utf8'),html1=fs.readFileSync(cand,'utf8'),image=fs.readFileSync(asset);
const math='数学ⅠAⅡBⅢC',physics='物理';
const data='data:image/png;base64,iVBORw0KGgo=';
const invalid='https://invalid.example/image.png';
const extract=h=>h.match(/const completionImageDefault=.*?;\n/)[0]+h.match(/function renderCompletionImages\(subject\)\{[\s\S]*?\n\}/)[0];
const default0=html0.match(/<script id="exam-completion-image" type="application\/octet-stream">(data:image\/webp;base64,[A-Za-z0-9+/=]+)<\/script>/)[1];
assert.deepEqual(Buffer.from(default0.split(',')[1],'base64'),image);
function scenario(h,baseline){
 const state={completionImages:{[math]:[data,invalid],[physics]:[data]}};
 let saves=0;
 function el(tag,cls,text){return {tag,cls,text,children:[],style:{},append(...v){this.children.push(...v)},click(){}}}
 const context=vm.createContext({state,el,ensureCompletionImages(){},document:{getElementById:()=>({textContent:default0})},persist:async s=>{assert.equal(s,state);saves++},render(){},alert(){throw Error('unexpected alert')},FileReader:class{readAsDataURL(file){this.result=file.data;queueMicrotask(()=>this.onload())}}});
 vm.runInContext(extract(h),context,{timeout:1000});
 const render=subject=>vm.runInContext('renderCompletionImages('+JSON.stringify(subject)+')',context,{timeout:1000});
 const mat=render(math),phy=render(physics);
 const imgs=p=>p.children[0].children.filter(x=>x.tag==='img');
 const m=imgs(mat),ph=imgs(phy);
 assert.equal(m.length,2);assert.equal(ph.length,1);
 assert.equal(m[0].src,baseline?default0:'exam-completion.webp');assert.equal(m[1].src,data);assert.equal(ph[0].src,data);
 for(const im of [...m,...ph]){assert.equal(im.alt,'完成記念メッセージ');assert.match(im.style.cssText,/max-width:100%/)}
 let input=mat.children[0].children.find(x=>x.tag==='input');assert.equal(input.accept,'image/png,image/jpeg,image/webp,image/gif');assert.equal(input.multiple,true);
 input.files=[{type:'image/png',data}];
 return input.onchange().then(()=>{assert.equal(saves,1);assert.equal(state.completionImages[math].length,3);assert.equal(state.completionImages[math][2],data);assert.deepEqual(state.completionImages[physics],[data]);return {m:2,p:1,save:true,invalid_url_rejected:true}})
}
(async()=>{let a=await scenario(html0,true),b=await scenario(html1,false);assert.deepEqual(a,b);console.log(JSON.stringify({pass:true,scope:'Node DOM mock, not real browser or Android',sameDefaultImageBytes:true,sha256:crypto.createHash('sha256').update(image).digest('hex'),scenarios:a},null,2))})().catch(e=>{console.error(e);process.exit(1)})
