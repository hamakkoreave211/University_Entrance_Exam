"""Android-only split of two immutable embedded WebP assets.
Standalone exports restore the exact bytes. No learner data changes.
"""
import base64,hashlib,re,json,pathlib,sys
def sha(b):return hashlib.sha256(b).hexdigest()
def replace_once(s,a,b):
 assert s.count(a)==1,(a[:160],s.count(a))
 return s.replace(a,b)
def transform(raw):
 s=raw.decode("utf-8")
 prefix='<script id="exam-completion-image" type="application/octet-stream">'
 m=re.search(re.escape(prefix)+r'(data:image/webp;base64,([A-Za-z0-9+/=]+))</script>',s)
 assert m
 n=re.search(r"const referenceSrc='(data:image/webp;base64,([A-Za-z0-9+/=]+))';",s)
 assert n
 completion=base64.b64decode(m[2],validate=True);grade=base64.b64decode(n[2],validate=True)
 for b in (completion,grade):assert b[:4]==b'RIFF' and b[8:12]==b'WEBP'
 assets={'exam-static/completion.webp':completion,'exam-static/grading.webp':grade}
 replacement=prefix[:-1]+' data-asset="exam-static/completion.webp"></script>'
 replacement+='<script id="exam-grading-image" type="application/octet-stream" data-asset="exam-static/grading.webp"></script>'
 s=replace_once(s,m[0],replacement)
 s=replace_once(s,n[0],"const referenceSrc=staticExamImage('exam-grading-image');")
 s=replace_once(s,"const completionImageDefault=()=>document.getElementById('exam-completion-image').textContent;",'''function staticExamImage(id){
 const node=document.getElementById(id);if(!node)throw Error('内蔵画像がありません。');
 return node.textContent.trim()||node.dataset.asset;
}
const completionImageDefault=()=>staticExamImage('exam-completion-image');''')
 # Only the immutable app default (exact URL identity) may use the local path;
 # all user images continue to require the original data URI format.
 a="""for(const src of display){if(typeof src!=='string'||!/^data:image\\/(?:png|jpeg|webp|gif);base64,/.test(src))continue;"""
 b="""for(const src of display){if(typeof src!=='string'||(src!==completionImageDefault()&&!/^data:image\\/(?:png|jpeg|webp|gif);base64,/.test(src)))continue;"""
 s=replace_once(s,a,b)
 # The original freshly constructed details element never has img.src until
 # expanded. Use the same immutable source explicitly for the PNG template.
 s=replace_once(s,"ref.src=gradingReference().querySelector('img').src;","ref.src=staticExamImage('exam-grading-image');")
 old="""a.href=i.src;
a.download='大学受験マスター_正式採点方式.png';"""
 new="""a.href='#';
a.onclick=async e=>{e.preventDefault();if(a.dataset.busy)return;a.dataset.busy='1';
 try{const image=new Image();image.src=referenceSrc;await image.decode();
 const canvas=document.createElement('canvas');canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
 try{canvas.getContext('2d').drawImage(image,0,0);
 const png=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG生成失敗')),'image/png'));
 download(png,'大学受験マスター_正式採点方式.png','image/png');
 }finally{canvas.width=canvas.height=0;}
 }catch(e){alert('採点見本の保存に失敗：'+e.message);}finally{delete a.dataset.busy;}
};"""
 s=replace_once(s,old,new)
 # Keep the HTML export self-contained and preserve the original image bytes.
 helper="""async function standaloneExamHtml(){
 let html=document.documentElement.outerHTML;
 for(const id of ['exam-completion-image','exam-grading-image']){
  const node=document.getElementById(id);const asset=node?.dataset.asset;
  if(!asset)continue;
  const response=await fetch(asset);if(!response.ok)throw Error('内蔵画像の読み込みに失敗');
  const blob=await response.blob();
  const data=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(reader.error);reader.readAsDataURL(blob)});
  if(!/^data:image\\/webp;base64,/.test(data))throw Error('内蔵画像の形式が不正');
  // Rehydrate a detached element. Do not modify the running DOM or saved data.
  const embedded=node.cloneNode(false);embedded.removeAttribute('data-asset');embedded.textContent=data;
  html=html.replace(node.outerHTML,()=>embedded.outerHTML);
  for(const attr of ['src','href']){
   const absolute=new URL(asset,location.href).href;
   html=html.split(attr+'="'+asset+'"').join(attr+'="'+data+'"');
   html=html.split(attr+'="'+absolute+'"').join(attr+'="'+data+'"');
  }
 }
 return html;
}
"""
 s=replace_once(s,"$('exportBtn').onclick=async()=>{if(await save()===false)return;\nconst html=document.documentElement.outerHTML;",helper+"""$('exportBtn').onclick=async()=>{if(await save()===false)return;
let html;try{html=await standaloneExamHtml()}catch(e){alert('HTML書き出しに失敗：'+e.message);return;}""")
 # Existing historical handover entries are retained; append a precise new note.
 a="if(!String(state.handover||'').includes(completionNote))state.handover=(state.handover||'')+'\\n\\n'+completionNote;"
 s=replace_once(s,a,a+"""
const staticAssetNote='【2026-12-25 内蔵画像最適化】Android版の固定見本画像は必要時に読み込む同梱WebPに分離。画質・画像バイトは変更せず、全データ入りHTMLには同じ画像を再内蔵する。学習データ・保存キー・採点履歴は維持。';
if(!String(state.handover||'').includes(staticAssetNote))state.handover=(state.handover||'')+'\\n\\n'+staticAssetNote;""")
 out=s.encode()
 original_seed=re.search(rb'<script id="exam-ledger-data" type="application/json">(.*?)</script>',raw,re.S)
 updated_seed=re.search(rb'<script id="exam-ledger-data" type="application/json">(.*?)</script>',out,re.S)
 assert original_seed and updated_seed and original_seed[1]==updated_seed[1]
 report={'old_html_bytes':len(raw),'new_html_bytes':len(out),'html_reduction_bytes':len(raw)-len(out),'seed_sha256':sha(original_seed[1]),'learner_seed_identical':True,'assets':{k:{'bytes':len(v),'sha256':sha(v)} for k,v in assets.items()},'old_html_sha256':sha(raw),'new_html_sha256':sha(out)}
 return out,assets,report
if __name__=='__main__':
 source,dest=map(pathlib.Path,sys.argv[1:3]);dest.mkdir(exist_ok=True,parents=True)
 out,assets,r=transform(source.read_bytes());(dest/'index.html').write_bytes(out)
 for k,v in assets.items():p=dest/k;p.parent.mkdir(exist_ok=True);p.write_bytes(v)
 (dest/'static-assets.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
