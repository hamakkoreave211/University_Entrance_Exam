"""Warm start V2 detector; teacher probability, threshold boundary and component-aware evaluation.
Synthetic page layouts only, no official integration."""
import argparse,copy,io,json,math,random,time,zipfile,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
from scipy.ndimage import label
from train import EXPECTED,sha,session,run,teacher_det
from student import Detection
from synthetic import draw_line,det_tensor,make_pages,TRAIN_FONTS,TEST_FONTS,FALLBACK
from curriculum33 import create
from compact_visual import encode_arrays,decode
def load_det(p):
 m=Detection()
 with zipfile.ZipFile(p) as z:
  meta=json.loads(z.read('manifest.json'))['tensors'];sd={}
  for k,t in m.state_dict().items():
   n='det/'+k
   def read(n):return np.load(io.BytesIO(z.read(n+'.npy')),allow_pickle=False)
   q=read(n+'.q').astype('f4')*read(n+'.scale') if meta[n]=='q8_per_output' else read(n+'.raw')
   assert q.shape==tuple(t.shape) and np.isfinite(q).all();sd[k]=torch.from_numpy(np.array(q,copy=True))
  m.load_state_dict(sd,strict=True)
 return m
def pack(m,p):
 a={}
 for k,t in m.state_dict().items():
  x=t.detach().numpy()
  if x.ndim>=2 and x.dtype==np.float32:
   sc=np.maximum(np.max(np.abs(x),axis=tuple(range(1,x.ndim)),keepdims=True)/127,1e-10).astype('f4');a[k+'.q']=np.clip(np.rint(x/sc),-127,127).astype('i1');a[k+'.scale']=sc
  else:a[k+'.raw']=x
 q=encode_arrays(a,[],b'NKD2');p.write_bytes(q);a2,l=decode(q);assert not l and all(a2[k].tobytes()==v.tobytes() for k,v in a.items())
 sd={}
 for k,t in m.state_dict().items():sd[k]=torch.from_numpy(np.array(a2[k+'.q'].astype('f4')*a2[k+'.scale'] if k+'.q' in a2 else a2[k+'.raw'],copy=True))
 m.load_state_dict(sd,strict=True);return {'bytes':len(q),'sha256':sha(p),'tensors':len(a)}
def pages(texts,n,seed,held=False):
 r=random.Random(seed);res=[]
 for i in range(n):
  w,h=r.choice([(320,192),(384,256),(512,320)]);bg=r.choice([255,248,235]);im=Image.new('RGB',(w,h),(bg,)*3);mask=np.zeros((1,h,w),'f4');d=ImageDraw.Draw(im)
  if i%19:
   count=r.randint(2,6);top=r.randint(5,14);row=(h-top-8)//count;cols=2 if i%5==2 else 1
   for j in range(count):
    for c in range(cols):
     if r.random()<.08:continue
     text=r.choice(texts)[0];line=draw_line(text,r,held);maxw=w//cols-18;maxh=row-r.randint(4,8)
     sc=min(maxw/line.width,maxh/line.height,r.uniform(.75,1.45));line=line.resize((max(1,round(line.width*sc)),max(1,round(line.height*sc))),Image.Resampling.BICUBIC)
     x=c*(w//cols)+r.randint(6,max(6,w//cols-line.width-5));y=top+j*row+r.randint(0,max(0,row-line.height-1));im.paste(line,(x,y));mask[:,y:y+line.height,x:x+line.width]=1
   if i%7==3:d.line((4,2,w-4,2),fill=(70,70,70),width=1)
   if i%8==4:d.rectangle((2,2,w-3,h-3),outline=(90,90,90),width=1)
   if i%11==6:d.line((w//2,4,w//2,h-4),fill=(150,150,150),width=1)
  res.append((det_tensor(im),mask))
 return res
def teacher(s,rows):
 out=[]
 for x,_ in rows:
  y=run(s,x[None]);assert y.shape==(1,1,x.shape[1],x.shape[2]) and np.isfinite(y).all();out.append(y[0].astype('f2'))
 return out
def metric(m,rows,refs):
 m.eval();ious=[];mae=[];comps=[];blank=[];details=[]
 with torch.no_grad():
  for i,((x,mask),ref) in enumerate(zip(rows,refs)):
   t=ref.astype('f4');p=m(torch.from_numpy(x[None])).sigmoid().numpy()[0];a=p[0]>.3;b=t[0]>.3;u=(a|b).sum();iou=float((a&b).sum()/u) if u else 1.
   c=[int(label(b)[1]),int(label(a)[1])];ious.append(iou);comps.append(c);mae.append(float(np.abs(p-t).mean()))
   if not mask.any():blank.append(int(a.sum()))
   details.append({'page':i,'iou':iou,'teacher_components':c[0],'student_components':c[1],'mae':mae[-1]})
 return {'pages':len(rows),'iou_mean':float(np.mean(ious)),'iou_min':min(ious),'component_matches':sum(a==b for a,b in comps),'component_abs_error':sum(abs(a-b) for a,b in comps),'blank_fp_pixels':sum(blank),'mae_mean':float(np.mean(mae)),'details':details}
def score(r):return 1-r['iou_mean']+.4*(1-r['iou_min'])+.035*r['component_abs_error']/r['pages']+.000002*r['blank_fp_pixels']
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=1500);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 torch.manual_seed(20280601);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(20280601)
 for k,h in EXPECTED.items():assert sha(a.teacher/k)==h
 source=a.prior/'student-weight-prototype.zip';prior=json.loads((a.prior/'report.json').read_text());assert sha(source)==prior['packed_student']['sha256']
 with zipfile.ZipFile(source) as z:labels=json.loads(z.read('labels.json'))
 man=json.loads((a.prior/'dataset-manifest.json').read_text());tr=[(x['text'],) for x in man['actual_train_texts']];te=[(x['text'],) for x in man['actual_test_texts']];_,old=make_pages(tr,te,n=256)
 used={x[0] for x in tr+te};texts,_=create(labels,used,20280601,600,False,False);devtexts,_=create(labels,used,20290501,120,False,True);testtexts,_=create(labels,used,20300601,144,False,True)
 train=pages(texts,768,20280601);dev=old+pages(devtexts,32,20290501,True);hold=pages(testtexts,48,20300601,True)
 s=session(a.teacher/'det/inference.ort');m=load_det(source);dref=teacher(s,dev);href=teacher(s,hold);tref=teacher(s,train)
 # Reproduce old detector counts against original teacher; float16 teacher cache
 # can change rare threshold ties, so report any discrepancy rather than hide it.
 base=metric(m,dev,dref);base_old=metric(m,old,dref[:len(old)]);base_hold=metric(m,hold,href)
 rep={'scope':'synthetic detector prototype only; teacher verified; no real image, reading order or APK validation','train_pages':len(train),'dev_pages':len(dev),'holdout_pages':len(hold),'old17_baseline':base_old,'dev_baseline':base,'new_holdout_baseline':base_hold,'history':[],'formal_release_eligible':False}
 def save():(a.out/'report.json').write_text(json.dumps(rep,indent=2))
 save()
 groups={}
 for j,(x,_) in enumerate(train):groups.setdefault(x.shape[1:],[]).append(j)
 buckets=list(groups.values());prob=np.array([len(x) for x in buckets],'f8');prob/=prob.sum()
 opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0002);best=score(base);best_sd=copy.deepcopy(m.state_dict());best_step=0;t0=time.perf_counter()
 for step in range(a.steps):
  m.train();b=buckets[int(rng.choice(len(buckets),p=prob))];j=rng.choice(b,4,replace=len(b)<4)
  x=torch.from_numpy(np.stack([train[k][0] for k in j]));t=torch.from_numpy(np.stack([tref[k] for k in j])).float();mask=torch.from_numpy(np.stack([train[k][1] for k in j]))
  logits=m(x);p=logits.sigmoid();binary=(t>.3).float();soft=torch.sigmoid((p-.3)*18)
  # soft threshold overlap and probability boundary gradients matter, not only BCE.
  boundary=(F.max_pool2d(binary,3,1,1)-(-F.max_pool2d(-binary,3,1,1))).clamp(0,1)
  kd=(F.binary_cross_entropy_with_logits(logits,t,reduction='none')*(1+3*t+3*boundary)).mean()
  dice=1-(2*(soft*binary).sum()+1)/((soft+binary).sum()+1)
  grad=(p[:,:,:,1:]-p[:,:,:,:-1]-(t[:,:,:,1:]-t[:,:,:,:-1])).abs().mean()+(p[:,:,1:,:]-p[:,:,:-1,:]-(t[:,:,1:,:]-t[:,:,:-1,:])).abs().mean()
  loss=kd+.8*dice+.4*grad+.08*(p*(1-mask)).mean()
  assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),4.,error_if_nonfinite=True)
  for g in opt.param_groups:g['lr']=.0008*(.2+.8*(1+math.cos(math.pi*step/a.steps))/2)
  opt.step()
  if (step+1)%50==0:print(step+1,float(loss.detach()),flush=True)
  if (step+1)%250==0 or step+1==a.steps:
   fp=copy.deepcopy(m.state_dict());tmp=a.out/'candidate.nkd2';info=pack(m,tmp);r=metric(m,dev,dref);v=score(r)
   rep['history'].append({'step':step+1,'score':v,'iou_mean':r['iou_mean'],'iou_min':r['iou_min'],'component_matches':r['component_matches'],'blank_fp_pixels':r['blank_fp_pixels'],'packed_bytes':info['bytes']})
   if v<best:best=v;best_step=step+1;best_sd=copy.deepcopy(m.state_dict());(a.out/'best.nkd2').write_bytes(tmp.read_bytes())
   m.load_state_dict(fp);tmp.unlink();rep['steps_completed']=step+1;save()
 m.load_state_dict(best_sd);rep['selected_step']=best_step;rep['packed_detector']=pack(m,a.out/'v33-detector.nkd2');rep['dev_final']=metric(m,dev,dref);rep['old17_final']=metric(m,old,dref[:len(old)]);rep['new_holdout_final']=metric(m,hold,href);rep['training_seconds']=time.perf_counter()-t0;rep['synthetic_gate']=all(r['iou_min']>=.98 and r['component_matches']==r['pages'] and r['blank_fp_pixels']==0 for r in [rep['dev_final'],rep['new_holdout_final']]);save();(a.out/'best.nkd2').unlink(missing_ok=True);print('FINAL',best_step,rep['new_holdout_final']['iou_mean'],rep['packed_detector'])
if __name__=='__main__':main()
