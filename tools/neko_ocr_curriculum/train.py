"""Real teacher->student distillation on CPU. This is a gated prototype, not a release."""
import os,sys,time,math,json,hashlib,random,zipfile,io,argparse
from pathlib import Path
import numpy as np
import yaml
import torch
from torch.nn import functional as F
import onnxruntime as ort
from scipy.ndimage import label as components
from student import Recognition,Detection
from synthetic import make_rec,make_pages
from torch import nn
EXPECTED={'det/inference.ort':'c278eddafe6e549a91cdc91b751afb2ff4ac84e49747d88da786112bcdea7adf','rec/inference.ort':'b217018928595b65219a0ec8ac6beb6590d0e85f0300ae763f2fac3043d090cc','rec/inference.yml':'ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def session(p):
 opt=ort.SessionOptions();opt.intra_op_num_threads=3;opt.inter_op_num_threads=1
 opt.add_session_config_entry('session.load_model_format','ORT')
 return ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
def run(s,x):return s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x,np.float32)})[0]
def compact(x):return ''.join(x.split())
def edit(a,b):
 row=list(range(len(b)+1))
 for i,c in enumerate(a):
  z=[i+1]
  for j,d in enumerate(b):z.append(min(z[-1]+1,row[j+1]+1,row[j]+(c!=d)))
  row=z
 return row[-1]
def decode(logits,labels):
 idx=logits.argmax(-1)
 return [''.join(labels[int(v)] for i,v in enumerate(row) if v!=0 and (i==0 or v!=row[i-1])) for row in idx]
def batches(rows,n):
 for i in range(0,len(rows),n):yield rows[i:i+n]
def forced_alignment(y,text,labels,lookup):
 ids=[lookup[c] for c in text];seq=[0]
 for c in ids:seq.extend([c,0])
 seq=np.array(seq);T=y.shape[0];n=len(seq);l=np.log(np.maximum(y[:,seq],1e-30))
 prev=np.full(n,-1e30,np.float32);prev[0]=l[0,0]
 if n>1:prev[1]=l[0,1]
 back=np.zeros((T,n),np.int8)
 for t in range(1,T):
  c0=prev;c1=np.r_[-1e30,prev[:-1]];c2=np.r_[[-1e30,-1e30],prev[:-2]] if n>1 else np.array([-1e30])
  if n>1:
   allow=np.zeros(n,bool);allow[2:]=(seq[2:]!=0)&(seq[2:]!=seq[:-2]);c2=np.where(allow,c2,-1e30)
  v=np.stack([c0,c1,c2]);a=v.argmax(0);prev=v.max(0)+l[t];back[t]=a
 i=n-1 if n<2 or prev[-1]>=prev[-2] else n-2
 if prev[i]<-1e29:return y.argmax(-1)
 out=np.empty(T,np.int32)
 for t in range(T-1,-1,-1):out[t]=seq[i];i-=int(back[t,i])
 return out
def teacher_rec(s,rows,labels,k=16,cache=True):
 ids=[];probs=[];align=[];pred=[];t=time.perf_counter();lookup={c:i for i,c in enumerate(labels)}
 for group in batches(rows,4 if cache else 1):
  x=np.stack([v[2] for v in group]);y=run(s,x)
  assert y.shape==(len(group),x.shape[-1]//8,len(labels)),y.shape
  assert np.isfinite(y).all() and np.max(np.abs(y.sum(-1)-1))<.005
  pred+=decode(y,labels)
  if cache:
   i=np.argpartition(y,-k,axis=-1)[...,-k:];p=np.take_along_axis(y,i,axis=-1)
   ids.append(i.astype(np.int32));probs.append(p.astype(np.float32))
   align.extend(forced_alignment(v,r[0],labels,lookup) for v,r in zip(y,group))
 print('Teacher rec',len(rows),'lines seconds',round(time.perf_counter()-t,2),flush=True)
 return (np.concatenate(ids),np.concatenate(probs),np.stack(align),pred) if cache else pred
def teacher_det(s,rows):
 ys=[];t=time.perf_counter()
 for group in batches(rows,4):
  x=np.stack([v[0] for v in group]);y=run(s,x)
  assert y.shape==(len(group),1,x.shape[-2],x.shape[-1]) and np.isfinite(y).all()
  ys.append(y)
 print('Teacher det',len(rows),'pages seconds',round(time.perf_counter()-t,2),flush=True)
 return np.concatenate(ys)
def fit_rec(model,rows,idx,probs,aligned,labels,steps,batch_size,seed):
 rng=np.random.default_rng(seed);vocab={c:i for i,c in enumerate(labels)};xs=np.stack([r[2] for r in rows])
 targets=[[vocab[c] for c in r[0]] for r in rows]
 assert all(all(t!=0 for t in r) for r in targets)
 opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
 ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
 history=[];t=time.perf_counter();model.train()
 for step in range(steps):
  j=rng.choice(len(rows),size=batch_size,replace=False);x=torch.from_numpy(xs[j]).float();I=torch.from_numpy(idx[j]).long();P=torch.from_numpy(probs[j]);A=torch.from_numpy(aligned[j]).long()
  logits=model(x);assert logits.shape[:2]==I.shape[:2]
  log=F.log_softmax(logits,dim=-1);log_top=log.gather(-1,I)
  top_mass=P.sum(-1).clamp(0,1)
  # Distil the teacher's recorded top K probabilities plus combined unrecorded mass.
  model_mass=log_top.exp().sum(-1).clamp(max=1.-1e-7)
  perframe=-(P*log_top).sum(-1)-(1-top_mass)*torch.log1p(-model_mass)
  weight=.35+8.*(1.-torch.where(I==0,P,0.).sum(-1))
  kd=(perframe*weight).sum()/weight.sum()
  aw=torch.where(A==0,.35,3.)
  aligned_loss=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*aw).sum()/aw.sum()
  selected=[targets[int(k)] for k in j]
  tg=torch.tensor([v for r in selected for v in r],dtype=torch.long)
  lens=torch.tensor([len(r) for r in selected],dtype=torch.long)
  # Ground truth is independent of teacher predictions; no teacher error is promoted to ground truth.
  truth=ctc(log.transpose(0,1).contiguous(),tg,torch.full((len(j),),log.shape[1],dtype=torch.long),lens)
  loss=kd+truth*.9+aligned_loss*.5
  assert torch.isfinite(loss),('nonfinite rec',step)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
  if step%20==0 or step==steps-1:
   item={'step':step+1,'total':float(loss.detach()),'kd':float(kd.detach()),'ctc':float(truth.detach()),'alignment':float(aligned_loss.detach())};history.append(item);print('rec',item,flush=True)
 return {'seconds':time.perf_counter()-t,'history':history}
def fit_det(model,rows,teacher,steps,seed):
 rng=np.random.default_rng(seed);xs=np.stack([r[0] for r in rows]);truth=np.stack([r[1] for r in rows]);opt=torch.optim.AdamW(model.parameters(),lr=.002)
 history=[];t=time.perf_counter();model.train()
 for step in range(steps):
  j=rng.choice(len(rows),size=min(8,len(rows)),replace=False);log=model(torch.from_numpy(xs[j]));pt=torch.from_numpy(teacher[j]);boxes=torch.from_numpy(truth[j])
  # Teacher maps contain text pixels, not page-level labels. Weak boxes only discourage off-box predictions.
  kd=F.binary_cross_entropy_with_logits(log,pt,reduction='none')
  prob=log.sigmoid();dice=1-(2*(prob*pt).sum()+1)/((prob+pt).sum()+1)
  loss=(kd*(1+5*pt)).mean()+.3*dice+.12*(prob*(1-boxes)).mean()
  assert torch.isfinite(loss),('nonfinite det',step)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
  if step%20==0 or step==steps-1:history.append({'step':step+1,'loss':float(loss.detach())});print('det',history[-1],flush=True)
 return {'seconds':time.perf_counter()-t,'history':history}
def predict_rec(m,rows,labels):
 m.eval();p=[];t=time.perf_counter()
 with torch.no_grad():
  for b in batches(rows,1):p+=decode(m(torch.from_numpy(np.stack([r[2] for r in b])).float()).numpy(),labels)
 return p,time.perf_counter()-t
def rec_metrics(rows,p,baseline):
 cases=[];chars=errors=strict=0
 for (text,group,x,w),pred,b in zip(rows,p,baseline):
  ce=edit(compact(text),compact(pred));se=edit(text,pred);be=edit(compact(text),compact(b));bs=edit(text,b)
  cases.append({'truth':text,'group':group,'student':pred,'teacher':b,'compact_errors':ce,'strict_errors':se,'teacher_compact_errors':be,'teacher_strict_errors':bs,'regression':ce>be or se>bs})
  chars+=len(compact(text));errors+=ce;strict+=se
 return {'pages':len(cases),'characters':chars,'errors':errors,'cer':errors/chars,'strict_errors':strict,'exact':sum(x['strict_errors']==0 for x in cases),'regressions':sum(x['regression'] for x in cases),'critical_regressions':sum(x['regression'] and x['group'] in ('math','score','mixed') for x in cases),'cases':cases}
def det_metrics(m,rows,tm):
 m.eval();t=time.perf_counter();ys=[]
 with torch.no_grad():
  for b in batches(rows,4):ys.append(m(torch.from_numpy(np.stack([r[0] for r in b]))).sigmoid().numpy())
 y=np.concatenate(ys);ious=[];counts=[];maes=[]
 for pr,te in zip(y,tm):
  a=pr[0]>.3;b=te[0]>.3;u=(a|b).sum();ious.append(float((a&b).sum()/u) if u else 1.)
  counts.append([int(components(b)[1]),int(components(a)[1])]);maes.append(float(np.abs(pr-te).mean()))
 return {'pages':len(ious),'iou_mean':float(np.mean(ious)),'iou_min':min(ious),'teacher_student_components':counts,'mae_mean':float(np.mean(maes)),'seconds':time.perf_counter()-t,'blank_false_positive_pixels':int((y[-1,0]>.3).sum())}
def pack_weights(models,path,labels):
 # Storage quantization only, not an INT8 Android inference runtime.
 meta={}
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for name,model in models:
   for key,t in model.state_dict().items():
    arr=t.detach().cpu().numpy();n=f'{name}/{key}'
    def write(a,s):buf=io.BytesIO();np.save(buf,a,allow_pickle=False);z.writestr(n+s,buf.getvalue())
    if arr.ndim>=2 and arr.dtype==np.float32:
     axis=tuple(range(1,arr.ndim));scale=np.maximum(np.max(np.abs(arr),axis=axis,keepdims=True)/127.,1e-10).astype(np.float32)
     q=np.clip(np.rint(arr/scale),-127,127).astype(np.int8);write(q,'.q.npy');write(scale,'.scale.npy');meta[n]='q8_per_output'
    else:write(arr,'.raw.npy');meta[n]='raw'
  z.writestr('labels.json',json.dumps(labels,ensure_ascii=False,separators=(',',':')))
  z.writestr('manifest.json',json.dumps({'format':'NEKO-OCR-experimental-v1','tensors':meta,'recognition_vocab':len(labels),'rank':32,'warning':'not an installed APK; only weights; CPU dequantized validation'},ensure_ascii=False))
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  for name,model in models:
   sd={}
   for k,t in model.state_dict().items():
    n=f'{name}/{k}'
    def read(s):return np.load(io.BytesIO(z.read(n+s)),allow_pickle=False)
    a=read('.q.npy').astype(np.float32)*read('.scale.npy') if meta[n]=='q8_per_output' else read('.raw.npy')
    assert a.shape==tuple(t.shape) and np.isfinite(a).all()
    sd[k]=torch.from_numpy(np.array(a,copy=True))
   model.load_state_dict(sd,strict=True)
 return {'bytes':path.stat().st_size,'sha256':sha(path),'tensors':len(meta),'int8_tensors':sum(v=='q8_per_output' for v in meta.values()),'under_2MB_model_payload_only':path.stat().st_size<=2_000_000}
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('out',type=Path);p.add_argument('--lines',type=int,default=6144);p.add_argument('--rec-steps',type=int,default=2500);p.add_argument('--det-steps',type=int,default=800);p.add_argument('--batch',type=int,default=8);args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(20261225);random.seed(20261225);np.random.seed(20261225);torch.set_num_threads(3);torch.set_num_interop_threads(1)
 assert ort.__version__=='1.21.1'
 for rel,digest in EXPECTED.items():assert sha(args.teacher/rel)==digest,rel
 labels=['<blank>']+yaml.safe_load((args.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' ']
 assert len(labels)==18710 and len(set(labels))==18710
 tr,te,manifest=make_rec(labels,args.lines);assert manifest['train_test_text_disjoint'];(out/'dataset-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 r=Recognition(len(labels));d=Detection();params={'recognition':sum(x.numel() for x in r.parameters()),'detection':sum(x.numel() for x in d.parameters())}
 print('Parameters',params,'dictionary coverage',manifest['dictionary_font_supported'],flush=True)
 result={'scope':'synthetic-only prototype; no ARM deployment, no real handwriting, no formal adoption','teacher_sha256':EXPECTED,'dictionary_classes':len(labels),'parameters':params,'dataset':{k:v for k,v in manifest.items() if not k.startswith('actual_')}}
 rs=session(args.teacher/'rec/inference.ort');ds=session(args.teacher/'det/inference.ort')
 ti,tp,ta,_=teacher_rec(rs,tr,labels);base=teacher_rec(rs,te,labels,cache=False)
 result['teacher_recognition']=rec_metrics(te,base,base)
 (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 result['rec_training']=fit_rec(r,tr,ti,tp,ta,labels,args.rec_steps,args.batch,20261225)
 pp,secs=predict_rec(r,te,labels);result['fp32_recognition']=rec_metrics(te,pp,base);result['fp32_recognition']['seconds']=secs
 print('REC teacher CER',result['teacher_recognition']['cer'],'student',result['fp32_recognition']['cer'],flush=True)
 (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 dt,de=make_pages(tr,te,n=256);td=teacher_det(ds,dt);ed=teacher_det(ds,de)
 result['det_training']=fit_det(d,dt,td,args.det_steps,20261226)
 result['fp32_detection']=det_metrics(d,de,ed)
 result['packed_student']=pack_weights([('rec',r),('det',d)],out/'student-weight-prototype.zip',labels)
 pp,secs=predict_rec(r,te,labels);result['q8_storage_recognition']=rec_metrics(te,pp,base);result['q8_storage_recognition']['seconds']=secs
 result['q8_storage_detection']=det_metrics(d,de,ed)
 # Strict no-regression on holdout is necessary, not sufficient for adoption.
 result['synthetic_recognition_gate']=result['q8_storage_recognition']['regressions']==0
 result['synthetic_detection_gate']=result['q8_storage_detection']['iou_min']>=.98 and result['q8_storage_detection']['blank_false_positive_pixels']==0 and all(a==b for a,b in result['q8_storage_detection']['teacher_student_components'])
 result['formal_release_eligible']=False
 (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print('FINAL',json.dumps({k:v for k,v in result.items() if k in ['parameters','packed_student','synthetic_recognition_gate','synthetic_detection_gate','formal_release_eligible']}),flush=True)
if __name__=='__main__':main()
