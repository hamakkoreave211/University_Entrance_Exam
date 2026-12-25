"""V3 compact CNN/temporal encoder, teacher latent + CTC distillation.
Run with the V2 fixed teacher and curriculum files. No production integration.
"""
from pathlib import Path
import sys,io,json,time,zipfile,hashlib,argparse,random,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml
# The V3 files are placed beside the existing V2 train.py/student.py/synthetic.py in CI.
from train import EXPECTED,sha,session,run,forced_alignment,decode,rec_metrics,predict_rec
from student import Conv,DS
from synthetic import make_rec
from teacher_head import head
from head_codec import quant
class Visual(nn.Module):
 def __init__(self):
  super().__init__()
  self.body=nn.Sequential(Conv(3,20,3,(2,2)),DS(20,32,(2,2)),DS(32,48,(2,2)),DS(48,64,(2,1)),DS(64,80),DS(80,80))
  # Keep all three vertical feature bins instead of averaging them away.
  self.project=nn.Sequential(nn.Linear(240,96),nn.LayerNorm(96),nn.GELU())
  self.context=nn.Sequential(nn.Conv1d(96,96,5,padding=2,groups=96),nn.Conv1d(96,96,1),nn.GELU(),nn.Conv1d(96,96,5,padding=4,dilation=2,groups=96),nn.Conv1d(96,96,1))
  self.gru=nn.GRU(96,60,batch_first=True,bidirectional=True)
  self.skip=nn.Linear(96,120)
 def forward(self,x):
  z=self.body(x);assert z.shape[2]==3
  z=self.project(z.permute(0,3,1,2).flatten(2));z=z+self.context(z.transpose(1,2)).transpose(1,2)
  y,_=self.gru(z);return y+self.skip(z)
class Model(nn.Module):
 def __init__(self,w,b,mean,std):
  super().__init__();self.visual=Visual()
  for name,x in [('W',w),('b',b),('mean',mean),('std',std)]:self.register_buffer(name,torch.from_numpy(x.copy()))
 def forward(self,x,features=False):
  y=self.visual(x);pred=F.linear(y*self.std+self.mean,self.W,self.b)
  return (y,pred) if features else pred
def cache_teacher(s,rows,w,b,labels):
 center=w-w.mean(0);bb=b-b.mean()
 inv=np.linalg.pinv(center.astype('f8'),rcond=1e-10).astype('f4')
 target=[];ids=[];probs=[];align=[];top=[];matches=frames=clips=0;t=time.perf_counter();lut={c:i for i,c in enumerate(labels)}
 for i in range(0,len(rows),4):
  group=rows[i:i+4];x=np.stack([a[2] for a in group]);p=run(s,x)
  assert p.shape==(len(group),x.shape[-1]//8,len(labels)) and np.isfinite(p).all()
  q=p.reshape(-1,len(labels));log=np.log(np.maximum(q,1e-35));z=(log-log.mean(1,keepdims=True)-bb)@inv.T
  for j in np.flatnonzero((q<1e-34).any(1)):
   good=q[j]>1e-30
   if good.sum()>120:
    a=w[good].astype('f8');a-=a.mean(0);g=log[j,good].astype('f8')-b[good];g-=g.mean();z[j]=np.linalg.lstsq(a,g,rcond=1e-10)[0]
   clips+=1
  t1=q.argmax(1);matches+=int(((z@w.T+b).argmax(1)==t1).sum());frames+=len(t1)
  z=z.reshape(*p.shape[:2],120);k=np.argpartition(p,-16,axis=-1)[...,-16:];v=np.take_along_axis(p,k,axis=-1)
  target.append(z.astype('f2'));ids.append(k.astype('i4'));probs.append(v.astype('f2'));top.append(t1.reshape(p.shape[:2]).astype('i4'))
  align.extend(forced_alignment(y,a[0],labels,lut) for y,a in zip(p,group))
  if i%128==0:print('Teacher latent cache',i,'/',len(rows),flush=True)
 z=np.concatenate(target);idx=np.concatenate(ids);pr=np.concatenate(probs);a=np.stack(align);tp=np.concatenate(top)
 return z,idx,pr,a,tp,{'frames':frames,'matching_reconstruction_frames':matches,'clipped_frames':clips,'seconds':time.perf_counter()-t}
def train_visual(m,rows,cache,labels,steps,batch,seed):
 z,idx,probs,a,tp,_=cache;rng=np.random.default_rng(seed);lut={c:i for i,c in enumerate(labels)}
 edu=np.array([i for i,r in enumerate(rows) if not r[1].startswith('coverage')]);rare=np.array([i for i,r in enumerate(rows) if r[1].startswith('coverage')]);assert len(edu)>0 and len(rare)>0
 x=np.stack([r[2] for r in rows]);targets=[[lut[c] for c in r[0]] for r in rows]
 opt=torch.optim.AdamW(m.visual.parameters(),lr=.0017,weight_decay=.0002);criterion=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
 hist=[];t=time.perf_counter();m.train()
 for k in range(steps):
  # Prioritize educational text but continue sampling the broad alphabet.
  nq=round(batch*.5) if k<steps*.3 else round(batch*.75)
  j=np.r_[rng.choice(edu,nq,replace=False),rng.choice(rare,batch-nq,replace=False)];rng.shuffle(j)
  xt=torch.from_numpy(x[j]).float();tt=torch.from_numpy(z[j]).float();I=torch.from_numpy(idx[j]).long();P=torch.from_numpy(probs[j]).float();A=torch.from_numpy(a[j]).long()
  f,logits=m(xt,True);assert f.shape==tt.shape
  log=F.log_softmax(logits,dim=-1);norm=(tt-m.mean)/m.std
  weight=torch.where(A==0,.3,3.).float()
  latent=(F.smooth_l1_loss(f,norm,reduction='none').mean(-1)*weight).sum()/weight.sum()
  top=log.gather(-1,I);mass=P.sum(-1).clamp(0,1);model_mass=top.exp().sum(-1).clamp(max=1.-1e-7)
  kd=(-(P*top).sum(-1)-(1-mass)*torch.log1p(-model_mass))
  kd=(kd*weight).sum()/weight.sum()
  al=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*weight).sum()/weight.sum()
  chosen=[targets[int(i)] for i in j];tg=torch.tensor([v for c in chosen for v in c],dtype=torch.long);lens=torch.tensor([len(c) for c in chosen],dtype=torch.long)
  ct=criterion(log.transpose(0,1).contiguous(),tg,torch.full((len(j),),log.shape[1],dtype=torch.long),lens)
  loss=2.5*latent+.55*kd+.5*al+.85*ct
  assert torch.isfinite(loss),(k,loss)
  if k>=steps*.8:
   for gr in opt.param_groups:gr['lr']=.0005
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.);opt.step()
  if k%40==0 or k==steps-1:
   item={'step':k+1,'loss':float(loss.detach()),'latent':float(latent.detach()),'kd':float(kd.detach()),'ctc':float(ct.detach()),'alignment':float(al.detach())};hist.append(item);print(item,flush=True)
 return {'steps':steps,'seconds':time.perf_counter()-t,'history':hist,'education_rows':len(edu),'coverage_rows':len(rare)}
def pack(m,path,labels,header):
 meta={}
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  def write(k,a):
   f=io.BytesIO();np.save(f,a,allow_pickle=False);z.writestr(k+'.npy',f.getvalue())
  for k,t in m.visual.state_dict().items():
   a=t.detach().cpu().numpy()
   if a.ndim>=2 and a.dtype=='float32':
    sc=np.maximum(np.max(np.abs(a),axis=tuple(range(1,a.ndim)),keepdims=True)/127,1e-10).astype('f4')
    q=np.clip(np.rint(a/sc),-127,127).astype('i1');write(k+'.q',q);write(k+'.scale',sc);meta[k]='q8'
   else:write(k+'.raw',a);meta[k]='raw'
  for k in ('mean','std'):write(k,getattr(m,k).cpu().numpy())
  z.writestr('head.nkh',header,compress_type=zipfile.ZIP_STORED);z.writestr('labels.json',json.dumps(labels,ensure_ascii=False,separators=(',',':')))
  z.writestr('manifest.json',json.dumps({'format':'NKO-v3-recognition','head_bits':5,'head_group':120,'visual_weights':meta,'scope':'recognition only, host FP32 dequantization'}))
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None and z.read('head.nkh')==header
  sd={}
  for k,t in m.visual.state_dict().items():
   def read(s):return np.load(io.BytesIO(z.read(s+'.npy')),allow_pickle=False)
   a=read(k+'.q').astype('f4')*read(k+'.scale') if meta[k]=='q8' else read(k+'.raw')
   assert a.shape==tuple(t.shape) and np.isfinite(a).all();sd[k]=torch.from_numpy(np.array(a,copy=True))
  m.visual.load_state_dict(sd,strict=True)
 return {'bytes':path.stat().st_size,'sha256':sha(path),'head_bytes':len(header)}
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('out',type=Path);p.add_argument('--lines',type=int,default=6144);p.add_argument('--steps',type=int,default=2600);p.add_argument('--batch',type=int,default=8);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(20261225);np.random.seed(20261225);random.seed(20261225);torch.set_num_threads(3);torch.set_num_interop_threads(1)
 for rel,h in EXPECTED.items():assert sha(args.teacher/rel)==h
 labels=['<blank>']+yaml.safe_load((args.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
 tr,te,manifest=make_rec(labels,args.lines);assert manifest['train_test_text_disjoint'];(args.out/'dataset-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 w,b,info=head(args.teacher/'rec/inference.ort');w0=w-w.mean(0);qw,header=quant(w0,b,5,120)
 s=session(args.teacher/'rec/inference.ort');cache=cache_teacher(s,tr,w,b,labels);z,idx,pr,a,tp,recovery=cache
 # Teacher nonblank frame statistics avoid blank-biased normalization.
 non=z[tp!=0].astype('f4');mean=non.mean(0);std=np.maximum(non.std(0),.1);del non
 base=[]
 for _,_,x,_ in te:base+=decode(run(s,x[None]),labels)
 m=Model(qw,b,mean,std);params=sum(x.numel() for x in m.visual.parameters())
 report={'scope':'synthetic only, recognition only, no Android/no adoption','teacher_hashes':EXPECTED,'teacher_feature_recovery':recovery,'visual_parameters':params,'q5_classifier_bytes':len(header),'dictionary_classes':len(labels),'dataset':{k:v for k,v in manifest.items() if not k.startswith('actual_')},'teacher':rec_metrics(te,base,base),'formal_release_eligible':False}
 (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('Visual parameters',params,'teacher recovery',recovery,flush=True)
 report['training']=train_visual(m,tr,cache,labels,args.steps,args.batch,20261225)
 y,secs=predict_rec(m,te,labels);report['visual_fp32_head_q5']=rec_metrics(te,y,base);report['visual_fp32_head_q5']['seconds']=secs
 report['packed_recognition']=pack(m,args.out/'v3-recognition-weights.zip',labels,header)
 y,secs=predict_rec(m,te,labels);report['visual_q8_head_q5']=rec_metrics(te,y,base);report['visual_q8_head_q5']['seconds']=secs;report['synthetic_recognition_gate']=report['visual_q8_head_q5']['regressions']==0
 (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('FINAL',report['packed_recognition'],report['visual_q8_head_q5']['cer'],report['synthetic_recognition_gate'],flush=True)
if __name__=='__main__':main()
