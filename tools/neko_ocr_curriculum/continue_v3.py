"""Warm-start V3 from its actual trained weights. Variable-width buckets,
new text curriculum, hard-example sampling, and independent heldout evaluation.
No production integration; previous V3 must have successfully completed.
"""
import argparse,io,json,math,random,time,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from train import EXPECTED,sha,session,run,decode,rec_metrics,edit,compact,predict_rec
from latent_cnn import Model,cache_teacher,pack
from teacher_head import head
from head_codec import quant
from synthetic import make_rec,make_text,draw_line,rec_tensor,TEST_FONTS,FALLBACK,supported_text
import unicodedata
def load_prior(path,teacher,labels):
 w,b,_=head(teacher/'rec/inference.ort');w0=w-w.mean(0);qw,header=quant(w0,b,5,120)
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None and json.loads(z.read('labels.json'))==labels and z.read('head.nkh')==header
  manifest=json.loads(z.read('manifest.json'));assert manifest['format']=='NKO-v3-recognition'
  def read(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
  m=Model(qw,b,read('mean'),read('std'));sd={}
  for k,t in m.visual.state_dict().items():
   a=read(k+'.q').astype('f4')*read(k+'.scale') if manifest['visual_weights'][k]=='q8' else read(k+'.raw')
   assert a.shape==tuple(t.shape) and np.isfinite(a).all();sd[k]=torch.from_numpy(np.array(a,copy=True))
  m.visual.load_state_dict(sd,strict=True)
 return m,w,b,header
def render(t,g,seed,held):
 im=draw_line(t,random.Random(seed),held);width=min(960,max(320,math.ceil(im.width*48/im.height/32)*32));x,n=rec_tensor(im,width)
 return (t,g,x if held else x.astype('f2'),n)
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('out',type=Path);p.add_argument('--lines',type=int,default=6144);p.add_argument('--steps',type=int,default=3200);p.add_argument('--batch',type=int,default=8);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(20270131);np.random.seed(20270131);random.seed(20270131);torch.set_num_threads(3);torch.set_num_interop_threads(1)
 for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
 labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
 prior_report=json.loads((a.prior/'report.json').read_text());assert 'visual_q8_head_q5' in prior_report
 prior_weights=a.prior/'v3-recognition-weights.zip';assert sha(prior_weights)==prior_report['packed_recognition']['sha256']
 prior_manifest=json.loads((a.prior/'dataset-manifest.json').read_text());used={v['text'] for v in prior_manifest['actual_train_texts']}
 m,w,b,header=load_prior(prior_weights,a.teacher,labels)
 # Keep the original fixed evaluation texts and images exactly for comparison.
 tr,te,man=make_rec(labels,a.lines,seed=20270131);textrows=[(t,g) for t,g,_,_ in tr if t not in used];del tr
 assert len(textrows)>=4500 and not used.intersection(t for t,g in textrows)
 from synthetic import HOLDOUT
 te=[render(t,g,20261225+99991+i*2+j,True) for i,(g,t) in enumerate(HOLDOUT) for j in range(2)]
 used.update(t for t,g in textrows);used.update(t for t,_,_,_ in te)
 paths=TEST_FONTS+[FALLBACK];pool=[ch for ch in labels if len(ch)==1 and unicodedata.category(ch)[0] in 'LMNS' and not ch.isspace() and supported_text(ch,paths)];known=set(labels);rr=random.Random(20270411);fresh=[];i=0
 while len(fresh)<128:
  t,g=make_text(rr,i,labels,pool);i+=1;assert i<20000
  if t in used or not set(t)<=known or not supported_text(t,paths):continue
  used.add(t);fresh.append(render(t,g,20270411+len(fresh)*19,True))
 s=session(a.teacher/'rec/inference.ort')
 def baseline(rows):return [decode(run(s,x[None]),labels)[0] for _,_,x,_ in rows]
 bt,bf=baseline(te),baseline(fresh);prev,_=predict_rec(m,te,labels);prevf,_=predict_rec(m,fresh,labels)
 report={'scope':'warm-start from completed V3; synthetic only, recognition only, no Android/no release','teacher_hashes':EXPECTED,'previous_weights_sha256':sha(prior_weights),'training_lines':len(textrows),'training_unique_labels':len(set(''.join(t for t,g in textrows))),'prior_training_text_overlap':0,'before_original_holdout':rec_metrics(te,prev,bt),'before_fresh_holdout':rec_metrics(fresh,prevf,bf),'teacher_original_holdout':rec_metrics(te,bt,bt),'teacher_fresh_holdout':rec_metrics(fresh,bf,bf),'formal_release_eligible':False}
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('Prior original CER',report['before_original_holdout']['cer'],'fresh CER',report['before_fresh_holdout']['cer'],flush=True)
 # Re-render all inputs at their natural aspect ratio. Cache teacher latent per
 # width bucket, eliminating padding-length distribution shift in biGRU.
 groups={}
 for j,(t,g) in enumerate(textrows):
  z=render(t,g,20270131+j*23,False);groups.setdefault(z[2].shape[-1],[]).append(z)
 buckets=[];lut={c:i for i,c in enumerate(labels)};n_total=0;recframes=[]
 for width,rows in sorted(groups.items()):
  z,idx,pr,al,tp,info=cache_teacher(s,rows,w,b,labels);recframes.append(info)
  x=np.stack([r[2] for r in rows]);tg=[[lut[c] for c in r[0]] for r in rows];priority=np.array([.8 if r[1].startswith('coverage') else 1.6 for r in rows],dtype='f8')
  buckets.append({'width':width,'rows':rows,'x':x,'z':z,'idx':idx,'probs':pr,'a':al,'targets':tg,'priority':priority});n_total+=len(rows)
 rng=np.random.default_rng(20270131);bp=np.array([len(k['rows']) for k in buckets],dtype='f8');bp/=bp.sum()
 report['teacher_feature_recovery']=recframes;report['buckets']=[{'width':k['width'],'lines':len(k['rows'])} for k in buckets]
 opt=torch.optim.AdamW(m.visual.parameters(),lr=.0008,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False);history=[];start=time.perf_counter();m.train()
 for step in range(a.steps):
  d=buckets[int(rng.choice(len(buckets),p=bp))];priority=d['priority'];j=rng.choice(len(priority),size=a.batch,replace=len(priority)<a.batch,p=priority/priority.sum())
  x=torch.from_numpy(d['x'][j]).float();t=torch.from_numpy(d['z'][j]).float();I=torch.from_numpy(d['idx'][j]).long();P=torch.from_numpy(d['probs'][j]).float();A=torch.from_numpy(d['a'][j]).long()
  h,l=m(x,True);assert h.shape==t.shape;log=F.log_softmax(l,dim=-1);norm=(t-m.mean)/m.std
  weight=torch.where(A==0,.35,3.).float()
  latent=(F.smooth_l1_loss(h,norm,reduction='none').mean(-1)*weight).sum()/weight.sum()
  top=log.gather(-1,I);mass=P.sum(-1).clamp(0,1);model_mass=top.exp().sum(-1).clamp(max=1-1e-7)
  kd=-(P*top).sum(-1)-(1-mass)*torch.log1p(-model_mass);kd=(kd*weight).sum()/weight.sum()
  align=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*weight).sum()/weight.sum()
  chosen=[d['targets'][int(k)] for k in j];tg=torch.tensor([v for r in chosen for v in r],dtype=torch.long);lens=torch.tensor([len(r) for r in chosen])
  truth=ctc(log.transpose(0,1).contiguous(),tg,torch.full((len(j),),log.shape[1],dtype=torch.long),lens)
  loss=1.8*latent+.65*kd+.65*align+1.05*truth
  assert torch.isfinite(loss),(step,loss)
  for g in opt.param_groups:g['lr']=.0008*(.15+.85*(1+math.cos(math.pi*step/a.steps))/2)
  # Mine hard examples from the training batches only; capped weights preserve
  # rare coverage instead of replacing it by the heldout set.
  with torch.no_grad():
   decoded=decode(l.detach().numpy(),labels)
   for ix,q in zip(j,decoded):
    text=d['rows'][int(ix)][0];err=edit(compact(text),compact(q))/max(1,len(compact(text)));base=.8 if d['rows'][int(ix)][1].startswith('coverage') else 1.6
    priority[ix]=.8*priority[ix]+.2*base*(1+min(2,err*2))
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.);opt.step()
  if step%80==0 or step==a.steps-1:
   entry={'step':step+1,'loss':float(loss.detach()),'latent':float(latent.detach()),'kd':float(kd.detach()),'ctc':float(truth.detach()),'width':d['width']};history.append(entry);print(entry,flush=True)
  if (step+1)%400==0:
   torch.save(m.visual.state_dict(),a.out/'visual-checkpoint.pt')
   report['training_progress']={'steps':step+1,'seconds':time.perf_counter()-start,'history':history};(a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 report['training_progress']={'steps':a.steps,'seconds':time.perf_counter()-start,'history':history}
 y,_=predict_rec(m,te,labels);report['after_fp32_visual_original']=rec_metrics(te,y,bt);y,_=predict_rec(m,fresh,labels);report['after_fp32_visual_fresh']=rec_metrics(fresh,y,bf)
 report['packed_recognition']=pack(m,a.out/'v3-refined-recognition-weights.zip',labels,header)
 y,secs=predict_rec(m,te,labels);report['after_q8_original']=rec_metrics(te,y,bt);report['after_q8_original']['seconds']=secs
 y,secs=predict_rec(m,fresh,labels);report['after_q8_fresh']=rec_metrics(fresh,y,bf);report['after_q8_fresh']['seconds']=secs
 report['synthetic_recognition_gate']=report['after_q8_original']['regressions']==0 and report['after_q8_fresh']['regressions']==0
 report['formal_release_eligible']=False
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('FINAL',report['packed_recognition'],report['after_q8_original']['cer'],report['after_q8_fresh']['cer'],report['synthetic_recognition_gate'],flush=True)
if __name__=='__main__':main()
