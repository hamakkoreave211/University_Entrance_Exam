"""V3.2: fixed teacher, wide glyph visual training and diverse line distillation.
Select only on the previous development sets; new holdout never enters training/selection."""
import argparse,copy,hashlib,json,math,random,time,zipfile
from pathlib import Path
import numpy as np,torch,yaml
from torch import nn
from torch.nn import functional as F
from train import EXPECTED,sha,session,run,decode,rec_metrics,predict_rec
from latent_cnn import cache_teacher,pack
from continue_v3 import load_prior,render
from next_curriculum import GlyphDeck,text_rows,ctc_frames,render_safe
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=5600);p.add_argument('--lines',type=int,default=1800);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(20270523);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(20270523)
 for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
 labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
 previous=json.loads((a.prior/'report.json').read_text());path=a.prior/'v3-refined-recognition-weights.zip';assert sha(path)==previous['packed_recognition']['sha256']
 m,w,b,header=load_prior(path,a.teacher,labels);s=session(a.teacher/'rec/inference.ort')
 dev=[];teachers=[]
 for key,base,delta in [('original',20261225+99991,1),('fresh',20270411,19)]:
  cases=previous['after_q8_'+key]['cases']
  dev.extend(render(r['truth'],r['group'],base+i*delta,True) for i,r in enumerate(cases));teachers.extend(r['teacher'] for r in cases)
 used={r[0] for r in dev};train=text_rows(labels,used,a.lines,20270523)
 hold=text_rows(labels,used,144,20281109,True);assert not {t for t,g in train}&{t for t,g in hold}
 # Exact current teacher predictions are checked for old dev inputs.
 actual=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in dev];assert actual==teachers
 hold=[render(t,g,20281109+i*23,True) for i,(t,g) in enumerate(hold)];bt=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in hold]
 baseline_dev,_=predict_rec(m,dev,labels);baseline_hold,_=predict_rec(m,hold,labels)
 report={'scope':'synthetic only, no Android or formal adoption','teacher_hashes':EXPECTED,'prior_weight_sha256':sha(path),'train_lines':len(train),'train_texts':train,'new_holdout_text_disjoint':True,'development_baseline':rec_metrics(dev,baseline_dev,teachers),'new_holdout_baseline':rec_metrics(hold,baseline_hold,bt),'formal_release_eligible':False,'history':[]}
 def save(): (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 save();lut={c:i for i,c in enumerate(labels)};groups={}
 for i,(t,g) in enumerate(train):
  r=render_safe(t,g,20270523+i*23,False);groups.setdefault(r[2].shape[-1],[]).append(r)
 report['ctc_preflight']={'lines':sum(len(v) for v in groups.values()),'max_width':max(groups),'min_slack_frames':min(width//8-ctc_frames(r[0]) for width,rows in groups.items() for r in rows)}
 assert report['ctc_preflight']['min_slack_frames']>=8;save()
 buckets=[];cache_stats=[]
 for width,rows in sorted(groups.items()):
  z,idx,pr,al,tp,info=cache_teacher(s,rows,w,b,labels);cache_stats.append(info)
  buckets.append((np.stack([r[2] for r in rows]),z,idx,pr,al,[[lut[c] for c in r[0]] for r in rows],np.array([2. if r[1] in ('math','mixed','score') else 1. for r in rows])))
 report['teacher_feature_recovery']=cache_stats;deck=GlyphDeck(labels)
 bp=np.array([len(k[0]) for k in buckets],dtype='f8');bp/=bp.sum()
 opt=torch.optim.AdamW(m.visual.parameters(),lr=.00065,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
 def truth(log,chosen):
  assert all(ctc_frames(r)<=log.shape[1] for r in chosen), (log.shape,[ctc_frames(r) for r in chosen])
  lens=torch.tensor([len(r) for r in chosen]);tg=torch.tensor([v for r in chosen for v in r])
  return ctc(log.transpose(0,1).contiguous(),tg,torch.full((len(chosen),),log.shape[1],dtype=torch.long),lens)
 def score(r):return r['errors']+r['strict_errors']+3*r['regressions']+7*r['critical_regressions']
 best=score(report['development_baseline']);best_step=0;best_sd=copy.deepcopy(m.visual.state_dict());t0=time.perf_counter()
 for step in range(a.steps):
  m.train()
  if step%2==0:
   x,ids,positions=deck.batch(8);l=m(torch.from_numpy(x));log=F.log_softmax(l,dim=-1)
   centers=log[torch.arange(8)[:,None],torch.from_numpy(positions).long(),torch.from_numpy(ids).long()]
   loss=truth(log,ids.tolist())+.45*(-centers.mean())
  else:
   x,z,idx,pr,al,targets,prior=buckets[int(rng.choice(len(buckets),p=bp))];bs=max(3,min(8,6144//x.shape[-1]));j=rng.choice(len(x),bs,p=prior/prior.sum(),replace=len(x)<bs)
   h,l=m(torch.from_numpy(x[j]).float(),True);log=F.log_softmax(l,dim=-1);A=torch.from_numpy(al[j]).long();P=torch.from_numpy(pr[j]).float();I=torch.from_numpy(idx[j]).long();weights=torch.where(A==0,.35,3.)
   norm=(torch.from_numpy(z[j]).float()-m.mean)/m.std
   latent=(F.smooth_l1_loss(h,norm,reduction='none').mean(-1)*weights).sum()/weights.sum()
   top=log.gather(-1,I);kd=-(P*top).sum(-1)-(1-P.sum(-1).clamp(0,1))*torch.log1p(-top.exp().sum(-1).clamp(max=1-1e-7));kd=(kd*weights).sum()/weights.sum()
   align=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*weights).sum()/weights.sum()
   loss=1.8*latent+.65*kd+.65*align+1.15*truth(log,[targets[int(i)] for i in j])
  assert torch.isfinite(loss),(step,loss)
  for g in opt.param_groups:g['lr']=.00065*(.15+.85*(1+math.cos(math.pi*step/a.steps))/2)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.,error_if_nonfinite=True);opt.step()
  if (step+1)%100==0:print(step+1,float(loss.detach()),'glyph coverage',int((deck.count>0).sum()),flush=True)
  if (step+1)%700==0 or step+1==a.steps:
   # Evaluate the actual Q8 serialization; restore FP training state afterward.
   fp=copy.deepcopy(m.visual.state_dict());candidate=a.out/'candidate.zip';info=pack(m,candidate,labels,header);y,_=predict_rec(m,dev,labels);r=rec_metrics(dev,y,teachers);value=score(r)
   report['history'].append({'step':step+1,'dev_score':value,'cer':r['cer'],'strict_errors':r['strict_errors'],'teacher_regressions':r['regressions'],'critical_regressions':r['critical_regressions'],'packed_bytes':info['bytes']})
   if value<best:
    best=value;best_step=step+1;best_sd=copy.deepcopy(m.visual.state_dict());(a.out/'best-dev-weights.zip').write_bytes(candidate.read_bytes())
    report['best_dev_checkpoint']={'step':best_step,'score':best,'packed':info}
   m.visual.load_state_dict(fp);candidate.unlink();report['steps_completed']=step+1;save();print('dev',report['history'][-1],flush=True)
 m.visual.load_state_dict(best_sd);report['selected_step']=best_step;report['glyph_stats']={'drawable_labels':len(deck.fonts),'visited_labels':int((deck.count>0).sum()),'exposures':int(deck.count.sum()),'cycles_started':deck.cycles,'min_exposures':min(int(deck.count[i]) for i in deck.fonts),'counts':deck.count.tolist()}
 report['packed_recognition']=pack(m,a.out/'v3-next-recognition-weights.zip',labels,header)
 y,_=predict_rec(m,dev,labels);report['development_final']=rec_metrics(dev,y,teachers)
 y,_=predict_rec(m,hold,labels);report['new_holdout_final']=rec_metrics(hold,y,bt)
 report['synthetic_recognition_gate']=report['development_final']['regressions']==0 and report['new_holdout_final']['regressions']==0
 report['training_seconds']=time.perf_counter()-t0;save();(a.out/'best-dev-weights.zip').unlink(missing_ok=True);print('FINAL',report['selected_step'],report['packed_recognition'],report['new_holdout_final']['cer'],flush=True)
if __name__=='__main__':main()
