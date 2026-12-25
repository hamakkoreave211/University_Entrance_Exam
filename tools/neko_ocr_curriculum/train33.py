"""V3.3 expanded detail residual and contextual rare glyph teacher replay.
No production integration. Preserve full head and all dictionary classes."""
from pathlib import Path
import argparse,copy,json,math,random,time,hashlib,zipfile
import numpy as np,torch,yaml
from torch import nn
from torch.nn import functional as F
from train import EXPECTED,sha,session,run,decode,rec_metrics,predict_rec,edit,compact
from latent_cnn import Visual,cache_teacher,pack
from student import DS
from continue_v3 import load_prior
from next_curriculum import GlyphDeck,ctc_frames
from curriculum33 import create,legacy,natural,train_render
class DetailVisual(Visual):
 def __init__(self):
  super().__init__()
  # Preserve the old model initially; the new path observes earlier spatial features.
  self.detail=nn.Sequential(DS(32,40,(2,2)),DS(40,48,(2,1)))
  self.detail_proj=nn.Linear(144,96)
  self.refine=nn.Sequential(nn.Linear(96,144),nn.GELU(),nn.Linear(144,96))
  nn.init.zeros_(self.detail_proj.weight);nn.init.zeros_(self.detail_proj.bias)
  nn.init.zeros_(self.refine[2].weight);nn.init.zeros_(self.refine[2].bias)
 def forward(self,x):
  early=self.body[1](self.body[0](x))
  z=early
  for block in self.body[2:]:z=block(z)
  assert z.shape[2]==3
  v=self.project(z.permute(0,3,1,2).flatten(2))
  d=self.detail(early);assert d.shape[2]==3 and d.shape[-1]==z.shape[-1]
  v=v+self.detail_proj(d.permute(0,3,1,2).flatten(2))
  v=v+self.context(v.transpose(1,2)).transpose(1,2)
  v=v+self.refine(v)
  y,_=self.gru(v);return y+self.skip(v)
def metrics_simple(rows,p,base):return rec_metrics(rows,p,base)
def record(m,rows,base,labels):
 y,t=predict_rec(m,rows,labels);r=rec_metrics(rows,y,base);r['seconds']=t
 return r
def score(r):return r['errors']+r['strict_errors']+3*r['regressions']+7*r['critical_regressions']
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=5600);p.add_argument('--edu',type=int,default=1800);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(20280517);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(20280517)
 for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
 labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
 prior=json.loads((a.prior/'report.json').read_text());path=a.prior/'v3-next-recognition-weights.zip';assert sha(path)==prior['packed_recognition']['sha256']
 m,w,b,header=load_prior(path,a.teacher,labels);s=session(a.teacher/'rec/inference.ort')
 prev=prior['development_final']['cases'];old=prior['new_holdout_final']['cases']
 tuples=[(q,20261225+99991+i) for i,q in enumerate(prev[:64])]+[(q,20270411+i*19) for i,q in enumerate(prev[64:])]+[(q,20281109+i*23) for i,q in enumerate(old)]
 legacy_rows=[legacy(q['truth'],q['group'],seed) for q,seed in tuples]
 dev=[natural(q['truth'],q['group'],seed,True) for q,seed in tuples]
 bt_old=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in legacy_rows];assert bt_old==[q['teacher'] for q,_ in tuples]
 old_eval=record(m,legacy_rows,bt_old,labels);assert [q['student'] for q in old_eval['cases']]==[q['student'] for q,_ in tuples]
 bt=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in dev]
 base_dev=record(m,dev,bt,labels)
 old_params=sum(x.numel() for x in m.visual.parameters());v=DetailVisual();missing,unexpected=v.load_state_dict(m.visual.state_dict(),strict=False)
 assert not unexpected and missing and all(k.startswith(('detail.','detail_proj.','refine.')) for k in missing)
 m.visual=v;new_params=sum(x.numel() for x in v.parameters())
 warm=record(m,dev,bt,labels);assert [q['student'] for q in warm['cases']]==[q['student'] for q in base_dev['cases']]
 # Exclude all recorded V3.2 training + prior development/holdout text.
 used={q['truth'] for q,_ in tuples};u0=len(used);used.update(t for t,g in prior['train_texts'])
 train,glyphs=create(labels,used,20280517,a.edu,True,False)
 hold,_=create(labels,used,20291117,192,False,True)
 assert not {t for t,g in train}&{t for t,g in hold}
 hold=[natural(t,g,20291117+i*31,True) for i,(t,g) in enumerate(hold)]
 bh=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in hold]
 base_hold=record(m,hold,bh,labels)
 report={'scope':'synthetic only; current teacher verified; experimental extra spatial+temporal residual, no Android integration; final holdout excluded from selection','architecture':'detail-residual-v33','prior_weight_sha256':sha(path),'teacher_hashes':EXPECTED,'old_visual_params':old_params,'new_visual_params':new_params,'warmstart_predictions_exact':True,'previous_legacy_evaluation':old_eval,'development_baseline_natural':base_dev,'independent_holdout_baseline':base_hold,'train_lines':len(train),'train_texts':train,'rare_training_labels':len(glyphs),'excluded_prior_dev_and_train_texts':u0+len(set(t for t,g in prior['train_texts'])),'new_holdout_text_disjoint':True,'formal_release_eligible':False,'history':[]}
 def save():(a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 save();lut={c:i for i,c in enumerate(labels)};groups={}
 for i,(t,g) in enumerate(train):
  row=train_render(t,g,20280517+i*37);groups.setdefault(row[2].shape[-1],[]).append(row)
 report['ctc_preflight']={'lines':sum(len(r) for r in groups.values()),'max_width':max(groups),'min_slack_frames':min(k//8-ctc_frames(r[0]) for k,rows in groups.items() for r in rows)};assert report['ctc_preflight']['min_slack_frames']>=8;save()
 buckets=[];stats=[]
 for width,rows in sorted(groups.items()):
  z,idx,pr,al,tp,info=cache_teacher(s,rows,w,b,labels);stats.append(info)
  target=[[lut[c] for c in r[0]] for r in rows]
  # Never blindly imitate the teacher's wrong string. Reliability modulates KD.
  ptxt=[''.join(labels[int(j)] for i,j in enumerate(t) if j!=0 and (i==0 or j!=t[i-1])) for t in tp]
  reliable=np.array([max(.2,1-edit(compact(r[0]),compact(q))/max(1,len(compact(r[0])))) for r,q in zip(rows,ptxt)],'f4')
  by_group=np.array([2.1 if r[1]=='en' else 1.4 if r[1] in ('math','score','mixed') else 1. if r[1]=='jp' else .85 for r in rows],'f8')
  buckets.append({'x':np.stack([r[2] for r in rows]),'z':z,'idx':idx,'prob':pr,'align':al,'targets':target,'reliable':reliable,'prior':by_group,'group':[r[1] for r in rows]})
 report['teacher_feature_recovery']=stats;bp=np.array([len(b['x']) for b in buckets],dtype='f8');bp/=bp.sum()
 deck=GlyphDeck(labels,20280517);opt=torch.optim.AdamW(m.visual.parameters(),lr=.00075,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
 def truth(log,chosen):
  assert all(ctc_frames(r)<=log.shape[1] for r in chosen)
  return ctc(log.transpose(0,1).contiguous(),torch.tensor([q for r in chosen for q in r]),torch.full((len(chosen),),log.shape[1],dtype=torch.long),torch.tensor([len(r) for r in chosen]))
 best=score(base_dev);best_step=0;best_sd=copy.deepcopy(m.visual.state_dict());start=time.perf_counter();sampled={}
 # Retain an actual old model on disk if no expanded candidate improves development.
 for step in range(a.steps):
  m.train()
  if step%8==0:
   x,ids,pos=deck.batch(8);log=F.log_softmax(m(torch.from_numpy(x)),dim=-1)
   loss=truth(log,ids.tolist())+.25*(-log[torch.arange(8)[:,None],torch.from_numpy(pos).long(),torch.from_numpy(ids).long()].mean())
  else:
   bucket=buckets[int(rng.choice(len(buckets),p=bp))];x=bucket['x'];pr=bucket['prior'];bs=max(3,min(8,6144//x.shape[-1]));j=rng.choice(len(x),bs,p=pr/pr.sum(),replace=len(x)<bs)
   h,l=m(torch.from_numpy(x[j]).float(),True);log=F.log_softmax(l,dim=-1);A=torch.from_numpy(bucket['align'][j]).long();P=torch.from_numpy(bucket['prob'][j]).float();I=torch.from_numpy(bucket['idx'][j]).long()
   weights=torch.where(A==0,.30,2.8);reliability=torch.from_numpy(bucket['reliable'][j])[:,None]
   norm=(torch.from_numpy(bucket['z'][j]).float()-m.mean)/m.std
   latent=(F.smooth_l1_loss(h,norm,reduction='none').mean(-1)*weights).sum()/weights.sum()
   top=log.gather(-1,I);kd=-(P*top).sum(-1)-(1-P.sum(-1).clamp(0,1))*torch.log1p(-top.exp().sum(-1).clamp(max=1-1e-7));kd=(kd*weights*reliability).sum()/weights.sum()
   align=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*weights).sum()/weights.sum()
   chosen=[bucket['targets'][int(i)] for i in j]
   loss=1.65*latent+.55*kd+.75*align+1.45*truth(log,chosen)
   for ix in j:gr=bucket['group'][int(ix)];sampled[gr]=sampled.get(gr,0)+1
  assert torch.isfinite(loss),(step,loss)
  for g in opt.param_groups:g['lr']=.00075*(.15+.85*(1+math.cos(math.pi*step/a.steps))/2)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.,error_if_nonfinite=True);opt.step()
  if (step+1)%100==0:print(step+1,float(loss.detach()),flush=True)
  if (step+1)%700==0 or step+1==a.steps:
   fp=copy.deepcopy(m.visual.state_dict());candidate=a.out/'candidate.zip';info=pack(m,candidate,labels,header);r=record(m,dev,bt,labels);value=score(r)
   report['history'].append({'step':step+1,'dev_score':value,'cer':r['cer'],'strict_errors':r['strict_errors'],'regressions':r['regressions'],'critical_regressions':r['critical_regressions'],'packed_bytes':info['bytes']})
   if value<best:
    best=value;best_step=step+1;best_sd=copy.deepcopy(m.visual.state_dict());(a.out/'best-dev-weights.zip').write_bytes(candidate.read_bytes())
   m.visual.load_state_dict(fp);candidate.unlink();report['steps_completed']=step+1;save();print('dev',report['history'][-1],flush=True)
 report['selected_step']=best_step;report['sampled_training_groups']=sampled;report['glyph_stats']={'drawable_labels':len(deck.fonts),'visited_labels':int((deck.count>0).sum()),'exposures':int(deck.count.sum())}
 if best_step==0:
  # No PP-OCR regression claims: retain the prior exact file, not a larger baseline.
  m,_,_,_=load_prior(path,a.teacher,labels);out=a.out/'v33-recognition-weights.zip';out.write_bytes(path.read_bytes());report['packed_recognition']=prior['packed_recognition'];report['architecture']='original-v32'
 else:
  m.visual.load_state_dict(best_sd);out=a.out/'v33-recognition-weights.zip';report['packed_recognition']=pack(m,out,labels,header)
 report['development_final']=record(m,dev,bt,labels);report['independent_holdout_final']=record(m,hold,bh,labels)
 report['synthetic_recognition_gate']=report['development_final']['regressions']==0 and report['independent_holdout_final']['regressions']==0
 report['seconds']=time.perf_counter()-start;save();(a.out/'best-dev-weights.zip').unlink(missing_ok=True);print('FINAL',best_step,report['packed_recognition'],report['independent_holdout_final']['cer'],flush=True)
if __name__=='__main__':main()
