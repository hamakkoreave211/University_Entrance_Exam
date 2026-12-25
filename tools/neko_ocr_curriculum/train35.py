"""V3.5 targeted, phase-aware continuation. Keep exactly the same architecture
and Q5 head. Train on original synthetic labels, never on prior or new holdouts.
"""
from pathlib import Path
import argparse,copy,io,json,math,time,zipfile
import numpy as np,torch,yaml
from torch import nn
from torch.nn import functional as F
from train import EXPECTED,sha,session,run,decode,edit,compact
from latent_cnn import Model,cache_teacher,pack
from teacher_head import head
from head_codec import quant
from train33 import DetailVisual,record,score
from curriculum33 import create,natural
from curriculum35 import create_train,render
from next_curriculum import GlyphDeck,ctc_frames
from compact_visual import encode as encode_visual

def load_model(path,teacher,labels):
    w,b,_=head(teacher/'rec/inference.ort');qw,header=quant(w-w.mean(0),b,5,120)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and json.loads(z.read('labels.json'))==labels and z.read('head.nkh')==header
        manifest=json.loads(z.read('manifest.json'))
        def read(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
        m=Model(qw,b,read('mean'),read('std'));m.visual=DetailVisual();sd={}
        for k,t in m.visual.state_dict().items():
            a=read(k+'.q').astype('f4')*read(k+'.scale') if manifest['visual_weights'][k]=='q8' else read(k+'.raw')
            assert a.shape==tuple(t.shape) and np.isfinite(a).all()
            sd[k]=torch.from_numpy(np.array(a,copy=True))
        m.visual.load_state_dict(sd,strict=True)
    return m,w,b,header

def main():
    p=argparse.ArgumentParser()
    for k in ('teacher','prior','trained','out'):p.add_argument(k,type=Path)
    p.add_argument('--steps',type=int,default=6400);p.add_argument('--edu',type=int,default=3200);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    seed=20321226;torch.manual_seed(seed);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(seed)
    for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
    labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
    prior=json.loads((a.prior/'report.json').read_text());trained=json.loads((a.trained/'report.json').read_text());path=a.trained/'v33-recognition-weights.zip';assert sha(path)==trained['packed_recognition']['sha256']
    m,w,b,header=load_model(path,a.teacher,labels);s=session(a.teacher/'rec/inference.ort');assert sum(v.numel() for v in m.visual.parameters())==trained['new_visual_params']
    prev=prior['development_final']['cases'];old=prior['new_holdout_final']['cases'];tuples=[(q,20261225+99991+i) for i,q in enumerate(prev[:64])]+[(q,20270411+i*19) for i,q in enumerate(prev[64:])]+[(q,20281109+i*23) for i,q in enumerate(old)]
    olddev=[natural(q['truth'],q['group'],sd,True) for q,sd in tuples];oldteacher=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in olddev]
    warm=record(m,olddev,oldteacher,labels);assert [q['student'] for q in warm['cases']]==[q['student'] for q in trained['development_final']['cases']]
    used={q['truth'] for q,_ in tuples}|{t for t,g in prior['train_texts']+trained['train_texts']}|{q['truth'] for q in trained['independent_holdout_final']['cases']}
    create(labels,used,20300523,192,False,True);create(labels,used,20311226,1440,False,True)
    excluded=len(used);train,glyphs=create_train(labels,used,seed,a.edu)
    # New development and external holdout are disjoint from training and each other.
    newdev,_=create(labels,used,20330105,240,False,True);hold,_=create(labels,used,20340107,384,False,True)
    dev=olddev+[natural(t,g,20330105+i*31,True) for i,(t,g) in enumerate(newdev)];hold=[natural(t,g,20340107+i*31,True) for i,(t,g) in enumerate(hold)]
    bt=oldteacher+[decode(run(s,x[None]),labels)[0] for _,_,x,_ in dev[len(olddev):]];bh=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in hold]
    base=record(m,dev,bt,labels);base_hold=record(m,hold,bh,labels)
    report={'scope':'V3.5 same architecture, hard-example phase training, synthetic only; holdout excluded from optimization/selection','warmstart_exact':True,'teacher_hashes':EXPECTED,'prior_weight_sha256':sha(path),'visual_params':trained['new_visual_params'],'excluded_previous_texts':excluded,'training_lines':len(train),'training_texts':train,'drawable_glyphs':len(glyphs),'development_baseline':base,'holdout_baseline':base_hold,'history':[],'formal_release_eligible':False}
    def save():(a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    save();lut={c:i for i,c in enumerate(labels)};groups={}
    for i,(t,g) in enumerate(train):
        row=render(t,g,seed+i*53);groups.setdefault(row[2].shape[-1],[]).append(row)
    report['ctc_preflight']={'lines':sum(map(len,groups.values())),'min_slack':min(k//8-ctc_frames(r[0]) for k,rr in groups.items() for r in rr),'max_width':max(groups)};assert report['ctc_preflight']['min_slack']>=8;save()
    # Cached teacher targets reflect the very same augmented input.
    buckets=[];stats=[]
    for width,rr in sorted(groups.items()):
        z,idx,pr,al,tp,info=cache_teacher(s,rr,w,b,labels);stats.append(info)
        decoded=[''.join(labels[int(j)] for i,j in enumerate(t) if j and (i==0 or j!=t[i-1])) for t in tp]
        rel=np.array([max(.15,1-edit(t,q)/max(1,len(t))) for (t,g,_,_),q in zip(rr,decoded)],'f4')
        pri=np.array([2.60 if r[1]=='en' else 1.30 if r[1]=='jp' else 1.55 if r[1] in ('math','score','mixed') else .82 for r in rr],'f8')
        buckets.append({'x':np.stack([r[2] for r in rr]),'z':z,'idx':idx,'prob':pr,'align':al,'target':[[lut[c] for c in r[0]] for r in rr],'rel':rel,'base':pri,'priority':pri.copy(),'texts':[r[0] for r in rr],'groups':[r[1] for r in rr]})
    del groups
    report['teacher_feature_recovery']=stats
    # Bucket weights include the group priority, so a rare-rich width
    # bucket cannot dominate the English curriculum purely by row count.
    bp=np.array([v['base'].sum() for v in buckets]);bp/=bp.sum()
    deck=GlyphDeck(labels,seed);opt=torch.optim.AdamW(m.visual.parameters(),lr=.00038,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
    def truth(log,chosen):
        assert all(ctc_frames(t)<=log.shape[1] for t in chosen)
        return ctc(log.transpose(0,1).contiguous(),torch.tensor([q for t in chosen for q in t]),torch.full((len(chosen),),log.shape[1],dtype=torch.long),torch.tensor([len(t) for t in chosen]))
    best=score(base);best_step=0;start=time.perf_counter();sampled={}
    for step in range(a.steps):
        m.train()
        if step%7==0:
            x,ids,pos=deck.batch(8);log=F.log_softmax(m(torch.from_numpy(x)),dim=-1);loss=truth(log,ids.tolist())+.25*(-log[torch.arange(8)[:,None],torch.from_numpy(pos).long(),torch.from_numpy(ids).long()].mean())
        else:
            d=buckets[int(rng.choice(len(buckets),p=bp))];pr=d['priority'];bs=max(3,min(8,6144//d['x'].shape[-1]));j=rng.choice(len(pr),bs,p=pr/pr.sum(),replace=len(pr)<bs)
            h,l=m(torch.from_numpy(d['x'][j]).float(),True);log=F.log_softmax(l,dim=-1)
            A=torch.from_numpy(d['align'][j]).long();P=torch.from_numpy(d['prob'][j]).float();I=torch.from_numpy(d['idx'][j]).long()
            reliability=torch.from_numpy(d['rel'][j])[:,None];rweight=torch.where(A==0,.30,2.8);effective=rweight*reliability
            norm=(torch.from_numpy(d['z'][j]).float()-m.mean)/m.std
            latent=(F.smooth_l1_loss(h,norm,reduction='none').mean(-1)*effective).sum()/rweight.sum()
            top=log.gather(-1,I);kd=-(P*top).sum(-1)-(1-P.sum(-1).clamp(0,1))*torch.log1p(-top.exp().sum(-1).clamp(max=1-1e-7));kd=(kd*effective).sum()/rweight.sum()
            align=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*rweight).sum()/rweight.sum()
            chosen=[d['target'][int(i)] for i in j]
            loss=1.00*latent+.40*kd+.72*align+2.00*truth(log,chosen)
            with torch.no_grad():
                if step%3==0:
                    ids=l.detach().argmax(-1).numpy()
                    for ix,row in zip(j,ids):
                        q=''.join(labels[int(v)] for k,v in enumerate(row) if v and (k==0 or v!=row[k-1]))
                        err=edit(d['texts'][int(ix)],q)/max(1,len(d['texts'][int(ix)]))
                        pr[ix]=.75*pr[ix]+.25*d['base'][ix]*(1+min(1.5,err*2))
            for ix in j:
                g=d['groups'][int(ix)];sampled[g]=sampled.get(g,0)+1
        assert torch.isfinite(loss),(step,float(loss))
        for g in opt.param_groups:g['lr']=.00038*(.20+.80*(1+math.cos(math.pi*step/a.steps))/2)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0:print(step+1,float(loss.detach()),flush=True)
        if (step+1)%800==0 or step+1==a.steps:
            fp=copy.deepcopy(m.visual.state_dict());candidate=a.out/'candidate.zip';info=pack(m,candidate,labels,header);r=record(m,dev,bt,labels);value=score(r);visual_size=len(encode_visual(candidate)[0])
            # Fixed asset budget: actual previous 1,107,253 B head,
            # 23,101 B detector, shell 536,386, phase ARM64 30,064,
            # reserve at least 45 kB for JNI/APK packaging.
            budget=visual_size+1107253+23101+536386+30064
            report['history'].append({'step':step+1,'dev_score':value,'cer':r['cer'],'strict_errors':r['strict_errors'],'regressions':r['regressions'],'critical_regressions':r['critical_regressions'],'packed_bytes':info['bytes'],'visual_bytes':visual_size,'component_sum':budget})
            if value<best and budget<=1955000:
                best=value;best_step=step+1;(a.out/'best.zip').write_bytes(candidate.read_bytes())
            m.visual.load_state_dict(fp);candidate.unlink();report['steps_completed']=step+1;save();print('dev',report['history'][-1],flush=True)
    out=a.out/'v35-recognition-weights.zip';out.write_bytes((a.out/'best.zip').read_bytes() if best_step else path.read_bytes())
    m,_,_,_=load_model(out,a.teacher,labels);report['selected_step']=best_step;report['packed_recognition']={'bytes':out.stat().st_size,'sha256':sha(out),'visual_bytes':len(encode_visual(out)[0])}
    report['sampled_training_groups']=sampled;report['glyph_stats']={'drawable_labels':len(deck.fonts),'visited_labels':int((deck.count>0).sum()),'exposures':int(deck.count.sum())}
    report['development_final']=record(m,dev,bt,labels);report['independent_holdout_final']=record(m,hold,bh,labels);report['seconds']=time.perf_counter()-start;save();(a.out/'best.zip').unlink(missing_ok=True)
    print('FINAL',best_step,report['packed_recognition'],report['independent_holdout_final']['cer'],flush=True)
if __name__=='__main__':main()
