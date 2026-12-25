"""V3.6 targeted long-English and rare-glyph continuation. Keep exactly the same architecture
and Q5 head. Train on original synthetic labels, never on prior or new holdouts.
"""
from pathlib import Path
import argparse,copy,io,json,math,time,zipfile,random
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
    for k in ('teacher','prior','trained','last','out'):p.add_argument(k,type=Path)
    p.add_argument('--steps',type=int,default=6400);p.add_argument('--edu',type=int,default=3200);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    seed=20361226;torch.manual_seed(seed);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(seed)
    for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
    labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
    prior=json.loads((a.prior/'report.json').read_text());trained=json.loads((a.trained/'report.json').read_text());last=json.loads((a.last/'report.json').read_text())
    path=a.last/'v35-recognition-weights.zip';assert sha(path)==last['packed_recognition']['sha256']
    m,w,b,header=load_model(path,a.teacher,labels);s=session(a.teacher/'rec/inference.ort');assert sum(v.numel() for v in m.visual.parameters())==last['visual_params']
    prev=prior['development_final']['cases'];old=prior['new_holdout_final']['cases']
    tuples=[(q,20261225+99991+i) for i,q in enumerate(prev[:64])]+[(q,20270411+i*19) for i,q in enumerate(prev[64:])]+[(q,20281109+i*23) for i,q in enumerate(old)]
    tuples += [(q,20330105+i*31) for i,q in enumerate(last['development_final']['cases'][len(tuples):])]
    olddev=[natural(q['truth'],q['group'],sd,True) for q,sd in tuples];oldteacher=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in olddev]
    warm=record(m,olddev,oldteacher,labels);assert [q['student'] for q in warm['cases']]==[q['student'] for q in last['development_final']['cases']]
    # Reconstruct previous fixed sets from the historical exclusion state first.
    used={q['truth'] for q,_ in tuples[:336]}|{t for t,g in prior['train_texts']+trained['train_texts']}|{q['truth'] for q in trained['independent_holdout_final']['cases']}
    create(labels,used,20300523,192,False,True);create(labels,used,20311226,1440,False,True)
    for report0 in (prior,trained,last):
        for v in report0.values():
            if isinstance(v,dict) and 'cases' in v:used.update(row['truth'] for row in v['cases'])
    used.update(t for t,g in last['training_texts'])
    # Explicitly exclude the recent V39 long-line audit's fresh observed English cases.
    used.update(['Explain why the experimental result approaches a limiting value; an additional assumption is required.', 'The graph shows that the coefficient of friction is smaller than expected.', 'The second derivative can be obtained by substitution; the two quantities must not be confused.', 'To understand the result, compare how the material under study is smaller than expected.', 'Constant condition electric transformation observation.', 'Physical distance compare horizontal concentration potential.', 'Transformation potential amplitude.', 'If the reaction mixture approaches a limiting value, the result agrees with the proposed model.', 'In this experiment, the applied force increases with time. Therefore, the sign of the expression must be considered.', 'The graph shows that the magnetic field is affected by temperature.', 'Question 70: interpret surface.', 'Chemical distance momentum conclude.', 'In this experiment, the initial velocity must be expressed in appropriate units. Therefore, the result agrees with the proposed model.', 'Explain why the moving body is smaller than expected; the difference between the estimates is significant.', 'Question 87: oscillation derivative.', 'For example, the coefficient of friction must be expressed in appropriate units.', 'Transformation electric equilibrium sequence amplitude.', 'Particle conclude parallel.', 'To understand the result, compare how the initial velocity is independent of the reference frame.', 'Although the number of trials is proportional to the measured quantity, this approach gives a useful approximation.', 'Radius parallel maximum oscillation difference physical pressure.', 'To understand the result, compare how the observed particle is smaller than expected.', 'The graph shows that the moving body is affected by temperature.', 'If the initial velocity approaches a limiting value, there is no need to introduce another variable.', 'The material under study depends on the initial state; this approach gives a useful approximation.', 'Question 50: minimum energy.', 'Explain why the experimental result can be obtained by substitution; the sign of the expression must be considered.', 'In this experiment, the measured current varies between the two cases. Therefore, the result agrees with the proposed model.', 'For example, the volume of the container depends on the initial state.', 'The moving body approaches a limiting value; this approach gives a useful approximation.', 'To understand the result, compare how the volume of the container approaches a limiting value.', 'Although the experimental result must be expressed in appropriate units, the following relation provides a useful check.', 'Explain why the estimated probability is proportional to the measured quantity; there is no need to introduce another variable.', 'Explain minimum observation interpret integration maximum.', 'The independent variable remains nearly constant; the original condition is still satisfied.', 'The volume of the container is affected by temperature; the two quantities must not be confused.', 'The graph shows that the volume of the container can be determined from the graph.', 'The initial velocity varies between the two cases; there is no need to introduce another variable.', 'If the sample of water varies between the two cases, the two quantities must not be confused.', 'If the applied force has a positive value, the observed trend should be explained.'])
    excluded=len(used)
    newdev,_=create(labels,used,20380105,240,False,True);holdset,_=create(labels,used,20380107,384,False,True)
    train,glyphs=create_train(labels,used,seed,a.edu)
    # Replay only actual old training rows, not any validation texts.
    replay=random.Random(seed+1).sample(last['training_texts'],600)
    train.extend((t,g) for t,g in replay)
    assert not ({t for t,g in train}&({q['truth'] for q,_ in tuples}|{t for t,g in newdev+holdset}|{q['truth'] for q in last['independent_holdout_final']['cases']}|set(['Explain why the experimental result approaches a limiting value; an additional assumption is required.', 'The graph shows that the coefficient of friction is smaller than expected.', 'The second derivative can be obtained by substitution; the two quantities must not be confused.', 'To understand the result, compare how the material under study is smaller than expected.', 'Constant condition electric transformation observation.', 'Physical distance compare horizontal concentration potential.', 'Transformation potential amplitude.', 'If the reaction mixture approaches a limiting value, the result agrees with the proposed model.', 'In this experiment, the applied force increases with time. Therefore, the sign of the expression must be considered.', 'The graph shows that the magnetic field is affected by temperature.', 'Question 70: interpret surface.', 'Chemical distance momentum conclude.', 'In this experiment, the initial velocity must be expressed in appropriate units. Therefore, the result agrees with the proposed model.', 'Explain why the moving body is smaller than expected; the difference between the estimates is significant.', 'Question 87: oscillation derivative.', 'For example, the coefficient of friction must be expressed in appropriate units.', 'Transformation electric equilibrium sequence amplitude.', 'Particle conclude parallel.', 'To understand the result, compare how the initial velocity is independent of the reference frame.', 'Although the number of trials is proportional to the measured quantity, this approach gives a useful approximation.', 'Radius parallel maximum oscillation difference physical pressure.', 'To understand the result, compare how the observed particle is smaller than expected.', 'The graph shows that the moving body is affected by temperature.', 'If the initial velocity approaches a limiting value, there is no need to introduce another variable.', 'The material under study depends on the initial state; this approach gives a useful approximation.', 'Question 50: minimum energy.', 'Explain why the experimental result can be obtained by substitution; the sign of the expression must be considered.', 'In this experiment, the measured current varies between the two cases. Therefore, the result agrees with the proposed model.', 'For example, the volume of the container depends on the initial state.', 'The moving body approaches a limiting value; this approach gives a useful approximation.', 'To understand the result, compare how the volume of the container approaches a limiting value.', 'Although the experimental result must be expressed in appropriate units, the following relation provides a useful check.', 'Explain why the estimated probability is proportional to the measured quantity; there is no need to introduce another variable.', 'Explain minimum observation interpret integration maximum.', 'The independent variable remains nearly constant; the original condition is still satisfied.', 'The volume of the container is affected by temperature; the two quantities must not be confused.', 'The graph shows that the volume of the container can be determined from the graph.', 'The initial velocity varies between the two cases; there is no need to introduce another variable.', 'If the sample of water varies between the two cases, the two quantities must not be confused.', 'If the applied force has a positive value, the observed trend should be explained.'])))
    dev=olddev+[natural(t,g,20380105+i*31,True) for i,(t,g) in enumerate(newdev)];hold=[natural(t,g,20380107+i*31,True) for i,(t,g) in enumerate(holdset)]
    bt=oldteacher+[decode(run(s,x[None]),labels)[0] for _,_,x,_ in dev[len(olddev):]];bh=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in hold]
    base=record(m,dev,bt,labels);base_hold=record(m,hold,bh,labels)
    # Group-specific selection guards; no promotion if any development group
    # loses strict-character accuracy or critical regressions increase.
    def pergroup(r):
        out={}
        for q in r['cases']:out[q['group']]=out.get(q['group'],0)+q['strict_errors']
        return out
    base_groups=pergroup(base)
    report={'scope':'V3.6 same architecture, long-English targeted phase training and prior training replay, synthetic only; test excluded','warmstart_exact':True,'teacher_hashes':EXPECTED,'prior_weight_sha256':sha(path),'visual_params':last['visual_params'],'excluded_previous_texts':excluded,'training_lines':len(train),'training_texts':train,'replay_lines':len(replay),'drawable_glyphs':len(glyphs),'development_baseline':base,'holdout_baseline':base_hold,'history':[],'formal_release_eligible':False}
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
        pri=np.array([(4.2 if len(r[0])>=55 else 2.9) if r[1]=='en' else 1.5 if r[1]=='jp' else 1.8 if r[1] in ('math','score','mixed') else 1.25 for r in rr],'f8')
        buckets.append({'x':np.stack([r[2] for r in rr]),'z':z,'idx':idx,'prob':pr,'align':al,'target':[[lut[c] for c in r[0]] for r in rr],'rel':rel,'base':pri,'priority':pri.copy(),'texts':[r[0] for r in rr],'groups':[r[1] for r in rr]})
    del groups
    report['teacher_feature_recovery']=stats
    # Bucket weights include the group priority, so a rare-rich width
    # bucket cannot dominate the English curriculum purely by row count.
    bp=np.array([v['base'].sum() for v in buckets]);bp/=bp.sum()
    deck=GlyphDeck(labels,seed);opt=torch.optim.AdamW(m.visual.parameters(),lr=.00028,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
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
            align=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*effective).sum()/rweight.sum()
            chosen=[d['target'][int(i)] for i in j]
            loss=.95*latent+.35*kd+.65*align+2.45*truth(log,chosen)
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
        for g in opt.param_groups:g['lr']=.00028*(.20+.80*(1+math.cos(math.pi*step/a.steps))/2)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0:print(step+1,float(loss.detach()),flush=True)
        if (step+1)%800==0 or step+1==a.steps:
            fp=copy.deepcopy(m.visual.state_dict());candidate=a.out/'candidate.zip';info=pack(m,candidate,labels,header);r=record(m,dev,bt,labels);value=score(r);visual_size=len(encode_visual(candidate)[0])
            # Fixed asset budget: actual previous 1,107,253 B head,
            # 23,101 B detector, shell 536,386, phase ARM64 30,064,
            # reserve at least 45 kB for JNI/APK packaging.
            budget=visual_size+1107253+23101+536386+31624
            report['history'].append({'step':step+1,'dev_score':value,'cer':r['cer'],'strict_errors':r['strict_errors'],'regressions':r['regressions'],'critical_regressions':r['critical_regressions'],'packed_bytes':info['bytes'],'visual_bytes':visual_size,'component_sum':budget,'group_strict_errors':pergroup(r)})
            if value<best and budget<=1945000 and r['critical_regressions']<=base['critical_regressions'] and all(v<=base_groups[g] for g,v in pergroup(r).items()):
                best=value;best_step=step+1;(a.out/'best.zip').write_bytes(candidate.read_bytes())
            m.visual.load_state_dict(fp);candidate.unlink();report['steps_completed']=step+1;save();print('dev',report['history'][-1],flush=True)
    out=a.out/'v36-recognition-weights.zip';out.write_bytes((a.out/'best.zip').read_bytes() if best_step else path.read_bytes())
    m,_,_,_=load_model(out,a.teacher,labels);report['selected_step']=best_step;report['packed_recognition']={'bytes':out.stat().st_size,'sha256':sha(out),'visual_bytes':len(encode_visual(out)[0])}
    report['sampled_training_groups']=sampled;report['glyph_stats']={'drawable_labels':len(deck.fonts),'visited_labels':int((deck.count>0).sum()),'exposures':int(deck.count.sum())}
    report['development_final']=record(m,dev,bt,labels);report['independent_holdout_final']=record(m,hold,bh,labels);report['seconds']=time.perf_counter()-start;save();(a.out/'best.zip').unlink(missing_ok=True)
    print('FINAL',best_step,report['packed_recognition'],report['independent_holdout_final']['cer'],flush=True)
if __name__=='__main__':main()
