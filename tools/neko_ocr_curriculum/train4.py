"""V4 architecture experiment. Non-recurrent dilated temporal convolution,
shared subvector codebook head with exact protected classes, teacher latent/CTC
distillation. Keep V3.5 untouched. No Android export/release claim."""
from pathlib import Path
import argparse,copy,io,json,math,time,zipfile,random,struct,zlib
from collections import Counter
import numpy as np,torch,yaml
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from train import EXPECTED,sha,session,run,decode,edit
from latent_cnn import Model,cache_teacher
from train33 import DetailVisual,record,score
from train35 import load_model
from curriculum33 import create,natural
from curriculum35 import render
from next_curriculum import GlyphDeck,ctc_frames

class TemporalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.depth=nn.Conv1d(96,96,5,padding=2*dilation,dilation=dilation,groups=96)
        self.mix=nn.Conv1d(96,192,1)
        self.out=nn.Conv1d(96,96,1)
    def forward(self,x):
        a,b=self.mix(self.depth(x)).chunk(2,dim=1)
        return x+self.out(F.gelu(a)*torch.sigmoid(b))
class V4Visual(DetailVisual):
    def __init__(self,old):
        super().__init__();self.load_state_dict(old.state_dict(),strict=True)
        del self.gru
        # No recurrence: five dilated gated convolution blocks, parallel along line.
        self.temporal=nn.Sequential(*[TemporalBlock(d) for d in (1,2,4,8,16)])
        self.head=nn.Linear(96,120)
    def forward(self,x):
        early=self.body[1](self.body[0](x));z=early
        for block in self.body[2:]:z=block(z)
        v=self.project(z.permute(0,3,1,2).flatten(2))
        d=self.detail(early);v=v+self.detail_proj(d.permute(0,3,1,2).flatten(2))
        v=v+self.context(v.transpose(1,2)).transpose(1,2);v=v+self.refine(v)
        z=self.temporal(v.transpose(1,2)).transpose(1,2)
        return self.skip(v)+self.head(z)

def codebook(oldzip,labels,train,groups=30,protected_count=3072):
    with zipfile.ZipFile(oldzip) as z:raw=zlib.decompress(z.read('head.nkh'))
    magic,n,d,bits,g=struct.unpack_from('<4sIIII',raw);assert (magic,n,d,bits,g)==(b'NKH1',18710,120,5,120)
    sc=raw[20:20+2*n];bias=raw[20+2*n:20+6*n];u=np.frombuffer(raw[20+6*n:],'u1')
    q=(np.unpackbits(u,bitorder='little')[:n*d*bits].reshape(-1,bits)*(1<<np.arange(bits,dtype='u2'))).sum(1).astype('i2').reshape(n,d)-15
    q=q.astype('i1');assert np.abs(q).max()<=15
    freq=Counter(ch for s,g in train if g!='coverage' for ch in s)
    def rank(i):
        ch=labels[i]
        try:
            raw=ch.encode('euc_jp');jis=int.from_bytes(raw,'big') if len(raw)==2 and 0xb0<=raw[0]<=0xcf else 0xffff
        except UnicodeEncodeError:jis=0xffff
        symbol=len(ch)==1 and (ord(ch)<127 or 0x0370<=ord(ch)<=0x03ff or 0x2000<=ord(ch)<=0x22ff or 0x3000<=ord(ch)<=0x30ff)
        return (i!=0,-int(freq[ch]>0),-freq[ch],-int(symbol),jis,i)
    exact=np.array(sorted(sorted(range(n),key=rank)[:protected_count]),dtype='<u2')
    cs=[];ids=[];k=d//groups
    with threadpool_limits(limits=2):
        for j in range(groups):
            X=q[:,j*k:(j+1)*k].astype('f4')
            km=MiniBatchKMeans(n_clusters=256,batch_size=2048,max_iter=35,n_init=1,random_state=20261226+j,reassignment_ratio=.005).fit(X)
            cs.append(km.cluster_centers_.astype('f2'));ids.append(km.predict(X).astype('u1'))
    cs=np.array(cs);ix=np.stack(ids,1)
    approx=np.concatenate([cs[j,ix[:,j]].astype('f4') for j in range(groups)],axis=1)
    approx[exact]=q[exact]
    payload=sc+bias+cs.astype('<f2').tobytes()+ix.tobytes()+exact.tobytes()+q[exact].tobytes()
    blob=struct.pack('<4s6I',b'NKP4',n,d,groups,256,len(exact),len(payload))+zlib.compress(payload,9)
    assert zlib.decompress(blob[28:])==payload
    return approx*np.frombuffer(sc,'<f2').astype('f4')[:,None],np.frombuffer(bias,'<f4').copy(),blob

def export(model,path,blob,labels):
    """Quantize the novel TCN's parameters to Q8 and verify all shapes/reload.
    Development model only; old native parser is incompatible with this encoder."""
    meta={}
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        def write(k,a):
            f=io.BytesIO();np.save(f,a,allow_pickle=False);z.writestr(k+'.npy',f.getvalue())
        for name,t in model.visual.state_dict().items():
            a=t.detach().cpu().numpy()
            if a.ndim>=2 and a.dtype=='float32':
                s=np.maximum(np.max(np.abs(a),axis=tuple(range(1,a.ndim)),keepdims=True)/127,1e-10).astype('f4')
                q=np.clip(np.rint(a/s),-127,127).astype('i1');write(name+'.q',q);write(name+'.scale',s);meta[name]='q8'
            else:write(name+'.raw',a);meta[name]='raw'
        write('mean',model.mean.numpy());write('std',model.std.numpy())
        z.writestr('head.nkp4',blob,compress_type=zipfile.ZIP_STORED)
        z.writestr('labels.json',json.dumps(labels,ensure_ascii=False,separators=(',',':')))
        z.writestr('manifest.json',json.dumps({'format':'NKO-v4-TCN-codebook','visual_weights':meta,'codebook_groups':30,'protected':3072}))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and z.read('head.nkp4')==blob
        def read(name):return np.load(io.BytesIO(z.read(name+'.npy')),allow_pickle=False)
        sd={}
        for name,t in model.visual.state_dict().items():
            a=read(name+'.q').astype('f4')*read(name+'.scale') if meta[name]=='q8' else read(name+'.raw')
            assert a.shape==tuple(t.shape) and np.isfinite(a).all();sd[name]=torch.from_numpy(np.array(a,copy=True))
        model.visual.load_state_dict(sd,strict=True)
    return {'bytes':path.stat().st_size,'head_bytes':len(blob),'sha256':sha(path)}

def main():
    p=argparse.ArgumentParser()
    for k in ('teacher','prior','trained','last','out'):p.add_argument(k,type=Path)
    p.add_argument('--steps',type=int,default=7200);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    seed=20401226;torch.manual_seed(seed);torch.set_num_threads(3);torch.set_num_interop_threads(1);rng=np.random.default_rng(seed)
    for rel,h in EXPECTED.items():assert sha(a.teacher/rel)==h
    labels=['<blank>']+yaml.safe_load((a.teacher/'rec/inference.yml').read_text())['PostProcess']['character_dict']+[' '];assert len(labels)==18710 and len(set(labels))==18710
    last=json.loads((a.last/'report.json').read_text());prior=json.loads((a.prior/'report.json').read_text());prev=json.loads((a.trained/'report.json').read_text())
    pth=a.last/'v35-recognition-weights.zip';assert sha(pth)==last['packed_recognition']['sha256']
    old,w,b,_=load_model(pth,a.teacher,labels);s=session(a.teacher/'rec/inference.ort')
    train=[(t,g) for t,g in last['training_texts']]
    used={t for t,g in prior['train_texts']+prev['train_texts']+last['training_texts']}
    for report in (prior,prev,last):
        for v in report.values():
            if isinstance(v,dict) and 'cases' in v:used.update(q['truth'] for q in v['cases'])
    newdev,_=create(labels,used,20400109,192,False,True);newhold,_=create(labels,used,20410109,384,False,True)
    assert not {t for t,g in train}&{t for t,g in newdev+newhold}
    dev=[natural(t,g,20400109+i*31,True) for i,(t,g) in enumerate(newdev)];hold=[natural(t,g,20410109+i*31,True) for i,(t,g) in enumerate(newhold)]
    oldhold=[natural(q['truth'],q['group'],20340107+i*31,True) for i,q in enumerate(last['independent_holdout_final']['cases'])]
    bt=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in dev];bh=[decode(run(s,x[None]),labels)[0] for _,_,x,_ in hold]
    bo=[q['teacher'] for q in last['independent_holdout_final']['cases']]
    base=record(old,dev,bt,labels);base_hold=record(old,hold,bh,labels);base_old=record(old,oldhold,bo,labels)
    qw,qb,blob=codebook(pth,labels,train);(a.out/'head.nkp4').write_bytes(blob)
    m=Model(qw,qb,old.mean.numpy(),old.std.numpy());m.visual=V4Visual(old.visual);del old
    report={'scope':'new non-recurrent visual architecture plus shared codebook class head; synthetic only, no Android implementation','formal_release_eligible':False,'teacher_hashes':EXPECTED,'previous_weight_sha256':sha(pth),'training_lines':len(train),'training_texts':train,'visual_params':sum(v.numel() for v in m.visual.parameters()),'codebook_bytes':len(blob),'baseline_development':base,'baseline_independent':base_hold,'baseline_fixed_previous':base_old,'history':[]}
    def save():(a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    save();lut={c:i for i,c in enumerate(labels)};groups={}
    for i,(t,g) in enumerate(train):
        row=render(t,g,seed+i*53);groups.setdefault(row[2].shape[-1],[]).append(row)
    assert min(k//8-ctc_frames(r[0]) for k,rr in groups.items() for r in rr)>=8
    buckets=[]
    for width,rr in sorted(groups.items()):
        z,idx,pr,align,tp,info=cache_teacher(s,rr,w,b,labels)
        teacher=[''.join(labels[int(j)] for i,j in enumerate(t) if j and (i==0 or j!=t[i-1])) for t in tp]
        rel=np.array([max(.15,1-edit(t,q)/max(1,len(t))) for (t,g,_,_),q in zip(rr,teacher)],'f4')
        priority=np.array([2.8 if r[1]=='en' else 1.6 if r[1] in ('math','score','mixed') else 1.25 for r in rr],'f8')
        buckets.append({'x':np.stack([r[2] for r in rr]),'z':z,'idx':idx,'pr':pr,'align':align,'rel':rel,'target':[[lut[c] for c in r[0]] for r in rr],'priority':priority})
    del groups
    bp=np.array([v['priority'].sum() for v in buckets]);bp/=bp.sum()
    deck=GlyphDeck(labels,seed);opt=torch.optim.AdamW(m.visual.parameters(),lr=.0006,weight_decay=.0002);ctc=nn.CTCLoss(blank=0,reduction='mean',zero_infinity=False)
    def loss_ctc(log,targets):
        assert all(ctc_frames(t)<=log.shape[1] for t in targets)
        return ctc(log.transpose(0,1).contiguous(),torch.tensor([q for t in targets for q in t]),torch.full((len(targets),),log.shape[1],dtype=torch.long),torch.tensor([len(t) for t in targets]))
    best=float('inf');best_step=0;start=time.perf_counter()
    for step in range(a.steps):
        m.train()
        if step%7==0:
            x,ids,pos=deck.batch(8);log=F.log_softmax(m(torch.from_numpy(x)),dim=-1);loss=loss_ctc(log,ids.tolist())+.25*(-log[torch.arange(8)[:,None],torch.from_numpy(pos).long(),torch.from_numpy(ids).long()].mean())
        else:
            d=buckets[int(rng.choice(len(buckets),p=bp))];pr=d['priority'];bs=max(3,min(8,6144//d['x'].shape[-1]));j=rng.choice(len(pr),bs,p=pr/pr.sum(),replace=len(pr)<bs)
            h,logits=m(torch.from_numpy(d['x'][j]).float(),True);log=F.log_softmax(logits,dim=-1)
            A=torch.from_numpy(d['align'][j]).long();P=torch.from_numpy(d['pr'][j]).float();I=torch.from_numpy(d['idx'][j]).long()
            rweight=torch.where(A==0,.3,2.8);effective=rweight*torch.from_numpy(d['rel'][j])[:,None]
            norm=(torch.from_numpy(d['z'][j]).float()-m.mean)/m.std
            latent=(F.smooth_l1_loss(h,norm,reduction='none').mean(-1)*effective).sum()/rweight.sum()
            top=log.gather(-1,I);kd=-(P*top).sum(-1)-(1-P.sum(-1).clamp(0,1))*torch.log1p(-top.exp().sum(-1).clamp(max=1-1e-7));kd=(kd*effective).sum()/rweight.sum()
            al=-(log.gather(-1,A.unsqueeze(-1)).squeeze(-1)*effective).sum()/rweight.sum()
            loss=1.1*latent+.4*kd+.7*al+2.5*loss_ctc(log,[d['target'][int(i)] for i in j])
        assert torch.isfinite(loss)
        for g in opt.param_groups:g['lr']=.0006*(.15+.85*(1+math.cos(math.pi*step/a.steps))/2)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.visual.parameters(),4.,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0:print(step+1,float(loss.detach()),flush=True)
        if (step+1)%800==0 or step+1==a.steps:
            fp=copy.deepcopy(m.visual.state_dict());path=a.out/'candidate.zip';info=export(m,path,blob,labels);r=record(m,dev,bt,labels);v=score(r)
            report['history'].append({'step':step+1,'score':v,'strict_errors':r['strict_errors'],'regressions':r['regressions'],'critical_regressions':r['critical_regressions'],**info})
            # 536386 shell + 23101 detector + 22362 V39 feature delta.
            # Reserve >=100 kB for custom runtime/JNI/packaging.
            if v<best and info['bytes']+536386+23101+22362+100000<=2000000:
                best=v;best_step=step+1;(a.out/'best.zip').write_bytes(path.read_bytes())
            m.visual.load_state_dict(fp);path.unlink();report['steps_completed']=step+1;save();print(report['history'][-1],flush=True)
    assert best_step>0,'No candidate under model capacity budget'
    path=a.out/'v4-tcn-codebook-weights.zip';path.write_bytes((a.out/'best.zip').read_bytes())
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('manifest.json'))['visual_weights'];assert z.read('head.nkp4')==blob
        def read(name):return np.load(io.BytesIO(z.read(name+'.npy')),allow_pickle=False)
        sd={}
        for name,t in m.visual.state_dict().items():
            v=read(name+'.q').astype('f4')*read(name+'.scale') if meta[name]=='q8' else read(name+'.raw')
            sd[name]=torch.from_numpy(np.array(v,copy=True))
        m.visual.load_state_dict(sd)
    report['selected_step']=best_step;report['packed_recognition']={'bytes':path.stat().st_size,'sha256':sha(path)}
    report['development_final']=record(m,dev,bt,labels);report['independent_final']=record(m,hold,bh,labels);report['fixed_previous_final']=record(m,oldhold,bo,labels)
    report['seconds']=time.perf_counter()-start;save();(a.out/'best.zip').unlink()
if __name__=='__main__':main()
