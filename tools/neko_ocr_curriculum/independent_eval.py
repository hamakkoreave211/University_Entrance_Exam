"""Frozen width + beam8 policy vs prior fixed V3.2 on new disjoint synthetic lines.
Teacher same source images and width policy; no selection/training on these rows."""
from pathlib import Path
import argparse,ctypes as C,hashlib,json,zipfile,random,math,time,collections
import numpy as np,onnxruntime as ort
from synthetic import draw_line,rec_tensor
from curriculum33 import create
from lossless_head import encode as encode_head
from compact_visual import encode as encode_visual
TEACHER='b217018928595b65219a0ec8ac6beb6590d0e85f0300ae763f2fac3043d090cc'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def edit(a,b):
 v=list(range(len(b)+1))
 for i,x in enumerate(a):
  new=[i+1]
  for j,y in enumerate(b):new.append(min(new[-1]+1,v[j+1]+1,v[j]+(x!=y)))
  v=new
 return v[-1]
def compact(s):return ''.join(s.split())
def ctc(ids,labels):return ''.join(labels[int(v)] for i,v in enumerate(ids) if v and (i==0 or v!=ids[i-1]))
def met(rows,key,teacher):
 groups=collections.defaultdict(lambda:[0,0,0,0,0]);n=errors=strict=reg=crit=0
 for x in rows:
  t=x['truth'];p=x[key];b=x[teacher];c=len(compact(t));e=edit(compact(t),compact(p));s=edit(t,p);delta=e>edit(compact(t),compact(b)) or s>edit(t,b)
  n+=c;errors+=e;strict+=s;reg+=delta;crit+=delta and x['group'] in ('math','mixed','score')
  g=groups[x['group']];g[0]+=c;g[1]+=e;g[2]+=s;g[3]+=delta;g[4]+=1
 return {'lines':len(rows),'characters':n,'errors':errors,'cer':errors/n,'strict_errors':strict,'regressions':reg,'critical_regressions':crit,'groups':{g:{'chars':x[0],'errors':x[1],'strict':x[2],'regressions':x[3],'lines':x[4]} for g,x in groups.items()}}
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('library',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 prior=json.loads((a.prior/'report.json').read_text());weights=a.prior/'v3-next-recognition-weights.zip';assert sha(weights)==prior['packed_recognition']['sha256']
 with zipfile.ZipFile(weights) as z:labels=json.loads(z.read('labels.json'));head,_=encode_head(z.read('head.nkh'))
 v,_,_=encode_visual(weights);vp=a.out/'visual.nkv2';hp=a.out/'head.nkh2';vp.write_bytes(v);hp.write_bytes(head)
 used={q['truth'] for k in ('development_final','new_holdout_final') for q in prior[k]['cases']};used.update(t for t,g in prior['train_texts'])
 create(labels,used,20280517,1800,True,False);create(labels,used,20291117,192,False,True)
 # Fixed frozen candidate policy, not tuned on these lines. Distinct texts and seeds.
 train_excluded=len(used);rows,_=create(labels,used,20300523,192,False,True)
 model=a.teacher/'rec/inference.ort';assert sha(model)==TEACHER
 so=ort.SessionOptions();so.intra_op_num_threads=3;so.inter_op_num_threads=1;s=ort.InferenceSession(str(model),sess_options=so,providers=['CPUExecutionProvider']);name=s.get_inputs()[0].name
 lib=C.CDLL(str(a.library.resolve()));f32=C.POINTER(C.c_float);i32=C.POINTER(C.c_int);u8=C.POINTER(C.c_uint8)
 lib.neko_v3_open.argtypes=[C.c_char_p,C.c_char_p];lib.neko_v3_open.restype=C.c_void_p;lib.neko_v3_close.argtypes=[C.c_void_p];lib.neko_v3_top1.argtypes=[C.c_void_p,f32,C.c_int,i32,C.c_int,C.c_int];lib.neko_v3_top1.restype=C.c_int
 lib.neko_v3_decode_beam.argtypes=[C.c_void_p,f32,C.c_int,i32,C.c_int,C.c_int,C.c_int];lib.neko_v3_decode_beam.restype=C.c_int
 lib.neko_v3_prepare_rgb.argtypes=[u8,C.c_size_t,C.c_int,C.c_int,C.c_size_t,f32,C.c_size_t,i32];lib.neko_v3_prepare_rgb.restype=C.c_int
 m=lib.neko_v3_open(str(vp).encode(),str(hp).encode());assert m
 cases=[];times=collections.defaultdict(float);same_legacy=0;exact_pre=0
 for i,(t,g) in enumerate(rows):
  im=draw_line(t,random.Random(20300523+i*31),True);nw=min(2048,max(320,math.ceil(im.width*48/im.height/32)*32));ow=min(nw,960)
  x0,_=rec_tensor(im,ow);x1,_=rec_tensor(im,nw);rgb=np.ascontiguousarray(im);native=np.empty_like(x1);active=C.c_int()
  assert lib.neko_v3_prepare_rgb(rgb.ctypes.data_as(u8),rgb.nbytes,im.width,im.height,rgb.strides[0],native.ctypes.data_as(f32),native.size,C.byref(active))==nw
  exact_pre+=int(np.array_equal(native,x1))
  def teacher(x):
   q=s.run(None,{name:x[None].astype('f4')})[0];return ctc(q[0].argmax(-1),labels)
  def greedy(x):
   x=np.ascontiguousarray(x);w=x.shape[-1];out=np.empty(w//8,'i4');st=time.perf_counter();assert lib.neko_v3_top1(m,x.ctypes.data_as(f32),w,out.ctypes.data_as(i32),len(out),4)==len(out);times['greedy']+=time.perf_counter()-st;return ctc(out,labels)
  oldt=teacher(x0);newt=oldt if ow==nw else teacher(x1);old=greedy(x0);nat=old if ow==nw and np.array_equal(native,x0) else greedy(native)
  out=np.empty(nw//8,'i4');st=time.perf_counter();k=lib.neko_v3_decode_beam(m,native.ctypes.data_as(f32),nw,out.ctypes.data_as(i32),len(out),4,8);times['beam']+=time.perf_counter()-st;assert 0<=k<=len(out)
  beam=''.join(labels[int(i)] for i in out[:k])
  cases.append({'truth':t,'group':g,'old_width':ow,'natural_width':nw,'teacher_legacy':oldt,'teacher_natural':newt,'legacy_greedy':old,'natural_greedy':nat,'natural_beam8':beam})
  same_legacy+=ow==nw
  if i%24==0:print('eval',i,flush=True)
 lib.neko_v3_close(m)
 report={'scope':'new disjoint synthetic 192 images; fixed policy beam8/natural width before evaluation; actual same PP-OCRv6 small teacher; host C pure runtime only; no real images or Android; not used for model selection','teacher_sha256':TEACHER,'prior_weights_sha256':sha(weights),'seed':20300523,'excluded_texts':train_excluded,'unique_holdout_texts':len(set(t for t,g in rows)),'unchanged_width_inputs':same_legacy,'native_preprocess_exact_inputs':exact_pre,'metrics':{k:met(cases,k,'teacher_legacy' if k in ('teacher_legacy','legacy_greedy') else 'teacher_natural') for k in ['teacher_legacy','teacher_natural','legacy_greedy','natural_greedy','natural_beam8']},'cases':cases,'seconds':dict(times),'formal_release_eligible':False}
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));vp.unlink();hp.unlink();print({k:{q:x[q] for q in ('errors','characters','cer','regressions','critical_regressions')} for k,x in report['metrics'].items()})
if __name__=='__main__':main()
