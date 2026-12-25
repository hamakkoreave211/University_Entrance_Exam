"""Frozen trained V3.3 + phase joint vs single beam and PP-OCRv6 small.
Larger new synthetic holdout, disjoint text/seed from all preceding data.
Do not use results to select this candidate or claim real-document precision."""
from pathlib import Path
import argparse,ctypes as C,hashlib,json,zipfile,random,math,time,collections
import numpy as np,onnxruntime as ort
from synthetic import draw_line
from curriculum33 import create
from lossless_head import encode as encode_head
from compact_visual import encode as encode_visual
from precision_gate import evaluate
TEACHER='b217018928595b65219a0ec8ac6beb6590d0e85f0300ae763f2fac3043d090cc'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('teacher',type=Path);p.add_argument('prior',type=Path);p.add_argument('trained',type=Path);p.add_argument('library',type=Path);p.add_argument('out',type=Path);p.add_argument('--lines',type=int,default=1440);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 prior=json.loads((a.prior/'report.json').read_text());trained=json.loads((a.trained/'report.json').read_text());weights=a.trained/'v33-recognition-weights.zip';assert sha(weights)==trained['packed_recognition']['sha256']
 with zipfile.ZipFile(weights) as z:labels=json.loads(z.read('labels.json'));head,_=encode_head(z.read('head.nkh'))
 v,_,_=encode_visual(weights);vp=a.out/'visual.nkv2';hp=a.out/'head.nkh2';vp.write_bytes(v);hp.write_bytes(head)
 used={q['truth'] for k in ('development_final','new_holdout_final') for q in prior[k]['cases']};used.update(t for t,g in prior['train_texts'])
 used.update(t for t,g in trained['train_texts']);used.update(q['truth'] for q in trained['independent_holdout_final']['cases'])
 create(labels,used,20300523,192,False,True) # prior independent, used above train and holdout
 num_excluded=len(used);rows,_=create(labels,used,20311226,a.lines,False,True)
 model=a.teacher/'rec/inference.ort';assert sha(model)==TEACHER
 so=ort.SessionOptions();so.intra_op_num_threads=3;so.inter_op_num_threads=1;s=ort.InferenceSession(str(model),sess_options=so,providers=['CPUExecutionProvider']);name=s.get_inputs()[0].name
 lib=C.CDLL(str(a.library.resolve()));f32=C.POINTER(C.c_float);i32=C.POINTER(C.c_int);u8=C.POINTER(C.c_uint8)
 lib.neko_v3_open.argtypes=[C.c_char_p,C.c_char_p];lib.neko_v3_open.restype=C.c_void_p;lib.neko_v3_close.argtypes=[C.c_void_p]
 lib.neko_v3_decode_beam.argtypes=[C.c_void_p,f32,C.c_int,i32,C.c_int,C.c_int,C.c_int];lib.neko_v3_decode_beam.restype=C.c_int
 lib.neko_v3_decode_phase_joint.argtypes=[C.c_void_p,f32,C.c_int,C.c_int,i32,C.c_int,C.c_int];lib.neko_v3_decode_phase_joint.restype=C.c_int
 lib.neko_v3_prepare_rgb.argtypes=[u8,C.c_size_t,C.c_int,C.c_int,C.c_size_t,f32,C.c_size_t,i32];lib.neko_v3_prepare_rgb.restype=C.c_int
 m=lib.neko_v3_open(str(vp).encode(),str(hp).encode());assert m
 cases=[];times=collections.defaultdict(float)
 for i,(t,g) in enumerate(rows):
  im=draw_line(t,random.Random(20311226+i*53),True);w=min(2048,max(320,math.ceil(im.width*48/im.height/32)*32));rgb=np.ascontiguousarray(im);x=np.empty((3,48,w),'f4');active=C.c_int()
  assert lib.neko_v3_prepare_rgb(rgb.ctypes.data_as(u8),rgb.nbytes,im.width,im.height,rgb.strides[0],x.ctypes.data_as(f32),x.size,C.byref(active))==w
  ids=s.run(None,{name:x[None]})[0][0].argmax(-1);teacher=''.join(labels[int(v)] for k,v in enumerate(ids) if v and (k==0 or v!=ids[k-1]))
  ids=np.empty(256,'i4');st=time.perf_counter();n=lib.neko_v3_decode_beam(m,x.ctypes.data_as(f32),w,ids.ctypes.data_as(i32),len(ids),4,8);times['beam']+=time.perf_counter()-st;assert n>=0;beam=''.join(labels[v] for v in ids[:n]);st=time.perf_counter()
  n=lib.neko_v3_decode_phase_joint(m,x.ctypes.data_as(f32),w,active.value,ids.ctypes.data_as(i32),len(ids),4);times['phase']+=time.perf_counter()-st;assert n>=0;phase=''.join(labels[v] for v in ids[:n])
  cases.append(dict(truth=t,group=g,teacher=teacher,single_beam=beam,phase_joint=phase))
  if (i+1)%120==0:print(i+1,flush=True)
 lib.neko_v3_close(m);vp.unlink();hp.unlink()
 report={'scope':'new independent heldout synthetic lines only; fixed trained model and joint phase policy; strict Unicode whitespace retained; no Android or real-document claims','seed':20311226,'excluded_texts':num_excluded,'lines':len(cases),'teacher_sha':TEACHER,'student_sha':sha(weights),'cases':cases,'metrics':{k:evaluate(cases,k,'teacher' if k!='teacher' else None) for k in ('teacher','single_beam','phase_joint')},'host_seconds':dict(times),'formal_release_eligible':False}
 (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print({k:v['all'] for k,v in report['metrics'].items()},flush=True)
if __name__=='__main__':main()
