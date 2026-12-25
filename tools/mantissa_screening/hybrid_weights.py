"""Research-only hybrid weight storage for pinned FP32 PP-OCRv6 small.
No release or signed APK. The precision screen must pass, otherwise reject.
Quantized and half weights are expanded to FP32 before normal model operators.
"""
from pathlib import Path
import argparse, collections, json, io, zipfile, shutil, copy
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

def quantize(a, axis, group):
    moved = np.moveaxis(a, axis, 0)
    channels = moved.shape[0]
    length = moved.size // channels
    block = max(d for d in range(1, min(group, length)+1) if length % d == 0)
    mat = moved.reshape(channels, length//block, block)
    scale = (np.max(np.abs(mat), axis=-1, keepdims=True) / 127).astype(np.float32)
    scale[scale == 0] = 1
    q = np.clip(np.rint(mat / scale), -127, 127).astype(np.int8)
    decoded = (q.astype(np.float32) * scale).reshape(moved.shape)
    diff = (decoded - moved).astype(np.float64)
    # Relative RMS error, computed in float64; ranks only, not accuracy evidence.
    error = np.sqrt(np.mean(diff**2) / max(np.mean(moved.astype(np.float64)**2), 1e-24))
    return q, scale, moved.shape, float(error), block

def eligible(model):
    uses=collections.defaultdict(list)
    producer={o:j for j,n in enumerate(model.graph.node) for o in n.output}
    # Protect layers close to model outputs; graph-distance, not file order.
    near=set(); pending=[(o.name,0) for o in model.graph.output]; seen={}
    while pending:
        value,dist=pending.pop()
        if dist>12 or seen.get(value,100)<=dist:continue
        seen[value]=dist
        if value not in producer:continue
        j=producer[value];near.add(j)
        pending.extend((v,dist+1) for v in model.graph.node[j].input if v)
    for j,n in enumerate(model.graph.node):
        for i,x in enumerate(n.input):uses[x].append((j,n.op_type,i))
    result={}
    for t in model.graph.initializer:
        a=numpy_helper.to_array(t)
        if t.data_type!=TensorProto.FLOAT or a.ndim not in (2,4) or a.size<512 or not np.isfinite(a).all():continue
        clients=uses[t.name]
        if not clients or any(j in near for j,_,_ in clients):continue
        # Weight storage only; do not touch non-weight data.
        if not all((op in ('Conv','ConvTranspose','MatMul','Gemm') and i==1) for _,op,i in clients):continue
        axes={1 if op in ('MatMul','ConvTranspose') else 0 for _,op,_ in clients}
        if len(axes)!=1:continue
        axis=axes.pop()
        data=quantize(a,axis,32)
        if data[0].nbytes+data[1].nbytes>=a.nbytes:continue
        result[t.name]=(a,axis,data)
    return result

def select_by_bytes(records, fraction):
    target=sum(a.nbytes for a,_,_ in records.values())*fraction
    names=set(); used=0
    # Low relative error first; stable ties.
    for name,(a,_,data) in sorted(records.items(),key=lambda item:(item[1][2][3],item[0])):
        if used>=target:break
        names.add(name);used+=a.nbytes
    return names

def convert(src,dst,fraction,precision_plan=None,prepared=None):
    if prepared is None:
        model=onnx.load(str(src)); records=eligible(model)
    else:
        model=copy.deepcopy(prepared[0]); records=prepared[1]
    chosen=select_by_bytes(records,fraction) if precision_plan is None else {n for n,v in precision_plan.items() if v=="int8"}
    init=[]; pre=[]; counts=collections.Counter(); info=[]
    existing={v for n in model.graph.node for v in [*n.input,*n.output]} | {t.name for t in model.graph.initializer}
    for pos,t in enumerate(model.graph.initializer):
        if t.name not in records or (precision_plan is not None and t.name not in precision_plan):
            init.append(t);counts['fp32_bytes']+=len(t.raw_data);continue
        a,axis,(q,s,shape,error,block)=records[t.name]
        prefix=f'__hybrid_screen_{pos}'
        assert not any(v.startswith(prefix+'_') for v in existing)
        if t.name not in chosen:
            h=a.astype(np.float16)
            if not np.isfinite(h).all():
                init.append(t);counts['fp32_bytes']+=a.nbytes;continue
            init.append(numpy_helper.from_array(h,prefix+'_half'))
            pre.append(helper.make_node('Cast',[prefix+'_half'],[t.name],to=TensorProto.FLOAT))
            counts['fp16_bytes']+=h.nbytes
        else:
            init.extend([numpy_helper.from_array(q,prefix+'_q'),numpy_helper.from_array(s,prefix+'_scale'),numpy_helper.from_array(np.array(shape,dtype=np.int64),prefix+'_shape')])
            pre.extend([
                helper.make_node('Cast',[prefix+'_q'],[prefix+'_float'],to=TensorProto.FLOAT),
                helper.make_node('Mul',[prefix+'_float',prefix+'_scale'],[prefix+'_dequant']),
                helper.make_node('Reshape',[prefix+'_dequant',prefix+'_shape'],[t.name if axis==0 else prefix+'_moved']),
            ])
            if axis:
                perm=list(range(1,a.ndim));perm.insert(axis,0)
                pre.append(helper.make_node('Transpose',[prefix+'_moved'],[t.name],perm=perm))
            counts['int8_bytes']+=q.nbytes+s.nbytes
            info.append({'tensor':t.name,'original_bytes':a.nbytes,'relative_rms':error,'group':block})
    old=list(model.graph.node);del model.graph.node[:];model.graph.node.extend(pre+old)
    del model.graph.initializer[:];model.graph.initializer.extend(init)
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True,exist_ok=True);onnx.save(model,str(dst))
    return {'tensors_quantized':len(info),'storage_counts':dict(counts),'layers':info,'onnx_bytes':dst.stat().st_size}

def archive_size(directory,dict_path):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k in ['det','rec']:z.write(directory/k/'inference.onnx',k+'/inference.onnx')
        z.write(dict_path,'rec/inference.yml')
    return len(buffer.getvalue())

def main():
    p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('candidates',type=Path)
    args=p.parse_args();assert args.original.resolve()!=args.candidates.resolve()
    args.candidates.mkdir(parents=True,exist_ok=True)
    results={'original':{'compressed_model_bytes':archive_size(args.original,args.original/'rec/inference.yml')}}
    for frac in (0.0,0.4,0.7,1.0):
        name=f'hybrid_{int(frac*100):03d}';dst=args.candidates/name
        row={k:convert(args.original/k/'inference.onnx',dst/k/'inference.onnx',frac) for k in ('det','rec')}
        row['compressed_model_bytes']=archive_size(dst,args.original/'rec/inference.yml')
        results[name]=row
        print(name,row['compressed_model_bytes'],{k:row[k]['tensors_quantized'] for k in ('det','rec')},flush=True)
    (args.candidates/'storage-sizes.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
