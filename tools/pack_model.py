"""Lossless byte-plane shuffle of float32 tensor bytes (not quantization).
It is a storage transform only: the reconstructed model must match SHA-256 exactly.
"""
import argparse, hashlib, json, pathlib, struct, sys, zlib
import numpy as np
BLOCK=1<<20
MAX=64<<20
def model_ranges(p,raw):
    ranges=[]
    if p.suffix==".ort":
        import onnxruntime.tools.ort_format_model as fm
        sys.path.insert(0,str(pathlib.Path(fm.__file__).parent))
        from ort_flatbuffers_py.fbs.InferenceSession import InferenceSession
        g=InferenceSession.GetRootAs(raw).Model().Graph()
        for i in range(g.InitializersLength()):
            t=g.Initializers(i);n=t.RawDataLength()
            if t.DataType()==1 and n>=4096 and n%4==0:
                pos=t._tab.Vector(t._tab.Offset(12))
                assert raw[pos:pos+n]==t.RawDataAsNumpy().tobytes()
                ranges.append((pos,n))
    else:
        import onnx
        m=onnx.load(str(p))
        for t in m.graph.initializer:
            n=len(t.raw_data)
            if t.data_type==1 and n>=4096 and n%4==0:
                pos=raw.find(t.raw_data)
                assert pos>=0
                ranges.append((pos,n))
    ranges.sort();last=0
    for pos,n in ranges:
        if not(last<=pos and pos+n<=len(raw) and n%4==0):raise ValueError("Overlapping or invalid tensor ranges")
        last=pos+n
    return ranges
def pack(p):
    raw=p.read_bytes();assert 0<len(raw)<=MAX
    ranges=model_ranges(p,raw);assert len(ranges)<=4096
    enc=bytearray(raw)
    for o,n in ranges:
        for a in range(o,o+n,BLOCK):
            b=min(a+BLOCK,o+n)
            enc[a:b]=np.frombuffer(raw[a:b],dtype=np.uint8).reshape(-1,4).T.copy().tobytes()
    return struct.pack('<4sIII',b'BPS1',len(raw),BLOCK,len(ranges))+b''.join(struct.pack('<II',o,n) for o,n in ranges)+enc
def unpack(payload):
    magic,n,block,count=struct.unpack_from('<4sIII',payload,0)
    if magic!=b'BPS1' or not(0<n<=MAX and 4<=block<=BLOCK and block%4==0 and count<=4096):raise ValueError("Invalid header")
    offset=16+8*count
    if len(payload)!=offset+n:raise ValueError("Invalid payload size")
    out=bytearray(payload[offset:]);last=0
    for i in range(count):
        o,k=struct.unpack_from('<II',payload,16+8*i)
        if not(last<=o and 0<k and k%4==0 and o+k<=n):raise ValueError("Invalid tensor range")
        for a in range(o,o+k,block):
            b=min(a+block,o+k)
            out[a:b]=np.frombuffer(payload[offset+a:offset+b],dtype=np.uint8).reshape(4,-1).T.copy().tobytes()
        last=o+k
    return bytes(out)
def main():
    p=argparse.ArgumentParser();p.add_argument("model",type=pathlib.Path);p.add_argument("out",type=pathlib.Path);a=p.parse_args()
    payload=pack(a.model);raw=a.model.read_bytes()
    assert unpack(payload)==raw
    a.out.write_bytes(payload)
    # APK default deflate at level 6; reproducible comparable approximation
    d={"source":a.model.name,"bytes":len(raw),"original_sha256":hashlib.sha256(raw).hexdigest(),"packed_sha256":hashlib.sha256(payload).hexdigest(),"baseline_deflate6":len(zlib.compress(raw,6)),"packed_deflate6":len(zlib.compress(payload,6)),"byte_exact":True}
    print(json.dumps(d))
if __name__=='__main__':main()
