"""Lossless APK DEFLATE encoder evaluation; no Android-side new dependency."""
import ctypes as c, ctypes.util, hashlib, json, pathlib, time, zlib, zipfile, statistics, sys
lib=c.CDLL(ctypes.util.find_library('deflate') or 'libdeflate.so.0')
lib.libdeflate_alloc_compressor.argtypes=[c.c_int]
lib.libdeflate_alloc_compressor.restype=c.c_void_p
lib.libdeflate_deflate_compress_bound.argtypes=[c.c_void_p,c.c_size_t]
lib.libdeflate_deflate_compress_bound.restype=c.c_size_t
lib.libdeflate_deflate_compress.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
lib.libdeflate_deflate_compress.restype=c.c_size_t
lib.libdeflate_free_compressor.argtypes=[c.c_void_p]
lib.libdeflate_free_compressor.restype=None

def compress(data,level=12):
    p=lib.libdeflate_alloc_compressor(level)
    if not p:raise MemoryError('libdeflate compressor')
    try:
        bound=lib.libdeflate_deflate_compress_bound(p,len(data))
        out=c.create_string_buffer(bound)
        n=lib.libdeflate_deflate_compress(p,data,len(data),out,bound)
        if not n:raise ValueError('compression failed')
        return out.raw[:n]
    finally:lib.libdeflate_free_compressor(p)

def measure(apk,out):
    rows=[]
    with zipfile.ZipFile(apk) as z:
        for i in z.infolist():
            if not i.filename.endswith('.ort.bpe'):continue
            raw=z.read(i)
            for level in (6,9,12):
                t=time.monotonic(); packed=compress(raw,level)
                encode_ms=round((time.monotonic()-t)*1000,2)
                elapsed=[]
                for k in range(5):
                    t=time.monotonic(); restored=zlib.decompress(packed,-15)
                    elapsed.append((time.monotonic()-t)*1000)
                    assert restored==raw
                row={'entry':i.filename,'level':level,'baseline_bytes':i.compress_size,'bytes':len(packed),'saved':i.compress_size-len(packed),'sha256':hashlib.sha256(raw).hexdigest(),'encode_ms':encode_ms,'decode_median_ms':round(statistics.median(elapsed),2)}
                rows.append(row);print(row,flush=True)
    out.write_text(json.dumps(rows,indent=2))

if __name__=='__main__': measure(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))
