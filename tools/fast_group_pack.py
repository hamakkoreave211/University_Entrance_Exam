"""Candidate wrapper preserving exact FP32 ORT bytes.
Select fast BPE4 only when the whole encoded model compresses smaller.
"""
from float_entropy import pack as pack_bpe2,restore as restore_bpe2
from deflate_search.exponent_group import repack,unpack
from deflate_native.measure_deflate import compress

def restore(data):
    return unpack(data) if data[:4]==b'BPE4' else restore_bpe2(data)

def pack(path):
    bpe2,counts,gain=pack_bpe2(path)
    new,new_counts=repack(bpe2,(5,))
    before,after=len(compress(bpe2,12)),len(compress(new,12))
    if after>=before:return bpe2,counts,gain
    assert restore(new)==path.read_bytes()
    print('BPE4 fast grouping:',before,after,flush=True)
    return new,new_counts,[before-after]
