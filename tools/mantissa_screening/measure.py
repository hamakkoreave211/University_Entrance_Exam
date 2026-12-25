"""Measure compressed ORT storage with the same lossless BPE2 codec."""
from pathlib import Path
import sys,subprocess,json,zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from float_entropy import pack,restore
root=Path(sys.argv[1]); dest=Path(sys.argv[2]); report={}
for name in ('original','mantissa'):
    source=root/'original' if name=='original' else root/'candidates'/name
    target=dest/name
    subprocess.run([sys.executable,'-m','onnxruntime.tools.convert_onnx_models_to_ort',str(source),'--output_dir',str(target),'--optimization_style','Fixed','--enable_type_reduction','--target_platform','arm'],check=True)
    model_bytes=0; rows={}
    for k in ('det','rec'):
        p=target/k/'inference.ort'; raw=p.read_bytes();payload,counts,gain=pack(p);assert restore(payload)==raw
        size=len(zlib.compress(payload,6));model_bytes+=size
        rows[k]={'raw_bytes':len(raw),'compressed_bytes':size,'modes':counts}
    dictionary=len(zlib.compress((root/'original/rec/inference.yml').read_bytes(),6))
    report[name]={'model_bytes':model_bytes+dictionary,'models':rows,'dictionary_bytes':dictionary}
(dest/'sizes.json').write_text(json.dumps(report,indent=2));print(report)
