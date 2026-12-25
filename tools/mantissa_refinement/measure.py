from pathlib import Path
import json,sys,zipfile,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from float_entropy import pack,restore
from bpe3_codec import from_bpe2
root=Path(sys.argv[1]);target=Path(sys.argv[2]);target.mkdir(parents=True,exist_ok=True)
source=root/'candidates/adaptive';report={}
for arch in ('arm','amd64'):
    p=target/arch/'adaptive'
    subprocess.run([sys.executable,'-m','onnxruntime.tools.convert_onnx_models_to_ort',str(source),'--output_dir',str(p),'--optimization_style','Fixed','--enable_type_reduction','--target_platform',arch],check=True)
    if arch=='arm':
        bench=target/'bench.zip'
        with zipfile.ZipFile(bench,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for kind in ('det','rec'):
                file=p/kind/'inference.ort';old,_,_=pack(file)
                raw,new,modes=from_bpe2(old);assert raw==file.read_bytes()
                z.writestr(kind+'.ort',raw);z.writestr(kind+'.bpe2',old);z.writestr(kind+'.bpe3',new)
                report[kind]={'old_stream_bytes':len(old),'new_stream_bytes':len(new),'modes':modes}
        with zipfile.ZipFile(bench) as z:
            assert z.testzip() is None
            for k,v in report.items():
                v.update(bpe2_deflate6=z.getinfo(k+'.bpe2').compress_size,bpe3_deflate6=z.getinfo(k+'.bpe3').compress_size)
(target/'sizes.json').write_text(json.dumps(report,indent=2));print(report)
