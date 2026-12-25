"""Check exact pinned baseline ORTs and construct union kernel configuration."""
import hashlib,json,pathlib,shutil,subprocess,sys
H={'arm':['c278eddafe6e549a91cdc91b751afb2ff4ac84e49747d88da786112bcdea7adf','b217018928595b65219a0ec8ac6beb6590d0e85f0300ae763f2fac3043d090cc'],'amd64':['c5798f39a1ea89987110f06f16fffb7820b55ebc7f7d611e8bd046442336ced2','7a654ff5ac7ff3d75bf2eaf522972b2dccc68be07d590947010da7cbd39915dd']}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(p):return sorted(''.join(s.split()) for s in p.read_text().splitlines() if s.strip() and not s.lstrip().startswith('#'))
small,tiny,union=map(pathlib.Path,sys.argv[1:4]);arch=sys.argv[4]
union.mkdir(parents=True,exist_ok=True)
m=json.loads((tiny/'manifest.json').read_text())
for i,k in enumerate(('det','rec')):
 src=small/arch/k/'inference.ort';assert sha(src)==H[arch][i];shutil.copyfile(src,union/f'small-{k}.ort')
 src=tiny/arch/f'{k}.ort';assert sha(src)==m['models'][arch][k]['ort_sha256'];shutil.copyfile(src,union/f'tiny-{k}.ort')
cfg=union/'required_operators_and_types.config'
subprocess.run([sys.executable,'-m','onnxruntime.tools.create_reduced_build_config','--format','ORT','--enable_type_reduction',str(union),str(cfg)],check=True)
same=canon(cfg)==canon(small/arch/'required_operators_and_types.config')
(union/'reuse-baseline.txt').write_text('yes' if same else 'no')
print('Exact union config match:',same)
