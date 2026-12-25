"""Compare exact original ORT and every ordinary APK asset/native entry."""
import sys,zipfile,json,hashlib,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from float_entropy import restore
from float_entropy import restore as old_restore

def run(old,new,out):
    result={'asset_differences':[],'native_differences':[],'model_differences':[],'model_sha256':{}}
    with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as b:
        for prefix,field in [('assets/','asset_differences'),('lib/','native_differences')]:
            names=lambda z:{n for n in z.namelist() if n.startswith(prefix) and not n.endswith('.ort.bpe') and not n.startswith('assets/dexopt/')}
            a_names,b_names=names(a),names(b)
            result[field]=sorted((a_names^b_names)|{n for n in a_names&b_names if a.read(n)!=b.read(n)})
        for kind in ('det','rec'):
            name=f'assets/models/{kind}/inference.ort.bpe'
            ref=old_restore(a.read(name));cand=restore(b.read(name))
            if ref!=cand:result['model_differences'].append(name)
            result['model_sha256'][kind]=hashlib.sha256(cand).hexdigest()
    result['pass']=not any(result[k] for k in ('asset_differences','native_differences','model_differences'))
    out.write_text(json.dumps(result,indent=2));print(result);assert result['pass']
if __name__=='__main__':run(*map(pathlib.Path,sys.argv[1:4]))
