"""Android-only, lossless extraction of the built-in completion image.
Never changes the official standalone HTML, state keys, user images, or OCR.
"""
import base64,hashlib,re,pathlib,json,argparse
TAG=re.compile(rb'<script id="exam-completion-image" type="application/octet-stream">(data:image/webp;base64,([A-Za-z0-9+/=]+))</script>')
NAME="exam-completion.webp"
OLD=b"const completionImageDefault=()=>document.getElementById('exam-completion-image').textContent;"
NEW=b"const completionImageDefault=()=> 'exam-completion.webp';"
OLD_GUARD=rb"if(typeof src!=='string'||!/^data:image\/(?:png|jpeg|webp|gif);base64,/.test(src))continue;"
NEW_GUARD=rb"if(typeof src!=='string'||(src!==completionImageDefault()&&!/^data:image\/(?:png|jpeg|webp|gif);base64,/.test(src)))continue;"
def sha(b):return hashlib.sha256(b).hexdigest()
def transform(raw):
    matches=list(TAG.finditer(raw));assert len(matches)==1
    m=matches[0]
    image=base64.b64decode(m.group(2),validate=True)
    assert image[:4]==b'RIFF' and image[8:12]==b'WEBP' and base64.b64encode(image)==m.group(2)
    assert raw.count(OLD)==1 and raw.count(OLD_GUARD)==1
    out=raw[:m.start()]+raw[m.end():]
    out=out.replace(OLD,NEW).replace(OLD_GUARD,NEW_GUARD)
    assert out.count(NEW)==1 and out.count(NEW_GUARD)==1
    assert out.replace(NEW,OLD).replace(NEW_GUARD,OLD_GUARD)==raw[:m.start()]+raw[m.end():]
    assert b'id="exam-completion-image"' not in out
    return out,image,{'html_before_bytes':len(raw),'html_after_bytes':len(out),'image_bytes':len(image),'image_sha256':sha(image),'exact_original_image_base64_restoration':True,'original_html_sha256':sha(raw),'android_html_sha256':sha(out)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('directory',type=pathlib.Path);a=p.parse_args()
    out,image,report=transform(a.source.read_bytes())
    a.directory.mkdir(parents=True,exist_ok=True)
    (a.directory/'index.html').write_bytes(out);(a.directory/NAME).write_bytes(image)
    (a.directory.parent/'lazy-completion.json').write_text(json.dumps(report,indent=2));print(report)
