import sys,pathlib,zipfile,json,hashlib
p=pathlib.Path(sys.argv[1]);abi=sys.argv[2]
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 assert not any(n.startswith('assets/models/') or 'onnxruntime' in n.lower() or 'opencv_java' in n.lower() or 'ppocr' in n.lower() for n in z.namelist())
 libs=[i for i in z.infolist() if i.filename.startswith('lib/') and i.filename.endswith('.so')]
 assert libs and {i.filename.split('/')[1] for i in libs}=={abi},[i.filename for i in libs]
 assert b'ML Kit Japanese' in z.read('assets/study-ocr.js')
 print(json.dumps({'apk_bytes':p.stat().st_size,'apk_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'native_bytes':sum(i.compress_size for i in libs),'native_libs':[i.filename for i in libs]},indent=2))
