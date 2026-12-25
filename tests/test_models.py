"""Desktop smoke test of the exact official models, using generated test text only.
This is not a test of the Android SDK, preprocessing/layout pipeline, or device performance.
"""
from pathlib import Path
import sys, hashlib
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image, ImageFont, ImageDraw

root=Path(sys.argv[1])
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
det=ort.InferenceSession(str(root/'det/inference.onnx'),opts,providers=['CPUExecutionProvider'])
rec=ort.InferenceSession(str(root/'rec/inference.onnx'),opts,providers=['CPUExecutionProvider'])
config=yaml.safe_load((root/'rec/inference.yml').read_text())
assert config['Global']['model_name']=='PP-OCRv6_small_rec'
labels=['<blank>']+config['PostProcess']['character_dict']+[' ']
assert len(labels)==rec.get_outputs()[0].shape[-1]
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',40)
def line(text):
    bbox=font.getbbox(text)
    im=Image.new('RGB',(bbox[2]-bbox[0]+24,bbox[3]-bbox[1]+20),'white')
    ImageDraw.Draw(im).text((12-bbox[0],10-bbox[1]),text,fill='black',font=font)
    return im
def recognize(im):
    width=min(320,max(1,round(im.width*48/im.height)))
    resized=np.asarray(im.resize((width,48)),dtype=np.float32)[:,:,::-1]/127.5-1
    tensor=np.zeros((1,3,48,320),np.float32)
    tensor[0,:,:,:width]=resized.transpose(2,0,1)
    output=rec.run(None,{'x':tensor})[0]
    ids=output[0].argmax(axis=-1)
    return ''.join(labels[int(x)] for i,x in enumerate(ids) if int(x)!=0 and (i==0 or x!=ids[i-1]))
samples=['採点結果','85/100点','数学','SPI TEST']
for text in samples:
    pred=recognize(line(text))
    print(repr(text),'->',repr(pred))
    assert pred.replace(' ','')==text.replace(' ','')
page=Image.new('RGB',(512,256),'white')
page.paste(line('採点結果'),(20,20));page.paste(line('85/100点'),(20,100))
x=np.asarray(page,dtype=np.float32)[:,:,::-1]/255
x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
out=det.run(None,{'x':x.transpose(2,0,1)[None].copy()})[0]
assert out.shape[1]==1 and np.isfinite(out).all()
hits=int((out>.3).sum());print('Detection probability map:',out.shape,'pixels > 0.3:',hits)
assert hits>100
print('PASS actual ONNX models: 4 recognition samples and detector map')
