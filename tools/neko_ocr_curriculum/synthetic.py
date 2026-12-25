"""Synthetic Japanese/English/math OCR data, deterministic, no user handwriting.
All training/validation strings, fonts, hashes, and unseen glyphs are auditable.
"""
import json,random,hashlib,math,unicodedata,io,functools
from pathlib import Path
from itertools import groupby
import numpy as np
from PIL import Image,ImageFont,ImageDraw,ImageFilter
from fontTools.ttLib import TTCollection,TTFont
N=Path('/usr/share/fonts/opentype/noto');D=Path('/usr/share/fonts/truetype/dejavu')
TRAIN_FONTS=[N/'NotoSansCJK-Regular.ttc',N/'NotoSerifCJK-Regular.ttc',D/'DejaVuSans.ttf']
TEST_FONTS=[N/'NotoSansCJK-Bold.ttc',N/'NotoSerifCJK-Bold.ttc',D/'DejaVuSans-Bold.ttf']
FALLBACK=D/'DejaVuMathTeXGyre.ttf'
@functools.lru_cache(None)
def cmap(p):
 p=Path(p)
 if p.suffix=='.ttc':return set(TTCollection(str(p)).fonts[0].getBestCmap())
 return set(TTFont(str(p)).getBestCmap())
@functools.lru_cache(None)
def font(p,size):return ImageFont.truetype(str(p),size,index=0)
def font_path(c,paths):
 return next((p for p in paths if ord(c) in cmap(p)),None)
def draw_line(text,rng,holdout=False):
 paths=(TEST_FONTS if holdout else TRAIN_FONTS).copy()
 if rng.random()<.5:paths[0],paths[1]=paths[1],paths[0]
 paths.append(FALLBACK)
 codes=[font_path(c,paths) for c in text];assert all(codes),(text,[c for c,p in zip(text,codes) if p is None])
 runs=[(p,''.join(c[0] for c in seq)) for p,seq in groupby(zip(text,codes),key=lambda z:z[1])]
 size=rng.randint(24,43);fonts=[(font(p,size),t) for p,t in runs]
 width=math.ceil(sum(f.getlength(t) for f,t in fonts))+16
 # All source glyphs drawn independently of image resizing; no tofu substitutions.
 bg=rng.choice([255,250,238]);img=Image.new('RGB',(max(width,20),size+20),(bg,)*3);d=ImageDraw.Draw(img);x=8
 shade=rng.choice([0,15,35])
 for f,t in fonts:
  d.text((x,size+3),t,font=f,anchor='ls',fill=(shade,)*3);x+=f.getlength(t)
 if rng.random()<.45:img=img.rotate(rng.uniform(-1.7,1.7),resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(bg,)*3)
 if rng.random()<.35:img=img.filter(ImageFilter.GaussianBlur(rng.uniform(.1,.45)))
 if rng.random()<.25:
  buf=io.BytesIO();img.save(buf,format='JPEG',quality=rng.randint(75,94));buf.seek(0);img=Image.open(buf).convert('RGB').copy()
 return img
def rec_tensor(im,width=640):
 w=min(width,max(1,round(im.width*48/im.height)))
 v=np.asarray(im.resize((w,48)),np.float32)[:,:,::-1]/127.5-1
 t=np.zeros((3,48,width),np.float32);t[:,:,:w]=v.transpose(2,0,1);return t,w
def det_tensor(im):
 v=np.asarray(im,np.float32)[:,:,::-1]/255
 return ((v-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1).copy()
# Authored strings, not copied textbook pages.
JP=['方程式','二次関数','複素数','確率','数列','整数','三角関数','微分','積分','円運動','力積','反応式','濃度','変数','速度','加速度','体積','運動量','水溶液','導関数','不等式','図形','漸化式','判別式','鉄道','選択肢','条件','分散','記述','ベクトル','必要条件','整数解','単位','極限','電場','電流','質量','熱量','角速度','関数','座標','実数']
VERB=['を求めよ。','を証明せよ。','を比較しなさい。','の値を示せ。','を計算せよ。','について説明せよ。','を選びなさい。','を考察せよ。','を明記せよ。','を解け。']
EN=['Calculate','Find','Compare','Explain','Choose','Show','Identify','Determine','Read','Describe','Consider','Evaluate']
NOUN=['the variable','the result','the reason','the equation','the correct answer','the main idea','the experiment','the difference','the evidence','the value','the relation','the graph']
def supported_text(text,paths):
 return all(font_path(c,paths) is not None for c in text)
def make_text(rng,i,labels,wide_pool):
 group=i%6;a,b,c=(rng.randint(1,99) for _ in range(3));v=rng.choice('xyzabmn')
 if group==0:return rng.choice(JP)+rng.choice(JP)+rng.choice(VERB),'jp'
 if group==1:return rng.choice(EN)+' '+rng.choice(NOUN)+' '+str(a)+'.','en'
 if group==2:return rng.choice([f'{v}² + {a}{v} − {b} = {c}',f'∫₀¹ ({a}−{v}²) dx',f'{a} < {v} ≤ {b}',f'v² = v₀² + {a}ax',f'ΔU = Q − {a}W',f'{a} × 10⁻³ m/s',f'Σ n² = {a}',f'√{a} + √{b}']), 'math'
 if group==3:return rng.choice([f'得点 {a}/100点',f'配点 {b}点',f'受験番号 {a:03d}{b:03d}',f'第{a}問（{c%8+1}）',f'得点 {a}.5 / 100']), 'score'
 if group==4:return rng.choice(JP)+f' {a}.{b:02d} '+rng.choice(['m/s²','mol/L','Ω','kg','℃','A','V']), 'mixed'
 return ''.join(rng.sample(wide_pool,min(rng.randint(3,6),len(wide_pool)))),'coverage'
HOLDOUT=[
 ('jp','正の実数について成立する条件'),('jp','瑠璃色の結晶と溶解平衡'),('jp','傍線部を自然な日本語に訳せ。'),('jp','それぞれの解を求めなさい。'),
 ('en','Although the data vary, the pattern remains.'),('en','Neither option is necessarily correct.'),('en','What does this observation imply?'),('en','The coefficient depends on temperature.'),
 ('math','x³ − 3x + 2 = 0'),('math','sin²θ + cos²θ = 1'),('math','∫₀¹ (1 − x²) dx'),('math','v² = v₀² + 2ax'),('math','Σ k² = n(n+1)(2n+1)/6'),('math','x ≠ 0'),('math','λ = h/p'),('math','0 ≤ x ≤ 1'),
 ('score','93.5 / 100点'),('score','合計 99.5 / 100'),('score','受験番号 001209'),('score','解答：③'),('score','得点：０点'),('score','減点 −0.5'),
 ('mixed','Na⁺ + Cl⁻'),('mixed','2H₂ + O₂ → 2H₂O'),('mixed','質量 0.20kg'),('mixed','重力加速度 9.8 m/s²'),('mixed','3.00 × 10⁸ m/s'),('mixed','電流 2.5A'),
 ('coverage','議・憂・鬱・攪・瑠'),('coverage','継承・実験・仮説'),('coverage','ア・イ・ウ・エ・オ'),('coverage','æ ñ Ω Δ θ π')]
def make_rec(labels,n=512,seed=20261225):
 # Preserve ALL labels in output. Record unsupported font glyphs. Do not slice vocabulary.
 train_paths=TRAIN_FONTS+[FALLBACK];test_paths=TEST_FONTS+[FALLBACK]
 glyphs=[c for c in labels[1:] if len(c)==1 and c!=' ' and supported_text(c,train_paths)]
 # Balanced candidate set includes scripts/digits/symbols represented in current font set.
 pool=[c for c in glyphs if unicodedata.category(c)[0] in 'LMNS' and not c.isspace()]
 rng=random.Random(seed);seen=set(x[1] for x in HOLDOUT);train=[];known=set(labels)
 # Curriculum covers each drawable label at least once, without dropping any output class.
 # Combining/control/format characters are not safely standalone; keep those classes but disclose unsupported coverage.
 drawable=[c for c in glyphs if unicodedata.category(c)[0] not in 'CMZ']
 rng.shuffle(drawable)
 coverage_texts=[''.join(drawable[i:i+6]) for i in range(0,len(drawable),6)]
 assert len(coverage_texts)<n, (len(coverage_texts),n)
 for t in coverage_texts:
  if t in seen:continue
  seen.add(t);im=draw_line(t,rng);x,w=rec_tensor(im);train.append((t,'coverage-full',x.astype(np.float16),w))
 attempts=0
 while len(train)<n:
  attempts+=1;assert attempts<n*100
  t,g=make_text(rng,len(train),labels,pool)
  if t in seen or not all(c in known for c in t) or not supported_text(t,train_paths):continue
  seen.add(t);im=draw_line(t,rng);x,w=rec_tensor(im);train.append((t,g,x.astype(np.float16),w))
 rng.shuffle(train)
 test=[]
 for g,t in HOLDOUT:
  assert supported_text(t,test_paths),(g,t)
  for k in range(2):
   im=draw_line(t,random.Random(seed+99991+len(test)),True)
   width=min(960,max(320,math.ceil(im.width*48/im.height/32)*32))
   x,w=rec_tensor(im,width);test.append((t,g,x,w))
 manifest={'seed':seed,'train_count':len(train),'test_count':len(test),'dictionary_classes':len(labels),'dictionary_font_supported':len(glyphs)+2,'dictionary_font_missing':len(labels)-len(glyphs)-2,'train_unique_labels':len(set(''.join(t for t,_,_,_ in train))),'coverage_drawable_labels':len(drawable),'train_tensor_storage':'float16 cache converted to float32 for both teacher and student; eval variable-width float32','train_width':640,'test_widths':sorted(set(x.shape[-1] for _,_,x,_ in test)),'train_test_text_disjoint':not(set(t for t,_,_,_ in train)&set(t for t,_,_,_ in test)),'train_fonts':[str(x) for x in train_paths],'holdout_fonts':[str(x) for x in test_paths], 'actual_train_texts':[{'text':t,'group':g,'tensor_sha256':hashlib.sha256(x.tobytes()).hexdigest()} for t,g,x,w in train],'actual_test_texts':[{'text':t,'group':g,'tensor_sha256':hashlib.sha256(x.tobytes()).hexdigest()} for t,g,x,w in test]}
 return train,test,manifest
def make_pages(rec_train,rec_test,n=96,seed=20261226):
 def page(rows,rng,holdout):
  img=Image.new('RGB',(320,192),'white');mask=np.zeros((1,192,320),np.float32)
  for i,t in enumerate(rows):
   line=draw_line(t,rng,holdout)
   if line.width>300:line=line.resize((300,max(12,round(line.height*300/line.width))),Image.Resampling.BICUBIC)
   if line.height>40:line=line.resize((max(1,round(line.width*40/line.height)),40),Image.Resampling.BICUBIC)
   x=rng.randint(8,max(8,310-line.width));y=7+i*46
   img.paste(line,(x,y));mask[:,y:y+line.height,x:x+line.width]=1
  return det_tensor(img),mask
 rng=random.Random(seed)
 tr=[page([rng.choice(rec_train)[0] for _ in range(rng.randint(2,4))],rng,False) for _ in range(n)]
 te=[page([rng.choice(rec_test)[0] for _ in range(rng.randint(2,4))],rng,True) for _ in range(16)]
 # Blank control; no text invented.
 te.append((det_tensor(Image.new('RGB',(320,192),'white')),np.zeros((1,192,320),np.float32)))
 return tr,te
