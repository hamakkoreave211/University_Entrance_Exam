"""Original educational sentences and repeated, position-supervised wide-alphabet glyphs."""
import random,unicodedata,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from synthetic import TRAIN_FONTS,TEST_FONTS,FALLBACK,cmap,font,supported_text,draw_line,rec_tensor
JP=('頂点','直交座標','接線','焦点','漸近線','十分条件','背理法','帰納法','斜面','摩擦係数','弾性衝突','重心','静電誘導','等電位面','干渉縞','偏光','屈折率','飽和蒸気圧','溶解度積','滴定','電離平衡','酸化還元','有機化合物','極座標','相似','合同','余弦定理','部分積分','特性方程式','二項分布','標準偏差','独立試行','偏角','複素平面','有理数','無理数','剛体','振動数','共鳴','仕事率','磁束','起電力','半減期','触媒','結晶格子','沈殿','質量保存','濃度','運動方程式','素数')
ACT=('に着目し、途中式を示せ。','から導かれる関係を説明せよ。','を仮定すると矛盾が生じる。','の変化を図に描き、理由を述べよ。','を用い、最大値と最小値を求めよ。','の条件が必要であることを証明せよ。','の向きと大きさを答えなさい。','が一定となる場合を考察せよ。','について、正しい選択肢を選べ。','の定義を確認し、式を変形せよ。')
EN_A=('A small change in','The relationship between','Under the given conditions,','When the experiment is repeated,','The graph illustrates','Suppose the initial value of','An alternative approach to','The observations indicate that','Without additional information,','The resulting expression for','In contrast to the previous case,','The following statement about')
EN_B=('the measured quantity','the independent variable','the angular velocity','the probability distribution','the boundary condition','the sample temperature','the original hypothesis','the unknown coefficient','the equilibrium state','the experimental evidence','the curved trajectory','the given sequence','the electric potential','the function under consideration')
EN_C=('may depend on the initial conditions.','should be justified by a clear argument.','can be derived in another way.','is not always sufficient.','must be evaluated carefully.','changes as the parameter increases.','suggests a different interpretation.','is represented by the dotted line.','is relevant to the next question.','requires a more precise calculation.')
def education(r,j):
 a,b,c=(r.randint(1,199) for _ in range(3));x=r.choice('xyztabmn');g=j%5
 if g==0:return r.choice([r.choice(JP)+r.choice(ACT),f'{r.choice(JP)}と{r.choice(JP)}の関係を述べよ。',f'{a}個の場合について{r.choice(JP)}を求めよ。',f'{r.choice(JP)}が{a}になる条件を考えよ。']),'jp'
 if g==1:return r.choice([r.choice(EN_A)+' '+r.choice(EN_B)+' '+r.choice(EN_C),f'For question {a}, explain why {r.choice(EN_B)} {r.choice(EN_C)}',f'Compare cases {a} and {b} using {r.choice(EN_B)}.']),'en'
 if g==2:return r.choice([f'{x}³ − {a}{x}² + {b}{x} = {c}',f'∫₀¹ ({a}{x}² + {b}) d{x}',f'lim n→∞ ({a}n+{b})/({c}n+1)',f'−{a} ≤ {x} < {b}',f'√({a}² + {b}²) = r',f'α = {a}π/{b}, β = {c}π/{b}',f'd²{x}/dt² = −{a}{x}',f'Σ k² = {a}({a}+1)(2×{a}+1)/6',f'P(A∩B) = {a}/{b}',f'log₂ {x} = {a}',f'ΔE = {a}Q − {b}W',f'|{x}−{a}| ≥ {b}',f'{a}×10⁻⁶ + {b}×10⁻³',f'({x}+{a})² ≠ {b}']),'math'
 if g==3:return r.choice([f'第{a}問（{b%8+1}） 配点 {c%20+1}点',f'得点：{a%101}.{b%10} / 100',f'減点 −{a%10}.{b%10}',f'受験番号 {a:03d}{b:03d}',f'【解答】{a%9+1}、{b%9+1}',f'小計 {a}/{b}点',f'問{a%30+1}：{b%20+1}点中{c%10}点']),'score'
 return r.choice([f'{r.choice(JP)} {a}.{b:02d} {r.choice(["m/s²","kg","mol/L","Ω","℃","J","A","V","N","Hz"])}',f'{a}H₂ + {b}O₂ → {c}H₂O',f'Na⁺ + Cl⁻ → NaCl {a} mol',f'温度 {a}℃、圧力 {b} kPa',f'λ = {a}.{b:02d} nm、振動数 {c} Hz',f'質量{a}g、速度{b}m/s']),'mixed'
def text_rows(labels,used,count,seed,holdout=False):
 r=random.Random(seed);known=set(labels);paths=(TEST_FONTS if holdout else TRAIN_FONTS)+[FALLBACK];out=[];attempt=0
 while len(out)<count:
  j=len(out);t,g=education(r,j)
  if holdout and j%6==5:
   pool=[c for c in labels[1:] if len(c)==1 and unicodedata.category(c)[0] in 'LNS' and not c.isspace() and supported_text(c,paths)] if j==5 else pool
   t=''.join(r.sample(pool,5));g='coverage'
  attempt+=1;assert attempt<count*150
  if t in used or not set(t)<=known or not supported_text(t,paths):continue
  used.add(t);out.append((t,g))
 return out
class GlyphDeck:
 def __init__(self,labels,seed=20270523):
  self.r=random.Random(seed)
  paths=TRAIN_FONTS+[FALLBACK]+sorted(Path('/usr/share/fonts/opentype').glob('ipafont*/*.ttf'))
  paths=[p for p in paths if p.exists()]
  maps=[cmap(p) for p in paths];self.fonts={};self.labels=labels;self.count=np.zeros(len(labels),dtype='i4')
  for i,c in enumerate(labels):
   if len(c)!=1 or c.isspace() or unicodedata.category(c)[0] not in 'LNSP':continue
   pp=[p for p,cm in zip(paths,maps) if ord(c) in cm]
   if pp:self.fonts[i]=pp
  self.deck=[];self.cycles=0
 def take(self):
  if not self.deck:self.deck=list(self.fonts);self.r.shuffle(self.deck);self.cycles+=1
  i=self.deck.pop();self.count[i]+=1;return i
 def batch(self,batch):
  images=[];targets=[];positions=[]
  for _ in range(batch):
   bg=self.r.randint(230,255);im=Image.new('RGB',(320,48),(bg,)*3);d=ImageDraw.Draw(im);ids=[];pos=[]
   for j in range(6):
    i=self.take();ch=self.labels[i];f=font(self.r.choice(self.fonts[i]),self.r.randint(23,40));box=f.getbbox(ch);cx=29+j*52+self.r.randint(-3,3);cy=24+self.r.randint(-2,2)
    x=round(cx-(box[0]+box[2])/2);y=round(cy-(box[1]+box[3])/2)
    shade=self.r.randint(0,45);d.text((x,y),ch,font=f,fill=(shade,)*3);ids.append(i);pos.append(max(0,min(39,round(cx/8))))
   if self.r.random()<.33:im=im.filter(ImageFilter.GaussianBlur(self.r.uniform(.1,.6)))
   images.append((np.asarray(im,np.float32).transpose(2,0,1)/127.5-1));targets.append(ids);positions.append(pos)
  return np.stack(images),np.asarray(targets),np.asarray(positions)

def ctc_frames(target):
 # Consecutive identical labels require an intervening blank.
 return len(target)+sum(a==b for a,b in zip(target,target[1:]))
def render_safe(text,group,seed,held=False):
 # Preserve natural aspect ratio and ensure CTC can represent the full text.
 # Widths vary by line, so there is no fixed 960px cap for long English.
 im=draw_line(text,random.Random(seed),held)
 natural=math.ceil(im.width*48/im.height)
 required=ctc_frames(text)
 width=32*math.ceil(max(320,natural,8*(required+8))/32)
 assert width<=2048,(group,len(text),natural,width)
 x,n=rec_tensor(im,width)
 assert width//8>=required and n>=natural-1
 return (text,group,x if held else x.astype('f2'),n)
