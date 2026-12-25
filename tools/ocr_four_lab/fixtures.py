"""Versioned synthetic textbook-like test pages; user answer images never used."""
from pathlib import Path
import json,hashlib,random,io
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from fontTools.ttLib import TTCollection,TTFont
from itertools import groupby
FONTS=Path('/usr/share/fonts/opentype/noto')
DATA={
'jp': [
 ['二次関数の最大値を求めよ。','京都大学 理学部'],
 ['次の二つの条件を満たす整数を求めよ。','数列の一般項を求めなさい。'],
 ['物体に作用する力をすべて示せ。','運動量と力積の関係'],
 ['確率変数の期待値と分散を求める。','微分積分・ベクトル・整数'],
 ['下線部の意味を説明しなさい。','必要条件と十分条件'],
 ['瑠璃・憂鬱・攪拌・継承','仮名とカタカナの区別'],
 ['地球温暖化の要因を考察せよ。','水溶液の濃度'],
 ['数学的帰納法を用いて証明せよ。','条件を満たすすべての実数']],
'en':[
 ['The experiment was conducted twice.','Choose the appropriate answer.'],
 ['Although the results vary, the pattern is consistent.'],
 ['The evidence does not support this conclusion.','Explain the reason in your own words.'],
 ['Neither A nor B is correct.','Identify the main argument.'],
 ['No fewer than three variables are involved.'],
 ['What did the author intend to show?','The difference is significant.'],
 ['The initial velocity determines the trajectory.'],
 ['ABCD abcdefg 0123456789','English grammar and comprehension']],
'math':[
 ['x² + 2x + 1 = 0','aₙ = 2n + 1'],
 ['v² = v₀² + 2ax','E = mc²'],
 ['F = −kx','T = 2π√(l/g)'],
 ['∫₀¹ (1 − x²) dx','0 ≤ x ≤ 1'],
 ['sin²θ + cos²θ = 1','x ≠ 0'],
 ['Σ k² = n(n+1)(2n+1)/6','λ = h/p'],
 ['R = ρl/S','ΔU = Q − W'],
 ['x = (−b ± √(b²−4ac)) / 2a']],
'score':[
 ['85/100点','合格'],['得点 93.5 / 100','配点 25点'],
 ['受験番号 001209','第12問（3）'],['0点','0/100'],
 ['合計 99.5 / 100','減点 −0.5'],['得点：０点','判定：未評価'],
 ['解答：③','選択肢 A B C D'],['進捗率 76.2%','2026年12月25日']],
'mixed':[
 ['重力加速度 9.8 m/s²','力学的エネルギー保存則'],
 ['水素イオン濃度 pH = 7','Na⁺ + Cl⁻'],
 ['実験結果：0.025 mol/L','The temperature is 25°C.'],
 ['抵抗値 10Ω','電流 2.5A'],
 ['（ア）（イ）（ウ）','TOEIC 800'],
 ['第1問  x³ − 3x + 2 = 0','Find the derivative.'],
 ['二次方程式  f(x) = x² + 2x','Let x be a real number.'],
 ['質量 0.20kg','3.00 × 10⁸ m/s']],
'page':[
 ['第1問　数学','次の方程式を解け。','x² − 5x + 6 = 0','解答欄（1）'],
 ['第2問　物理','一定の力が質点に作用する。','運動方程式 F = ma','単位を明記せよ。'],
 ['Question 3','The following passage describes an experiment.','Explain the result in Japanese.','配点 20点'],
 ['第4問　理科','化学反応式を完成させよ。','2H₂ + O₂ → 2H₂O','有効数字3桁'],
 ['問一　文章を読んで答えなさい。','傍線部の理由を述べよ。','記述式問題','解答欄'],
 ['数学　重要例題','図形の面積を求めよ。','∠ABC = 60°','途中式を示すこと。'],
 ['選択肢 A B C D','試験時間 120 分','受験番号 A12345','合計 100 点'],
 ['学習記録','数学・物理・英語','本日の復習：3時間15分','正解と解説']],
}
def generate(out):
 out.mkdir(parents=True,exist_ok=True);manifest=[]
 fonts=[FONTS/'NotoSansCJK-Regular.ttc',FONTS/'NotoSerifCJK-Regular.ttc',FONTS/'NotoSansCJK-Bold.ttc',FONTS/'NotoSerifCJK-Bold.ttc']
 assert all(p.is_file() for p in fonts)
 fallback_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
 fallback_cmap=TTFont(str(fallback_path)).getBestCmap()
 cmaps=[TTCollection(str(p)).fonts[0].getBestCmap() for p in fonts]
 def runs(txt,cmap,font,fallback):
  assert all(ord(c) in cmap or ord(c) in fallback_cmap for c in txt),txt
  return [(font if key else fallback,''.join(chars)) for key,chars in groupby(txt,key=lambda c:ord(c) in cmap)]
 def width_of(txt,cmap,font,fallback):
  return sum(f.getlength(t) for f,t in runs(txt,cmap,font,fallback))
 for group,cases in DATA.items():
  for j,rows in enumerate(cases):
   i=len(manifest);width=1600 if j%4==0 else 1280
   size=(48,38,28,42)[j%4];font=ImageFont.truetype(str(fonts[j%4]),size);fallback=ImageFont.truetype(str(fallback_path),size);cmap=cmaps[j%4]
   # Fit long labels without clipping. Keep actual visible glyphs, no normalization.
   while max(width_of(s,cmap,font,fallback) for s in rows)>width-100:
    size-=1;font=ImageFont.truetype(str(fonts[j%4]),size);fallback=ImageFont.truetype(str(fallback_path),size)
   line_height=max(60,size+32);height=80+line_height*len(rows)
   bg=255 if j%4!=3 else 242
   im=Image.new('RGB',(width,height),(bg,)*3);draw=ImageDraw.Draw(im)
   for k,txt in enumerate(rows):
    y=24+k*line_height+size;x=32+(k%2)*8
    for f,t in runs(txt,cmap,font,fallback):
     draw.text((x,y),t,font=f,anchor='ls',fill=(18,)*3 if j%4==3 else (0,)*3);x+=f.getlength(t)
   if j%4==1:im=im.rotate(1.5,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(bg,)*3)
   if j%4==2:im=im.filter(ImageFilter.GaussianBlur(.40))
   if j%4==3:
    rng=np.random.default_rng(20261225+i);a=np.clip(np.array(im,dtype=np.int16)+rng.normal(0,2,(im.height,im.width,1)),0,255).astype(np.uint8);im=Image.fromarray(a)
   suffix='.jpg' if j%4==3 else '.png';name=f'{i:03d}-{group}{suffix}';p=out/name
   if suffix=='.jpg':im.save(p,quality=82,subsampling=0)
   else:im.save(p)
   manifest.append({'id':i,'group':group,'path':name,'truth':rows,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size_px':list(im.size),'codec':'jpeg' if suffix=='.jpg' else 'png','critical':group in ('math','score')})
 # Blank page measures hallucination/false positives; no character denominator.
 p=out/'048-blank.png';Image.new('RGB',(1280,250),'white').save(p)
 manifest.append({'id':48,'group':'blank','path':p.name,'truth':[],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size_px':[1280,250],'codec':'png','critical':True})
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 print('Generated',len(manifest),'synthetic pages; no private images.')
if __name__=='__main__':
 import sys;generate(Path(sys.argv[1]))
