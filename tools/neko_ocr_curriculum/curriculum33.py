"""Contextual rare-glyph coverage and original diverse educational text.
No evaluation strings are used for optimization."""
from pathlib import Path
import random,math,unicodedata
import numpy as np
from synthetic import TRAIN_FONTS,TEST_FONTS,FALLBACK,draw_line,rec_tensor,supported_text
from next_curriculum import education,ctc_frames
SUBJECT=('the observed particle','the moving body','the reaction mixture','the measured current','the given function','the sample of water','the magnitude of the vector','the number of trials','the experimental result','the estimated probability','the initial velocity','the applied force','the concentration of the solution','the horizontal displacement','the second derivative','the material under study','the independent variable','the value of the parameter','the volume of the container','the distribution of the data','the magnetic field','the coefficient of friction','the density of the gas','the rate of change')
VERB=('increases with time','depends on the initial state','is smaller than expected','remains nearly constant','approaches a limiting value','can be determined from the graph','changes in a predictable way','is affected by temperature','has a positive value','is proportional to the measured quantity','varies between the two cases','is independent of the reference frame','can be obtained by substitution','does not satisfy the stated condition','must be expressed in appropriate units')
CLAUSE=('we cannot draw a definite conclusion','the result agrees with the proposed model','the calculation must be repeated','an additional assumption is required','the same method can be applied to the next case','there is no need to introduce another variable','the sign of the expression must be considered','this approach gives a useful approximation','the observed trend should be explained','the two quantities must not be confused','a small systematic error may remain','the following relation provides a useful check','the original condition is still satisfied','the difference between the estimates is significant')
WORDS=('approximate','coefficient','acceleration','equilibrium','distribution','probability','independent','experiment','concentration','transformation','difference','temperature','measurement','observation','hypothesis','necessary','sufficient','derivative','integration','displacement','perpendicular','parallel','horizontal','vertical','velocity','constant','condition','evaluate','potential','chemical','physical','substitution','solution','sequence','particle','surface','boundary','interval','value','energy','momentum','pressure','frequency','amplitude','oscillation','relation','variable','evidence','represent','determine','compare','conclude','interpret','explain','argument','average','maximum','minimum','radius','distance','magnetic','electric','relative','systematic','fraction')
def english(r):
 a,b,c=r.choice(SUBJECT),r.choice(VERB),r.choice(CLAUSE)
 return r.choice([f'Although {a} {b}, {c}.',f'If {a} {b}, {c}.',f'Explain why {a} {b}; {c}.',f'In this experiment, {a} {b}. Therefore, {c}.',f'The graph shows that {a} {b}.',f'To understand the result, compare how {a} {b}.',f'For example, {a} {b}.',f'{a.capitalize()} {b}; {c}.',f'Question {r.randint(1,99)}: '+r.choice(WORDS)+' '+r.choice(WORDS)+'.',' '.join(r.sample(WORDS,r.randint(3,7))).capitalize()+'.'])
def pool(labels,paths):
 return [c for c in labels[1:] if len(c)==1 and not c.isspace() and unicodedata.category(c)[0] in 'LNSP' and supported_text(c,paths)]
def create(labels,used,seed,edu=1800,rare=True,holdout=False):
 r=random.Random(seed);known=set(labels);paths=(TEST_FONTS if holdout else TRAIN_FONTS)+[FALLBACK];rows=[];attempts=0
 # English 40%; remaining educational Japanese, math, score, mixed.
 groups=(1,1,0,2,3,4,1,0,2,4) if not holdout else (0,1,2,3,4,5)
 glyphs=pool(labels,paths)
 while len(rows)<edu:
  group=groups[len(rows)%len(groups)]
  if group==1:t,g=english(r),'en'
  elif group==5:t,g=''.join(r.sample(glyphs,5)),'coverage'
  else:t,g=education(r,group)
  attempts+=1;assert attempts<edu*200
  if t in used or not set(t)<=known or not supported_text(t,paths):continue
  rows.append((t,g));used.add(t)
 if rare:
  deck=glyphs.copy();r.shuffle(deck)
  # At least one contiguous, natural-context line for every supported glyph.
  for i in range(0,len(deck),6):
   part=deck[i:i+6]
   if len(part)<6:part+=r.sample(glyphs,6-len(part))
   t=''.join(part)
   while t in used:r.shuffle(part);t=''.join(part)
   used.add(t);rows.append((t,'coverage'))
  assert set(glyphs)<=set(''.join(t for t,g in rows if g=='coverage'))
 return rows,glyphs
def source(t,seed,held):
 return draw_line(t,random.Random(seed),held)
def legacy(t,g,seed):
 im=source(t,seed,True);n=im.width*48/im.height;w=min(960,max(320,math.ceil(n/32)*32));x,k=rec_tensor(im,w);return t,g,x,k
def natural(t,g,seed,held):
 im=source(t,seed,held);n=math.ceil(im.width*48/im.height)
 w=min(2048,max(320,math.ceil(n/32)*32));x,k=rec_tensor(im,w);return t,g,x,k
def train_render(t,g,seed):
 im=source(t,seed,False);n=math.ceil(im.width*48/im.height);need=ctc_frames(t)+8
 # Bucket natural aspect ratios; no long-line cap below CTC capacity.
 w=next((k for k in (320,384,448,512,640,768,896,1024,1280,1536,1792,2048) if k>=max(min(n,2048),need*8)),None)
 assert w is not None,(len(t),g,n,need)
 x,k=rec_tensor(im,w);assert x.shape[-1]//8>=need and k>=min(n,2048)-1
 return t,g,x.astype('f2'),k
