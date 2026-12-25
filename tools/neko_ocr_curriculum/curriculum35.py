"""Geometry and typeface augmentation + English-dominant training curriculum.
Exact text labels, original synthetic text, excludes all known test/training strings.
"""
import math,random,unicodedata
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from synthetic import TRAIN_FONTS,TEST_FONTS,FALLBACK,draw_line,supported_text,rec_tensor
from curriculum33 import english,pool
from next_curriculum import education,ctc_frames
EXTRA=[Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf')]
PAIR_WORDS=(
 'minimum maximum moment momentum movement',
 'constant constraint contrast construct',
 'independent dependent independence dependence',
 'positive negative relative absolute',
 'coefficient efficient sufficient insufficient',
 'equilibrium equivalent equivalence equation',
 'partial particle particle partial',
 'force field flow flux fluid',
 'variation variable variance various',
 'integral integer integration integrated',
 'observe observation observed observer',
 'measure measured measurement measuring',
 'length height width weight',
 'necessary necessarily sufficient sufficiently',
 'position precision pressure previous',
 'separate separation successive sequence',
 'increase decrease increasing decreasing',
 'derivative differentiate difference differential',
 'rotation translation transformation transition',
 'physical chemical electrical mechanical',
 'therefore nevertheless however consequently',
 'assumption conclusion condition contradiction')
def hard_english(r):
    words=r.choice(PAIR_WORDS).split()
    a,b=r.sample(words,2)
    return r.choice([f'Compare {a} with {b} in case {r.randint(1,199)}.',
                     f'The distinction between {a} and {b} must be explained.',
                     f'Use the terms {a}, {b}, and {r.choice(words)} in your answer.',
                     f'Explain why {a} is not the same as {b}.',
                     english(r)])
def create_train(labels,used,seed,edu=3200):
    r=random.Random(seed);known=set(labels);paths=TRAIN_FONTS+[FALLBACK];rows=[];attempts=0
    # Half English, frequent Japanese and critical score/math groups retained.
    schedule=(1,0,1,2,1,3,1,4,0,1)
    while len(rows)<edu:
        group=schedule[len(rows)%len(schedule)]
        t,g=(hard_english(r),'en') if group==1 else education(r,group)
        attempts+=1
        assert attempts<edu*400
        if t in used or not set(t)<=known or not supported_text(t,paths):continue
        used.add(t);rows.append((t,g))
    glyphs=pool(labels,paths);deck=glyphs.copy();r.shuffle(deck)
    for i in range(0,len(deck),6):
        part=deck[i:i+6]
        if len(part)<6:part+=r.sample(glyphs,6-len(part))
        t=''.join(part)
        while t in used:r.shuffle(part);t=''.join(part)
        used.add(t);rows.append((t,'coverage'))
    assert set(glyphs)<=set(''.join(t for t,g in rows if g=='coverage'))
    return rows,glyphs
def render(t,g,seed):
    r=random.Random(seed)
    # New independent font family for English only, never substitute missing glyphs.
    import synthetic
    old=synthetic.TRAIN_FONTS[:]
    alternatives=[p for p in EXTRA if p.exists() and supported_text(t,[p])]
    try:
        if g=='en' and alternatives and r.random()<.34:
            synthetic.TRAIN_FONTS[:]=[r.choice(alternatives),r.choice(alternatives),old[2]]
        im=draw_line(t,r,False)
    finally:
        synthetic.TRAIN_FONTS[:]=old
    # Phase-aware training, both margins preserved. A slight recorded shift
    # simulates the exact inference ensemble without cropping the source.
    n=math.ceil(im.width*48/im.height);dx=r.choice((0,2,4,6))
    if n>2042:dx=0
    needed=ctc_frames(t)+8
    w=next((k for k in (320,384,448,512,640,768,896,1024,1280,1536,1792,2048) if k>=max(min(n+dx,2048),needed*8)),None)
    assert w is not None
    x,active=rec_tensor(im,w-dx)
    # rec_tensor may have non-bucket width for intermediate only; final is bucket aligned.
    if dx:
        y=np.zeros((3,48,w),'f4');y[:,:,:dx]=x[:,:,:1];y[:,:,dx:dx+active]=x[:,:,:active];x=y
    assert x.shape[-1]==w and w//8>=needed and active>=min(n,2048)-1
    return t,g,x.astype('f2'),active+dx
