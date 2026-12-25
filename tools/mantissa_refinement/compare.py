"""Deterministic synthetic OCR regressions against the official baseline.
Not a substitute for real Japanese handwriting/photographed textbook validation.
"""
from pathlib import Path
import sys,json,time,io,math,random
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image, ImageFont, ImageDraw, ImageFilter, ImageEnhance
from scipy.ndimage import label
root=Path(sys.argv[1]); candidates=Path(sys.argv[2])
output=Path(sys.argv[3]);output.mkdir(parents=True,exist_ok=True)
fonts=['NotoSansCJK-Regular.ttc','NotoSansCJK-Bold.ttc','NotoSerifCJK-Regular.ttc','NotoSerifCJK-Bold.ttc']
base=Path('/usr/share/fonts/opentype/noto')
texts=['採点結果','85/100点','数学','物理','英語','重要例題52','判定：合格','得点 98 点','0/100','100/100','72.5点','減点内訳','正解と解説','解答欄','京都大学 理学部',
       '二次関数の最大値','微分積分','ベクトルと内積','確率と統計','運動方程式','力学的エネルギー保存則','条件を満たす実数x','x²+2x+1=0','F=ma','sinθ+cosθ','aₙ=2n+1','3/8 + 5/8 = 1',
       'English grammar','The quick brown fox','TOEIC 800','2026年12月25日','P.116 例題52','ABC abc 0123456789','−1.25×10³','√2 + √3','∫ x dx','（1）〜（4）','選択肢 A B C D']
if "--extended" in sys.argv:
    texts += [
      "次の方程式を解け","正の整数nについて証明せよ","定義域と値域","放物線と直線の交点","不等式を満たす範囲",
      "二次方程式の判別式","独立試行の確率","漸化式から一般項を求めよ","極限値を求めよ","部分積分法",
      "電場と電位","単振動の周期","摩擦係数と垂直抗力","力のモーメント","運動量保存則","静止摩擦力","等速円運動","斜方投射",
      "抵抗値 10Ω","電流 2.5A","質量 0.20kg","重力加速度 9.8m/s²","熱力学第一法則","波長と振動数",
      "v²=v₀²+2ax","E=mc²","T=2π√(l/g)","F=−kx","L=mr²ω","ΔU=Q−W","P=IV","R=ρl/S",
      "x³−3x+2=0","f(x)=x²−4x+3","a²+b²=c²","y=log₂x","sin²θ+cos²θ=1","lim x→0","a₁+a₂+a₃","1≤x≤5",
      "3.1415926535","2.7182818284","−0.000125","第12問（3）","解答：③","採点 68/100","得点：7.5点","配点 25点","誤答：問2",
      "The result depends on the initial conditions.","Choose the most appropriate answer.","Neither A nor B is correct.",
      "She has been studying for three years.","It is necessary to consider the evidence.","The experiment was conducted twice.",
      "Translate the following sentence into Japanese.","Explain the reason in your own words.","2026/12/25","A B C D E F G",
      "受験番号 A12345","問１・問２・問３","【重要】","（ア）（イ）（ウ）","0.025 mol/L","15.0 cm","x ≠ 0",
      "第１章 数と式","第２章 関数","第３章 微分法","第４章 積分法","第５章 力学","第６章 電磁気",
      "①②③④⑤","答案用紙","途中式を示すこと","有効数字3桁","単位を明記せよ","余弦定理","数学的帰納法",
      "r = 2.00 × 10⁻³ m","(a+b)(a−b)=a²−b²","5/12 − 3/8","3x + 2y = 12","n!/(r!(n−r)!)",
      "英文読解 問題1","記述式問題","合計 100 点","前問の結果を用いて","必要十分条件","次の図を参照",
      "京都大学 理学部 数学","試験時間 120 分","実験条件と観測値","Δx = vΔt","eᵣとeθ","角運動量 L",
      "What does the author imply?","A: however B: therefore","no more than 100 words","Which statement is true?",
    ]
if "--holdout" in sys.argv:
    texts=[
        "数列の極限を求めよ", "連立不等式を解きなさい", "対数関数の定義域",
        "余弦定理と正弦定理", "複素数平面上の点P", "漸化式 aₙ₊₁=2aₙ−3",
        "Σ k² = n(n+1)(2n+1)/6", "∫₀¹ (1−x²) dx", "x ≧ 0, y ≦ 2",
        "質点の力積と運動量", "加速度の向きを求めよ", "波の干渉と定常波",
        "電磁誘導の法則", "V = IR", "2πr / T", "λ = h / p",
        "酸化還元反応", "水溶液の濃度は0.1 mol/L", "H₂SO₄ + 2NaOH",
        "2H₂ + O₂ → 2H₂O", "電子配置と共有結合", "分子量 44.0", "pH 3.25",
        "問一 次の文章を読んで答えよ。", "傍線部の理由を述べなさい", "筆者の主張を要約せよ",
        "地形図の等高線を読み取る", "降水量 1,200 mm", "地球温暖化と海面上昇",
        "Explain why the two values differ.", "Identify the main argument.",
        "The evidence does not support this conclusion.", "No fewer than three variables are involved.",
        "Although the results vary, the pattern is consistent.", "Choose the best alternative.",
        "受験票 受験番号 001209", "合計 99.5 / 100", "得点：０点", "答案採点 未評価",
        "（イ） ③ ㋐ A-2", "解答欄（5）", "−0.000000071", "3.00 × 10⁸ m/s",
        "比較・対照・因果関係", "繰り返し・仮定・反証", "条件①〜条件④"
    ]
if "--stress" in sys.argv:
    # Frozen before evaluation: new strings, distinct render conditions and seed.
    texts=[
        "二項定理を用いて係数を求める","接線と法線の方程式","区間[0,1]上の最大値","三角形の外心と内心",
        "自然対数の底 e","積分区間を変換せよ","正規分布と標準偏差","単調増加であることを示せ",
        "P(A∩B)=P(A)P(B)","∀x∈ℝ, f(x)≥0","d(x²)/dx=2x","∫₂⁵ (3x−1) dx","log₁₀ 1000 = 3",
        "sin(π/6)=1/2","0.00000314 = 3.14×10⁻⁶","Σᵢ₌₁ⁿ i³","x²−6x+9=(x−3)²","limₙ→∞ 1/n=0",
        "角速度と向心加速度","物体の最高到達点","気体の状態方程式","剛体のつり合い","誘導起電力と磁束",
        "R₁とR₂の並列接続","I = 0.125 A","ρ = 8.96 g/cm³","E = −dV/dx","F = qvB sinθ","Δp = ∫F dt",
        "質量数と原子番号","溶解度積を計算せよ","電離度と酸解離定数","反応速度定数 k","炭酸水素ナトリウム",
        "2KClO₃ → 2KCl + 3O₂","[H⁺]=1.0×10⁻⁵ mol/L","CH₃COOH + NaOH","0.0750 L","標準生成エンタルピー",
        "要旨を80字以内で述べよ","具体例から共通点を見いだす","下線部の指示内容を説明せよ","文章の論理構造を読み取る",
        "関係代名詞と分詞構文","語順を適切に並べ替える","次の空所に入る語句","誤りがある箇所を選びなさい",
        "The assumption does not imply the conclusion.","The sample was collected under controlled conditions.",
        "In spite of the difficulty, they continued.","We cannot determine the value without more information.",
        "Distinguish the cause from its consequence.","Write a concise explanation in English.",
        "The two expressions are equivalent.","Each answer must include an appropriate unit.",
        "2026年12月25日 14時05分","得点 0.5 / 2.0","採点 99/100","問4（ウ）から問5（ア）",
        "提出済み／未採点","解説の補足事項","設問番号（12）","問1の配点は12点","資料Bを参照",
        "0・1・2・3・4・5・6・7・8・9","ABCxyzあいうえお","−0.001 / 0.010","𝑥と𝑦の関係","→ ∴ ∵ ≠ ≒",
        "第Ⅲ章 解析と証明","㋐㋑㋒㋓","㊀㊁㊂","細い線と濃淡のある文字","長い設問を複数行で読む",
        "表の数値を小数第2位まで示せ","理学部 数学・物理","二次試験と共通テスト"
    ]
if "--fresh" in sys.argv:
    # New holdout frozen before running refinement. Never used by the calibrator.
    texts=[
      "不等式の解集合を数直線上に表す","第n項と第(n+1)項の差","曲線の接点の座標を求めよ","逆関数の定義域",
      "条件付き確率の分母に注意","四面体の体積を求める","標準偏差と分散の関係","複素数zの絶対値",
      "直線と円の共有点の個数","最大公約数と最小公倍数","自然数の範囲で考える","行列の成分を計算せよ",
      "単位時間あたりの変化量","ばねの弾性エネルギー","光の屈折率と波長","荷電粒子の運動方向",
      "仕事率の単位 W","v₀=12.0 m/s","Q = mcΔT","W = F・s・cosθ","p = mv","摩擦力は運動と逆向き",
      "電離平衡の移動","硫酸銅五水和物","物質量の比を求めよ","電子を受け取る反応","分子式から構造式へ",
      "温度 298 K","水素結合と極性","反応熱 ΔH","酸性・中性・塩基性","飽和水蒸気圧",
      "叙述の根拠を明示する","表現上の特徴を説明せよ","文中の接続関係を判断せよ","二つの見解を比較する",
      "内容一致問題（2）","最も自然な語順を選ぶ","例示の役割を述べなさい","図表を含む長文読解",
      "The conclusion follows from the premises.","The magnitude of the force remains constant.",
      "At least one of the conditions is necessary.","Provide evidence to justify your answer.",
      "The discrepancy may result from measurement error.","In terms of the average rate of change.",
      "The relationship is inversely proportional.","No additional assumptions are required.",
      "財政・外交・人口統計","法令と制度の変遷","地理的条件を読み取る","表3の資料から判断する",
      "解答番号 0012","得点 8.25/10","採点理由・減点箇所","解答済・復習予定","P.252 発展問題",
      "選択肢（甲）（乙）（丙）","−＋＝±×÷","ABCDabcd0123","αβγδεζηθ","①〜⑩",
      "∂f/∂x","∫₋₁¹ t²dt","a→b⇒c","ln(1+x)","−π≤θ≤π","√(a²+b²)","x∉A","x∈A∪B"
    ]
    rr=random.Random(20261228)
    for i in range(30):
        a,b,c=[rr.randrange(1,97) for _ in range(3)]
        texts.append(f"第{i+1}問　{a}x²−{b}x+{c}=0")
        texts.append(f"計算値 {a}.{b:02d} / {c}　単位を記入")
rng=np.random.default_rng(20261228 if "--fresh" in sys.argv else (20261227 if "--stress" in sys.argv else (20261226 if "--holdout" in sys.argv else 20261225)))
def line(text,style):
    font=ImageFont.truetype(str(base/fonts[(style+1)%4] if '--fresh' in sys.argv else base/fonts[style%4]),[28,35,42][style] if '--fresh' in sys.argv else [40,32,46,36][style%4])
    bbox=font.getbbox(text)
    bg=255 if style%3!=2 else 235
    im=Image.new('RGB',(bbox[2]-bbox[0]+24,bbox[3]-bbox[1]+20),(bg,bg,bg))
    ImageDraw.Draw(im).text((12-bbox[0],10-bbox[1]),text,fill=(15,15,15) if style%3==1 else 'black',font=font)
    if style%3==1:
        im=im.rotate(1.7,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(bg,bg,bg)).filter(ImageFilter.GaussianBlur(.35))
    if style%3==2:
        arr=np.clip(np.array(im,dtype=np.int16)+rng.normal(0,3,(im.height,im.width,1)),0,255).astype(np.uint8)
        im=Image.fromarray(arr)
        mem=io.BytesIO();im.save(mem,'JPEG',quality=78);mem.seek(0);im=Image.open(mem).convert('RGB').copy()
    if "--stress" in sys.argv:
        # Additional independent low-contrast and small-angle photo-like styles.
        if style==0:im=ImageEnhance.Contrast(im).enhance(.75)
        elif style==1:im=im.rotate(-.8,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(245,245,245))
        else:im=im.filter(ImageFilter.GaussianBlur(.55))
    if "--fresh" in sys.argv:
        if style==0:im=ImageEnhance.Contrast(im).enhance(.85)
        elif style==1:im=im.rotate(-2.1,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(252,252,252))
        else:im=im.filter(ImageFilter.GaussianBlur(.42))
    return im
def rec_tensor(im):
    # Match the baseline normalization; preserve aspect ratio and pad width.
    w=min(960,max(1,round(im.width*48/im.height)))
    pad=max(320,int(math.ceil(w/32))*32)
    v=np.asarray(im.resize((w,48)),dtype=np.float32)[:,:,::-1]/127.5-1
    t=np.zeros((1,3,48,pad),np.float32);t[0,:,:,:w]=v.transpose(2,0,1)
    return t
def det_tensor(im):
    x=np.asarray(im,dtype=np.float32)[:,:,::-1]/255
    return ((x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None].copy()
def clean(s):return s if '--strict-whitespace' in sys.argv else ''.join(s.split())
def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a):
        cur=[i+1]
        for j,y in enumerate(b):cur.append(min(cur[-1]+1,prev[j+1]+1,prev[j]+(x!=y)))
        prev=cur
    return prev[-1]
def session(p):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    if not p.exists():
        p=p.with_suffix('.ort')
        opts.add_session_config_entry('session.load_model_format','ORT')
    return ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider'])
config=yaml.safe_load((root/'rec/inference.yml').read_text())
labels=['<blank>']+config['PostProcess']['character_dict']+[' ']
sample=[(text,style,rec_tensor(line(text,style))) for text in texts for style in (0,1,2)]
pages=[]
for i in range(24 if "--extended" in sys.argv else 9):
    im=Image.new('RGB',(640,320),'white')
    for j in range(4):
        v=line(texts[(i*4+j)%len(texts)],i%3)
        im.paste(v,(12+j*13,12+j*73))
    pages.append(det_tensor(im))
def evaluate(where):
    r=session(where/'rec/inference.onnx');d=session(where/'det/inference.onnx')
    assert len(labels)==r.get_outputs()[0].shape[-1]
    preds=[];start=time.perf_counter()
    for text,style,tensor in sample:
        v=r.run(None,{'x':tensor})[0][0].argmax(axis=-1)
        pred=''.join(labels[int(x)] for i,x in enumerate(v) if int(x)!=0 and (i==0 or x!=v[i-1]))
        preds.append(clean(pred))
    rec_seconds=round(time.perf_counter()-start,3)
    maps=[];start=time.perf_counter()
    for t in pages:
        v=d.run(None,{'x':t})[0][0,0]
        assert np.isfinite(v).all()
        maps.append(v)
    return preds,maps,rec_seconds,round(time.perf_counter()-start,3)
def compare(p,m,basep,basem,rec_t,det_t):
    gt=[clean(x[0]) for x in sample]
    errors=sum(edit(x,y) for x,y in zip(gt,p)); chars=sum(map(len,gt))
    exact=sum(x==y for x,y in zip(gt,p))
    regressions=[dict(text=sample[i][0],style=sample[i][1],baseline=b,candidate=c,ground_truth=g) for i,(g,b,c) in enumerate(zip(gt,basep,p)) if edit(g,c)>edit(g,b)]
    same=sum(x==y for x,y in zip(p,basep))
    iou=[];comp=[];mae=[]
    for x,y in zip(m,basem):
        xx=x>.3;yy=y>.3; union=int((xx|yy).sum())
        iou.append(float((xx&yy).sum()/union) if union else 1.0)
        comp.append([int(label(xx)[1]),int(label(yy)[1])])
        mae.append(float(np.abs(x-y).mean()))
    return dict(samples=len(sample),exact=exact,cer=errors/chars,characters=chars,errors=errors,baseline_same=same,regressions_count=len(regressions),regressions=regressions,det_mask_iou_mean=sum(iou)/len(iou),det_mask_iou_min=min(iou),det_component_counts=comp,det_mean_absolute_error=sum(mae)/len(mae),recognition_seconds=rec_t,detection_seconds=det_t)
if __name__=="__main__":
    bp,bm,rt,dt=evaluate(root)
    results={'original':compare(bp,bm,bp,bm,rt,dt)}
    print('original', {k:v for k,v in results['original'].items() if k not in ('regressions','det_component_counts')},flush=True)
    for p in sorted(candidates.iterdir()):
        if not p.is_dir():continue
        try:
            preds,maps,rt,dt=evaluate(p);results[p.name]=compare(preds,maps,bp,bm,rt,dt)
            print(p.name,{k:v for k,v in results[p.name].items() if k not in ('regressions','det_component_counts')},flush=True)
        except Exception as e:
            results[p.name]={'error':str(e)};print(p.name,'ERROR',str(e)[:250],flush=True)
        (output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
