"""Auditable precision gate. Exact Unicode codepoints, no space removal or normalization.
No claim of statistical independence of glyphs on a page. Aggregate CER
is descriptive; the illustrative exact-binomial upper bound assumes IID.
Separate held-out real page/source evidence is required for release.
"""
import argparse,collections,json,math
from pathlib import Path

def edits(ref,pred):
    # Levenshtein, including whitespace, case, and mathematical symbols.
    row=list(range(len(pred)+1))
    for i,a in enumerate(ref,1):
        next_row=[i]
        for j,b in enumerate(pred,1):
            next_row.append(min(row[j]+1,next_row[j-1]+1,row[j-1]+(a!=b)))
        row=next_row
    return row[-1]

def binomial_upper(k,n,alpha=.05):
    """One-sided Clopper-Pearson upper bound for k/n under IID Bernoulli.
    CER can have insertions so a bound is not defined for k>n.
    """
    if not (0<=k<=n and n>0 and 0<alpha<1):return None
    if k==n:return 1.
    if k==0:return -math.expm1(math.log(alpha)/n)
    # log binomial CDF in the lower tail; stable via log recurrence.
    def cdf(p):
        lp=n*math.log1p(-p);ls=lp;odds=math.log(p)-math.log1p(-p)
        for i in range(1,k+1):
            lp+=math.log(n-i+1)-math.log(i)+odds
            mx=max(ls,lp);ls=mx+math.log1p(math.exp(min(ls,lp)-mx))
        return ls
    lo=k/n;hi=1.
    for _ in range(56):
        mid=(lo+hi)/2
        if cdf(mid)>math.log(alpha):lo=mid
        else:hi=mid
    return hi

def evaluate(rows,key,teacher=None):
    groups=collections.defaultdict(lambda:dict(lines=0,characters=0,errors=0,exact_lines=0,regressions=0))
    seen=set()
    for r in rows:
        actual=r['truth'];pred=r[key]
        if not isinstance(actual,str) or not isinstance(pred,str) or not actual:raise ValueError('invalid or empty truth/prediction')
        if actual in seen:raise ValueError('duplicate truth in evaluation')
        seen.add(actual)
        e=edits(actual,pred);reg=teacher is not None and e>edits(actual,r[teacher])
        for group in ('all',r['group']):
            d=groups[group];d['lines']+=1;d['characters']+=len(actual);d['errors']+=e;d['exact_lines']+=e==0;d['regressions']+=reg
    for d in groups.values():
        n=d['characters'];k=d['errors'];d.update(cer=k/n,character_accuracy=1-k/n,exact_line_rate=d['exact_lines']/d['lines'],target_99_99_observed=(k*10000<=n))
        # For edit counts an insertion may make the Bernoulli model wrong.
        # Bound is reported only as an explicitly IID hypothetical planning aid.
        d['iid_hypothetical_upper_if_bernoulli']=binomial_upper(k,n)
    return dict(groups)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);p.add_argument('--candidate',default='natural_beam8');p.add_argument('--teacher',default='teacher_natural');a=p.parse_args()
    src=json.loads(a.input.read_text());rows=src['cases'];t=evaluate(rows,a.teacher);s=evaluate(rows,a.candidate,a.teacher)
    required=math.ceil(math.log(.05)/math.log1p(-.0001))
    report={'scope':'strict exact Unicode codepoint CER with whitespace; previous synthetic holdout only; no real-world or release claim','target_cer':.0001,'zero_error_iid_minimum_n_95pct':required,'teacher':t,'student':s,'release_gates':{'strict_observed_99_99':s['all']['target_99_99_observed'],'at_least_teacher_every_row':s['all']['regressions']==0,'real_heldout_documents_verified':False,'actual_signed_apk_2MB_verified':False,'formal_release':False}}
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('min zero errors, IID planning only:',required,'student',s['all'],'teacher',t['all'])
if __name__=='__main__':main()
