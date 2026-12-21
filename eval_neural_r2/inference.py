"""Paired inference for balanced clip x seed blocks."""
from bisect import bisect_right,bisect_left
import numpy as np
from scipy.stats import norm
from plan import *

def signs(v):
    # Convert binary64 contrasts to common-denominator integers. Include ties exactly.
    fr=[float(x).as_integer_ratio() for x in v]
    scale=max(b for a,b in fr)
    ints=[a*(scale//b) for a,b in fr]
    total=abs(sum(ints))
    def sums(x):
        out=[0]
        for a in x:out=[b+a for b in out]+[b-a for b in out]
        return sorted(out)
    mid=len(ints)//2
    a,b=sums(ints[:mid]),sums(ints[mid:])
    count=sum(bisect_right(b,-total-x)+len(b)-bisect_left(b,total-x) for x in a) if total else 2**len(v)
    return count,2**len(v)

def mixed(y):
    # Exact REML for contrast = mean + clip + seed + residual, balanced crossed design.
    n,k=y.shape
    center=y.mean()
    c,s=y.mean(1,keepdims=True)-center,y.mean(0,keepdims=True)-center
    ss=np.array([((y-center-c-s)**2).sum(),k*(c*c).sum(),n*(s*s).sum()])
    df=np.array([(n-1)*(k-1),n-1,k-1])
    # Isotonic pooling of eigenspace variances subject to residual <= both others.
    pooled=[0]
    for i in np.argsort(ss/df):
        if i and ss[i]/df[i]<ss[pooled].sum()/df[pooled].sum():pooled.append(i)
    e,vc,vs=ss/df
    e=ss[pooled].sum()/df[pooled].sum()
    vc=max(0.,vc-e)/k
    vs=max(0.,vs-e)/n
    se=np.sqrt(e/(n*k)+vc/n+vs/k)
    return dict(estimate=center,clip_variance=vc,seed_variance=vs,residual_variance=e,se=se,
                wald95=[center-q*se for q in (norm.ppf(.975),norm.ppf(.025))])
def infer(y,rng,draws=20000):
    n,k=y.shape
    samples=[]
    for _ in range(draws//500):
        ii=rng.integers(n,size=(500,n,1))
        jj=rng.integers(k,size=(500,n,k))
        samples.extend(y[ii,jj].mean((1,2)))
    num,den=signs(y.mean(1))
    return dict(delta=y.mean(),n_clips=n,seeds=k,bootstrap95=np.quantile(samples,[.025,.975]).tolist(),
                exact_count=num,assignments=den,p=num/den,mixed=mixed(y) if k>1 else None,clip_means=y.mean(1).tolist())
def holm(rows):
    ordered=sorted(rows,key=lambda q:q['p'])
    prev=0.
    for i,q in enumerate(ordered):
        prev=min(1.,max(prev,(len(rows)-i)*q['p']))
        q.update(holm_p=prev,reject_05=bool(prev<=.05))
def stats(metrics,match):
    rng=np.random.default_rng(20261216)
    families={}
    for s,scope,regs in [(X,'all',FADE),(V,'all',[T,B]),(V,'p_only',[T,B]),(H,'all',[T,B])]:
        family={}
        for metric in ['hold_pct','p10_psnr','psnr']:
            cells={}
            for r in regs:
                def value(n,i,a):
                    peak=match[s+'/'+r] if a==M else 8192 if s==H else 1024
                    return metrics[Job(s,n,a,r,peak,i)][scope][metric]
                y=np.array([[value(n,i,S)-value(n,i,M) for i in range(3)] for n in ds.names(s)])
                cells[r]=infer(y,rng)
            holm(list(cells.values()))
            family[metric]=cells
        families[s+'/'+scope]=dict(m=len(regs),names=ds.names(s),endpoints=family)
    return dict(contrast='S2_PLH minus A3_Matched. Hold in percentage points, PSNR in dB.',
        bootstrap='20000 paired percentile draws. Resample clips, then seed pairs within each sampled clip. PCG64 seed 20261216.',
        test='Two-sided exact sign flips of clip-average paired differences, ties included. Holm per endpoint and family.',
        mixed='Balanced crossed random intercepts on paired differences by clip and seed. Constrained REML with normal Wald intervals.',
        families=families)
if __name__=='__main__':
    import itertools
    for v in [[1]*30,[0]*12,[1,2,1,2,5,-1],[-1,1,1,-1]]:
        a,b=signs(v)
        if len(v)<15:assert a==sum(abs(sum(x*y for x,y in zip(v,p)))>=abs(sum(v)) for p in itertools.product((-1,1),repeat=len(v)))
        else:assert a==2
    print(infer(np.ones((12,3)),np.random.default_rng(1)))
