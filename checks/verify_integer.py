"""Reproduce the smaller size certificate and the medium-size witness."""
import csv
from fractions import Fraction as F
from math import isqrt, lcm
from pathlib import Path
import sys

import sympy as sp

from exact import calc, integer_certificate, neighbors, quadratic, vs_p
from oracle import choices


def save(name, rows):
    with (dest / (name+'.csv')).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def algebra():
    k, x, t = sp.symbols('k x t', positive=True)
    d = (k-1)**2
    rate = (d-1)*x*(1-x)/((1+(2*d-1)*x)*(2-x))
    den = (1+(2*d-1)*x)*(2-x)
    assert sp.cancel(rate.diff(x)*den**2 - 2*(d-1)*(1-2*x-(d-1)*x*x)) == 0
    # Strict concavity follows by differentiating these two negative fractions.
    a = 2*d-1
    partial = (d-1)/a - 2*(d-1)/((2*a+1)*(2-x)) - (a+1)*(d-1)/(a*(2*a+1)*(1+a*x))
    assert sp.cancel(rate-partial) == 0
    peak=(d-1)/(2*k-1)**2
    Q=(1+(2*k-4+1/k)*t)*(2-t/k)
    assert sp.cancel((1-rate.subs(x,t/k)/peak)*Q-2*(t-1)**2)==0
    root=2*rate/(x*(d-1-(2*d-1)*rate))
    assert sp.cancel(rate.subs(x,root)-rate)==0
    # Bounds on Q/k over the outer strip. The lower product increases in k.
    floor = F(364,100)
    zlo = F(94,100)
    zhi = F(106,100)
    assert (1/floor+(2-4/floor+1/floor**2)*zlo)*(2-zhi/floor)>2
    assert 4*zhi < F(43,10)
    assert 2*F(5,100)**2/F(43,10) > F(41,10)/64**2
    assert F(5,2)*F(201,100)*F(128,1000) < F(999,1000)
    # Conditions for the sole unmatched two-word violation, binary constants avoided.
    assert F(29,100)/(15*F(71,100)+1)*F(17,7)<F(1,15)
    assert F(5,2)*F(3,10)-F(9,20)>F(1,6)
    assert F(5,2)*F(1,3)-F(2,3)==F(1,6)
    assert F(187,287) - F(87,100)*F(7,10) < F(3,20)*F(42,100)


def medium():
    # 43 active rows, 43 constant rows and 14 point masses.
    # Enumerate all declaration subsets up to q=16, including complete rows.
    records=[]
    for q in (15,16):
        p=F(11,43)
        d=7
        lam=F(32,31)
        unit=2*lcm(43*14,15)
        light=int(unit*(1-p)/14)
        special=[(int(unit*p),0)]+[(light,1)]*7+[(light,2)]*7
        plain=[(unit//15,0)]*15
        fixed=[(unit,0)]+[(0,0)]*14
        dp={0:F(0)}
        for kind,row,count in [('active',special,43),('ordinary',plain,43),('fixed',fixed,14)]:
            if q==16:
                w,j=row.pop()
                row.extend([(w//2,j),(w//2,j)])
            values={}
            for e,deliv,agree in choices(tuple(row),1,q-1):
                score=lam*deliv+agree-unit
                values[e]=max(values.get(e,score),score)
            assert set(values)==set(range(q))
            for _ in range(count):
                nxt={}
                for j,score in dp.items():
                    for e,gain in values.items():
                        if j+e<=100:
                            nxt[j+e]=max(nxt.get(j+e,score+gain),score+gain)
                dp=nxt
        support=max(dp.values())/unit
        # Independent switch primal mixture. Erase the active heavy letter
        # or declare it with one unsplit light letter. All point masses remain.
        theta=p/(p+F(light,unit))
        assert 14+43*p==25==14+43*theta*(p+F(light,unit))
        primal=43*theta*(d-1)*F(light,unit)
        assert primal==25*lam-support==F(352,31)
        sol=calc(100,q,F(1,4))
        cert=sol['certificate']
        assert sol['h']==43 and sol['lower']==sol['upper']==primal/100
        assert cert['price_parameter']==[F(11,43),F(32,109)]
        assert cert['deficit_bound']<F(91,1000)
        assert cert['derivative_charge']<F(116,1000)
        other = next(c for c in sol['candidate_sources'] if c['h']==44)
        assert other['value']==F(403,3550)<primal/100
        assert len(dp)==101
        records.append(dict(m=100,q=q,u='1/4',h=43,other_h=44,
            subsets=3*(1<<q),hard_budgets=len(dp),max_switch_score=support,
            mixing_weight=theta,primal=primal/100,dual=(25*lam-support)/100,
            alternative=other['value'],strict=int(primal/100>other['value'])))
    save('medium_integer',records)
    print('Medium-size primal and hard-budget dual match',records[1]['primal'],flush=True)


def sweeps():
    rows=[]
    for d in (7,8,9,10,15,16,24,31,32,127,128,1024,32767,2**32):
        start=64+isqrt(4096*d)
        if quadratic(start-64,-64,d)<0:
            start+=1
        for shift in (0,1,4,13,25,127):
            S=F(start+shift)
            # Check both parities at the smallest m allowed by the high-quota condition.
            lo,hi=int(S),int(2*S)+1
            while lo+1<hi:
                j=(hi+lo)//2
                if vs_p(2*(1-S/j),d)>=0:
                    hi=j
                else:
                    lo=j
            for m in (hi,hi+1,2*int(S),2*int(S)+1):
                u=1-S/m
                hs=neighbors(S,d,m)
                candidates=[]
                for h in hs:
                    p=2-S/h
                    if p<=0 or p>=1 or vs_p(p,d,2)<0:
                        continue
                    # Derive the reward directly in conditional units.
                    value=(d-1)*(2*h-S)*(S-h)/(h+(2*d-1)*(2*h-S))
                    candidates.append((value,h))
                target,win=max(candidates)
                cert=integer_certificate(d,S,2-S/win)
                assert cert is not None,(d,m,S,hs)
                # Independent rational comparisons in a neighborhood and at both extremes.
                test={int(S/2)+1,min(int(S)-1,m//2)}
                test.update(j for j in range(win-15,win+16) if S/2<j<S and 2*j<=m)
                for h in test:
                    value=(d-1)*(2*h-S)*(S-h)/(h+(2*d-1)*(2*h-S))
                    assert value<=target
                for q in (2*d+1,2*d+2):
                    ans=calc(m,q,u)
                    assert ans['status']=='exact' and m*ans['lower']==target
                rows.append(dict(d=d,m=m,S=S,h=win,value=target/m,comparisons=len(test),
                                 checked_both_alphabets=1,passed_local=1))
    save('integer_threshold',rows)
    print('New threshold and local test',len(rows),'parameter sets checked at both parities',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=True,parents=True)
    algebra()
    medium()
    sweeps()
