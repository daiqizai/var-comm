"""Exact constructions and implementation checks. Does not import any v1/v2 evaluator."""
from fractions import Fraction as F
from decimal import Decimal as D,localcontext
from oracle import canon,combine,best
from exact import calc,vs_p,upperline,describe
from pathlib import Path
from itertools import product
import random,sys,csv,math
def save(name,data):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def example(m,q,h,p,u,variant):
    d=(q-1)//2
    T=math.lcm(p.denominator*2*d,2*d+1)*2
    z=int(T*p);w=(T-z)//(2*d)
    assert w*2*d+z==T and z==T*p
    active=[(z,0)]+[(w,1)]*d+[(w,2)]*d
    ordinary=[(T//(2*d+1),0)]*(2*d+1)
    fixed=[(T,0)]+[(0,0)]*(2*d)
    if not q%2:
        for row in (active,ordinary,fixed):
            t,k=row.pop();row.extend([(t//2,k),(t-t//2,k)])
    law=tuple(map(canon,[active]*h+[ordinary]*h+[fixed]*(m-2*h)))
    assert all(len(r)==q and sum(x for x,y in r)==T for r in law)
    J=combine(law,q,m);S=combine(law,1,m)
    assert best(J,u*m*T)==m*T
    gap=1-best(S,u*m*T)/(m*T)
    ans=calc(m,q,u)
    obj=F(h,m)*(d-1)*p*(1-p)/(1+(2*d-1)*p)
    if variant=='initial':obj=u*(d-1)/2
    assert obj<=gap<=ans['upper'],(m,q,u,h,obj,gap,ans)
    if ans['status']=='exact':
        assert gap==ans['upper'],(m,q,h,p,u,gap,ans)
    return dict(q=q,m=m,h=h,p=str(p),u=str(u),kind=variant,loss=str(gap),equals_formula=int(gap==obj),
                solved=int(ans['status']=='exact'),joint_vertices=len(J),switch_vertices=len(S))
def small():
    data=[]
    for q in range(5,15):
        d=(q-1)//2
        for m in (2,4,6,10,12):
            for p in [F(j,120) for j in range(14,53,3)]+[F(1,5),F(1,6),F(1,7),F(1,3)]:
                if vs_p(p,d,2)>=0 and vs_p(p,d)<=0:
                    data.append(example(m,q,m//2,p,p/2,'center'))
                elif m==2 and q%2 and vs_p(p,d)<=0 and calc(2,q,p/2)['reason'].endswith('central formula'):
                    data.append(example(m,q,1,p,p/2,'extension'))
    for q,p in ((5,F(1,5)),(7,F(1,7))):
        for i in range(1,24):
            data.append(example(2,q,1,p,p*i/48,'initial'))
    for q in (9,10):
        for m in range(2,15):
            for h in range(1,m//2+1):
                u=1-F(5*h,3*m)
                if q%2 or (1-u)*m>=8:data.append(example(m,q,h,F(1,3),u,'contact'))
    # Dedupe any quotas occurring twice in the loop.
    data=list({tuple(i.values()):i for i in data}.values())
    save('attain',data)
    print('constructed',len(data),sum(x['solved'] for x in data),'provably exact',flush=True)
def brute_large():
    # Recompute the scaled reward directly as a rational function of h and S.
    # All adjacent integers in a 17-integer neighborhood and both feasible extremes.
    records=[];rng=random.Random(41113)
    for q in [5,6,7,8,9,10,11,12,13,16,32,64,255,256,511,512,513,65536,65537,2**32]:
        d=(q-1)//2
        for m in [2**40,2**48+1,2**48,2**57-1]:
            for u in [F(1,4),F(1,2),F(7,8),F(999,1000),F(1,3),F(rng.randrange(251,900),1000)]:
                S=m*(1-u);ans=calc(m,q,u)
                assert ans['status']=='exact',(m,q,u,ans)
                with localcontext() as ctx:
                    ctx.prec=90
                    a=D(d).sqrt()
                    H=(D(S.numerator)/S.denominator)*(1+a)/(1+2*a)
                    # Include exact rational contacts separately.
                    ht=int(H+D('1e-60'))
                start=int(S/2)+1;end=min(int(S),m//2)
                candidates=sorted({start,end} | {h for h in range(ht-8,ht+9) if start<=h<=end})
                def objective(h):
                    return (d-1)*(2*h-S)*(S-h)/(m*(h+(2*d-1)*(2*h-S)))
                trials={i:objective(i) for i in candidates}
                win=max(trials,key=trials.get)
                assert trials[win]==ans['lower']==ans['upper'],(m,q,u,ans,trials)
                assert win in (ht,ht+1)
                al,au=upperline(d,u)
                assert al>=trials[win]
                if ans['reason'].startswith('Theorem 11'):
                    assert ans['h']==win
                    assert au-trials[win]<=F(50*(1+math.isqrt(d)+1),m*S)/4
                elif ans['reason'].startswith('Theorem 19'):
                    assert ans['h']==win
                    assert au-trials[win]<=F(41*(2+math.isqrt(d)),40)/(m*S)
                records.append(dict(m=m,q=q,u=str(u),h=win,comparisons=len(candidates),result=str(trials[win])))
    print('large',len(records),sum(i['comparisons'] for i in records),'comparisons',flush=True)
    save('large',records)
def main():
    small();brute_large()
    v=calc(2,11,F(1,12));assert v['lower']==v['upper']==F(1,9)
    v=calc(2**48,65536,F(1,4))
    assert v['lower']==v['upper']==F(41784006294175732326872940555,224087664514510516459076059136)
    (out/'record_16bit.json').write_text(describe(v)+'\n')
    for args in [(1,100,'1/8'),(7,8,'1'),(3,7,'0'),(100,4,'1/4')]:
        assert calc(*args)['upper']==0
    assert calc(2,6,F(1,6))['status']=='exact_algebraic'
    assert calc(2,12,F(1,100))['status']=='exact_algebraic'
    assert calc(2,15,F(1,100))['status']=='bounds'
    # Immediately below and above a sufficient size cutoff. Use non-contact rational quotas.
    for d in [2,3,4,5,9,16,32767]:
        T=2**(28 if d==2 else 16)
        s=T+math.isqrt(d*T*T)
        for j in (-1,1):
            m=2*(s+j)+1;u=1-F(s+j,m)
            r=calc(m,2*d+1,u)
            if r['reason'].endswith('contact'):continue
            assert (r['status']=='exact')==(j>0 or d>=7),r
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    main()
