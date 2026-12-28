"""An erasure-action cap K. Keep unpruned per-row states to check the analytic lines."""
from pathlib import Path
import sys,random,csv,itertools
from collections import defaultdict
from fractions import Fraction as F
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'free94'))
from frontier import hull,optimum,frontier
def row(r,limit,budget):
    groups=defaultdict(list)
    for count,d in r:groups[d].append(count)
    s={(0,0,0):0}
    for cell in groups.values():
        nx={};total=sum(cell)
        for n,j in enumerate(itertools.accumulate(sorted(cell,reverse=True),initial=0)):
            for (k,b,u),a in s.items():
                for t in range(1+int(n<len(cell))):
                    if n+k+b+t>budget:continue
                    if n+k and b+t>limit:continue
                    key=(k+n,b+t,u+j)
                    nx[key]=max(nx.get(key,0),a+(total if t else j))
        s=nx
    by=defaultdict(list)
    for (k,b,u),a in s.items():
        if b or k==len(r):by[k+b].append((u,a))
    return by
def full(rows,limit,budget):
    d={(0,0):0}
    for i,r in enumerate(rows):
        nx={};ops=row(r,limit,budget-len(rows)+1)
        for (b,u),a in d.items():
            for c,v in ops.items():
                if b+c+len(rows)-1-i>budget:continue
                for z,w in v:
                    key=(b+c,u+z);nx[key]=max(nx.get(key,0),a+w)
        d=nx
    return hull((u,a) for (c,u),a in d.items())
def check(K,q):
    m=K+1
    C=[(2*(q-1),0)]*q
    H=[(q*(q-1) if i==0 else q, (i+1)//2 if i<=2*K else 0) for i in range(q)]
    rows=[C]*K+[H];N=sum(p for r in rows for p,y in r)
    x=full(rows,q,2*m);y=full(rows,K,2*m)
    z=F(q,N);end=q*z;mid=F(1,2*m)
    pts=sorted({F(0),2*z,mid,end}|{F(a,N) for a,b in x+y if F(a,N)<=end})
    assert x[-1][0]==y[-1][0]
    for u,a in x:assert F(a,N)<=1-max(0,F(u,N)-mid)
    for u,a in y:assert F(a,N)<=1-max(0,F(u,N)-2*z)/(q-2)
    extra=[(a+b)/2 for a,b in zip(pts,pts[1:])]
    for u in pts+extra:
        assert optimum(x,u*N)/N==1-max(0,u-mid)
        assert optimum(y,u*N)/N==1-max(0,u-2*z)/(q-2)
    gap=(mid-2*z)/(q-2);assert gap>0
    return dict(K=K,m=m,q=q,outputs=2*m,restricted=str(2*z),joint=str(mid),meet=str(end),gap=str(gap),
                gap_float=float(gap),vertices_joint=len(x),vertices_cap=len(y),tested=len(pts+extra),errors=0)
def save(k,rs):
    t=P/'tables';t.mkdir(exist_ok=True)
    with (t/(k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
    test=[check(k,q) for k in range(1,7) for q in range(2*k+3,2*k+8)]
    print('Families',len(test),'tests',sum(r['tested'] for r in test),flush=True)
    save('families',test)
    rng=random.Random(9612);checks=[]
    for j in range(300):
        k=rng.randrange(1,7);m=rng.randrange(1,5)
        q=rng.randrange(1,2*k+3) if j%2==0 else rng.randrange(2*k+3,2*k+7)
        b=(rng.randrange(m,min(3*m,m*q)+1) if j%2==0 else rng.randrange(m,m+k+1))
        rows=[[(rng.randrange(0,11),rng.randrange(k+3)) for _ in range(q)] for _ in range(m)]
        x=full(rows,q,b);y=full(rows,k,b)
        assert x==y and (q<=2*k+2 or b<=m+k)
        if j<20:
            assert x==frontier(rows,False)[min(b,m*q)]
        checks.append(dict(example=j,K=k,m=m,q=q,words=b,vertices=len(x),errors=0))
    save('boundary',checks);print('Boundary cases',len(checks),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('Keep assertions on')
    main()
