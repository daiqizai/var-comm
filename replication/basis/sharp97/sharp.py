"""Distribution-free loss at the first possible alphabet. Exact arithmetic only for all tests."""
from pathlib import Path
import csv,random,itertools,math
from collections import defaultdict
from fractions import Fraction as F
from frontier import frontier,optimum,brute,reference
from cap import full
R=Path(__file__).resolve().parent
def save(name,records):
    (R/'tables').mkdir(exist_ok=True)
    with (R/'tables'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def le0(a,b,n):
    """Sign of a+b*sqrt(n) using only integer comparisons, also valid for square n."""
    if a<=0 and b<=0:return True
    if a>0 and b>=0:return False
    if a<=0:return n*b*b<=a*a
    return a*a<=n*b*b

def certificate(k):
    # Variables in units of a light symbol. L=k+2 is the total number of classes.
    n=2*k+2;L=k+2 ;count=0;ties=0
    for heavy in (0,1):
        for s in range(heavy,n+1+heavy):
            for b in range(L+1):
                if (s>0 and b>k) or (s<n+1 and not b) or (s==n+1 and b):continue
                t=L-b
                lower=max(0,2*t-s-heavy)
                # V = s-heavy + heavy*sqrt(n)
                # Check V-(1+sqrt(n))*lower <= (2+sqrt(n))*(s-t).
                x=s-heavy-lower-2*(s-t);y=heavy-lower-(s-t)
                assert le0(x,y,n),(k,s,b,heavy,x,y)
                ties+=le0(-x,-y,n);count+=1
    # An ordinary uniform row with d extras has contribution <= (1+1/sqrt(n))*d.
    assert le0(-n,1-n,n)
    return dict(K=k,n=n,patterns=count,tight_relaxed=ties,errors=0)

def check_groups(k):
    # Independently enumerate per-action declaration counts and erasure slots, with
    # exact integer pair representation for A+B*sqrt(n). No loss lower bound is used.
    n=2*k+2;states={(0,0,0,0,0)}
    for j in range(k+2):
        groupsize=1 if j==0 else 2;nx=set()
        for s,b,h,lightlost,heavylost in states:
            for z in range(groupsize+1):
                for bit in range(1+int(z<groupsize)):
                    missed=(groupsize-z)*(1-bit)
                    nx.add((s+z,b+bit,h+(z if j==0 else 0),
                        lightlost+(missed if j else 0),heavylost+(missed if not j else 0)))
        states=nx
    count=0;tight=0
    for s,b,h,i,j in states:
        if (s and b>k) or (s<n+1 and b==0):continue
        delta=s+b-(k+2)
        # V=s-h+h*a, E=i+j*a.
        x=s-h-i-j*n-2*delta;y=h-i-j-delta
        assert le0(x,y,n)
        count+=1;tight+=le0(-x,-y,n)
    return dict(K=k,summaries=count,tight=tight,errors=0)

def local():
    # All five weights 0..7, first one on the unique declaration. The two
    # other pairs are (1,2) and (3,4). Additional losses are worst-case charges.
    totals=[];checked=0;tight=0;det_tight=0
    for h in range(8):
        n=0;a=0;b=0
        for v in itertools.product(range(8),repeat=4):
            total=h+sum(v)
            if not total:continue
            j=v.index(min(v));e=v[j];partner=v[j^1]
            mixed=F(h*e,(h+partner)*total) if h+partner else F(0)
            single=F(min(h,e),total)
            assert mixed<=F(1,9) and single<=F(1,5)
            a+=int(mixed==F(1,9));b+=int(single==F(1,5));n+=1
        totals.append(dict(declaration=h,cases=n,mixed_tight=a,det_tight=b,errors=0));checked+=n;tight+=a;det_tight+=b
    return totals

def gap_all(x,y):
    assert x[-1][0]==y[-1][0]
    z={0}|{u for u,v in x+y}
    return max((optimum(x,t)-optimum(y,t),t) for t in z)
def random_tables():
    rng=random.Random(9701);out=[]
    for t in range(320):
        m=1+t%4
        rows=[[(rng.randrange(0,11),rng.randrange(4)) for z in range(5)] for _ in range(m)]
        masses=sorted((sum(a for a,d in r) for r in rows),reverse=True);N=sum(masses)
        x,y=[frontier(rows,j) for j in [False,True]]
        if t<36:
            brute_rows=[brute(r)[0] for r in rows]
            assert x==reference([c[0] for c in brute_rows]) and y==reference([c[1] for c in brute_rows])
        dif=0;ratio=F(0);largest=F(0)
        for b in x:
            delta,u=gap_all(x[b],y[b]);h=min(m,(b-m)//2)
            assert 0<=9*delta<=sum(masses[:h]),(t,m,b,delta)
            if delta>0:dif+=1;ratio=max(ratio,9*delta/sum(masses[:h]))
            largest=max(largest,delta/N)
        out.append(dict(test=t,rows=m,budgets=len(x),different=dif,max_gap=str(largest),max_bound_ratio=str(ratio),errors=0))
    return out
def witness(k,h,m,w):
    n=2*k+2;q=n+1;A=math.isqrt(n)
    assert A*A==n and 1<=h<=m and (w==1 or h==1)
    # Weighted X marginal with the first h rows of weight w. Other rows weight one.
    active=[(q*A*w,0)]+[(q*w,1+i//2) for i in range(n)]
    ordinary=[(n+A,0)]*q
    rows=[active]*h+[ordinary]*(m-h)
    budget=m+(k+1)*h
    x=full(rows,q,budget);y=full(rows,k,budget)
    total=sum(mass for r in rows for mass,d in r)
    f=F(w*h,w*h+m-h);quota=total*f/(1+A)
    assert optimum(x,quota)==total
    assert 1-optimum(y,quota)/total==f/(1+A)**2
    best,_=gap_all(x,y)
    assert best/total==f/(1+A)**2
    return dict(K=k,q=q,m=m,h=h,active_weight=w,outputs=budget,quota=str(quota/total),joint='1',
        restricted=str(optimum(y,quota)/total),gap=str(best/total),gap_ratio=float(best/total),errors=0)
def deterministic():
    # Enumerate all declarations and erasure partitions independently, with
    # no shared randomization, on the uniform five-value witness.
    r=[[(1,0)]*5,[(1,a) for a in (0,1,1,2,2)]]
    options=[brute(a)[0] for a in r];allrows=[]
    for j in [0,1]:
        pairs={(x+u,y+v) for c,w in options[0][j].items() for e,z in options[1][j].items() if c+e<=4
               for x,y in w for u,v in z}
        score=max(a for u,a in pairs if u>=1)
        assert score==10-j
        allrows.append(dict(code=['joint','restricted'][j],q=5,m=2,quota='1/10',best=str(F(score,10)),errors=0))
    return allrows
def main():
    a=[certificate(k) for k in range(1,41)]
    b=[check_groups(k) for k in range(1,7)]
    c=local();d=random_tables()
    e=[witness(k,h,m,1) for k in [1,7] for m in [1,2,3,4] for h in range(1,m+1)]
    e+=[witness(k,1,m,w) for k in (1,7) for m in [2,3] for w in [2,4,9]]
    f=deterministic()
    for key,items in zip(['certificate','groups','local','random','witness','deterministic'],[a,b,c,d,e,f]):save(key,items)
    print('price patterns, group states, five-tuples, random budgets, sharp checks')
    print(sum(r['patterns'] for r in a),sum(r['summaries'] for r in b),sum(r['cases'] for r in c),
          sum(r['budgets'] for r in d),len(e))
    print(e[1],f)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions on')
    main()
