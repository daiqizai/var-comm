"""Finite alphabet, minimum record probability, with independent shared randomness.
Points are unnormalized pairs (delivered mass, correct action mass). All hulls
use integer comparisons. No LP tolerances are involved.
"""
import csv,itertools,random
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
HERE=Path(__file__).resolve().parent

def hull(points):
    # Remove weak dominance first (larger is better in both coordinates).
    prev=None;out=[]
    for u,a in sorted(set(points),reverse=True):
        if prev is not None and a<=prev:continue
        prev=a
        while len(out)>=2:
            x,y=out[-2];v,w=out[-1]
            if (v-x)*(a-w)>(w-y)*(u-v):break
            out.pop()
        out.append((u,a))
    return out[::-1]

def group_row(row,switch):
    cells=defaultdict(list)
    for p,d in row:cells[d].append(p)
    states={(0,0):[(0,0)]}
    for weights in cells.values():
        w=sorted(weights,reverse=True);mass=sum(w)
        options=[]
        for k,amount in enumerate(itertools.accumulate(w,initial=0)):
            options.append((k,0,amount,amount))
            if k<len(w):options.append((k,1,amount,mass))
        nx=defaultdict(list)
        for (total,words),s in states.items():
            for k,bit,u,a in options:
                c=(total+k,words+bit)
                if switch and c[0]>0 and c[1]>1:continue
                nx[c].extend((x+u,y+a) for x,y in s)
        states={c:hull(pts) for c,pts in nx.items()}
    by=defaultdict(list)
    for (k,r),pts in states.items():
        if k==len(row) or r:by[k+r].extend(pts)
    return {cost:hull(pts) for cost,pts in by.items()}

def combine(by_row):
    states={0:[(0,0)]}
    for row in by_row:
        nx=defaultdict(list)
        for c,l in states.items():
            for e,r in row.items():
                nx[c+e].extend((x+u,y+a) for x,y in l for u,a in r)
        states={c:hull(pts) for c,pts in nx.items()}
    return {k:hull(x for c,r in states.items() if c<=k for x in r)
            for k in range(len(by_row),sum(max(d.keys()) for d in by_row)+1)}

def optimum(curve,u):
    if not curve or u>curve[-1][0]:return None
    if u<=curve[0][0]:return F(curve[0][1])
    for (x,y),(v,w) in zip(curve,curve[1:]):
        if x<u<=v:return y+F(u-x,v-x)*(w-y)
    raise AssertionError(u)

def frontier(rows,switch=False):
    return combine([group_row(r,switch) for r in rows])

def brute(row):
    # Each point may be declared, assigned to one previous erasure group,
    # or placed in a new group. The group labels are selected *after* partitioning.
    q=len(row);raw=[defaultdict(set),defaultdict(set)];visits=0
    def visit(i,k,u,bins):
        nonlocal visits
        if i==q:
            visits+=1;score=u+sum(max(g.values()) for g in bins)
            raw[0][k+len(bins)].add((u,score))
            if not k or len(bins)<=1:raw[1][k+len(bins)].add((u,score))
            return
        val,d=row[i]
        visit(i+1,k+1,u+val,bins)
        visit(i+1,k,u,bins+[{d:val}])
        for j,g in enumerate(bins):
            new=g.copy();new[d]=new.get(d,0)+val
            visit(i+1,k,u,bins[:j]+[new]+bins[j+1:])
    visit(0,0,0,[])
    return raw,visits
def reference(by):
    # No action sorting or convex pruning during budget allocation. Retain
    # the maximum success for every exact (cost, delivery) pair.
    states={(0,0):0}
    for row in by:
        nx={}
        for (c,x),y in states.items():
            for e,values in row.items():
                for u,a in values:
                    key=(c+e,x+u)
                    nx[key]=max(nx.get(key,0),y+a)
        states=nx
    ans={}
    for k in range(len(by),sum(max(r) for r in by)+1):
        best={}
        for (c,x),y in states.items():
            if c<=k:best[x]=max(best.get(x,0),y)
        # Start at rightmost maximizing knot, walk right by maximal slope.
        y=max(best.values());x=max(u for u in best if best[u]==y)
        line=[(x,y)]
        while x<max(best):
            _,u=max((F(a-y,u-x),u) for u,a in best.items() if u>x)
            x,y=u,best[u];line.append((x,y))
        ans[k]=line
    return ans

def save(name,rows):
    t=HERE/'tables';t.mkdir(exist_ok=True)
    with (t/(name+'.csv')).open('w',newline='') as f:
        a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def verify():
    rng=random.Random(9401);out=[]
    for i in range(300):
        q=1+i%7;m=rng.randrange(1,5);d=rng.randrange(1,5)
        rows=[[(rng.randrange(13) if i%9 else 1,rng.randrange(d)) for _ in range(q)] for _ in range(m)]
        if not sum(p for row in rows for p,_ in row):rows[0][0]=(1,0)
        raw=[brute(r) for r in rows]
        x,y=[frontier(rows,s) for s in [False,True]]
        for s,f in enumerate([x,y]):
            g=reference([r[0][s] for r in raw]);assert g==f,(i,s,g,f)
        assert x.keys()==y.keys()
        assert all(x[k][-1][0]==y[k][-1][0] for k in x)
        assert all(optimum(x[k],u)>=a for k in y for u,a in y[k])
        distinct=sum(x[k]!=y[k] for k in x)
        if q<5:assert distinct==0
        out.append(dict(trial=i,m=m,q=q,actions=d,partitions=sum(r[1] for r in raw),budgets=len(x),different=distinct,errors=0))
    save('checks',out)
    print('Independent checks',len(out),{k:sum(r[k] for r in out) for k in ('partitions','budgets','different')})

def witness(m,q):
    # Multiples of a common denominator 2mq(q-1).
    ordinary=[(2*(q-1),0)]*q
    heavy=[(q*(q-1) if z==0 else q,int(z>=q-2)) for z in range(q)]
    return [ordinary]*(m//2)+[heavy]*(m-m//2)
def example():
    data=[];knots=[]
    for m,q in itertools.product([2,3,4,6],range(5,17)):
        rows=witness(m,q);N=sum(p for r in rows for p,d in r);want=F(m//2,2*m)
        x,y=[frontier(rows,s)[2*m] for s in [False,True]]
        joint=optimum(x,N*want)/N;switch=optimum(y,N*want)/N
        assert joint==1 and switch<joint
        if m==2 and q==5:assert 1-switch==F(1,24)
        data.append(dict(m=m,q=q,words=2*m,required=str(want),joint=str(joint),switch=str(switch),
                         gap=str(joint-switch),gap_float=float(joint-switch),errors=0))
        for kind,r in zip(['joint','switch'],[x,y]):
            for j,(u,a) in enumerate(r):
                knots.append(dict(m=m,q=q,code=kind,j=j,deliver=str(F(u,N)),agree=str(F(a,N)),U=u/N,A=a/N))
    save('separations',data);save('knots',knots);print(data[0])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    verify();example()
