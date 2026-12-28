"""Independent finite oracle. Enumerate declared subsets, then all possible numbers of residual actions.
Costs are extras. All coordinates are integer units with a common row denominator.
The relevant convex hull uses decreasing loss (in agreement coordinates), so a minimum quota is allowed.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import accumulate
from collections import defaultdict

def envelope(pairs):
    points={}
    for x,y in pairs:points[x]=max(points.get(x,y),y)
    line=[]
    for x,y in sorted(points.items(),reverse=True):
        if line and y<=line[-1][1]:continue
        while len(line)>1:
            a,b=line[-2];c,d=line[-1]
            if (d-b)*(c-x)>(y-d)*(a-c):break
            line.pop()
        line.append((x,y))
    return tuple(reversed(line))

def best(line,x):
    if x<=line[0][0]:return F(line[0][1])
    for (l,b),(r,c) in zip(line,line[1:]):
        if x<=r:return b+F((c-b)*(x-l),r-l)
    raise ValueError(('infeasible',x,line[-1]))

@lru_cache(maxsize=6000)
def choices(row,cap,budget,exact_cost=False):
    """Return (extras, delivered weight, correct weight) without a trusted row solver."""
    total=sum(x for x,_ in row);q=len(row)
    B=defaultdict(dict)
    for mask in range(1<<q):
        s=mask.bit_count()
        if min(s,q-1)>budget:continue
        tally=defaultdict(int);p=0
        for j,(w,k) in enumerate(row):
            if mask>>j&1:p+=w
            else:tally[k]+=w
        if not tally:
            B[q-1][p]=total
            continue
        # For a subset and a count r the largest r remaining action masses are optimal.
        for r,c in enumerate(accumulate(sorted(tally.values(),reverse=True)),1):
            e=s+r-1
            if e>budget or (s and r>cap):break
            B[e][p]=max(B[e].get(p,0),p+c)
    return tuple((e,p,c) for e,items in B.items() for p,c in (items.items() if exact_cost else envelope(items.items())))

def combine(rows,cap,budget):
    S={0:((0,0),)}
    for row in rows:
        B=defaultdict(list)
        for e,p,c in choices(row,cap,budget):
            for i,hull in S.items():
                if i+e<=budget:B[i+e].extend((p+x,c+y) for x,y in hull)
        S={i:envelope(pairs) for i,pairs in B.items()}
    return envelope(a for hull in S.values() for a in hull)

def price(rows,L,budget):
    # Compare the integer budget and the relaxed budget from separate optimizations.
    value=[0]+[None]*budget
    base=0;increments=[]
    for row in rows:
        T=sum(w for w,_ in row);q=len(row)
        per=[None]*q
        for e,p,c in choices(row,1,q-1):
            a=L*p+c-T
            if per[e] is None or a>per[e]:per[e]=a
        nxt=[None]*(budget+1)
        for u,b in enumerate(value):
            if b is None:continue
            for k,g in enumerate(per[:budget-u+1]):
                if g is None:continue
                if nxt[u+k] is None or b+g>nxt[u+k]:nxt[u+k]=b+g
        value=nxt
        # Use x=-cost when forming a concave price envelope.
        h=list(reversed(envelope((-i,w) for i,w in enumerate(per) if w is not None)))
        base+=h[0][1]
        for (i,x),(j,y) in zip(h,h[1:]):increments.extend([F(y-x,i-j)]*(i-j))
    return max(x for x in value if x is not None),base+sum(sorted(increments,reverse=True)[:budget])

def compare_phi(d,x,val):
    """val <= Phi_d(x) via rational comparisons, with sqrt only through squaring."""
    if val<=0:return True
    if x<=F(1,2) and (1-2*x)**2>=16*d*x*x:
        if d<=4:return (val+x)**2<=d*x*x
        if (2+2*d)*x<=1:return 4*val<=d*x
        return 16*d*x*val<=(1-2*x)*(4*d*x-1+2*x)
    if x<=F(1,2) and (1-2*x)**2>=4*d*x*x:
        return val*(1+(4*d-2)*x)<=(d-1)*x*(1-2*x)
    r=(d-1)*(1-x)-(1+4*d)*val
    return r>=0 and r*r>=16*d*val*val

def canon(row):
    return tuple(sorted(row))
