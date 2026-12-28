"""Enumerate finite grids up to relabeling of positive atoms and action groups.
Null atoms fill the first action. For each source compare exact frontier corners.
"""
from oracle import combine,best,canon
from exact import calc
from fractions import Fraction as F
from itertools import combinations_with_replacement
from functools import lru_cache
from pathlib import Path
import sys,csv
def parts(n,t=1):
    if not n:yield ();return
    for i in range(t,n+1):
        for p in parts(n-i,i):yield (i,)+p
def types(q,T):
    gs=[g for i in range(1,T+1) for g in parts(i)]
    def make(n,i,slots):
        if n==0:yield ();return
        for j in range(i,len(gs)):
            g=gs[j];a=sum(g)
            if a>n:break
            if len(g)<=slots:
                for rest in make(n-a,j,slots-len(g)):yield (g,)+rest
    for a in make(T,0,q):
        row=[(x,k) for k,g in enumerate(a) for x in g]
        yield canon(row+[(0,0)]*(q-len(row)))
@lru_cache(maxsize=None)
def limits(m,q,u):
    ans=calc(m,q,u)
    return ans['upper'],ans['status'] in ('exact','exact_algebraic')
def check(m,q,T):
    table=list(types(q,T))
    assert len(table)==len(set(table))
    N=total=pos=nexact=spread=0;globalmax=F(0)
    for law in combinations_with_replacement(table,m):
        N+=1
        J=combine(law,q,m);S=combine(law,1,m)
        assert J[-1][0]==S[-1][0]
        if J==S:continue
        spread+=1
        for x in {0,*(v for v,a in J+S)}:
            gap=(best(J,x)-best(S,x))/(T*m);u=F(x,T*m)
            z,e=limits(m,q,u)
            total+=1;pos+=int(gap>0);nexact+=int(e and gap>0)
            assert 0<=gap<=z,(law,x,gap,z)
            globalmax=max(globalmax,gap)
    print('grid',q,m,T,N,spread,pos,nexact,flush=True)
    return dict(q=q,m=m,total=T,types=len(table),laws=N,distinct_frontiers=spread,
                knots_on_distinct=total,positive_gaps=pos,positive_in_solved_range=nexact,
                grid_max=str(globalmax),violations=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    a=[check(2,q,8) for q in range(5,9)]
    a.extend(check(m,q,T) for m,q,T in [(3,5,6),(3,6,6),(4,5,5),(4,6,5),(4,7,5)])
    with (out/'grid.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
