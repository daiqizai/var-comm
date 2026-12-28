"""Exact progressive DP on a finite forest of nested scalar codebooks."""
import numpy as np

def single(cost, budget):
    n,levels = cost.shape
    best = np.full(budget+1,np.inf)
    best[0] = 0
    choices = np.empty((n,budget+1),np.int16)
    cand = np.full((levels,budget+1),np.inf)
    for i,row in enumerate(cost):
        for k in range(min(levels,budget+1)):
            cand[k,k:] = best[:budget+1-k]+row[k]
        choices[i] = cand.argmin(0)
        best = cand.min(0)
    alloc = np.empty(n,int)
    for i in reversed(range(n)):
        alloc[i] = choices[i,budget]
        budget -= alloc[i]
    assert budget==0
    return alloc

def joint(cost,s,l,p):
    # DP indices are short bits and *additional* bits. A monotone tree
    # permits slack to be filled by adding long bits, then promoting them.
    n,levels = cost.shape
    best = np.full((s+1,l-s+1),np.inf)
    best[0,0] = 0
    path = np.empty((n,*best.shape),np.uint8)
    for i,row in enumerate(cost):
        new = np.full_like(best,np.inf)
        for a in range(min(s+1,levels)):
            for e in range(min(l-s+1,levels-a)):
                cand = best[:s+1-a,:l-s+1-e]+(p*row[a]+(1-p)*row[a+e])
                dest = new[a:,e:]
                np.copyto(path[i,a:,e:],np.uint8(a*levels+e),where=cand<dest)
                np.minimum(dest,cand,out=dest)
        best = new
    x,y = s,l-s
    out = np.zeros((2,n),int)
    for i in reversed(range(n)):
        a,e = divmod(int(path[i,x,y]),levels)
        out[:,i] = (a,a+e)
        x,y = x-a,y-e
    assert x==y==0
    return out

def plans(cost,s,l):
    assert np.all(np.diff(cost,axis=1)<=1e-10)
    independent = np.array([single(cost,b) for b in (s,l)])
    tight = bool(np.all(independent[0]<=independent[1]))
    # If independent minima nest, they certify the global lower bound for
    # each p. Otherwise solve the coupled problem with both capacities.
    return independent, {p:independent.copy() if tight else joint(cost,s,l,p)
                         for p in (.4,.7,.2)},tight
