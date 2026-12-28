import numpy as np
from data import spans


def hours(rng,n,burst):
    # Conditional samples with exactly 20% lost; five realizations per window.
    if not burst:
        b = np.zeros(n*5*336,bool)
        b[rng.choice(b.size,b.size//5,replace=False)] = True
        return b.reshape(n,5,336)
    # GE conditional on 8 complete runs, 336 lost hours, no crossings.
    # At fixed counts and fixed endpoints all admissible paths are equiprobable.
    out = np.zeros((n,1680),bool)
    for row in out:
        while True:
            d = rng.integers(24,65,7)
            if not 24<=336-d.sum()<=64: continue
            d = np.r_[d,336-d.sum()]
            # Uniform positive composition of 1344 good hours in 9 parts
            start = np.sort(rng.choice(1343,8,replace=False))+1+np.r_[0,d.cumsum()[:-1]]
            if np.all(start//336==(start+d-1)//336): break
        for a,h in zip(start,d): row[a:a+h]=True
    return out.reshape(n,5,336)


def packets(rng,n,b,burst):
    # Condition the entire panel, never individual frames.
    if not burst:
        m = np.zeros(n*5*b,bool)
        m[rng.choice(m.size,m.size//5,replace=False)] = True
        return m.reshape(n,5,b)
    while True:
        u = rng.random((b,n*5))
        m = u < .2
        for i in range(1,b):
            m[i] = u[i] < np.where(m[i-1],2/3,1/12)
        if m.sum()*5 == m.size:
            return m.T.reshape(n,5,b)
