import sys
sys.addaudithook(__import__("guard").audit)
import numpy as np
from codec import pca, standard, ridge, QS


def local_quadratic(features,n,m):
    """Shift autocorrelations and squares, with no opposite-view input."""
    u,v,l,r,le,re,_,cost = features
    c = standard(cost,n)[0]
    errors = []
    for side,x in zip('LR',(l,r)):
        candidates = x.reshape(len(x),-1,32)
        pairs = candidates@candidates.transpose(0,2,1)
        i,j = np.triu_indices(pairs.shape[1])
        pc = pca(x,n,32)
        # Products with neighboring disparities directly probe local periodicity.
        quad = np.column_stack((pairs[:,i,j],pc**2,x**2,x))
        pred = ridge(quad,c,m,.15)
        errors.append((side,'quadratic',np.mean((pred[m:]-c[m:])**2)))
    return errors


def extra_leakage(outputs,features,n,m):
    rows,_,leaks,_ = outputs
    errors = local_quadratic(features,n,m)
    for side,state in zip('LR',('10','01')):
        for r in rows:
            if r['method']=='DPVQ' or (r['method']=='Fixed' and r['q']==QS[0]):
                model = 'dp'+str(list(QS).index(r['q'])) if r['method']=='DPVQ' else 'fixed'
                errors.append((side,model,r['c'+state]))
    for side,model,sse in errors:
        leaks.append(dict(leaks[0],side=side,model=model,sse=sse))
