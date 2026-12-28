"""Strengthen unrestricted posterior certificates and incumbents without changing the tasks."""
from posterior import *
import shutil
def chord(k,loss):
    q=np.tri(k)/np.arange(1,k+1)[:,None]
    if loss=='log': q=q*(1-EPS*(q==0).sum(axis=1,keepdims=True))+EPS*(q==0)
    return float(np.min((1-score(q,loss)[1:,0])/(1-1/np.arange(2,k+1))))
def pure(C,P,L,loss):
    # Per class a, suppose h prefix modes equal a. Correctly routed mass
    # uses at most hL distinct refined forecasts. Extend these to the entire
    # row at loss <=1 per error to get an upper bound on B improvement.
    m,n=C.shape
    risks=np.zeros((m,P+1)); forecasts={}
    for a in range(m):
        for h in range(1,min((np.count_nonzero(C[a])+L-1)//L,P)+1):
            z=axis_partition(C[a],L*h,loss)
            risks[a,h]=C[a]@(1-z)
            forecasts[a,h]=z
        for h in range(1,P+1):
            if (a,h) not in forecasts:
                forecasts[a,h]=forecasts[a,h-1]
    costs=C.sum(1)*chord(m,loss)
    def optimum(t,all_present):
        @lru_cache(None)
        def dp(a,p):
            if a==m: return (0.,())
            out=(np.inf,())
            for h in range(int(all_present),p+1):
                rest,path=dp(a+1,p-h)
                cost=costs[a] if h==0 else risks[a,h]*(t if all_present else min(t,chord_a))
                out=min(out,(rest+cost,(h,)+path))
            return out
        return dp(0,P)
    chord_a=chord(m,loss)
    cand=None
    if P>=m:
        val,path=optimum(1,True)
        cand=np.stack([np.ones_like(C),np.array([forecasts[a,h] for a,h in enumerate(path)])])
        assert abs(utility(C,cand,1)-(1-val/2/C.sum()))<1e-8
    return cand,lambda t:1-optimum(t,False)[0]/C.sum()/(1+t)

def refine(job):
    task,f,loss,s,l,e=job
    dest=stem(job)
    src=stem((task,f,'exact',s,l,e))
    P,L=2**(s+e),2**(l-s)
    with np.load(src+'.npz') as d: C=d['C']
    with np.load(dest+'.npz') as d:
        va,vb,ts,vals=[d[k] for k in ('sa','sb','ts','values')]
    rec=json.loads(read(dest+'.json'))
    pool=list(vals)
    v,upper=pure(C,P,L,loss)
    if v is not None: pool.append(v)
    # Reuse every feasible code at every posterior. A code with fewer prefixes
    # remains feasible when one more forward bit is available.
    if e:
        with np.load(stem((task,f,loss,s,l,0))+'.npz') as d: pool.extend(list(d['values']))
    sc=(np.array(pool)*C).sum(axis=(2,3))/C.sum()
    assert sc.shape==(len(pool),2)
    data=[]
    for row in rec:
        if row['loss']!=loss or isinstance(row['ratio'],str): continue
        t=row['ratio']
        i=np.argmax(sc[:,0]+t*sc[:,1])
        best=utility(C,pool[i],t)
        ub=min(row['dual'],upper(t))
        assert best<=ub+1e-7,(job,t,best,ub)
        gap=max(0,(ub-best)/best)
        row.update(gap=gap,primal=best,dual=max(best,ub),train_utility=best,first_gap=row['gap'],
                   method='partition B&B + MAP hull LP + row DP',
                   status='certified' if gap<=1e-4 else 'node budget')
        data.append(pool[i])
    assert len(ts)==len(data)
    save(dest+'.json',rec)
    np.savez_compressed(dest+'.npz',sa=va,sb=vb,ts=ts,values=data)
if __name__=='__main__':
    cli()
    for e in range(2):
        jobs=[j for j in jobs_soft() if j[-1]==e and j[2] in ('brier','log')]
        parallel(jobs,refine,14)
