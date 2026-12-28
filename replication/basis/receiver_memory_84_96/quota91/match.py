"""Match declarations in expectation, keeping the old projection exact per realization."""
from sweep import *
from core import read
from results import candidates,gather
from scipy.optimize import linprog
from scipy.sparse import kron,eye
sys.path.insert(0,str(B/'cut90'))
from replay import coeffs
from scores import samples
def data(name):
    nf=SOURCES[name][1]
    d=gather(name);pts=candidates(d)
    arr=[dict(np.load(C/(name+str(f)+'.npz'))) for f in range(nf)]
    r={k:np.concatenate([x[k] for x in arr]) for k in arr[0]}
    src=source(name);people=src['person']
    assert np.array_equal(people[r['pos']],d['p'])
    assert np.array_equal(r['v6_hit'],d['hit'])
    assert np.array_equal(r['v6_ridge'],pts['switch_both_ridge'])
    strategies=[(k,r[k],r[k.split('_')[0]+'_hit']) for k in r if k.startswith('v') and '_' in k and not k.endswith('hit')]
    strategies.extend((k,v,d['hit']) for k,v in pts.items() if k.startswith('switch_') and k not in ['switch_both_old','switch_both_ridge','switch_both_logistic'])
    strategies.append(('joint_both',pts['joint_both'],d['hit']))
    time=dict(coeffs(d['age']));early=time['first'].mean(1);late=time['final'].mean(1)
    ids,j=np.unique(d['p'],return_inverse=True);n=np.array([int(np.sum(people==v)) for v in ids])
    folds=ids%nf
    assert np.array_equal(folds[j],r['fold'])
    names=[];v=[];out=[];detail=[]
    def pool(s):return np.bincount(j,weights=s)
    keys=('miss','first','final','utility','correct','scored')
    for k,decision,hits in strategies:
        assert (d['D'][hits]==decision[hits]).all()
        u=np.stack([pool(early*(decision!=d['D'])),pool(early*hits),pool(late*hits),pool(late*hits*r['value']),
                   pool(early*(decision==d['y'])),pool(late*hits*r['eligible'])],axis=1)
        v.append(u);names.append(k)
        out.append(dict(source=name,policy=k,**dict(zip(keys,u.sum(0)/sum(n)))))
        for i,pid in enumerate(ids):
            detail.append(dict(source=name,policy=k,person=pid,fold=folds[i],n=n[i],**dict(zip(keys,u[i]))))
    assert len(names)==43 and names[0]=='v0_old'
    write(T/(name+'_options.csv'),out);write(T/(name+'_people.csv'),detail)
    write(T/(name+'_audit.csv'),sum([read(C/(name+str(f)+'.csv')) for f in range(nf)],[]))
    return names,folds,n,np.stack(v,axis=1)
def LP(v,nreq,per_fold=False):
    # Several fold-specific codebooks can be allowed to choose different time shares.
    parts,k,_=v.shape;k-=1
    terms=v[:,:k].reshape(-1,6)
    eq=kron(eye(parts),np.ones((1,k)),format='csr')
    if per_fold:
        mat=np.vstack([np.kron(np.eye(parts)[i],v[i,:k,1:nreq+1].T) for i in range(parts)])
        rhs=v[:,-1,1:nreq+1].reshape(-1)
    else:
        mat=terms[:,1:nreq+1].T;rhs=v[:,-1,1:nreq+1].sum(0)
    scale=np.max(np.abs(mat),axis=1).clip(1e-12)
    result=linprog(terms[:,0],A_ub=-mat/scale[:,None],b_ub=-rhs/scale,A_eq=eq,b_eq=np.ones(parts),bounds=(0,1),
                   method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    assert result.success,result.message
    assert (mat@result.x>=rhs-1e-8).all()
    return result.x@terms,result.x.reshape(parts,k)
def brute(v):
    # Best single feasible policy or two policies bracketing the target volume.
    loss=v[:,:-1,0];vol=v[:,:-1,1];target=v[:,-1,1]
    best=np.where(vol>=target[:,None]-1e-12,loss,np.inf).min(1)
    for j in range(vol.shape[1]):
        x=vol[:,j];L=loss[:,j]
        if not np.any(x<target):continue
        m=(x<target)[:,None]&(vol>target[:,None])
        alpha=np.divide((target-x)[:,None],vol-x[:,None],where=m,out=np.zeros_like(vol))
        best=np.minimum(best,np.where(m,L[:,None]+alpha*(loss-L[:,None]),np.inf).min(1))
    assert np.isfinite(best).all()
    return best-v[:,-1,0]
def main(name):
    names,folds,n,v=data(name)
    m,k,c=v.shape;N=n.sum()
    whole=v.sum(0)[None]/N
    flds=np.stack([v[folds==t].sum(0) for t in range(int(max(folds))+1)])/N
    target=whole[0,-1]
    boots=samples(len(n))
    b=((boots@v.reshape(m,-1))/(boots@n)[:,None]).reshape(len(boots),k,c)
    scores=brute(b)
    # Independently verify 64 bootstrap LPs for each dataset.
    for i in range(0,10000,157):
        ans,_=LP(b[i][None],1)
        assert abs(scores[i]-ans[0]+b[i,-1,0])<1.e-7
    result=[];mix=[]
    for cap in [1,2,3]:
        for mode,u in [('global',whole),('each',flds),('pooled',flds)]:
            a,w=LP(u,cap,mode=='each')
            gap=a[0]-target[0]
            lo=hi=''
            if cap==1 and mode=='global':
                assert abs(brute(whole)[0]-gap)<1e-8
                lo,hi=np.quantile(scores,[.025,.975])
            for f,j in zip(*np.nonzero(w>1e-9)):
                mix.append(dict(source=name,constraints=cap,mode=mode,fold=f if mode!='global' else 'all',policy=names[j],share=w[f,j]))
            result.append(dict(source=name,constraints=cap,mode=mode,joint_miss=target[0],miss=a[0],gap=gap,lo=lo,hi=hi,
                         joint_z=target[1],z=a[1],joint_final=target[2],final=a[2],joint_utility=target[3],utility=a[3],
                         true_diff=target[4]-a[4],joint_scored=target[5],scored=a[5]))
            print(name,cap,mode,*(round(float(q),6) if q!='' else '-' for q in [gap,lo,hi,a[1],a[2],a[3],target[3]]),flush=True)
    for control in ('global','each','pooled'):
        gaps=[q['gap'] for q in result if q['mode']==control]
        assert min(np.diff(gaps))>-1e-7
    for cap in (1,2,3):
        x,y,z=[q['gap'] for q in result if q['constraints']==cap]
        assert z<=min(x,y)+1e-7
    write(T/(name+'_summary.csv'),result);write(T/(name+'_mix.csv'),mix)
if __name__=='__main__':main(sys.argv[1])
