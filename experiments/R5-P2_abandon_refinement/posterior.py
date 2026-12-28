"""Continuous scoring. Keep shared-confidence and unrestricted certificates separate."""
from design import *
from functools import lru_cache
EPS=1e-6
def score(q,loss):
    k=q.shape[-1]
    if loss=='brier':
        return .5+q-.5*(q*q).sum(axis=-1,keepdims=True)
    return np.log(q/EPS)/np.log((1-(k-1)*EPS)/EPS)
def posterior_score(counts,loss):
    total=counts.sum(axis=-1,keepdims=True)
    p=counts/np.maximum(total,1)
    p=np.where(total>0,p,1/p.shape[-1])
    if loss=='log':
        # Positive empirical probabilities exceed the floor on these finite samples.
        p=p*(1-EPS*(p==0).sum(axis=-1,keepdims=True))+EPS*(p==0)
        assert p.min()>=EPS
    return score(p,loss)
def symmetric(H,k,loss):
    p=np.clip(H,1/k,1-(k-1)*(EPS if loss=='log' else 0))
    q=np.full((k,k),(1-p)/(k-1)); np.fill_diagonal(q,p)
    if loss=='log': q=np.maximum(q,EPS)
    return score(q,loss)
def sym_values(hit,k,loss):
    u=symmetric(hit,k,loss)
    return u[0,0]*hit+u[0,1]*(1-hit)
def axis_partition(c,K,loss):
    # A convex Bayes value attains a maximum with each label in one cell.
    # DP over nonempty subsets of positive-mass labels.
    idx=np.flatnonzero(c)
    d=len(idx)
    if K>=len(c): return np.ones(len(c))
    ids=np.arange(1<<d)
    groups=(ids[:,None]>>np.arange(d))&1
    counts=np.zeros((len(ids),len(c)))
    counts[:,idx]=groups*c[idx]
    sc=posterior_score(counts,loss)
    value=(counts*sc).sum(1)
    @lru_cache(None)
    def best(mask,k):
        if k==1: return value[mask],(mask,)
        if k==mask.bit_count():
            return counts[mask].sum(),tuple(1<<x for x in range(d) if mask>>x&1)
        opt=-1
        top=mask&-mask
        z=mask^top
        while z:
            if z.bit_count()>=k-1:
                total,spl=best(z,k-1)
                v=total+value[mask^z]
                if v>opt: opt=v; solution=spl+(mask^z,)
            z=(z-1)&(mask^top)
        return opt,solution
    opt,path=best((1<<d)-1,min(d,K))
    ret=sc[list(path)].max(0)
    assert abs(ret@c-opt)<1e-6
    return ret
def frontier(C,P,L,record):
    # Enumerate all exposed upper-hull accuracy vertices by supporting lines.
    m,n=C.shape
    points={}
    def find(t):
        x=np.zeros_like(C,bool)
        z,g=solve(C,np.eye(m),np.eye(n),P,L,1,t,True,60,x)
        h=tuple(int(v) for v in (z*C).sum((1,2)))
        record.append(dict(loss='accuracy_frontier',ratio=t,train_utility=(h[0]+t*h[1])/C.sum()/(1+t),**g))
        points[h]=(z,x)
        return h
    def between(u,v):
        if u[0]<=v[0] or u[1]>=v[1]: return
        t=(u[0]-v[0])/(v[1]-u[1])
        p=find(t)
        if (p[0]-u[0])*(v[1]-u[1])+(p[1]-u[1])*(u[0]-v[0])>0:
            between(u,p); between(p,v)
    u=find(1/(C.sum()+1))
    v=find(float(C.sum()+1))
    between(u,v)
    return points

def support_bound(H,sa,sb,m,n,loss):
    # Sorted class posteriors lie in the simplex of uniform-on-top-j distributions.
    # Concavity of Bayes risk gives risk >= c * MAP error. Use the strongest
    # such chord, the exact MAP hull, and both specialized upper bounds.
    def slope(k):
        q=np.tri(k)/np.arange(1,k+1)[:,None]
        if loss=='log':
            q=q*(1-EPS*(q==0).sum(axis=1,keepdims=True))+EPS*(q==0)
        return np.min((1-score(q,loss)[1:,0])/(1-1/np.arange(2,k+1)))
    slopes=np.array([slope(m),slope(n)])
    cap=np.array([sa,sb])
    pts=1-(1-H)*slopes
    corners=list(pts)
    for u,v in itertools.combinations(pts,2):
        for j in range(2):
            if (u[j]-cap[j])*(v[j]-cap[j])<0:
                corners.append(u+(v-u)*((cap[j]-u[j])/(v[j]-u[j])))
    return np.minimum(corners,cap)

def init_book(x,P,L,rng):
    # Pack identical prefix guesses into consecutive groups. Fill spare slots
    # with reproducible additional guesses for the Lloyd lower bound only.
    m,n=x.shape
    pairs=[]
    for a,row in enumerate(x):
        bs=np.flatnonzero(row)
        for j in range(0,len(bs),L): pairs.append((a,bs[j:j+L]))
    aa=rng.integers(m,size=P); bb=rng.integers(n,size=(P,L))
    for j,(a,bs) in enumerate(pairs):
        aa[j]=a; bb[j,:len(bs)]=bs
    return aa,bb.ravel()

def lloyd(C,P,L,t,loss,initial):
    m,n=C.shape
    a,b=initial
    U=posterior_score(np.eye(m)[a],loss)
    V=posterior_score(np.eye(n)[b],loss)
    I,J=np.indices((m,n)); w=C.ravel()
    old=None
    for _ in range(100):
        assignment=(U.repeat(L,0)[:,:,None]+t*V[:,None,:]).argmax(0)
        if old is not None and np.array_equal(old,assignment): break
        old=assignment
        X=np.bincount((assignment//L*m+I).ravel(),w,minlength=P*m).reshape(P,m)
        Y=np.bincount((assignment*n+J).ravel(),w,minlength=P*L*n).reshape(P*L,n)
        U=posterior_score(X,loss); V=posterior_score(Y,loss)
    z=np.stack([U[assignment//L,I],V[assignment,J]])
    return z
def utility(C,z,t):
    return ((z[0]+t*z[1])*C).sum()/C.sum()/(1+t)

def branch_bound(C,P,L,t,loss,incumbent,upper,budget):
    """Enumerate partitions modulo prefix and within-prefix leaf permutations.
    Every unassigned unit can get at most 1. Already incurred optimal Bayes
    risk cannot decrease on adding data. Keep the LP cap on all descendants.
    """
    import heapq
    m,n=C.shape
    ii,jj=np.unravel_index(np.argsort(-C.ravel()),C.shape)
    N=np.count_nonzero(C)
    A=np.zeros((P,m)); B=np.zeros((P*L,n))
    total=C.sum()*(1+t)
    best=utility(C,incumbent,t)
    heap=[(-upper,(),(),0.)]
    count=0
    def cost(z):
        s=z.sum()
        if s==0: return 0.
        if loss=='brier': return .5*(s-z@z/s)
        a=z[z>0]
        return np.log((1-(len(z)-1)*EPS)*s/((1-(len(z)-len(a))*EPS)*a))@a/np.log((1-(len(z)-1)*EPS)/EPS)
    while heap and count<budget:
        neg,path,used,risk=heapq.heappop(heap)
        if -neg<=best+1e-10: heap.clear(); break
        count+=1
        A.fill(0); B.fill(0)
        for l,h in enumerate(path):
            i,j=ii[l],jj[l]
            A[h//L,i]+=C[i,j]; B[h,j]+=C[i,j]
        if len(path)==N:
            U=posterior_score(A,loss); V=posterior_score(B,loss)
            I,J=np.indices(C.shape)
            code=(U.repeat(L,0)[:,:,None]+t*V[:,None,:]).argmax(0)
            z=np.stack([U[code//L,I],V[code,J]])
            if utility(C,z,t)>best: best=utility(C,z,t); incumbent=z
            continue
        i,j=ii[len(path)],jj[len(path)]
        for u in range(min(len(used)+1,P)):
            nz=list(used) if u<len(used) else [*used,0]
            da=cost(A[u])
            A[u,i]+=C[i,j]
            delta=cost(A[u])-da
            A[u,i]-=C[i,j]
            for v in range(min(nz[u]+1,L)):
                h=u*L+v
                db=cost(B[h])
                B[h,j]+=C[i,j]
                new=risk+delta+t*(cost(B[h])-db)
                B[h,j]-=C[i,j]
                ub=min(upper,1-new/total)
                if ub>best+1e-10:
                    updated=nz.copy(); updated[u]=max(nz[u],v+1)
                    heapq.heappush(heap,(-ub,path+(h,),tuple(updated),new))
    return incumbent,max(best,-heap[0][0] if heap else best),count

def fit(job):
    task,f,_,s,l,extra=job
    base=stem((task,f,'exact',s,l,extra))
    with np.load(base+'.npz') as z: C=z['C']; ts=z['ts']
    P,L=2**(s+extra),2**(l-s)
    m,n=C.shape
    entries=[]
    points=frontier(C,P,L,entries)
    assert max(g['gap'] for g in entries)<1e-6
    H=np.array(list(points))/C.sum()
    rng=np.random.default_rng(SEED)
    starts=[init_book(x,P,L,rng) for _,x in points.values()]
    for _ in range(2):
        starts.append((rng.permutation(m).take(np.arange(P)%m),rng.permutation(n).take(np.arange(P*L)%n)))
    for loss in ['brier','log']:
        sa=axis_partition(C.sum(1),P,loss)
        sb=axis_partition(C.sum(0),P*L,loss)
        caps=[sa@C.sum(1)/C.sum(),sb@C.sum(0)/C.sum()]
        upper=support_bound(H,*caps,m,n,loss)
        sym=[]; full=[]
        for h,(v,book) in points.items():
            a,b=h
            u=symmetric(a/C.sum(),m,loss)[0]
            z=symmetric(b/C.sum(),n,loss)[0]
            sym.append(np.stack([np.where(v[0],u[0],u[1]),np.where(v[1],z[0],z[1])]))
        sym_sa,sym_sb=specialized(C,np.eye(m),np.eye(n),P,L)
        def convert(h,c):
            val=symmetric(h@c/C.sum(),len(c),loss)[0]
            return np.where(h,val[0],val[1])
        ssa,ssb=convert(sym_sa,C.sum(1)),convert(sym_sb,C.sum(0))
        records=[]; constrained=[]
        for t in ts:
            start=time.monotonic()
            obj=lambda v:utility(C,v,t)
            winner=max(sym,key=obj)
            constrained.append(winner)
            records.append(dict(loss=loss+'_shared',ratio=t,method='continuous confidence hull',
                                status='certified restricted',gap=max(g['gap'] for g in entries),
                                train_utility=obj(winner),seconds=time.monotonic()-start))
            candidates=[lloyd(C,P,L,t,loss,x) for x in starts]
            # A training posterior on the supporting MAP partition dominates
            # the shared-confidence feasible policy.
            v=max(candidates+[winner],key=obj)
            ub=((upper[:,0]+t*upper[:,1])/(1+t)).max()
            assert obj(v)<=ub+1e-7,(job,t,loss,obj(v),ub)
            v,ub,nodes=branch_bound(C,P,L,t,loss,v,ub,1500 if (s,l)==(2,4) else 300)
            full.append(v)
            gap=max(0.,(ub-obj(v))/obj(v))
            records.append(dict(loss=loss,ratio=t,method='partition B&B + MAP hull LP',
                                status='certified' if gap<=1e-4 else 'node budget',gap=gap,
                                train_utility=obj(v),primal=obj(v),dual=ub,nodes=nodes,seconds=time.monotonic()-start))
        for name,av,bv,vs in [(loss,sa,sb,full),(loss+'_shared',ssa,ssb,constrained)]:
            dest=stem((task,f,name,s,l,extra))
            r=[dict(task=task,fold=f,b1=s+extra,b2=l+extra,extra=extra,**g) for g in records if g['loss']==name]
            for h,axis,val in [(1,'short',av),(0,'long',bv)]:
                r.append(dict(task=task,fold=f,loss=name,b1=s+extra,b2=l+extra,extra=extra,ratio=axis,
                              train_utility=val@C.sum(h)/C.sum(),method='subset DP' if name==loss else 'shared top-k',
                              status='analytic',gap=0))
            if name=='brier':
                r.extend(dict(task=task,fold=f,b1=s+extra,b2=l+extra,extra=extra,**g) for g in entries)
            save(dest+'.json',r)
            np.savez_compressed(dest+'.npz',sa=av,sb=bv,ts=ts,values=vs)

def jobs_soft():
    return [[task,f,loss,s,l,e] for task,f,h,s,l,e in json.loads(read('.cache/jobs.json'))
            if task in ['celeba','chartqa'] and h=='exact' for loss in ['brier','log','brier_shared','log_shared']]

def test_small():
    # Exact continuous posterior proof for small joint alphabets, same code as real jobs.
    C=np.array([[5,2,4,1],[2,5,1,4]])
    rows=[]
    for loss,t in itertools.product(['brier','log'],[1/19,1,1.5,19]):
        v=lloyd(C,2,2,t,loss,(np.arange(2),np.arange(4)))
        z,ub,nodes=branch_bound(C,2,2,t,loss,v,1.,100000)
        assert abs(utility(C,z,t)-ub)<1e-9
        rows.append(dict(task='posterior_sanity',loss=loss,ratio=t,b1=1,b2=2,train_utility=ub,
                         gap=0,method='partition B&B',status='certified',nodes=nodes))
    save('.cache/soft_checks.json',rows)

if __name__=='__main__':
    cli()
    test_small()
    jobs=[j for j in jobs_soft() if j[2]=='brier']
    jobs.sort(key=lambda j:(j[3]==2 and j[4]==4,j[0]=='celeba'))
    parallel(jobs,fit,14)
