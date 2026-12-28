"""Local incumbent improvements for the unrestricted B&B. No changes to the upper bound."""
from posterior import *
def specialize(C,P,L,loss):
    m,n=C.shape
    def parts(path,k):
        if len(path)==m:
            if k==P: yield path
            return
        for h in range(min(k+1,P)):
            yield from parts(path+[h],max(k,h+1))
    if P<m:
        paths=np.array(list(parts([0],1)))
        ca=(paths[:,None,:]==np.arange(P)[None,:,None])*C.sum(1)
        a=paths[(ca*posterior_score(ca,loss)).sum((1,2)).argmax()]
    else: a=np.arange(m)
    b=np.array([np.argsort(-C[a==h].sum(0))[:L] for h in range(P)])
    return a[:,None]*L+np.eye(n)[b[a]].argmax(1)

def optimize(C,P,L,loss,t,start):
    m,n=C.shape
    i,j=np.nonzero(C); w=C[i,j]
    address=start[i,j].copy()
    def local_cost(which,truth,cap,dim):
        Z=np.bincount(which*dim+truth,w,minlength=cap*dim).reshape(cap,dim).astype(float)
        # E[summed Bayes loss after adding a state] - current loss.
        mass=Z.sum(1)
        W=np.broadcast_to(w[:,None],(len(i),cap)).copy()
        W[np.arange(len(i)),which]*=-1
        nz=Z.T[truth]
        total=mass+W
        if loss=='brier':
            norm=(Z*Z).sum(1)
            delta=.5*(W+norm/np.maximum(mass,1)-(norm+W*(2*nz+W))/np.maximum(total,1))
        else:
            def xlog(x): return x*np.log(np.maximum(x,1))
            zeros=(Z==0).sum(1)
            nextzeros=zeros+(nz+W==0)-(nz==0)
            delta=(xlog(total)-xlog(mass)-xlog(nz+W)+xlog(nz)
                   +W*np.log(1-(dim-1)*EPS)+mass*np.log(1-zeros*EPS)-total*np.log(1-nextzeros*EPS)
                   )/np.log((1-(dim-1)*EPS)/EPS)
        delta+=delta[np.arange(len(i)),which,None]
        delta[np.arange(len(i)),which]=0
        return delta,Z
    for step in range(151):
        u,X=local_cost(address//L,i,P,m)
        v,Y=local_cost(address,j,P*L,n)
        moves=np.repeat(u,L,1)+t*v
        r,h=divmod(int(moves.argmin()),P*L)
        if moves[r,h]>=-1e-8 or step==150: break
        address[r]=h
    U=posterior_score(X,loss); V=posterior_score(Y,loss)
    code=(U.repeat(L,0)[:,:,None]+t*V[:,None,:]).argmax(0)
    I,J=np.indices(C.shape)
    return code,np.stack([U[code//L,I],V[code,J]])
def polish(job):
    task,f,loss,s,l,e=job
    dest=stem(job)
    src=stem((task,f,'exact',s,l,e))
    P,L=2**(s+e),2**(l-s)
    with np.load(src+'.npz') as d: C=d['C']; books=d['books']
    with np.load(dest+'.npz') as d:
        va,vb,ts,vals=[d[k] for k in ('sa','sb','ts','values')]
    rec=json.loads(read(dest+'.json'))
    rng=np.random.default_rng(SEED)
    m,n=C.shape
    sp=specialize(C,P,L,loss)
    pool=list(vals)
    for idx in [0,len(ts)-1,*np.argsort(abs(ts-1))[:3],*np.linspace(0,len(ts)-1,6,dtype=int)]:
        t=ts[idx]
        a,b=init_book(books[idx],P,L,rng)
        first=(np.eye(m)[a].repeat(L,0)[:,:,None]+t*np.eye(n)[b][:,None,:]).argmax(0)
        paired=rng.integers(P*L,size=(m,n))
        for starter in (sp,first,paired):
            code,v=optimize(C,P,L,loss,t,starter)
            pool.append(v)
            for adj in (ts[0],ts[-1],1):
                pool.append(optimize(C,P,L,loss,adj,code)[1])
    if e:
        with np.load(stem((task,f,loss,s,l,0))+'.npz') as d: pool.extend(list(d['values']))
    sc=(np.array(pool)*C).sum(axis=(2,3))/C.sum()
    data=[]
    for row in rec:
        if row['loss']!=loss or isinstance(row['ratio'],str): continue
        t=row['ratio']
        i=np.argmax(sc[:,0]+t*sc[:,1])
        best=utility(C,pool[i],t); ub=row['dual']
        assert best<=ub+1e-7,(job,t,best,ub)
        gap=max(0,(ub-best)/best)
        row.update(gap=gap,primal=best,dual=max(best,ub),train_utility=best,dp_gap=row['gap'],
                   status='certified' if gap<=1e-4 else 'node budget')
        data.append(pool[i])
    assert len(ts)==len(data)
    save(dest+'.json',rec)
    np.savez_compressed(dest+'.npz',sa=va,sb=vb,ts=ts,values=data)
if __name__=='__main__':
    cli()
    for e in range(2):
        jobs=[j for j in jobs_soft() if j[-1]==e and j[2] in ('brier','log')]
        parallel(jobs,polish,14)
