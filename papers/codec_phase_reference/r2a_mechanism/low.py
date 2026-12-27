"""Training-only full-dimensional real Gaussian scores reduced exactly to angle quadratics."""
from core import *
t.backends.cuda.matmul.allow_tf32=False
MODELS=['MeanTemplate_MatchedFilter','SecondOrder_ImproperGaussian_IndepBlock',
        'SecondOrder_ImproperGaussian_FullFrame_WithMean','IndepBlock_WithMean','FullFrame_ZeroMean']

def real(r):
    return t.view_as_real(r.permute(0,1,3,4,2)).reshape(len(r),4,2048).double()

def fit(train,db):
    x=real(pack(train[db][0].cuda())).flatten(1)
    assert x.shape==(3500,8192)
    mu=x.mean(0)
    xc=x-mu
    pooled=xc.view(-1,32)
    channel_cov=pooled.T@pooled/len(pooled)
    # Fixed shrinkage weight. Target preserves local real channel correlations.
    target=t.kron(t.eye(256,device='cuda',dtype=x.dtype),channel_cov.contiguous())
    cov=xc.T@xc/len(xc)*.25+.75*target
    cov.diagonal().add_(.5*10**(-db/10))
    zero=cov+.25*t.outer(mu,mu)
    audit=dict(min_eig_bound_noise=.5*10**(-db/10),template_raw_pct=float(100*mu.square().sum()/4096),
               channel_cov_trace=float(channel_cov.trace()),cross01_norm=float(cov[:2048,2048:4096].norm()))
    def inv(A):
        L=t.linalg.cholesky(A)
        P=t.cholesky_inverse(L)
        assert t.isfinite(P).all()
        return P
    def block(A):
        return t.block_diag(*[inv(A[i:i+2048,i:i+2048]) for i in range(0,8192,2048)])
    P=[None,block(zero),inv(cov),block(cov),inv(zero)]
    return mu,P,audit

def basis(r):
    z=t.stack([real(r),real(-1j*r)],2)
    return (z[:,:, :,None,:]*t.eye(4,device='cuda')[None,:,None,:,None]).flatten(3).flatten(1,2)

def score_fn(B,mu,P,idx):
    zero=idx in (1,4)
    center=mu*0 if zero else mu
    h=B@center if P is None else B@(P@center)
    H=None if P is None else (B@P)@B.transpose(1,2)
    def score(a):
        # batch x [candidates ...] x 4
        c=a.reshape(len(B),-1,4)
        if idx==1:
            c=c.remainder(pi)
        z=t.stack([c.cos(),c.sin()],-1).flatten(2)
        obj=-(z*h[:,None]).sum(-1)
        if H is not None:
            obj=obj+.5*((z@H)*z).sum(-1)
        return obj.view(a.shape[:-1])
    return score

def choose(score,pool):
    sc=score(pool)
    idx=sc.argmin(-1)
    return pool[t.arange(len(pool),device='cuda'),idx],idx

@t.no_grad()
def run(r,phi,params,base=None,axis=None):
    mu,ps,audit=params
    b=basis(r)
    Z=t.zeros_like(phi,dtype=t.float64)
    mask=t.eye(4,device='cuda',dtype=Z.dtype)
    grid=t.arange(64,device='cuda',dtype=Z.dtype)*pi/32
    candidates=(grid[:,None]*mask[:,None,:]).expand(len(b),4,-1,-1)
    mf=(b@mu).view(-1,4,2)
    mf=t.atan2(mf[:,:,1],mf[:,:,0])
    out={'direct':mf}
    for i,P in enumerate(ps):
        score=score_fn(b,mu,P,i)
        q=scan(score,Z)
        scores=score(candidates)
        # Explicitly coalesce theoretical ties for the independent zero-mean model.
        if i==1:
            gap=(scores[:,:,:32]-scores[:,:,32:]).abs().max()
            assert gap<1e-9
            out['sign_gap']=gap
            scores=scores[:,:,:32]
            # S(a) = const + beta cos(2a) + gamma sin(2a).
            beta=(scores[:,:,0]-scores[:,:,16])/2
            gamma=(scores[:,:,8]-scores[:,:,24])/2
            opt=(t.atan2(-gamma,-beta)/2).remainder(pi)
            minimum=score(mask*opt[:,:,None])
            assert (minimum<=scores.min(2).values+1e-9).all()
            out['exact_axis']=opt
        start=grid[scores.argmin(2)]
        def single(a):
            return score(mask*a[:,:,None])
        traj,vals=adam(single,start)
        out[f'axis{i}']=traj[:,-1]
        out[f'grid{i}']=start
        out[f'est{i}']=q['est']
        out[f'coarse{i}']=q['path'][:,-1]
        if i==0:
            assert (start-mf).cos().min()>=math.cos(pi/64)-1e-10
        if base is not None:
            pool=base['pool'].cuda().double()
            out[f'shared{i}'],out[f'idx{i}']=choose(score,pool)
            out[f'shared53_{i}'],_=choose(score,pool[:,:53])
        if axis is not None:
            pts=t.cat([grid.expand(len(r),4,-1),axis['axis_path'].cuda().double()],2)
            sc=score(pts[...,None]*mask[:,None])
            if i==1: sc[:,:,32:64]=sc[:,:,:32]
            idx=sc.argmin(-1)
            out[f'axis_shared{i}']=pts.gather(2,idx[:,:,None]).squeeze(-1)
            out[f'axis_idx{i}']=idx
        m=[]
        for a in [phi.double(),Z,axis['random'].cuda().double() if axis else Z]:
            prefix=a if a.ndim==3 else a[:,None,:]
            c=prefix*(1-mask)+phi.double()[:,None,:]*mask
            m.append(score(c+pi*mask)-score(c))
        out[f'margin{i}']=t.stack(m,2)
        # Verify full quadratic on a held-out input directly.
        u=real(rotate(r[:1].cdouble(),-phi[:1].double())).flatten()
        assert (u-t.stack([phi[0].double().cos(),phi[0].double().sin()],-1).flatten()@b[0]).abs().max()<1e-10
        center=mu*0 if i in (1,4) else mu
        direct=-(u@mu) if P is None else .5*((u-center)@P@(u-center)-center@P@center)
        assert abs(float(direct-score(phi.double())[0]))<1e-8
    return out

@t.no_grad()
def main():
    train=load(SWIN_DATA/'train.pt')
    for db in DB:
        params=fit(train,db)
        for name in SIZES:
            data=load(SWIN_DATA/f'{name}.pt')
            assert data['ids']==train['ids']
            r,s,phi,x=get(name,db,data)
            def maybe(k):
                dst=file(k,name,db)
                return load(dst) if dst.exists() else None
            out=run(r,phi,params,maybe('base'),maybe('axis'))
            mu,_=fit_mu(train,db)
            direct=(r*pack(mu).conj()).flatten(2).sum(2).angle()
            assert (direct-out['direct']).cos().min()>.999999
            log(name,db,[(k,float(((v-phi).cos()>0).double().mean()),float(((2*(v-phi)).cos()>math.cos(pi/9)).double().mean())) for k,v in out.items() if k.startswith('est')])
            save(file('low',name,db),**out,audit=params[2])
        del params
if __name__=='__main__':main()
