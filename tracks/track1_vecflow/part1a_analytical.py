"""Oracle flow, exact posterior sampling and hybrid sample/flow witnesses (CPU, float64)."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, ndtr
from tier12_common import atomic_json_dump

N,D,SEED=65536,8,39801
MU,SIG=.4,.8
# Same geometric paths as t=t0(1-s)^a, reparameterized to remove square-root singularities.
PATHS={'CleanFirst':[(8,1)],'Linear':[(1,1)],'NoisyFirst':[(1,8)],
       'CleanSequential':[(1,0),(0,1)],'NoisySequential':[(0,1),(1,0)]}
ORDERS=['Clean','Noisy']

def path(t,p,s):
    return t*(1-s)**p,-t*p*(1-s)**np.maximum(p-1,0)

def gaussian(t,rho):
    """Linear maps from independent inputs [x (correlated), eps, posterior innovations]."""
    C=np.array([[1.,rho],[rho,1.]])
    I=np.eye(2)
    T=np.diag(t)
    A=I-T
    V=A@C@A+T@T
    H=C@A@np.linalg.inv(V)
    R=C-H@A@C
    Z=np.column_stack([A,T,np.zeros((2,2))])
    X=np.eye(2,6)
    P=np.eye(6)
    P[:2,:2]=C
    q=np.ones(2)
    mats={}
    for label,pieces in PATHS.items():
        F=I
        start=t.copy()
        for piece in pieces:
            p=np.array(piece)
            def rhs(s,f):
                u,du=path(start,p,s)
                a,b=np.diag(1-u),np.diag(u)
                M=(b-C@a)@np.linalg.inv(a@C@a+b@b)
                return (du[:,None]*(M@f.reshape(2,2))).ravel()
            sol=solve_ivp(rhs,[0,1],F.ravel(),method='DOP853',atol=1e-14,rtol=1e-12)
            assert sol.success
            F=sol.y[:,-1].reshape(2,2)
            start*=1-p.clip(0,1)
        mats[label]=F@Z
    for i,order in enumerate(ORDERS):
        j=1-i
        ix=[i,j]
        L=np.linalg.cholesky(R[np.ix_(ix,ix)])
        B=H@Z
        B[np.ix_(ix,[i+4,j+4])]=L
        mats['SampleBoth'+order]=B
        # Conditional probability flow on the second coordinate given sampled first.
        v=1-rho*rho
        k=np.sqrt(v/(v*(1-t[j])**2+t[j]**2))
        W=B.copy()
        W[j]=rho*B[i]+k*(Z[j]-(1-t[j])*rho*B[i])
        mats['SampleThenFlow'+order]=W
    def mse(a):
        return np.trace(a@P@a.T)/2
    out={}
    for key,B in mats.items():
        Vb=B@P@B.T
        corr=q@B@P@X.T@q/np.sqrt((q@C@q)*(q@Vb@q))
        discrepancy=np.linalg.norm(Vb-C,'fro')
        assert discrepancy<1e-9
        out[key]=dict(mse=mse(B-X),cov_fro=discrepancy,
                      sign_accuracy=.5+np.arcsin(corr)/np.pi,map=B.tolist())
    assert abs(out['SampleBothClean']['mse']-np.trace(R))<1e-12
    return dict(rho=rho,methods=out,order=order_comparisons(mats,mse),
                posterior_mean_mse=np.trace(R)/2)

def order_comparisons(mats,mse):
    return {k:float(mse(mats[a]-mats[b])) for k,a,b in [
        ('power','CleanFirst','NoisyFirst'),('sequential','CleanSequential','NoisySequential'),
        ('sample_both','SampleBothClean','SampleBothNoisy'),
        ('sample_then_flow','SampleThenFlowClean','SampleThenFlowNoisy')]}

def scale(t):
    return np.sqrt((SIG*(1-t))**2+t**2)

def signal(t):
    return MU*np.sqrt(D)*(1-t)/scale(t)

def flow(z,t,pieces,steps):
    # Only the two projections onto the class direction evolve in whitened coordinates.
    w=z/scale(t)[:,None]
    base=w.sum(2)/np.sqrt(D)
    a,b=base.T.copy()
    start=t.copy()
    for piece in pieces:
        p=np.array(piece)
        def slope(s):
            u,du=path(start,p,s)
            lam=signal(u)
            dl=-MU*np.sqrt(D)*u*du/scale(u)**3
            return (*lam,*dl)
        def field(x,y,par):
            l,r,dl,dr=par
            f=np.tanh(l*x+r*y)
            return f*dl,f*dr
        h=1/steps
        for i in range(steps):
            mid=slope((i+.5)*h)
            ax,bx=field(a,b,slope(i*h))
            ay,by=field(a+h*.5*ax,b+h*.5*bx,mid)
            az,bz=field(a+h*.5*ay,b+h*.5*by,mid)
            au,bu=field(a+h*az,b+h*bz,slope((i+1)*h))
            a=a+h/6*(ax+2*ay+2*az+au)
            b=b+h/6*(bx+2*by+2*bz+bu)
        start*=1-p.clip(0,1)
    return SIG*(w+(np.stack([a,b],1)-base)[:,:,None]/np.sqrt(D))

def mix_cdf(w,l,p):
    return p*ndtr(w-l)+(1-p)*ndtr(w+l)

def sample(z,t,i,uniform,innov):
    j=1-i
    times=t.copy()
    state=z.copy()
    hybrid=None
    for g in [i,j]:
        u=times[g]
        logits=MU*(1-times)/scale(times)**2
        if g==j:
            # Invert the one-dimensional conditional mixture CDF. The orthogonal
            # Gaussian directions are constant after division by scale.
            prob=expit(2*logits[i]*state[:,i].sum(1))
            w=z[:,g]/scale(u)
            b=w.sum(1)/np.sqrt(D)
            target=mix_cdf(b,signal(u),prob)
            low,high=b-4,b+4
            for _ in range(48):
                mid=(low+high)*.5
                left=mix_cdf(mid,signal(0),prob)<target
                low,high=np.where(left,mid,low),np.where(left,high,mid)
            hybrid=state.copy()
            hybrid[:,g]=SIG*(w+((mid-b)/np.sqrt(D))[:,None])
        pr=expit(2*(state.sum(2)@logits))
        mode=np.where(uniform[:,g]<pr,1.,-1.)
        state[:,g]=((1-u)*SIG**2*z[:,g]+u**2*MU*mode[:,None])/scale(u)**2
        state[:,g]+=SIG*u/scale(u)*innov[:,g]
        times[g]=0.
    return state,hybrid

def mixture(t):
    rng=np.random.default_rng(SEED)
    c=rng.choice([-1.,1.],size=N)
    x=MU*c[:,None,None]+SIG*rng.standard_normal((N,2,D))
    e=rng.standard_normal(x.shape)
    z=(1-t[:,None])*x+t[:,None]*e
    assert np.allclose(z,(1-t[:,None])*(x+e*(t/(1-t))[:,None]))
    uniform,innov=rng.random((N,2)),rng.standard_normal(x.shape)
    methods={}
    check={}
    for label,pieces in PATHS.items():
        methods[label]=flow(z,t,pieces,128)
        delta=flow(z[:2048],t,pieces,256)-methods[label][:2048]
        check[label]=np.abs(delta).max()
    assert max(check.values())<1e-4
    for i,order in enumerate(ORDERS):
        methods['SampleBoth'+order],methods['SampleThenFlow'+order]=sample(z,t,i,uniform,innov)
    v=rng.standard_normal((13,2*D))
    v=np.vstack([np.ones(2*D),np.repeat(np.eye(2),D,axis=1),v])
    v/=np.linalg.norm(v,axis=1)[:,None]
    C=SIG**2*np.eye(2*D)+MU**2
    def measures(a):
        flat=a.reshape(N,-1)
        f=mix_cdf(np.sort(flat@v.T,axis=0)/SIG,MU*v.sum(1)/SIG,.5)
        ks=(np.abs(f-((np.arange(N)+.5)/N)[:,None]).max(0)+.5/N)
        d=((x-a)**2).mean((1,2))
        return dict(mse=d.mean(),mse_se=d.std(ddof=1)/np.sqrt(N),
                    mode_accuracy=(np.sign(flat.sum(1))==c).mean(),
                    ks_mean=ks.mean(),ks_max=ks.max(),cov_fro=np.linalg.norm(np.cov(flat.T)-C))
    diffs={}
    for key,a,b in [('power','CleanFirst','NoisyFirst'),('sequential','CleanSequential','NoisySequential'),
                    ('sample_both','SampleBothClean','SampleBothNoisy'),
                    ('sample_then_flow','SampleThenFlowClean','SampleThenFlowNoisy')]:
        d=(((methods[a]-x)**2-(methods[b]-x)**2)).mean((1,2))
        sign=lambda o:(np.sign(o.sum((1,2)))==c).astype(float)
        acc=sign(methods[a])-sign(methods[b])
        diffs[key]=dict(mse_delta=d.mean(),mse_se=d.std(ddof=1)/np.sqrt(N),
                        acc_delta=acc.mean(),acc_se=acc.std(ddof=1)/np.sqrt(N))
    return dict(methods={k:measures(a) for k,a in methods.items()},source_mc=measures(x),
                order=order_comparisons(methods,lambda d:np.mean(d*d)),clean_minus_noisy=diffs,
                refinement_max=check)

def main():
    out=dict(seed=SEED,n=N,block_dim=D,mu=MU,sigma_s=SIG,profiles={})
    for db in [(6,-6),(12,-6)]:
        t=1/(1+10**(np.array(db)/20))
        g=[gaussian(t,r) for r in [0.,.5,.85]]
        m=mixture(t)
        out['profiles'][str(db)]=dict(snr_db=db,t0=t.tolist(),gaussian=g,mixture=m)
        print(db,m['clean_minus_noisy'],m['refinement_max'])
    atomic_json_dump(out,Path(__file__).with_name('analytical.json'))

if __name__=='__main__': main()
