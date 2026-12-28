"""Physical interventions. No fitting or hyperparameter selection."""
import numpy as np
from scipy.linalg import qr

if __package__:
    from . import codec as c
    from . import eos80 as e
    from .profiles import SEED
else:
    import codec as c
    import eos80 as e
    from profiles import SEED

LAM=np.arange(5)/4

def rms(x,axis=-1):
    return np.sqrt(np.mean(x*x,axis=axis))

def isopycnal(y,f):
    r=e.tasks(y)[0]
    t=y[100:]
    guess=e.inverse(c.condition(r,f),f["ref"])[100:]
    # Project infeasible conditional temperatures back along the path to truth.
    valid=lambda u:(e.sigma(2.,u)<=r)&(e.sigma(42.,u)>=r)
    bad=~valid(guess)
    if bad.any():
        left,right=t.copy(),guess.copy()
        for _ in range(50):
            z=(left+right)/2
            ok=valid(z)
            left,right=np.where(ok,z,left),np.where(ok,right,z)
        guess=np.where(bad,left,guess)
    th=guess+LAM[:,None]*(t-guess)
    states=e.join(c.salinity(th,r),th)
    rr,cc=e.tasks(states)
    return np.max(abs(rr-r)),cc,int(bad.sum())

def iso_svd(y,cov,f):
    """Whiten the *joint* 4950-query covariance on its numerical range.
    QR retains its action on the physical column space without a 4950-square array."""
    x=e.coordinates(y,f["ref"])
    rows=np.arange(len(e.I))[:,None]
    j=np.zeros((len(e.I),200))
    j[rows,e.IDX]=e.jacobian(y)
    R=qr(j,mode="r",check_finite=False)[0][:200]
    val,vec=np.linalg.eigh(cov)
    u,s,_=np.linalg.svd((R@vec)*np.sqrt(np.maximum(val,0)))
    active=s>s[0]*max(j.shape)*np.finfo(float).eps
    whitening=(u[:,active]/s[active]).T
    gs,gt=e.grad(*e.split(y))
    a,b=f["ref"][2:]
    tangent=np.vstack((np.diag(-gt/(a*gs-b*gt)),np.diag(gs/(a*gs-b*gt))))
    modes=c.DCT[1:]
    dirs=tangent@modes.T
    white=whitening@R@dirs
    weighted=white*f["iso_scale"]
    sv=np.linalg.svd(weighted,compute_uv=False)
    unit=np.linalg.svd(white,compute_uv=False)
    # Symmetric nonlinear check on every isopycnal mode.
    h=1e-4
    step=e.join(np.zeros_like(modes),modes)*h
    yp=e.inverse(x+step,f["ref"])
    ym=e.inverse(x-step,f["ref"])
    rp,cp=e.tasks(yp)
    rm,cm=e.tasks(ym)
    fd=(cp-cm).T/(2*h)
    jac=j@dirs
    error=np.linalg.norm(fd-jac)/np.linalg.norm(jac)
    bands=[np.linalg.svd(weighted[:,l:h],compute_uv=False) for l,h in [(0,8),(8,32),(32,99)]]
    return dict(sv=sv,unit=unit,rank=(sv>1).sum(),noise_rank=active.sum(),
                bands=np.array([(v>1).sum() for v in bands]),fd=error,
                drift=max(abs(rp-x[:100]).max(),abs(rm-x[:100]).max()))

def linear(y,ref):
    s0,t0,a,b=ref
    s,t=e.split(y)
    def lin(s,t):
        return a*(t0-t)+b*(s-s0)
    return lin(e.midpoint(s),e.midpoint(t))-e.midpoint(lin(s,t))

def physical(i,y,cov,hats,f):
    rng=np.random.default_rng(SEED+i)
    r,mix=e.tasks(y)
    sr,sc=e.noise_floors(y,cov)
    drift,cc,projected=isopycnal(y,f)
    lb=np.sum((cc[-1]-cc[0])**2)/4
    # Both members supply exactly the same r to B01/B02.
    guesses=e.tasks(hats[:,1:3])[1]
    err=.5*np.sum((guesses-cc[-1])**2+(guesses-cc[0])**2,axis=-1)
    assert err.min()>=lb-1e-12
    perm=rng.permutation(100)
    yp=e.join(y[:100][perm],y[100:][perm])
    cp=e.tasks(yp)[1]
    assert np.array_equal(np.sort(cp),np.sort(mix))
    v,u=np.linalg.eigh(cov)
    perturb=(rng.normal(size=(128,200))*np.sqrt(np.maximum(v,0)))@u.T
    rn,cn=e.tasks(y+perturb)
    targets=e.tasks(hats[1,[2,9,11]])[1]
    errors=np.array([rms(cn-target) for target in targets])
    n1=linear(y,f["ref"])
    linear_errors=rms(linear(hats,f["ref"])-n1)
    return dict(sigma_r_inst=rms(sr),sigma_C_inst=rms(sc),C_rms=rms(mix),
                quadratic_L2=e.quadratic_error(y),I1_drift=drift,I1_bound=lb,
                I1_errors=err,I1_projection=projected,I1_change=rms(cc-cc[0]),
                I3_change=rms(cp-mix),I3_multiset_max=abs(np.sort(cp)-np.sort(mix)).max(),
                N1_abs=max(abs(n1).max(),linear_errors.max()),
                N1_gain=abs(linear_errors[:,2,None]-linear_errors).max(),
                N2_r=rms(rn-r,None),N2_C=rms(cn-mix,None),
                N2_delta=np.array([(errors[0]-errors[1]).mean(),(errors[1]-errors[2]).mean()]),
                **iso_svd(y,cov,f))
