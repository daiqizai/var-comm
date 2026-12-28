"""All resampling uses independent templates or complete sender dyads."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

R=2000
def weights(n):
    return np.random.default_rng(4096+n).multinomial(n,np.full(n,1/n),R)/n

def ci(v):
    return np.quantile(v,[.025,.975]).tolist()

def interval(x,w):
    return dict(value=float(x.mean()),ci95=ci(w@x))

def logistic(X,y):
    # Standardized solves keep tiny, weak evidence axes numerically stable.
    scale=np.sqrt((X*X).mean(0))
    scale[scale<1e-14]=1
    U=X/scale
    def f(b):
        z=U@b
        return np.mean(np.logaddexp(0,z)-y*z),U.T@(expit(z)-y)/len(y)
    res=minimize(f,np.zeros(X.shape[1]),jac=True,method='BFGS',tol=1e-10)
    if np.linalg.norm(res.jac)>1e-6: raise ArithmeticError(res)
    return res.x/scale

def features(score,seeds):
    n=len(score)
    u=score[:,1:,2].reshape(n,2,3)
    X=np.c_[np.ones(360),u[:60].ravel()]
    intercept,gain=logistic(X,np.tile(np.repeat([0.,1.],3),60))
    # Context contrasts use only pure noise, matched to the same neutral draw.
    delta=score[:,0]-score[:,0,2:3]
    domain=seeds%6
    table=np.stack([delta[:60][domain[:60]==d].mean(0) for d in range(6)])
    a=gain*table[domain]
    t=gain*u+intercept
    return a,t,dict(gain=gain,intercept=intercept,noise_contrast=table.tolist(),
                    a_by_domain=(gain*table).tolist(),
                    half_neutral_shift_fit=((t[:60,1]-t[:60,0]).mean(0)/2).tolist(),
                    half_neutral_shift_test=((t[60:,1]-t[60:,0]).mean(0)/2).tolist())

def designs(a,t):
    one=np.ones(len(a))
    return {'Global-Temp-Scaling':np.c_[one,a+t],'Prior-Only':np.c_[one,a],
            'Evidence-Only':np.c_[one,t],'Separate-Alpha-Beta':np.c_[one,a,t],
            'Rich-Nonlinear-Calib':np.c_[one,a,t,a*a,t*t,a*t]}

def fit_boot(X,y,b):
    """Batch Newton refits conditional on the fixed measurement axes."""
    dim=len(b)
    scale=np.sqrt((X**2).mean(0))
    scale[scale==0]=1
    U=X/scale
    outer=(U[:,:,None]*U[:,None,:]).reshape(len(y),-1)
    fits=[]
    for block in np.array_split(weights(60),20):
        w=block.repeat(len(y)//60,axis=1)
        co=np.tile(b*scale,(len(w),1))
        for _ in range(14):
            p=expit(co@U.T)
            grad=((p-y)*w)@U
            h=((p*(1-p)*w)@outer).reshape(-1,dim,dim)
            step=np.linalg.solve(h+np.eye(dim)*1e-10,grad[:,:,None])[:,:,0]
            co-=step
            if abs(step).max()<1e-8: break
        if abs(step).max()>1e-5: raise ArithmeticError('bootstrap failed')
        fits.append(co/scale)
    return np.vstack(fits)

def metrics(logit,y,n):
    p=expit(logit)
    signed=np.sign(logit)
    hit=.5+signed*(y-.5)
    errors={'NLL':np.logaddexp(0,logit)-y*logit,'Brier':(p-y)**2,'accuracy':hit}
    w=weights(n)
    values={k:interval(arr.reshape(n,-1).mean(1),w) for k,arr in errors.items()}
    bins=np.minimum(9,(10*p).astype(int))
    gaps=np.stack([((p-y)*(bins==i)).reshape(n,-1).mean(1) for i in range(10)],1)
    values['ECE']=dict(value=np.abs(gaps.mean(0)).sum(),ci95=ci(np.abs(w@gaps).sum(1)))
    return values,errors['NLL'].reshape(n,-1).mean(1)

def evaluate(df,target,prefix):
    tr=1800
    n=(len(df)-tr)//30
    y=df[target].to_numpy()
    a,t=df.a.to_numpy(),df.t.to_numpy()
    result={}
    losses={}
    models={}
    for name,X in {'Raw-Unscaled-Logit':None,**designs(a,t)}.items():
        if X is None:
            z=df.raw.to_numpy()
            b=np.array([])
        else:
            b=logistic(X[:tr],y[:tr])
            z=X@b
        df[prefix+name]=z
        summary,losses[name]=metrics(z[tr:],y[tr:],n)
        models[name]=b
        result[name]={'coefficients':b.tolist(),**summary}
    base=losses['Global-Temp-Scaling']
    diff=base-losses['Separate-Alpha-Beta']
    w=weights(n)
    gain=diff.mean()/base.mean()
    X=np.c_[np.ones(tr),a[:tr],t[:tr]]
    b=models['Separate-Alpha-Beta']
    boot=fit_boot(X,y[:tr],b)
    gap=ci(boot[:,1]-boot[:,2])
    slopes={k:dict(value=b[j],ci95=ci(boot[:,j])) for j,k in enumerate(['intercept','alpha','beta'])}
    slopes['alpha_minus_beta']=dict(value=b[1]-b[2],ci95=gap)
    stable=True
    checks={}
    for idx,key,levels in [(1,'k',3),(2,'m',5)]:
        by=[]
        for u in range(levels):
            mask=df[key].to_numpy()[:tr]==u
            xx,yy=X[mask],y[:tr][mask]
            if idx==2: xx=xx[:,[0,2]] if np.ptp(xx[:,1])<1e-13 else xx
            sub=logistic(xx,yy)
            j=1 if idx==1 else len(sub)-1
            reps=fit_boot(xx,yy,sub)[:,j]
            change=ci(reps-boot[:,idx])
            consistent=change[0]<=0<=change[1]
            stable &= consistent
            by.append(dict(level=u,value=sub[j],ci95=ci(reps),difference_vs_pooled_ci95=change,consistent=consistent))
        checks['alpha_by_SNR' if idx==1 else 'beta_by_context']=by
    distinct=bool(gap[0]>0 or gap[1]<0)
    return dict(metrics=result,slopes=slopes,interventions=checks,
                relative_NLL_reduction=dict(value=gain,ci95=ci((w@diff)/(w@base))),
                gates=dict(NLL_5=bool(gain>=.05),distinct=distinct,stable=stable,
                           joint=bool(gain>=.05 and distinct and stable))),models
