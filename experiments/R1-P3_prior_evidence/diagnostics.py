"""Measurement checks and direct raw-score regression. No oracle predictors."""
import numpy as np
from statistics_p3 import weights,interval,ci

def axes_audit(df):
    n=len(df)//30
    def array(name):
        return df[name].to_numpy().reshape(n,2,3,5)
    t=array('t')[:,:,:,2]
    a=array('a')[:,0,0]
    zero=array('no_send')[:,0,0]
    intended=np.array([-1,-1,0,1,1])
    dom=array('domain')[:,0,0,0]
    answer={}
    for name,ix in [('fit',slice(None,60)),('held_out',slice(60,None))]:
        d=dom[ix]
        prior=zero[ix]-zero[ix,2:3]
        table=np.stack([prior[d==i].mean(0) for i in range(6)])
        w=weights(len(d))
        delta=(t[ix,1]-t[ix,0])/2
        mean=(t[ix,1]+t[ix,0])/2
        answer[name]=dict(
            measured_prior_by_domain=table.tolist(),
            directed_prior_cells_of_24=int((table*intended>0).sum()),
            ordered_domains_of_6=int((np.diff(table,axis=1)>0).all(1).sum()),
            template_context_shifts=[interval(col,w) for col in prior.T],
            matches_fit_direction_of_24=int((table*a[:6][np.argsort(dom[:6])]>0).sum()),
            neutral_half_difference=[interval(col,w) for col in delta.T],
            neutral_pair_midpoint_RMS=np.sqrt((mean**2).mean(0)).tolist(),
            neutral_correct_order=[interval((col>0).astype(float),w) for col in delta.T],
            channel_half_difference=[interval(col,w) for col in array('observed_pair_lambda')[ix,0,:,0].T],
            channel_midpoint_RMS=np.sqrt((array('oracle_pair_midpoint')[ix,0,:,0]**2).mean(0)).tolist())
    return answer

def raw_regression(df):
    # Linear projection onto independently isolated raw score components.
    n=len(df)//30
    t=df.raw.to_numpy().reshape(n,6,5)[:,:,2].ravel().repeat(5)
    domain=df.domain.to_numpy()
    delta=df.raw_zero.to_numpy().reshape(n,6,5)[:,0]
    delta=delta-delta[:,2:3]
    contrasts=np.stack([delta[:60][domain[:1800:30]==i].mean(0) for i in range(6)])
    a=contrasts[domain,df.m.to_numpy()]
    x=np.c_[np.ones(len(t)),a,t]
    y=df.raw.to_numpy()
    w=weights(60)
    def solve(X,Y):
        b=np.linalg.lstsq(X,Y,rcond=None)[0]
        gram=np.einsum('ni,nj->nij',X,X).reshape(60,-1,9).sum(1)
        xy=(X*Y[:,None]).reshape(60,-1,3).sum(1)
        boot=np.linalg.solve((w@gram).reshape(-1,3,3),(w@xy)[:,:,None])[:,:,0]
        return b,boot
    b,boot=solve(x[:1800],y[:1800])
    out={key:dict(value=b[j],ci95=ci(boot[:,j])) for j,key in enumerate(['intercept','alpha','beta'])}
    out['difference']=dict(value=b[1]-b[2],ci95=ci(boot[:,1]-boot[:,2]))
    out['held_out_R2']=1-((y[1800:]-x[1800:]@b)**2).mean()/y[1800:].var()
    for k,levels,j in [('k',3,1),('m',5,2)]:
        rows=[]
        for level in range(levels):
            mask=df[k].to_numpy()[:1800]==level
            X=x[:1800][mask]
            if k=='m' and level==2:
                # At neutral context the target and the measured evidence coincide.
                rows.append(dict(value=1.,ci95=[1.,1.],vs_pooled_ci95=ci(1-boot[:,j])))
                continue
            q,reps=solve(X,y[:1800][mask])
            rows.append(dict(value=q[j],ci95=ci(reps[:,j]),vs_pooled_ci95=ci(reps[:,j]-boot[:,j])))
        out['alpha_by_k' if j==1 else 'beta_by_m']=rows
    return out
