"""Independent recomputation of numerical checks from individual observations."""
from functools import lru_cache
import numpy as np
import torch
from summarize import (HERE,CACHE,RESULT,SPLITS,PROFILES,load,LIN,ONE,FOUR,KNOB,
                       NFE,ALIASES,PAIRS,METRICS)

def verify_oracle(a):
    for p in a['profiles'].values():
        gamma=10**(np.array(p['snr_db'])/10)
        np.testing.assert_allclose(p['t0'],1/(1+np.sqrt(gamma)))
        for g in p['gaussian']:
            rho=g['rho']
            cov=np.eye(6)
            cov[0,1]=cov[1,0]=rho
            C=cov[:2,:2]
            prior=np.eye(2,6)
            posterior=np.linalg.inv(np.linalg.inv(C)+np.diag(gamma))
            for k,row in g['methods'].items():
                A=np.array(row['map'])
                np.testing.assert_allclose(A@cov@A.T,C,atol=1e-9)
                risk=np.diag((A-prior)@cov@(A-prior).T).mean()
                np.testing.assert_allclose(row['mse'],risk)
                if k.startswith('SampleBoth'):
                    np.testing.assert_allclose(A[:,4:]@A[:,4:].T,posterior,atol=1e-10)
                    np.testing.assert_allclose(risk,posterior.trace())
            if not rho:
                assert max(g['order'][k] for k in ['power','sequential','sample_both'])<1e-16
        mix=p['mixture']
        assert max(mix['refinement_max'].values())<1e-5
        for row in mix['methods'].values():
            assert 0<=row['mode_accuracy']<=1 and 0<=row['ks_mean']<=row['ks_max']<.02

def source():
    x=torch.load(CACHE,map_location='cpu',weights_only=True)['test'].numpy().reshape(374,4,-1)
    draws=[]
    for i in range(len(x)):
        g=torch.Generator().manual_seed(820000+i)
        power=torch.empty(4).exponential_(generator=g)
        eps=torch.randn(6,16,16,16,generator=g)[0]
        draws.append((power.numpy(),eps.numpy().reshape(4,-1)))
    power,eps=map(np.stack,zip(*draws))
    return x,power,eps

def verify_channel(profile,row,x,power,eps):
    if isinstance(profile,int):
        gamma=power.astype(float)*10**(profile/10)
    else:
        gamma=np.tile(10**(np.array(profile)/10),(len(x),1))
    np.testing.assert_allclose(row['gamma'],gamma,rtol=4e-7)
    np.testing.assert_allclose(row['time'],1/(1+np.sqrt(gamma)),rtol=4e-7)
    gamma=gamma[:,:,None]
    linear=(gamma*x+np.sqrt(gamma)*eps)/(1+gamma)
    scores=row['metrics']
    assert scores.keys()==NFE.keys()
    np.testing.assert_allclose(scores[LIN]['latent_mse'],((linear-x)**2).mean((1,2)),atol=6e-7)
    for k,v in scores.items():
        assert v.keys()==set(METRICS)
        np.testing.assert_allclose(v['psnr'],-10*np.log10(v['rgb_mse']),atol=5e-6)
        for m in ['ssim','ms_ssim','dinov2_cos']:
            assert np.abs(v[m]).max()<=1.0001
        for m in ['latent_power','rgb_mse','latent_mse','lpips_alex']:
            assert np.min(v[m])>=0
    # A squared Euclidean norm evaluated on a line is a quadratic.
    for m in ['latent_power','latent_mse']:
        a,b,c,d=[np.array(scores[k][m]) for k in [ONE,KNOB+'0.5',KNOB+'0.75',FOUR]]
        np.testing.assert_allclose(c,-.125*a+.75*b+.375*d,atol=1e-6)
    return {k:np.array([v[m] for m in METRICS]) for k,v in scores.items()}

@lru_cache(None)
def bootstrap_weights(n):
    ids=np.random.default_rng(42).integers(n,size=(3000,n))
    return np.array([np.bincount(i,minlength=n) for i in ids])/n

def verify_summary(summary,values,orders,diag,controls):
    start=0
    nci=0
    for name,n in [*SPLITS.items(),('Pooled374',374)]:
        if name=='Pooled374':
            start=0
        ix=slice(start,start+n)
        start+=n
        r=summary[name]
        assert r['n']==n
        for k in [*NFE,*ALIASES]:
            arr=values[ALIASES.get(k,k)][:,ix]
            np.testing.assert_allclose([r['means'][k][m] for m in METRICS],arr.mean(1),atol=1e-12)
        expected=[]
        reported=[]
        for a,b in PAIRS:
            for j,m in enumerate(METRICS[:7]):
                expected.append(values[a][j,ix]-values[b][j,ix])
                reported.append(r['paired'][a+' minus '+b][m])
        for key,arr in orders.items():
            expected.append(arr[ix])
            reported.append(r['clean_noisy_latent_distance_mse'][key])
        if diag:
            for key,arr in controls.items():
                expected.append(arr[ix])
                reported.append(diag[name][key])
        vals=np.stack(expected).T
        np.testing.assert_allclose([v['delta'] for v in reported],vals.mean(0),atol=1e-11)
        intervals=np.quantile(bootstrap_weights(n)@vals,[.025,.975],axis=0).T
        np.testing.assert_allclose([v['ci95'] for v in reported],intervals,atol=1e-11)
        nci+=len(reported)
    return nci

def main():
    result=load(RESULT)
    verify_oracle(result['part1a'])
    b=result['part1b']
    obs=source()
    profiles={}
    orders={}
    checks={}
    for key,profile in PROFILES.items():
        row=b['per_image'][key]
        assert row==load(HERE/'cache'/(key+'.json'))
        profiles[key]=verify_channel(profile,row,*obs)
        orders[key]={k:np.array(v) for k,v in row['order_mse'].items()}
        checks[key]={k:np.array(v) for k,v in b['diagnostic']['profiles'][key].items()}
    for group in [profiles,orders,checks]:
        for label,keys in [('All_average',list(PROFILES)),('Rayleigh_average',list(PROFILES)[:4])]:
            group[label]={k:sum(group[q][k] for q in keys)/len(keys) for k in group[keys[0]]}
    nci=sum(verify_summary(b['summary'][key],values,orders[key],
                           b['diagnostic']['summary'][key],checks[key]) for key,values in profiles.items())
    assert (HERE/'report.md').stat().st_size>5000
    print('Verified',len(PROFILES)*374*len(NFE),'image outputs and',nci,'bootstrap intervals')

if __name__=='__main__': main()
