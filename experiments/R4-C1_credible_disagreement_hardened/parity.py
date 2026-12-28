"""Sufficient statistics of R3 reconstructed solely from permitted aggregate tables."""
from seal import *
import numpy as np
from scipy.stats import binom
from math import comb
import csv
P=np.array([.48,.44,.38,.30,.20,.10,.02])
def loadref(name):
    obj={}
    path=R3/(name+'.py')
    exec(compile(path.read_text(),str(path),'exec'),obj)
    return obj

def recover(rate,gain,acc,N):
    # Relative to local decision, columns are agreeing and disagreeing TX.
    # At .38 and .30 all disagreeing majorities defer, at .48 only
    # first local class and unanimous opposition, .44 adds the other
    # unanimous cell and first-class 2:1 opposition. Verify all inferred
    # regimes independently against both budgets, including unused states.
    p=P;q=1-p
    def linear(y):
        a,b=np.linalg.solve(np.stack([p**3+3*p*p*q,q**3+3*q*q*p],1)[2:4],y[2:4])
        u=np.linalg.solve([[p[0]**3,q[0]**3],[3*p[1]**2*q[1],3*q[1]**2*p[1]]],
                          [y[0],y[1]-p[1]**3*a-q[1]**3*b])
        return np.rint(N*np.array([u,[a,b]-u]))
    z=linear(rate)
    g=linear(gain+.22*rate)
    d=np.rint(N*np.linalg.solve(np.stack([p**3,q**3],1)[3:5],acc[3:5]))
    # d = 2*local errors - population. The .02 weak-majority
    # deferral isolates one class with likelihood ratio 49.
    candidates=[]
    for b in range(-int(z[0,1]),int(z[0,1])+1):
        a=round((g[0]-.22*z[0])@[1,49]-(gain[-1]-acc[-1])*N/.001176-49*b)
        e=(z+np.array([[a,b],d-[a,b]]))/2
        v=e-g
        if (e==e.round()).all() and (np.minimum(e,v)>=0).all() and (np.maximum(e,v)<=z).all():
            candidates.append(np.stack([z,e,v],2))
    assert len(candidates)==1
    return candidates[0]

def table(count,n):
    # costs relative to just using the local sign
    z,e,v=count.transpose(2,0,1)/count[:,:,0].sum()
    chan=np.array([[[comb(n,h)*p**j*(1-p)**(n-j) for j in [h,n-h]] for h in range(n+1)] for p in P])
    return np.stack([np.einsum('shx,lx->slh',chan,a) for a in [e,z-e,v+.22*z,z]],-1).reshape(7,-1,4)

def play(hist,cal,dev):
    # hist includes the state prior and history probabilities
    actions=(hist@cal[:,:,:3].reshape(7,-1)).reshape(len(hist),-1,3).argmin(-1)
    return sum(np.sum(hist[:,j,None]*dev[j][np.arange(actions.shape[1]),actions]) for j in range(7))

def audit():
    theory=loadref('theory')
    ref=theory['audit']()
    assert ref['passed']
    pol=loadref('policy')
    s=json.load(open(R3/'summary.json'))
    assert np.array_equal(P,pol['P'])
    sel=s['selection']
    ar=s['results']['balanced']
    c=recover(*[np.array(sel[k])[0] for k in ['cal_rates','cal_risk_gain','cal_accuracy_gain']],4499)
    b=ar['3']['real']['by_state']
    base=np.array(b['Local-Only'])[:,2]
    d=recover(np.array(b['Channel-Aware'])[:,0],base-np.array(b['Channel-Aware'])[:,2],
              base-np.array(b['Unverified-Bayes'])[:,1],3000)
    np.savetxt('archive_counts.csv',np.vstack([c.reshape(-1,3),d.reshape(-1,3)]),fmt='%d',
               delimiter=',',header='population,local_errors,verifier_errors',comments='')
    rows=[]; err=[ref['max_abs_error']]; mc=[]; result=[]
    rng=np.random.default_rng(20261228)
    for i,n in enumerate([3,5]):
        cal,dev=table(c,n),table(d,n)
        for p in theory['STATES']:
            pair=(0,2**n-1)
            values=theory['reference'](n,n,[p])
            orig=theory['enumerate_words'](n,pair,[p])
            for j,m in enumerate(['unverified','rate','risk']):
                rows.append([n,p/100,'analytic_'+m,float(values[j]),orig[j]])
        for tag,A in [('cal',cal),('dev',dev)]:
            acts=cal[:,:,:3].argmin(-1)
            risk=np.take_along_axis(A,acts[:,:,None],axis=2).sum((1,2))
            rate=(A[:,:,3]*(acts==2)).sum(1)
            local=A[:,:,0].sum(1)
            immediate=np.take_along_axis(A,cal[:,:,:2].argmin(-1)[:,:,None],axis=2).sum((1,2))
            b=ar[str(n)]['real']['by_state']
            want=[sel[k][i] for k in ['cal_rates','cal_risk_gain','cal_accuracy_gain']] if tag=='cal' else [
                np.array(b['Channel-Aware'])[:,0],base-np.array(b['Channel-Aware'])[:,2],base-np.array(b['Unverified-Bayes'])[:,1]]
            for m,x,y in zip(['rate','gain','immediate'],[rate,local-risk,local-immediate],want):
                rows.extend([n,p,tag+'_'+m,a,z] for p,a,z in zip(P,x,y))
        aware=risk.mean()
        u=P**n+(1-P)**n
        assert np.max(abs(pol['channel'](n)[0][:,:,[0,-1]].sum(-1)-u[:,None]))<1e-13
        history=np.ones((1,7))/7
        pilots=binom.pmf(np.arange(17)[:,None],16,P)
        total=paid=0
        for t in range(200):
            direct=binom.pmf(np.arange(t+1)[:,None],t,u)/7
            err.append(abs(history-direct).max())
            total+=play(history,cal,dev)
            if t<50:paid+=play((history[:,None]*pilots).reshape(-1,7),cal,dev)
            if t+1 in (1,10,50,200):
                L=t+1
                attack=[[.005007,.003829,.002661,.001750],[.005172,.003257,.002154,.001204]][i][[1,10,50,200].index(L)]
                result.append([n,L,total/L-aware,attack,(total-paid)/L if L==50 else 0,[.000780,.000625][i] if L==50 else 0])
                if L==50:
                    j=rng.integers(7,size=100000)
                    t0=rng.integers(50,size=len(j))
                    k=rng.binomial(t0,u[j])
                    h=binom.pmf(k[:,None],t0[:,None],u)
                    a=(h@cal[:,:,:3].reshape(7,-1)).reshape(len(j),-1,3).argmin(-1)
                    y=dev[j[:,None],np.arange(a.shape[1]),a].sum(1)
                    mc.append([n,y.mean(),total/L,y.std()/np.sqrt(len(y))])
            history=np.pad(history*(1-u),((0,1),(0,0)))+np.pad(history*u,((1,0),(0,0)))
    for file,head,items in [('parity','n,p,metric,actual,reference',rows),
                           ('attack','n,L,advantage,review,pilot_gain_50,review_pilot',result),
                           ('mc','n,estimate,exact,se',mc)]:
        with open(file+'.csv','w') as f:
            w=csv.writer(f);w.writerow(head.split(','));w.writerows(items)
    err.extend(abs(a-z) for *_,a,z in rows)
    assert max(err)<1e-12 and all(abs(x-y)<5*se for n,x,y,se in mc)
    assert all(max(abs(a-b),abs(c-d))<5.00001e-7 for n,l,a,b,c,d in result),result
    return dict(max_abs_error=max(err),archive=result,mc=mc,theory=ref)
