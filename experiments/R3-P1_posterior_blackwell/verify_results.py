"""Independent replay from local CSVs only. Does not import the experiment runner."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import xlogy

KEY = ['dataset','target','view','bins']
MET = ['agreement','brier','log','error']
CHAN = ['weak','strong','weak_prov','strong_prov']


def transition(pi,labels):
    mat = (labels[:,None]==labels)*pi
    z = mat.sum(1,keepdims=True)
    return np.divide(mat,z,out=np.broadcast_to(pi,mat.shape).copy(),where=z>0)


def scalar(table,p):
    y,s,t = np.indices(table.shape).reshape(3,-1)
    pi = table.ravel()/table.sum()
    A,B,U = [transition(pi,a) for a in (s,t,np.zeros_like(s))]
    def score(mat):
        pred = mat@y
        r = pred[None,:]
        true = y[:,None]
        prob = np.where(true==1,r,1-r)
        # Sum mass of matching labels directly so pure cells have exact zeros.
        exact = np.where(true==1,mat[:,y==1].sum(1),mat[:,y==0].sum(1))
        bits = -xlogy(mat,exact).sum(1)/np.log(2)
        losses = [(true==y[None,:]), (r-true)**2, -np.log2(prob.clip(1e-12,1-1e-12)),
                  np.where(abs(prob-.5)<1e-14,.5,prob<.5)]
        return np.column_stack([(a*mat).sum(1) for a in losses]),bits
    vals,bad = [],[]
    for branch in [U,B]:
        a,b = score(p*A+(1-p)*branch)
        vals.append(a)
        bad.append(b)
    for branch in [U,B]:
        a,b = score(A)
        c,d = score(branch)
        vals.append(p*a+(1-p)*c)
        bad.append(p*b+(1-p)*d)
    return np.hstack(vals),np.stack(bad,axis=1)


def bootstrap(frame,draw):
    # Recompute rendered mass by pushing held-out label counts through each
    # conditional renderer. This integrates in the opposite order to the runner.
    k = int(frame.bins.iloc[0])
    fold,y,s,t = frame[['fold','Y','S','T']].to_numpy().T
    code = np.ravel_multi_index((fold,y,s,t),(5,2,k,k))
    diff = []
    for block in np.array_split(draw,10):
        n = len(block)
        width = 10*k*k
        flat = code[block]+width*np.arange(n)[:,None]
        held = np.bincount(flat.ravel(),minlength=n*width).reshape(n,5,2,k,k)
        ref = held.sum(axis=1,keepdims=True)-held
        st = ref.sum(axis=2)
        def cond(axis):
            base = st.sum(axis=axis,keepdims=True)
            theta = ref[:,:,1].sum(axis=axis,keepdims=True)/base.clip(min=1)
            mass = held.sum(axis=axis,keepdims=True)
            out = mass*(st/base.clip(min=1))[:,:,None,:,:]
            if np.any(base==0):
                missing = (mass*(base==0)[:,:,None,:,:]).sum(axis=(-2,-1),keepdims=True)
                out += missing*(st/st.sum(axis=(-2,-1),keepdims=True))[:,:,None,:,:]
            return theta,out
        a,x = cond(-1)
        b,z = cond(-2)
        mu,w = cond((-2,-1))
        def risk(theta,total):
            n0,n1 = total[:,:,0],total[:,:,1]
            rate = ref[:,:,1]/st.clip(min=1)
            h = theta.clip(1e-12,1-1e-12)
            vals = [n1*rate+n0*(1-rate),n0*theta**2+n1*(1-theta)**2,
                    -(xlogy(n1,h)+xlogy(n0,(1-theta).clip(1e-12,1-1e-12)))/np.log(2),
                    np.where(abs(theta-.5)<1e-14,(n0+n1)/2,np.where(theta>.5,n0,n1))]
            return np.column_stack([r.sum(axis=(1,2,3))/len(frame) for r in vals])
        data = []
        for p in (.65,.75,.85):
            data.append(risk(p*a+(1-p)*b,p*x+(1-p)*z)-risk(p*a+(1-p)*mu,p*x+(1-p)*w))
        diff.append(np.stack(data,axis=1))
    return np.concatenate(diff)


def verify():
    lock = json.loads(Path('dev_lock.json').read_text())
    for name,sha in lock['artifacts'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    family = pd.read_csv('family_summary.csv',float_precision='round_trip').set_index(KEY+['p'])
    tables = pd.read_csv('decoder_tables.csv').set_index(KEY+['fold']).sort_index()
    df = pd.read_csv('per_unit_results.csv',dtype={'unit_id':str,'speaker':str},float_precision='round_trip')
    cols = [c+'_'+m for c in CHAN for m in MET]
    max_error = 0.
    clip = {d:np.zeros(4,int) for d in ['CLINC150','FSDD']}
    intervals = {}
    exact_log = []
    draw = np.random.default_rng(314160).integers(3100,size=(2000,3100))
    for key,grp in df.groupby(KEY,sort=False):
        dataset,target,view,k = key
        rows = grp[grp.p==.75]
        assert len(rows)==rows.unit_id.nunique()
        if dataset=='CLINC150':
            samples = bootstrap(rows,draw)
        for j,p in enumerate((.65,.75,.85)):
            z = grp[grp.p==p]
            assert np.array_equal(rows[['unit_id','fold','Y','S','T']],z[['unit_id','fold','Y','S','T']])
            entry = family.loc[key+(p,)]
            max_error = max(max_error,np.max(abs(z[cols].mean().values-entry[cols].values)))
            nonfinite = np.zeros(4,int)
            bit_sum = np.zeros(4)
            for fold,subset in z.groupby('fold'):
                table = tables.loc[key+(fold,),'count'].to_numpy().reshape(2,k,k)
                if dataset=='CLINC150':
                    comp = z[z.fold!=fold]
                    rec = np.zeros_like(table)
                    np.add.at(rec,tuple(comp[['Y','S','T']].to_numpy().T),1)
                    assert np.array_equal(rec,table)
                vals,bits = scalar(table,p)
                bad = np.isinf(bits)
                idx = np.ravel_multi_index(tuple(subset[['Y','S','T']].to_numpy().T),table.shape)
                bit_sum += bits[idx].sum(0)
                clip[dataset] += bad[idx].sum(0)
                nonfinite += bad[idx].sum(0)
                max_error = max(max_error,np.max(abs(vals[idx]-subset[cols].values)))
            rec = dict(zip(KEY,key),p=p)
            for c,nbad,bits in zip(CHAN,nonfinite,bit_sum):
                rec[c+'_zero_rows'] = nbad
                rec[c+'_unclipped_bits'] = bits/len(z)
                assert bool(nbad)==np.isinf(bits)
                if not nbad:
                    assert abs(bits/len(z)-entry[c+'_log'])<1e-11
            rec['unclipped_log_diff'] = rec['strong_unclipped_bits']-rec['weak_unclipped_bits']
            exact_log.append(rec)
            if dataset=='CLINC150':
                for m,values in zip(MET,samples[:,j].T):
                    prefix = m+'_diff'
                    theta = entry[prefix]
                    e = values-theta
                    raw = min(1.,2*(1+min(sum(e<=theta),sum(e>=theta)))/2001)
                    if np.max(abs(values))==0 and abs(theta)<1e-14:
                        raw=1.
                    intervals.setdefault((k,p,m),[]).append((raw,theta,e,entry))
    max_ci = 0.
    for (k,p,m),recs in intervals.items():
        key = m+'_diff_'
        adj = 0.
        for raw,theta,e,entry in sorted(recs,key=lambda a:a[0]):
            factor = sum(other[0]>=raw for other in recs)
            adj = min(1.,max(adj,raw*factor))
            assert abs(raw-entry[key+'p'])<1e-10 and abs(adj-entry[key+'holm_p'])<1e-10,(k,p,m,raw,entry[key+'p'])
            for name,den in [('holm',factor),('basic',1),('simultaneous',36)]:
                a,b = theta-np.quantile(e,[1-.025/den,.025/den])
                max_ci = max(max_ci,abs(a-entry[key+name+'_lo']),abs(b-entry[key+name+'_hi']))
    print('Maximum score error',max_error,'CI error',max_ci,'zero-probability rows',clip)
    assert max_error<1e-11 and max_ci<1e-11
    pd.DataFrame(exact_log).to_csv('unclipped_log_audit.csv',index=False)
    receipt = dict(verified_dev_lock_sha256=hashlib.sha256(Path('dev_lock.json').read_bytes()).hexdigest(),
                   rows=len(df),summary_rows=len(family),holm_tests=len(intervals)*36,
                   max_abs_score_error=max_error,max_abs_interval_error=max_ci,
                   zero_rows={d:dict(zip(CHAN,v.tolist())) for d,v in clip.items()})
    Path('verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('PASS',len(df),'unit rows,',len(family),'summaries,',len(intervals)*36,'Holm tests')


if __name__=='__main__':
    verify()
