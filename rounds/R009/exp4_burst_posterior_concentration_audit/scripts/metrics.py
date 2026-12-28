from collections import Counter
import numpy as np
from data import CHANNELS,fronts


def matches(ref,pred,tol=0,peak=True):
    # Starts of distinct runs are at least two hours apart. Greedy earliest
    # feasible matching is maximum-cardinality for tolerance <= 1.
    available = list(pred)
    errors = []
    for a,d,p in ref:
        for i,(b,e,q) in enumerate(available):
            if abs(a-b)<=tol and abs(a+d-b-e)<=tol and (not peak or p==q):
                errors.append(abs(a-b))
                available.pop(i)
                break
    return len(errors),sum(errors)


def score(x,ref,front,rx,pred,fp):
    err = abs(rx-x)
    mae = err.mean(0)
    ex = np.maximum(abs(x.max(0)-rx.max(0)),abs(x.min(0)-rx.min(0)))
    tp,dt = matches(ref,pred,1)
    n,h = matches(ref,pred,1,False)
    r = Counter(windows=1,true=len(ref),pred=len(pred),exact=len(set(ref)&set(pred)),
                tol=tp,shift=dt,temporal=n,shift_time=h,
                onset=len(set(a for a,d,p in ref)&set(a for a,d,p in pred)),
                jump_true=int(front.sum()),jump_pred=int(fp.sum()),jump_tp=int((front&fp).sum()),
                facts_exact=int(ref==pred),front_exact=int(np.array_equal(front,fp)))
    for i,c in enumerate(CHANNELS):
        r['mae_'+c] = float(mae[i])
        r['extreme_'+c] = float(ex[i])
        r['linf_'+c] = float(err[:,i].max())
    return r


def ratio(a,b):
    return a/b if b else None


def reduce_metrics(c):
    w,t,p = c['windows'],c['true'],c['pred']
    r = {k:c[k] for k in ['windows','true','pred','exact','tol','temporal','onset','jump_true','jump_pred','jump_tp']}
    r.update({k:c[k]/w for k in c if k.startswith(('mae_','extreme_','linf_'))})
    for key in ('exact','tol','temporal','onset'):
        r['F1_'+key] = 2*c[key]/(t+p) if t+p else 1.
        r['deletion_'+key] = ratio(t-c[key],t)
        r['hallucination_'+key] = ratio(p-c[key],p)
    j = c['jump_true']+c['jump_pred']
    r['F1_front'] = 2*c['jump_tp']/j if j else 1.
    r['onset_mae_h'] = ratio(c['shift'],c['tol'])
    r['temporal_onset_mae_h'] = ratio(c['shift_time'],c['temporal'])
    for key in ('facts_exact','front_exact','coverage','list_length','side_ok','no_survivor',
                'L_coverage','survivors','received_hours','base_packets','side_packets',
                'wire_bytes','lost','summary_bytes','coverage_nonempty','nonempty'):
        r[key] = c[key]/w
    r['coverage_given_nonempty'] = ratio(c['coverage_nonempty'],c['nonempty'])
    return r


def paired(diff,draw):
    means = np.sort(diff[draw].mean(1))
    return dict(delta=float(diff.mean()),LCB_99375=float(means[124]),LCB_95=float(means[999]),
                LOO_min=float(((diff.sum()-diff)/(len(diff)-1)).min()))


def statistics(rows,seed):
    draw = np.random.default_rng(seed).integers(32,size=(20000,32))
    results = {}
    for channel in ['GE','iid']:
        group = [r for r in rows if r['budget']==512 and r['channel']==channel]
        def col(method,key):
            selected = sorted((r for r in group if r['method']==method),key=lambda r:r['station'])
            assert [r['station'] for r in selected]==list(range(32))
            return np.array([r[key] for r in selected])
        w = 'HSMM_List_LinearWitness_K1'
        s = 'Explicit_EventSummaryHeader_3xRS'
        metrics = ['F1_exact','F1_tol','F1_temporal','F1_onset','F1_front']+['mae_'+c for c in CHANNELS]
        out = {}
        for key in metrics:
            d = col(w,key)-col(s,key)
            out[key] = dict(witness_minus_summary=paired(d,draw),summary_minus_witness=paired(-d,draw))
        for name in ('Shuffled_Witness_Control','Base_DeltaZstd_RS_MAP','Explicit_JointSummary_RS'):
            out['F1_exact_vs_'+name] = paired(col(w,'F1_exact')-col(name,'F1_exact'),draw)
        out['witness_mae_no_worse'] = all(out['mae_'+c]['witness_minus_summary']['delta']<=0 for c in CHANNELS)
        diff = out['F1_exact']['witness_minus_summary']
        out['passes_F1'] = diff['LCB_99375']>.02
        out['summary_ties_or_wins'] = diff['delta']<=0
        results[channel]=out
    return results
