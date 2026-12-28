"""Exact channel marginalization, then paired resampling of equally weighted sources."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import codec as co
from data import CFG
from evaluate import OUT, METRICS, EVENTS, inputs, hashes, write_json, write_csv

HULL = 'Fixed_ConvexHull_LP'
CLASSIC = 'Classical_Adaptive_CoreSwitch'
ENERGY = CLASSIC+'_CausalEnvelope'
AI = 'Learned_GracefulMDC'
SHUFFLE = 'Shuffled_CSI_Control'
NF = len(co.FIXED)
METHODS = [*co.FIXED.values(),CLASSIC,ENERGY,AI,SHUFFLE]
COHORTS = ['impulsive_positive','stationary_negative_control']
B = CFG['bootstrap']
M = len(METRICS)


def read_csv(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def load():
    run = json.loads((OUT/'execution.json').read_text())
    assert hashes(inputs())==run['input_sha256']
    assert hashes([OUT/k for k in run['output_sha256']])==run['output_sha256']
    clips = read_csv('clip_lossless.csv')
    by_id = {c['clip']:i for i,c in enumerate(clips)}
    z = np.full((len(clips),len(co.MODES),3,M),np.nan)
    for row in read_csv('packet_events.csv'):
        ix = (by_id[row['clip']],co.MODES.index(int(row['mode'])),EVENTS.index(row['event']))
        assert np.isnan(z[ix]).all()
        z[ix] = [float(row[m]) for m in METRICS]
    assert np.isfinite(z).all() and np.allclose(z[...,0],z[...,5]+2*z[...,6])
    return clips,z,run


def expectation(z,el,eh):
    # Integrating out a random permutation preserves P(predicted H) even if el != eh.
    ph = (el+1-eh)/2
    def mix(lo,hi,a=el,b=eh):
        w = np.array([a,a,1-b])[:,None]
        y = (1-w)*z[:,co.MODES.index(lo)] + w*z[:,co.MODES.index(hi)]
        return (y*np.array([.25,.25,.5])[:,None]).sum(1)
    fixed = (z[:,:NF]*np.array([.25,.25,.5])[:,None]).sum(2)
    ada = np.stack([mix(co.CL,co.CH),mix(co.EL,co.EH),mix(co.AL,co.AH),
                    mix(co.AL,co.AH,ph,1-ph)],axis=1)
    if el==eh==.5:
        assert np.array_equal(ada[:,-2],ada[:,-1])
    return np.concatenate([fixed,ada],axis=1)


def hull(means):
    # Each metric is its own LP over a common distribution of fixed strategies.
    weights = []
    for cost in means[:NF].T:
        lp = linprog(cost,A_eq=np.ones((1,NF)),b_eq=[1],bounds=(0,1),method='highs')
        assert lp.success and abs(lp.fun-min(cost))<1e-8
        weights.append(lp.x)
    return np.array(weights)


def state_frontier(group,z,ix):
    """Weak/strong lower convex envelope at every fixed abscissa and midpoint."""
    a = np.stack([z[v,:NF].mean(0) for v in ix]).mean(0)
    rows = []
    for j,metric in enumerate(METRICS[:5]):
        weak,strong = a[:,:2,j].mean(1),a[:,2,j]
        knots = np.unique(weak)
        for bound in np.sort(np.r_[knots,(knots[:-1]+knots[1:])/2]):
            lp = linprog(strong,A_ub=weak[None],b_ub=[bound],A_eq=np.ones((1,NF)),
                         b_eq=[1],bounds=(0,1),method='highs')
            assert lp.success and weak @ lp.x <= bound + 1e-7
            rows.append(dict(cohort=group,metric=metric,weak_upper=bound,weak=weak @ lp.x,
                             strong=lp.fun,expected=(weak+strong) @ lp.x/2,
                             **dict(zip(METHODS[:NF],lp.x))))
    return rows


def bootstrap_counts(g):
    rng = np.random.default_rng(CFG['seed'])
    draws = rng.integers(g,size=(B,g))
    counts = np.zeros((B,g))
    np.add.at(counts,(np.arange(B)[:,None],draws),1)
    assert np.all(counts.sum(1)==g)
    return counts/g


def summarize_gain(x):
    # First row full data, next B rows bootstrap, final G rows leave-one-out.
    s = np.sort(x[1:B+1])
    return dict(estimate=x[0],LCB99_375=s[124],LCB95=s[999],loo_min=x[B+1:].min())


def paired(by_src,weights):
    means = (weights@by_src.reshape(len(by_src),-1)).reshape(len(weights),-1,M)
    ai = means[:,METHODS.index(AI)]
    # Re-solve the scalar simplex optimum analytically on every bootstrap and LOO.
    tests = {HULL:means[:,:NF].min(1)}
    tests.update({name:means[:,METHODS.index(name)] for name in (CLASSIC,ENERGY,SHUFFLE)})
    result = {}
    for name,ref in tests.items():
        rows = {}
        for j,metric in enumerate(METRICS[:5]):
            delta = ref[:,j]-ai[:,j]
            item = dict(baseline=ref[0,j],candidate=ai[0,j],**summarize_gain(delta))
            if j in (1,2):
                item['relative'] = summarize_gain(delta/ref[:,j])
            if j<3:
                mes = j==0 or item['relative']['estimate']>=CFG['minimum_relative_nmse_gain']
                item['passes'] = bool(mes and item['estimate']>0 and item['LCB99_375']>0)
            rows[metric] = item
        result[name] = rows
    return result


def distribution(a):
    return dict(mean=np.mean(a),min=np.min(a),p05=np.quantile(a,.05),median=np.median(a),
                p95=np.quantile(a,.95),max=np.max(a))


def lossless(clips,indices,weights):
    cols = list(clips[0])[5:]
    data = np.array([[float(c[k]) for k in cols] for c in clips])
    rows = np.stack([data[ix].mean(0) for ix in indices])
    r = {k:distribution(v) for k,v in zip(cols,rows.T)}
    for k in ('gamma_B','flagged_gamma_B'):
        col = cols.index(k)
        r[k].update(source_positive_fraction=float(np.mean(rows[:,col]>0)),
                    clip_positive_fraction=float(np.mean(data[np.concatenate(indices),col]>0)),
                    source_inference=summarize_gain(weights@rows[:,col]))
    return r,rows,cols


def record(a):
    return dict(zip(METRICS,a))


def main():
    assert __debug__ and B==20000
    clips,z,run = load()
    per,curve,loss_rows,frontier = [],[],[],[]
    summary = dict(experiment=CFG['experiment'],eval_fold=4,primary_error=CFG['primary'],
                   resampling=dict(unit='src_file',replicates=B,seed=CFG['seed'],
                                   one_based_orders=[125,1000],hull_reoptimized=True),
                   wire_bytes=512,execution_sha256=hashes([OUT/'execution.json',Path(__file__)]),
                   cohorts={})
    for group,g in zip(COHORTS,[53,28]):
        ids = sorted({c['src_file'] for c in clips if c['cohort']==group},key=int)
        assert len(ids)==g
        ix = [np.array([i for i,c in enumerate(clips) if c['src_file']==s]) for s in ids]
        assert all(len({clips[i]['category'] for i in v})==1 for v in ix)
        metadata = [dict(cohort=group,src_file=s,category=clips[v[0]]['category'],n_clips=len(v))
                    for s,v in zip(ids,ix)]
        frontier.extend(state_frontier(group,z,ix))
        weights = np.vstack([np.full((1,g),1/g),bootstrap_counts(g),(1-np.eye(g))/(g-1)])
        audit,rows,cols = lossless(clips,ix,weights)
        for d,row in zip(metadata,rows):
            loss_rows.append(dict(**d,**dict(zip(cols,row))))
        categories = {}
        for cat in sorted({d['category'] for d in metadata}):
            mask = [d['category']==cat for d in metadata]
            gate = rows[mask,cols.index('gamma_B')]
            categories[cat] = dict(sources=len(gate),gamma_B=distribution(gate),
                                   positive_fraction=float(np.mean(gate>0)))
        res = dict(sources=g,clips=sum(map(len,ix)),lossless=audit,category_gamma=categories)
        summary['cohorts'][group] = res
        for el,eh in CFG['error_pairs']:
            by_clip = expectation(z,el,eh)
            src = np.stack([by_clip[v].mean(0) for v in ix])
            mean = src.mean(0)
            lp = hull(mean)
            lp_src = np.einsum('gij,ji->gj',src[:,:NF],lp)
            names = [*METHODS,HULL]
            full = np.concatenate([src,lp_src[:,None]],axis=1)
            points = dict(zip(names,map(record,full.mean(0))))
            for name in names:
                curve.append(dict(cohort=group,n_sources=g,e_L=el,e_H=eh,method=name,**points[name]))
            if [el,eh]==CFG['primary']:
                for d,a in zip(metadata,full):
                    for name,row in zip(names,a):
                        per.append(dict(**d,method=name,**record(row)))
                res['primary_means'] = points
                res['LP_weights_by_objective'] = {
                    m:{n:w for n,w in zip(METHODS,v) if w>1e-10} for m,v in zip(METRICS,lp)}
                res['paired_gain_reference_minus_learned'] = paired(src,weights)
                tests = res['paired_gain_reference_minus_learned']
                res['gates'] = {n:{m:tests[n][m]['passes'] for m in METRICS[:3]}
                                for n in (HULL,CLASSIC,ENERGY)}
                res['shuffle_direction'] = {m:bool(tests[SHUFFLE][m]['estimate']>0)
                                            for m in METRICS[:3]}
                print(group, g, res['gates'],res['shuffle_direction'])
                for name in [AI,HULL,CLASSIC,ENERGY,SHUFFLE]:
                    print(name, list(points[name].values())[:5])
    pos = summary['cohorts'][COHORTS[0]]
    def decision(opponent):
        return (all(pos['gates'][HULL].values()) and all(pos['gates'][opponent].values())
                and all(pos['shuffle_direction'].values()))
    summary['unlock_holdout'] = decision(CLASSIC)
    summary['causal_template_sensitivity_unlock'] = decision(ENERGY)
    write_csv('fixed_hull_frontier.csv',frontier)
    summary['holdout_accessed'] = False
    write_csv('per_source_metrics.csv',per)
    write_csv('per_source_lossless.csv',loss_rows)
    write_csv('misprediction_curve.csv',curve)
    write_json('dev_summary.json',summary)
    print('unlock_holdout',summary['unlock_holdout'])


if __name__=='__main__':
    main()
