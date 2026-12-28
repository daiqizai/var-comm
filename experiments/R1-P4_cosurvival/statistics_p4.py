"""Document-paired bootstrap and independent CSV/cache checks."""
import json
import time
from pathlib import Path
from visual import SEED, save, digest
import numpy as np
import pandas as pd
from protocol import (ADAPT, FIX, SHUF, MDS, DUP, ORACLE, METRICS, METHODS, ORIENT,
                      CHANNELS, policies, utility)
from coding import VISIBLE

B = 2000
BASELINES = [FIX,SHUF,MDS,DUP]
TOL = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def load_csv():
    return pd.read_csv('per_doc_results.csv',float_precision='round_trip',dtype={'doc':str})


def estimate(x, weights):
    bootstrap = weights @ x
    lo,hi = np.percentile(bootstrap,[2.5,97.5],axis=0)
    return dict(mean=float(x.mean()),ci95=[float(lo),float(hi)])


def contrast(a,b,weights):
    flip = ((a>TOL)&(b < -TOL)) | ((a < -TOL)&(b>TOL))
    return dict(n=len(a),count=int(flip.sum()),fraction=float(flip.mean()),
                ties=int(((abs(a)<=TOL)|(abs(b)<=TOL)).sum()),
                fraction_ci95=estimate(flip,weights)['ci95'])


def crossings(deltas):
    wins = [r for r,v in deltas.items() if v>TOL]
    losses = [r for r,v in deltas.items() if v < -TOL]
    ties = [r for r,v in deltas.items() if abs(v)<=TOL]
    rates = list(deltas)
    changes = [[i,j] for i,j in zip(rates,rates[1:]) if
               (i in wins and j in losses) or (i in losses and j in wins)]
    return dict(adaptive_wins=wins,MDS_wins=losses,ties=ties,
                sign_change_intervals=changes,
                first_sustained_MDS_win=next((r for r in rates if all(s in losses for s in rates if s>=r)),None))


def summarize(df):
    result = {}
    for bench,data in df.groupby('benchmark'):
        docs = sorted(data.doc.unique())
        n = len(docs)
        weights = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=B)/n
        rates = {}
        for rate,subset in data.groupby('rate'):
            ix = pd.MultiIndex.from_product([ORIENT,list(CHANNELS),METHODS,docs])
            grid = subset.set_index(['orientation','channel','method','doc']).reindex(ix)
            assert not grid.isna().any().any() and len(grid)==len(subset)
            shape = (len(ORIENT),2,len(METHODS),n)
            x = grid[METRICS].to_numpy().reshape(*shape,-1)
            d = grid[['D','D_binding']].to_numpy().reshape(*shape,2)
            assert np.allclose(d,d[:,:1,:1],rtol=0,atol=TOL)
            dh,dv,dn = d[:,0,0,:,:]
            rev = contrast(dh[:,0],dv[:,0],weights)
            rev_bind = contrast(dh[:,1],dv[:,1],weights)
            assert np.max(np.abs(dh[:,1]+dv[:,1]))<TOL
            # D_H + D_V = (p_H1+p_H2-p_V1-p_V2)/2, using recovery U.
            info = dict(reversal=rev,reversal_binding=rev_bind,
                        random_reversal=contrast(dh[:,0],dn[:,0],weights),
                        true_minus_swapped_probability=estimate(dh[:,0]+dv[:,0],weights),
                        orientations={})
            rates[str(rate)] = info
            for oi,o in enumerate(ORIENT):
                by_channel = {}
                for c,m in [('A',x[oi,0]),('B',x[oi,1]),('pooled',x[oi].mean(axis=0))]:
                    means = {k:dict(zip(METRICS,v.mean(axis=0).tolist())) for k,v in zip(METHODS,m)}
                    comparisons = {}
                    for base in BASELINES:
                        delta = m[METHODS.index(ADAPT)]-m[METHODS.index(base)]
                        comparisons[base] = {metric:estimate(delta[:,j],weights)
                                             for j,metric in enumerate(METRICS)}
                    by_channel[c] = dict(methods=means,adaptive_minus=comparisons)
                info['orientations'][o] = dict(D=estimate(d[oi,0,0,:,0],weights),
                                               D_binding=estimate(d[oi,0,0,:,1],weights),
                                               channels=by_channel)
            info['gates'] = {}
            comp = info['orientations']['Horizontal']['channels']['pooled']['adaptive_minus']
            for metric,flip in [('recovery',rev),('binding',rev_bind)]:
                gates = dict(reversal_25=flip['fraction']>=.25,
                             fixed_5pp=comp[FIX][metric]['mean']>=.05,
                             mds_3pp=comp[MDS][metric]['mean']>=.03)
                gates['pass'] = all(gates.values())
                info['gates'][metric] = gates
        cross = {metric:crossings({
            int(r):v['orientations']['Horizontal']['channels']['pooled']['adaptive_minus'][MDS][metric]['mean']
            for r,v in rates.items()}) for metric in METRICS}
        result[bench] = dict(n_docs=n,episodes=int(data.drop_duplicates('doc').episodes.sum()),
                             rates=rates,crossovers=cross,
                             passing_rates=[int(r) for r,v in rates.items() if v['gates']['recovery']['pass']])
    return result


def maxdiff(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((maxdiff(v,b[k]) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((maxdiff(u,v) for u,v in zip(a,b)),default=0.)
    if isinstance(a,float):
        return abs(a-b)
    assert a==b
    return 0.


def check_cache(df):
    """Rebuild every document from the stored six-mask probabilities."""
    raw = np.load('mask_cache.npz')
    err = 0.
    for key,meta in read('manifest.json').items():
        bench,fold = key.rsplit('_',1)
        part = df[(df.benchmark==bench)&(df.fold==int(fold))]
        sizes = meta['sizes']
        offset = np.r_[0,np.cumsum(sizes)[:-1]]
        null = raw[key+'_vertical_null']
        for rate,perm in meta['fixed'].items():
            cache = raw[key+'_'+rate]
            assert cache.shape==(sum(sizes),7,4)
            assert np.all(cache[:,:6][:,~VISIBLE]==.5)
            ix = pd.MultiIndex.from_product([ORIENT,CHANNELS,METHODS,meta['docs']])
            table = part[part.rate==int(rate)].set_index(['orientation','channel','method','doc'])
            values = table.reindex(ix)[METRICS+['D','D_binding']].to_numpy()
            actual = values.reshape(3,2,7,len(sizes),-1)
            for i,labels in enumerate((np.zeros_like(null),np.ones_like(null),null)):
                u = utility(cache,labels)
                bydoc = np.add.reduceat(u,offset,axis=0)/np.array(sizes)[:,None,None]
                d = bydoc[:,0]+bydoc[:,5]-bydoc[:,1]-bydoc[:,4]
                for j,q in enumerate(CHANNELS.values()):
                    for k,law in enumerate(policies(q,tuple(perm)).values()):
                        rebuilt = np.c_[law @ bydoc,d[:,[0,2]]]
                        err = max(err,float(np.max(abs(rebuilt-actual[i,j,k]))))
    return err


def verify():
    df = load_csv()
    summary = read('summary.json')
    checks = read('checks.json')
    assert (df.total_tx_bits==4*df.rate).all() and (df.total_rx_bits==2*df.rate).all()
    assert np.max(abs(df.expected_pairs-2*df.recovery))<TOL
    recomputed = summarize(df)
    err = maxdiff(summary['benchmarks'],recomputed)
    independent = 0.
    for (b,r,o,c,m),block in df.groupby(['benchmark','rate','orientation','channel','method']):
        ref = recomputed[b]['rates'][str(r)]['orientations'][o]['channels'][c]['methods'][m]
        independent = max(independent,max(abs(block[k].mean()-ref[k]) for k in METRICS))
    cache_error = check_cache(df)
    assert max(err,independent,cache_error)<TOL
    # Independent closed forms from per-document natural D, for the two fixed labels.
    theory_error = 0.
    for label,sign in [('Horizontal',1),('Vertical',-1)]:
        subset = df[df.orientation==label]
        for name,prob in [(ADAPT,.9),(DUP,1.),(ORACLE,1.),(SHUF,.5)]:
            rows = subset[subset.method==name]
            observed = rows.recovery.to_numpy()
            fraction = prob if sign==1 else 1-prob
            theory = .5+sign*fraction*rows.D.to_numpy()/2
            theory_error = max(theory_error,float(np.max(abs(observed-theory))))
    assert theory_error < TOL
    checks.update(analytic_recovery_max_abs_diff=theory_error,
                  max_abs_diff=err,independent_group_mean_diff=independent,
                  cache_to_csv_max_abs_diff=cache_error,bootstrap_recomputed=True,
                  all_checks_passed=True,csv_rows=len(df),
                  csv_sha256=digest('per_doc_results.csv'),summary_sha256=digest('summary.json'))
    save('sanity_check.json',checks)
    print('Checks passed',len(df),err,independent,cache_error,flush=True)


def finish():
    start = time.monotonic()
    summary = dict(seed=SEED,bootstrap_resamples=B,bootstrap_unit='document, paired percentile',
                   primary='Horizontal, balanced A/B, recovery = expected_pairs/2',
                   scale='probabilities 0..1, expected_pairs 0..2, differences in same units',
                   reversal='strict opposite signs of natural-mask D (ties within 1e-12 count as non-reversal)',
                   benchmarks=summarize(load_csv()))
    save('summary.json',summary)
    verify()
    from distance_control import run as distance_check
    distance_check()
    run = read('runtime.json')
    run['summarize_and_verify_seconds'] = time.monotonic()-start
    save('runtime.json',run)


if __name__ == '__main__':
    finish()
