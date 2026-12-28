"""R2-P4 frozen training-split experiment. The holdout path is never an input."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
import math
import sys

sys.dont_write_bytecode = True
from extract import LOCAL, TRAIN, dump, features, finish_monitor, monitor, opens, sha
import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits
from methods import (BUDGETS, SIZES, METHODS, ORDERS, METRICS, MULT, SPLIT, VQ, NAIVE,
                     ZERO, ORACLE, Trial, tune, evaluate)


def synthetic():
    rng = np.random.default_rng(421)
    endpoints = {16:[.01064,.93525],32:[.00105,.23605],64:[.000012,.00311]}
    n = 200000
    rows = []
    for m in (16,32,64):
        # Each independent sign product agrees with probability 1/2.
        cutoff = 3*m//4
        p = Fraction(sum(math.comb(m,i) for i in range(cutoff+1,m+1)),2**m)
        q = binom.sf(cutoff,m,.5)
        counts = np.zeros(5,dtype=int)
        for _ in range(n//2000):
            matches = rng.binomial(m,.5,size=(2000,256))
            counts += np.sum(np.maximum.accumulate(matches,axis=1)[:,np.array(SIZES)-1]>cutoff,axis=0)
        for j,k in enumerate(SIZES):
            exact = float(1-(1-p)**k)
            analytic = -np.expm1(k*np.log1p(-q))
            err = abs(exact-analytic)
            se = math.sqrt(exact*(1-exact)/n)
            mc = counts[j]/n
            ref = endpoints[m][int(k==256)] if k in (1,256) else None
            rows.append(dict(m=m,K=k,exact=exact,binomial=analytic,abs_error=err,mc=mc,
                             mc_hits=counts[j],mc_se=se,mc_z=(mc-exact)/se,rounded_ref=ref,
                             passed=bool(err<1e-6 and abs(mc-exact)<5*se and
                                         (ref is None or abs(ref-exact)<1e-4))))
    return dict(passed=all(r['passed'] for r in rows),rows=rows,mc_trials_per_m=n,
                max_exact_error=max(r['abs_error'] for r in rows),
                max_rounded_endpoint_error=max(abs(r['exact']-r['rounded_ref']) for r in rows if r['rounded_ref']))


def ci(values):
    return np.percentile(values,[2.5,97.5],axis=0).tolist()


def estimate(x,reps):
    return dict(mean=float(x),ci95=ci(reps))


def summarize(out,trial,settings,syn):
    # One paired set of document counts for every rate, order, K, method and metric.
    n = len(trial.ids)
    draw = np.random.default_rng(4200).integers(n,size=(2000,n))
    weights = np.array([np.bincount(d,minlength=n) for d in draw])/n
    means = {k:v.mean(0) for k,v in out.items()}
    boots = {k:weights@v for k,v in out.items()}

    def stats(mu,samples,fields=METRICS):
        bounds = np.percentile(samples,[2.5,97.5],axis=0)
        return {name:dict(mean=mu[i],ci95=bounds[:,i]) for i,name in enumerate(fields)}

    div = trial.average@trial.diversity()
    base = trial.average@np.column_stack([trial.d[:,0],trial.ner[:,0],trial.ocr[:,0]])
    diversity = stats(div.mean(0),weights@div,['pairwise_cosine','entropy_effective_rank'])
    baseline = stats(base.mean(0),weights@base,['distortion','ner_match','ocr_bigram_sim'])
    fractions = trial.average@np.column_stack([(trial.truth>0).mean(1),(trial.truth<0).mean(1),
                     (trial.truth>0).any(1), (trial.truth<0).any(1), trial.ner[:,1:].mean(1)])
    pool = stats(fractions.mean(0),weights@fractions,
                 ['helpful','harmful','any_helpful','any_harmful','ner_match'])
    cells, tests, optimal, comparisons = [], {}, {}, []
    for key,mu in means.items():
        order,B,K,method = key
        row = dict(order=order,B=B,K=K,method=method,metrics=stats(mu,boots[key]))
        for comp,name in [(VQ,'minus_direct'),(ZERO,'minus_zero')]:
            ref = order,B,K,comp
            row[name] = stats(mu-means[ref],boots[key]-boots[ref])
            row[name]['relative_distortion_gain'] = estimate(1-mu[0]/means[ref][0],
                                                            1-boots[key][:,0]/boots[ref][:,0])
        cells.append(row)
        if method == settings[B]['corrected']:
            better = all(row[c][metric]['ci95'][0]>0 for c in ['minus_zero','minus_direct']
                         for metric in ['ner_match','ocr_bigram_sim'])
            gain = row['minus_direct']['relative_distortion_gain']
            zero = row['minus_zero']['distortion']
            comparisons.append(dict(order=order,K=K,B=B,method=method,gain_over_direct=gain,
                  D_minus_zero=zero,content_pass=better,
                  passed=bool(gain['mean']>=.03 and zero['mean']<0 and better)))
    for order in ORDERS:
        optimal[order] = {}
        tests[order] = {}
        for B in BUDGETS:
            def curve(method):
                return np.array([means[order,B,k,method][0] for k in SIZES])

            def ends(method):
                lo,hi = (order,B,1,method),(order,B,256,method)
                return means[hi]-means[lo],boots[hi]-boots[lo]

            optimal[order][B] = {m:SIZES[curve(m).argmin()] for m in METHODS}
            oracle = curve(ORACLE)
            monotone = bool((np.diff(oracle)<=1e-12).all() and oracle[-1]<oracle[0])
            diff, reps = ends(NAIVE)
            low = order,B,1,NAIVE
            rel = estimate(diff[0]/means[low][0],reps[:,0]/boots[low][:,0])
            change = estimate(diff[1],reps[:,1])
            corrections = {}
            for m in (MULT,SPLIT):
                d,s = ends(m)
                corrections[m] = dict(D_change=estimate(d[0],s[:,0]),
                    reduction_in_D_change=estimate(diff[0]-d[0],reps[:,0]-s[:,0]),
                    removed_fraction=float(1-d[0]/diff[0]) if diff[0]>0 else None,
                    removes_half=bool(diff[0]>0 and d[0]<=diff[0]/2))
            tests[order][B] = dict(oracle_monotone=monotone,naive_relative_change=rel,
                                    harmful_rate_change=change,corrections=corrections,
                                    gate2=bool(monotone and rel['mean']>=.05 and change['mean']>=.1))

    sensitivity = {}
    for order in ORDERS:
        sensitivity[order] = {}
        for K in SIZES:
            passed = [r['B'] for r in comparisons if r['K']==K and r['order']==order and r['passed']]
            sensitivity[order][K] = dict(passing_rates=passed,adjacent=any(b*2 in passed for b in passed))
    primary = tests['ranked'][32]
    optimal_naive = [optimal['ranked'][b][NAIVE] for b in BUDGETS]
    shift = sorted(optimal_naive)==optimal_naive and optimal_naive[-1]>optimal_naive[0]
    half = any(c['removes_half'] for c in primary['corrections'].values())
    gates = dict(gate1_synthetic=syn['passed'],gate2_overfit=primary['gate2'],
                 gate3_correction_and_shift=primary['gate2'] and half and shift,
                 gate4_survival=sensitivity['ranked'][256]['adjacent'])
    return dict(mode='dev',n_docs=n,n_targets=len(trial.q),bootstrap=dict(unit='doc_id',resamples=2000,
                seed=4200,paired=True,interval='percentile 95%, pointwise'),gates=gates,
                all_pass=all(gates.values()),kill_communication=not gates['gate4_survival'],
                naive_K_moves_right=shift,half_removed_primary=half,optimal_K=optimal,
                baseline=baseline,diversity=diversity,candidate_pool=pool,settings=settings,
                endpoint_tests=tests,survival_by_K=sensitivity,communication_checks=comparisons,cells=cells)


def write_units(out,trial):
    with open('per_unit_results.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['doc_id','B','K','method','n_patches',*METRICS,*['shuffled_'+m for m in METRICS]])
        for i,doc in enumerate(trial.ids):
            for B in BUDGETS:
                for K in SIZES:
                    for m in METHODS:
                        w.writerow([doc,B,K,m,4,*out['ranked',B,K,m][i],*out['shuffled',B,K,m][i]])


def candidate_log(t,meta,decisions):
    # Index 0 denotes fallback. Remaining columns are ranks 1..256.
    with gzip.open('candidate_metrics.csv.gz','wt',newline='') as f:
        w = csv.writer(f)
        w.writerow(['doc_id','target_id','rank','shuffled_rank','source_doc','source_id',
                    'D_feat','Delta','harmful','ner_match','ocr_bigram_sim'])
        inverse = t.perm.argsort(1)+1
        for i,q in enumerate(t.q):
            for j,c in enumerate(t.all_ids[i]):
                delta = t.d[i,0]-t.d[i,j]
                w.writerow([meta[q]['doc'],q,j,inverse[i,j-1] if j else 0,meta[c]['doc'],c,
                            t.d[i,j],delta,int(delta<0),int(t.ner[i,j]),t.ocr[i,j]])
    with gzip.open('selected_ranks.csv.gz','wt',newline='') as f:
        w = csv.writer(f)
        w.writerow(['target_id','B','K','method',*ORDERS])
        for (B,m),picks in decisions.items():
            for j,K in enumerate(SIZES):
                for i,q in enumerate(t.q):
                    w.writerow([q,B,K,m,*picks[:,j,i]])


def failures(t,meta,decisions):
    records = []
    for B in [32,256]:
        p = decisions[B,NAIVE][0,-1]
        delta = t.get(t.d,p)-t.d[:,0]
        i = delta.argmax()
        def describe(j):
            e = meta[t.all_ids[i,j]]
            return dict(source_doc=e['doc'],rank=j,tag=e['tag'],D=t.d[i,j],
                        ner_match=t.ner[i,j],bigram=t.ocr[i,j])
        records.append(dict(doc=meta[t.q[i]]['doc'],target_id=t.q[i],tag=meta[t.q[i]]['tag'],
                     B=B,base=describe(0),choices={m:describe(decisions[B,m][0,-1,i]) for m in METHODS}))
    return records


def dev():
    fd = monitor()
    syn = synthetic()
    print('Synthetic check',syn['passed'],flush=True)
    meta,unit,manifest = features()
    docs = np.random.default_rng(42).permutation(sorted({e['doc'] for e in meta}))
    fit,held = docs[:89],docs[89:]
    assert len(fit)==89 and len(held)==60 and not set(fit)&set(held)
    calibration = Trial(meta,unit,fit[:69],fit[69:],712)
    settings = tune(calibration)
    dump('fit_settings.json',settings)
    t = Trial(meta,unit,fit,held,713,dev=True)
    assert np.all(np.diff(t.zero,axis=1)<=1e-12)
    assert (np.diff(np.sort(t.ranks,axis=1),axis=1)>0).all()
    assert np.all(np.sort(t.perm,axis=1)==np.arange(256))
    out, audit, decisions = evaluate(t,settings)
    for (B,m),pick in decisions.items():
        assert np.array_equal(pick[0,-1],pick[1,-1])
        for o,order in enumerate(t.orders):
            for j,K in enumerate(SIZES):
                a = pick[o,j]
                assert np.all((a==0) | ((order[:,:K]+1)==a[:,None]).any(1))
    write_units(out,t)
    candidate_log(t,meta,decisions)
    summary = summarize(out,t,settings,syn)
    summary['failure_inspection'] = failures(t,meta,decisions)
    dump('summary.json',summary)
    events = finish_monitor(fd)
    assert all(path==str(TRAIN) for path in opens)
    assert not events.get('test.parquet') and not manifest['inotify_opens'].get('test.parquet')
    check = dict(mode='dev',synthetic=syn,fit_ids=fit,dev_ids=held,seed=42,
                 inner_train_ids=fit[:69],inner_calibration_ids=fit[69:],disjoint=True,
                 feature_extraction=manifest,dev_dataset_opens=opens,dev_inotify_opens=events,
                 holdout_access_count=0,test_parquet_accessed=False,
                 isolation='Exact Python input allowlist, Arrow in-memory bytes, Linux directory IN_OPEN audit during extraction and dev; cache identified by SHA-256.',
                 confirm='Disabled without Phase 5 release and locked artifacts',
                 bit_audit=audit,packed_lengths_verified=True,nested_prefixes_verified=True,
                 candidates_from_fit_only=True,unique_pool_members=256,full_pool_order_invariant=True,
                 fit_settings_sha256=sha('fit_settings.json'),methods_sha256=sha('methods.py'))
    dump('sanity_check.json',check)
    print('Gates',summary['gates'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',required=True,choices=['dev','confirm'])
    args = parser.parse_args()
    if args.mode=='confirm':
        # Fail closed in this dev release. No command-line override or holdout reader.
        parser.error('Confirmation locked. A Phase 5 release with verified artifact hashes and separate holdout authorization is required.')
    with threadpool_limits(limits=1):
        dev()


if __name__=='__main__':
    main()
