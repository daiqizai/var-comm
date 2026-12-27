"""Verify the published experiment from local CSV files without model or ROI access."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT = Path('results')


def read(name):
    with (OUT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def compare(a,b):
    if a is None or b is None:
        assert a is b
    else:
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14),(a,b)


def stats(a,wrong,r):
    n = int(sum(a))
    k = int(sum(a & wrong))
    assert (len(a),n,k)==(r['total'],r['n'],r['k'])
    compare(n/len(a),r['coverage'])
    compare(k/n if n else None,r['risk'])
    return n,k


def sequence(s,w,grid,r):
    chosen = None
    for i,t in enumerate(grid):
        step = r['trace'][i]
        assert t==step['threshold']
        n,k = stats(s>=t,w,step)
        # Integer arithmetic at p0=1/20, Bonferroni budget 3/2200.
        num = sum(math.comb(n,j)*19**(n-j) for j in range(k+1))
        denom = 20**n
        compare(num/denom,step['p'])
        safe = num*2200<=denom*3
        assert safe==step['passed'] and (n>=129)==step['zero_error_power']
        if not safe:
            break
        chosen = t
    assert len(r['trace'])==i+1 and r['threshold']==chosen
    assert r['certified']==(chosen is not None)
    stats(decision(s,chosen),w,r)
    return chosen


def decision(s,t):
    return s>=t if t is not None else np.zeros(len(s),bool)


def bootstrap(x,draws,ref):
    compare(float(x.mean()),ref['delta'])
    # Reuse the same whole-track sampling array for all paired comparisons.
    samples = np.mean(x[draws],axis=1)
    compare(float(np.percentile(samples,.625)),ref['lcb99_375'])


def main():
    plan = json.loads((OUT/'frozen_plan.json').read_text())
    summary = json.loads((OUT/'dev_summary.json').read_text())
    assert summary['protocol']==plan
    for name,h in summary['sha256'].items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==h
    assert hashlib.sha256(Path('run_exp4_gtsrb_glrt.py').read_bytes()).hexdigest()==plan['code_sha256']
    assert plan['primary']=='conflict' and len(plan['primary_family'])==11
    assert 19**129*2200<=20**129*3 and 19**128*2200>20**128*3
    sel = read('selection_scores.csv')
    log = read('per_tracklet_decisions.csv')
    tax = read('observation_splitting_tax.csv')
    assert (len(sel),len(log),len(tax))==(195*3,326*3*13,15)
    assert not ({r['physical_track_id'] for r in sel}&{r['physical_track_id'] for r in log})
    draws = np.random.default_rng(604130).integers(326,size=(50000,326),dtype=np.int32)
    for reg,p in plan['regimes'].items():
        q = summary['regimes'][reg]
        selection = [r for r in sel if r['regime']==reg]
        limit = 1.1*np.mean([float(r['full']) for r in selection])
        compare(limit,q['evidence']['limit'])
        by = {m:[r for r in log if r['regime']==reg and r['method']==m] for m in p['thresholds']}
        first = next(iter(by.values()))
        ids = [r['physical_track_id'] for r in first]
        assert len(ids)==len(set(ids))==326
        assert sum(int(r['lost_packets'])>2 for r in first)==q['rs_failures']
        D = {}
        for m,rows in by.items():
            assert [r['physical_track_id'] for r in rows]==ids
            for a,b in zip(first,rows):
                for key in ('true_class','eval_fold','lost_packets','usable_blocks','posthoc_contrast_rel_err',
                            'template_rel_err','pca256_rel_err'):
                    assert a[key]==b[key]
                if m.startswith(('M2_', 'M3_', 'M4_')):
                    assert a['predicted_class']==b['predicted_class']
            grid = np.unique(np.quantile([float(r[m]) for r in selection],np.linspace(.5,0,12)))[::-1].tolist()
            assert grid==p['thresholds'][m]
            report = q['methods'][m]
            score = np.array([float(r['audit_score']) for r in rows])
            assert np.isfinite(score).all()
            wrong = np.array([r['predicted_class']!=r['true_class'] for r in rows])
            assert all(int(r['is_correct'])==int(not w) for r,w in zip(rows,wrong))
            compare(1-wrong.mean(),report['accuracy'])
            t = sequence(score,wrong,grid,report['ltt'])
            D[m] = decision(score,t).astype(int)
            assert all(int(r['confirmed_D'])==d and r['calibrated_threshold']==('' if t is None else str(t))
                       for r,d in zip(rows,D[m]))
            stats(score>=grid[0],wrong,report['select_to_cal'])
            fold = np.array([int(r['eval_fold']) for r in rows])
            assert np.bincount(fold).tolist()==[163,163]
            cross = np.zeros(326,bool)
            for f in (0,1):
                ev = fold==f
                ref = report['cross_ltt']['folds'][f]
                ct = sequence(score[~ev],wrong[~ev],grid,ref['calibration'])
                cross[ev] = decision(score[ev],ct)
                stats(cross[ev],wrong[ev],ref['evaluation'])
                assert all(rows[i]['cross_threshold']==('' if ct is None else str(ct)) for i in np.flatnonzero(ev))
            stats(cross,wrong,report['cross_ltt'])
            assert all(int(r['select_D'])==int(s>=grid[0]) and int(r['cross_D'])==int(c)
                       for r,s,c in zip(rows,score,cross))
        for contrast,ref in q['comparison']['paired_coverage'].items():
            a,b = contrast.split(' minus ')
            bootstrap(D[a]-D[b],draws,ref)
        admission = []
        for name,col in zip(('full','template','pca256'),('posthoc_contrast_rel_err','template_rel_err','pca256_rel_err')):
            ref = q['evidence'][name]
            x = np.array([float(r[col]) for r in first])
            compare(x.mean(),ref['mean'])
            admission.append(bool(x.mean()<=limit))
            assert admission[-1]==ref['admitted']
            if name=='full':
                full = x
            else:
                bootstrap(x-full,draws,ref['minus_full'])
        methods = plan['primary_family']
        for row in tax:
            if row['regime']!=reg:
                continue
            m = row['method']
            compare(float(row['accuracy_full_minus_method']),q['methods'][methods[5]]['accuracy']-q['methods'][m]['accuracy'])
            compare(float(row['coverage_method_minus_full']),D[m].mean()-D[methods[5]].mean())
        best = max(methods[8:],key=lambda m:sum(D[m]))
        assert best==q['comparison']['best_full']
        def lower(a,b):
            return q['comparison']['paired_coverage'][a+' minus '+b]['lcb99_375']
        go = (admission==[True,False,False] and D[methods[0]].any() and lower(*methods[:2])>.03
              and any(D[a].any() and lower(a,best)>.05 for a in methods[0:5:4]))
        assert q['meets_all']==go
        if reg==plan['primary']:
            assert summary['go_decision']==go
        print(reg,'verified',len(by),'methods,',len(ids),'tracks, go',bool(go))


if __name__=='__main__':
    main()
