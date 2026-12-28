"""Pair-level inference, condition summaries and reproducible report serialization."""
import csv
import io
import json
from pathlib import Path

import numpy as np

from evaluate import BASE, RAND, SHUFFLE, METHODS, C, N
from channel import budget, index_count

OUT = Path(__file__).resolve().parents[1]/'results'
MAIN = tuple(C['main'])


def summarize_delta(x,draws):
    # Columns are simultaneous baseline-minus-candidate differences.
    x = np.asarray(x,dtype=float).reshape(40,-1)
    empirical = x.mean(axis=0).min()
    replicates = np.sort(x[draws].mean(axis=1).min(axis=1))
    loo = ((x.sum(axis=0)-x)/39).min()
    return dict(mean=float(empirical),LCB_95=float(replicates[999]),
                **{'LCB_99.375':float(replicates[124])},LOO_worst=float(loo))


def comparison(results,arm,draws):
    def col(j,k):
        return np.array([r[(arm,*MAIN,METHODS[j])][k] for r in results])
    risk = np.stack([col(j,'R_true') for j in range(6)],axis=1)
    killers = risk[:,2:]-risk[:,1:2]
    e = lambda j:(col(j,'e_A')+col(j,'e_B'))/2
    return dict(
        vs_FineMAP=summarize_delta(risk[:,0]-risk[:,1],draws),
        vs_killers_min=summarize_delta(killers,draws),
        vs_pairwise_oracle_min=summarize_delta(killers.min(axis=1),draws),
        vs_each_killer={METHODS[j]:summarize_delta(killers[:,j-2],draws)
                        for j in range(2,6)},
        best_killers=[METHODS[j+2] for j,v in enumerate(killers.mean(axis=0))
                      if v==killers.mean(axis=0).min()],
        bp_success_gain=summarize_delta(col(1,'bp_success')-col(0,'bp_success'),draws),
        delta_e=summarize_delta(e(0)-e(1),draws))


def interventions(results,draws):
    def effect(arm,j,k):
        return np.array([r[(arm,*MAIN,METHODS[j])][k] for r in results])
    paired = {}
    for j,name in enumerate(METHODS):
        metrics = ['block_p_obs','R_true'] + (['bp_success'] if j<4 else [])
        paired[name] = {k:summarize_delta(effect(SHUFFLE,j,k)-effect(BASE,j,k),draws)
                        for k in metrics}
    return paired


def gates(comp):
    a,b = comp['vs_FineMAP'],comp['vs_killers_min']
    checks_a = dict(MES=a['mean']>=0.005,LCB=a['LCB_99.375']>0,
                    BP=comp['bp_success_gain']['mean']>=0.10)
    checks_b = dict(MES=b['mean']>=0.002,LCB=b['LCB_99.375']>0)
    gate_a,gate_b = all(checks_a.values()),all(checks_b.values())
    return dict(checks_A=checks_a,checks_B=checks_b,gate_A=gate_a,gate_B=gate_b,
                double_gate=gate_a and gate_b)


def conditions(key):
    arm,snr,rate,pe,method = key
    m = round(N*rate)
    cap,groups = budget(m)
    j = METHODS.index(method)
    return dict(arm=arm,snr=snr,rate=rate,p_erase=pe,method=method,m=m,
                effective_rate=m/N,net_bytes=cap,wire_bytes_per_terminal=1280*groups,
                syndrome_bits=m-(8*C['mask_bytes'] if j==3 else 0) if j<4 else 0,
                index_count=index_count(min(cap,1023)) if j==5 else
                C['mask_count'] if j==3 else 0)


def average(results,key):
    cols = results[0][key]
    return {k:float(np.mean([r[key][k] for r in results])) for k in cols}


def csv_text(rows):
    out = io.StringIO()
    header = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(out,fieldnames=header,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def report(results,info):
    assert len(results)==40
    assert all(len(r)==372 and r.keys()==results[0].keys() for r in results)
    draws = np.random.default_rng(C['seed']).integers(40,size=(C['bootstrap'],40))
    comps = {arm:comparison(results,arm,draws) for arm in (BASE,RAND,SHUFFLE)}
    decision = gates(comps[BASE])
    direct = comps[BASE]["vs_each_killer"][METHODS[2]]["mean"]
    decision["direct_binary_closes_gap"] = decision["gate_A"] and direct<=0
    # Section 1.2 also requires a favorable mechanism direction. No numerical
    # ablation threshold is specified, so report it separately for review.
    main = {arm:{name:average(results,(arm,*MAIN,name)) for name in METHODS}
            for arm in (BASE,RAND,SHUFFLE)}
    def contrasts(arm):
        a = comps[arm]
        return {k:a[k]['mean'] for k in ['delta_e','vs_FineMAP','bp_success_gain']}
    orig,rand = contrasts(BASE),contrasts(RAND)
    specific = {k:orig[k]-rand[k] for k in orig}
    direction = orig['delta_e']>0 and specific['delta_e']>0 and specific['vs_FineMAP']>0
    summary = dict(experiment='R009-EXP1',status='COMPLETE_DEV_ONLY',
                   config=C,acoustics=info,clusters=40,unit='dev_eval_speaker_pair',
                   bootstrap_orders=[1000,125],main=main,comparisons=comps,
                   random_partition_original_minus_random=specific,
                   shuffle_minus_original=interventions(results,draws),
                   **decision,mechanism_direction_interpretation=direction,
                   unlock_holdout=bool(decision['double_gate'] and direction))
    sweep,pairs = [],[]
    for key in results[0]:
        cond = conditions(key)
        if key[0]==BASE:
            sweep.append({**cond,**average(results,key)})
        if key[2:4]==MAIN[1:]:
            for i,r in enumerate(results):
                pairs.append(dict(pair_id=f'DEV_EVAL_PAIR_{i:02}',**cond,**r[key]))
    assert len(sweep)==360 and len(pairs)==1440
    return {'dev_summary.json':json.dumps(summary,indent=2,allow_nan=False)+'\n',
            'per_pair_metrics.csv':csv_text(pairs),'rate_snr_sweep.csv':csv_text(sweep)}


def write_outputs(files):
    for data in files.values():
        assert len(data.encode())<1_500_000
    for name,data in files.items():
        (OUT/name).write_text(data)
