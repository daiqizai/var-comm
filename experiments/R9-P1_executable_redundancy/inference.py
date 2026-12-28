"""Session-paired bootstrap. All metrics in percentage points."""
import guard
import csv
import json
from itertools import combinations
import numpy as np
from common import OUT, REGIMES, BITS, ARMS, dump, save


def load_scores():
    scores = np.empty((3,4096,4,2,5))
    for i,r in enumerate(REGIMES):
        for j,b in enumerate(BITS):
            with (OUT/f'stage_b_{r}_{b}.csv').open() as f:
                rows = list(csv.DictReader(f))
            scores[i,:,j] = [[[float(row[a+suffix]) for a in ARMS]
                               for suffix in ('','_wrong')] for row in rows]
    assert np.isfinite(scores).all()
    return scores*100


def resample(scores,seed,draws):
    # Independent strata. A single count vector per stratum and replicate
    # weights every arm, rate and metric in that stratum.
    rng = np.random.default_rng(seed)
    out = np.empty((3,draws,4,2,5))
    for i,x in enumerate(scores):
        n = len(x)
        y = np.ascontiguousarray(x.reshape(n,-1))
        for lo in range(0,draws,256):
            m = min(256,draws-lo)
            ids = rng.integers(0,n,size=(m,n))
            ids += np.arange(m)[:,None]*n
            weights = np.bincount(ids.ravel(),minlength=m*n).reshape(m,n)
            out[i,lo:lo+m] = (weights @ y / n).reshape(m,4,2,5)
    return out


def family(estimates):
    values = {}
    for i,r in enumerate(REGIMES):
        for j,b in enumerate(BITS):
            for k,metric in enumerate(('acc','wrong')):
                v = dict(zip(ARMS,estimates[i,:,j,k].T))
                for arm in ARMS:
                    values[r,b,metric,arm] = v[arm]
                for a,c in combinations(ARMS,2):
                    values[r,b,metric,a+'-'+c] = v[a]-v[c]
    for b in BITS:
        values['Sparse-Dense',b,'acc','E-S'] = (
            values['Sparse',b,'acc','E-S'] - values['Dense',b,'acc','E-S'])
    return values


def simultaneous(scores,seed,draws):
    point = family(scores.mean(axis=1,keepdims=True))
    boot = family(resample(scores,seed,draws))
    max_t = np.zeros(draws)
    se = {}
    for key,y in boot.items():
        sd = y.std(ddof=1)
        se[key] = sd if sd > 1e-10 else 0.
        if se[key]:
            np.maximum(max_t, np.abs(y-point[key])/sd, out=max_t)
    crit = float(np.quantile(max_t,.95))
    table = []
    for key,(v,) in point.items():
        r,b,m,c = key
        width = crit*se[key]
        table.append(dict(regime=r,b=b,metric=m,contrast=c,estimate=v,se=se[key],
                          lower=v-width,upper=v+width))
    return crit,table


def gates(table,scores):
    ci = {(x['regime'],x['b'],x['metric'],x['contrast']):x for x in table}

    def bound(r='Sparse',b=4,m='acc',c='E-S',side='lower'):
        return ci[r,b,m,c][side]

    checks = [bound() >= 5, min(bound(c='E-C'),bound(c='E-P')) >= 2,
              bound('Sparse-Dense') >= 3,
              bound('Trace') >= -1 and bound('Trace',side='upper') <= 1,
              bound(m='wrong',c='E-C',side='upper') <= .5,
              np.all(scores[:,:,2:,0,2]==100),bound(b=2)>0]
    return {f'B1.{i}':'PASS' if test else 'FAIL' for i,test in enumerate(checks,1)}


def report():
    frozen = json.loads((OUT/'stage_b_freeze.json').read_text())
    scores = load_scores()
    crit,rows = simultaneous(scores,frozen['bootstrap_seed'],frozen['draws'])
    save('stage_b_intervals',rows)
    gate = gates(rows,scores)
    dump('gate_verdict',dict(gates=gate,decision='PASS' if set(gate.values())=={'PASS'} else 'KILL'))
    dump('stage_b_summary',dict(bootstrap_seed=frozen['bootstrap_seed'],resamples=frozen['draws'],
         critical=crit,intervals=len(rows),units='percent / pp',cal_per_regime=1024,
         dev_per_regime=4096,tables=16,payload=32,metadata=0,feedback=0,
         canonical_checks=frozen['soundness'],mds_unique_program_checks_per_width=3*4096*256,
         cells=[dict(regime=r,b=b,forward=32+b,winner=frozen['regimes'][r]['winners'][j],
                     accuracy=dict(zip(ARMS,scores[i,:,j,0].mean(0))),
                     wrong=dict(zip(ARMS,scores[i,:,j,1].mean(0))))
                for i,r in enumerate(REGIMES) for j,b in enumerate(BITS)]))
    print(crit,gate)
