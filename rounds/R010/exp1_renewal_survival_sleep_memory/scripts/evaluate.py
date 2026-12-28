"""Exact renewal averages, sampled cycle tails, and paired subject inference."""
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial

import numpy as np
from scipy.optimize import linprog

from experiment import lookup, predictions
from models import (ALL, CLASSICAL, FIXED, LOCAL, AR, HS, TABLE, CSI, FAST, SLOW,
                    HULL, SHUFFLE, SHIFT, MIX, R, J, CFG, W)
from selftest import OUT

METRICS = ['Brier', 'macro_F1', 'transition_Brier', 'EEG_NMSE', 'CVaR_0.95']
MIS_TABLE = SHIFT+'_'+TABLE
CHANNELS = [R, J, MIX]


def tail(values):
    # Integrate exactly 5% of the empirical mass, including fractional ties.
    v = np.sort(values)[::-1]
    n = len(v)/20
    i = int(n)
    return (v[:i].sum()+(n-i)*v[i])/n


def score(values, d, channels, lengths):
    n = len(d['y'])
    weights = np.stack([W[s] for s in channels])[:, None, :]
    bs, err, pred = values.transpose(3, 0, 1, 2)
    y = np.broadcast_to(d['y'], pred.shape)
    cm = np.bincount((5*y+pred.astype(int)).ravel(),
                     weights=np.broadcast_to(weights, y.shape).ravel(), minlength=25).reshape(5, 5)
    f1 = np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1)).clip(1e-15))
    trans = weights*d['changed']
    loss = np.where(np.arange(8) < lengths[:, :, None], bs, 0).sum(2)/lengths
    return np.array([(bs*weights).sum()/(n*len(channels)), f1,
                     (bs*trans).sum()/trans.sum() if trans.sum() else np.nan,
                     (err*weights).sum()/(d['den']*weights).sum(), tail(loss.ravel())])


def subject(job, b):
    idx, r = job
    d = predictions(r, b)
    mis = predictions(r, b, shift=True)
    ids = lookup(b)
    n = len(d['y'])
    rng = np.random.default_rng([CFG['seed'], idx])
    lengths = np.stack((np.full(n, 4), rng.choice([2, 8], n, p=[2/3, 1/3])))
    shuffle = rng.permutation(np.repeat(np.arange(2), n)).reshape(2, n)
    # Integrate a symmetric hint error exactly over the two possible hints.
    # CVaR uses realized hints on paired cycles, with common uniforms across epsilon.
    uniforms = rng.random((2, n))
    all_rows, curves, sweeps = {}, {}, {}
    for size in CFG['budgets']:
        def value(m, s=MIX, data=d):
            mode = LOCAL if m == LOCAL else ids[size, m, s]
            return data['losses'][mode]
        arrays = {}
        for m in ALL:
            arrays[m] = np.stack([value(m, s if m in (HS, CSI) else MIX) for s in [R, J]])
        arrays[SHUFFLE] = arrays[CSI][shuffle, np.arange(n)]
        arrays[SHIFT] = np.stack([value(CSI, s, mis) for s in [R, J]])
        arrays[MIS_TABLE] = np.stack([value(TABLE, MIX, mis)]*2)
        for s, sl in [(R, slice(0, 1)), (J, slice(1, 2)), (MIX, slice(0, 2))]:
            for m, pair in arrays.items():
                part = pair[sl]
                all_rows[size, s, m] = score(part, d, [R, J][sl], lengths[sl])
                curves[size, s, m] = np.stack((part[..., 0].mean((0, 1)),
                                               part[..., 1].mean((0, 1))/d['den'].mean(0)), 1)
            for m in (HS, CSI):
                for eps in CFG['epsilon']:
                    true, wrong = arrays[m], arrays[m][::-1]
                    loss = (1-eps)*true+eps*wrong
                    realized = np.where((uniforms < eps)[:, :, None, None], wrong, true)
                    row = score(realized[sl], d, [R, J][sl], lengths[sl])
                    expected = score(loss[sl], d, [R, J][sl], lengths[sl])
                    row[[0, 2, 3]] = expected[[0, 2, 3]]
                    sweeps[size, s, m, eps] = row
    return (r['id'], all_rows, curves, sweeps,
            dict(starts=n, T2=int((lengths[1] == 2).sum()), T8=int((lengths[1] == 8).sum()),
                 shuffled_J=int(shuffle.sum()), shuffled_errors=int((shuffle != np.arange(2)[:, None]).sum())))


def simplex_lp(cost):
    sol = linprog(cost, A_eq=np.ones((1, len(cost))), b_eq=[1.],
                  bounds=(0, 1), method='highs')
    assert sol.success and abs(sol.fun-min(cost)) < 1e-8
    return sol.x


def lp_block(block):
    return np.stack([simplex_lp(cost) for cost in block])


def summary_stats(point, resampled, loo):
    ordered = np.sort(resampled)
    return dict(mean=float(point), LOO_min=float(loo.min()),
                **{k: float(ordered[i-1]) for k, i in CFG['order'].items()})


def ordinary(v, weights, loo):
    valid = np.isfinite(v)
    if not valid.all():
        # A subject with no transitions has no defined conditional Brier.
        assert valid.any()
        def conditional(w):
            return (w[:, valid]@v[valid])/w[:, valid].sum(1)
        return summary_stats(v[valid].mean(), conditional(weights), conditional(loo))
    return summary_stats(v.mean(), weights@v, loo@v)


def metrics(v):
    return dict(zip(METRICS, map(float, np.nanmean(v, axis=0))))


def csv_write(name, cols, rows):
    path = OUT/name
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(cols)
        for row in rows:
            writer.writerow([('' if np.isnan(a) else format(a, '.12g'))
                             if isinstance(a, (np.floating, float)) else a for a in row])
    assert path.stat().st_size < 1400000


def decision(info, audit):
    est = info['paired']
    limits = CFG['MES']
    def win(k, mes):
        return est[k]['mean'] >= limits[mes] and est[k]['LCB_98.75'] > 0
    tests = dict(
        decay_crosses=all(audit[k]['64']['crosses'] for k in ('dev_train', 'dev_cal')),
        reversal=est['D_R']['mean'] >= limits['reversal'] and est['D_J']['mean'] <= -limits['reversal'],
        beats_fixed=win(HULL, 'fixed'),
        beats_HSMM=win(HS, 'classical'),
        beats_cal_locked=win('cal_locked', 'classical'),
        beats_dynamic_classical=win('dynamic_classical', 'classical'),
        shuffle_attenuation=est['shuffle_attenuation']['LCB_98.75'] > 0,
        eog_attenuation=est['EOG_attenuation']['mean'] > 0 and est[TABLE]['mean'] > 0,
        EEG_noninferior=info['NMSE_relative_change'] <= limits['noninferiority'],
        tail_noninferior=info['CVaR_relative_change'] <= limits['noninferiority'])
    return tests


def evaluate(people, b, summary, workers):
    n = len(people)
    assert n == 30 and summary['selftest']['status'] == 'PASS'
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(partial(subject, b=b), enumerate(people)))
    print('All subjects decoded. Solving paired bootstrap LPs.', flush=True)
    ids = [r[0] for r in rows]
    def stack(i):
        return {k: np.stack([r[i][k] for r in rows]) for k in rows[0][i]}
    values, curves, sweeps = map(stack, (1, 2, 3))
    summary['sampled_cycles'] = {r[0]: r[4] for r in rows}
    draws = np.random.default_rng(CFG['seed']).integers(n, size=(CFG['bootstrap'], n))
    weights = np.array([np.bincount(row, minlength=n) for row in draws])/n
    loo = (1-np.eye(n))/(n-1)
    samples = np.vstack((np.ones(n)/n, weights, loo))
    summary['budgets'] = {}
    for size in CFG['budgets']:
        # One common timeshare for the equal-channel objective. No CSI in the LP.
        fixed = np.stack([values[size, MIX, m][:, 0] for m in FIXED], 1)
        costs = samples@fixed
        with ProcessPoolExecutor(workers) as pool:
            lp = np.vstack(list(pool.map(lp_block, np.array_split(costs, workers*4))))
        share = lp[0]
        info = dict(main={}, paired={}, fixed_LP=dict(shares=dict(zip(FIXED, share.tolist())),
                    solves=len(samples), objective='equal mixture Brier'), score_statistics={})
        summary['budgets'][str(size)] = info
        for s in CHANNELS:
            values[size, s, HULL] = sum(v*values[size, s, m] for m, v in zip(FIXED, share))
            curves[size, s, HULL] = sum(v*curves[size, s, m] for m, v in zip(FIXED, share))
            info['main'][s] = {}
            for m in [*ALL, HULL, SHUFFLE, SHIFT, MIS_TABLE]:
                v = values[size, s, m]
                info['main'][s][m] = metrics(v)
                if s == MIX:
                    info['score_statistics'][m] = {key: ordinary(v[:, i], weights, loo)
                                                  for i, key in enumerate(METRICS)}
        def bs(m, s=MIX):
            return values[size, s, m][:, 0]
        info['age_decay'] = {s: (curves[size, s, SLOW][:, :, 0]-
                                  curves[size, s, FAST][:, :, 0]).mean(0).tolist() for s in CHANNELS}
        lock = summary['calibration']['locked_classical'][str(size)]['method']
        info['cal_locked'] = lock
        contrasts = {m: bs(m)-bs(CSI) for m in ALL if m != CSI}
        contrasts.update(D_R=bs(SLOW, R)-bs(FAST, R), D_J=bs(SLOW, J)-bs(FAST, J),
                         cal_locked=bs(lock)-bs(CSI), shuffle_attenuation=bs(SHUFFLE)-bs(CSI),
                         EOG_attenuation=(bs(TABLE)-bs(CSI))-(bs(MIS_TABLE)-bs(SHIFT)))
        info['paired'] = {k: ordinary(v, weights, loo) for k, v in contrasts.items()}
        classical = samples@np.column_stack([bs(m) for m in CLASSICAL])
        cand = samples@bs(CSI)
        def dynamic(v):
            return summary_stats(v[0], v[1:-n], v[-n:])
        info['paired'][HULL] = dynamic((costs*lp).sum(1)-cand)
        info['paired']['dynamic_classical'] = dynamic(classical.min(1)-cand)
        for j, key in enumerate(METRICS):
            obs = np.column_stack([values[size, MIX, m][:, j] for m in FIXED])
            valid = np.isfinite(obs).all(1)
            estimates = (samples[:, valid]@obs[valid])/samples[:, valid].sum(1)[:, None]
            info['score_statistics'][HULL][key] = dynamic((estimates*lp).sum(1))
        main = info['main'][MIX]
        best = min([m for m in ALL if m != CSI], key=lambda m: main[m][METRICS[-1]])
        info['tail_control'] = best
        info['CVaR_relative_change'] = main[CSI][METRICS[-1]]/main[best][METRICS[-1]]-1
        info['NMSE_relative_change'] = main[CSI]['EEG_NMSE']/main[AR]['EEG_NMSE']-1
        info['missing_transition_subjects'] = {s: int(np.isnan(values[size, s, CSI][:, 2]).sum())
                                               for s in CHANNELS}
    tests = decision(summary['budgets']['64'], summary['preaudit'])
    summary.update(gates=tests, failed=[k for k, v in tests.items() if not v],
                   unlock_holdout=all(tests.values()), status='DEV_EVAL_COMPLETE')
    cols = ['budget_B', 'channel', 'method']
    csv_write('per_subject_metrics.csv', ['subject_id']+cols+METRICS,
              ([sid, *k, *v[i]] for i, sid in enumerate(ids) for k, v in values.items()))
    csv_write('age_decay_curves.csv', cols+['age', 'Brier', 'EEG_NMSE'],
              ([*k, h, *r] for k, v in curves.items() for h, r in enumerate(v.mean(0))))
    sweep = [[*k, *np.nanmean(v, axis=0)] for k, v in sweeps.items()]
    sweep.extend([*k, '', *np.nanmean(v, axis=0)] for k, v in values.items()
                 if k[-1] not in (HS, CSI))
    csv_write('misprediction_and_budget_sweep.csv', cols+['epsilon']+METRICS, sweep)
