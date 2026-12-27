"""Cluster-weighted summaries and exact interpolated ROC at a common FPR."""
import json

import numpy as np
from scipy.special import expit

from backbone import SEED, SIGMAS
from receiver import ARMS, VIEW_OF

REPLICATES = 2000


def write_log(path, data, y):
    keys = list(data)
    with path.open('w') as out:
        for obs, values in zip(y.tolist(), zip(*(data[k].tolist() for k in keys)), strict=True):
            record = dict(zip(keys, values), Y=obs)
            out.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')


def read_log(path):
    with path.open() as stream:
        first = json.loads(next(stream))
        cols = {k: [v] for k, v in first.items()}
        for row in stream:
            for k, v in json.loads(row).items():
                cols[k].append(v)
    return {k: np.asarray(v) for k, v in cols.items()}


def tail_at_fpr(g, rare, pair, weights):
    """Each bootstrap replicate gets its own ROC, interpolating within tied scores."""
    def ordered(mask):
        order = np.argsort(-g[mask], kind='stable')
        return -g[mask][order], pair[mask][order]

    neg, nc = ordered(~rare)
    pos, pc = ordered(rare)
    n_lo, n_hi, p_lo, p_hi = [scores.searchsorted(neg, side=side)
                                for scores in (neg, pos) for side in ('left', 'right')]
    result = []
    for start in range(0, len(weights), 64):
        w = weights[start:start+64]
        def cumulative(index):
            return np.pad(w[:, index].cumsum(1, dtype=np.int32), ((0, 0), (1, 0)))
        cn, cp = cumulative(nc), cumulative(pc)
        target = cn[:, -1] / 20
        assert target.min() > 0 and cp[:, -1].min() > 0
        boundary = (cn[:, 1:] >= target[:, None]).argmax(1)
        row = np.arange(len(w))
        n0, n1 = cn[row, n_lo[boundary]], cn[row, n_hi[boundary]]
        p0, p1 = cp[row, p_lo[boundary]], cp[row, p_hi[boundary]]
        fraction = (target - n0) / (n1 - n0)
        result.append((p0 + fraction * (p1 - p0)) / cp[:, -1])
    return np.concatenate(result)


def estimate(data, weights):
    """All clusters have the full balanced grid, so centered regressors are orthogonal."""
    result = {}
    n = weights.shape[1]
    wf = weights.astype(float)
    for tier in [None, *SIGMAS]:
        mask = np.ones(len(data['S']), bool) if tier is None else data['sigma'] == tier
        pair = data['pair'][mask]
        rare = data['X'][mask] == 1
        s, level = data['S'][mask], data['L_star'][mask]
        ds, dl = s - s.mean(), level - level.mean()
        eligible = s >= 2.4
        assert np.all(np.bincount(pair) == len(pair)//n)
        assert abs(ds @ dl / len(ds)) < 1.e-12
        def total(v):
            return wf @ np.bincount(pair, weights=v, minlength=n)

        num_rare = total(rare)
        num_common = len(pair) - num_rare
        methods = {}
        for arm, view in zip(ARMS, VIEW_OF):
            g, q = data[arm+'_logit'][mask], data[arm+'_q'][mask]
            assert np.array_equal(expit(g), q)
            beta = total(g*ds) / (ds @ ds)
            gamma = total(g*dl) / (dl @ dl)
            # The >= decision rule always assigns a posterior tie to +1.
            vals = dict(alpha=total(g)/len(pair) - beta*s.mean() - gamma*level.mean(),
                        beta_S=beta, gamma_L=gamma,
                        posterior_mse=total((q-expit(level))**2)/len(pair),
                        brier=total((q-rare)**2)/len(pair),
                        rare_accuracy=total(rare & (g >= 0))/num_rare,
                        common_accuracy=total(~rare & (g < 0))/num_common,
                        accuracy=total(rare == (g >= 0))/len(pair),
                        tail_recall_at_5pct_fpr=tail_at_fpr(
                            g[eligible], rare[eligible], pair[eligible], weights))
            if view:
                for key in ['psnr', 'feature_distance']:
                    vals[key] = total(data[view+'_'+key][mask])/len(pair)
                vals['visual_binary_accuracy'] = total(
                    rare == (data[view+'_g'][mask] >= 0))/len(pair)
            methods[arm] = vals
        comparisons = {}
        for k in [2, 3, 4, 6]:
            ref, adapt = methods[ARMS[k]], methods[ARMS[5]]
            comparisons['Adaptive-True-CSI_vs_'+ARMS[k]] = dict(
                relative_mse_reduction=1 - adapt['posterior_mse']/ref['posterior_mse'],
                mse_reduction=ref['posterior_mse']-adapt['posterior_mse'],
                tail_gain_pp=100*(adapt['tail_recall_at_5pct_fpr']-ref['tail_recall_at_5pct_fpr']),
                accuracy_gain_pp=100*(adapt['accuracy']-ref['accuracy']))
        comparisons['Killer-Global-2Weight_vs_Uncalibrated-GenRx'] = dict(
            relative_mse_reduction=1-methods[ARMS[4]]['posterior_mse']/methods[ARMS[2]]['posterior_mse'])
        result['pooled' if tier is None else str(tier)] = dict(arms=methods, paired=comparisons)
    result['interactions'] = {
        arm: dict(beta_low_minus_high=result[str(SIGMAS[-1])]['arms'][arm]['beta_S'] -
                  result[str(SIGMAS[0])]['arms'][arm]['beta_S']) for arm in ARMS}
    return result


def map_leaves(fn, *trees):
    if isinstance(trees[0], dict):
        return {k: map_leaves(fn, *(t[k] for t in trees)) for k in trees[0]}
    return fn(*trees)


def verify_log(path, data, y):
    n = data['pair'].max()+1
    ones = np.ones((1, n), dtype=np.int32)
    before = estimate(data, ones)
    write_log(path, data, y)
    replay = read_log(path)
    assert np.array_equal(replay.pop('Y'), y)
    assert replay.keys() == data.keys()
    for k, v in data.items():
        assert np.array_equal(replay[k], v), k
    after = estimate(replay, ones)
    errors = []
    map_leaves(lambda a, b: errors.append(float(abs(a[0]-b[0]))), before, after)
    assert max(errors) < 1.e-12
    return replay, max(errors)


def summarize(data):
    n = int(data['pair'].max()+1)
    rng = np.random.default_rng(SEED+100)
    weights = np.vstack([np.ones(n, dtype=np.int32),
                         rng.multinomial(n, np.full(n, 1/n), REPLICATES).astype(np.int32)])
    def interval(v):
        return dict(estimate=float(v[0]), ci95=np.quantile(v[1:], [.025, .975]).tolist())
    return map_leaves(interval, estimate(data, weights))
