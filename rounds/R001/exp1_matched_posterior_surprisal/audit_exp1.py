"""Independent point-estimate checks for EXP-1 development receipts."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit

from backbone import S_GRID, SIGMAS, digest
from receiver import ARMS, LEVELS, VIEW_OF, fit_calibration, predict
from statistics_exp1 import read_log, tail_at_fpr


def roc(g, rare):
    # Independently construct the entire tied ROC and interpolate FPR=0.05.
    _, group = np.unique(-g, return_inverse=True)
    tp = np.r_[0, np.bincount(group, weights=rare).cumsum()] / rare.sum()
    fp = np.r_[0, np.bincount(group, weights=~rare).cumsum()] / (~rare).sum()
    k = fp.searchsorted(.05)
    return tp[k-1] + (.05-fp[k-1]) * (tp[k]-tp[k-1])/(fp[k]-fp[k-1])


def check_pairs(data, rows):
    lookup = {r['mat_index']: r['digit'] for r in rows}
    assert set(np.unique(data['minus_id'])) == set(np.unique(data['plus_id'])) <= lookup.keys()
    assert len(set(data['minus_id'])) == 1530
    assert np.array_equal(data['pair'], np.repeat(np.arange(765), 96))
    grid = set(product(S_GRID, LEVELS, SIGMAS))
    assert np.array_equal(np.sort(data['sigma']), np.sort(data['shuffled_sigma']))
    assert np.max(abs(data['Lambda']-data['S']-data['L_star'])) < 1.e-13
    counts = np.zeros((10, 10), int)
    for i in range(0, len(data['pair']), 96):
        a, b = data['minus_id'][i], data['plus_id'][i]
        for minus, plus, start in [(a, b, i), (b, a, i+48)]:
            sl = slice(start, start+48)
            assert np.all(data['minus_id'][sl] == minus)
            assert np.all(data['plus_id'][sl] == plus)
            assert np.all(data['minus_digit'][sl] == lookup[minus])
            assert np.all(data['plus_digit'][sl] == lookup[plus])
            assert set(zip(data['S'][sl], data['L_star'][sl], data['sigma'][sl])) == grid
            counts[lookup[minus], lookup[plus]] += 1
    assert np.array_equal(counts, 17*(1-np.eye(10)))


def audit(manifest, out, summary):
    rows = json.loads(manifest.read_text())
    report = json.loads(summary.read_text())
    assert digest(manifest) == report['manifest_sha256']
    assert digest(out/'dev_per_sample.jsonl') == report['log_sha256']
    cal = read_log(out/'dev_cal_per_sample.jsonl')
    data = read_log(out/'dev_per_sample.jsonl')
    check_pairs(cal, rows['dev_explore'][:3500])
    check_pairs(data, rows['dev_explore'][3500:])
    assert set(cal['minus_id']).isdisjoint(data['minus_id'])
    weights = fit_calibration(cal)
    for k, w in weights.items():
        np.testing.assert_allclose(w, report['calibration'][k], atol=1.e-10, rtol=0)
    recomputed = data.copy()
    predict(recomputed, report['calibration'])
    errors = []
    for arm, view in zip(ARMS, VIEW_OF):
        for suffix in ['_q', '_logit']:
            assert np.array_equal(recomputed[arm+suffix], data[arm+suffix])
        for tier in ['pooled', *SIGMAS]:
            mask = np.ones(len(data['X']), bool) if tier == 'pooled' else data['sigma'] == tier
            g, q = data[arm+'_logit'][mask], data[arm+'_q'][mask]
            s, l = data['S'][mask], data['L_star'][mask]
            rare = data['X'][mask] == 1
            a, c, b = np.linalg.lstsq(np.column_stack([np.ones(len(l)), l, s]), g, rcond=None)[0]
            metrics = dict(alpha=a, beta_S=b, gamma_L=c, posterior_mse=np.mean((q-expit(l))**2),
                           brier=np.mean((q-rare)**2), rare_accuracy=np.mean(g[rare] >= 0),
                           common_accuracy=np.mean(g[~rare] < 0), accuracy=np.mean((g >= 0) == rare),
                           tail_recall_at_5pct_fpr=roc(g[s >= 2.4], rare[s >= 2.4]))
            if view:
                for k in ['psnr', 'feature_distance']:
                    metrics[k] = data[view+'_'+k][mask].mean()
                metrics['visual_binary_accuracy'] = np.mean((data[view+'_g'][mask] >= 0) == rare)
            expected = report['results'][str(tier)]['arms'][arm]
            assert metrics.keys() == expected.keys()
            errors.extend(abs(v-expected[k]['estimate']) for k, v in metrics.items())
    # Check the fast weighted ROC against explicit cluster replication, including ties.
    rng = np.random.default_rng(890)
    for arm in ARMS:
        ix = data['S'] >= 2.4
        pair = data['pair'][ix]
        g = data[arm+'_logit'][ix]
        rare = data['X'][ix] == 1
        w = rng.multinomial(765, np.full(765, 1/765), 6)
        for sample, value in zip(w, tail_at_fpr(g, rare, pair, w)):
            errors.append(abs(value - roc(np.repeat(g, sample[pair]), np.repeat(rare, sample[pair]))))
    print('Independent checks:', len(errors), 'max absolute difference:', max(errors))
    assert max(errors) < 1.e-12


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'out_dir', 'summary_out']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    audit(args.manifest, args.out_dir, args.summary_out)
