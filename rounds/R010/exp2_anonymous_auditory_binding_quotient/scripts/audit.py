"""Independent, public-file-only recomputation of rates, envelopes and ranks."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import models
import wire

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'results'


def read_csv(name):
    with (RESULT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def check():
    if not __debug__:
        raise RuntimeError('assertions required')
    doc = json.loads((RESULT/'dev_summary.json').read_text())
    assert all(x.stat().st_size < 1400000 for x in RESULT.iterdir())
    for base, key in [(ROOT,'source_sha256'), (RESULT,'output_sha256')]:
        for name, digest in doc[key].items():
            assert sha256((base/name).read_bytes()).hexdigest() == digest
    frozen = models.restore(RESULT/'frozen_params_sha256.json')
    assert frozen['protocol'] == doc['config'] == json.loads((ROOT/'configs/protocol.json').read_text())
    assert all(frozen[k] == v for k, v in doc['dev_cal'].items())
    pair = read_csv('per_pair_metrics')
    rates = read_csv('signature_rate_curve')
    chan = read_csv('channel_correlation_pareto')
    assert (len(pair), len(rates), len(chan)) == (44*19, 38, 57)
    metrics = ['binding_error','attributed_word_recall','total_word_recall','mel_nmse']
    means = {}
    for r in rates:
        assert sum(int(r[k]) for k in ('acoustic','content','k')) == 134
        n = 34 if r['split']=='dev_eval' else 10
        block = sorted([p for p in pair if p['method']==r['method'] and p['split']==r['split']],
                       key=lambda p:p['pair_id'])
        assert len(block) == len({p['pair_id'] for p in block}) == n
        assert all(int(p['trials']) == 16 for p in block)
        x = np.array([[float(p[k]) for k in metrics] for p in block])
        for j, key in enumerate(metrics):
            v = doc['tables'][r['split']]['metrics'][r['method']][key]
            assert abs(float(r[key])-v) < 1e-12 and abs(x[:, j].mean()-v) < 1e-12
        if n == 34:
            means[r['method']] = x[:, 0]
    assert len(means) == 19
    draws = np.random.default_rng(20261002).integers(34, size=(20000, 34))
    estimates = {n:np.r_[x.mean(), (x.sum()-x)/33, x[draws].mean(1)] for n,x in means.items()}
    for method, stats in doc['bootstrap'].items():
        for group in stats.values():
            delta = np.minimum.reduce([estimates[o] for o in group['opponents']])-estimates[method]
            sorted_boot = np.sort(delta[35:])
            for key, v in zip(('mean','LOO_min','LCB_95','LCB_98.75','LCB_99.375'),
                              [delta[0],delta[1:35].min(),*sorted_boot[[999,249,124]]]):
                assert abs(group['binding_gain'][key] - v) < 1e-12
    for r in chan:
        v = doc['tables']['dev_eval']['metrics'][r['method']]
        j = float(r['p11'])
        assert abs(float(r['attributed_word_recall']) - (j*v[metrics[1]]+(.6-j)*v[metrics[2]])) < 1e-12
        assert abs(float(r['mel_nmse']) - (.4+.6*v[metrics[3]])) < 1e-12
        assert abs(float(r['joint_binding_error']) - j*v[metrics[0]]) < 1e-12
    if means[wire.DIRECT].mean()-means[frozen['candidate']].mean() < .05:
        assert not doc['unlock_holdout']
    print('PASS: public hashes, 836 pair rows, 38 rates, 30 paired comparisons, 57 channel rows')


if __name__ == '__main__':
    check()
