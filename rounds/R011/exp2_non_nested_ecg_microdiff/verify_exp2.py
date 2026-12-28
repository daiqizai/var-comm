"""Standalone result audit. No waveform access or retraining required."""
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE/'results'


def read(name, expected=None):
    buf = (OUT/name).read_bytes()
    if expected:
        assert hashlib.sha256(buf).hexdigest() == expected
    if name.endswith('.jsonl'):
        return [json.loads(row) for row in buf.splitlines()]
    return json.loads(buf)


def verify():
    summary = read('dev_summary.json')
    frozen = read('frozen_params_sha256.json', summary['sha256_frozen'])
    theory = read('theory_certificate.json', summary['sha256_theory'])
    for source, sha in frozen['sha256_sources'].items():
        assert hashlib.sha256((BASE/source).read_bytes()).hexdigest() == sha
    assert len(theory['sweep']) == 40 and len(theory['slide']) == 101
    for point in theory['sweep'] + [theory['boundary']]:
        for measure in ['risk','mmse']:
            assert point['nested'][measure] <= point['q33'][measure]
        if point['delta'] <= 1/12:
            assert point['q34']['mi_bits'] == 0
            assert point['q34']['risk'] == .5
            assert point['q34']['mmse'] > point['q33']['mmse']
    draw = np.random.default_rng(20261228).integers(100, size=(20000,100))
    patients = None
    decisions = []
    assert len(summary['experiments']) == 6
    for name, group in summary['experiments'].items():
        rows = read(group['entities_file'],group['entities_sha256'])
        stats = read('bootstrap_'+name+'.json',group['stats_sha256'])
        ids = [r['patient_id'] for r in rows]
        if patients is None:
            patients = ids
        assert patients == ids and len(set(ids)) == len(ids) == 100
        pos = np.array([r['positive_n'] for r in rows])
        valid = (pos>0)&(pos<32000)
        np.testing.assert_equal(valid.sum(0),summary['eligible_ber'])
        data = {}
        assert len(group['means']) == 13
        for scheme, means in group['means'].items():
            x = np.array([r['metrics'][scheme] for r in rows],float)
            assert x.shape == (100,4,8)
            assert (x[:,:,:2]>=0).all()
            for r,rx in enumerate(summary['receiver_order']):
                np.testing.assert_equal(np.isfinite(x[:,r,2::2]),valid)
                np.testing.assert_equal(np.isfinite(x[:,r,3::2]),pos<32000)
                for j,metric in enumerate(summary['metric_order']):
                    agg = stats['absolute'][scheme][rx][metric]
                    np.testing.assert_allclose(np.nanmean(x[:,r,j]),means[rx][metric],atol=1e-12)
                    assert agg['G'] == np.isfinite(x[:,r,j]).sum() and agg['B_valid']==20000
            data[scheme] = x
        family = name.split('_')[1]
        a = data[f'Sym_{family}_3_3_32B']
        b = data[f'Unilat_NonNested_{family}_3_4_34B']
        c = data['Nested_BoundaryPreserving_3_4_34B']
        for r in (2,3):
            test = group['gate_tests']['q50'][summary['receiver_order'][r]]
            loss = b[:,r,2]-a[:,r,2]
            rel = b[:,r,1][draw].mean(1)/a[:,r,1][draw].mean(1)-1
            ber = np.nanmean(loss[draw],axis=1)
            for key,values in [('ber_increase',ber),('diff_increase',rel)]:
                np.testing.assert_allclose(np.quantile(values,[.0125,.9875,.05,.95]),
                    [test[key][bound] for bound in ['LCB_98.75','UCB_98.75','LCB_95','UCB_95']],
                    atol=1e-12)
            gates = dict(node_drop=b[:,r,0].mean()<=.90*a[:,r,0].mean(),
                         ber_increase=np.nanmean(loss)>=.02 and np.quantile(ber,.0125)>0,
                         diff_increase=b[:,r,1].mean()>=1.05*a[:,r,1].mean()
                                       and np.quantile(rel,.0125)>0,
                         nested_recovery=np.nanmean(loss)>0 and
                                         np.nanmean(b[:,r,2]-c[:,r,2])>=.5*np.nanmean(loss))
            assert gates == test['gates'] and all(gates.values()) == test['all_pass']
            if name in ('raw_Uniform','raw_LloydMax'):
                decisions.append(all(gates.values()))
    assert len(decisions)==4 and all(decisions)==summary['unlock_holdout_recommended']
    print('Verified source and result hashes, 600 patient rows, all means, primary '
          'bootstrap bounds and gate decisions.')


if __name__=='__main__':
    verify()
