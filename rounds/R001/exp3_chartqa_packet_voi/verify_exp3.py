"""Independent replay of EXP-3 logs and paired intervals without the QA pipeline."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def verify(out, summary):
    rows = read_rows(out/'dev_per_sample.jsonl')
    audit = read_rows(out/'dev_filter.jsonl')
    assert hashlib.sha256((out/'dev_per_sample.jsonl').read_bytes()).hexdigest() == summary['log']['sha256']
    assert hashlib.sha256((out/'dev_filter.jsonl').read_bytes()).hexdigest() == summary['log']['filter_sha256']
    kept = {r['qa_id']:r for r in audit if r['status']=='verified'}
    assert len(kept) == summary['filter']['verified_questions']
    assert len(rows) == len(kept)*14 == summary['log']['records']
    by_qa = defaultdict(dict)
    delta = 0.

    def check(x,y):
        nonlocal delta
        assert math.isfinite(x) and math.isfinite(y)
        delta = max(delta,abs(x-y))

    for row in rows:
        qa,link,pol = row['qa_id'],row['regime'],row['policy']
        assert row['table_sha256']==kept[qa]['table_sha256']
        assert (link,pol) not in by_qa[qa]
        by_qa[qa][link,pol] = row
        p,q = (.9,.2) if link=='Link_AB' else (.2,.9)
        bits = row['bits']
        assert bits['bits_A']==bits['bits_B']
        check(p*bits['bits_A']+q*bits['bits_B'],bits['expected_extra_bits'])
        assert bits['bits_Z']==bits['bits_Z_indices']+bits['bits_Z_header']+bits['bits_Z_pad']
        assert bits['bits_Z_indices']*4+bits['bits_B_pad']==bits['bits_A']+bits['bits_B']
        assert row['states']['Z+A+B']['loss']==0
        losses = [row['states'][s]['loss'] for s in ('Z','Z+A','Z+B','Z+A+B')]
        for k,o in row['sweep'].items():
            if o['wait']:
                mass = [(1-p)*(1-q), p*(1-q), (1-p)*q, p*q]
            else:
                mass = [1.,0.,0.,0.]
            risk = float(k)*o['wait']+math.fsum(
                m*(loss if act=='Answer' else .25)
                for m,loss,act in zip(mass,losses,o['actions']))
            check(risk,o['risk'])
            if row['wait_score'] is not None:
                assert o['wait']==int(row['wait_score']>float(k))
            if pol=='Killer-Interval-Dependency' and row['visible']['certified']:
                assert not o['wait'] and o['actions'][0]=='Answer'
    assert set(kept)==set(by_qa)
    hashes = sorted({r['table_sha256'] for r in kept.values()})
    assert len(hashes)==summary['filter']['verified_tables']
    cluster = {h:i for i,h in enumerate(hashes)}
    index = [cluster[kept[qa]['table_sha256']] for qa in by_qa]
    n = len(hashes)
    draws = np.random.default_rng(342019).multinomial(n,[1/n]*n,size=2000)
    for k,block in summary['sweep'].items():
        # Sum by table first, preserving question multiplicity.
        total = draws @ np.bincount(index)
        risks = {}
        for pol,stats in block['policies'].items():
            for field in ('wait','reject','wrong','risk'):
                vals = []
                for link in ('Link_AB','Link_BA'):
                    x = [pair[link,pol]['sweep'][k][field] for pair in by_qa.values()]
                    check(math.fsum(x)/len(x),stats['by_regime'][link][field]['mean'])
                    vals.append(x)
                pooled = np.mean(vals,axis=0)
                check(math.fsum(pooled)/len(pooled),stats[field]['mean'])
                boot = (draws @ np.bincount(index,weights=pooled))/total
                for a,b in zip(np.percentile(boot,[2.5,97.5]),stats[field]['ci95']):
                    check(a,b)
                if field=='risk':
                    risks[pol]=boot
        for pol,comp in block['true_vs'].items():
            reductions = 1-risks['Adaptive-True-VoI']/risks[pol]
            for a,b in zip(np.percentile(reductions,[2.5,97.5]),comp['ci95']):
                check(a,b)
        for pair in by_qa.values():
            assert pair['Link_AB','Adaptive-True-VoI']['sweep'][k]['wait']==pair['Link_BA','Adaptive-Shuffled-Link']['sweep'][k]['wait']
            assert pair['Link_BA','Adaptive-True-VoI']['sweep'][k]['wait']==pair['Link_AB','Adaptive-Shuffled-Link']['sweep'][k]['wait']
    assert delta < 1e-12
    return float(delta)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out_dir',required=True,type=Path)
    cli.add_argument('--summary_out',required=True,type=Path)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError('Verification requires assertions enabled')
    print('Maximum replay difference', verify(args.out_dir,json.loads(args.summary_out.read_bytes())))
