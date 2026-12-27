"""Stage 5 checks using only public experiment outputs and synthetic packets."""
import csv
import itertools
import json
from collections import defaultdict,Counter
import run_exp3_cadwalk_ot as lab
import numpy as np

OUT = lab.OUT

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def verify():
    summary = json.loads((OUT/'dev_summary.json').read_text())
    rng = np.random.default_rng(775)
    patterns = {}
    for n,k in lab.RS.items():
        payload = rng.bytes(512*k-2)
        packets = lab.packets(n,payload)
        if n<=16:
            subsets = list(itertools.combinations(range(n),k))
        else:
            subsets = [rng.choice(n,k,replace=False) for _ in range(1000)]
        for ix in subsets:
            assert lab.recover([packets[i] for i in ix])==payload
            assert lab.recover([packets[i] for i in ix[:-1]]) is None
        patterns[n] = len(subsets)
    x = rng.normal(size=(317,37,19))
    assert np.max(np.abs(x-lab.haar(lab.haar(x),True)))<1e-12
    groups = defaultdict(list)
    for r in read('trial_metrics.csv'):
        n = int(r['budget_packets'])
        j = (2 if r['trial'].startswith('right') else 0)+int(r['trial'][-5])-1
        seed = 60603+int(r['participant_id'][1:])*100+j
        arrivals = (np.random.default_rng(100*seed+n).random((64,n))>=.1).sum(1)
        assert np.mean(arrivals<lab.RS[n])==float(r['fail_rate'])
        assert int(r['body_bytes'])+int(r['padding_bytes'])+2==lab.RS[n]*512
        assert int(r['wire_bytes'])==n*522 and int(r['padding_bytes'])>=0
        groups[r['participant_id'],n,r['method']].append(r)
    segment_groups = defaultdict(list)
    for s in read('segments.csv'):
        segment_groups[s['participant_id'],s['trial'],s['budget_packets'],int(s['end'])-int(s['start'])].append(s)
    for block in segment_groups.values():
        assert Counter(r['two_bit'] for r in block)==Counter(r['shuffled'] for r in block)
    main = summary['cohorts']['dev_cal']['16']
    data = defaultdict(dict)
    for row in read('per_participant_metrics.csv'):
        key = row['participant_id'],int(row['budget_packets']),row['method']
        block = groups.pop(key)
        assert len(block)==4
        for f in lab.FIELDS+['Eq_received','fail_rate','encode_ms']:
            assert abs(float(row[f])-sum(float(r[f]) for r in block)/4)<1e-10
        if row['role']=='dev_cal' and key[1]==16:
            data[key[2]][key[0]] = [float(row['Eq_total']),float(row['F_ghost_total'])]
    assert not groups
    draw = np.random.default_rng(606046).integers(0,11,size=(50000,11))
    def resample(m):
        v = np.array([data[m][p] for p in sorted(data[m])])
        return v[draw].mean(1).T
    pe,pg = resample(lab.METHODS[3])
    passed = []
    for m,test in main['paired'].items():
        e,g = resample(m)
        lower = np.percentile(1-pe/e,.625)
        upper = np.percentile(100*(pg-g),99.375)
        assert abs(lower-test['LCB99_375'])<1e-12 and abs(upper-test['ghost_UCB99_375_pp'])<1e-12
        passed.append(lower>test['threshold'] and upper<=.5)
    assert all(passed)==main['all_pass']
    checks = read('solver_crosscheck.csv')
    assert len(checks)==8
    result = dict(rs_patterns=patterns,paired_comparisons=len(passed),passed=sum(map(int,passed)),
                  highs_max_diff=max(float(r['difference']) for r in checks),
                  negative_clipped=sum(int(r['negative_clipped']) for r in read('support.csv')),
                  status='PASS')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':
    verify()
