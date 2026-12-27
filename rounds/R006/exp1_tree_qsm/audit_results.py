"""Read-only independent checks using only the lightweight results."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def audit():
    root = Path("results")
    summary = json.loads((root/"dev_summary.json").read_text())
    with (root/"per_tree_metrics.csv").open() as f:
        raw = list(csv.DictReader(f))
    with (root/"entropy_gate.csv").open() as f:
        gate = list(csv.DictReader(f))
    assert len(gate) == len({r['physical_tree_id'] for r in gate}) == 131
    cal = {r['physical_tree_id']: r for r in gate if r['role'] == 'dev_cal'}
    assert len(cal) == 40 and len(raw) == 5000
    by_cell = defaultdict(dict)
    for r in raw:
        tree = r['physical_tree_id']
        assert r['admissible_ge_1024'] == cal[tree]['admissible_ge_1024']
        n = int(r['n_cylinders'])
        assert n == int(cal[tree]['valid_nodes'])
        spec = [tuple(map(int, b.split('/'))) for b in r['rs_spec'].split()]
        assert all(1 <= k <= nn <= 255 for nn, k in spec)
        assert sum(nn for nn, k in spec) == int(r['wire_packets']) == (n+199)//200*12
        assert sum(k for nn, k in spec) == int(r['system_packets'])
        assert sum(nn*522 for nn, k in spec) == int(r['wire_bytes'])
        assert int(r['false_complete_claims']) == 0 and 0 <= float(r['geom_max_err_mm']) <= 2
        p = float(r['erase_p'])
        if r['track'] == 'A':
            assert set(spec) == {(12, 10)}
            if r['channel'] == 'IID':
                # A fixed segment is unavailable iff erased with >=2 others.
                marginal = 1-p*(1-(1-p)**11-11*p*(1-p)**10)
                assert abs(marginal-float(r['segment_closed'])) < 1e-12
        key = (r['track'], f"{r['channel']}_{p:.2f}", r['method'])
        assert tree not in by_cell[key]
        by_cell[key][tree] = float(r['path_delivery_rate'])
        assert 0 <= by_cell[key][tree] <= 1
    assert len(by_cell) == 125
    assert Counter(len(d) for d in by_cell.values()) == {40: 125}
    for name, group in summary['cohorts'].items():
        ids = sorted(t for t, row in cal.items()
                     if name == "all_dev_cal" or row['admissible_ge_1024'] == 'True')
        assert group['n'] == len(ids)
        # Rebuild bootstrap multiplicity weights and apply them to all
        # paired differences simultaneously, independently of summarize.py.
        rng = np.random.Generator(np.random.PCG64(60601))
        indices = rng.choice(len(ids), (50000, len(ids)), replace=True)
        weights = np.zeros((50000, len(ids)))
        np.add.at(weights, (np.arange(50000)[:, None], indices), 1/len(ids))
        for track in ('A', 'B'):
            for cond, data in group[track].items():
                paths = {m: np.array([by_cell[track, cond, m][i] for i in ids])
                         for m in data['metrics']}
                for m, path in paths.items():
                    assert math.isclose(path.mean(), data['metrics'][m]['path']['mean'], abs_tol=1e-14)
                ours, = set(paths)-set(data['paired'])
                deltas = np.stack([paths[ours]-paths[m] for m in data['paired']], axis=1)
                quant = np.percentile(weights@deltas, [.625, 2.5, 97.5], axis=0)
                for j, result in enumerate(data['paired'].values()):
                    assert abs(deltas[:, j].mean()-result['mean']) < 1e-14
                    assert np.allclose(quant[:, j], [result['LCB99_375'], *result['CI95']],
                                       rtol=0, atol=1e-12)
    print("Verified 5000 rows, 250 cohort means and 230 paired intervals.")


if __name__ == '__main__':
    audit()
