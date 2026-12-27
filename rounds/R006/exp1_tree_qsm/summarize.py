"""Stand-alone aggregation from development CSVs. No archive access."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path('results')


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def interval(values, draws):
    means = values[draws].mean(axis=1)
    low, a, b = np.quantile(means, [.00625, .025, .975])
    return dict(mean=values.mean(), CI95=[a, b], LCB99_375=low)


def summarize():
    raw = read('per_tree_metrics.csv')
    gate = read('entropy_gate.csv')
    small = read('exact_small.csv')
    frozen = json.loads((OUT/'frozen.json').read_text())
    admitted = [r for r in gate if r['admissible_ge_1024'] == 'True']
    entropy = dict(source='uniform independent local displacement and radius packing, conditional on topology and reference geometry',
                   distribution_free_bound=False, eligible=len(admitted),
                   min_fano_bits_at_1pct=min(float(r['fano_bits_at_1pct']) for r in admitted),
                   unreachable=sum(int(r['unreachable']) for r in gate))
    gaps = np.array([float(r['gap']) for r in small])
    exact = dict(n=len(gaps), candidates=46200, mean_gap=gaps.mean(), max_gap=gaps.max(),
                 matches=int((abs(gaps) < 1e-12).sum()))
    claims = sum(int(r['false_complete_claims']) for r in raw)
    error = max(float(r['geom_max_err_mm']) for r in raw)
    summary = dict(gpu_hours=0., frozen=frozen, entropy=entropy, small_exact=exact,
                   false_complete_claims=claims, geom_max_err_mm=error,
                   rows=len(raw), cohorts={}, rs12_masks_verified=4096,
                   bootstrap='lexically sorted physical IDs, PCG64(60601) reset per cohort, int64 draws, linear quantiles',
                   units='rates and differences in [0,1] units, proposed minus comparator')
    eta_table = []
    metrics = ['segment_recall_rate', 'branch_delivery_rate', 'trunk_missing_rate',
               'mean_blocks_per_path', 'p95_blocks_per_path', 'mean_rs_blocks']
    indexed = {(r['track'], r['channel'], float(r['erase_p']), r['method'], r['physical_tree_id']): r
               for r in raw}
    assert len(indexed) == len(raw)
    for r in raw:
        assert int(r['wire_bytes']) == 522*int(r['wire_packets']) == 522*12*((int(r['n_cylinders'])+199)//200)
    for cohort, source in [('admissible_ge_1024', admitted), ('all_dev_cal', gate)]:
        cal = [r for r in source if r['role'] == 'dev_cal']
        ids = sorted(r['physical_tree_id'] for r in cal)
        n = len(ids)
        draws = np.random.default_rng(frozen['bootstrap_seed']).integers(n, size=(50000, n))
        short = dict(complete_522=sum(int(r['complete_522']) for r in cal),
                     complete_1044=sum(int(r['complete_1044']) for r in cal),
                     min_full_frame_B=min(int(r['short_full_frame_B']) for r in cal),
                     min_fano_bits_at_1pct=min(float(r['fano_bits_at_1pct']) for r in cal))
        group = dict(n=n, short=short, A={}, B={})
        summary['cohorts'][cohort] = group
        zmax = spread = delta = 0.
        for track in ('A', 'B'):
            methods = sorted(set(r['method'] for r in raw if r['track'] == track))
            assert len(methods) == (12 if track == 'A' else 13)
            prop = next(m for m in methods if m.startswith(('Proposed_', 'RSConvex_')))
            for channel, p in frozen['channels']:
                key = f'{channel}_{p:.2f}'
                cell = group[track][key] = dict(metrics={}, paired={})
                paths = {}
                for m in methods:
                    rows = [indexed[track, channel, p, m, i] for i in ids]

                    def values(k):
                        return np.array([float(r[k]) for r in rows])

                    paths[m] = values('path_delivery_rate')
                    res = cell['metrics'][m] = dict(path=interval(paths[m], draws),
                                                    **{k: values(k).mean() for k in metrics})
                    if channel == 'IID':
                        pred = values('path_closed').mean()
                        se = np.linalg.norm(values('path_mc_se'))/n
                        diff = paths[m].mean()-pred
                        res.update(path_closed=pred, segment_closed=values('segment_closed').mean(),
                                   mc_minus_closed=diff, mc_se=se)
                        if track == 'A':
                            zmax = max(zmax, abs(diff)/max(se, 1e-15))
                            delta = max(delta, abs(diff))
                    if track == 'A' and m.startswith('eta_'):
                        eta_table.append(dict(cohort=cohort, n=n, channel=channel, erase_p=p,
                                              eta=float(m[4:]), path_closed=res.get('path_closed', ''),
                                              path_mc=paths[m].mean(), mc_se=res.get('mc_se', ''),
                                              segment_closed=res.get('segment_closed', ''),
                                              segment_mc=res['segment_recall_rate']))
                if track == 'A':
                    spread = max(spread, np.ptp([v['segment_recall_rate'] for v in cell['metrics'].values()]))
                    if channel == 'IID':
                        assert np.ptp([v['segment_closed'] for v in cell['metrics'].values()]) < 1e-12
                for m in methods:
                    if m != prop:
                        cell['paired'][m] = interval(paths[prop]-paths[m], draws)
                if track == 'B':
                    paid = paths['Ablation_Convex_paidUEP']
                    cell['paid_vs_matching'] = {m: interval(paid-paths[m], draws) for m in methods
                                                if m.startswith(('B9_', 'B10_', 'Ablation_Convex_no'))}
        group['A_checks'] = dict(max_abs_iid_mc_minus_closed=delta, max_abs_mc_z=zmax,
                                 max_segment_spread=spread, pass_checks=bool(zmax <= 4.5 and spread <= .002))
    main = summary['cohorts']['admissible_ge_1024']
    wins = [x['LCB99_375'] for m, x in main['B']['IID_0.20']['paired'].items() if m.startswith('B')]
    assert len(wins) == 10
    summary['gate_components'] = dict(conditional_entropy=entropy['min_fano_bits_at_1pct'] > 8192,
                                      short=not (main['short']['complete_522'] or main['short']['complete_1044']),
                                      track_a=all(v['A_checks']['pass_checks'] for v in summary['cohorts'].values()),
                                      valid=claims == 0 and error <= frozen['tolerance_mm'],
                                      all_ten_strict=bool(min(wins) > 0))
    summary['go_decision'] = all(summary['gate_components'].values())
    with (OUT/'track_a_eta_sweep.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=eta_table[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(eta_table)
    (OUT/'dev_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('gate', summary['gate_components'], 'GO', summary['go_decision'])


if __name__ == '__main__':
    summarize()
