"""Paired cell bootstrap. The traditional envelope is reselected in each draw."""
import gzip
import json
from pathlib import Path
import numpy as np
from inputs import arguments, tiles, BOOT, DEV_HASH, PRIOR, TEST, CHANNEL, CHANNELS
from experiment import METHODS, TRAD

HERE = Path(__file__).parent


def load(raw, key):
    with gzip.open(raw/(key+'.json.gz'), 'rt') as f:
        return json.load(f)


def interval(x, samples):
    lcb, low, high = np.quantile(samples, [.0125, .025, .975])
    return dict(point=float(x), ci95=[float(low), float(high)], lcb9875=float(lcb))


def ratio(a, b):
    return float(a/b) if b else None


def summarize(docs, screen):
    cells = sorted({d['tile'].split('_')[0] for d in docs})
    assert len(cells) == 12 and len(docs) == 60
    ids = np.random.default_rng(BOOT).integers(12, size=(10000, 12))
    weights = np.array([(ids == i).sum(1) for i in range(12)]).T/12
    groups = {}
    false = 0
    nqueries = 0
    for side in (128, 256):
        subset = [d for d in docs if d['side'] == side]
        for key in subset[0]['cases']:
            protocol, budget = key.split('_')
            total = 80 if protocol == 'A' else 560
            for ch, name in enumerate(CHANNELS):
                counts = np.zeros((12, len(METHODS), 4), np.int64)
                chains = {m: [] for m in ('witness', 'hybrid')}
                wire = np.zeros((len(METHODS), 5))
                positives = initial = 0
                for d in subset:
                    i = cells.index(d['tile'].split('_')[0])
                    case = d['cases'][key]
                    positives += case['positives']*8
                    initial += case['initial_unknown']*8
                    for j, m in enumerate(METHODS):
                        r = case['methods'][m]
                        states = r['received'][ch*8:ch*8+8]
                        for s in states:
                            counts[i, j] += r['states'][str(s)]['counts']
                        for layer in r['ledger']:
                            wire[j] += [layer[k] for k in ('content', 'length', 'parity', 'padding', 'header_crc')]
                        if m in chains:
                            chains[m].extend((row, states.count(3)) for row in case['chains'][m])
                denom = len(subset)*total*8
                false += int(counts[:, :, 3].sum())
                nqueries += denom*len(METHODS)
                scores = counts[:, :, 0]/(denom//12)
                resampled = weights@scores
                mean = scores.mean(0)
                traditional = [list(METHODS).index(m) for m in TRAD]
                best = traditional[np.argmax(mean[traditional])]
                w = list(METHODS).index('witness')
                result = dict(best_traditional=list(METHODS)[best],
                              G2=interval(mean[w]-mean[best],
                                          resampled[:, w]-resampled[:, traditional].max(1)),
                              queries=denom, positive=positives, rough_unknown=initial,
                              methods={}, comparisons={}, chains={})
                for j, m in enumerate(METHODS):
                    overall, pos, extra, err = map(int, counts[:, j].sum(0))
                    result['methods'][m] = dict(**interval(mean[j], resampled[:, j]),
                                                certified=overall, positive=ratio(pos, positives),
                                                negative=ratio(overall-pos, denom-positives),
                                                rough_unknown=ratio(extra, initial),
                                                mean_bytes=(wire[j]/len(subset)).tolist())
                for left, right in [('witness', m) for m in ('scatter', 'uncertainty', 'coarse',
                                                             'refine', 'tree', 'prior', 'planes')] + [
                        ('hybrid', 'tree'), ('hybrid', 'hybrid_base')]:
                    i, j = map(list(METHODS).index, [left, right])
                    result['comparisons'][left+'-'+right] = interval(mean[i]-mean[j],
                                                                     resampled[:, i]-resampled[:, j])
                for m, rows in chains.items():
                    def stat(k):
                        return sum(r[k] for r, _ in rows)
                    result['chains'][m] = dict(
                        count=len(rows), high=stat('high'), coded_bytes=stat('bytes'),
                        mean_bytes=ratio(stat('bytes'), len(rows)), new_unseen=stat('new'),
                        alone_unseen=stat('standalone'), multi_window=sum(r['windows'] >= 2 for r, _ in rows),
                        reused_fraction=ratio(sum(r['new'] > 0 for r, _ in rows), len(rows)),
                        redundant_fraction=ratio(stat('overlap'), stat('standalone')),
                        delivered_new_unseen=sum(r['new']*ok for r, ok in rows),
                        delivered_chain_uses=sum(ok for _, ok in rows),
                        delivered_reused_fraction=ratio(sum(ok for r, ok in rows if r['new']),
                                                        sum(ok for _, ok in rows)))
                if (protocol, side, budget, name) == ('B', 128, '2048', 'IID'):
                    result['cell_coverage'] = {
                        cell: dict(zip(METHODS, scores[i].tolist())) for i, cell in enumerate(cells)}
                groups[f'{protocol}_{side}_{budget}_{name}'] = result
    key = 'B_128_2048_IID'
    primary = groups[key]
    passed = bool(false == 0 and primary['G2']['lcb9875'] > .05 and
                  primary['chains']['witness']['delivered_new_unseen'] > 0)
    return dict(experiment='R005-EXP2', split='dev', manifest_sha256=DEV_HASH,
                cells=cells, primary=key, methods=METHODS, traditional=TRAD,
                independent_units=12, tile_counts={'128': 48, '256': 12}, evaluation_count=nqueries,
                windows_per_tile=80, prior_windows_per_tile=64, paired_traces_per_channel=8,
                unseen_windows=sum(d['unseen'] for d in docs), false_certifications=false,
                primary_unseen_windows=sum(d['unseen'] for d in docs if d['side'] == 128),
                thresholds_fraction=dict(A=[.5], B=[.2, .3, .4, .5, .6, .7, .8]),
                channel=dict(IID=.2, GE4=dict(initial_bad=.2, good_to_bad=.0625, bad_to_good=.25)),
                calibration_bytes=8, payload_per_packet=60, wire_packet_bytes=64,
                conditions=dict(primary_budget=2048, primary_packets=32, sensitivity_budgets=[1024, 4096]),
                capacity_stop={k: v >= .95 for k, v in screen['iid_full'].items()},
                confidence='paired cell bootstrap, percentile, 10000 draws, fractions',
                seeds=dict(prior=PRIOR, test=TEST, channel=CHANNEL, bootstrap=BOOT),
                wire_order=['content_including_calibration_and_indices', 'length', 'parity',
                            'padding', 'header_crc'], feedback_bytes=0, gpu_hours=0,
                cpu_seconds_main=sum(d['cpu_seconds'] for d in docs),
                screen_cpu_seconds=screen['cpu_seconds'], capacity_iid=screen['iid_full'],
                primary_gate_fraction=.05, passes_dev_gate=passed,
                primary_decision='eligible_for_review' if passed else 'stop_dev',
                groups=groups)


if __name__ == '__main__':
    args = arguments()
    summary = summarize([load(args.raw, k) for k, _ in tiles(args)],
                        json.loads((args.raw/'screen.json').read_text()))
    out = HERE/'dev_summary.json'
    out.write_text(json.dumps(summary, indent=1, allow_nan=False)+'\n')
    assert out.stat().st_size < 600000
    print(summary['primary_decision'], summary['groups'][summary['primary']]['G2'])
