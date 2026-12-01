"""Check whether a fixed-protection hard-image subset also benefits under fresh fading draws."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.events.open(encoding='utf-8-sig', newline='') as stream:
        measured = list(csv.DictReader(stream))
    ids = sorted({r['source_id'] for r in measured})
    assert len(ids) == 500
    observations = {}
    for r in measured:
        if r['arm'] in {'fixed', 'adaptive'}:
            key = (int(r['snr_db']), r['arm'], r['source_id'], int(r['repeat']))
            assert key not in observations
            observations[key] = (float(r['psnr']), float(r['dists']))
    assert len(observations) == 2*2*500*4 and np.isfinite(list(observations.values())).all()
    results = []
    for snr in (4, 10):
        groups = {arm:np.array([[observations[snr,arm,s,k] for k in range(4)] for s in ids])
                  for arm in ('fixed', 'adaptive')}
        for ranking, evaluation in (([0,1], [2,3]), ([2,3], [0,1])):
            ranking_mean = groups['fixed'][:,ranking,0].mean(1)
            chosen = np.argsort(ranking_mean, kind='stable')[:50]
            fixed, adaptive = (groups[a][:,evaluation,:].mean(1) for a in ('fixed','adaptive'))
            differences = (adaptive-fixed)[chosen]
            results.append(dict(snr_db=snr, ranked_on_repeats='-'.join(map(str,ranking)),
                                measured_on_repeats='-'.join(map(str,evaluation)), sources=50,
                                fixed_psnr=fixed[chosen,0].mean(), adaptive_psnr=adaptive[chosen,0].mean(),
                                delta_psnr=differences[:,0].mean(), delta_dists=differences[:,1].mean(),
                                improved_psnr=int((differences[:,0]>0).sum()),
                                population_p10_difference=np.quantile(adaptive[:,0],.1)-np.quantile(fixed[:,0],.1)))
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
