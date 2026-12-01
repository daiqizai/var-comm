"""Describe how many individual source images gain or lose with the fixed feedback budget."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fixed', required=True)
    parser.add_argument('--adaptive', required=True)
    parser.add_argument('--snr-column', default='snr_db')
    parser.add_argument('--repeat-column', default='repeat')
    parser.add_argument('--sources', type=int, default=500)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    events = defaultdict(dict)
    with args.events.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            arm = row['arm']
            if arm not in {args.fixed, args.adaptive}:
                continue
            key = (row[args.snr_column], row['source_id'], row[args.repeat_column])
            assert arm not in events[key], key
            values = tuple(float(row[m]) for m in ('psnr', 'dists'))
            assert all(math.isfinite(v) for v in values), key
            events[key][arm] = values

    sources = defaultdict(list)
    for (snr, source, _), record in events.items():
        assert set(record) == {args.fixed, args.adaptive}
        sources[snr, source].append(tuple(a-b for a,b in zip(record[args.adaptive], record[args.fixed])))
    assert all(len(reps) == args.repeats for reps in sources.values())
    by_snr = defaultdict(list)
    for (snr, _), reps in sources.items():
        by_snr[snr].append(tuple(map(mean, zip(*reps))))
    assert len(by_snr) == 2
    rows = []
    for snr, comparisons in sorted(by_snr.items(), key=lambda item:float(item[0])):
        assert len(comparisons) == args.sources
        psnr, dists = zip(*comparisons)
        rows.append(dict(snr_db=snr, sources=len(psnr), repeats=args.repeats,
                         median_delta_psnr=median(psnr), median_delta_dists=median(dists),
                         psnr_improves=sum(x>0 for x in psnr), dists_improves=sum(y<0 for y in dists),
                         both_improve=sum(x>0 and y<0 for x,y in comparisons),
                         gain_at_least_1db=sum(x>=1 for x in psnr), loss_at_least_1db=sum(x<=-1 for x in psnr)))
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
