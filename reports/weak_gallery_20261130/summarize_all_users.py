"""Summarize absolute reconstruction quality by assigned user power in each four-user mixture."""
import argparse
import csv
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.events.read_bytes()).hexdigest()
    if digest != '6233ea5107327275162554de48e34c9badf4c5088a501dbce6d4b10d7e5e5266':
        raise ValueError('Input is not the registered event table')
    groups = defaultdict(dict)
    with args.events.open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            arm = row['arm']
            if arm not in ('semsic_native', 'pnoma_matched'):
                continue
            assert int(row['mask']) == 15
            key = (row['condition'], int(float(row['assigned_db'])), arm)
            event = int(row['group']), int(row['draw'])
            assert event not in groups[key]
            groups[key][event] = row
    expected_events = {(group, draw) for group in range(125) for draw in (1001, 2002)}
    assert len(groups) == 16
    with args.output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('condition', 'assigned_db', 'arm', 'attempts', 'detected',
                         'detected_and_psnr_ge20', 'mean_psnr_db', 'mean_dists'))
        for (condition, power, arm), events in sorted(groups.items()):
            assert events.keys() == expected_events
            rows = list(events.values())
            detected = [row for row in rows if int(row['delivered'])]
            writer.writerow((condition, power, arm, len(rows), len(detected),
                             sum(float(r['psnr']) >= 20 for r in detected),
                             statistics.mean(float(r['psnr']) for r in rows),
                             statistics.mean(float(r['dists']) for r in rows)))


if __name__ == '__main__':
    main()
