"""Describe receiver gains at different levels of within-frame fading, conditional on mean SNR."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "states", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--keys", nargs=3, default=["condition", "source_id", "draw"],
                        metavar=("CONDITION", "SOURCE", "REPEAT"))
    parser.add_argument("--state-keys", nargs=3, metavar=("CONDITION", "SOURCE", "REPEAT"))
    parser.add_argument("--mean-snr-db", required=True,
                        help="dB transform of frame mean of linear true block SNR")
    parser.add_argument("--dispersion-db", required=True, help="Across-block standard deviation in dB")
    parser.add_argument("--arms", nargs="+", required=True, help="Adapted blind first, then comparators")
    args = parser.parse_args()
    by_event = defaultdict(dict)
    for row in rows(args.scores):
        if row["arm"] in args.arms:
            event = tuple(row[k] for k in args.keys)
            assert row["arm"] not in by_event[event], (event, row["arm"])
            by_event[event][row["arm"]] = (float(row["psnr"]), float(row["dists"]))
    assert by_event and all(set(arms) == set(args.arms) for arms in by_event.values())

    states = {}
    for row in rows(args.states):
        event = tuple(row[k] for k in (args.state_keys or args.keys))
        stat = float(row[args.mean_snr_db]), float(row[args.dispersion_db])
        assert all(math.isfinite(s) for s in stat)
        if event in states:
            assert stat == states[event], event
        states[event] = stat
    assert by_event.keys() == states.keys()

    results = []
    for condition in sorted({event[0] for event in states}):
        subset = sorted((e for e in states if e[0] == condition), key=lambda e: (states[e][0], e[1:]))
        selected = {"less_variable": [], "more_variable": []}
        for b in range(5):
            strength_bin = subset[len(subset) * b // 5:len(subset) * (b + 1) // 5]
            ordered = sorted(strength_bin, key=lambda e: (states[e][1], e[1:]))
            count = len(ordered) // 4
            if count == 0 or states[ordered[count - 1]][1] >= states[ordered[-count]][1]:
                raise ValueError("Insufficient observations or variability in a mean-SNR bin")
            selected["less_variable"].extend(ordered[:count])
            selected["more_variable"].extend(ordered[-count:])
        for group, events in selected.items():
            for arm in args.arms[1:]:
                results.append(dict(condition=condition, group=group, arm=arm, baseline=args.arms[0],
                                    events=len(events), sources=len({e[1] for e in events}),
                                    mean_of_frame_snr_db=mean(states[e][0] for e in events),
                                    mean_within_frame_snr_sd_db=mean(states[e][1] for e in events),
                                    delta_psnr=mean(by_event[e][arm][0] - by_event[e][args.arms[0]][0] for e in events),
                                    delta_dists=mean(by_event[e][arm][1] - by_event[e][args.arms[0]][1] for e in events)))
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
