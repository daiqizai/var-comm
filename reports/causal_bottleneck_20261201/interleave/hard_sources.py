"""Assess the same hard images in four arms, selecting and measuring on disjoint repeats."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def events(path, ids):
    """Return arrays indexed by SNR, arm, source, repeat and metric."""
    scores = np.full((2, 2, 500, 4, 2), np.nan)
    positions = {source: i for i, source in enumerate(ids)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] not in ("fixed", "adaptive"):
                continue
            repeat = int(row["repeat"])
            assert 0 <= repeat < 4
            key = ((4, 10).index(int(row["snr_db"])), ("fixed", "adaptive").index(row["arm"]),
                   positions[row["source_id"]], repeat)
            assert np.isnan(scores[key]).all() and abs(float(row["total_energy"]) - 14080) < .02
            scores[key] = float(row["psnr"]), float(row["dists"])
    assert np.isfinite(scores).all()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=HERE.parents[1] / "causal_retransmit_20261201" / "result")
    parser.add_argument("--interleaved", type=Path, default=HERE / "result")
    parser.add_argument("--out", type=Path, default=HERE / "hard_sources.csv")
    args = parser.parse_args()
    manifest = json.loads((args.original / "common500.json").read_text(encoding="utf-8"))
    assert manifest == json.loads((args.interleaved / "common500.json").read_text(encoding="utf-8"))
    ids = sorted(manifest["ids"])
    assert len(ids) == len(set(ids)) == len(set(manifest["pixels"])) == 500
    original, interleaved = (events(path / "events.csv", ids) for path in [args.original, args.interleaved])

    # Intervals condition on the 50 selected source IDs. The two folds overlap in images.
    # Source is the bootstrap unit; both evaluation repeats stay together in each resample.
    draws = np.random.default_rng(20261201).integers(0, 50, (10000, 50))
    rows = []
    for snr_idx, snr in enumerate([4, 10]):
        original_fixed = original[snr_idx, 0]
        for select, evaluate in [([0, 1], [2, 3]), ([2, 3], [0, 1])]:
            selection_scores = original_fixed[:, select, 0].mean(axis=1)
            selected = np.sort(np.argsort(selection_scores, kind="stable")[:50])
            selected_ids = "\n".join(ids[i] for i in selected)
            ref = original_fixed[selected][:, evaluate].mean(axis=1)
            for name, layout, arm in [("original_fixed", original, 0), ("original_adaptive", original, 1),
                                      ("interleaved_fixed", interleaved, 0), ("interleaved_adaptive", interleaved, 1)]:
                means = layout[snr_idx, arm, selected][:, evaluate].mean(axis=1)
                delta = means - ref
                bounds = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0)
                row = dict(snr_db=snr, select_repeats="-".join(map(str, select)),
                           evaluate_repeats="-".join(map(str, evaluate)), arm=name, sources=50, events=100,
                           selected_ids_sha256=hashlib.sha256(selected_ids.encode()).hexdigest())
                for m, metric in enumerate(["psnr", "dists"]):
                    row[metric] = means[:, m].mean()
                    row[metric + "_delta_vs_original_fixed"] = delta[:, m].mean()
                    row[metric + "_delta_lower95_conditional"] = bounds[0, m]
                    row[metric + "_delta_upper95_conditional"] = bounds[1, m]
                rows.append(row)

    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
