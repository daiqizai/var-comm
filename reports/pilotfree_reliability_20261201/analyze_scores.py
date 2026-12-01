"""Paired image-level inference for the single-user reliability diagnostic.

The input has one test record per condition/source/draw/arm. Measurements are
averaged within source before bootstrap resampling. The blind-tail subset is
descriptive because the blind scores themselves determine membership.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(metric, values):
    probability = 0.1 if metric == "psnr" else 0.9
    return {
        "mean": values.mean(axis=-1),
        "q10" if metric == "psnr" else "q90":
            np.quantile(values, probability, axis=-1, method="linear"),
    }


def evaluate(path, out, blind, arms, columns, metrics, expected_sources, expected_repeats,
             expected_conditions):
    with path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    names = ("condition", "source_id", "draw", "arm")
    index = {}
    for row in raw:
        key = tuple(row[c] for c in columns)
        if key[-1] not in arms:
            raise ValueError(f"Unregistered arm {key[-1]}")
        if key in index:
            raise ValueError(f"Duplicate test event {key}")
        scores = [float(row[m]) for m in metrics]
        if not all(math.isfinite(x) for x in scores):
            raise ValueError(f"Nonfinite scores for event {key}")
        index[key] = scores
    conditions, sources, draws, arm_set = (sorted({k[i] for k in index}) for i in range(4))
    if set(arms) != set(arm_set) or set(conditions) != set(expected_conditions):
        raise ValueError(f"Observed arms {arm_set} or conditions {conditions} differ from registration")
    if len(sources) != expected_sources or len(draws) != expected_repeats:
        raise ValueError(f"Observed {len(sources)} sources and {len(draws)} repeats")
    if len(index) != len(conditions) * len(sources) * len(draws) * len(arms):
        raise ValueError("Incomplete cross of conditions, sources, draws and arms")
    if blind not in arms:
        raise ValueError("Blind arm is missing")
    design = json.loads((HERE / "analysis_design.json").read_text(encoding="utf-8"))
    bootstrap = design["source_bootstrap"]
    generator = np.random.Generator(np.random.PCG64(bootstrap["seed"]))
    bank = generator.integers(0, len(sources), (bootstrap["replicates"], len(sources)), dtype=np.int32)
    n_tail = math.ceil(len(sources) / 10)
    source_rows, arm_rows, paired_rows, tail_rows = [], [], [], []
    for condition in conditions:
        data = {}
        for arm in arms:
            vectors = np.array([[index[(condition, source, draw, arm)] for draw in draws]
                                for source in sources], dtype=np.float64)
            data[arm] = vectors.mean(axis=1)
        contrasts = [(arm, blind) for arm in arms if arm != blind]
        contrasts.extend((arm, ref) for arm, ref in design["secondary_contrasts"]
                         if arm in arms and ref in arms and (arm, ref) not in contrasts)
        tail_ids = sorted(range(len(sources)), key=lambda i: (data[blind][i, 0], sources[i]))[:n_tail]
        tail_set = set(tail_ids)
        for arm in arms:
            for i, source in enumerate(sources):
                source_rows.append(dict(condition=condition, source_id=source, arm=arm,
                                        n_repeats=len(draws), blind_low_psnr_tenth=int(i in tail_set),
                                        **dict(zip(metrics, data[arm][i]))))
        for j, metric in enumerate(metrics):
            estimates = [summarize(metric, data[arm][:, j]) for arm in arms]
            samples = [summarize(metric, data[arm][:, j][bank]) for arm in arms]
            for a, arm in enumerate(arms):
                for stat, value in estimates[a].items():
                    ci = np.quantile(samples[a][stat], [0.025, 0.975], method="linear")
                    arm_rows.append(dict(condition=condition, arm=arm, metric=metric, stat=stat,
                                         n_sources=len(sources), estimate=value, lower95=ci[0], upper95=ci[1]))
                vals = data[arm][tail_ids, j]
                tail_rows.append(dict(condition=condition, arm=arm, reference=blind,
                                      metric=metric, n_tail=n_tail, n_total=len(sources),
                                      arm_mean=vals.mean(), blind_mean=data[blind][tail_ids, j].mean(),
                                      paired_difference=(vals-data[blind][tail_ids, j]).mean()))
            for arm, ref in contrasts:
                a, b = arms.index(arm), arms.index(ref)
                for stat, value in estimates[a].items():
                    delta = value - estimates[b][stat]
                    boot_delta = samples[a][stat] - samples[b][stat]
                    bounds = np.quantile(boot_delta, [0.025, 0.975], method="linear")
                    source_diff = data[arm][:, j] - data[ref][:, j]
                    if stat == "mean" and not np.isclose(delta, source_diff.mean(), atol=1e-12):
                        raise AssertionError("Paired means do not reconcile")
                    paired_rows.append(dict(condition=condition, arm=arm, reference=ref, metric=metric,
                                            stat=stat, n_sources=len(sources), estimate=delta,
                                            lower95=bounds[0], upper95=bounds[1]))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "source_means.csv", source_rows)
    write_rows(out / "means_and_quantiles.csv", arm_rows)
    write_rows(out / "paired_differences.csv", paired_rows)
    write_rows(out / "same_blind_tail.csv", tail_rows)
    receipt = dict(input_sha256=digest(path), input_keys=dict(zip(names, columns)), conditions=conditions,
                   arms=arms, metrics=metrics, n_unique_events=len(index), n_sources=len(sources),
                   draws=draws, n_tail=n_tail, seed=bootstrap["seed"], bootstrap_replicates=len(bank),
                   source_order_sha256=hashlib.sha256("\n".join(sources).encode()).hexdigest(),
                   bootstrap_indices_le_i32_sha256=hashlib.sha256(bank.astype("<i4").tobytes()).hexdigest(),
                   output_hashes={p.name:digest(p) for p in sorted(out.glob("*.csv"))})
    (out / "analysis_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "analysis")
    parser.add_argument("--blind", default="blind")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--columns", nargs=4, default=["condition", "source_id", "draw", "arm"])
    parser.add_argument("--metrics", nargs="+", default=["psnr", "dists"])
    parser.add_argument("--sources", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--identity-dir", type=Path,
                        help="Runner directory with train1000.json, val256.json and common500.json")
    parser.add_argument("--canonical-sources", type=Path,
                        help="Independent ordered manifest with source CHW uint8 SHA256")
    args = parser.parse_args()
    if args.metrics not in (["psnr"], ["psnr", "dists"]):
        parser.error("PSNR must be first; DISTS is optional")
    if len(set(args.arms)) != len(args.arms) or min(args.sources, args.repeats) < 1:
        parser.error("Require distinct arms and positive source/repeat counts")
    evaluate(args.events, args.output, args.blind, args.arms, args.columns, args.metrics,
             args.sources, args.repeats, args.conditions)
    if args.identity_dir:
        splits = {}
        for name in ("train1000", "val256", "common500"):
            manifest = json.loads((args.identity_dir/f"{name}.json").read_text(encoding="utf-8-sig"))
            ids, pixels = list(map(str, manifest["ids"])), manifest["pixels"]
            if len(ids) != len(pixels) or len(set(ids)) != len(ids):
                raise ValueError(f"Source hash count or IDs invalid in {name}")
            splits[name] = (ids, pixels)
        trace = {}
        for name in splits:
            for prev in list(splits)[:list(splits).index(name)]:
                first, second = splits[name], splits[prev]
                overlap = dict(source_ids=len(set(first[0]) & set(second[0])),
                               native_pixels=len(set(first[1]) & set(second[1])))
                if any(overlap.values()):
                    raise ValueError(f"Split leakage, {name}, {prev}: {overlap}")
                trace[f"{name}_vs_{prev}"] = overlap
        test_ids, pixels = splits["common500"]
        with args.events.open(encoding="utf-8-sig", newline="") as stream:
            observed = {r[args.columns[1]] for r in csv.DictReader(stream)}
        if set(test_ids) != observed or len(set(pixels)) != args.sources:
            raise ValueError("Test IDs or distinct native pixel count differ from registered test sources")
        verification = dict(split_counts={name:len(item[0]) for name, item in splits.items()},
                            cross_split_overlap=trace, unique_test_pixels=len(set(pixels)),
                            selection_sources=64, gallery_first_three_ids=test_ids[:3],
                            manifest_hashes={name:digest(args.identity_dir/f"{name}.json") for name in splits})
        if args.canonical_sources:
            canonical = json.loads(args.canonical_sources.read_text(encoding="utf-8-sig"))
            if [r["chw_u8_sha256"] for r in canonical] != pixels:
                raise ValueError("Test-source pixel hashes or their order differ from independent benchmark manifest")
            verification["independent_ordered_pixel_hashes_matched"] = len(pixels)
            verification["independent_manifest_sha256"] = digest(args.canonical_sources)
        (args.output/"identity_audit.json").write_text(json.dumps(verification, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
