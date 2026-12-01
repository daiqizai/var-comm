"""Paired equal-source mean, lower-tail and upper-tail inference for image protection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METRICS = ("psnr", "dists")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, table):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)


def summaries(metric, values, n_tail):
    # Works for a single source vector and for a bank of bootstrap samples.
    result = {"mean": values.mean(axis=-1)}
    if metric == "psnr":
        result["p10"] = np.quantile(values, .10, axis=-1, method="linear")
        result["bottom_decile_mean"] = np.partition(values, n_tail-1, axis=-1)[..., :n_tail].mean(axis=-1)
    else:
        result["p90"] = np.quantile(values, .90, axis=-1, method="linear")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, default=HERE/"result/events.csv")
    p.add_argument("--sources", type=Path, default=HERE/"result/common500.json")
    p.add_argument("--fixed", default="fixed")
    p.add_argument("--adaptive", default="adaptive")
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--output", type=Path, default=HERE/"analysis")
    args = p.parse_args()
    design_file = HERE/"analysis_design.json"
    bank_design = json.loads(design_file.read_text(encoding="utf-8"))["bank"]
    manifest = json.loads(args.sources.read_text(encoding="utf-8-sig"))
    manifest_ids = [str(k) for k in manifest["ids"]]
    ids = sorted(manifest_ids)
    if len(set(ids)) != 500 or len(ids) != 500 or len(set(manifest["pixels"])) != len(ids):
        raise ValueError("Expected 500 distinct registered sources and native images")
    events = {}
    for row in rows(args.events):
        key=(int(row["snr_db"]), row["source_id"], row["arm"], int(row["repeat"]))
        if key in events:
            raise ValueError(f"Duplicate test event {key}")
        scores = [float(row[m]) for m in METRICS]
        if not np.isfinite(scores).all():
            raise ValueError(f"Missing native score {key}")
        events[key] = scores
    arms = sorted({k[2] for k in events})
    conditions = sorted({k[0] for k in events})
    if conditions != [4, 10] or args.fixed not in arms or args.adaptive not in arms or args.fixed==args.adaptive:
        raise ValueError(f"Unexpected scientific groups {conditions}, {arms}")
    expected = {(snr, source, arm, r) for snr in conditions for source in ids
                for arm in arms for r in range(args.repeats)}
    if expected!=events.keys():
        raise ValueError(f"Unexpected {len(events.keys()-expected)} and missing {len(expected-events.keys())} events")
    rng = np.random.Generator(np.random.PCG64(bank_design["seed"]))
    n = len(ids)
    n_tail = n//10
    bank = rng.integers(0, n, (bank_design["replicates"], n), dtype=np.int32)
    def record(snr, arm, metric, stat, value, draws, ref):
        lo, hi = np.quantile(draws, bank_design["bounds"], method="linear")
        return dict(snr_db=snr, arm=arm, reference=ref, metric=metric, stat=stat,
                    n_sources=n, draws_per_source=args.repeats, estimate=value, lower95=lo, upper95=hi)
    means, paired, source_means, fixed_tail, displays = [], [], [], [], []
    for snr in conditions:
        vectors = {arm:np.array([[events[(snr, source, arm, r)] for r in range(args.repeats)]
                                 for source in ids], dtype=np.float64).mean(axis=1) for arm in arms}
        ordered = sorted(range(n), key=lambda i:(vectors[args.fixed][i,0], ids[i]))
        ranks = {i:rank for rank,i in enumerate(ordered, start=1)}
        for label, selection in (("manifest_first", manifest_ids[:3]),
                                 ("fixed_tail", [ids[ordered[j-1]] for j in (10,25,40)])):
            for i, source in enumerate(selection, start=1):
                displays.append(dict(snr_db=snr, gallery=label, row=i, source_id=source, repeat=0,
                                     fixed_source_psnr_rank=ranks[ids.index(source)],
                                     manifest_order=manifest_ids.index(source)+1))
        for arm in arms:
            for i,source in enumerate(ids):
                source_means.append(dict(snr_db=snr, source_id=source, arm=arm, repeats=args.repeats,
                                         fixed_rank=ranks[i], psnr=vectors[arm][i,0], dists=vectors[arm][i,1]))
        for j,metric in enumerate(METRICS):
            samples = {}
            points = {}
            for arm in arms:
                values = vectors[arm][:,j]
                points[arm] = summaries(metric, values, n_tail)
                samples[arm] = summaries(metric, values[bank], n_tail)
                for stat, point in points[arm].items():
                    means.append(record(snr,arm,metric,stat,point,samples[arm][stat],""))
                subset = ordered[:n_tail]
                base = vectors[args.fixed][subset,j]
                group = values[subset]
                fixed_tail.append(dict(snr_db=snr, arm=arm, reference=args.fixed, metric=metric,
                                       n_sources=len(subset), fixed_mean=base.mean(), arm_mean=group.mean(),
                                       paired_difference=(group-base).mean()))
            for arm in arms:
                if arm==args.fixed:
                    continue
                for stat, point in points[arm].items():
                    paired.append(record(snr,arm,metric,stat,point-points[args.fixed][stat],
                                         samples[arm][stat]-samples[args.fixed][stat],args.fixed))
            other="fixed_spread"
            if other in arms and other!=args.fixed:
                for stat,point in points[args.adaptive].items():
                    paired.append(record(snr,args.adaptive,metric,stat,point-points[other][stat],
                                         samples[args.adaptive][stat]-samples[other][stat],other))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, result in [("source_means",source_means),("summary",means),("paired",paired),
                         ("fixed_bottom_decile",fixed_tail),("selected_examples",displays)]:
        write(args.output/f"{name}.csv",result)
    card=dict(arms=arms, primary_fixed=args.fixed, primary_adaptive=args.adaptive,
              draws_per_source=args.repeats, sources=n, event_rows=len(events),
              input_sha256=sha(args.events), source_manifest_sha256=sha(args.sources),
              design_sha256=sha(design_file), bootstrap=bank_design,
              bootstrap_indices_le_i32_sha256=hashlib.sha256(bank.astype("<i4").tobytes()).hexdigest(),
              sorted_source_id_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
              outputs={p.name:sha(p) for p in sorted(args.output.glob("*.csv"))})
    (args.output/"receipt.json").write_text(json.dumps(card,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
