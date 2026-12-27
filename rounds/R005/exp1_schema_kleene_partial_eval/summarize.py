"""Summarize query-level records with paired family resampling."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from audit import HERE, NAMES, REPO_ROOT, cohorts, sha

POINTS = [60, 180, 540, 600, 960]
CODECS = NAMES[:3]+["Compact_Structured_Diff"]
METRICS = ["best_traditional", "delta_changed", "switch", "kleene_minus_interval",
           "exact_minus_kleene", "kleene_minus_best_complete"]


def distribution(values):
    a = np.array(values)
    return dict(zip(["median", "p75", "p90", "p95", "p99"],
                    np.percentile(a, [50, 75, 90, 95, 99]))) | {
        "fraction_gt": {str(p): float(np.mean(a > p)) for p in POINTS}}


def stats(rows, seed):
    families = sorted(set(r["family_id"] for r in rows))
    nf = len(families)
    draws = np.random.default_rng(seed).integers(nf, size=(10000, nf))
    weights = np.zeros((10000, nf), dtype=np.int64)
    np.add.at(weights, (np.arange(10000)[:, None], draws), 1)
    weights = np.vstack([np.ones(nf, dtype=int), weights])
    summary = {"pairs": len(rows), "families": nf,
               "changed_queries": sum(len(r["changed"]) for r in rows),
               "unknown_truth": sum(r["new"].count("?") for r in rows),
               "unknown_change": sum(sum("?" in (x, y) for x, y in zip(r["old"], r["new"]))
                                     for r in rows),
               "kinds": dict(Counter(r["pair_kind"] for r in rows)), "results": {}}
    for size in ("raw", "zstd"):
        summary[size] = {name: distribution([r[size][i] for r in rows])
                         for i, name in enumerate(CODECS)}
    summary["D"] = distribution([r["D"] for r in rows])
    summary["manifest"] = distribution([r["manifest_sizes"][0][0] for r in rows])
    per_cell = {}
    for cell in rows[0]["cells"]:
        mat = np.zeros((nf, 16), dtype=np.int64)
        for r in rows:
            row = mat[families.index(r["family_id"])]
            for t in r["cells"][cell]["trials"]:
                row[:2] += [120, len(r["changed"])]
                for j, p in enumerate(t["predictions"]):
                    row[2+j] += 120-p.count("?")
                    row[9+j] += sum(p[i] != "?" for i in r["changed"])
        per_cell[cell] = mat
    for n in ("16", "8"):
        per_cell[n+"_pooled"] = per_cell[n+"_iid"] + per_cell[n+"_ge4"]
    for cell, m in per_cell.items():
        counts = weights @ m
        overall = counts[:, 2:9]/counts[:, :1]
        changed = counts[:, 9:]/counts[:, 1:2]
        best = changed[:, :4].max(axis=1)
        k = changed[:, 4]
        data = np.column_stack((overall, changed, best, k-best, k-changed[:, 3],
                                k-changed[:, 5], changed[:, 6]-k, k-changed[:, :3].max(axis=1)))
        low, hi, lcb = np.quantile(data[1:], [.025, .975, .0125], axis=0)
        metrics = [dict(point=v, ci95=[l, h], lcb9875=b)
                   for v, l, h, b in zip(data[0], low, hi, lcb)]
        res = dict(all_queries=dict(zip(NAMES, metrics[:7])),
                   changed=dict(zip(NAMES, metrics[7:14])),
                   comparisons=dict(zip(METRICS, metrics[14:])),
                   denominators=counts[0,:2].tolist(),
                   false_certifications=dict.fromkeys(NAMES, 0))
        cells = [cell] if not cell.endswith("pooled") else [cell.replace("pooled", c) for c in ("iid","ge4")]
        if len(cells) == 1:
            costs = [r["cells"][cell]["ast_account"] for r in rows]
            res["mean_ast_bytes"] = {k: float(np.mean([s[k] for s in costs])) for k in costs[0]}
            res["manifest_recovery"] = sum(bool(t["state"]) for r in rows
                    for t in r["cells"][cell]["trials"])/(16*len(rows))
        probs = np.array([r["P"][c] for r in rows for c in cells])
        probs = np.column_stack((probs, probs.max(axis=1)))
        w = np.repeat([len(r["changed"]) for r in rows], len(cells))
        res["analytic"] = {}
        for j, name in enumerate(NAMES[:3]+["adaptive_best_complete"]):
            entry = {}
            for key, wt in (("uniform_pairs", None), ("weighted_changed", w)):
                if wt is None or wt.sum():
                    p = float(np.average(probs[:, j], weights=wt))
                    entry[key] = dict(P_full=p, ceiling=1-p)
            res["analytic"][name] = entry
        summary["results"][cell] = res
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    assert not out.resolve().is_relative_to(REPO_ROOT)
    lock = json.loads((out/"calibration_lock.json").read_bytes())
    file = out/"dev_records.jsonl"
    rows = list(map(json.loads, file.open()))
    false = Counter(dict.fromkeys(NAMES, 0))
    for r in rows:
        for c in r["cells"].values():
            for t in c["trials"]:
                for name, pred in zip(NAMES, t["predictions"]):
                    false[name] += sum(y != "?" and y != ref for y, ref in zip(pred, r["new"]))
    assert not sum(false.values())
    report = dict(stage="development_only", calibration=lock, records_sha256=sha(file.read_bytes()),
                  tests=json.loads((out/"selftest.json").read_bytes()), false_certifications=false,
                  cohorts={}, admission={})
    for kind in ("all", "adjacent", "span_release"):
        group = [r for r in rows if kind == "all" or r["pair_kind"] == kind]
        counts = Counter(r["reason"] for r in group)
        report["admission"][kind] = dict(pairs=len(group), counts=counts,
                         fractions={k: v/len(group) for k, v in counts.items()})
    for group in ["All-Pairs", "All-Behavioral-Updates", "Large-Real-Updates",
                  "adjacent", "span_release"]:
        subset = [r for r in rows if group == "All-Pairs" or group in cohorts(r)]
        report["cohorts"][group] = stats(subset, lock["bootstrap_seed"])
    strict = [r for r in rows if r["changed"] and
              all("draft-07" in uri for uri in r["dialects"])]
    report["cohorts"]["both_declared_draft7"] = stats(strict, lock["bootstrap_seed"])
    report["tests"]["official_status"] = "passed" if report["tests"]["official"] else "not_run"
    report["certifications"] = sum(sum(p.count("1")+p.count("0") for p in sample["predictions"])
        for r in rows for cell in r["cells"].values() for sample in cell["trials"])
    main = report["cohorts"]["All-Behavioral-Updates"]["results"]["16_pooled"]["comparisons"]
    report["engineering_gate"] = bool(main["delta_changed"]["lcb9875"] > .05 and
                                      main["switch"]["lcb9875"] > 0)
    data = json.dumps(report, sort_keys=True, indent=1, allow_nan=False)
    assert len(data.encode()) < 500000
    (HERE/"dev_summary.json").write_text(data+"\n")
    print(len(data), main)


if __name__ == "__main__":
    main()
