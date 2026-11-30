"""Summarize weakest-user events. Misses contribute their gray output to all-output scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
THRESHOLDS = (15, 20, 25)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(scope, condition, arm, rows):
    delivered = [r for r in rows if int(r["delivered"])]
    psnr = [float(r["psnr"]) for r in rows]
    dists = [float(r["dists"]) for r in rows]
    for row in rows:
        if int(row["delivered"]) == 0:
            assert all(float(row[m]) == float(row["gray_" + m]) for m in ("psnr", "dists"))
    powers = {int(float(r["assigned_db"])) for r in rows}
    assert len(powers) == 1
    counts = {
        "sample": scope, "condition": condition, "weak_assigned_db": powers.pop(), "arm": arm,
        "events": len(rows), "unique_weak_sources": len({r["source_id"] for r in rows}),
        "delivered": len(delivered), "missed": len(rows) - len(delivered),
        "mean_psnr_db": f"{mean(psnr):.6f}", "median_psnr_db": f"{median(psnr):.6f}",
        "mean_dists": f"{mean(dists):.6f}", "median_dists": f"{median(dists):.6f}",
    }
    for label, subset in (("all_outputs_including_misses", rows), ("detected_and", delivered)):
        for threshold in THRESHOLDS:
            counts[f"{label}_psnr_ge{threshold}"] = sum(float(r["psnr"]) >= threshold for r in subset)
    for slot in range(4):
        counts[f"slot{slot}"] = sum(int(r["user"]) == slot for r in rows)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=HERE.parent / "weak_matched_20261130/physical/events.csv")
    parser.add_argument("--formal-summary", type=Path, default=HERE.parent / "weak_matched_20261130/quality_summary.csv")
    parser.add_argument("--output", type=Path, default=HERE / "sample_summary.csv")
    args = parser.parse_args()
    protocol = json.loads((HERE / "gallery_protocol.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.events.read_bytes()).hexdigest()
    if digest != protocol["original"]["physical/events.csv"]:
        raise ValueError("Input differs from the registered event table")
    events = [r for r in read_rows(args.events) if r["weakest"] == "1" and r["mask"] == "15"]
    formal = {(r["condition"], r["arm"], r["metric"]): r for r in read_rows(args.formal_summary)}
    output = []
    for scope, groups in (("gallery_first24_both_draws", 24), ("formal_all125_both_draws", 125)):
        expected = {(g, d) for g in range(groups) for d in (1001, 2002)}
        reference = None
        for condition in protocol["conditions"]:
            for arm in protocol["arms"]:
                rows = [r for r in events if r["condition"] == condition and r["arm"] == arm and int(r["group"]) < groups]
                identity = {(int(r["group"]), int(r["draw"])): (r["source_id"], r["user"]) for r in rows}
                assert len(rows) == len(expected) and identity.keys() == expected
                if reference is None:
                    reference = identity
                assert identity == reference
                entry = summarize(scope, condition, arm, rows)
                assert entry["unique_weak_sources"] == len(rows)
                if groups == 125:
                    for threshold in THRESHOLDS:
                        original = formal[condition, arm, f"delivered_psnr_ge{threshold}"]
                        assert int(original["n"]) == len(rows)
                        assert int(original["count"]) == entry[f"detected_and_psnr_ge{threshold}"]
                output.append(entry)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
