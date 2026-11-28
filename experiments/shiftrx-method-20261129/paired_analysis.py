"""Pair one frozen digital receiver with matched controls and the previous continuous systems."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SNRS = (4, 10)
DRAWS = (281101, 281102)
CONTINUOUS = ("spread_raw", "superposed_raw", "superposed_affine")
QUALITY = ("psnr", "dists")
SOURCE_COUNT = 500
PARENT_LEDGER = "e1187d501c5f3dce88ae8f0af7dd487e7ab1fc97f23b21b098ba27181a881b9f"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_parent(parent):
    ledger = parent / "ledger.json"
    assert sha256(ledger) == PARENT_LEDGER, "Unexpected original result ledger"
    records = read_json(ledger)["files"]
    for name in (
        "frontend/common500.json", "frontend/test_banks.json", "frontend/common500_events.csv",
        "frontend/val256.json", "analysis/statistics.json",
    ):
        assert sha256(parent / name) == records[name]["sha256"], name
    return read_json(parent / "frontend/common500.json"), read_json(parent / "analysis/statistics.json")


def bootstrap_weights(spec):
    n = SOURCE_COUNT
    settings = spec["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    indices = rng.integers(0, n, size=(settings["draws"], n))
    weights = np.array([np.bincount(row, minlength=n) for row in indices], dtype=np.float64) / n
    assert hashlib.sha256(weights.tobytes()).hexdigest() == spec["weights_sha256"][str(n)]
    return weights


def collect(path, arms, metrics, manifest, parent=False):
    result = {arm: {} for arm in arms}
    with path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            arm = row["arm"]
            if arm not in result:
                assert parent, f"Unaccounted receiver arm {arm!r}"
                continue
            source, snr, draw = int(row["source"]), int(row["snr"]), int(row["draw"])
            assert 0 <= source < SOURCE_COUNT and snr in SNRS and draw in DRAWS
            if "source_id" in row:
                assert row["source_id"] == manifest["ids"][source]
            if "pixel_sha256" in row:
                assert row["pixel_sha256"] == manifest["pixels"][source]
            key = (snr, source, draw)
            assert key not in result[arm], (arm, key)
            values = {field: float(row[field]) for field in metrics if field != "ber"}
            if "ber" in metrics:
                errors, total = int(row["bit_errors"]), int(row["bit_count"])
                assert total == 6 * 12_288 and 0 <= errors <= total
                values["ber"] = errors / total
            values["energy"] = float(row["energy"])
            assert np.isfinite(list(values.values())).all() and abs(values["energy"] - 1) < 4e-5
            result[arm][key] = values
    count = len(SNRS) * len(DRAWS) * SOURCE_COUNT
    for arm, events in result.items():
        assert len(events) == count, (arm, len(events), count)
    return result


def source_means(events, fields, manifest):
    records = []
    by_condition = defaultdict(dict)
    for arm, by_event in events.items():
        for snr in SNRS:
            for source in range(SOURCE_COUNT):
                draws = [by_event[snr, source, draw] for draw in DRAWS]
                row = {"snr": snr, "arm": arm, "source": source, "source_id": manifest["ids"][source],
                       "pixel_sha256": manifest["pixels"][source], "draws": len(draws)}
                for field in fields:
                    if field in draws[0]:
                        row[field] = sum(repeat[field] for repeat in draws) / len(draws)
                        by_condition[snr, arm, field][source] = row[field]
                    else:
                        row[field] = ""
                records.append(row)
    vectors = {key: np.array([values[i] for i in range(SOURCE_COUNT)]) for key, values in by_condition.items()}
    return records, vectors


def bounds(values, weights):
    low, high = np.percentile(weights @ values, [2.5, 97.5])
    return float(np.mean(values)), float(low), float(high)


def analyze(parent, trial, output, digital_arms, extra):
    assert digital_arms[0] == "shift" and "no_shift" in digital_arms
    assert len(set(digital_arms)) == len(digital_arms) and set(digital_arms).isdisjoint(CONTINUOUS)
    assert len(set(extra)) == len(extra) and set(extra).isdisjoint((*QUALITY, "energy"))
    manifest, previous_statistics = load_parent(parent)
    actual_manifest = read_json(trial / "common500.json")
    for name in ("ids", "pixels"):
        assert len(set(manifest[name])) == SOURCE_COUNT and manifest[name] == actual_manifest[name]
        assert set(manifest[name]).isdisjoint(read_json(parent / "frontend/val256.json")[name])
    assert read_json(trial / "test_banks.json") == read_json(parent / "frontend/test_banks.json")
    weights = bootstrap_weights(previous_statistics)
    digital_fields = (*QUALITY, *extra)
    historical = collect(parent / "frontend/common500_events.csv", CONTINUOUS, QUALITY, manifest, parent=True)
    measured = collect(trial / "common500_events.csv", digital_arms, digital_fields, manifest)
    for key in measured[digital_arms[0]]:
        energies = [measured[arm][key]["energy"] for arm in digital_arms]
        assert max(energies) - min(energies) < 1e-7, ("digital waveform power", key)
    source_rows, vectors = source_means({**historical, **measured}, (*digital_fields, "energy"), manifest)
    summary, paired = [], []
    for (snr, arm, metric), values in vectors.items():
        mean, lower, upper = bounds(values, weights)
        summary.append({"snr": snr, "arm": arm, "metric": metric, "sources": SOURCE_COUNT, "draws_per_source": 2,
                        "mean": mean, "lower95": lower, "upper95": upper})
    for snr in SNRS:
        for other in (*digital_arms[1:], *CONTINUOUS):
            for field in (QUALITY if other in CONTINUOUS else digital_fields):
                change = vectors[snr, "shift", field] - vectors[snr, other, field]
                delta, lower, upper = bounds(change, weights)
                paired.append({"snr": snr, "first": "shift", "second": other, "metric": field, "sources": SOURCE_COUNT,
                               "draws_per_source": 2, "delta": delta, "lower95": lower, "upper95": upper})
    inputs = {name: sha256(trial / name) for name in ("common500_events.csv", "common500.json", "test_banks.json")}
    identity = {
        "trial_files_sha256": inputs, "parent_ledger_sha256": PARENT_LEDGER,
        "bootstrap": previous_statistics["bootstrap"], "weights_sha256": previous_statistics["weights_sha256"]["500"],
        "source_order": "common500.json, ids and source-pixel hashes verified against the parent ledger",
        "paired_channel_draws": DRAWS, "digital_arms": digital_arms, "reused_continuous_arms": CONTINUOUS,
        "estimand": "Mean per-image difference after averaging both shared channel draws; pointwise 95% percentile intervals.",
        "continuous_comparison": "System-level; the earlier continuous frontend and the digital waveform carry different payloads.",
        "shift_vs_no_shift": "Same digital waveform and paired events; interpretation depends on the registered training and architecture.",
    }
    output.mkdir(exist_ok=False, parents=True)
    write_rows(output / "source_means.csv", source_rows)
    write_rows(output / "summary.csv", summary)
    write_rows(output / "paired.csv", paired)
    with (output / "statistics.json").open("x", encoding="utf-8") as fp:
        json.dump(identity, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="released inband_image_frontiers_20261128 report directory")
    parser.add_argument("trial", type=Path, help="new receiver's complete event table, source manifest and test banks")
    parser.add_argument("output", type=Path, help="fresh statistics directory")
    parser.add_argument("--digital-arms", nargs="+", default=["shift", "no_shift", "analytic"])
    parser.add_argument("--digital-metrics", nargs="*", default=["ber"])
    args = parser.parse_args()
    analyze(args.parent, args.trial, args.output, args.digital_arms, args.digital_metrics)
