"""Replay wire bytes, verify calibration, regenerate and cross-check all tables."""
from base64 import b64decode
import json
import math
from hashlib import sha256

import numpy as np

import run_exp3 as exp
from mdc_codecs import CAP, NAMES, PREVIEW, BODY, unpack


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def compare(expected, actual, path="summary"):
    """Return the largest absolute discrepancy, rejecting missing or extra keys."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), path)
        return max((compare(v, actual[k], f"{path}.{k}") for k, v in expected.items()), default=0.)
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), path)
        return max((compare(v, actual[i], f"{path}[{i}]") for i, v in enumerate(expected)), default=0.)
    if isinstance(expected, (float, np.floating)):
        require(type(actual) in (float, int) and math.isfinite(actual), path)
        gap = abs(float(expected)-actual)
        require(gap < 1e-12, f"{path} difference {gap}")
        return gap
    require(type(actual) is type(expected) and actual == expected, path)
    return 0.


def verify_code(x, c, code):
    a, b = pair = tuple(b64decode(s, validate=True) for s in code["wire"])
    parts = []
    for i, packet in enumerate(pair):
        require(0 < len(packet) <= CAP, "wire budget")
        item = unpack(packet)
        require(item[:2] == (c, 0 if c == 1 else i), "codec/index")
        if item[5]:
            require(len(item[4]) <= BODY-PREVIEW[c], "enhancement budget")
        parts.append(item)
    if c == 1:
        require(a == b, "repetition")
    if c == 2:
        require(len(a) == len(b) == CAP, "split size")
    if c in (2, 3, 4):
        require(parts[0][2:4] == parts[1][2:4], "split params")
    if c in (3, 4, 5):
        require(parts[0][5:] == parts[1][5:], "preview")
    compare([len(a), len(b)], code["bytes"], "lengths")
    compare(parts[0][2] if c != 5 else None, code["prefilter"], "filter")
    return compare(exp.observe(x, pair), code["states"], "state metrics")


def independent_check(rows, summary):
    """Direct resampling and scalar probability formulas independent of count weights."""
    indices = np.random.default_rng(20261228).integers(100, size=(10000, 100))
    for key in exp.CELLS:
        cell = summary["sensitivity" if key in ("L_inf", "p95_abs") else "psnr"][key]
        if key in ("L_inf", "p95_abs"):
            def score(m):
                return .2*(m[key] <= 24/255)+.8*(m[key] <= 10/255)
        else:
            c, f = map(int, key.split("/"))

            def score(m):
                return .2*(m["psnr"] >= c)+.8*(m["psnr"] >= f)
        selected = []
        for split, sample in rows.items():
            scores = []
            for name in NAMES:
                u00, u10, u01, u11 = np.array([
                    [score(row["codes"][name]["states"][s]) for s in ("00", "10", "01", "11")]
                    for row in sample]).T
                vals = np.array([q*(u00+u11)+(.5-q)*(u10+u01) for q in (0., .1, .25, .4, .5)])
                scores.append(vals)
                if split == "dev_eval":
                    fixed = cell["fixed_codecs"][name]
                    compare(vals.mean(axis=1).tolist(), fixed["V_by_q"])
                    compare(float((u11-u10-u01+u00).mean()), fixed["Delta"])
            if split == "dev_cal":
                best = np.round(np.mean(scores, axis=2), 12).argmax(axis=0)
                compare([NAMES[i] for i in best], cell["lock"]["codec_by_q"])
            else:
                selected = np.array([scores[i][j] for j, i in enumerate(best)])
        compare(selected.mean(axis=1).tolist(), cell["selected_V_by_q"])
        for label, v in zip(("V_ind", "V_corr", "D_5"),
                            (selected[2], selected[4], selected[4]-selected[2])):
            samples = v[indices].mean(axis=1)
            compare(np.percentile(samples, [2.5, 97.5]).tolist(), cell[label]["ci95"])
            compare(float(np.percentile(samples, 5)), cell[label]["lcb95"])
            compare(float(np.percentile(samples, 95)), cell[label]["ucb95"])
            if label == "D_5" and key in summary["psnr"]:
                compare(float(np.percentile(samples, 1.25)), cell["lcb95_sim"])


def main():
    args = exp.arguments()
    data = exp.load_manifest(args.manifest)
    rows = {k: [] for k in data}
    maximum = 0.
    with (args.out_dir / exp.RAW).open() as raw:
        for split, entries in data.items():
            sizes = []
            for entry in entries:
                row = json.loads(next(raw))
                require(row["image_id"] == entry["image_id"] and row["split"] == split, "split/order")
                require(set(row["codes"]) == set(NAMES), "codec set")
                x = exp.field(entry)
                for c, name in enumerate(NAMES, 1):
                    code = row["codes"][name]
                    maximum = max(maximum, verify_code(x, c, code))
                    sizes.extend(code["bytes"])
                rows[split].append(row)
            require(len(sizes) == (600 if split == "dev_cal" else 1200), "packet count")
            print(split, len(sizes), "packets verified, size range", min(sizes), max(sizes))
            if split == "dev_cal":
                locks = exp.calibrate(rows[split])
                stored = (args.out_dir / exp.LOCK).read_bytes()
                compare(locks, json.loads(stored), "lock")
                print("Calibration lock SHA256", sha256(stored).hexdigest())
        require(not raw.read(), "unexpected extra rows")
    expected = exp.summarize(rows["dev_cal"], rows["dev_eval"], locks)
    summary = json.loads(args.summary_out.read_bytes())
    gap = compare(expected, summary)
    independent_check(rows, summary)
    print("PASS. Max absolute errors for replay and summary", maximum, gap,
          "mmi_passed", summary["mmi_passed"])


if __name__ == "__main__":
    main()
