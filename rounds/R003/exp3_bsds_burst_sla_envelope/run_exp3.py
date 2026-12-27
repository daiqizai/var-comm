"""R003-EXP3 development-only CPU experiment."""
import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, features

from mdc_codecs import CAP, N, NAMES, decode, encode_all, unpack

MANIFEST_SHA = "34110699427fba2903953b27e332f944a2f875b92535534214a97ca925aa7986"
SPLITS = {"dev_cal": 50, "dev_eval": 100}
STATES = ("00", "10", "01", "11")
GRID = [(c, f) for c in (26, 28, 30) for f in (32, 34, 36)]
CELLS = [f"{c}/{f}" for c, f in GRID] + ["L_inf", "p95_abs"]
QS = (0.0, 0.1, 0.25, 0.4, 0.5)
LOCAL = .40
SEED, DRAWS = 20261228, 10000
RAW = "dev_per_image.jsonl"
LOCK = "dev_cal_lock.json"


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "out_dir", "summary_out"):
        cli.add_argument("--"+name, type=Path, required=True)
    return cli.parse_args()


def load_manifest(path):
    if "holdout_locked" in path.parts or "holdout_locked" in path.resolve().parts:
        raise ValueError("development only")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("unexpected development manifest")
    data = json.loads(raw)
    ids, hashes = set(), set()
    for split, n in SPLITS.items():
        if len(data[split]) != n:
            raise ValueError("split length")
        for entry in data[split]:
            key = entry["image_id"]
            filename = Path(entry["image_path"])
            if (filename.parts[-4:] != ("BSDS300", "images", "train", key+".jpg")
                    or "holdout_locked" in filename.parts
                    or key in ids or entry["image_sha256"] in hashes):
                raise ValueError("invalid or repeated image")
            ids.add(key)
            hashes.add(entry["image_sha256"])
    return {k: data[k] for k in SPLITS}


def field(entry):
    path = Path(entry["image_path"])
    if "holdout_locked" in path.parts or "holdout_locked" in path.resolve().parts:
        raise ValueError("development only")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != entry["image_sha256"]:
        raise ValueError("source checksum")
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if image.mode != "RGB" or min(image.size) < N:
            raise ValueError("invalid source")
        a, b = ((v-N)//2 for v in image.size)
        return np.array(image.crop((a, b, a+N, b+N)).convert("L"))


def metrics(x, y):
    if y.shape != x.shape or y.dtype != np.uint8:
        raise ValueError("invalid reconstruction")
    error = abs(x.astype(np.float64)-y)
    mse = np.mean(error**2)
    return {"psnr": 20*math.log10(255/math.sqrt(mse)) if mse else 99.,
            "L_inf": float(error.max()/255), "p95_abs": float(np.percentile(error, 95)/255)}


def observe(x, pair):
    p, r = pair
    return {s: metrics(x, decode(p if s[0] == "1" else None, r if s[1] == "1" else None))
            for s in STATES}


def record(entry):
    x = field(entry)
    codes = {}
    for name, pair in encode_all(x).items():
        codes[name] = {"bytes": list(map(len, pair)),
                       "wire": [b64encode(p).decode("ascii") for p in pair],
                       "prefilter": unpack(pair[0])[2] if name != NAMES[4] else None,
                       "states": observe(x, pair)}
    return {"image_id": entry["image_id"], "codes": codes}


def utilities(rows):
    # Axes: image, codec, state, SLA. Integers in fifths avoid tie drift.
    def score(m):
        return [int(m["psnr"] >= c)+4*int(m["psnr"] >= f) for c, f in GRID] + [
            int(m[k] <= 24/255)+4*int(m[k] <= 10/255) for k in CELLS[9:]]
    return np.array([[[score(row["codes"][name]["states"][s]) for s in STATES]
                       for name in NAMES] for row in rows], dtype=np.int64)


def values(u):
    # State probabilities in twentieths. Values in hundredths.
    weights = np.array([[q, 10-q, 10-q, q] for q in (round(20*v) for v in QS)])
    return np.einsum("ncsj,qs->ncjq", u, weights)


def calibrate(rows):
    totals = values(utilities(rows)).sum(axis=0)
    lock = {}
    for j, key in enumerate(CELLS):
        scores = totals[:, j, :]
        winners = scores.argmax(axis=0)
        best = scores[winners, np.arange(len(QS))]
        cutoff = 40*len(rows)
        constant = scores[:, 2]+scores[:, 4]
        lock[key] = {
            "codec_by_q": [NAMES[i] for i in winners],
            "cal_V_by_q": {name: (s/(100*len(rows))).tolist()
                           for name, s in zip(NAMES, scores)},
            "adaptive_actions": ["remote" if best[k] > cutoff else "local" for k in (2, 4)],
            "best_fixed_action": "remote" if best[2]+best[4] > 2*cutoff else "local",
            "best_fixed_pair": NAMES[constant.argmax()] if constant.max() > 2*cutoff else "local",
        }
    return lock


def bootstrap_counts(n):
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    return np.array([np.bincount(row, minlength=n) for row in draws])


def intervals(samples, counts):
    means = counts @ np.rint(100*samples).astype(np.int64) / (100*len(samples))
    out = {}
    for k, key in enumerate(("V_ind", "V_corr", "D_5")):
        lo, high, lower, upper = np.quantile(means[:, k], [.025, .975, .05, .95])
        out[key] = {"mean": float(samples[:, k].mean()), "ci95": [lo, high],
                    "lcb95": lower, "ucb95": upper}
    out["lcb95_sim"] = float(np.quantile(means[:, 2], .05/4))
    out["reversal"] = bool(out["V_ind"]["ucb95"] < .38 and out["V_corr"]["lcb95"] > .42)
    return out


def blocks(cells):
    result = []
    for start in (0, 1, 3, 4):
        keys = [CELLS[start+d] for d in (0, 1, 3, 4)]
        bounds = [cells[k]["lcb95_sim"] for k in keys]
        reverse = [k for k in keys if cells[k]["reversal"]]
        result.append({"cells": keys, "lcb95_sim": bounds, "reversals": reverse,
                       "mechanism_passed": min(bounds) > .05,
                       "mmi_passed": min(bounds) > .05 and bool(reverse)})
    return result


def policies(lock, sweep):
    # Rows are actual regimes, columns are observed labels. Average out a
    # balanced random permutation exactly, including matches.
    idx = [NAMES.index(lock["codec_by_q"][k]) for k in (2, 4)]
    payoff = sweep[np.ix_(idx, [2, 4])].T
    remote = np.diag(payoff)
    use = np.array([a == "remote" for a in lock["adaptive_actions"]])
    fixed = lock["best_fixed_pair"]
    return {"Adaptive-True-q": float(np.where(use, remote, LOCAL).mean()),
            "Best-Fixed-Action": float(remote.mean()) if lock["best_fixed_action"] == "remote" else LOCAL,
            "Shuffled-q": float(np.where(use, remote[:, None], LOCAL).mean()),
            "Shuffled-q-joint": float(np.where(use, payoff, LOCAL).mean()),
            "Best-Fixed-Pair": LOCAL if fixed == "local" else float(sweep[NAMES.index(fixed), [2, 4]].mean())}


def wire_stats(rows):
    stats = {}
    for name in NAMES:
        codes = [row["codes"][name] for row in rows]
        sizes = np.array([code["bytes"] for code in codes])
        stats[name] = {"min": sizes.min(axis=0).tolist(), "max": sizes.max(axis=0).tolist(),
                       "mean": sizes.mean(axis=0).tolist(),
                       "prefiltered_images": sum(bool(c["prefilter"]) for c in codes)
                       if name != NAMES[4] else None}
    return stats


def summarize(cal, evaluation, locks):
    u = utilities(evaluation)
    v = values(u)
    counts = bootstrap_counts(len(evaluation))
    cells = {}
    for j, key in enumerate(CELLS):
        lock = locks[key]
        sweep = v[:, :, j, :].mean(axis=0)/100
        selected = np.array([v[:, NAMES.index(c), j, k]
                             for k, c in enumerate(lock["codec_by_q"])])
        ind, corr = selected[2], selected[4]
        result = intervals(np.stack([ind, corr, corr-ind], axis=1)/100, counts)
        result["lock"] = lock
        result["selected_V_by_q"] = (selected.mean(axis=1)/100).tolist()
        result["policies"] = policies(lock, sweep)
        result["fixed_codecs"] = {}
        for i, name in enumerate(NAMES):
            states = u[:, i, :, j].mean(axis=0)/5
            result["fixed_codecs"][name] = {
                "U": dict(zip(STATES, states)), "V_by_q": sweep[i].tolist(),
                "Delta": float(states @ [1, -1, -1, 1])}
        if j >= 9:
            del result["lcb95_sim"]
        cells[key] = result
    checks = blocks(cells)
    return {
        "experiment": "R003-EXP3", "dataset": "BSDS300", "dev_manifest_sha256": MANIFEST_SHA,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "pillow": Image.__version__, "webp": features.version("webp")},
        "n": SPLITS, "wire_cap": CAP, "eval_packets": len(evaluation)*len(NAMES)*2,
        "packet_bytes": {"dev_cal": wire_stats(cal), "dev_eval": wire_stats(evaluation)},
        "q": list(QS), "gamma": .2, "u_L": LOCAL, "sensitivity_tolerances": [24/255, 10/255],
        "bootstrap": {"unit": "image_id", "seed": SEED, "draws": DRAWS,
                      "simultaneous": "one-sided percentile Bonferroni within each block",
                      "reversal": "one-sided marginal percentile limits"},
        "psnr": {k: cells[k] for k in CELLS[:9]}, "sensitivity": {k: cells[k] for k in CELLS[9:]},
        "blocks": checks, "mmi_passed": any(b["mmi_passed"] for b in checks),
    }


def dump(obj):
    return json.dumps(obj, indent=2, allow_nan=False)+"\n"


def main():
    args = arguments()
    data = load_manifest(args.manifest)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    lock_path = args.out_dir / LOCK
    rows = {}
    with (args.out_dir / RAW).open("x") as fp, ProcessPoolExecutor(max_workers=4) as pool:
        for split, entries in data.items():
            rows[split] = []
            for n, row in enumerate(pool.map(record, entries), 1):
                row["split"] = split
                fp.write(json.dumps(row, allow_nan=False)+"\n")
                rows[split].append(row)
                if n % 10 == 0:
                    print(split, n, flush=True)
            fp.flush()
            if split == "dev_cal":
                with lock_path.open("x") as out:
                    out.write(dump(calibrate(rows[split])))
                locks = json.loads(lock_path.read_text())
                print("Calibration locked", sha256(lock_path.read_bytes()).hexdigest(), flush=True)
    result = summarize(rows["dev_cal"], rows["dev_eval"], locks)
    args.summary_out.write_text(dump(result))
    print("mmi_passed", result["mmi_passed"])


if __name__ == "__main__":
    main()
