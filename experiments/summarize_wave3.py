"""Paired dataset-stratified contrasts. Preserve each image's complete channel trajectory."""

import json
import sys
from collections import defaultdict

import numpy as np

from l1l2_core.wave import CACHE, OUT, save
from l1l2_core.wave2 import paired

FILES = {"4b": "exp4b_tele_matryoshka_mimo.json", "5b": "exp5b_orthoroute_dissection.json"}


def pack(keys, est, low, high, methods):
    return {
        m: {k: [v, a, b] for k, v, a, b in zip(keys, e, l, h)}
        for m, e, l, h in zip(methods, est, low, high)
    }


def summarize(index):
    path = OUT / FILES[index]
    result = json.loads(path.read_text())
    groups = defaultdict(lambda: defaultdict(list))
    schemas = {}
    for r in result["cells"]:
        with np.load(CACHE / (r["tag"] + ".npz")) as f:
            x = f["values"]
            methods = f["methods"].tolist()
            keys = f["metrics"].tolist()
        if index == "4b":
            labels = [r["family"] + "/" + r["channel"]]
            alt = x[:, 3] - x[:, 4]
            low, high = paired(alt)
            r["equal_minus_matched"] = {
                k: [v, l, h] for k, v, l, h in zip(keys, alt.mean(0), low, high)
            }
        else:
            labels = [r["receiver"] + "/" + c for c in (r["channel"], "all")]
        for label in labels:
            # The Wiener receiver has extra calibrated-prior metrics. Never
            # reuse the final DDIM row's metric names for the Wiener arrays.
            schema = schemas.setdefault(label, (methods, keys))
            assert schema == (methods, keys)
            groups[label][r["dataset"]].append(x)
    summary = {}
    for label, datasets in groups.items():
        methods, keys = schemas[label]
        means = []
        draws = []
        for j, name in enumerate(sorted(datasets)):
            raw = np.mean(datasets[name], axis=0)
            n = len(raw)
            ids = np.random.default_rng(180 + j).integers(n, size=(2000, n))
            mult = np.array([np.bincount(d, minlength=n) for d in ids], float)
            means.append(raw.mean(0))
            draws.append((mult @ raw.reshape(n, -1) / n).reshape(2000, *raw.shape[1:]))
        avg = np.mean(means, axis=0)
        samples = np.mean(draws, axis=0)

        def stats(estimate, dist, keys=keys, methods=methods):
            return pack(keys, estimate, *np.quantile(dist, [0.025, 0.975], axis=0), methods)

        row = {"scores": stats(avg, samples)}
        for k in [5, 3] if index == "4b" else [5, 4]:
            row[methods[k] + " minus comparator"] = stats(
                avg[k] - avg, samples[:, k, None] - samples
            )
        summary[label] = row
    result["macro"] = summary
    result["bootstrap"] = (
        "Triples = mean, lower, upper. Images resampled 2000 times. Macro weights each dataset equally, preserving all paired channel draws per image."
    )
    save(path, result)


if __name__ == "__main__":
    for index in sys.argv[1:] or FILES:
        summarize(index)
