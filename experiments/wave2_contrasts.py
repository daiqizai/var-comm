"""Additional paired comparisons. Macro PSNR weights datasets equally, preserving repeated SNRs."""

import json
from collections import defaultdict

import numpy as np

from l1l2_core.wave import CACHE, OUT, save
from l1l2_core.wave2 import paired


def add_spectrum():
    path = OUT / "exp4_matryoshka_mimo.json"
    result = json.loads(path.read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for r in result["cells"]:
        with np.load(CACHE / (r["tag"] + ".npz")) as f:
            keys = f["metrics"].tolist()
            names = f["methods"].tolist()
            arr = f["values"][:, :, keys.index("psnr")]
        groups[r["family"], r["channel"]][r["dataset"]].append(arr)
    result["macro_psnr"] = []
    for (family, channel), by_dataset in groups.items():
        means = []
        draws = []
        for j, name in enumerate(sorted(by_dataset)):
            scores = np.mean(by_dataset[name], axis=0)
            means.append(scores.mean(0))
            sample = np.random.default_rng(180 + j).integers(len(scores), size=(2000, len(scores)))
            draws.append(scores[sample].mean(1))
        x = np.mean(means, axis=0)
        dist = np.mean(draws, axis=0)
        delta = dist[:, 3, None] - dist
        ci = np.quantile(delta, [0.025, 0.975], axis=0)
        result["macro_psnr"].append(
            {
                "family": family,
                "channel": channel,
                "mean": dict(zip(names, x)),
                "spectral_minus_baseline": {
                    n: [x[3] - x[i], *ci[:, i]] for i, n in enumerate(names[:3])
                },
            }
        )
    save(path, result)


def add_routing():
    path = OUT / "exp5_subband_mimo_diff.json"
    result = json.loads(path.read_text())
    for part in [result, result["consistent"]]:
        for r in part["cells"]:
            with np.load(CACHE / (r["tag"] + ".npz")) as f:
                x = f["values"]
                keys = f["metrics"].tolist()
                names = f["methods"].tolist()
            r["routing_delta"] = {}
            for suffix in ("WienerLMMSE", "ChannelPrecisionDDIM", "ScalarDDIM"):
                if "SubbandRouted+" + suffix not in names:
                    continue
                diff = (
                    x[:, names.index("SubbandRouted+" + suffix)]
                    - x[:, names.index("RawChannel+" + suffix)]
                )
                stats = np.vstack([diff.mean(0), paired(diff)])
                r["routing_delta"][suffix] = dict(zip(keys, stats.T.tolist()))
    save(path, result)


if __name__ == "__main__":
    add_spectrum()
    add_routing()
