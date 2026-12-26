"""Independent re-computation from paired scores, using direct indexing and sorted fronts."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
FILES = ["exp3_ada_rdp", "exp4_matryoshka_mimo", "exp5_subband_mimo_diff"]
SIZES = {"cal": 240, "test150": 150, "kodak512": 24, "coco120": 120, "kodak256": 24}
TOL = 1e-11
worst = 0.0


def check(a, b):
    global worst
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    worst = max(worst, float(np.abs(a - b).max()))
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0)


def read(row):
    with np.load(ROOT / "cache" / (row["tag"] + ".npz")) as raw:
        return raw["values"], raw["methods"].tolist(), raw["metrics"].tolist()


def bootstrap(x):
    ids = np.random.default_rng(42).integers(len(x), size=(2000, len(x)))
    return np.concatenate([x[i].mean(1) for i in np.array_split(ids, 20)])


def ci(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def triple(x):
    return [x[0], *ci(x[1:])]


def verify_row(row):
    x, methods, keys = read(row)
    assert set(methods) == set(row["means"]) == set(row["mean_95"])
    assert set(row["paired_95"]) == set(methods) - {row["target"]}
    assert x.shape == (SIZES[row["dataset"]], len(methods), len(keys))
    assert len(x) == row["n"] and np.isfinite(x).all()
    b = bootstrap(x)
    bounds = ci(b)
    diff = ci(b[:, methods.index(row["target"]), None] - b)
    for j, m in enumerate(methods):
        assert set(row["means"][m]) == set(keys)
        check([row["means"][m][k] for k in keys], x[:, j].mean(0))
        check([row["mean_95"][m][k] for k in keys], bounds[:, j].T)
        if m != row["target"]:
            check([row["paired_95"][m][k] for k in keys], diff[:, j].T)


def front(x, y):
    # Descending constraint value, retain successive improvements in objective.
    idx = np.lexsort((-y, -x), axis=-1)
    xx = np.take_along_axis(x, idx, -1)
    yy = np.take_along_axis(y, idx, -1)
    best = np.maximum.accumulate(yy, -1)
    good = np.concatenate([np.ones_like(xx[..., :1], bool), np.diff(best, axis=-1) > 0], axis=-1)
    high = xx[:, :5, 0].min(1)
    low = np.where(good, xx, np.inf).min(-1)[:, :5].max(1)
    t = np.minimum(high, (low + high) / 2)
    left = (xx >= t[:, None, None]).sum(-1) - 1
    before = np.maximum.accumulate(np.where(good, np.arange(xx.shape[-1]), 0), axis=-1)
    left = np.take_along_axis(before, left[..., None], -1)[..., 0]
    right = np.where(good & (xx <= t[:, None, None]), np.arange(xx.shape[-1]), xx.shape[-1]).min(-1)
    active = right < xx.shape[-1]
    right = np.where(active, right, left)

    def get(a, i):
        return np.take_along_axis(a, i[..., None], -1)[..., 0]

    d = get(xx, left) - get(xx, right)
    frac = (get(xx, left) - t[:, None]) / np.where(d > 0, d, 1.0)
    v = get(yy, left) * (1 - frac) + get(yy, right) * frac
    return v, t[0], active[0]


def verify_rdp(r):
    groups = {}
    for row in r["cells"]:
        groups.setdefault((row["dataset"], row["condition"]), []).append(row)
    assert len(r["matched"]) == len(groups) == 21 and len(r["iso_paired"]) == 12
    assert len(r["probes"]) == 4 and len(set(r["gate_params"])) == 1
    for row in r["probes"]:
        verify_row(row)
    if "calibration_control" in r:
        verify_row(r["calibration_control"])
    deltas = {}
    for m in r["matched"]:
        name, cond = m["dataset"], m["condition"]
        rows = groups.pop((name, cond))
        assert [u["lam"] for u in rows] == [0.0, 0.05, 0.15, 0.35, 0.75, 1.5, 3.0]
        _arr, names, keys = read(rows[0])
        x = np.stack([read(u)[0] for u in rows], axis=2)
        deltas[(name, cond)] = x[:, :, :, keys.index("alpha")]
        q = x[:, :, :, [keys.index("psnr"), keys.index("lpips_alex")]]
        q = np.concatenate([q.mean(0, keepdims=True), bootstrap(q)])
        z = np.concatenate([q[:, 2:], np.repeat(q[:, None, :2, 0, :], 6, axis=1)], axis=2)
        a, t, b = front(z[..., 0], -z[..., 1])
        p, u, d = front(-z[..., 1], z[..., 0])
        check([t, -u], [m["psnr_target"], m["lpips_target"]])
        for j, k in enumerate(names[2:]):
            v = m["methods"][k]
            assert v["psnr_binding"] == b[j] and v["lpips_binding"] == d[j]
            for metric, vals in [
                ("lpips_at_psnr", -a[:, j]),
                ("psnr_at_lpips", p[:, j]),
                ("lpips_reduction_vs_global", a[:, j] - a[:, 0]),
                ("full_lpips_reduction", a[:, 4] - a[:, j]),
                ("full_psnr_gain", p[:, 4] - p[:, j]),
            ]:
                check(triple(vals), v[metric])
    assert not groups
    for pair in r["iso_paired"]:
        n, c = pair["dataset"], pair["condition"]
        delta = deltas[n, c] - deltas[n, c.split("_")[0] + "_0.001"]
        all_values = np.concatenate([delta.mean(0, keepdims=True), ci(bootstrap(delta))])
        for i, m in enumerate(names):
            check(pair["alpha_csi_minus_thermal"][m], all_values[:, i].T)


def verify_spectral_summary(r):
    assert len(r["macro_psnr"]) == 12
    for m in r["macro_psnr"]:
        group = [
            a for a in r["cells"] if (a["channel"], a["family"]) == (m["channel"], m["family"])
        ]
        assert len(group) == 9
        names = list(group[0]["means"])
        check(
            [m["mean"][k] for k in names],
            np.mean([[a["means"][k]["psnr"] for k in names] for a in group], axis=0),
        )
        samples = []
        for j, dataset in enumerate(sorted({a["dataset"] for a in group})):
            vectors = []
            for a in group:
                if a["dataset"] != dataset:
                    continue
                x, _, keys = read(a)
                raw = x[:, :, keys.index("psnr")]
                vectors.append(raw[:, 3, None] - raw[:, :3])
            x = np.mean(vectors, 0)
            draws = np.random.default_rng(180 + j).integers(len(x), size=(2000, len(x)))
            counts = np.array([np.bincount(idx, minlength=len(x)) for idx in draws])
            samples.append(np.vstack([x.mean(0), counts @ x / len(x)]))
        tests = np.mean(samples, 0)
        for i, n in enumerate(names[:3]):
            check(triple(tests[:, i]), m["spectral_minus_baseline"][n])


def verify_routing(r):
    for version in [r, r["consistent"]]:
        for row in version["cells"]:
            x, methods, keys = read(row)
            assert len(row["routing_delta"]) == (2 if len(methods) == 7 else 3)
            for suffix, v in row["routing_delta"].items():
                diff = (
                    x[:, methods.index("SubbandRouted+" + suffix)]
                    - x[:, methods.index("RawChannel+" + suffix)]
                )
                check([v[k] for k in keys], np.vstack([diff.mean(0), ci(bootstrap(diff))]).T)


def verify(index):
    r = json.loads((ROOT / (FILES[index - 3] + ".json")).read_text())
    assert r["peak_reserved_bytes"] <= 14_000_000_000
    if index == 3:
        grid = {
            (n, "mixed", lambda_value)
            for n, lambda_value in product(["test150", "coco120", "kodak512"], r["lambdas"])
        }
        grid.update(
            (n, f"{db}_{e}", lambda_value)
            for n, db, e, lambda_value in product(
                ["test150", "kodak512"], [3, 6, 10], [0.001, 0.15, 0.30], r["lambdas"]
            )
        )
        fields = ["dataset", "condition", "lam"]
    elif index == 4:
        assert len({t["parameters"] for t in r["training"]}) == 1
        assert all(t["trace"][-1][0] == 2500 for t in r["training"])
        options = {
            "norm": ["Balanced", "Moderate", "Rank2", "Rank1"],
            "fixed": ["Balanced", "Moderate", "Rank1"],
            "physical": ["Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole"],
        }
        grid = {
            (n, f, c, s)
            for f in options
            for n, c, s in product(["test150", "coco120", "kodak256"], options[f], [5, 12, 20])
        }
        fields = ["dataset", "family", "channel", "snr"]
    else:
        grid = set(product(["kodak512", "test150"], ["Rayleigh", "Kron0.85"], [0, 6, 12]))
        fields = ["dataset", "channel", "snr"]
        m = np.asarray(r["matrix"])
        assert np.max(np.abs(m @ m.T - np.eye(16))) < 1e-6 and np.all(np.diff(r["energy"]) <= 0)
    for row in r["cells"]:
        grid.remove(tuple(row[k] for k in fields))
        assert len(row["means"]) == {3: 8, 4: 4, 5: 7}[index]
        verify_row(row)
        if index == 4:
            v, _, keys = read(row)
            check(
                v[:, :, keys.index("order_db")],
                (v[:, :, keys.index("psnr")] - v[:, :, keys.index("shuffle_psnr")]).astype(
                    np.float32
                ),
            )
            if row["channel"] == "Balanced":
                assert np.all(v[:, :, keys.index("order_db")] == 0)
    assert not grid
    if index == 4:
        verify_spectral_summary(r)
    if index == 5:
        verify_routing(r)
        alt = r["consistent"]
        assert alt["peak_reserved_bytes"] < 14e9 and len(alt["cells"]) == 12
        check(alt["matrix"], r["matrix"])
        for a, b in zip(r["cells"], alt["cells"]):
            assert all(a[k] == b[k] for k in fields) and len(b["means"]) == 9
            verify_row(b)
            for name in [
                "RawChannel+WienerLMMSE",
                "RawChannel+ScalarDDIM",
                "SubbandRouted+WienerLMMSE",
            ]:
                assert a["means"][name] == b["means"][name]
        print("Consistent DDIM sweep verified", len(alt["cells"]))
    if index == 3:
        assert "calibration_control" in r
        verify_rdp(r)
        alt = r["projected"]
        assert alt["peak_reserved_bytes"] < 14e9 and alt["ddim_residual"] == 0.35
        assert len(alt["cells"]) == len(r["cells"])
        for a, b in zip(r["cells"], alt["cells"]):
            assert all(a[k] == b[k] for k in fields)
            verify_row(b)
            assert a["means"]["Endpoint-Fidelity"] == b["means"]["Endpoint-Fidelity"]
        verify_rdp(alt)
        print("Projected DDIM sweep verified", len(alt["cells"]))
    print(FILES[index - 3], len(r["cells"]), "verified. Running max abs discrepancy", worst)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or [3, 4, 5]:
        verify(i)
