"""Piecewise-linear Pareto interpolation, repeated inside each paired resample."""

import json

import numpy as np

from l1l2_core.wave import CACHE, OUT, save
from l1l2_core.wave2 import counts, paired

FILE = OUT / "exp3_ada_rdp.json"


def interpolate(x, y, target):
    # Both x and y are maximized. Keep only nondominated operating points.
    a, b = x[..., None], y[..., None]
    good = ~(
        (a <= x[..., None, :])
        & (b <= y[..., None, :])
        & ((a < x[..., None, :]) | (b < y[..., None, :]))
    ).any(-1)
    below = np.where(good & (x <= target), x, -np.inf)
    above = np.where(good & (x >= target), x, np.inf)
    lo = below.argmax(-1)
    hi = above.argmin(-1)
    binding = np.isfinite(below.max(-1))
    lo = np.where(binding, lo, hi)

    def get(u, i):
        return np.take_along_axis(u, i[..., None], axis=-1)[..., 0]

    x0, x1 = get(x, lo), get(x, hi)
    y0, y1 = get(y, lo), get(y, hi)
    w = np.clip((target[..., 0] - x0) / np.maximum(1e-14, x1 - x0), 0, 1)
    return y0 + w * (y1 - y0), binding


def budget(x, y):
    # Midpoint of the five deployable policies' common nondominated range.
    # If disjoint, use the tightest feasible budget and mark slack explicitly.
    hi = x[:, :5].max(-1).min(-1)
    lo = np.where(y == y.max(-1, keepdims=True), x, -np.inf).max(-1)[:, :5].max(-1)
    return ((hi + np.minimum(lo, hi)) / 2)[:, None, None]


def values(rows):
    with np.load(CACHE / (rows[0]["tag"] + ".npz")) as raw:
        methods = raw["methods"].tolist()
        metrics = raw["metrics"].tolist()
    arrays = []
    for row in rows:
        with np.load(CACHE / (row["tag"] + ".npz")) as raw:
            arrays.append(raw["values"])
    return np.stack(arrays, axis=2), methods, metrics


def match(rows):
    raw, methods, metrics = values(rows)
    x = raw[:, :, :, [metrics.index("psnr"), metrics.index("lpips_alex")]]
    boot = (
        np.vstack((np.ones((1, len(x))), np.rint(counts(len(x)) * len(x))))
        @ x.reshape(len(x), -1)
        / len(x)
    )
    boot = boot.reshape(-1, *x.shape[1:])
    # All policies can fall back to either endpoint, including on resamples.
    extra = np.broadcast_to(boot[:, None, :2, 0, :], (len(boot), 6, 2, 2))
    points = np.concatenate([boot[:, 2:], extra], axis=2)
    p, perception = points[..., 0], points[..., 1]
    pt = budget(p, -perception)
    lt = -budget(-perception, p)
    lp, pbind = interpolate(p, -perception, pt)
    ps, lbind = interpolate(-perception, p, -lt)
    out = {}

    def stat(a):
        return [float(a[0]), *np.quantile(a[1:], [0.025, 0.975]).tolist()]

    for i, m in enumerate(methods[2:]):
        out[m] = {
            "lpips_at_psnr": stat(-lp[:, i]),
            "psnr_at_lpips": stat(ps[:, i]),
            "psnr_binding": bool(pbind[0, i]),
            "lpips_binding": bool(lbind[0, i]),
            "lpips_reduction_vs_global": stat(lp[:, i] - lp[:, 0]),
            "full_lpips_reduction": stat(lp[:, 4] - lp[:, i]),
            "full_psnr_gain": stat(ps[:, 4] - ps[:, i]),
        }
    return {
        "dataset": rows[0]["dataset"],
        "condition": rows[0]["condition"],
        "psnr_target": float(pt[0, 0, 0]),
        "lpips_target": float(lt[0, 0, 0]),
        "methods": out,
    }


def postprocess(path=FILE):
    data = json.loads(path.read_text())
    groups = {}
    for r in data["cells"]:
        groups.setdefault((r["dataset"], r["condition"]), []).append(r)
    data["matching"] = (
        "Midpoint of overlapping deployable fronts per draw, or tightest feasible budget if disjoint. Triples = estimate, paired 2.5%, 97.5%. False binding indicates slack budget, no extrapolation."
    )
    data["matched"] = [match(rows) for rows in groups.values()]
    data["iso_paired"] = []
    for (name, condition), rows in groups.items():
        if condition == "mixed" or condition.endswith("_0.001"):
            continue
        db = condition.split("_")[0]
        x, methods, metrics = values(rows)
        y = values(groups[(name, db + "_0.001")])[0]
        k = metrics.index("alpha")
        delta = x[:, :, :, k] - y[:, :, :, k]
        low, high = paired(delta)
        data["iso_paired"].append(
            {
                "dataset": name,
                "condition": condition,
                "alpha_csi_minus_thermal": {
                    m: np.stack([delta.mean(0)[j], low[j], high[j]], 1).tolist()
                    for j, m in enumerate(methods)
                },
            }
        )
    save(path, data)


if __name__ == "__main__":
    postprocess()
