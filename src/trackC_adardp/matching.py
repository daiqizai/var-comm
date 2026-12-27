"""Paired point estimates, seed variation and image bootstrap on mean scores.

Input tensors are seed x image x method x lambda x metric. The first S
draws retain individual seeds, followed by the estimate and 2,000 refits.
"""
from functools import lru_cache

import numpy as np

from . import METHODS


@lru_cache(None)
def counts(n):
    indices = np.random.default_rng(42).integers(n, size=(2000, n))
    return np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)


def draws(scores):
    x = np.asarray(scores, dtype=float)
    s, n = x.shape[:2]
    total = x.sum(0)
    boot = (counts(n) @ total.reshape(n, -1)).reshape(2000, *x.shape[2:]) / n / s
    return np.concatenate((x.mean(1), total.mean(0, keepdims=True)/s, boot))


def summary(v, s):
    return dict(per_seed=v[:s].tolist(), mean=v[:s].mean(0).tolist(),
                seed_std=v[:s].std(0, ddof=1).tolist(), estimate=v[s].tolist(),
                ci95=np.quantile(v[s+1:], [0.025, 0.975], axis=0).tolist())


def budget(x, y, groups=1):
    # Each group contributes its five deployable policies to the common bound.
    def policies(a):
        return a.reshape(len(a), groups, -1)[:, :, :5].reshape(len(a), -1)
    hi = policies(x.max(-1)).min(-1)
    lo = policies(np.where(y == y.max(-1, keepdims=True), x, -np.inf).max(-1)).max(-1)
    return ((hi + np.minimum(lo, hi))/2)[:, None, None]


def interpolate(x, y, target):
    a, b = x[..., None], y[..., None]
    good = ~((a <= x[..., None, :]) & (b <= y[..., None, :]) &
             ((a < x[..., None, :]) | (b < y[..., None, :]))).any(-1)
    left = np.where(good & (x <= target), x, -np.inf)
    right = np.where(good & (x >= target), x, np.inf)
    binding = np.isfinite(left.max(-1))
    hi = right.argmin(-1)
    lo = np.where(binding, left.argmax(-1), hi)
    # A diagnostic outside the five-policy bound can fall short even at
    # its strongest constraint point. Never extrapolate past that point.
    feasible = np.isfinite(right.min(-1))
    hi = np.where(feasible, hi, lo)
    binding &= feasible

    def get(t, j):
        return np.take_along_axis(t, j[..., None], -1)[..., 0]

    x0, x1 = get(x, lo), get(x, hi)
    y0, y1 = get(y, lo), get(y, hi)
    w = np.clip((target[..., 0]-x0)/np.maximum(1e-14, x1-x0), 0, 1)
    return y0+w*(y1-y0), binding


def front(x, y, groups=1):
    t = budget(x, y, groups)
    v, active = interpolate(x, y, t)
    return v, t[:, 0, 0], active


def points(averages):
    fallback = np.broadcast_to(averages[:, None, :2, 0, :], (len(averages), 7, 2, 6))
    return np.concatenate([averages[:, 2:], fallback], 2)


def solve(p, s, groups=1):
    lp, pt, pb = front(p[..., 0], -p[..., 2], groups)
    ps, lt, lb = front(-p[..., 2], p[..., 0], groups)
    targets = dict(psnr_target=summary(pt, s), lpips_target=summary(-lt, s),
                   psnr_binding=pb[:s+1].tolist(), lpips_binding=lb[:s+1].tolist())
    targets["psnr_feasible"] = (p[..., 0].max(-1) >= pt[:, None])[:s+1].tolist()
    targets["lpips_feasible"] = (p[..., 2].min(-1) <= -lt[:, None])[:s+1].tolist()
    return targets, -lp, ps


def table(scores):
    s = len(scores)
    avg = draws(scores)
    out, lp, ps = solve(points(avg), s)
    out["rows"] = summary(avg, s)
    out["paired_full_minus_method"] = summary(avg[:, 6:7]-avg, s)
    out["matched"] = {}
    for j, method in enumerate(METHODS[2:]):
        gain = lp[:, 0]-lp[:, j]
        out["matched"][method] = {k: summary(v, s) for k, v in dict(
            lpips_at_psnr=lp[:, j], psnr_at_lpips=ps[:, j],
            lpips_reduction_vs_global=gain,
            rel_lpips_reduction_pct_vs_global=gain/lp[:, 0].clip(1e-12)*100,
            psnr_gain_vs_global=ps[:, j]-ps[:, 0],
            full_lpips_reduction=lp[:, j]-lp[:, 4], full_psnr_gain=ps[:, 4]-ps[:, j],
            oracle_gap_closed_pct=gain/(lp[:, 0]-lp[:, -1]).clip(1e-12)*100,
        ).items()}
    return out


def contrast(first, second):
    """Second minus first, including oracle alpha, at joint deployable budgets."""
    s = len(first)
    a, b = draws(first), draws(second)
    out, lp, ps = solve(np.concatenate((points(a), points(b)), 1), s, 2)
    out.update(alpha_delta=summary(b[..., 5]-a[..., 5], s),
               lpips_first=summary(lp[:, :7], s), lpips_second=summary(lp[:, 7:], s),
               lpips_delta=summary(lp[:, 7:]-lp[:, :7], s),
               psnr_delta=summary(ps[:, 7:]-ps[:, :7], s))
    return out


def probe_stats(regions, curves, counts_by_image, t0):
    # Curves: image x endpoint family x alpha x [MSE, LPIPS].
    x = np.stack([-10*np.log10(curves[..., 0]), -curves[..., 1]], -1).mean(0)[None]
    lp, pt, _ = front(x[..., 0], x[..., 1])
    ps, lt, _ = front(x[..., 1], x[..., 0])
    patch = regions.sum(0)/counts_by_image.sum(0)[None, :, None]
    weak_gain = patch[0,0,1]-patch[2,0,1]
    return dict(regions=patch.tolist(), patch_psnr=(-10*np.log10(patch[...,0])).tolist(),
                weak_lpips_reduction=float(weak_gain),
                weak_target_met=bool(weak_gain >= 0.07 and patch[2,0,1] < patch[1,0,1]),
                clean_target_met=bool((patch[2,1] < patch[1,1]).all()),
                blocks=counts_by_image.sum(0).tolist(), mean_t0=float(t0.mean()),
                psnr_range=np.stack((x[0,...,0].min(1), x[0,...,0].max(1)), 1).tolist(),
                lpips_range=np.stack((-x[0,...,1].max(1), -x[0,...,1].min(1)), 1).tolist(),
                psnr_target=float(pt[0]), lpips_target=float(-lt[0]),
                lpips_at_psnr=(-lp[0]).tolist(), psnr_at_lpips=ps[0].tolist())
