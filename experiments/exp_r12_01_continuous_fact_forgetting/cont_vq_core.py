#!/usr/bin/env python3
"""Exact analytical & continuous vector-quantization core for Round 12 EXP-R12-01 (E1).

Tests whether Zero-Common-Randomness Semantic Fact Forgetting (`K=2 -> K=4 -> K=8`) survives
beyond discrete 8-atom tables in genuine high-dimensional continuous representations (Regime I
unsupervised standardized space and Regime II frozen L2-regularized task-weighted space), and
measures the exact distortion price of same-budget non-forgetting repairs (`B` top-down nested
tree VQ, `C` parent-bit + residual VQ, `D` score-thresholded split VQ, `E` 1D score VQ, `F`
within-subject permuted-label negative control, and `G` unused-extra-bits baseline) across
perception interpolation parameters `alpha in {0, 1/2, 1}`.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def exact_one_sided_binomial_sign_test(
    diffs_q: Sequence[Fraction],
    sesoi_q: Fraction,
) -> dict[str, Any]:
    """Exact one-sided sign test on `Delta_i - sesoi_q` (H1: median(Delta_i) > sesoi_q, §E1.5 G3)."""
    shifted = [d - sesoi_q for d in diffs_q]
    n_pos = sum(1 for z in shifted if z > 0)
    n_neg = sum(1 for z in shifted if z < 0)
    n_zero = sum(1 for z in shifted if z == 0)
    n_eff = n_pos + n_neg
    if n_eff == 0:
        p_q = Fraction(1, 1)
    else:
        tail = sum(math.comb(n_eff, k) for k in range(n_pos, n_eff + 1))
        p_q = Fraction(tail, 1 << n_eff)
    return {
        "n_total": len(diffs_q),
        "n_effective_nonzero": n_eff,
        "n_strictly_above_sesoi": n_pos,
        "n_strictly_below_sesoi": n_neg,
        "n_exact_ties_at_sesoi": n_zero,
        "sesoi_exact_str": f"{sesoi_q.numerator}/{sesoi_q.denominator}",
        "sesoi_float": float(sesoi_q),
        "p_sign_exact_str": f"{p_q.numerator}/{p_q.denominator}",
        "p_sign_one_sided_float": float(p_q),
    }


def fit_standardizer_and_logistic_scorer(
    x_fit_raw: np.ndarray,
    f_fit: np.ndarray,
    lambda_reg_q: Fraction = Fraction(1, 200),
    var_eps: float = 1e-12,
) -> dict[str, Any]:
    """Fit zero-variance-purged standardization and exact L2 logistic regression on `fit` ONLY (§E1.2)."""
    xr = np.asarray(x_fit_raw, dtype=np.float64)
    y = np.asarray(f_fit, dtype=np.float64)
    if xr.ndim != 2 or y.ndim != 1 or xr.shape[0] != y.shape[0] or xr.shape[0] < 10:
        raise ValueError("Invalid fit arrays in fit_standardizer_and_logistic_scorer")

    mu_raw = np.mean(xr, axis=0)
    var_raw = np.mean((xr - mu_raw) ** 2, axis=0)
    keep_idx = np.flatnonzero(var_raw > var_eps).astype(np.int64)
    if keep_idx.size < 8:
        raise RuntimeError(f"Insufficient non-zero variance features: {keep_idx.size}")
    std_raw = np.sqrt(var_raw[keep_idx])

    x_std = (xr[:, keep_idx] - mu_raw[keep_idx]) / std_raw
    x_bar = np.mean(x_std, axis=0)
    v_x = float(np.mean(np.sum((x_std - x_bar) ** 2, axis=1)))
    if not (math.isfinite(v_x) and v_x > 0.0):
        raise RuntimeError(f"Invalid V_X={v_x}")

    lam = float(lambda_reg_q)
    n_fit, d_eff = x_std.shape

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(theta[0])
        w = theta[1:]
        logits = b + x_std @ w
        loss_vec = np.logaddexp(0.0, logits) - y * logits
        p = expit(logits)
        diff = (p - y) / float(n_fit)
        f_val = float(np.mean(loss_vec) + lam * float(np.dot(w, w)))
        grad = np.empty_like(theta)
        grad[0] = float(np.sum(diff))
        grad[1:] = x_std.T @ diff + (2.0 * lam) * w
        return f_val, grad

    theta0 = np.zeros(d_eff + 1, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-13, "ftol": 1e-15, "maxiter": 2000},
    )
    theta = np.asarray(res.x, dtype=np.float64)

    # Exact damped Newton-Raphson polish to drive ||grad||_inf <= 1e-13
    for _ in range(25):
        f_cur, g_cur = obj_and_grad(theta)
        if float(np.max(np.abs(g_cur))) <= 1e-13:
            break
        b = float(theta[0])
        w = theta[1:]
        p = expit(b + x_std @ w)
        wt = (p * (1.0 - p)) / float(n_fit)
        hess = np.zeros((d_eff + 1, d_eff + 1), dtype=np.float64)
        hess[0, 0] = float(np.sum(wt))
        xw = x_std * wt[:, None]
        g0w = np.sum(xw, axis=0)
        hess[0, 1:] = g0w
        hess[1:, 0] = g0w
        hess[1:, 1:] = x_std.T @ xw + (2.0 * lam) * np.eye(d_eff, dtype=np.float64)
        step = np.linalg.solve(hess, g_cur)
        step_scale = 1.0
        while step_scale >= 1e-8:
            cand = theta - step_scale * step
            f_cand, _ = obj_and_grad(cand)
            if f_cand <= f_cur + 1e-15:
                theta = cand
                break
            step_scale *= 0.5

    final_loss, final_grad = obj_and_grad(theta)
    grad_inf = float(np.max(np.abs(final_grad)))
    if grad_inf > 1e-10:
        raise RuntimeError(f"Logistic regression failed to converge tightly: ||grad||_inf={grad_inf}")

    return {
        "n_fit": int(n_fit),
        "d_raw": int(xr.shape[1]),
        "d_active": int(d_eff),
        "keep_indices": [int(i) for i in keep_idx.tolist()],
        "mu_raw_active": [float(v) for v in mu_raw[keep_idx].tolist()],
        "std_raw_active": [float(v) for v in std_raw.tolist()],
        "x_bar_std": [float(v) for v in x_bar.tolist()],
        "V_X_fit": v_x,
        "logistic_b": float(theta[0]),
        "logistic_w": [float(v) for v in theta[1:].tolist()],
        "logistic_lambda_reg_str": f"{lambda_reg_q.numerator}/{lambda_reg_q.denominator}",
        "logistic_final_obj": final_loss,
        "logistic_grad_linf": grad_inf,
    }


def transform_representations(
    x_raw: np.ndarray,
    prep: Mapping[str, Any],
    fact_weight_q: Fraction = Fraction(6, 5),
) -> dict[str, np.ndarray]:
    """Compute standardized X, frozen semantic score s(X) (NEVER reading F!), phi_I(X), and phi_II(X) (§E1.2)."""
    xr = np.asarray(x_raw, dtype=np.float64)
    keep = np.asarray(prep["keep_indices"], dtype=np.int64)
    mu = np.asarray(prep["mu_raw_active"], dtype=np.float64)
    sd = np.asarray(prep["std_raw_active"], dtype=np.float64)
    xb = np.asarray(prep["x_bar_std"], dtype=np.float64)
    v_x = float(prep["V_X_fit"])
    b = float(prep["logistic_b"])
    w = np.asarray(prep["logistic_w"], dtype=np.float64)

    x_std = (xr[:, keep] - mu) / sd
    xc = x_std - xb
    scores = expit(b + x_std @ w)

    phi_1 = xc / math.sqrt(2.0 * v_x)
    scale_bg = math.sqrt(3.0 / (8.0 * v_x))
    scale_s = math.sqrt(float(fact_weight_q))
    phi_2 = np.concatenate([scale_bg * xc, (scale_s * scores)[:, None]], axis=1)

    return {
        "x_std": x_std,
        "scores": scores,
        "phi_I": phi_1,
        "phi_II": phi_2,
    }


def _lloyd_kmeans_single(
    pts: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Single k-means++ initialization followed by deterministic Lloyd updates up to `max_iter`."""
    n, d = pts.shape
    if n < k:
        raise ValueError(f"Cannot fit k={k} clusters on n={n} points")

    centers = np.empty((k, d), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = pts[first_idx]
    min_sq = np.sum((pts - centers[0]) ** 2, axis=1)

    for c_idx in range(1, k):
        tot_sq = float(np.sum(min_sq))
        if tot_sq <= 1e-18:
            pick = int(rng.integers(0, n))
        else:
            probs = min_sq / tot_sq
            probs = np.maximum(probs, 0.0)
            probs /= float(np.sum(probs))
            pick = int(rng.choice(n, p=probs))
        centers[c_idx] = pts[pick]
        new_sq = np.sum((pts - centers[c_idx]) ** 2, axis=1)
        min_sq = np.minimum(min_sq, new_sq)

    pts_norm2 = np.sum(pts ** 2, axis=1)[:, None]
    labels = np.zeros(n, dtype=np.int64)
    it_used = 0
    for it in range(1, int(max_iter) + 1):
        it_used = it
        c_norm2 = np.sum(centers ** 2, axis=1)[None, :]
        sq_dists = np.maximum(0.0, pts_norm2 + c_norm2 - 2.0 * (pts @ centers.T))
        new_labels = np.argmin(sq_dists, axis=1).astype(np.int64)

        # Resolve any empty cluster deterministically by moving it to the highest-error sample
        min_d = sq_dists[np.arange(n), new_labels]
        for m in range(k):
            if not np.any(new_labels == m):
                far_idx = int(np.argmax(min_d))
                new_labels[far_idx] = m
                min_d[far_idx] = -1.0

        new_centers = np.empty_like(centers)
        for m in range(k):
            mask = new_labels == m
            new_centers[m] = np.mean(pts[mask], axis=0)

        if it > 1 and np.array_equal(new_labels, labels):
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    # Final exact assignment under converged centers (tie-broken by smallest index via argmin)
    c_norm2 = np.sum(centers ** 2, axis=1)[None, :]
    sq_dists = np.maximum(0.0, pts_norm2 + c_norm2 - 2.0 * (pts @ centers.T))
    labels = np.argmin(sq_dists, axis=1).astype(np.int64)
    mse = float(np.mean(np.sum((pts - centers[labels]) ** 2, axis=1)))
    return centers, labels, mse, it_used


def fit_multistart_vq(
    pts: np.ndarray,
    k: int,
    rng_list: Sequence[np.random.Generator],
    max_iter: int = 300,
    near_opt_tol: float = 0.01,
) -> dict[str, Any]:
    """Run 32 PCG64 restarts, rank by training MSE, and extract near-optimal set A_K (§E1.3)."""
    runs: list[dict[str, Any]] = []
    for r_idx, rng in enumerate(rng_list):
        centers, labels, mse, it_used = _lloyd_kmeans_single(pts, k, rng, max_iter=max_iter)
        runs.append(
            {
                "restart_index": int(r_idx),
                "centers": centers,
                "fit_labels": labels,
                "fit_mse": mse,
                "iterations": int(it_used),
            }
        )
    runs_sorted = sorted(runs, key=lambda d: (d["fit_mse"], d["restart_index"]))
    best_mse = float(runs_sorted[0]["fit_mse"])
    thresh = (1.0 + float(near_opt_tol)) * best_mse
    near_opt = [r for r in runs_sorted if float(r["fit_mse"]) <= thresh + 1e-15]
    return {
        "k": int(k),
        "best": runs_sorted[0],
        "all_runs_sorted": runs_sorted,
        "near_optimal_runs": near_opt,
        "best_fit_mse": best_mse,
        "worst_fit_mse": float(runs_sorted[-1]["fit_mse"]),
        "num_near_optimal": len(near_opt),
    }


def assign_nearest_centroid(pts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    pts_norm2 = np.sum(pts ** 2, axis=1)[:, None]
    c_norm2 = np.sum(centers ** 2, axis=1)[None, :]
    sq_dists = np.maximum(0.0, pts_norm2 + c_norm2 - 2.0 * (pts @ centers.T))
    return np.argmin(sq_dists, axis=1).astype(np.int64)


def fit_1d_optimal_quantizer(s_fit: np.ndarray, k: int) -> np.ndarray:
    """Exact 1D sorted k-means optimal scalar thresholds (returns k sorted 1D centers)."""
    s = np.sort(np.asarray(s_fit, dtype=np.float64))
    n = s.shape[0]
    if k == 1:
        return np.array([float(np.mean(s))], dtype=np.float64)
    # Prefix sums for O(1) interval cost
    ps1 = np.concatenate([[0.0], np.cumsum(s)])
    ps2 = np.concatenate([[0.0], np.cumsum(s * s)])

    def seg_cost(i: int, j: int) -> float:
        # inclusive [i, j-1]
        cnt = j - i
        if cnt <= 0:
            return 0.0
        sm = ps1[j] - ps1[i]
        s2 = ps2[j] - ps2[i]
        return max(0.0, float(s2 - (sm * sm) / float(cnt)))

    # Divide-and-conquer DP (Monge / quadrangle inequality holds for 1D squared error!)
    dp_prev = np.array([seg_cost(0, j) for j in range(n + 1)], dtype=np.float64)
    split_idx = np.zeros((k + 1, n + 1), dtype=np.int64)

    for g in range(2, k + 1):
        dp_curr = np.full(n + 1, math.inf, dtype=np.float64)

        def compute_layer(j_lo: int, j_hi: int, opt_lo: int, opt_hi: int) -> None:
            if j_lo > j_hi:
                return
            j_mid = (j_lo + j_hi) // 2
            best_val = math.inf
            best_i = opt_lo
            hi_bound = min(j_mid - 1, opt_hi)
            for i in range(max(g - 1, opt_lo), hi_bound + 1):
                val = dp_prev[i] + seg_cost(i, j_mid)
                if val < best_val:
                    best_val = val
                    best_i = i
            dp_curr[j_mid] = best_val
            split_idx[g, j_mid] = best_i
            compute_layer(j_lo, j_mid - 1, opt_lo, best_i)
            compute_layer(j_mid + 1, j_hi, best_i, opt_hi)

        compute_layer(g, n, g - 1, n - 1)
        dp_prev = dp_curr

    # Backtrack intervals
    bounds = [n]
    cur = n
    for g in range(k, 1, -1):
        cur = int(split_idx[g, cur])
        bounds.append(cur)
    bounds.append(0)
    bounds.reverse()
    centers_1d = np.array(
        [float(np.mean(s[bounds[m] : bounds[m + 1]])) for m in range(k)],
        dtype=np.float64,
    )
    return centers_1d


def build_bucket_decoder_bank(
    phi_fit: np.ndarray,
    x_std_fit: np.ndarray,
    f_fit: np.ndarray,
    m_fit: np.ndarray,
    k_buckets: int,
    logistic_b: float,
    logistic_w: np.ndarray,
) -> dict[str, Any]:
    """Precompute exact training-bucket statistics for analytical evaluation across alpha in {0, 1/2, 1}."""
    n_fit = phi_fit.shape[0]
    global_p1 = float(np.mean(f_fit))
    global_phi = np.mean(phi_fit, axis=0)
    global_x = np.mean(x_std_fit, axis=0)

    buckets: list[dict[str, Any]] = []
    for m in range(int(k_buckets)):
        idx = np.flatnonzero(m_fit == m)
        cnt = int(idx.size)
        if cnt == 0:
            buckets.append(
                {
                    "count": 0,
                    "pos_count": 0,
                    "p_f1_fit": global_p1,
                    "mu_phi": global_phi,
                    "var_phi": 0.0,
                    "mu_x": global_x,
                    "scorer_pos_rate_by_alpha": {
                        "0": float(expit(logistic_b + float(np.dot(logistic_w, global_x))) >= 0.5),
                        "1/2": float(expit(logistic_b + float(np.dot(logistic_w, global_x))) >= 0.5),
                        "1": float(expit(logistic_b + float(np.dot(logistic_w, global_x))) >= 0.5),
                    },
                }
            )
            continue
        phi_b = phi_fit[idx]
        x_b = x_std_fit[idx]
        f_b = f_fit[idx]
        mu_phi = np.mean(phi_b, axis=0)
        var_phi = float(np.mean(np.sum((phi_b - mu_phi) ** 2, axis=1)))
        mu_x = np.mean(x_b, axis=0)
        pos_cnt = int(np.sum(f_b == 1))

        # Exact expected positive scorer reading on reconstructed feature X_hat_alpha = (1-alpha)*mu_x + alpha*X_tilde
        # where X_tilde is drawn uniformly from training atoms in bucket m (no Monte Carlo noise!):
        scorer_rates: dict[str, float] = {}
        for a_str, a_val in [("0", 0.0), ("1/2", 0.5), ("1", 1.0)]:
            if a_val == 0.0:
                sc = float(expit(logistic_b + float(np.dot(logistic_w, mu_x))))
                scorer_rates[a_str] = 1.0 if sc >= 0.5 else 0.0
            else:
                x_hat_atoms = (1.0 - a_val) * mu_x[None, :] + a_val * x_b
                scs = expit(logistic_b + x_hat_atoms @ logistic_w)
                scorer_rates[a_str] = float(np.mean(scs >= 0.5))

        buckets.append(
            {
                "count": cnt,
                "pos_count": pos_cnt,
                "p_f1_fit": float(Fraction(pos_cnt, cnt)),
                "mu_phi": mu_phi,
                "var_phi": var_phi,
                "mu_x": mu_x,
                "scorer_pos_rate_by_alpha": scorer_rates,
            }
        )
    return {"k_buckets": int(k_buckets), "n_fit": int(n_fit), "buckets": buckets}


def evaluate_subject_exact(
    phi_subj: np.ndarray,
    f_subj: np.ndarray,
    m_subj: np.ndarray,
    bank: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate exact rational J_{K,i} and analytical reconstruction metrics for one subject across alpha."""
    n_i = int(phi_subj.shape[0])
    f_int = np.asarray(f_subj, dtype=np.int64)
    m_int = np.asarray(m_subj, dtype=np.int64)
    pos_i = int(np.sum(f_int == 1))
    neg_i = n_i - pos_i
    if pos_i <= 0 or neg_i <= 0:
        raise RuntimeError(f"Subject lacks both classes (pos={pos_i}, neg={neg_i})")

    pi_q = Fraction(pos_i, n_i)
    denom_q = pi_q * (Fraction(1, 1) - pi_q)
    k_b = int(bank["k_buckets"])
    b_list = bank["buckets"]

    var_num_q = Fraction(0, 1)
    cal_bias = 0.0
    paired_label_keep = 0.0
    base_sq_err = np.empty(n_i, dtype=np.float64)
    var_add = np.empty(n_i, dtype=np.float64)

    scorer_pos_sum = {"0": 0.0, "1/2": 0.0, "1": 0.0}

    for m in range(k_b):
        mask = m_int == m
        cnt_m = int(np.sum(mask))
        if cnt_m == 0:
            continue
        pos_m = int(np.sum(f_int[mask] == 1))
        w_m_q = Fraction(cnt_m, n_i)
        p1_m_q = Fraction(pos_m, cnt_m)
        diff_q = p1_m_q - pi_q
        var_num_q += w_m_q * diff_q * diff_q

        bk = b_list[m]
        p1_fit = float(bk["p_f1_fit"])
        cal_bias += (cnt_m / float(n_i)) * abs(p1_fit - float(p1_m_q))

        # Paired label retention with training-bucket draw
        paired_label_keep += pos_m * p1_fit + (cnt_m - pos_m) * (1.0 - p1_fit)

        diff_phi = phi_subj[mask] - bk["mu_phi"][None, :]
        base_sq_err[mask] = np.sum(diff_phi ** 2, axis=1)
        var_add[mask] = float(bk["var_phi"])

        for a_str in ("0", "1/2", "1"):
            scorer_pos_sum[a_str] += pos_m * float(bk["scorer_pos_rate_by_alpha"][a_str])

    j_q = var_num_q / denom_q
    dist_by_alpha = {
        "0": float(np.mean(base_sq_err)),
        "1/2": float(np.mean(base_sq_err + 0.25 * var_add)),
        "1": float(np.mean(base_sq_err + 1.0 * var_add)),
    }
    pos_keep_by_alpha = {a_str: scorer_pos_sum[a_str] / float(pos_i) for a_str in ("0", "1/2", "1")}
    fnr_by_alpha = {a_str: 1.0 - pos_keep_by_alpha[a_str] for a_str in ("0", "1/2", "1")}

    return {
        "n_windows": n_i,
        "n_pos": pos_i,
        "pi_exact_str": f"{pi_q.numerator}/{pi_q.denominator}",
        "pi_float": float(pi_q),
        "J_exact_q": j_q,
        "J_exact_str": f"{j_q.numerator}/{j_q.denominator}",
        "J_float": float(j_q),
        "distortion_by_alpha": dist_by_alpha,
        "paired_bucket_label_retention": paired_label_keep / float(n_i),
        "scorer_positive_retention_by_alpha": pos_keep_by_alpha,
        "scorer_false_negative_rate_by_alpha": fnr_by_alpha,
        "train_test_bucket_posterior_bias": cal_bias,
    }
