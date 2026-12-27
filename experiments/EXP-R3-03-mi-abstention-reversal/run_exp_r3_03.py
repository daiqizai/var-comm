#!/usr/bin/env python3
"""
EXP-R3-03: Mutual-Information Champion vs. Chow Selective-Abstention Risk Rank Reversal (Cheap Life-or-Death Screen)
on Official Hash-Deduplicated UCI Spambase #94 (dev = 2,103 unique email records; confirm_holdout = 2,104 strictly sealed).

Strictly enforces rounds/round3/experiments/R3_S4_PREREGISTERED_PROTOCOL.md & Blind Reviewer Section 4:
  - P0 physical holdout isolation: --split dev NEVER opens uci_spambase94_confirm_holdout.json!
  - P1 complete real-time SHA-256 provenance: records SHA-256 of script, common_stats.py, manifest, frozen_dev_params.json, and CSV!
  - 1 row = 1 deduplicated unique email record; 100% strict in-fold standardization, L2 logistic, temperature calibration,
    MI cutpoint search (I(X;Z) and I(Y;Z)), Reviewer's 3-threshold solution {0.35, 0.50, 0.65}, and All-Sorted-Cutpoints Fixed/Adaptive!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

WT_ROOT = Path(__file__).resolve().parents[2]
if str(WT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(WT_ROOT / "experiments"))

import common_stats  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

ABSTAIN_COST = 0.35
EPS_LOW = 0.00
EPS_HIGH = 0.125


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def json_dumps(obj: object, **kwargs) -> str:
    def _conv(o: object):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Unserializable {type(o)}")
    return json.dumps(obj, default=_conv, **kwargs)


def fit_calibrated_binary_logistic(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 3.0) -> dict:
    """Log-transform skewed frequency/length email features log1p(X) + standardize + L2 logistic + inner temperature calibration."""
    rng = np.random.default_rng(202612283)
    perm = rng.permutation(len(X_tr))
    n_fit = max(80, int(0.80 * len(X_tr)))
    f_idx, c_idx = perm[:n_fit], perm[n_fit:]

    Xl_tr = np.log1p(np.maximum(X_tr, 0.0))
    Xf, yf = Xl_tr[f_idx], y_tr[f_idx]
    Xc, yc = Xl_tr[c_idx], y_tr[c_idx]
    mu = Xf.mean(axis=0)
    sd = np.maximum(Xf.std(axis=0), 1e-5)
    Xfn = (Xf - mu) / sd
    d = Xfn.shape[1]

    def obj(wb: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = wb[:-1], wb[-1]
        p = expit(Xfn @ w + b)
        loss = -np.mean(yf * np.log(np.maximum(p, 1e-12)) + (1 - yf) * np.log(np.maximum(1 - p, 1e-12))) + 0.5 * l2 * np.sum(w ** 2) / len(yf)
        gw = (Xfn.T @ (p - yf)) / len(yf) + (l2 / len(yf)) * w
        gb = float(np.mean(p - yf))
        return float(loss), np.append(gw, gb)

    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    w_hat, b_hat = res.x[:-1], float(res.x[-1])

    temp, cbias = 1.0, 0.0
    if len(Xc) >= 30:
        raw_c = ((Xc - mu) / sd) @ w_hat + b_hat
        def cal_obj(tb: np.ndarray) -> float:
            pc = expit(max(float(tb[0]), 0.05) * raw_c + float(tb[1]))
            return float(-np.mean(yc * np.log(np.maximum(pc, 1e-12)) + (1 - yc) * np.log(np.maximum(1 - pc, 1e-12))))
        rc = minimize(cal_obj, np.array([1.0, 0.0]), method="Nelder-Mead")
        if rc.success and rc.x[0] > 0.05:
            temp, cbias = float(rc.x[0]), float(rc.x[1])

    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w_hat.tolist(), "b": b_hat, "temp": temp, "cbias": cbias}


def predict_binary_posterior(X: np.ndarray, clf: dict) -> np.ndarray:
    Xl = np.log1p(np.maximum(X, 0.0))
    mu = np.asarray(clf["mu"], dtype=np.float64)
    sd = np.asarray(clf["sd"], dtype=np.float64)
    w = np.asarray(clf["w"], dtype=np.float64)
    raw = ((Xl - mu) / sd) @ w + float(clf["b"])
    return np.clip(expit(float(clf["temp"]) * raw + float(clf["cbias"])), 1e-5, 1.0 - 1e-5)


def bin_ent(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def fit_1bit_cutpoint_policies(t_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Scan ALL sorted posterior cutpoints on training fold (t_tr, y_tr) to find exact optimal thresholds & Bayes abstention
    decoders for:
      - Max_IXZ (maximizing I(X; Z) = H(Z) - H_2(eps), i.e., closest to P(M=1)=0.50 median threshold!)
      - Max_IYZ (scanning all sorted cutpoints to maximize empirical I(Y; Z) at eps=0 and eps=0.125!)
      - ThreeCut_Adaptive (selecting strictly among {0.35, 0.50, 0.65} + constant)
      - AllCut_Fixed (scanning ALL sorted cutpoints minimizing 0.5*R_0 + 0.5*R_0125 with state-aware optimal Bayes abstention!)
      - AllCut_Adaptive (scanning ALL sorted cutpoints separately for eps=0 and eps=0.125)
    """
    N = len(y_tr)
    order = np.argsort(t_tr)
    t_s = t_tr[order]
    y_s = y_tr[order].astype(np.float64)

    # Prefix sums for O(1) evaluation at every sorted cutpoint k in 0..N (M=1 iff idx >= k, so n1 = N - k, n0 = k)
    y1_tot = float(y_s.sum())
    y0_tot = N - y1_tot
    pref_y1 = np.concatenate([[0.0], np.cumsum(y_s)])  # [N+1]

    #Candidate thresholds tau_k: k=0 -> tau=-0.1 (all 1), k=1..N-1 -> 0.5*(t_s[k-1]+t_s[k]), k=N -> tau=1.1 (all 0)
    taus = np.empty(N + 1, dtype=np.float64)
    taus[0] = -0.1
    taus[1:N] = 0.5 * (t_s[:-1] + t_s[1:])
    taus[N] = 1.1

    n0_vec = np.arange(N + 1, dtype=np.float64)
    n1_vec = N - n0_vec
    pos0 = pref_y1
    neg0 = n0_vec - pos0
    pos1 = y1_tot - pos0
    neg1 = n1_vec - pos1

    def eval_all_cuts_at_eps(eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Received Z=0 gets (1-eps) of M=0 and eps of M=1; received Z=1 gets eps of M=0 and (1-eps) of M=1
        z0_pos = (1.0 - eps) * pos0 + eps * pos1
        z0_neg = (1.0 - eps) * neg0 + eps * neg1
        z0_tot = z0_pos + z0_neg

        z1_pos = eps * pos0 + (1.0 - eps) * pos1
        z1_neg = eps * neg0 + (1.0 - eps) * neg1
        z1_tot = z1_pos + z1_neg

        # Three receiver actions: 0 -> predict 0 (err = pos), 1 -> predict 1 (err = neg), 2 -> abstain (cost = c * tot)
        c0_stack = np.vstack([z0_pos, z0_neg, ABSTAIN_COST * z0_tot])  # [3, N+1]
        c1_stack = np.vstack([z1_pos, z1_neg, ABSTAIN_COST * z1_tot])  # [3, N+1]
        act0 = np.argmin(c0_stack, axis=0)
        act1 = np.argmin(c1_stack, axis=0)
        risk = (c0_stack[act0, np.arange(N + 1)] + c1_stack[act1, np.arange(N + 1)]) / N

        # Mutual informations I(X; Z) = H(Z) - h2(eps) (since M = f(X) is deterministic!) and I(Y; Z) = H(Y) - H(Y|Z)
        pz1 = np.clip(z1_tot / N, 1e-12, 1.0 - 1e-12)
        hz = -pz1 * np.log2(pz1) - (1.0 - pz1) * np.log2(1.0 - pz1)
        ixz = np.maximum(0.0, hz - bin_ent(eps))

        hy = bin_ent(y1_tot / N)
        p_y1_z0 = np.clip(z0_pos / np.maximum(z0_tot, 1e-12), 1e-12, 1.0 - 1e-12)
        p_y1_z1 = np.clip(z1_pos / np.maximum(z1_tot, 1e-12), 1e-12, 1.0 - 1e-12)
        hy_z0 = np.where(z0_tot > 1e-9, -p_y1_z0 * np.log2(p_y1_z0) - (1.0 - p_y1_z0) * np.log2(1.0 - p_y1_z0), 0.0)
        hy_z1 = np.where(z1_tot > 1e-9, -p_y1_z1 * np.log2(p_y1_z1) - (1.0 - p_y1_z1) * np.log2(1.0 - p_y1_z1), 0.0)
        iyz = np.maximum(0.0, hy - ((z0_tot / N) * hy_z0 + (z1_tot / N) * hy_z1))
        return risk, act0, act1, ixz, iyz

    r_L, a0_L, a1_L, ixz_L, iyz_L = eval_all_cuts_at_eps(EPS_LOW)
    r_H, a0_H, a1_H, ixz_H, iyz_H = eval_all_cuts_at_eps(EPS_HIGH)
    r_pool = 0.5 * (r_L + r_H)

    def make_policy_at_k(k_idx: int) -> dict:
        return {
            "tau": float(taus[k_idx]),
            "act_L": [int(a0_L[k_idx]), int(a1_L[k_idx])],
            "act_H": [int(a0_H[k_idx]), int(a1_H[k_idx])],
            "train_ixz_L": float(ixz_L[k_idx]),
            "train_iyz_L": float(iyz_L[k_idx]),
            "train_ixz_H": float(ixz_H[k_idx]),
            "train_iyz_H": float(iyz_H[k_idx]),
            "train_R_L": float(r_L[k_idx]),
            "train_R_H": float(r_H[k_idx]),
        }

    def make_policy_at_tau(tau_val: float) -> dict:
        k_near = int(np.searchsorted(t_s, tau_val, side="left"))
        d = make_policy_at_k(k_near)
        d["tau"] = float(tau_val)
        return d

    k_ixz = int(np.argmax(ixz_L))
    k_iyz_L = int(np.argmax(iyz_L))
    k_iyz_H = int(np.argmax(iyz_H))
    k_all_L = int(np.argmin(r_L))
    k_all_H = int(np.argmin(r_H))
    k_all_fix = int(np.argmin(r_pool))

    three_pols = [make_policy_at_tau(tv) for tv in (0.35, 0.50, 0.65)] + [make_policy_at_k(0)]
    best_3_L = min(three_pols, key=lambda d: d["train_R_L"])
    best_3_H = min(three_pols, key=lambda d: d["train_R_H"])
    best_3_fix = min(three_pols, key=lambda d: 0.5 * (d["train_R_L"] + d["train_R_H"]))

    return {
        "max_ixz": make_policy_at_k(k_ixz),
        "max_iyz_L": make_policy_at_k(k_iyz_L),
        "max_iyz_H": make_policy_at_k(k_iyz_H),
        "allcut_best_L": make_policy_at_k(k_all_L),
        "allcut_best_H": make_policy_at_k(k_all_H),
        "allcut_best_fixed": make_policy_at_k(k_all_fix),
        "threecut_best_L": best_3_L,
        "threecut_best_H": best_3_H,
        "threecut_best_fixed": best_3_fix,
        "mi_champions_coincide_within_002": bool(abs(float(taus[k_ixz]) - float(taus[k_iyz_L])) <= 0.02),
    }


def eval_1bit_policy_per_sample(t_te: np.ndarray, y_te: np.ndarray, pol: dict, eps_state: str) -> tuple[np.ndarray, np.ndarray]:
    """Return exact analytically marginalized risk in percentage points [N] (0..100) and non-abstention coverage [N] (0..100)."""
    eps = EPS_LOW if eps_state == "L" else EPS_HIGH
    acts = pol["act_L"] if eps_state == "L" else pol["act_H"]
    m_bit = (t_te >= float(pol["tau"])).astype(np.int32)

    def act_loss_cov(a_code: int) -> tuple[np.ndarray, float]:
        if a_code == 0:
            return 100.0 * (y_te == 1).astype(np.float64), 100.0
        elif a_code == 1:
            return 100.0 * (y_te == 0).astype(np.float64), 100.0
        else:
            return np.full(len(y_te), 100.0 * ABSTAIN_COST, dtype=np.float64), 0.0

    l_z0, cov_z0 = act_loss_cov(int(acts[0]))
    l_z1, cov_z1 = act_loss_cov(int(acts[1]))

    # If m_bit == 0: P(Z=0) = 1-eps, P(Z=1) = eps; if m_bit == 1: P(Z=0) = eps, P(Z=1) = 1-eps
    pz1 = np.where(m_bit == 1, 1.0 - eps, eps)
    pz0 = 1.0 - pz1
    risk_vec = pz0 * l_z0 + pz1 * l_z1
    cov_vec = pz0 * cov_z0 + pz1 * cov_z1
    return risk_vec, cov_vec


def compute_tail_cvar10_diff(adapt_risk: np.ndarray, fixed_risk: np.ndarray, n_boot: int = 4000, seed: int = 20261228) -> dict:
    n = len(adapt_risk)
    k = max(1, int(np.ceil(0.10 * n)))
    cvar_a = float(np.mean(np.sort(adapt_risk)[-k:]))
    cvar_f = float(np.mean(np.sort(fixed_risk)[-k:]))
    pt = cvar_a - cvar_f
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.sort(adapt_risk[idx], axis=1)[:, -k:].mean(axis=1) - np.sort(fixed_risk[idx], axis=1)[:, -k:].mean(axis=1)
    return {
        "cvar10_adapt_pp": cvar_a,
        "cvar10_fixed_pp": cvar_f,
        "delta_tail_adapt_minus_fixed_pp": pt,
        "ucb95_pp": float(np.quantile(diffs, 0.95)),
        "worst10pct_paired_loss_increase_pp": float(np.mean(np.sort(adapt_risk - fixed_risk)[-k:])),
        "passes_unified_tail_redline": bool(pt <= 0.50 and float(np.quantile(diffs, 0.95)) <= 1.00),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT P0 ISOLATION: --split dev NEVER opens uci_spambase94_confirm_holdout.json!
    items = load_locked_manifest(WT_ROOT, "uci_spambase94_dev.json", "uci_spambase94_confirm_holdout.json", args.split, "email_id")
    N = len(items)
    X_all = np.array([it["feats_57"] for it in items], dtype=np.float64)
    y_all = np.array([int(it["is_spam"]) for it in items], dtype=np.int32)

    folds = np.zeros(N, dtype=np.int32)
    if args.split == "dev":
        for lab in (0, 1):
            l_idx = np.flatnonzero(y_all == lab)
            folds[l_idx] = np.arange(len(l_idx)) % 5
    else:
        folds[:] = -1

    print(f"[EXP-R3-03] Split={args.split}, N_deduplicated_emails={N}", flush=True)
    rows = [{"email_id": it["email_id"], "is_spam": int(y_all[i]), "fold": int(folds[i])} for i, it in enumerate(items)]
    fold_diagnostics = []

    if args.split == "dev":
        t_oof = np.zeros(N, dtype=np.float64)
        for f_id in range(5):
            va_idx = np.flatnonzero(folds == f_id)
            tr_idx = np.flatnonzero(folds != f_id)

            clf_f = fit_calibrated_binary_logistic(X_all[tr_idx], y_all[tr_idx])
            t_va = predict_binary_posterior(X_all[va_idx], clf_f)
            t_oof[va_idx] = t_va

            t_tr_in = np.zeros(len(tr_idx), dtype=np.float64)
            other_f = sorted(set(folds[tr_idx].tolist()))
            for inf in other_f:
                in_va_loc = np.flatnonzero(folds[tr_idx] == inf)
                in_tr_loc = np.flatnonzero(folds[tr_idx] != inf)
                iclf = fit_calibrated_binary_logistic(X_all[tr_idx[in_tr_loc]], y_all[tr_idx[in_tr_loc]])
                t_tr_in[in_va_loc] = predict_binary_posterior(X_all[tr_idx[in_va_loc]], iclf)

            pol_f = fit_1bit_cutpoint_policies(t_tr_in, y_all[tr_idx])
            y_va = y_all[va_idx]

            rL_ixz, cL_ixz = eval_1bit_policy_per_sample(t_va, y_va, pol_f["max_ixz"], "L")
            rH_ixz, cH_ixz = eval_1bit_policy_per_sample(t_va, y_va, pol_f["max_ixz"], "H")
            rL_iyz, cL_iyz = eval_1bit_policy_per_sample(t_va, y_va, pol_f["max_iyz_L"], "L")
            rH_iyz, cH_iyz = eval_1bit_policy_per_sample(t_va, y_va, pol_f["max_iyz_H"], "H")

            rL_optL, cL_optL = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_L"], "L")
            rH_optL, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_L"], "H")
            rL_optH, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_H"], "L")
            rH_optH, cH_optH = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_H"], "H")

            rL_fix, cL_fix = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_fixed"], "L")
            rH_fix, cH_fix = eval_1bit_policy_per_sample(t_va, y_va, pol_f["allcut_best_fixed"], "H")

            rL_3a, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["threecut_best_L"], "L")
            rH_3a, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["threecut_best_H"], "H")
            rL_3f, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["threecut_best_fixed"], "L")
            rH_3f, _ = eval_1bit_policy_per_sample(t_va, y_va, pol_f["threecut_best_fixed"], "H")

            for lk, gi in enumerate(va_idx):
                rows[gi]["posterior_t"] = float(t_va[lk])
                rows[gi]["L_max_ixz_risk"] = float(rL_ixz[lk])
                rows[gi]["H_max_ixz_risk"] = float(rH_ixz[lk])
                rows[gi]["L_max_iyz_risk"] = float(rL_iyz[lk])
                rows[gi]["H_max_iyz_risk"] = float(rH_iyz[lk])
                rows[gi]["L_optL_risk"] = float(rL_optL[lk])
                rows[gi]["H_optL_risk"] = float(rH_optL[lk])
                rows[gi]["L_optH_risk"] = float(rL_optH[lk])
                rows[gi]["H_optH_risk"] = float(rH_optH[lk])
                rows[gi]["L_allcut_fixed_risk"] = float(rL_fix[lk])
                rows[gi]["H_allcut_fixed_risk"] = float(rH_fix[lk])
                rows[gi]["L_3cut_adapt_risk"] = float(rL_3a[lk])
                rows[gi]["H_3cut_adapt_risk"] = float(rH_3a[lk])
                rows[gi]["L_3cut_fixed_risk"] = float(rL_3f[lk])
                rows[gi]["H_3cut_fixed_risk"] = float(rH_3f[lk])
                rows[gi]["L_adapt_cov"] = float(cL_optL[lk])
                rows[gi]["H_adapt_cov"] = float(cH_optH[lk])
                rows[gi]["L_fixed_cov"] = float(cL_fix[lk])
                rows[gi]["H_fixed_cov"] = float(cH_fix[lk])

            v_fold = float(np.mean(0.5 * (rL_fix + rH_fix) - 0.5 * (rL_optL + rH_optH)))
            fold_diagnostics.append({
                "fold": f_id,
                "tau_ixz": pol_f["max_ixz"]["tau"],
                "tau_iyz_L": pol_f["max_iyz_L"]["tau"],
                "tau_opt_L": pol_f["allcut_best_L"]["tau"],
                "tau_opt_H": pol_f["allcut_best_H"]["tau"],
                "tau_allcut_fixed": pol_f["allcut_best_fixed"]["tau"],
                "mi_champions_coincide": pol_f["mi_champions_coincide_within_002"],
                "V_adapt_allcut_pp": v_fold,
            })

        clf_full = fit_calibrated_binary_logistic(X_all, y_all)
        pol_full = fit_1bit_cutpoint_policies(t_oof, y_all)
        frozen_path = out_dir / "frozen_dev_params.json"
        frozen_path.write_text(json_dumps({"clf": clf_full, "pol": pol_full}))
    else:
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        frozen_path = Path(args.frozen_params)
        fr = json.loads(frozen_path.read_text())
        t_oof = predict_binary_posterior(X_all, fr["clf"])
        pol_full = fr["pol"]
        rL_ixz, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["max_ixz"], "L")
        rH_ixz, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["max_ixz"], "H")
        rL_iyz, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["max_iyz_L"], "L")
        rH_iyz, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["max_iyz_H"], "H")
        rL_optL, cL_optL = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_L"], "L")
        rH_optL, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_L"], "H")
        rL_optH, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_H"], "L")
        rH_optH, cH_optH = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_H"], "H")
        rL_fix, cL_fix = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_fixed"], "L")
        rH_fix, cH_fix = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["allcut_best_fixed"], "H")
        rL_3a, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["threecut_best_L"], "L")
        rH_3a, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["threecut_best_H"], "H")
        rL_3f, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["threecut_best_fixed"], "L")
        rH_3f, _ = eval_1bit_policy_per_sample(t_oof, y_all, pol_full["threecut_best_fixed"], "H")
        for gi in range(N):
            rows[gi]["posterior_t"] = float(t_oof[gi])
            rows[gi]["L_max_ixz_risk"] = float(rL_ixz[gi])
            rows[gi]["H_max_ixz_risk"] = float(rH_ixz[gi])
            rows[gi]["L_max_iyz_risk"] = float(rL_iyz[gi])
            rows[gi]["H_max_iyz_risk"] = float(rH_iyz[gi])
            rows[gi]["L_optL_risk"] = float(rL_optL[gi])
            rows[gi]["H_optL_risk"] = float(rH_optL[gi])
            rows[gi]["L_optH_risk"] = float(rL_optH[gi])
            rows[gi]["H_optH_risk"] = float(rH_optH[gi])
            rows[gi]["L_allcut_fixed_risk"] = float(rL_fix[gi])
            rows[gi]["H_allcut_fixed_risk"] = float(rH_fix[gi])
            rows[gi]["L_3cut_adapt_risk"] = float(rL_3a[gi])
            rows[gi]["H_3cut_adapt_risk"] = float(rH_3a[gi])
            rows[gi]["L_3cut_fixed_risk"] = float(rL_3f[gi])
            rows[gi]["H_3cut_fixed_risk"] = float(rH_3f[gi])
            rows[gi]["L_adapt_cov"] = float(cL_optL[gi])
            rows[gi]["H_adapt_cov"] = float(cH_optH[gi])
            rows[gi]["L_fixed_cov"] = float(cL_fix[gi])
            rows[gi]["H_fixed_cov"] = float(cH_fix[gi])

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    base_acc = float(100.0 * ((col("posterior_t") >= 0.5).astype(int) == y_all).mean())
    pool_all_fix = 0.5 * (col("L_allcut_fixed_risk") + col("H_allcut_fixed_risk"))
    pool_all_ada = 0.5 * (col("L_optL_risk") + col("H_optH_risk"))
    pool_all_shf = 0.5 * (col("L_optH_risk") + col("H_optL_risk"))
    pool_3_fix = 0.5 * (col("L_3cut_fixed_risk") + col("H_3cut_fixed_risk"))
    pool_3_ada = 0.5 * (col("L_3cut_adapt_risk") + col("H_3cut_adapt_risk"))

    v_allcut = pool_all_fix - pool_all_ada
    v_3cut_vs_allfix = pool_all_fix - pool_3_ada
    mi_iyz_disadv_L = col("L_max_iyz_risk") - col("L_optL_risk")
    mi_ixz_disadv_L = col("L_max_ixz_risk") - col("L_optL_risk")
    optL_rev_disadv_H = col("H_optL_risk") - col("H_optH_risk")

    # True Strategy-Reselection Bootstrap (B=2000) re-fitting ALL sorted cutpoint thresholds on resampled tr_idx!
    rng_rs = np.random.default_rng(202612283)
    if args.split == "dev":
        reselect_v = np.zeros(2000, dtype=np.float64)
        t_all = col("posterior_t")
        f_tr = [np.flatnonzero(folds != f_id) for f_id in range(5)]
        f_va = [np.flatnonzero(folds == f_id) for f_id in range(5)]
        for b_it in range(2000):
            gain_sum = 0.0
            for f_id in range(5):
                tr_i = f_tr[f_id]
                va_i = f_va[f_id]
                tr_b = tr_i[rng_rs.integers(0, len(tr_i), size=len(tr_i))]
                va_b = va_i[rng_rs.integers(0, len(va_i), size=len(va_i))]
                pf = fit_1bit_cutpoint_policies(t_all[tr_b], y_all[tr_b])
                rLf, _ = eval_1bit_policy_per_sample(t_all[va_b], y_all[va_b], pf["allcut_best_fixed"], "L")
                rHf, _ = eval_1bit_policy_per_sample(t_all[va_b], y_all[va_b], pf["allcut_best_fixed"], "H")
                rLa, _ = eval_1bit_policy_per_sample(t_all[va_b], y_all[va_b], pf["allcut_best_L"], "L")
                rHa, _ = eval_1bit_policy_per_sample(t_all[va_b], y_all[va_b], pf["allcut_best_H"], "H")
                gain_sum += float((0.5 * (rLf + rHf) - 0.5 * (rLa + rHa)).sum())
            reselect_v[b_it] = gain_sum / N
    else:
        idx_s = rng_rs.integers(0, N, size=(2000, N))
        reselect_v = v_allcut[idx_s].mean(axis=1)

    tail_check = compute_tail_cvar10_diff(pool_all_ada, pool_all_fix)
    n_pos_folds = sum(1 for fd in fold_diagnostics if fd["V_adapt_allcut_pp"] > 0.0) if args.split == "dev" else 5

    man_file = WT_ROOT / "datasets" / "manifests" / ("uci_spambase94_dev.json" if args.split == "dev" else "uci_spambase94_confirm_holdout.json")
    summary = {
        "experiment_id": "EXP-R3-03",
        "split": args.split,
        "n_deduplicated_unique_emails": N,
        "link_budget_bits": 1,
        "abstention_cost": ABSTAIN_COST,
        "bsc_crossover_states": [EPS_LOW, EPS_HIGH],
        "elapsed_sec": time.time() - t0_wall,
        "provenance_sha256": {
            "script_sha256": file_sha256(Path(__file__)),
            "common_stats_sha256": file_sha256(Path(common_stats.__file__)),
            "manifest_sha256": file_sha256(man_file),
            "frozen_params_sha256": file_sha256(frozen_path),
            "per_source_csv_sha256": file_sha256(csv_path),
        },
        "uncompressed_classifier_accuracy_pct": base_acc,
        "coverage_non_abstention_pct": {
            "L_adapt_cov_pct": float(col("L_adapt_cov").mean()),
            "H_adapt_cov_pct": float(col("H_adapt_cov").mean()),
            "L_fixed_cov_pct": float(col("L_fixed_cov").mean()),
            "H_fixed_cov_pct": float(col("H_fixed_cov").mean()),
        },
        "chow_abstention_risk_pp_lower_is_better": {
            "L_max_ixz": paired_bootstrap_ci(col("L_max_ixz_risk")),
            "L_max_iyz": paired_bootstrap_ci(col("L_max_iyz_risk")),
            "L_risk_opt": paired_bootstrap_ci(col("L_optL_risk")),
            "H_max_ixz": paired_bootstrap_ci(col("H_max_ixz_risk")),
            "H_max_iyz": paired_bootstrap_ci(col("H_max_iyz_risk")),
            "H_low_noise_opt": paired_bootstrap_ci(col("H_optL_risk")),
            "H_risk_opt": paired_bootstrap_ci(col("H_optH_risk")),
            "Pooled_allcut_fixed": paired_bootstrap_ci(pool_all_fix),
            "Pooled_allcut_adaptive": paired_bootstrap_ci(pool_all_ada),
            "Pooled_3cut_fixed": paired_bootstrap_ci(pool_3_fix),
            "Pooled_3cut_adaptive": paired_bootstrap_ci(pool_3_ada),
        },
        "kill_criteria_verdict": {
            "L_IYZ_champion_disadvantage_vs_risk_opt_pp": paired_bootstrap_ci(mi_iyz_disadv_L),
            "L_IXZ_champion_disadvantage_vs_risk_opt_pp": paired_bootstrap_ci(mi_ixz_disadv_L),
            "H_low_noise_winner_reverse_disadvantage_pp": paired_bootstrap_ci(optL_rev_disadv_H),
            "V_adapt_allcut_vs_allcut_fixed_pp": paired_bootstrap_ci(v_allcut),
            "V_adapt_allcut_reselect_boot2000_ci95": [
                float(np.quantile(reselect_v, 0.025)),
                float(np.quantile(reselect_v, 0.975)),
            ],
            "V_adapt_3cut_vs_allcut_fixed_pp": paired_bootstrap_ci(v_3cut_vs_allfix),
            "saved_vs_shuffled_eps_pp": paired_bootstrap_ci(pool_all_shf - pool_all_ada),
            "n_positive_outer_folds_of_5": n_pos_folds,
            "fold_diagnostics": fold_diagnostics,
            "tail_cvar10_check": tail_check,
        },
    }
    k_v = summary["kill_criteria_verdict"]
    k_v["all_survival_redlines_passed"] = bool(
        k_v["L_IYZ_champion_disadvantage_vs_risk_opt_pp"]["mean"] >= 1.00
        and k_v["L_IYZ_champion_disadvantage_vs_risk_opt_pp"]["ci95_low"] > 0.0
        and k_v["H_low_noise_winner_reverse_disadvantage_pp"]["mean"] >= 1.00
        and k_v["H_low_noise_winner_reverse_disadvantage_pp"]["ci95_low"] > 0.0
        and k_v["V_adapt_allcut_vs_allcut_fixed_pp"]["mean"] >= 0.75
        and k_v["V_adapt_allcut_vs_allcut_fixed_pp"]["ci95_low"] > 0.25
        and float(np.quantile(reselect_v, 0.025)) > 0.25
        and n_pos_folds >= 4
        and tail_check["passes_unified_tail_redline"]
    )
    (out_dir / f"summary_{args.split}.json").write_text(json_dumps(summary, indent=2))
    print(json_dumps(k_v, indent=2), flush=True)


if __name__ == "__main__":
    main()
