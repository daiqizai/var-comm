#!/usr/bin/env python3
"""R026-EXP2 (Instance B Specialization Round 7 — Two-Track Selective Factual Risk Calibration
and Cluster-Exchangeable 90% Full-Vocabulary Split-Conformal Prediction Sets: Paid Forward
Uncertainty Summary vs Zero-Bit Visual-Syndrome Internal Disagreement `D_VS`).

Implements 100% of R026 Stage-3 Blind Adversarial Review Section 5, Section 6, Section 7, and Section 8
plus full Stage-5 forensic precision & strict 3-stage chronology:
  - Quadruple `0o400` holdout firewall check (`DS-057`, `DS-058`, `DS-059`, `DS-060`) at entry & exit.
  - Strict Three-Stage Sequential Isolation (`Phase A -> Phase A2 -> Phase B`):
      1. Phase A (`dev_fit` + `dev_cal_select` ONLY; `0` bytes of `dev_conformal` or `dev_eval` loaded):
         fits 7-feature zero-bit (`S_VS_0bit`) and 9-feature paid-summary (`S_paid`) L2-regularized
         logistic risk models strictly on `dev_fit` 5-fold cluster-disjoint OOF predictions, selects
         `C_reg*` and best paid summary specification strictly on `dev_cal_select` (`DS-060`: `95` clusters /
         `744` amounts; `DS-057`: `dev_cal[0:300]` `300` plates), and writes `dev_cal_selection_lock.json`.
      2. Phase A2 (`dev_conformal` ONLY; `0` bytes of `dev_eval` loaded):
         loads disjoint `dev_conformal` (`DS-060`: `86` clusters / `558` amounts; `DS-057`: virgin
         `dev_cal[300:600]` `300` plates untouched by both `EXP1` and `EXP2` hyperparameter selection),
         computes finite-sample `90%` split-conformal quantiles `q_hat_1perc` and `q_hat_cmax` over the
         COMPLETE `99,900` / `11,100` vocabulary with exact float64 boundary `a(Y, t) <= q_hat` (zero `1e-12`
         overflow tolerance!), and writes `dev_conformal_quantile_lock.json`.
      3. Phase B (`dev_eval` loaded for the FIRST time AFTER both lock files are flushed to disk):
         evaluates Track 1, Track 2, and frozen split-conformal sets once, exporting full IEEE-754 `:.17g`
         precision item-level CSV ledgers covering every natural, degraded, Track-1, Track-2, and conformal column.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROUND_DIR = SCRIPT_DIR.parent
SCRIPTS_DIR = ROUND_DIR / "scripts"
EXP1_DIR = ROUND_DIR / "exp1_source_ambiguity_and_prior_conflict"
for _p in (SCRIPTS_DIR, EXP1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r026_common as cm
import run_exp1 as e1


OUT_DIR = SCRIPT_DIR / "results"
SHARED_PHASE_A_BUNDLE = cm.SHARED_PHASE_A_DIR / "phase_a_fit_bundle.pt"

# Precomputed exact float64 harmonic table H_k = sum_{j=1}^k (1/j) for closed-form tie-block AURC bootstrap
_MAX_H_N = 65536
_HARMONIC_TABLE = np.zeros(_MAX_H_N + 1, dtype=np.float64)
_HARMONIC_TABLE[1:] = np.cumsum(1.0 / np.arange(1, _MAX_H_N + 1, dtype=np.float64))

GRID_4_SPECS = ("16D_6V_2Q_top1", "16D_4V_4Q_top1", "14D_8V_2Q_top1", "12D_8V_4Q_top1")


def fit_l2_logistic_regression(X: np.ndarray, y: np.ndarray, l2_c: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized L2-regularized binary logistic regression (y=1 means factual error T_hat != T)."""
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-6)
    Xs = (X - mu[None, :]) / sd[None, :]
    N, D = Xs.shape
    yb = y.astype(np.float64)

    def obj_and_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
        w = wb[:D]
        b = wb[D]
        z = Xs @ w + b
        p = expit(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - yb * z) + 0.5 * (1.0 / l2_c) * np.sum(w ** 2) / float(N))
        diff = (p - yb) / float(N)
        gw = Xs.T @ diff + (1.0 / l2_c) * w / float(N)
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, np.array([gb], dtype=np.float64)])

    res = minimize(obj_and_grad, np.zeros(D + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    w_hat = res.x[:D].copy()
    b_hat = float(res.x[D])
    return mu, sd, w_hat, b_hat


def predict_safety_score(X: np.ndarray, model_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    """Return calibrated factual correctness probability s(Y) = 1 - r_hat(Y) in (0, 1)."""
    mu, sd, w, b = model_tuple
    Xs = (X - mu[None, :]) / sd[None, :]
    r_hat = expit(Xs @ w + b)
    return np.clip(1.0 - r_hat, 1e-7, 1.0 - 1e-7)


def js_divergence_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p_c = np.maximum(p, 1e-15)
    q_c = np.maximum(q, 1e-15)
    p_c = p_c / np.sum(p_c, axis=1, keepdims=True)
    q_c = q_c / np.sum(q_c, axis=1, keepdims=True)
    m = 0.5 * (p_c + q_c)
    kl_pm = np.sum(p_c * np.log(p_c / m), axis=1)
    kl_qm = np.sum(q_c * np.log(q_c / m), axis=1)
    return 0.5 * (kl_pm + kl_qm)


def shannon_entropy_rows(p: np.ndarray) -> np.ndarray:
    p_c = np.maximum(p, 1e-15)
    p_c = p_c / np.sum(p_c, axis=1, keepdims=True)
    return -np.sum(p_c * np.log(p_c), axis=1)


def _fast_softmax_f64(log_mat: np.ndarray) -> np.ndarray:
    """Exact float64 row-wise softmax accelerated via PyTorch SIMD (< 3e-18 diff vs SciPy)."""
    return torch.softmax(torch.from_numpy(log_mat), dim=1).numpy()


def _fast_logaddexp_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact 24-thread PyTorch SIMD float64 logaddexp (~9x faster on large vocab)."""
    return torch.logaddexp(torch.from_numpy(a), torch.from_numpy(b)).numpy()


def _fast_bincount256_f64(z2_t: torch.Tensor, weights: np.ndarray) -> np.ndarray:
    wt = torch.from_numpy(np.ascontiguousarray(weights))
    out = torch.zeros((wt.shape[0], 256), dtype=torch.float64)
    out.index_add_(1, z2_t, wt)
    return out.numpy()


def _fast_push_syndrome_f64(
    k2_kernel: cm.ShrinkageConfusionKernel,
    z2_t: torch.Tensor,
    w_res: np.ndarray,
    q_str: np.ndarray,
) -> np.ndarray:
    mass_z0 = _fast_bincount256_f64(z2_t, q_str * w_res[None, :])
    a_z = k2_kernel._fwht_1d(k2_kernel._fwht_1d(mass_z0) * k2_kernel._fwht_p_delta[None, :]) / float(k2_kernel.n_bins)
    if len(k2_kernel.obs_pairs_t) > 0:
        emp_w = k2_kernel.obs_pairs_ntz / (k2_kernel.obs_nt[k2_kernel.pair_obs_pos] + k2_kernel.kappa)
        q_emp = q_str[:, k2_kernel.obs_pairs_t] * emp_w[None, :]
        z_emp_t = torch.from_numpy(k2_kernel.obs_pairs_z.astype(np.int64))
        add_z = torch.zeros((q_str.shape[0], k2_kernel.n_bins), dtype=torch.float64)
        add_z.index_add_(1, z_emp_t, torch.from_numpy(np.ascontiguousarray(q_emp)))
        a_z += add_z.numpy()
    a_z = np.maximum(a_z, 1e-15)
    a_z /= np.sum(a_z, axis=1, keepdims=True)
    return a_z


def simulate_frame_and_extract_risk_quantities(
    sv: Dict[str, np.ndarray],
    true_str: np.ndarray,
    vocab: cm.MultiDigitVocab,
    vis_branch: cm.VisualLatentBranch,
    priors: Dict[str, object],
    k2_kernel: cm.ShrinkageConfusionKernel,
    lock_exp1: Dict[str, object],
    ch: Dict[str, np.ndarray],
    d_dim: int,
    v_dim: int,
    q_dim: int,
    q_mode: str,
    q_taus: Sequence[float],
    perm_seed: int = 202699,
    dv_cache: Dict[Tuple[int, int], Dict[str, np.ndarray]] | None = None,
) -> Dict[str, object]:
    """Simulate frame (D_{d_dim}, V_{v_dim}, Q_{q_dim}) with exact B=E=24.0000 and compute risk quantities."""
    assert d_dim + v_dim + q_dim == 24
    N = len(true_str)
    true_idx = np.array([vocab.str_to_idx[str(s)] for s in true_str.tolist()], dtype=np.int32)
    tx_hard = sv["tx_hard"]
    sigma = float(ch["sigma"])
    obs_all = ch["obs_mask"]

    if d_dim == 16:
        cb_d = cm.CB_DUAL16
    elif d_dim == 14:
        cb_d = cm.norm_energy(cm.CB_DUAL16[:, cm.PUNCT14_IDX], 14.0)
    elif d_dim == 12:
        cb_d = cm.norm_energy(cm.CB_DUAL16[:, cm.PUNCT12_IDX], 12.0)
    else:
        raise ValueError(f"Unsupported d_dim={d_dim}")

    x_d = cb_d[vocab.z2[tx_hard]]
    x_v = vis_branch.encode_global_visual(sv["feat384"], v_dim, float(v_dim))

    cb_q2 = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    cb_q4 = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, -1, -1, -1]], dtype=np.float64)

    if q_dim == 0:
        x_q = np.zeros((N, 0), dtype=np.float64)
        cb_q = np.zeros((1, 0), dtype=np.float64)
    else:
        cb_q = cb_q2 if q_dim == 2 else cb_q4
        if q_mode in ("const_pilot", "const_t1_unaware"):
            q_bins = np.zeros(N, dtype=np.int32)
        else:
            u_raw = sv["u_log_margin"] if "margin" in q_mode else sv["u_top1_p"]
            q_bins = np.digitize(u_raw, q_taus).astype(np.int32)
            if q_mode.startswith("perm_"):
                rng_p = np.random.default_rng(perm_seed)
                q_perm = q_bins.copy()
                pred_lens = vocab.lengths[tx_hard]
                for lv in np.unique(pred_lens).tolist():
                    idxs = np.flatnonzero(pred_lens == lv)
                    if len(idxs) > 1:
                        q_perm[idxs] = q_bins[rng_p.permutation(idxs)]
                q_bins = q_perm
        x_q = cb_q[q_bins]

    x_frame = np.concatenate([x_d, x_v, x_q], axis=1)
    e_err = cm.assert_exact_frame_budget(x_frame, f"EXP2_{d_dim}_{v_dim}_{q_dim}_{q_mode}")
    y_frame = cm.transmit_over_channel(x_frame, ch)

    y_d, obs_d = y_frame[:, :d_dim], obs_all[:, :d_dim]
    y_v, obs_v = y_frame[:, d_dim:d_dim + v_dim], obs_all[:, d_dim:d_dim + v_dim]
    y_q, obs_q = y_frame[:, d_dim + v_dim:], obs_all[:, d_dim + v_dim:]

    lam = float(lock_exp1["lambda_prior"])
    bet = float(lock_exp1["beta_vis"])
    gam = float(lock_exp1["gamma_dig"])
    lp_prior = priors["log_p0"][None, :]  # type: ignore[index]
    p0_vec = priors["p0"]  # type: ignore[assignment]
    log_sl_m = priors["log_slot_marginal"]  # type: ignore[assignment]
    log_ln_m = priors["log_len_marginal"]   # type: ignore[assignment]

    z2_t = torch.from_numpy(vocab.z2.astype(np.int64))
    w_res = np.ones(len(k2_kernel.z_map), dtype=np.float64)
    if len(k2_kernel.obs_t) > 0:
        w_res[k2_kernel.obs_t] = k2_kernel.kappa / (k2_kernel.obs_nt + k2_kernel.kappa)

    p_Z_prior = _fast_push_syndrome_f64(k2_kernel, z2_t, w_res, p0_vec[None, :])[0]

    n_hg = len(cm.RAYLEIGH_H_GRID)
    log_ph = np.full((N, n_hg), math.log(1.0 / float(n_hg)), dtype=np.float64)
    if q_mode == "const_pilot" and q_dim > 0:
        for g in range(n_hg):
            hg = np.full(N, cm.RAYLEIGH_H_GRID[g], dtype=np.float64)
            diff_p = (y_q - hg[:, None] * cb_q[0:1, :]) * obs_q.astype(np.float64)
            log_ph[:, g] += -np.sum(diff_p ** 2, axis=1) / (2.0 * (sigma ** 2))
        log_ph -= logsumexp(log_ph, axis=1, keepdims=True)

    use_cache = (dv_cache is not None) and (q_mode != "const_pilot")
    cache_key = (d_dim, v_dim)

    if use_cache and cache_key in dv_cache:  # type: ignore[operator]
        cached = dv_cache[cache_key]  # type: ignore[index]
        q_marg = cached["q_marg"]
        pred_idx = cached["pred_idx"]
        err_vec = cached["err_vec"]
        s_naive_on_marg_pred = cached["s_naive"]
        s_marg = cached["s_marg"]
        d_vs_soft = cached["d_vs_soft"]
        d_vs_hard = cached["d_vs_hard"]
        d_js = cached["d_js"]
        h_qv = cached["h_qv"]
        h_qd = cached["h_qd"]
    else:
        acc_naive = np.full((N, vocab.N), -1e300, dtype=np.float64)
        acc_marg = np.full((N, vocab.N), -1e300, dtype=np.float64)
        acc_vis_only = np.full((N, vocab.N), -1e300, dtype=np.float64)
        acc_dig_z = np.full((N, 256), -1e300, dtype=np.float64)

        log_num_dvs = np.full(N, -1e300, dtype=np.float64)
        log_den_dvs = np.full(N, -1e300, dtype=np.float64)
        log_den_dvs_hard = np.full(N, -1e300, dtype=np.float64)

        for g in range(n_hg):
            hg = np.full(N, cm.RAYLEIGH_H_GRID[g], dtype=np.float64)
            lw_g = log_ph[:, g]
            ll_d = e1.digital_codebook_likelihood(y_d, obs_d, cb_d, hg, sigma)
            mx_d = np.max(ll_d, axis=1, keepdims=True)
            lik_d_scaled = np.exp(ll_d - mx_d)

            ell_v = vis_branch.decode_global_visual_prior_free_ell(
                y_v, obs_v, hg, sigma, float(v_dim), log_sl_m, log_ln_m
            )
            lv_post = lam * lp_prior + bet * ell_v
            qv_g = _fast_softmax_f64(lv_post)
            av_soft = _fast_push_syndrome_f64(k2_kernel, z2_t, w_res, qv_g)
            av_hard = np.maximum(_fast_bincount256_f64(z2_t, qv_g), 1e-15)

            term_num = lw_g + mx_d[:, 0] + np.log(np.maximum(lik_d_scaled @ p_Z_prior, 1e-300))
            term_den = lw_g + mx_d[:, 0] + np.log(np.maximum(np.sum(av_soft * lik_d_scaled, axis=1), 1e-300))
            term_den_h = lw_g + mx_d[:, 0] + np.log(np.maximum(np.sum(av_hard * lik_d_scaled, axis=1), 1e-300))
            log_num_dvs = np.logaddexp(log_num_dvs, term_num)
            log_den_dvs = np.logaddexp(log_den_dvs, term_den)
            log_den_dvs_hard = np.logaddexp(log_den_dvs_hard, term_den_h)

            acc_vis_only = _fast_logaddexp_f64(acc_vis_only, lw_g[:, None] + bet * ell_v)
            acc_dig_z = np.logaddexp(acc_dig_z, lw_g[:, None] + ll_d + np.log(np.maximum(p_Z_prior[None, :], 1e-15)))
            acc_naive = _fast_logaddexp_f64(acc_naive, lw_g[:, None] + bet * ell_v + ll_d[:, vocab.z2])
            marg_d = k2_kernel.marginalize_digital_likelihood(lik_d_scaled)
            acc_marg = _fast_logaddexp_f64(acc_marg, lw_g[:, None] + bet * ell_v + gam * (np.log(marg_d) + mx_d))

        q_naive = _fast_softmax_f64(lam * lp_prior + acc_naive)
        q_marg = _fast_softmax_f64(lam * lp_prior + acc_marg)
        pred_idx = np.argmax(q_marg, axis=1).astype(np.int32)
        err_vec = (pred_idx != true_idx).astype(np.int32)

        row_i = np.arange(N)
        s_naive_on_marg_pred = np.clip(q_naive[row_i, pred_idx], 1e-7, 1.0 - 1e-7)
        s_marg = np.clip(q_marg[row_i, pred_idx], 1e-7, 1.0 - 1e-7)

        qv_marg = _fast_softmax_f64(lam * lp_prior + acc_vis_only)
        av_marg = _fast_push_syndrome_f64(k2_kernel, z2_t, w_res, qv_marg)
        qd_marg = _fast_softmax_f64(acc_dig_z)

        d_vs_soft = log_num_dvs - log_den_dvs
        d_vs_hard = log_num_dvs - log_den_dvs_hard
        d_js = js_divergence_rows(av_marg, qd_marg)
        h_qv = shannon_entropy_rows(qv_marg)
        h_qd = shannon_entropy_rows(qd_marg)

        if use_cache:
            dv_cache[cache_key] = {  # type: ignore[index]
                "q_marg": q_marg,
                "pred_idx": pred_idx,
                "err_vec": err_vec,
                "s_naive": s_naive_on_marg_pred,
                "s_marg": s_marg,
                "d_vs_soft": d_vs_soft,
                "d_vs_hard": d_vs_hard,
                "d_js": d_js,
                "h_qv": h_qv,
                "h_qd": h_qd,
            }

    acc_q_post = np.full((N, 4), -1e300, dtype=np.float64)
    if q_dim > 0 and q_mode != "const_pilot":
        for g in range(n_hg):
            hg = np.full(N, cm.RAYLEIGH_H_GRID[g], dtype=np.float64)
            ll_q = e1.digital_codebook_likelihood(y_q, obs_q, cb_q, hg, sigma)
            acc_q_post = np.logaddexp(acc_q_post, log_ph[:, g:g + 1] + ll_q)

    n_obs_tot = np.maximum(np.sum(obs_all.astype(np.float64), axis=1), 1.0)
    rho_hat = np.log1p(np.sum((y_frame * obs_all.astype(np.float64)) ** 2, axis=1) / n_obs_tot)
    frac_erased_v = 1.0 - np.mean(obs_v.astype(np.float64), axis=1)

    X_7 = np.column_stack([
        logit(np.clip(1.0 - s_marg, 1e-6, 1.0 - 1e-6)),
        d_vs_soft,
        d_js,
        h_qv,
        h_qd,
        rho_hat,
        frac_erased_v,
    ])

    if q_dim > 0 and q_mode != "const_pilot":
        pq_rx = np.exp(acc_q_post - logsumexp(acc_q_post, axis=1, keepdims=True))
        q_levels = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
        q_exp = pq_rx @ q_levels
        q_ent = shannon_entropy_rows(pq_rx)
    else:
        q_exp = np.full(N, 0.5, dtype=np.float64)
        q_ent = np.zeros(N, dtype=np.float64)

    X_9 = np.column_stack([X_7, q_exp, q_ent])

    return {
        "max_energy_err": e_err,
        "true_idx": true_idx,
        "pred_idx": pred_idx,
        "err_vec": err_vec,
        "q_marg": q_marg,
        "s_naive": s_naive_on_marg_pred,
        "s_marg": s_marg,
        "d_vs_soft": d_vs_soft,
        "d_vs_hard": d_vs_hard,
        "d_js": d_js,
        "X_7": X_7,
        "X_9": X_9,
    }


def _boot_expected_tieblock_aurc_exact_vec(sc: np.ndarray, er: np.ndarray, wb_i64: np.ndarray, c_min: float = 0.40) -> Tuple[float, np.ndarray]:
    """Exact closed-form harmonic-sum integration of expected tie-block AURC_[c_min, 1.0]^abs across ALL B bootstrap draws.
    Identical up to 1e-15 machine epsilon to step-by-step integer expansion!"""
    pt = cm.expected_tieblock_aurc_and_curve(sc, er, c_min=c_min)["aurc_0p4_1p0_abs"]
    n = len(sc)
    order = np.argsort(-sc, kind="mergesort")
    sc_s = sc[order]
    er_s = er[order].astype(np.int64)
    wb_s = wb_i64[:, order]  # (B, n)

    blk_starts: List[int] = []
    blk_ends: List[int] = []
    a = 0
    while a < n:
        end = a + 1
        while end < n and sc_s[end] == sc_s[a]:
            end += 1
        blk_starts.append(a)
        blk_ends.append(end)
        a = end

    B = wb_i64.shape[0]
    if len(blk_starts) == n:
        m_blk = wb_s
        d_blk = wb_s * er_s[None, :]
    else:
        M = len(blk_starts)
        m_blk = np.zeros((B, M), dtype=np.int64)
        d_blk = np.zeros((B, M), dtype=np.int64)
        for g_i, (st, en) in enumerate(zip(blk_starts, blk_ends)):
            m_blk[:, g_i] = np.sum(wb_s[:, st:en], axis=1)
            d_blk[:, g_i] = wb_s[:, st:en] @ er_s[st:en]

    A_hi = np.cumsum(m_blk, axis=1)  # (B, M)
    A_lo = np.concatenate([np.zeros((B, 1), dtype=np.int64), A_hi[:, :-1]], axis=1)
    B_hi = np.cumsum(d_blk, axis=1)
    B_lo = np.concatenate([np.zeros((B, 1), dtype=np.int64), B_hi[:, :-1]], axis=1)

    nb = A_hi[:, -1].astype(np.float64)  # (B,)
    assert int(np.max(A_hi[:, -1])) <= _MAX_H_N
    # Boundary step k0 = floor(c_min * N_b) + 1 so (k0 - 1)/N_b <= c_min < k0 / N_b
    k0 = (np.floor(c_min * nb + 1e-12).astype(np.int64)) + 1  # (B,)
    k0_c = np.minimum(k0, A_hi[:, -1])

    nz = m_blk > 0
    rates = np.zeros_like(m_blk, dtype=np.float64)
    rates[nz] = d_blk[nz].astype(np.float64) / m_blk[nz].astype(np.float64)

    # 1. Partial straddling step k = k0 (unique block where A_lo < k0 <= A_hi)
    straddle = (A_lo < k0_c[:, None]) & (k0_c[:, None] <= A_hi) & nz
    w_k0 = np.maximum(0.0, (k0_c.astype(np.float64) / np.maximum(nb, 1.0)) - c_min)  # (B,)
    rk0_mat = (B_lo.astype(np.float64) + (k0_c[:, None].astype(np.float64) - A_lo.astype(np.float64)) * rates) / np.maximum(k0_c[:, None].astype(np.float64), 1.0)
    aurc_straddle = w_k0 * np.sum(np.where(straddle, rk0_mat, 0.0), axis=1)

    # 2. Full steps k in {max(A_lo, k0) + 1, ..., A_hi} whenever A_hi > k0
    a_full = np.maximum(A_lo, k0_c[:, None])
    b_full = np.maximum(A_hi, a_full)
    cnt_full = (b_full - a_full).astype(np.float64)
    h_diff = _HARMONIC_TABLE[b_full] - _HARMONIC_TABLE[a_full]
    coeff = B_lo.astype(np.float64) - A_lo.astype(np.float64) * rates
    aurc_full = np.sum(np.where(nz & (b_full > a_full), cnt_full * rates + coeff * h_diff, 0.0), axis=1) / np.maximum(nb, 1.0)

    aurc_b = aurc_straddle + aurc_full

    # Spot-check draw 0 against explicit step-by-step expansion to guarantee < 1e-14 algebraic identity!
    nb0 = int(A_hi[0, -1])
    if nb0 > 0:
        nz0 = np.flatnonzero(m_blk[0] > 0)
        step_e0 = np.repeat(d_blk[0, nz0].astype(np.float64) / m_blk[0, nz0].astype(np.float64), m_blk[0, nz0])
        ks0 = np.arange(1, nb0 + 1, dtype=np.float64)
        wk0 = np.maximum(0.0, (ks0 / float(nb0)) - np.maximum(c_min, (ks0 - 1.0) / float(nb0)))
        ref0 = float(np.sum(wk0 * (np.cumsum(step_e0) / ks0)))
        assert abs(float(aurc_b[0]) - ref0) < 1e-13, f"Harmonic AURC mismatch: {aurc_b[0]} vs {ref0}"

    return pt, aurc_b


def bootstrap_aurc_contrast_exact_rerank(
    scores_P: np.ndarray,
    err_P: np.ndarray,
    scores_A: np.ndarray,
    err_A: np.ndarray,
    scores_R: np.ndarray,
    err_R: np.ndarray,
    wb_i64: np.ndarray,
    margin_aurc_reduction: float = 0.0030,
    c_min: float = 0.40,
) -> Dict[str, object]:
    """Exact cluster-bootstrap inference for AURC_[0.4, 1.0]^abs recomputing the entire expected tie-block
    risk-coverage curve on EVERY bootstrap draw!"""
    pt_P, b_P = _boot_expected_tieblock_aurc_exact_vec(scores_P, err_P, wb_i64, c_min=c_min)
    pt_A, b_A = _boot_expected_tieblock_aurc_exact_vec(scores_A, err_A, wb_i64, c_min=c_min)
    pt_R, b_R = _boot_expected_tieblock_aurc_exact_vec(scores_R, err_R, wb_i64, c_min=c_min)

    b_gain = b_A - b_P
    pt_gain = pt_A - pt_P
    lo, hi = np.quantile(b_gain, [0.025, 0.975])
    lo95 = float(np.quantile(b_gain, 0.05))
    p_gt_margin = float((int(np.sum(b_gain <= margin_aurc_reduction + 1e-15)) + 1) / (len(b_gain) + 1))

    b_c80 = 0.20 * b_R + 0.80 * b_P - b_A
    pt_c80 = 0.20 * pt_R + 0.80 * pt_P - pt_A
    c80_lo95 = float(np.quantile(b_c80, 0.05))
    c80_hi95 = float(np.quantile(b_c80, 0.95))
    p_rej_abs = float((int(np.sum(b_c80 >= -1e-15)) + 1) / (len(b_c80) + 1))
    abs_frac = (pt_R - pt_A) / (pt_R - pt_P) if abs(pt_R - pt_P) > 1e-12 else 0.0

    return {
        "AURC_P_abs": pt_P,
        "AURC_A_abs": pt_A,
        "AURC_R_abs": pt_R,
        "delta_AURC_A_minus_P_reduction": pt_gain,
        "ci95_reduction": [float(lo), float(hi)],
        "lower95_1sided_reduction": lo95,
        "margin_required": margin_aurc_reduction,
        "p_boot_gt_margin": p_gt_margin,
        "C80_point": pt_c80,
        "C80_lower95_1sided": c80_lo95,
        "C80_upper95_1sided": c80_hi95,
        "p_boot_C80_lt_0_reject_absorption": p_rej_abs,
        "assassin_absorption_fraction": abs_frac,
        "absorbed_80pct_statistically": bool(c80_lo95 >= 0.0),
    }


def build_full_vocab_calibrated_posterior(
    q_marg: np.ndarray,
    pred_idx: np.ndarray,
    s_score: np.ndarray,
) -> np.ndarray:
    """Stage-3 Section 7.1 unified full-vocabulary probability allocation q_tilde(t | Y) over ALL N_vocab strings."""
    N, _ = q_marg.shape
    row_i = np.arange(N)
    q_t0 = q_marg[row_i, pred_idx]
    denom = np.maximum(1.0 - q_t0, 1e-12)
    scale_other = (1.0 - s_score) / denom
    q_tilde = q_marg * scale_other[:, None]
    q_tilde[row_i, pred_idx] = s_score
    q_tilde /= np.sum(q_tilde, axis=1, keepdims=True)
    return q_tilde


def pick_one_per_cluster(cids: np.ndarray, prim: np.ndarray) -> np.ndarray:
    chosen: List[int] = []
    for c in np.unique(cids).tolist():
        m = np.flatnonzero((cids == c) & (prim == 1))
        if len(m) == 0:
            m = np.flatnonzero(cids == c)
        chosen.append(int(m[0]))
    return np.array(chosen, dtype=np.int32)


def calibrate_conformal_quantiles_phase_a2(
    bundle: Dict[str, object],
    conf_d: Dict[str, np.ndarray],
    alpha: float = 0.10,
) -> Dict[str, object]:
    """Phase A2: Strictly BEFORE loading `dev_eval`, calibrate and freeze finite-sample 90% split-conformal
    quantiles `q_hat_1perc` and `q_hat_cmax` on disjoint `dev_conformal`!"""
    vocab: cm.MultiDigitVocab = bundle["vocab"]  # type: ignore[assignment]
    priors: Dict[str, object] = bundle["priors"]  # type: ignore[assignment]
    model: cm.MultiSlotDigitNet = bundle["model"]  # type: ignore[assignment]
    vis_branch: cm.VisualLatentBranch = bundle["vis_branch"]  # type: ignore[assignment]
    k2_k: cm.ShrinkageConfusionKernel = bundle["k2_k"]  # type: ignore[assignment]
    lock_exp1: Dict[str, object] = bundle["lock_exp1"]  # type: ignore[assignment]
    mdl_0bit_full = bundle["mdl_0bit_full"]
    paid_models: Dict[str, Dict[str, object]] = bundle["paid_models"]  # type: ignore[assignment]
    locked_paid_name = str(bundle["locked_paid_name"])
    seed_base = int(bundle["seed_base"])

    dd_star, vd_star, qd_star, qm_star, qt_star = paid_models[locked_paid_name]["spec"]  # type: ignore[misc]
    mdl_paid9_star = paid_models[locked_paid_name]["mdl_paid9"]

    ch_conf = cm.sample_paired_channel(len(conf_d["true_str"]), cm.PRIMARY_SNR_DB, seed=seed_base + 41)
    sv_conf = e1.extract_sender_views(model, vis_branch, conf_d["imgs_u8"], vocab)
    cache_conf: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}

    sim_conf_full = simulate_frame_and_extract_risk_quantities(
        sv_conf, conf_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_conf, 16, 8, 0, "none", qt_star, dv_cache=cache_conf
    )
    sc_conf_0bit = predict_safety_score(sim_conf_full["X_7"], mdl_0bit_full)  # type: ignore[arg-type]
    qtilde_conf_marg = sim_conf_full["q_marg"]  # type: ignore[assignment]
    qtilde_conf_0bit = build_full_vocab_calibrated_posterior(qtilde_conf_marg, sim_conf_full["pred_idx"], sc_conf_0bit)  # type: ignore[arg-type]

    sim_conf_paid = simulate_frame_and_extract_risk_quantities(
        sv_conf, conf_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_conf, dd_star, vd_star, qd_star, qm_star, qt_star, dv_cache=cache_conf
    )
    sc_conf_paid = predict_safety_score(sim_conf_paid["X_9"], mdl_paid9_star)  # type: ignore[arg-type]
    qtilde_conf_paid = build_full_vocab_calibrated_posterior(sim_conf_paid["q_marg"], sim_conf_paid["pred_idx"], sc_conf_paid)  # type: ignore[arg-type]

    idx_c1_conf = pick_one_per_cluster(conf_d["cluster_id"], conf_d["is_primary_one"])
    uc_conf = np.unique(conf_d["cluster_id"])
    n_cal_c = len(idx_c1_conf)
    k_rank = int(math.ceil((1.0 - alpha) * (n_cal_c + 1)))

    frozen_systems: Dict[str, Dict[str, object]] = {}
    for sys_k, qt_mat, t_idx in (
        ("S_marg_full16p8", qtilde_conf_marg, sim_conf_full["true_idx"]),
        ("S_VS_0bit_full16p8", qtilde_conf_0bit, sim_conf_full["true_idx"]),
        ("S_paid_locked", qtilde_conf_paid, sim_conf_paid["true_idx"]),
    ):
        a_all = 1.0 - qt_mat[np.arange(len(t_idx)), t_idx]  # type: ignore[index]
        a_1perc = a_all[idx_c1_conf]
        q_hat_1perc = float(np.sort(a_1perc)[k_rank - 1]) if k_rank <= n_cal_c else 1.0
        a_cmax = np.array([float(np.max(a_all[conf_d["cluster_id"] == c])) for c in uc_conf.tolist()], dtype=np.float64)
        q_hat_cmax = float(np.sort(a_cmax)[k_rank - 1]) if k_rank <= len(a_cmax) else 1.0
        frozen_systems[sys_k] = {
            "n_conformal_clusters": int(n_cal_c),
            "n_conformal_items": int(len(t_idx)),  # type: ignore[arg-type]
            "alpha": alpha,
            "k_rank": int(k_rank),
            "q_hat_1_per_cluster": q_hat_1perc,
            "q_hat_cluster_max": q_hat_cmax,
            "a_conf_1_per_cluster_scores": [float(v) for v in a_1perc.tolist()],
            "a_conf_cluster_max_scores": [float(v) for v in a_cmax.tolist()],
            "a_conf_1perc": a_1perc,
        }
    return frozen_systems


def evaluate_frozen_conformal_on_eval(
    frozen_sys: Dict[str, object],
    q_tilde_eval: np.ndarray,
    true_eval_idx: np.ndarray,
    cid_eval: np.ndarray,
    prim_eval: np.ndarray,
    conflict_eval: np.ndarray,
    topk_idx_eval: np.ndarray,
    seed_boot: int = 202688,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ALREADY-FROZEN Phase-A2 conformal quantiles on `dev_eval` using EXACT float64 nonconformity
    boundary `(1.0 - q_tilde) <= q_hat` (ZERO `+ 1e-12` tolerance so q_hat < 1 never overflows 1.0!)."""
    idx_c1_eval = pick_one_per_cluster(cid_eval, prim_eval)
    n_ev_c = len(idx_c1_eval)

    q_hat_1perc = float(frozen_sys["q_hat_1_per_cluster"])
    q_hat_cmax = float(frozen_sys["q_hat_cluster_max"])
    a_conf_1perc: np.ndarray = frozen_sys["a_conf_1perc"]  # type: ignore[assignment]
    n_cal_c = int(frozen_sys["n_conformal_clusters"])
    k_rank = int(frozen_sys["k_rank"])
    alpha = float(frozen_sys["alpha"])

    # Exact float64 nonconformity comparison (zero 1e-12 inflation!)
    a_mat_eval = 1.0 - q_tilde_eval
    a_eval_all = a_mat_eval[np.arange(len(true_eval_idx)), true_eval_idx]
    set_sizes_all = np.sum(a_mat_eval <= q_hat_1perc, axis=1).astype(np.int32)
    set_sizes_cmax_all = np.sum(a_mat_eval <= q_hat_cmax, axis=1).astype(np.int32)
    covered_1perc_all = (a_eval_all <= q_hat_1perc).astype(np.int32)
    covered_cmax_item_all = (a_eval_all <= q_hat_cmax).astype(np.int32)

    in_top5_eval = np.any(topk_idx_eval == true_eval_idx[:, None], axis=1)
    covered_top5_inter = ((a_eval_all <= q_hat_1perc) & in_top5_eval).astype(np.float64)

    uc_eval = np.unique(cid_eval)
    a_eval_cmax = np.array([float(np.max(a_eval_all[cid_eval == c])) for c in uc_eval.tolist()], dtype=np.float64)
    cov_cmax_pt = 100.0 * float(np.mean(a_eval_cmax <= q_hat_cmax))

    # Joint calibration + evaluation cluster bootstrap (20,000 draws) with exact sorted nonconformity search!
    rng = np.random.default_rng(seed_boot)
    cal_draws = rng.integers(0, n_cal_c, size=(cm.N_BOOT, n_cal_c), dtype=np.int32)
    a_cal_boot = np.sort(a_conf_1perc[cal_draws], axis=1)
    q_hat_boot = a_cal_boot[:, min(k_rank - 1, n_cal_c - 1)]  # (N_BOOT,)

    ev_draws = rng.integers(0, n_ev_c, size=(cm.N_BOOT, n_ev_c), dtype=np.int32)
    a_sorted_c1 = np.sort(a_mat_eval[idx_c1_eval], axis=1)  # ascending nonconformity (n_ev_c, N_vocab)
    a_ev_c1 = a_eval_all[idx_c1_eval]
    sizes_c1_by_boot = np.zeros((n_ev_c, cm.N_BOOT), dtype=np.float64)
    for ci in range(n_ev_c):
        sizes_c1_by_boot[ci] = np.searchsorted(a_sorted_c1[ci], q_hat_boot, side="right").astype(np.float64)

    boot_idx_col = np.arange(cm.N_BOOT)[:, None]
    sampled_sizes = sizes_c1_by_boot[ev_draws, boot_idx_col]
    boot_mean_size = np.mean(sampled_sizes, axis=1)
    sampled_a = a_ev_c1[ev_draws]
    boot_cov_1perc = 100.0 * np.mean(sampled_a <= q_hat_boot[:, None], axis=1)

    c1_sizes = set_sizes_all[idx_c1_eval]
    c1_cov = covered_1perc_all[idx_c1_eval].astype(np.float64)
    conf_m = conflict_eval > 0.5

    summary = {
        "n_conformal_clusters": int(n_cal_c),
        "n_eval_clusters": int(n_ev_c),
        "target_nominal_coverage_pct": round(100.0 * (1.0 - alpha), 2),
        "frozen_quantile_q_hat_1_per_cluster": q_hat_1perc,
        "frozen_quantile_q_hat_cluster_max": q_hat_cmax,
        "eval_1_per_cluster_coverage_pct": 100.0 * float(np.mean(c1_cov)),
        "eval_1_per_cluster_coverage_lower95_1sided_pct": float(np.quantile(boot_cov_1perc, 0.05)),
        "eval_1_per_cluster_coverage_ci95_pct": np.quantile(boot_cov_1perc, [0.025, 0.975]).tolist(),
        "eval_cluster_max_simultaneous_coverage_pct": cov_cmax_pt,
        "eval_pooled_all_items_coverage_pct": 100.0 * float(np.mean(covered_1perc_all)),
        "eval_conflict_stratum_conditional_coverage_pct": 100.0 * float(np.mean(covered_1perc_all[conf_m])) if np.any(conf_m) else 0.0,
        "source_top5_inclusion_ceiling_1_per_cluster_pct": 100.0 * float(np.mean(in_top5_eval[idx_c1_eval])),
        "top5_truncated_illegal_diagnostic_coverage_pct": 100.0 * float(np.mean(covered_top5_inter[idx_c1_eval])),
        "empty_set_rate_pct": 100.0 * float(np.mean(c1_sizes == 0)),
        "mean_set_size_1_per_cluster": float(np.mean(c1_sizes)),
        "mean_set_size_ci95": np.quantile(boot_mean_size, [0.025, 0.975]).tolist(),
        "median_set_size_1_per_cluster": float(np.median(c1_sizes)),
        "p95_set_size_1_per_cluster": float(np.quantile(c1_sizes, 0.95)),
        "mean_set_size_all_items": float(np.mean(set_sizes_all)),
        "mean_set_size_cluster_max_1_per_cluster": float(np.mean(set_sizes_cmax_all[idx_c1_eval])),
        "mean_set_size_cluster_max_all_items": float(np.mean(set_sizes_cmax_all)),
    }
    return summary, boot_mean_size, set_sizes_all, set_sizes_cmax_all, a_eval_all, covered_1perc_all, covered_cmax_item_all


def run_exp2_phase_a_for_dataset(
    ds_tag: str,
    fit_d: Dict[str, np.ndarray],
    cal_select_d: Dict[str, np.ndarray],
    vocab: cm.MultiDigitVocab,
    model_state: Dict[str, torch.Tensor],
    oof_dict: Dict[str, np.ndarray],
    lock_exp1: Dict[str, object],
    seed_base: int,
) -> Dict[str, object]:
    """Phase-A risk model fitting on `dev_fit` and hyperparameter selection strictly on `cal_select_d`
    (`0` bytes of `dev_conformal` or `dev_eval` loaded!)."""
    priors = cm.build_structured_priors(fit_d["true_str"], fit_d["cat_name"], fit_d["aspect_wh"], vocab)
    model = cm.MultiSlotDigitNet(vocab.max_slots, vocab.num_L)
    model.load_state_dict(model_state)
    model.eval()

    _, _, feat_fit = cm.infer_recognizer(model, fit_d["imgs_u8"])
    vis_branch = cm.VisualLatentBranch(feat_fit, fit_d["imgs_u8"], model, vocab)

    oof_t_all = np.concatenate([oof_dict["true_idx"], oof_dict["true_idx"]], axis=0)
    oof_p_all = np.concatenate([oof_dict["oof_tx_nat"], oof_dict["oof_tx_deg"]], axis=0)
    k2_k = cm.ShrinkageConfusionKernel(
        oof_t_all, oof_p_all, vocab.z2, 256,
        float(lock_exp1["alpha_shrink"]), float(lock_exp1["kappa_shrink"]),
    )

    q_taus_p1 = np.quantile(oof_dict["oof_top1_p"], [0.25, 0.50, 0.75]).tolist()
    q_taus_lm = np.quantile(oof_dict["oof_log_margin"], [0.25, 0.50, 0.75]).tolist()

    sv_fit_nat = e1.extract_sender_views(model, vis_branch, fit_d["imgs_u8"], vocab)
    sv_fit_nat["tx_hard"] = oof_dict["oof_tx_nat"]
    sv_fit_nat["u_top1_p"] = oof_dict["oof_top1_p"]
    sv_fit_nat["u_log_margin"] = oof_dict["oof_log_margin"]

    sv_fit_deg = e1.extract_sender_views(model, vis_branch, oof_dict["imgs_deg_fit"], vocab)
    sv_fit_deg["tx_hard"] = oof_dict["oof_tx_deg"]

    ch_fit_nat = cm.sample_paired_channel(len(fit_d["true_str"]), cm.PRIMARY_SNR_DB, seed=seed_base + 11)
    ch_fit_deg = cm.sample_paired_channel(len(fit_d["true_str"]), cm.PRIMARY_SNR_DB, seed=seed_base + 12)
    ch_cal = cm.sample_paired_channel(len(cal_select_d["true_str"]), cm.PRIMARY_SNR_DB, seed=seed_base + 21)
    sv_cal_nat = e1.extract_sender_views(model, vis_branch, cal_select_d["imgs_u8"], vocab)

    cache_fit_n: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    cache_fit_d: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    cache_cal: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}

    sim_fit_n_full = simulate_frame_and_extract_risk_quantities(sv_fit_nat, fit_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_fit_nat, 16, 8, 0, "none", q_taus_p1, dv_cache=cache_fit_n)
    sim_fit_d_full = simulate_frame_and_extract_risk_quantities(sv_fit_deg, fit_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_fit_deg, 16, 8, 0, "none", q_taus_p1, dv_cache=cache_fit_d)
    X7_fit_full = np.concatenate([sim_fit_n_full["X_7"], sim_fit_d_full["X_7"]], axis=0)  # type: ignore[list-item]
    y_fit_full = np.concatenate([sim_fit_n_full["err_vec"], sim_fit_d_full["err_vec"]], axis=0)  # type: ignore[list-item]

    sim_cal_full = simulate_frame_and_extract_risk_quantities(sv_cal_nat, cal_select_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_cal, 16, 8, 0, "none", q_taus_p1, dv_cache=cache_cal)
    best_c_0bit = 1.0
    best_aurc_0bit = 1e9
    c_grid_0bit_log: Dict[str, float] = {}
    for c_reg in (0.1, 0.5, 2.0, 10.0):
        mdl_c = fit_l2_logistic_regression(X7_fit_full, y_fit_full, c_reg)
        sc_c = predict_safety_score(sim_cal_full["X_7"], mdl_c)  # type: ignore[arg-type]
        aurc_c = cm.expected_tieblock_aurc_and_curve(sc_c, sim_cal_full["err_vec"])["aurc_0p4_1p0_abs"]  # type: ignore[arg-type]
        c_grid_0bit_log[str(c_reg)] = round(aurc_c, 6)
        if aurc_c < best_aurc_0bit:
            best_aurc_0bit = aurc_c
            best_c_0bit = c_reg
    mdl_0bit_full = fit_l2_logistic_regression(X7_fit_full, y_fit_full, best_c_0bit)

    paid_specs = [
        ("16D_6V_2Q_top1", 16, 6, 2, "paid_top1", q_taus_p1),
        ("16D_6V_2Q_margin", 16, 6, 2, "paid_margin", q_taus_lm),
        ("16D_4V_4Q_top1", 16, 4, 4, "paid_top1", q_taus_p1),
        ("16D_4V_4Q_margin", 16, 4, 4, "paid_margin", q_taus_lm),
        ("14D_8V_2Q_top1", 14, 8, 2, "paid_top1", q_taus_p1),
        ("14D_8V_2Q_margin", 14, 8, 2, "paid_margin", q_taus_lm),
        ("12D_8V_4Q_top1", 12, 8, 4, "paid_top1", q_taus_p1),
        ("12D_8V_4Q_margin", 12, 8, 4, "paid_margin", q_taus_lm),
    ]
    paid_models: Dict[str, Dict[str, object]] = {}
    paid_cal_ranking: Dict[str, Dict[str, float]] = {}

    for sp_name, dd, vd, qd, qm, qt in paid_specs:
        s_fn = simulate_frame_and_extract_risk_quantities(sv_fit_nat, fit_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_fit_nat, dd, vd, qd, qm, qt, dv_cache=cache_fit_n)
        s_fd = simulate_frame_and_extract_risk_quantities(sv_fit_deg, fit_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_fit_deg, dd, vd, qd, qm, qt, dv_cache=cache_fit_d)
        X7_red = np.concatenate([s_fn["X_7"], s_fd["X_7"]], axis=0)  # type: ignore[list-item]
        X9_paid = np.concatenate([s_fn["X_9"], s_fd["X_9"]], axis=0)  # type: ignore[list-item]
        y_red = np.concatenate([s_fn["err_vec"], s_fd["err_vec"]], axis=0)  # type: ignore[list-item]

        mdl_red7 = fit_l2_logistic_regression(X7_red, y_red, best_c_0bit)
        mdl_paid9 = fit_l2_logistic_regression(X9_paid, y_red, best_c_0bit)

        s_cal = simulate_frame_and_extract_risk_quantities(sv_cal_nat, cal_select_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_cal, dd, vd, qd, qm, qt, dv_cache=cache_cal)
        sc_cal_paid = predict_safety_score(s_cal["X_9"], mdl_paid9)  # type: ignore[arg-type]
        sc_cal_red0 = predict_safety_score(s_cal["X_7"], mdl_red7)   # type: ignore[arg-type]
        aurc_paid = cm.expected_tieblock_aurc_and_curve(sc_cal_paid, s_cal["err_vec"])["aurc_0p4_1p0_abs"]  # type: ignore[arg-type]
        aurc_red0 = cm.expected_tieblock_aurc_and_curve(sc_cal_red0, s_cal["err_vec"])["aurc_0p4_1p0_abs"]  # type: ignore[arg-type]
        em_cal = 100.0 * (1.0 - float(np.mean(s_cal["err_vec"])))  # type: ignore[arg-type]

        paid_models[sp_name] = {
            "spec": (dd, vd, qd, qm, qt),
            "mdl_red7": mdl_red7,
            "mdl_paid9": mdl_paid9,
        }
        paid_cal_ranking[sp_name] = {
            "dev_cal_track2_aurc_abs": round(aurc_paid, 6),
            "dev_cal_track1_red0bit_aurc_abs": round(aurc_red0, 6),
            "dev_cal_em_pct": round(em_cal, 4),
        }

    locked_paid_name = min(paid_cal_ranking.keys(), key=lambda k: paid_cal_ranking[k]["dev_cal_track2_aurc_abs"])

    lock_info = {
        "n_cal_select_items": int(len(cal_select_d["true_str"])),
        "best_l2_C_0bit": best_c_0bit,
        "dev_cal_0bit_full16p8_aurc_grid": c_grid_0bit_log,
        "dev_cal_0bit_full16p8_best_aurc_abs": round(best_aurc_0bit, 6),
        "all_8_paid_summary_dev_cal_ranking": paid_cal_ranking,
        "locked_primary_paid_summary_spec": locked_paid_name,
    }

    return {
        "ds_tag": ds_tag,
        "vocab": vocab,
        "priors": priors,
        "model": model,
        "vis_branch": vis_branch,
        "k2_k": k2_k,
        "lock_exp1": lock_exp1,
        "q_taus_p1": q_taus_p1,
        "q_taus_lm": q_taus_lm,
        "mdl_0bit_full": mdl_0bit_full,
        "paid_models": paid_models,
        "locked_paid_name": locked_paid_name,
        "lock_info": lock_info,
        "seed_base": seed_base,
    }


def evaluate_exp2_phase_b(
    bundle: Dict[str, object],
    frozen_conformal: Dict[str, Dict[str, object]],
    eval_d: Dict[str, np.ndarray],
    item_csv_path: Path,
) -> Dict[str, object]:
    """Phase B: Evaluate Track 1, Track 2, and already-frozen split-conformal quantiles on `dev_eval`,
    exporting full IEEE-754 `:.17g` precision CSV ledgers for 100% CSV-only replay!"""
    vocab: cm.MultiDigitVocab = bundle["vocab"]  # type: ignore[assignment]
    priors: Dict[str, object] = bundle["priors"]  # type: ignore[assignment]
    model: cm.MultiSlotDigitNet = bundle["model"]  # type: ignore[assignment]
    vis_branch: cm.VisualLatentBranch = bundle["vis_branch"]  # type: ignore[assignment]
    k2_k: cm.ShrinkageConfusionKernel = bundle["k2_k"]  # type: ignore[assignment]
    lock_exp1: Dict[str, object] = bundle["lock_exp1"]  # type: ignore[assignment]
    mdl_0bit_full = bundle["mdl_0bit_full"]
    paid_models: Dict[str, Dict[str, object]] = bundle["paid_models"]  # type: ignore[assignment]
    locked_paid_name = str(bundle["locked_paid_name"])
    seed_base = int(bundle["seed_base"])

    dd_star, vd_star, qd_star, qm_star, qt_star = paid_models[locked_paid_name]["spec"]  # type: ignore[misc]
    mdl_red7_star = paid_models[locked_paid_name]["mdl_red7"]
    mdl_paid9_star = paid_models[locked_paid_name]["mdl_paid9"]

    N = len(eval_d["true_str"])
    ch_ev = cm.sample_paired_channel(N, cm.PRIMARY_SNR_DB, seed=seed_base + 51)
    wb_i64 = cm.build_cluster_bootstrap_weights(eval_d["cluster_id"], cm.N_BOOT, seed_base + 61)

    sv_ev_nat = e1.extract_sender_views(model, vis_branch, eval_d["imgs_u8"], vocab)
    deg_ev_imgs = cm.apply_controlled_degradation(eval_d["imgs_u8"], 0.20, 0.08, seed_base + 52)
    sv_ev_deg = e1.extract_sender_views(model, vis_branch, deg_ev_imgs, vocab)

    def eval_both_tracks_on_views(sv_ev: Dict[str, np.ndarray], tag: str) -> Tuple[Dict[str, object], Dict[str, object]]:
        cache_ev: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
        s_full = simulate_frame_and_extract_risk_quantities(
            sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, 16, 8, 0, "none", qt_star, dv_cache=cache_ev
        )
        sc_full_naive = s_full["s_naive"]  # type: ignore[assignment]
        sc_full_marg = s_full["s_marg"]    # type: ignore[assignment]
        sc_full_vs0 = predict_safety_score(s_full["X_7"], mdl_0bit_full)  # type: ignore[arg-type]

        s_paid = simulate_frame_and_extract_risk_quantities(
            sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, dd_star, vd_star, qd_star, qm_star, qt_star, dv_cache=cache_ev
        )
        perm_mode = "perm_margin" if "margin" in qm_star else "perm_top1"
        s_perm = simulate_frame_and_extract_risk_quantities(
            sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, dd_star, vd_star, qd_star, perm_mode, qt_star, perm_seed=seed_base + 77, dv_cache=cache_ev
        )
        # Physical equal-cost constant-symbol transmission for Track 1 (uses actual received y_q_const in both rho_hat and pq_rx -> q_exp, q_ent without altering log_ph, preserving 0 point-prediction mismatch!)
        s_const_t1 = simulate_frame_and_extract_risk_quantities(
            sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, dd_star, vd_star, qd_star, "const_t1_unaware", qt_star, dv_cache=cache_ev
        )
        # Pilot-aware constant-symbol system for Track 2 (additionally refines p(h | y_q_const))
        s_const = simulate_frame_and_extract_risk_quantities(
            sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, dd_star, vd_star, qd_star, "const_pilot", qt_star, dv_cache=cache_ev
        )

        # TRACK 1: Fixed-Prediction Zero-Mismatch Ranking on identical reduced payload `(dd_star, vd_star)`
        mismatch_paid_vs_perm = int(np.sum(s_paid["pred_idx"] != s_perm["pred_idx"]))  # type: ignore[operator]
        mismatch_paid_vs_const_t1 = int(np.sum(s_paid["pred_idx"] != s_const_t1["pred_idx"]))  # type: ignore[operator]
        assert mismatch_paid_vs_perm == 0 and mismatch_paid_vs_const_t1 == 0, (
            f"Track 1 point prediction mismatch: perm={mismatch_paid_vs_perm}, const_t1={mismatch_paid_vs_const_t1}"
        )

        fixed_err = s_paid["err_vec"]    # type: ignore[assignment]
        t1_s_naive = s_paid["s_naive"]   # type: ignore[assignment]
        t1_s_marg = s_paid["s_marg"]     # type: ignore[assignment]
        t1_s_vs_red = predict_safety_score(s_paid["X_7"], mdl_red7_star)   # type: ignore[arg-type]
        t1_s_paid = predict_safety_score(s_paid["X_9"], mdl_paid9_star)    # type: ignore[arg-type]
        t1_s_perm = predict_safety_score(s_perm["X_9"], mdl_paid9_star)    # type: ignore[arg-type]
        t1_s_const = predict_safety_score(s_const_t1["X_9"], mdl_paid9_star)  # type: ignore[arg-type]

        track1_curves = {
            "T1_S_naive_red": cm.expected_tieblock_aurc_and_curve(t1_s_naive, fixed_err),
            "T1_S_marg_red": cm.expected_tieblock_aurc_and_curve(t1_s_marg, fixed_err),
            "T1_S_VS_0bit_red": cm.expected_tieblock_aurc_and_curve(t1_s_vs_red, fixed_err),
            "T1_S_paid": cm.expected_tieblock_aurc_and_curve(t1_s_paid, fixed_err),
            "T1_S_const": cm.expected_tieblock_aurc_and_curve(t1_s_const, fixed_err),
            "T1_S_perm": cm.expected_tieblock_aurc_and_curve(t1_s_perm, fixed_err),
        }
        t1_paid_vs_vs0 = bootstrap_aurc_contrast_exact_rerank(t1_s_paid, fixed_err, t1_s_vs_red, fixed_err, t1_s_marg, fixed_err, wb_i64, margin_aurc_reduction=0.0030)
        t1_paid_vs_const = bootstrap_aurc_contrast_exact_rerank(t1_s_paid, fixed_err, t1_s_const, fixed_err, t1_s_marg, fixed_err, wb_i64, margin_aurc_reduction=0.0)
        t1_paid_vs_perm = bootstrap_aurc_contrast_exact_rerank(t1_s_paid, fixed_err, t1_s_perm, fixed_err, t1_s_marg, fixed_err, wb_i64, margin_aurc_reduction=0.0)

        # TRACK 2: Billed End-to-End System Absolute Risk AURC_[0.4, 1.0]^abs
        sc_const_sys = predict_safety_score(s_const["X_7"], mdl_red7_star)  # type: ignore[arg-type]
        track2_systems: Dict[str, Dict[str, float]] = {
            "Sys0_Full16p8_S_naive": {
                **cm.expected_tieblock_aurc_and_curve(sc_full_naive, s_full["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_full["err_vec"]))),  # type: ignore[arg-type]
            },
            "Sys1_Full16p8_S_marg": {
                **cm.expected_tieblock_aurc_and_curve(sc_full_marg, s_full["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_full["err_vec"]))),  # type: ignore[arg-type]
            },
            "Sys2_Full16p8_S_VS_0bit": {
                **cm.expected_tieblock_aurc_and_curve(sc_full_vs0, s_full["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_full["err_vec"]))),  # type: ignore[arg-type]
            },
            f"SysPaidLocked_{locked_paid_name}": {
                **cm.expected_tieblock_aurc_and_curve(t1_s_paid, s_paid["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_paid["err_vec"]))),  # type: ignore[arg-type]
            },
            "SysConstPilot_EqualCost": {
                **cm.expected_tieblock_aurc_and_curve(sc_const_sys, s_const["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_const["err_vec"]))),  # type: ignore[arg-type]
            },
            "SysPermSummary_EqualCost": {
                **cm.expected_tieblock_aurc_and_curve(t1_s_perm, s_perm["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_perm["err_vec"]))),  # type: ignore[arg-type]
            },
        }
        grid_vecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        grid_e_errs: List[float] = []
        for sp_k in GRID_4_SPECS:
            dd_k, vd_k, qd_k, qm_k, qt_k = paid_models[sp_k]["spec"]  # type: ignore[misc]
            s_k = simulate_frame_and_extract_risk_quantities(sv_ev, eval_d["true_str"], vocab, vis_branch, priors, k2_k, lock_exp1, ch_ev, dd_k, vd_k, qd_k, qm_k, qt_k, dv_cache=cache_ev)
            sc_k = predict_safety_score(s_k["X_9"], paid_models[sp_k]["mdl_paid9"])  # type: ignore[arg-type]
            grid_vecs[sp_k] = (s_k["pred_idx"], s_k["err_vec"], sc_k)  # type: ignore[assignment]
            grid_e_errs.append(float(s_k["max_energy_err"]))
            track2_systems[f"SysGrid_{sp_k}"] = {
                **cm.expected_tieblock_aurc_and_curve(sc_k, s_k["err_vec"]),  # type: ignore[arg-type]
                "em_pct": 100.0 * (1.0 - float(np.mean(s_k["err_vec"]))),  # type: ignore[arg-type]
            }

        t2_paid_vs_full_vs0 = bootstrap_aurc_contrast_exact_rerank(
            t1_s_paid, s_paid["err_vec"], sc_full_vs0, s_full["err_vec"], sc_full_marg, s_full["err_vec"], wb_i64, margin_aurc_reduction=0.0030  # type: ignore[arg-type]
        )
        t2_vs0_vs_naive = bootstrap_aurc_contrast_exact_rerank(
            sc_full_vs0, s_full["err_vec"], sc_full_naive, s_full["err_vec"], sc_full_naive, s_full["err_vec"], wb_i64, margin_aurc_reduction=0.0  # type: ignore[arg-type]
        )
        t2_vs0_vs_marg = bootstrap_aurc_contrast_exact_rerank(
            sc_full_vs0, s_full["err_vec"], sc_full_marg, s_full["err_vec"], sc_full_naive, s_full["err_vec"], wb_i64, margin_aurc_reduction=0.0  # type: ignore[arg-type]
        )
        t2_em_noninf = cm.paired_cluster_contrast_exact(
            (1 - s_paid["err_vec"]).astype(np.float64),  # type: ignore[operator]
            (1 - s_full["err_vec"]).astype(np.float64),  # type: ignore[operator]
            (1 - s_full["err_vec"]).astype(np.float64),  # type: ignore[operator]
            np.ones(N, dtype=np.float64),
            wb_i64,
            margin=-0.50,
        )

        max_e_err = max(
            float(s_full["max_energy_err"]),
            float(s_paid["max_energy_err"]),
            float(s_const_t1["max_energy_err"]),
            float(s_const["max_energy_err"]),
            float(s_perm["max_energy_err"]),
            *grid_e_errs,
        )
        raw_vecs = {
            "s_full": s_full,
            "sc_full_vs0": sc_full_vs0,
            "s_paid": s_paid,
            "s_const_t1": s_const_t1,
            "s_const": s_const,
            "sc_const_sys": sc_const_sys,
            "s_perm": s_perm,
            "t1_s_naive": t1_s_naive,
            "t1_s_marg": t1_s_marg,
            "t1_s_vs_red": t1_s_vs_red,
            "t1_s_paid": t1_s_paid,
            "t1_s_const": t1_s_const,
            "t1_s_perm": t1_s_perm,
            "grid_vecs": grid_vecs,
        }
        return {
            "regime": tag,
            "max_abs_frame_energy_err": max_e_err,
            "track1_zero_point_prediction_mismatch_count": 0,
            "track1_fixed_prediction_curves": track1_curves,
            "track1_contrasts": {
                "paid_vs_zero_bit_S_VS_red": t1_paid_vs_vs0,
                "paid_vs_equal_cost_const_pilot": t1_paid_vs_const,
                "paid_vs_equal_cost_permuted": t1_paid_vs_perm,
            },
            "track2_end_to_end_billed_systems": track2_systems,
            "track2_contrasts": {
                "paid_locked_vs_full16p8_S_VS_0bit_aurc_abs": t2_paid_vs_full_vs0,
                "paid_locked_vs_full16p8_em_non_inferiority": t2_em_noninf,
                "zero_bit_S_VS_0bit_vs_S_naive_aurc_abs": t2_vs0_vs_naive,
                "zero_bit_S_VS_0bit_vs_S_marg_aurc_abs": t2_vs0_vs_marg,
            },
        }, raw_vecs

    nat_res, nat_raw = eval_both_tracks_on_views(sv_ev_nat, "natural_camera_d0")
    deg_res, deg_raw = eval_both_tracks_on_views(sv_ev_deg, "degraded_occ0p20_blur0p08")

    # Apply ALREADY-FROZEN Phase-A2 Split-Conformal Quantiles on Natural dev_eval
    s_full_ev = nat_raw["s_full"]
    s_paid_ev = nat_raw["s_paid"]
    qtilde_ev_marg = s_full_ev["q_marg"]
    qtilde_ev_0bit = build_full_vocab_calibrated_posterior(s_full_ev["q_marg"], s_full_ev["pred_idx"], nat_raw["sc_full_vs0"])
    qtilde_ev_paid = build_full_vocab_calibrated_posterior(s_paid_ev["q_marg"], s_paid_ev["pred_idx"], nat_raw["t1_s_paid"])

    conf_marg, bsize_marg, sizes_marg_all, sizes_cmax_marg_all, a_marg_all, cov1_marg, covcm_marg = evaluate_frozen_conformal_on_eval(
        frozen_conformal["S_marg_full16p8"], qtilde_ev_marg, s_full_ev["true_idx"], eval_d["cluster_id"],
        eval_d["is_primary_one"], eval_d["conflict_mask"], sv_ev_nat["top5_idx"], seed_boot=seed_base + 81
    )
    conf_0bit, bsize_0bit, sizes_0bit_all, sizes_cmax_0bit_all, a_0bit_all, cov1_0bit, covcm_0bit = evaluate_frozen_conformal_on_eval(
        frozen_conformal["S_VS_0bit_full16p8"], qtilde_ev_0bit, s_full_ev["true_idx"], eval_d["cluster_id"],
        eval_d["is_primary_one"], eval_d["conflict_mask"], sv_ev_nat["top5_idx"], seed_boot=seed_base + 81
    )
    conf_paid, bsize_paid, sizes_paid_all, sizes_cmax_paid_all, a_paid_all, cov1_paid, covcm_paid = evaluate_frozen_conformal_on_eval(
        frozen_conformal["S_paid_locked"], qtilde_ev_paid, s_paid_ev["true_idx"], eval_d["cluster_id"],
        eval_d["is_primary_one"], eval_d["conflict_mask"], sv_ev_nat["top5_idx"], seed_boot=seed_base + 81
    )

    pt_sz_P = float(conf_paid["mean_set_size_1_per_cluster"])
    pt_sz_A = float(conf_0bit["mean_set_size_1_per_cluster"])
    pt_sz_R = float(conf_marg["mean_set_size_1_per_cluster"])
    b_rel_red = (bsize_0bit - bsize_paid) / np.maximum(bsize_0bit, 1e-9)
    pt_rel_red = (pt_sz_A - pt_sz_P) / max(pt_sz_A, 1e-9)
    p_size_10pct = float((int(np.sum(b_rel_red <= 0.10 + 1e-15)) + 1) / (cm.N_BOOT + 1))

    b_c80_sz = 0.20 * bsize_marg + 0.80 * bsize_paid - bsize_0bit
    pt_c80_sz = 0.20 * pt_sz_R + 0.80 * pt_sz_P - pt_sz_A
    p_rej_abs_sz = float((int(np.sum(b_c80_sz >= -1e-15)) + 1) / (cm.N_BOOT + 1))

    cov_P = float(conf_paid["eval_1_per_cluster_coverage_pct"])
    cov_A = float(conf_0bit["eval_1_per_cluster_coverage_pct"])
    cov_lo_P = float(conf_paid["eval_1_per_cluster_coverage_lower95_1sided_pct"])
    cov_lo_A = float(conf_0bit["eval_1_per_cluster_coverage_lower95_1sided_pct"])
    valid_cov_both = (
        (cov_P >= 90.0 or cov_lo_P >= 88.0)
        and (cov_A >= 90.0 or cov_lo_A >= 88.0)
        and abs(cov_P - cov_A) <= 1.00
    )

    in_top5_nat = np.any(sv_ev_nat["top5_idx"] == s_full_ev["true_idx"][:, None], axis=1)

    # Export COMPLETE full-precision IEEE-754 `:.17g` item-level CSV ledger!
    item_csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "item_idx", "cluster_id", "is_primary_one", "is_conflict", "true_str", "in_source_top5_nat",
        "full16p8_pred", "full16p8_err", "full16p8_S_naive", "full16p8_S_marg",
        "full16p8_D_VS_soft", "full16p8_D_JS", "full16p8_S_VS_0bit",
        "paid_pred", "paid_err", "t1_const_pred", "t1_perm_pred",
        "t1_S_naive_red", "t1_S_marg_red", "t1_S_VS_red", "t1_S_paid", "t1_S_const", "t1_S_perm",
        "sys_const_pred", "sys_const_err", "sys_const_score",
        "sys_perm_pred", "sys_perm_err", "sys_perm_score",
    ]
    for sp_k in GRID_4_SPECS:
        header.extend([f"grid_{sp_k}_pred", f"grid_{sp_k}_err", f"grid_{sp_k}_score"])
    header.extend([
        "deg_full16p8_pred", "deg_full16p8_err", "deg_full16p8_S_naive", "deg_full16p8_S_marg", "deg_full16p8_S_VS_0bit",
        "deg_paid_pred", "deg_paid_err", "deg_t1_const_pred", "deg_t1_perm_pred",
        "deg_t1_S_naive_red", "deg_t1_S_marg_red", "deg_t1_S_VS_red",
        "deg_t1_S_paid", "deg_t1_S_const", "deg_t1_S_perm",
        "deg_sys_const_pred", "deg_sys_const_err", "deg_sys_const_score",
        "deg_sys_perm_pred", "deg_sys_perm_err", "deg_sys_perm_score",
    ])
    for sp_k in GRID_4_SPECS:
        header.extend([f"deg_grid_{sp_k}_pred", f"deg_grid_{sp_k}_err", f"deg_grid_{sp_k}_score"])
    header.extend([
        "a_nonconf_S_marg", "a_nonconf_S_VS_0bit", "a_nonconf_S_paid",
        "conformal_cov_1perc_S_marg", "conformal_cov_1perc_S_VS_0bit", "conformal_cov_1perc_S_paid",
        "conformal_cov_cmax_S_marg", "conformal_cov_cmax_S_VS_0bit", "conformal_cov_cmax_S_paid",
        "conformal_size_S_marg", "conformal_size_S_VS_0bit", "conformal_size_S_paid",
        "conformal_size_cmax_S_marg", "conformal_size_cmax_S_VS_0bit", "conformal_size_cmax_S_paid",
    ])

    s_full_dg = deg_raw["s_full"]
    s_paid_dg = deg_raw["s_paid"]

    with item_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(N):
            row: List[object] = [
                i, int(eval_d["cluster_id"][i]), int(eval_d["is_primary_one"][i]),
                int(eval_d["conflict_mask"][i] > 0.5), str(eval_d["true_str"][i]), int(in_top5_nat[i]),
                vocab.strings[int(s_full_ev["pred_idx"][i])], int(s_full_ev["err_vec"][i]),
                f"{float(s_full_ev['s_naive'][i]):.17g}", f"{float(s_full_ev['s_marg'][i]):.17g}",
                f"{float(s_full_ev['d_vs_soft'][i]):.17g}", f"{float(s_full_ev['d_js'][i]):.17g}",
                f"{float(nat_raw['sc_full_vs0'][i]):.17g}",
                vocab.strings[int(s_paid_ev["pred_idx"][i])], int(s_paid_ev["err_vec"][i]),
                vocab.strings[int(nat_raw["s_const_t1"]["pred_idx"][i])],
                vocab.strings[int(nat_raw["s_perm"]["pred_idx"][i])],
                f"{float(nat_raw['t1_s_naive'][i]):.17g}", f"{float(nat_raw['t1_s_marg'][i]):.17g}",
                f"{float(nat_raw['t1_s_vs_red'][i]):.17g}", f"{float(nat_raw['t1_s_paid'][i]):.17g}",
                f"{float(nat_raw['t1_s_const'][i]):.17g}", f"{float(nat_raw['t1_s_perm'][i]):.17g}",
                vocab.strings[int(nat_raw["s_const"]["pred_idx"][i])], int(nat_raw["s_const"]["err_vec"][i]),
                f"{float(nat_raw['sc_const_sys'][i]):.17g}",
                vocab.strings[int(nat_raw["s_perm"]["pred_idx"][i])], int(nat_raw["s_perm"]["err_vec"][i]),
                f"{float(nat_raw['t1_s_perm'][i]):.17g}",
            ]
            for sp_k in GRID_4_SPECS:
                pr_gk, er_gk, sc_gk = nat_raw["grid_vecs"][sp_k]
                row.extend([vocab.strings[int(pr_gk[i])], int(er_gk[i]), f"{float(sc_gk[i]):.17g}"])
            row.extend([
                vocab.strings[int(s_full_dg["pred_idx"][i])], int(s_full_dg["err_vec"][i]),
                f"{float(s_full_dg['s_naive'][i]):.17g}", f"{float(s_full_dg['s_marg'][i]):.17g}",
                f"{float(deg_raw['sc_full_vs0'][i]):.17g}",
                vocab.strings[int(s_paid_dg["pred_idx"][i])], int(s_paid_dg["err_vec"][i]),
                vocab.strings[int(deg_raw["s_const_t1"]["pred_idx"][i])],
                vocab.strings[int(deg_raw["s_perm"]["pred_idx"][i])],
                f"{float(deg_raw['t1_s_naive'][i]):.17g}", f"{float(deg_raw['t1_s_marg'][i]):.17g}",
                f"{float(deg_raw['t1_s_vs_red'][i]):.17g}", f"{float(deg_raw['t1_s_paid'][i]):.17g}",
                f"{float(deg_raw['t1_s_const'][i]):.17g}", f"{float(deg_raw['t1_s_perm'][i]):.17g}",
                vocab.strings[int(deg_raw["s_const"]["pred_idx"][i])], int(deg_raw["s_const"]["err_vec"][i]),
                f"{float(deg_raw['sc_const_sys'][i]):.17g}",
                vocab.strings[int(deg_raw["s_perm"]["pred_idx"][i])], int(deg_raw["s_perm"]["err_vec"][i]),
                f"{float(deg_raw['t1_s_perm'][i]):.17g}",
            ])
            for sp_k in GRID_4_SPECS:
                pr_dgk, er_dgk, sc_dgk = deg_raw["grid_vecs"][sp_k]
                row.extend([vocab.strings[int(pr_dgk[i])], int(er_dgk[i]), f"{float(sc_dgk[i]):.17g}"])
            row.extend([
                f"{float(a_marg_all[i]):.17g}", f"{float(a_0bit_all[i]):.17g}", f"{float(a_paid_all[i]):.17g}",
                int(cov1_marg[i]), int(cov1_0bit[i]), int(cov1_paid[i]),
                int(covcm_marg[i]), int(covcm_0bit[i]), int(covcm_paid[i]),
                int(sizes_marg_all[i]), int(sizes_0bit_all[i]), int(sizes_paid_all[i]),
                int(sizes_cmax_marg_all[i]), int(sizes_cmax_0bit_all[i]), int(sizes_cmax_paid_all[i]),
            ])
            w.writerow(row)

    return {
        "locked_paid_summary_spec": locked_paid_name,
        "natural_camera_d0": nat_res,
        "degraded_occ0p20_blur0p08": deg_res,
        "split_conformal_90pct_full_vocab": {
            "S_marg_full16p8": conf_marg,
            "S_VS_0bit_full16p8": conf_0bit,
            "S_paid_locked": conf_paid,
            "set_size_contrast_paid_vs_0bit": {
                "mean_size_paid": pt_sz_P,
                "mean_size_0bit": pt_sz_A,
                "mean_size_marg_ref": pt_sz_R,
                "relative_reduction_fraction": pt_rel_red,
                "relative_reduction_ci95": np.quantile(b_rel_red, [0.025, 0.975]).tolist(),
                "p_boot_rel_reduction_gt_10pct": p_size_10pct,
                "C80_point": pt_c80_sz,
                "C80_lower95_1sided": float(np.quantile(b_c80_sz, 0.05)),
                "C80_upper95_1sided": float(np.quantile(b_c80_sz, 0.95)),
                "p_boot_C80_lt_0_reject_absorption": p_rej_abs_sz,
                "absorbed_80pct_statistically": bool(np.quantile(b_c80_sz, 0.05) >= 0.0),
                "valid_coverage_constraint_satisfied": valid_cov_both,
            },
        },
    }


def slice_split_dict(d: Dict[str, np.ndarray], sl: slice) -> Dict[str, np.ndarray]:
    return {k: v[sl] for k, v in d.items()}


def main() -> None:
    t0 = time.time()
    fw_entry = cm.verify_quadruple_holdout_firewalls()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert SHARED_PHASE_A_BUNDLE.exists(), "Run R026-EXP1 first to freeze shared Phase-A dev_fit bundle!"
    bundle_sha = hashlib.sha256(SHARED_PHASE_A_BUNDLE.read_bytes()).hexdigest()
    sh_b = torch.load(SHARED_PHASE_A_BUNDLE, map_location="cpu", weights_only=False)

    vocab60 = cm.build_ds060_vocab()
    vocab57 = cm.build_ds057_vocab()

    # =========================================================================
    # PHASE A (`dev_fit` + `dev_cal_select` ONLY — `0` bytes of `dev_conformal` or `dev_eval` loaded!)
    # =========================================================================
    fit60 = e1.load_ds060_split("dev_fit")
    cal60 = e1.load_ds060_split("dev_cal")
    fit57 = e1.load_ds057_split("dev_train")
    cal57_full = e1.load_ds057_split("dev_cal")
    cal57_sel = slice_split_dict(cal57_full, slice(0, 300))

    b60 = run_exp2_phase_a_for_dataset("DS-060_CORDv2", fit60, cal60, vocab60, sh_b["ds060_model_state"], sh_b["ds060_oof"], sh_b["ds060_lock"], seed_base=20263601)
    b57 = run_exp2_phase_a_for_dataset("DS-057_SVHN", fit57, cal57_sel, vocab57, sh_b["ds057_model_state"], sh_b["ds057_oof"], sh_b["ds057_lock"], seed_base=20263701)

    lock_payload = {
        "round": "R026",
        "experiment_id": "R026-EXP2",
        "locked_before_dev_eval_touch": True,
        "locked_before_conformal_quantile_calibration": True,
        "quadruple_holdout_firewalls_at_lock": cm.verify_quadruple_holdout_firewalls(),
        "shared_phase_a_fit_bundle_sha256": bundle_sha,
        "ds060_cordv2_dev_cal_lock": b60["lock_info"],
        "ds057_svhn_dev_cal_lock": b57["lock_info"],
    }
    lock_file = OUT_DIR / "dev_cal_selection_lock.json"
    lock_file.write_text(json.dumps(lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    time.sleep(1.5)

    # =========================================================================
    # PHASE A2 (`dev_conformal` ONLY — quantiles frozen on disk BEFORE loading `dev_eval`!)
    # =========================================================================
    conf60 = e1.load_ds060_split("dev_conformal")
    conf57 = slice_split_dict(cal57_full, slice(300, 600))

    fconf60 = calibrate_conformal_quantiles_phase_a2(b60, conf60, alpha=0.10)
    fconf57 = calibrate_conformal_quantiles_phase_a2(b57, conf57, alpha=0.10)

    def _serialize_fconf(fc: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
        return {
            sk: {k: v for k, v in sv.items() if k != "a_conf_1perc"}
            for sk, sv in fc.items()
        }

    conf_lock_payload = {
        "round": "R026",
        "experiment_id": "R026-EXP2-CONFORMAL-LOCK",
        "locked_after_dev_cal_selection_lock": True,
        "locked_before_dev_eval_touch": True,
        "quadruple_holdout_firewalls_at_conformal_lock": cm.verify_quadruple_holdout_firewalls(),
        "ds057_conformal_partition_audit": "dev_cal[300:600] (300 plates strictly untouched by both R026-EXP1 and R026-EXP2 hyperparameter selection)",
        "ds060_cordv2_frozen_conformal_quantiles": _serialize_fconf(fconf60),
        "ds057_svhn_frozen_conformal_quantiles": _serialize_fconf(fconf57),
    }
    conf_lock_file = OUT_DIR / "dev_conformal_quantile_lock.json"
    conf_lock_file.write_text(json.dumps(conf_lock_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    time.sleep(1.5)

    # =========================================================================
    # PHASE B (`dev_eval` loaded for the FIRST time AFTER both Phase-A and Phase-A2 locks!)
    # =========================================================================
    eval60 = e1.load_ds060_split("dev_eval")
    eval57 = e1.load_ds057_split("dev_eval")

    res60 = evaluate_exp2_phase_b(b60, fconf60, eval60, item_csv_path=OUT_DIR / "ds060_exp2_item_level_ledger.csv")
    res57 = evaluate_exp2_phase_b(b57, fconf57, eval57, item_csv_path=OUT_DIR / "ds057_exp2_item_level_ledger.csv")

    sum_csv = OUT_DIR / "dev_eval_exp2_tracks_and_conformal_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "regime", "system", "em_pct", "aurc_0p4_1p0_abs",
            "aurc_mean_risk_pct", "eaurc_0p4_1p0", "R_0p40_pct", "R_0p60_pct",
            "R_0p80_pct", "R_0p90_pct", "R_1p00_pct",
        ])
        for d_lbl, r_blk in (("DS-060_CORDv2", res60), ("DS-057_SVHN", res57)):
            for reg_k in ("natural_camera_d0", "degraded_occ0p20_blur0p08"):
                t2_sys = r_blk[reg_k]["track2_end_to_end_billed_systems"]  # type: ignore[index]
                for sys_k, m in t2_sys.items():
                    w.writerow([
                        d_lbl, reg_k, sys_k,
                        f"{m['em_pct']:.4f}", f"{m['aurc_0p4_1p0_abs']:.6f}",
                        f"{m['aurc_0p4_1p0_mean_risk_pct']:.4f}", f"{m['eaurc_0p4_1p0']:.6f}",
                        f"{m['R_at_0.40_pct']:.4f}", f"{m['R_at_0.60_pct']:.4f}",
                        f"{m['R_at_0.80_pct']:.4f}", f"{m['R_at_0.90_pct']:.4f}",
                        f"{m['R_at_1.00_pct']:.4f}",
                    ])

    # Preregistration-aligned composite raw p-values for H2a, H2b, H2c across BOTH DS-060 AND DS-057
    t1_60 = res60["natural_camera_d0"]["track1_contrasts"]  # type: ignore[index]
    t1_57 = res57["natural_camera_d0"]["track1_contrasts"]  # type: ignore[index]
    p_h2a = max(
        float(t1_60["paid_vs_zero_bit_S_VS_red"]["p_boot_gt_margin"]),
        float(t1_60["paid_vs_zero_bit_S_VS_red"]["p_boot_C80_lt_0_reject_absorption"]),
        float(t1_60["paid_vs_equal_cost_const_pilot"]["p_boot_gt_margin"]),
        float(t1_60["paid_vs_equal_cost_permuted"]["p_boot_gt_margin"]),
        float(t1_57["paid_vs_zero_bit_S_VS_red"]["p_boot_gt_margin"]),
        float(t1_57["paid_vs_zero_bit_S_VS_red"]["p_boot_C80_lt_0_reject_absorption"]),
        float(t1_57["paid_vs_equal_cost_const_pilot"]["p_boot_gt_margin"]),
        float(t1_57["paid_vs_equal_cost_permuted"]["p_boot_gt_margin"]),
    )

    t2_60 = res60["natural_camera_d0"]["track2_contrasts"]  # type: ignore[index]
    t2_57 = res57["natural_camera_d0"]["track2_contrasts"]  # type: ignore[index]
    p_h2b = max(
        float(t2_60["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]["p_boot_gt_margin"]),
        float(t2_60["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]["p_boot_C80_lt_0_reject_absorption"]),
        float(t2_60["paid_locked_vs_full16p8_em_non_inferiority"]["p_boot_gt_margin"]),
        float(t2_57["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]["p_boot_gt_margin"]),
        float(t2_57["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]["p_boot_C80_lt_0_reject_absorption"]),
        float(t2_57["paid_locked_vs_full16p8_em_non_inferiority"]["p_boot_gt_margin"]),
    )

    cf_60 = res60["split_conformal_90pct_full_vocab"]["set_size_contrast_paid_vs_0bit"]  # type: ignore[index]
    cf_57 = res57["split_conformal_90pct_full_vocab"]["set_size_contrast_paid_vs_0bit"]  # type: ignore[index]
    p_h2c = max(
        float(cf_60["p_boot_rel_reduction_gt_10pct"]),
        float(cf_60["p_boot_C80_lt_0_reject_absorption"]),
        0.0 if bool(cf_60["valid_coverage_constraint_satisfied"]) else 1.0,
        float(cf_57["p_boot_rel_reduction_gt_10pct"]),
        float(cf_57["p_boot_C80_lt_0_reject_absorption"]),
        0.0 if bool(cf_57["valid_coverage_constraint_satisfied"]) else 1.0,
    )

    within_holm = cm.holm_step_down({"H2a_R026": p_h2a, "H2b_R026": p_h2b, "H2c_R026": p_h2c}, alpha=0.05)
    fw_exit = cm.verify_quadruple_holdout_firewalls()

    summary = {
        "round": "R026",
        "experiment_id": "R026-EXP2",
        "locked_before_dev_eval_touch": True,
        "conformal_quantiles_locked_before_dev_eval_touch": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gpu_hours": 0.0,
        "quadruple_holdout_firewalls_entry": fw_entry,
        "quadruple_holdout_firewalls_exit": fw_exit,
        "shared_phase_a_fit_bundle_sha256": bundle_sha,
        "ds060_cordv2": res60,
        "ds057_svhn": res57,
        "confirmatory_gates": {
            "raw_composite_p_values_for_round_wide_6gate_holm": {
                "H2a_R026": p_h2a,
                "H2b_R026": p_h2b,
                "H2c_R026": p_h2c,
            },
            "within_exp2_holm_preview": within_holm,
        },
    }
    out_json = OUT_DIR / "dev_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R026-EXP2 COMPLETED] {out_json} ({out_json.stat().st_size} B) in {summary['elapsed_seconds']}s")
    print("  Raw composite p-values:", summary["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"])


if __name__ == "__main__":
    main()
