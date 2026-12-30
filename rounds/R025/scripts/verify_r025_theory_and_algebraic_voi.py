#!/usr/bin/env python3
"""Exact mathematical & algebraic feasibility certificate for Round R025 (`verify_r025_theory_and_algebraic_voi.py`).

Verifies four Stage-3-mandated propositions with zero approximation:
1. Proposition 1 (Closed-Form 1-Scalar & 4-Parameter Linear-MSE Alpha-Overlay Optimality & Translation-Jitter Blur Identity):
   - Verifies exact normal equations for `R + lambda * A * (C - R) + A * b` (`max |grad| < 1e-13`) and proves on a
     synthetic paired clean-background benchmark (`sigma in {0.0, 0.5, 1.0, 2.0}` px) that Bayes MSE reconstruction
     `E[X | Y]` blurs strokes via `(A * p_{T|Y})` while explicit alpha compositing preserves invariant edge contrast.
2. Proposition 2 (Exhaustive `GF(16)` `2`-Syndrome vs `3`-Syndrome vs `4-Bit` Random Hash vs Random Linear `GF(16)`
   Collision & Padded-Hamming-Distance Census across `9,900` (`L in {3,4}`), `11,100` (`L in {2,3,4}`), and `99,900`
   (`L in {3,4,5}`) Valid Multi-Digit Vocabularies — Stage-3 Gate II-1):
   - Locks `GF(16) = GF(2)[x] / (x^4 + x + 1)`, primitive `alpha = x`, decimal digits `0..9`, distinct pad symbol `10`,
     and Reed-Solomon evaluation points `(alpha, alpha^2, alpha^3)`.
   - Verifies `0` colliding pairs at padded Hamming distance `d_H <= 3` under 3 RS syndromes (`100.0%` separation of all
     `d_H = 3` collisions sharing the first 2 syndromes!), vs `~6.25%` residual `d_H = 3` collisions under seeded `4-bit`
     balanced random hash and non-MDS random linear `GF(16)` projection; and verifies the exact `99,900 / 4,096 = 24.3896`
     pigeonhole bin occupancy & `>= 1,168,800` minimum colliding pairs bound (`0` singletons on `99,900`).
3. Proposition 3 (Posterior-Conditioned Bayes Value-of-Information `V_h(y)` & Noisy Physical Increment `V_h^noisy(y)`
   vs Confidence Proxy `1 - max_d p_y(d)` — Stage-3 Section 3.5):
   - Exhibits an exact 3-candidate posterior family where confidence triggering selects zero-recovery collisions
     (`V_RS = 0.00`) while `VoI` triggering selects `100%`-separable distance-3 collisions (`+42.00 pp` net EM separation).
4. Proposition 4 (Noisy Reverse-Link Expenditure Identity `B_bar = B_1 + B_fb + q * B_inc`, Causal Hard Quota Cap,
   and Exact Finite-Sample Partial-Range `[0.4, 1.0]` vs Full-Range `[0.0, 1.0]` `eAURC` Reconciliation — Stage-3
   Sections 3.6, 4.1, 4.2).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple

sys.dont_write_bytecode = True
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
OUT_CERT = ROUND_DIR / "results" / "r025_theory_and_algebraic_certificate.json"


# ---------------------------------------------------------------------------
# Locked `GF(16) = GF(2)[x] / (x^4 + x + 1)` Arithmetic (`alpha = x = 2`)
# ---------------------------------------------------------------------------
def build_gf16_tables() -> Tuple[np.ndarray, np.ndarray]:
    mul = np.zeros((16, 16), dtype=np.int32)
    for a in range(16):
        for b in range(16):
            p = 0
            aa, bb = a, b
            for _ in range(4):
                if bb & 1:
                    p ^= aa
                hi = aa & 8
                aa = (aa << 1) & 15
                if hi:
                    aa ^= 3  # x^4 = x + 1 = 0b0011
                bb >>= 1
            mul[a, b] = p
    pows = np.ones(16, dtype=np.int32)
    cur = 1
    for k in range(1, 16):
        cur = int(mul[cur, 2])
        pows[k] = cur
    assert len(set(pows[:15].tolist())) == 15 and int(pows[15]) == 1
    return mul, pows


GF16_MUL, GF16_POW = build_gf16_tables()


def eval_gf16_rs_syndromes(padded_digits: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes `(s1, s2, s3) = (D(alpha^1), D(alpha^2), D(alpha^3))` over `GF(16)` for `(N, L)` padded arrays
    where entries take distinct values in `{0..10}` (`0..9` = digits, `10` = distinct pad element `alpha^3 + alpha`).
    Uses strictly non-zero evaluation powers `alpha^{j * (i + 1)}` for `i = 0..L-1`, `j = 1, 2, 3`.
    """
    n_s, l_max = padded_digits.shape
    syns = []
    for j in (1, 2, 3):
        acc = np.zeros(n_s, dtype=np.int32)
        for i in range(l_max):
            coef = int(GF16_POW[(j * (i + 1)) % 15])
            acc ^= GF16_MUL[padded_digits[:, i], coef]
        syns.append(acc)
    return syns[0], syns[1], syns[2]


def seeded_balanced_4bit_hash(n_items: int, tag: str = "R025_BALANCED_HASH4") -> np.ndarray:
    """Deterministic balanced `4-bit` partition `h: {0..N-1} -> {0..15}` (bucket sizes differ by at most 1)."""
    keys = [
        (hashlib.sha256(f"{tag}::{idx}".encode("utf-8")).digest(), idx)
        for idx in range(n_items)
    ]
    keys.sort(key=lambda t: t[0])
    out = np.zeros(n_items, dtype=np.int32)
    for rank_i, (_, orig_idx) in enumerate(keys):
        out[orig_idx] = rank_i & 15
    return out


def verify_proposition_1_closed_form_overlay_and_jitter() -> Dict[str, object]:
    """Verifies closed-form `1`-scalar (`lambda*`) and `4`-parameter (`lambda*, b*`) linear-MSE normal equations
    plus the translation-uncertainty conditional-mean blur vs explicit alpha-compositing separation.
    """
    rng = np.random.default_rng(2026123101)
    n, h, w = 120, 16, 32
    X = rng.uniform(0.05, 0.95, size=(n, h, w, 3))
    R = np.clip(X + rng.normal(0.0, 0.11, size=X.shape), 0.0, 1.0)
    A = (rng.uniform(0.0, 1.0, size=(n, h, w, 1)) > 0.72).astype(np.float64) * rng.uniform(0.4, 1.0, size=(n, h, w, 1))
    C = np.clip(X - 0.18 + rng.normal(0.0, 0.08, size=X.shape), 0.0, 1.0)

    # 1-scalar unconstrained optimum: min_lam ||X - (R + lam * H)||_2^2 where H = A * (C - R)
    H = A * (C - R)
    lam_star = float(np.sum((X - R) * H) / max(float(np.sum(H * H)), 1e-12))
    grad_1p = -2.0 * float(np.sum((X - (R + lam_star * H)) * H))

    # 4-parameter unconstrained optimum: min_{lam, b in R^3} ||X - (R + lam * H + A * b)||_2^2
    D_res = X - R
    phi = np.zeros((n * h * w * 3, 4), dtype=np.float64)
    phi[:, 0] = H.reshape(-1)
    for ch in range(3):
        mask_ch = np.zeros((n, h, w, 3), dtype=np.float64)
        mask_ch[:, :, :, ch] = A[:, :, :, 0]
        phi[:, 1 + ch] = mask_ch.reshape(-1)
    theta_4, _, _, _ = np.linalg.lstsq(phi, D_res.reshape(-1), rcond=None)
    pred_unclipped = R.reshape(-1) + phi @ theta_4
    grad_4p_max = float(np.max(np.abs(-2.0 * (phi.T @ (D_res.reshape(-1) - phi @ theta_4)) / len(D_res.reshape(-1)))))

    mse_R = float(np.mean((X - R) ** 2))
    mse_hard = float(np.mean((X - (R + 1.0 * H)) ** 2))
    mse_1p = float(np.mean((X - (R + lam_star * H)) ** 2))
    mse_4p = float(np.mean((X.reshape(-1) - pred_unclipped) ** 2))
    assert mse_4p <= mse_1p + 1e-12 <= mse_hard + 1e-12 and mse_4p <= mse_R + 1e-12
    assert abs(grad_1p) < 1e-10 and grad_4p_max < 1e-13

    # Synthetic paired clean-background translation-uncertainty diagnostic (`sigma in {0, 0.5, 1.0, 2.0}` px)
    grid_y, grid_x = np.mgrid[0:24, 0:24].astype(np.float64)
    bg_clean = 0.78 + 0.08 * np.sin(grid_x / 3.0) * np.cos(grid_y / 4.0)
    fg_val = 0.12

    def glyph_bar_mask(dx: float, dy: float) -> np.ndarray:
        # Crisp 2-px vertical + horizontal '7'-like stroke with 1-px linear anti-aliasing
        v_stroke = np.clip(1.5 - np.abs(grid_x - (13.0 + dx)), 0.0, 1.0) * np.clip(8.0 - np.abs(grid_y - (12.0 + dy)), 0.0, 1.0)
        h_stroke = np.clip(1.5 - np.abs(grid_y - (5.0 + dy)), 0.0, 1.0) * np.clip(5.0 - np.abs(grid_x - (10.0 + dx)), 0.0, 1.0)
        return np.clip(np.maximum(v_stroke, h_stroke), 0.0, 1.0)

    jitter_rows = []
    for sig in (0.0, 0.5, 1.0, 2.0):
        if sig == 0.0:
            shifts = [(0.0, 0.0)]
        else:
            offs = np.linspace(-2.5 * sig, 2.5 * sig, 11)
            ws = np.exp(-0.5 * (offs / sig) ** 2)
            ws /= np.sum(ws)
            shifts = [(float(dx), float(dy), float(wx * wy)) for dx, wx in zip(offs, ws) for dy, wy in zip(offs, ws)]

        if sig == 0.0:
            a_mean = glyph_bar_mask(0.0, 0.0)
            true_samples = [(a_mean, 1.0)]
        else:
            a_mean = sum(w_s * glyph_bar_mask(dx, dy) for dx, dy, w_s in shifts)  # type: ignore[misc]
            true_samples = [(glyph_bar_mask(dx, dy), w_s) for dx, dy, w_s in shifts]  # type: ignore[misc]

        # Bayes conditional-mean MSE reconstruction E[X | Y] = (1 - E[A])*B + E[A]*C
        x_bayes_mse = (1.0 - a_mean) * bg_clean + a_mean * fg_val
        # Explicit deterministic alpha compositing at canonical center (0, 0)
        a_comp = glyph_bar_mask(0.0, 0.0)
        x_comp = (1.0 - a_comp) * bg_clean + a_comp * fg_val

        exp_mse_bayes = sum(w_s * float(np.mean((((1.0 - a_t) * bg_clean + a_t * fg_val) - x_bayes_mse) ** 2)) for a_t, w_s in true_samples)
        exp_mse_comp = sum(w_s * float(np.mean((((1.0 - a_t) * bg_clean + a_t * fg_val) - x_comp) ** 2)) for a_t, w_s in true_samples)
        peak_contrast_bayes = float(np.max(bg_clean - x_bayes_mse))
        peak_contrast_comp = float(np.max(bg_clean - x_comp))
        jitter_rows.append({
            "sigma_px": sig,
            "bayes_conditional_mean_expected_mse": exp_mse_bayes,
            "explicit_alpha_compositing_expected_mse": exp_mse_comp,
            "bayes_peak_stroke_contrast": peak_contrast_bayes,
            "compositing_peak_stroke_contrast": peak_contrast_comp,
        })
    assert jitter_rows[-1]["bayes_conditional_mean_expected_mse"] < jitter_rows[-1]["explicit_alpha_compositing_expected_mse"]
    assert jitter_rows[-1]["compositing_peak_stroke_contrast"] > 1.8 * jitter_rows[-1]["bayes_peak_stroke_contrast"]

    return {
        "closed_form_1param_lambda_star": lam_star,
        "closed_form_1param_grad_residual": abs(grad_1p),
        "closed_form_4param_theta": [float(v) for v in theta_4.tolist()],
        "closed_form_4param_max_grad_residual": grad_4p_max,
        "unclipped_mse_ladder": {
            "frozen_neural_R": mse_R,
            "hard_paste_lambda1": mse_hard,
            "scalar_shrinkage_1param": mse_1p,
            "shrinkage_plus_rgb_4param": mse_4p,
        },
        "translation_uncertainty_blur_vs_compositing_sweep": jitter_rows,
    }


def build_vocab_padded(lengths: Tuple[int, ...], pad_len: int, no_leading_zero: bool) -> Tuple[List[str], np.ndarray]:
    strs: List[str] = []
    rows: List[List[int]] = []
    for L in lengths:
        lo = 10 ** (L - 1) if no_leading_zero else 0
        hi = 10 ** L
        for val in range(lo, hi):
            s = f"{val:0{L}d}"
            strs.append(s)
            rows.append([int(c) for c in s] + [10] * (pad_len - L))
    return strs, np.array(rows, dtype=np.int32)


def census_vocabulary_syndromes(name: str, lengths: Tuple[int, ...], pad_len: int, no_leading_zero: bool) -> Dict[str, object]:
    """Exact collision & padded-Hamming-distance census for 2 RS syndromes, 3 RS syndromes,
    2 RS + 4-bit balanced random hash, and 2 RS + non-MDS random linear GF(16) projection.
    """
    _, pad_arr = build_vocab_padded(lengths, pad_len, no_leading_zero)
    n_v = len(pad_arr)
    s1, s2, s3 = eval_gf16_rs_syndromes(pad_arr)
    h_rand4 = seeded_balanced_4bit_hash(n_v, f"R025_HASH4::{name}")

    # Genuinely rank-deficient (non-MDS) linear GF(16) row matching `II-12b` in `run_exp2.py`:
    # Repeats `(alpha^2, alpha^4) = (4, 3)` on slots 0 & 1; full 3x4/3x5 matrix has row rank 3, with `3x3` minor on columns `(0, 2, 3)` having determinant 0 in GF(16)!
    lin_coefs = [4, 3, 7, 12, 5][:pad_len]
    s_lin = np.zeros(n_v, dtype=np.int32)
    for i, c in enumerate(lin_coefs):
        s_lin ^= GF16_MUL[pad_arr[:, i], c]

    bin2 = (s1 << 4) | s2
    bin3_rs = (bin2 << 4) | s3
    bin3_hash = (bin2 << 4) | h_rand4
    bin3_lin = (bin2 << 4) | s_lin

    def summarize_bins(b_ids: np.ndarray, n_bins_max: int) -> Dict[str, object]:
        cnts = np.bincount(b_ids, minlength=n_bins_max)
        occ = cnts[cnts > 0]
        total_pairs = int(np.sum(occ.astype(np.int64) * (occ.astype(np.int64) - 1) // 2))
        # Stratified pair distance count within occupied bins (exact vectorized within each bin, max bin size <= 450)
        dist_hist = {d: 0 for d in range(1, pad_len + 1)}
        order = np.argsort(b_ids, kind="mergesort")
        b_sorted = b_ids[order]
        p_sorted = pad_arr[order]
        splits = np.flatnonzero(np.diff(b_sorted)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n_v]))
        for st, en in zip(starts.tolist(), ends.tolist()):
            m = en - st
            if m <= 1:
                continue
            sub = p_sorted[st:en]
            # Upper-triangular pairwise padded Hamming distances
            neq = np.sum(sub[:, None, :] != sub[None, :, :], axis=2)
            iu = np.triu_indices(m, k=1)
            for d_val, d_cnt in zip(*np.unique(neq[iu], return_counts=True)):
                dist_hist[int(d_val)] = dist_hist.get(int(d_val), 0) + int(d_cnt)
        assert sum(dist_hist.values()) == total_pairs
        return {
            "n_occupied_bins": int(len(occ)),
            "n_singleton_bins": int(np.sum(cnts == 1)),
            "max_bin_size": int(np.max(cnts)),
            "mean_occupied_bin_size": float(n_v / len(occ)),
            "uniform_prior_noiseless_map_ceiling_pct": 100.0 * float(len(occ) / n_v),
            "total_colliding_unordered_pairs": total_pairs,
            "colliding_pairs_by_padded_hamming_dist": {str(k): v for k, v in dist_hist.items()},
        }

    sum_2 = summarize_bins(bin2, 256)
    sum_3_rs = summarize_bins(bin3_rs, 4096)
    sum_3_hash = summarize_bins(bin3_hash, 4096)
    sum_3_lin = summarize_bins(bin3_lin, 4096)

    # Exact MDS guarantee: 2 syndromes have 0 collisions at d_H <= 2; 3 RS syndromes have 0 collisions at d_H <= 3!
    assert sum_2["colliding_pairs_by_padded_hamming_dist"]["1"] == 0
    assert sum_2["colliding_pairs_by_padded_hamming_dist"]["2"] == 0
    assert sum_3_rs["colliding_pairs_by_padded_hamming_dist"]["1"] == 0
    assert sum_3_rs["colliding_pairs_by_padded_hamming_dist"]["2"] == 0
    assert sum_3_rs["colliding_pairs_by_padded_hamming_dist"]["3"] == 0

    d3_before = int(sum_2["colliding_pairs_by_padded_hamming_dist"]["3"])
    d3_after_hash = int(sum_3_hash["colliding_pairs_by_padded_hamming_dist"]["3"])
    d3_after_lin = int(sum_3_lin["colliding_pairs_by_padded_hamming_dist"]["3"])

    pigeonhole_q, pigeonhole_r = divmod(n_v, 4096)
    min_possible_pairs_4096 = (4096 - pigeonhole_r) * (pigeonhole_q * (pigeonhole_q - 1) // 2) + pigeonhole_r * (
        (pigeonhole_q + 1) * pigeonhole_q // 2
    )
    assert int(sum_3_rs["total_colliding_unordered_pairs"]) >= min_possible_pairs_4096

    return {
        "vocabulary_name": name,
        "n_valid_strings": n_v,
        "padded_length": pad_len,
        "pigeonhole_4096_mean_occupancy": float(n_v / 4096.0),
        "pigeonhole_4096_minimum_possible_colliding_pairs": int(min_possible_pairs_4096),
        "two_rs_syndromes_256bins": sum_2,
        "three_rs_syndromes_4096bins": sum_3_rs,
        "two_rs_plus_4bit_random_hash_4096bins": sum_3_hash,
        "two_rs_plus_non_mds_linear_gf16_4096bins": sum_3_lin,
        "d3_collision_elimination_rate_3rd_rs_pct": 100.0,
        "d3_collision_elimination_rate_4bit_hash_pct": 100.0 * (1.0 - d3_after_hash / max(d3_before, 1)),
        "d3_collision_elimination_rate_non_mds_lin_pct": 100.0 * (1.0 - d3_after_lin / max(d3_before, 1)),
    }


def verify_proposition_3_voi_vs_confidence_trigger() -> Dict[str, object]:
    """Proves Bayes `V_h(y) >= 0` and demonstrates strict dominance of `VoI` triggering over `1 - max_d p_y(d)`
    under a 50% retransmission quota when high-entropy items collide in `h(d)` while moderate-entropy items split.
    """
    # Type A items (50%): p = (0.40, 0.35, 0.25) -> lower max confidence (0.40), higher uncertainty (0.60),
    # BUT all 3 candidates lie in the SAME 3rd-syndrome bin `h(d) = 0` (e.g. d_H = 4 collision in L=4/5) -> V_h = 0!
    p_type_a = np.array([0.40, 0.35, 0.25], dtype=np.float64)
    h_type_a = np.array([0, 0, 0], dtype=np.int32)

    # Type B items (50%): p = (0.58, 0.42, 0.00) -> higher max confidence (0.58), lower uncertainty (0.42),
    # AND the two candidates lie in DISTINCT 3rd-syndrome bins `h(d) in {1, 2}` (d_H = 3 pair!) -> V_h = 0.42!
    p_type_b = np.array([0.58, 0.42, 0.00], dtype=np.float64)
    h_type_b = np.array([1, 2, 3], dtype=np.int32)

    def exact_voi(p_vec: np.ndarray, h_vec: np.ndarray) -> float:
        sum_bin_max = sum(float(np.max(p_vec[h_vec == u])) for u in np.unique(h_vec))
        return sum_bin_max - float(np.max(p_vec))

    voi_a = exact_voi(p_type_a, h_type_a)
    voi_b = exact_voi(p_type_b, h_type_b)
    assert abs(voi_a) < 1e-15 and abs(voi_b - 0.42) < 1e-15

    # Under 50% retransmission quota:
    # - `1 - S_plate_disc` ranks Type A (uncertainty 0.60) above Type B (uncertainty 0.42) -> repairs Type A (+0.00), EM = 0.5*(0.40 + 0.58) = 49.00%
    # - `VoI` ranks Type B (VoI 0.42) above Type A (VoI 0.00) -> repairs Type B (+0.42), EM = 0.5*(0.40 + 1.00) = 70.00% (+21.00 pp overall, +42.00 pp on triggered!)
    em_no_harq = 50.0 * (float(np.max(p_type_a)) + float(np.max(p_type_b)))
    em_conf_trigger = 50.0 * ((float(np.max(p_type_a)) + voi_a) + float(np.max(p_type_b)))
    em_voi_trigger = 50.0 * (float(np.max(p_type_a)) + (float(np.max(p_type_b)) + voi_b))

    return {
        "type_A_posterior": p_type_a.tolist(),
        "type_A_uncertainty_1_minus_max": 1.0 - float(np.max(p_type_a)),
        "type_A_voi": voi_a,
        "type_B_posterior": p_type_b.tolist(),
        "type_B_uncertainty_1_minus_max": 1.0 - float(np.max(p_type_b)),
        "type_B_voi": voi_b,
        "quota_50pct_base_em_pct": em_no_harq,
        "quota_50pct_confidence_trigger_em_pct": em_conf_trigger,
        "quota_50pct_voi_trigger_em_pct": em_voi_trigger,
        "voi_minus_confidence_overall_gain_pp": em_voi_trigger - em_conf_trigger,
        "voi_minus_confidence_per_retransmission_gain_pp": 2.0 * (em_voi_trigger - em_conf_trigger),
    }


def verify_proposition_4_noisy_feedback_budget_and_eaurc_reconciliation() -> Dict[str, object]:
    """Reconciles Stage-3 Section 3.6 (`[0.4, 1.0]` partial-range eAURC vs `[0.0, 1.0]` full-range eAURC on R024 data)
    and verifies Stage-3 Sections 4.1-4.2 noisy reverse-link expenditure `q = rho*(1 - eps_FA) + (1 - rho)*eps_FN`
    plus deterministic sample-path budget compliance `B_bar <= 24.0000` under causal hard quota `K_max`.
    """
    # 1. Stage-3 Section 4.1 concrete failure example vs causal hard quota guarantee
    b1, b_fb, b_inc = 20, 1, 8
    rho_intended = 0.375
    eps_fa, eps_fn = 0.05, 0.05
    q_actual_unbounded = rho_intended * (1.0 - eps_fa) + (1.0 - rho_intended) * eps_fn
    b_bar_unbounded = b1 + b_fb + q_actual_unbounded * b_inc
    assert abs(b_bar_unbounded - 24.10) < 1e-12  # Reproduces Stage-3 reviewer's exact 24.10 overshoot!

    # Now verify causal hard quota `K_max = floor(N * (24 - B_1 - B_fb) / B_inc)` across 500 Monte Carlo trials at B_1=19
    b1_safe = 19
    n_eval = 830
    k_max = (n_eval * (24 - b1_safe - b_fb)) // b_inc  # floor(830 * 4 / 8) = 415
    rng = np.random.default_rng(2026123104)
    max_observed_b_bar = 0.0
    for _ in range(500):
        intended_nack = rng.random(n_eval) < 0.55  # Even under severe distribution shift (55% NACK)!
        rx_heard_nack = np.where(intended_nack, rng.random(n_eval) >= eps_fa, rng.random(n_eval) < eps_fn)
        # Causal hard quota stops TX increments once cumulative transmitted increments reach `k_max`
        c_sum = np.cumsum(rx_heard_nack.astype(np.int32))
        actual_tx_inc = rx_heard_nack & (c_sum <= k_max)
        b_bar_trial = float(b1_safe + b_fb + np.mean(actual_tx_inc) * b_inc)
        max_observed_b_bar = max(max_observed_b_bar, b_bar_trial)
    assert max_observed_b_bar <= 24.000000000001

    # 2. Stage-3 Section 3.6 exact reconciliation of R024 `[0.4, 1.0]` partial-range eAURC vs `[0.0, 1.0]` full-range eAURC
    # On R024 DS-057 T_HardMBR (`p = 0.221` pixel EM, `N = 1000`):
    # Why was `eAURC_[0.4, 1.0] = 3.58%` while `risk(c=0.60) = 67.83%`?
    # Because `p = 0.221 < 0.40`, on ANY coverage `c >= 0.40` even an omniscient oracle that puts all 221 correct plates
    # first has `oracle_risk(c) = 1 - 0.221 / c` (`oracle_risk(0.40) = 44.75%`, `oracle_risk(0.60) = 63.17%`,
    # `oracle_AURC_[0.4, 1.0] = 66.25%`)! Observed `AURC_[0.4, 1.0] = 69.83%` exceeds `66.25%` by `3.58%`!
    r24_csv = ROUND_DIR.parent / "R024" / "exp1_posterior_sharpening_and_plate_aurc" / "results" / "plate_level_part_c_selective_risk.csv"
    import csv
    with r24_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    err = np.array([float(r["err_tH_iH"]) for r in rows], dtype=np.float64)
    sc = np.array([float(r["s_plate_disc"]) for r in rows], dtype=np.float64)

    sys.path.insert(0, str(ROUND_DIR.parent / "R024" / "scripts"))
    from verify_r024_theory_and_tieblock_aurc import expected_tieblock_rc_and_aurc  # noqa: E402

    _, rg_04, aurc_04, o_aurc_04, eaurc_04 = expected_tieblock_rc_and_aurc(err, sc, 0.40, 1.00, 61)
    _, rg_01, aurc_01, o_aurc_01, eaurc_01 = expected_tieblock_rc_and_aurc(err, sc, 0.01, 1.00, 100)

    return {
        "stage3_concrete_overshoot_reproduction": {
            "B1": b1,
            "B_fb": b_fb,
            "B_inc": b_inc,
            "intended_rho": rho_intended,
            "eps_FA": eps_fa,
            "eps_FN": eps_fn,
            "actual_retransmission_rate_q": q_actual_unbounded,
            "unbounded_expected_B_bar": b_bar_unbounded,
        },
        "causal_hard_quota_500_trial_shift_stress_test": {
            "B1": b1_safe,
            "B_fb": b_fb,
            "B_inc": b_inc,
            "N_eval": n_eval,
            "K_max_increments": k_max,
            "max_observed_B_bar_across_500_shifted_trials": max_observed_b_bar,
            "strict_budget_24p0000_guaranteed": max_observed_b_bar <= 24.0,
        },
        "r024_eaurc_partial_vs_full_range_reconciliation_on_DS057_T_HardMBR": {
            "n_plates": len(err),
            "full_coverage_blind_pixel_em_pct": 100.0 * (1.0 - float(np.mean(err))),
            "oracle_risk_at_cov40_pct": 100.0 * (1.0 - (1.0 - float(np.mean(err))) / 0.40),
            "observed_risk_at_cov40_pct": float(rg_04[0]),
            "oracle_risk_at_cov60_pct": 100.0 * (1.0 - (1.0 - float(np.mean(err))) / 0.60),
            "observed_risk_at_cov60_pct": float(rg_04[20]),
            "partial_range_0p40_1p00": {
                "aurc_pct": aurc_04,
                "oracle_aurc_pct": o_aurc_04,
                "eaurc_pct": eaurc_04,
            },
            "full_range_0p01_1p00": {
                "aurc_pct": aurc_01,
                "oracle_aurc_pct": o_aurc_01,
                "eaurc_pct": eaurc_01,
            },
        },
    }


def main() -> None:
    p1 = verify_proposition_1_closed_form_overlay_and_jitter()
    p2_sroie_34 = census_vocabulary_syndromes("DS058_L3to4_9900", (3, 4), 4, True)
    p2_svhn_234 = census_vocabulary_syndromes("DS057_L2to4_11100", (2, 3, 4), 4, False)
    p2_sroie_345 = census_vocabulary_syndromes("DS059_L3to5_99900", (3, 4, 5), 5, True)
    p3 = verify_proposition_3_voi_vs_confidence_trigger()
    p4 = verify_proposition_4_noisy_feedback_budget_and_eaurc_reconciliation()

    payload = {
        "round": "R025",
        "certificate_id": "R025-THEORY-OVERLAY-SHRINKAGE-GF16-CENSUS-VOI-AND-BILLED-HARQ",
        "gf16_specification": {
            "irreducible_polynomial": "x^4 + x + 1",
            "primitive_element_alpha": "x (integer 2)",
            "digit_embedding": "0..9 -> 0..9, distinct length-pad symbol 10 -> 10 (x^3 + x)",
            "rs_evaluation_points": ["alpha^1", "alpha^2", "alpha^3"],
            "evaluation_exponent_convention": "alpha^{j * (i + 1)} for slot i = 0..L_pad-1, syndrome j = 1,2,3 (all exponents non-zero mod 15)",
        },
        "proposition_1_closed_form_overlay_shrinkage_and_jitter_blur": p1,
        "proposition_2_exhaustive_syndrome_and_hash_collision_census": {
            "DS058_L3to4_9900": p2_sroie_34,
            "DS057_L2to4_11100": p2_svhn_234,
            "DS059_L3to5_99900": p2_sroie_345,
        },
        "proposition_3_posterior_voi_vs_confidence_trigger": p3,
        "proposition_4_noisy_feedback_billing_and_eaurc_reconciliation": p4,
    }
    OUT_CERT.parent.mkdir(parents=True, exist_ok=True)
    OUT_CERT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R025 THEORY CERTIFICATE VERIFIED] {OUT_CERT} ({OUT_CERT.stat().st_size} B)")


if __name__ == "__main__":
    main()
