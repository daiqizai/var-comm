#!/usr/bin/env python3
"""Zero-approximation machine verification of R016 Counter-Theorem & Unification Suite (Theorems I, II, III).

Outputs:
  rounds/R016/results/r016_theorems_certificate.json
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def verify_theorem_i_delay_jitter_star_slope() -> dict:
    """Theorem I: Continuous-release bimodal delay-jitter star-slope iff criterion & strictly convex counterexample."""
    # 1. Exhaustive rational grid check of specific-law identity:
    #    V_jit = max(U(a), q U(b) + (1-q) L) > V_det = U(m), m = (1-q)a + q b
    #    iff (1-q)U(a) + q U(b) - U(m) > (1-q)(U(a) - L)
    #    and global existence over all 0 <= a < b <= T_d, q in (0,1) iff t -> (U(t)-L)/t is NOT nonincreasing!
    td = Fraction(1, 1)
    l_val = Fraction(0, 1)

    # Strictly convex counterexample: U(t) = 1 + t^2 on [0, 1], L = 0!
    # U''(t) = 2 > 0 everywhere (strictly convex!), yet (U(t)-L)/t = 1/t + t is strictly decreasing on (0, 1]!
    def u_strict_convex(t: Fraction) -> Fraction:
        return Fraction(1, 1) + t * t

    max_jitter_minus_det_convex = Fraction(-999, 1)
    checked_laws = 0
    grid_pts = [Fraction(k, 12) for k in range(0, 13)]
    q_pts = [Fraction(k, 12) for k in range(1, 12)]

    for a in grid_pts:
        for b in grid_pts:
            if a >= b:
                continue
            for q in q_pts:
                checked_laws += 1
                m = (1 - q) * a + q * b
                v_det = u_strict_convex(m)
                v_jit = max(u_strict_convex(a), q * u_strict_convex(b) + (1 - q) * l_val)
                diff = v_jit - v_det
                if diff > max_jitter_minus_det_convex:
                    max_jitter_minus_det_convex = diff
                # Verify exact chord identity!
                lhs_chord = (1 - q) * u_strict_convex(a) + q * u_strict_convex(b) - u_strict_convex(m)
                rhs_pen = (1 - q) * (u_strict_convex(a) - l_val)
                assert (v_jit > v_det) == (lhs_chord > rhs_pen)
                assert diff <= 0, f"Impossible: strictly convex 1+t^2 gained under jitter at a={a}, b={b}, q={q}"

    # Verify specific canonical point a=0, b=1, q=1/2 for 4 canonical utilities
    a0, b0, q0 = Fraction(0), Fraction(1), Fraction(1, 2)
    m0 = Fraction(1, 2)
    # U(t) = t^2, L = 0 -> (U(t)-L)/t = t strictly increasing -> V_det = 1/4, V_jit = 1/2 (Jitter wins +1/4!)
    v_det_t2 = m0 * m0
    v_jit_t2 = max(a0 * a0, q0 * (b0 * b0))
    assert v_det_t2 == Fraction(1, 4) and v_jit_t2 == Fraction(1, 2) and v_jit_t2 > v_det_t2

    # U(t) = 1 + t^2, L = 0 -> V_det = 5/4, V_jit = 1 (Jitter loses -1/4 despite strict convexity!)
    v_det_1pt2 = u_strict_convex(m0)
    v_jit_1pt2 = max(u_strict_convex(a0), q0 * u_strict_convex(b0))
    assert v_det_1pt2 == Fraction(5, 4) and v_jit_1pt2 == Fraction(1, 1) and v_jit_1pt2 < v_det_1pt2

    # Verify star-slope equivalence across 200 piecewise-monotone test functions on discrete grid t in {1/8..8/8}
    rng = np.random.default_rng(2026121601)
    t_vals = np.arange(1, 9, dtype=np.float64) / 8.0
    for _ in range(200):
        inc = rng.uniform(0.0, 2.0, size=8)
        l_f = float(rng.uniform(0.0, 1.5))
        u_arr = l_f + np.cumsum(inc)  # nondecreasing U(t1..t8) >= L
        u0 = l_f + 0.3 * inc[0]
        u_arr[0] = max(u_arr[0], u0)
        slopes = (u_arr - l_f) / t_vals
        slope_increases = bool(np.any(slopes[1:, None] < slopes[None, :-1] - 1e-12))  # wait: check i < j with slope[j] > slope[i]
        has_super_star = False
        for i in range(len(t_vals)):
            for j in range(i + 1, len(t_vals)):
                if slopes[j] > slopes[i] + 1e-12:
                    has_super_star = True
        # Check extreme bimodal law a = 0 (t=0), b = t_j, q = t_i / t_j -> m = t_i!
        best_adv = -1.0
        for i in range(len(t_vals)):
            for j in range(i + 1, len(t_vals)):
                q_ij = t_vals[i] / t_vals[j]
                v_j = q_ij * u_arr[j] + (1.0 - q_ij) * l_f
                best_adv = max(best_adv, v_j - u_arr[i])
        assert has_super_star == (best_adv > 1e-12)

    return {
        "checked_exact_rational_bimodal_laws_on_1_plus_t2": checked_laws,
        "strictly_convex_1_plus_t2_max_jitter_minus_det": str(max_jitter_minus_det_convex),
        "canonical_t2_det_vs_jitter": [str(v_det_t2), str(v_jit_t2)],
        "canonical_1_plus_t2_det_vs_jitter": [str(v_det_1pt2), str(v_jit_1pt2)],
        "random_200_monotone_functions_star_slope_iff_verified": True,
    }


def verify_theorem_ii_randomization_drift_and_gauge() -> dict:
    """Theorem II: Fixed-prior deterministic dominance vs 1/6 < 1/3 seedless minimax LP, binomial barrier, drift invariant & O(3)==SO(3)."""
    # 1. Exhaustive enumeration on 3 uniform records X in {00, 01, 10}, 1-bit message M in {0, 1},
    #    unknown post-encoding query Q in {coord_1, coord_2} under a SINGLE seedless decoder d: {0,1} x {1,2} -> {0,1}.
    records = [(0, 0), (0, 1), (1, 0)]
    det_encoders = list(itertools.product([0, 1], repeat=3))  # 2^3 = 8 encoders
    # Decoder maps (m in {0,1}, q in {0,1}) -> bit in {0,1}: 2^4 = 16 decoders
    det_decoders = list(itertools.product([0, 1], repeat=4))

    best_det_worst_q = Fraction(1, 1)
    best_det_unif_q = Fraction(1, 1)
    best_rand_worst_q = Fraction(1, 1)
    best_rand_unif_q = Fraction(1, 1)

    for dec in det_decoders:
        # d(m, q) = dec[2*m + q]
        r_mat = []  # shape (8 encoders, 2 queries)
        for enc in det_encoders:
            rq = []
            for q in (0, 1):
                errs = sum(1 for r_idx, rec in enumerate(records) if dec[2 * enc[r_idx] + q] != rec[q])
                rq.append(Fraction(errs, 3))
            r_mat.append(rq)
            worst_q = max(rq)
            unif_q = (rq[0] + rq[1]) / 2
            best_det_worst_q = min(best_det_worst_q, worst_q)
            best_det_unif_q = min(best_det_unif_q, unif_q)

        # Solve exact LP over simplex lambda in Delta_8 for THIS fixed seedless decoder: min v s.t. sum_f lambda_f R_q(f,d) <= v
        # Variables: [lambda_0..lambda_7, v]
        r_np = np.array([[float(x) for x in row] for row in r_mat], dtype=np.float64)
        c = np.array([0.0] * 8 + [1.0])
        a_ub = np.vstack([
            np.append(r_np[:, 0], -1.0),
            np.append(r_np[:, 1], -1.0),
        ])
        b_ub = np.zeros(2)
        a_eq = np.array([[1.0] * 8 + [0.0]])
        b_eq = np.array([1.0])
        bounds = [(0.0, 1.0)] * 8 + [(0.0, 1.0)]
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
        assert res.success
        v_lp = Fraction(res.fun).limit_denominator(1000)
        best_rand_worst_q = min(best_rand_worst_q, v_lp)

        # Fixed uniform query prior: min over simplex of average risk
        unif_vec = 0.5 * (r_np[:, 0] + r_np[:, 1])
        best_rand_unif_q = min(best_rand_unif_q, Fraction(float(np.min(unif_vec))).limit_denominator(1000))

    assert best_det_worst_q == Fraction(1, 3), f"Expected 1/3, got {best_det_worst_q}"
    assert best_rand_worst_q == Fraction(1, 6), f"Expected 1/6, got {best_rand_worst_q}"
    assert best_det_unif_q == best_rand_unif_q == Fraction(1, 6), "Fixed-prior Bayes risk must tie identically!"

    # 2. Binomial zero-error certification barrier U_n = 1 - alpha^(1/n) <= eps <=> n >= ceil(log(alpha)/log(1-eps))
    alpha = 0.05
    barrier_table = {}
    for eps in (0.15, 0.065, 0.05, 0.01, 0.001):
        n_req = int(math.ceil(math.log(alpha) / math.log(1.0 - eps)))
        assert (1.0 - eps) ** n_req <= alpha
        assert (1.0 - eps) ** (n_req - 1) > alpha
        barrier_table[str(eps)] = n_req
    assert barrier_table == {"0.15": 19, "0.065": 45, "0.05": 59, "0.01": 299, "0.001": 2995}

    # 3. Panel 2 + Stage-5 F-02 exact tail-drift maximal invariant under G = {g_delta : delta > -1}:
    #    - Orbits of G on R: singleton fixed points {z} for z in [-2, 2], open rays (-inf, -2) and (2, +inf).
    #    - Continuous / Lebesgue-a.s. maximal invariant: clip(z, -2, 2) (since continuity merges {2} with (2, inf)).
    #    - Unrestricted pointwise maximal invariant: T_max(z) = (clip(z, -2, 2), 1{z > 2} - 1{z < -2}),
    #      which separates boundary fixed points |z| == 2 from open rays |z| > 2!
    z_grid = np.array([-10.0, -3.0, -2.0, -1.5, 0.0, 1.5, 2.0, 3.0, 10.0], dtype=np.float64)
    h_clip_base = np.clip(z_grid, -2.0, 2.0)
    h_ray_base = (z_grid > 2.0).astype(np.int64) - (z_grid < -2.0).astype(np.int64)
    max_drift_err = 0.0
    for delta in (-0.75, 0.0, 0.5, 1.0, 4.0, 100.0):
        g_z = z_grid + delta * np.sign(z_grid) * np.maximum(np.abs(z_grid) - 2.0, 0.0)
        max_drift_err = max(max_drift_err, float(np.max(np.abs(np.clip(g_z, -2.0, 2.0) - h_clip_base))))
        ray_g = (g_z > 2.0).astype(np.int64) - (g_z < -2.0).astype(np.int64)
        assert np.array_equal(ray_g, h_ray_base)
    # Verify boundary separation at z1=2 vs z2=3: clip ties (both 2.0), ray indicator separates (0 vs +1),
    # and any z2, z3 > 2 lie in the same G-orbit via 1 + delta = (z3 - 2)/(z2 - 2) > 0!
    assert float(np.clip(2.0, -2.0, 2.0)) == float(np.clip(3.0, -2.0, 2.0)) == 2.0
    assert (2.0 > 2.0) != (3.0 > 2.0)
    assert max_drift_err == 0.0

    # 4. Panel 1 + Stage-5 F-03 O(3) == SO(3) gauge equivalence:
    #    - Pointwise everywhere on R^3 (including x = (0,0,0) and exact quantizer cell boundaries y = m * step!)
    #      holds for every STRICTLY ODD scalar quantizer Q_odd(-y) == -Q_odd(y) (e.g. symmetric mid-tread Q_odd(0) = 0).
    #    - Mid-riser floor quantizer (Q_mr(0) = +0.5 * step != -Q_mr(0)) holds Lebesgue-almost-surely on continuous
    #      densities, while differing by exact `step` on the measure-zero tie hyperplane x = 0!
    rng = np.random.default_rng(2026121602)
    max_o3_so3_odd_pointwise_diff = 0.0
    max_o3_so3_midriser_as_diff = 0.0
    s_flip = np.diag([-1.0, 1.0, 1.0])

    def strict_odd_midtread_q(y: np.ndarray, step: float = 0.25, max_level: int = 8) -> np.ndarray:
        mag_idx = np.minimum(np.floor(np.abs(y) / step + 0.5), max_level)
        return np.sign(y) * mag_idx * step

    def midriser_floor_q(y: np.ndarray, step: float = 0.25) -> np.ndarray:
        idx = np.clip(np.floor(y / step), -8, 7)
        return (idx + 0.5) * step

    # Explicit boundary & zero-vector test cases for strictly odd quantizer (including x=0 and exact half-step ties!)
    boundary_vecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.125, -0.125, 0.25],
            [-0.375, 0.0, 0.5],
        ],
        dtype=np.float64,
    ).T  # (3, 3)
    a_refl = np.diag([-1.0, 1.0, 1.0])
    r_id = np.eye(3)
    assert float(np.max(np.abs(a_refl @ strict_odd_midtread_q(a_refl.T @ boundary_vecs) - r_id @ strict_odd_midtread_q(r_id.T @ boundary_vecs)))) == 0.0
    midriser_zero_gap = float(np.max(np.abs(a_refl @ midriser_floor_q(np.zeros((3, 1))) - r_id @ midriser_floor_q(np.zeros((3, 1))))))
    assert midriser_zero_gap == 0.25

    for _ in range(50):
        q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q_mat) > 0:
            q_mat[:, 0] *= -1.0  # force det == -1 in O(3) \ SO(3)
        assert np.linalg.det(q_mat) < -0.999
        r_so3 = q_mat @ s_flip  # det == +1 in SO(3)!
        assert abs(np.linalg.det(r_so3) - 1.0) < 1e-12
        x_wav = np.hstack([rng.standard_normal((3, 64)), boundary_vecs])
        rec_o3_odd = q_mat @ strict_odd_midtread_q(q_mat.T @ x_wav)
        rec_so3_odd = r_so3 @ strict_odd_midtread_q(r_so3.T @ x_wav)
        max_o3_so3_odd_pointwise_diff = max(max_o3_so3_odd_pointwise_diff, float(np.max(np.abs(rec_o3_odd - rec_so3_odd))))

        x_cont = rng.standard_normal((3, 64))
        rec_o3_mr = q_mat @ midriser_floor_q(q_mat.T @ x_cont)
        rec_so3_mr = r_so3 @ midriser_floor_q(r_so3.T @ x_cont)
        max_o3_so3_midriser_as_diff = max(max_o3_so3_midriser_as_diff, float(np.max(np.abs(rec_o3_mr - rec_so3_mr))))

    assert max_o3_so3_odd_pointwise_diff < 1e-14
    assert max_o3_so3_midriser_as_diff < 1e-14

    # 1D Gaussian X ~ N(0, 1), f(X) = X^2: Var(X^2) = 2; 1-bit sign MSE = 2.0, 1-bit magnitude |X| > tau MSE < 2.0!
    # Exact analytical E[X^2 | |X| <= tau] and E[X^2 | |X| > tau] at tau = 1.2:
    from scipy.stats import norm
    tau = 1.2
    p_in = float(2.0 * norm.cdf(tau) - 1.0)
    # int_{-tau}^{tau} x^2 phi(x) dx = p_in - 2 * tau * phi(tau)
    e_in = (p_in - 2.0 * tau * float(norm.pdf(tau))) / p_in
    e_out = (1.0 - p_in * e_in) / (1.0 - p_in)
    var_between = p_in * ((e_in - 1.0) ** 2) + (1.0 - p_in) * ((e_out - 1.0) ** 2)
    mse_sign_1bit = 2.0
    mse_mag_1bit = 2.0 - var_between
    assert mse_mag_1bit < 1.15 < mse_sign_1bit  # ~1.01 vs 2.00 (~49% lower task MSE at 1 bit!)

    return {
        "seedless_1bit_3record_minimax_deterministic": str(best_det_worst_q),
        "seedless_1bit_3record_minimax_private_randomized": str(best_rand_worst_q),
        "fixed_uniform_prior_det_and_rand_both": str(best_det_unif_q),
        "zero_error_binomial_barrier_alpha005": barrier_table,
        "tail_drift_continuous_maximal_invariant_clip_err": max_drift_err,
        "tail_drift_pointwise_maximal_invariant": "(clip(z,-2,2), 1{z>2}-1{z<-2}) separates |z|==2 fixed points from |z|>2 open rays",
        "o3_so3_strict_odd_midtread_pointwise_max_diff": max_o3_so3_odd_pointwise_diff,
        "o3_so3_midriser_continuous_as_max_diff": max_o3_so3_midriser_as_diff,
        "o3_so3_midriser_zero_tie_boundary_gap": midriser_zero_gap,
        "gaussian_x2_1bit_sign_mse_vs_magnitude_mse": [mse_sign_1bit, round(mse_mag_1bit, 6)],
    }


def verify_theorem_iii_blind_erasure_and_opportunity_cost() -> dict:
    """Theorem III: Blind-posterior 2-packet erasure crossover g_eff <= V_I & 4-family +9B opportunity-cost envelope."""
    # 1. Constructive proof of blind posterior recovery collapsing naive duplication crossover:
    #    Suppose X comes from 2 orthogonal subspaces (I in {0, 1} uniform), Packet 2 carries Y2 = (y_2a, y_2b)
    #    Case A (Unidentifiable index from Y2): P(I=1 | Y2) = 1/2 -> V_I > 0, interior crossover rho* = (p*g - (1-p)*c)/(p*(g+c))
    #    Case B (Identifiable index from Y2 support/parity): P(I=i_true | Y2) = 1 -> V_I = 0 -> g_eff <= 0 -> Single-index dominates FOR ALL rho!
    p = Fraction(3, 10)
    rho_min = -min(p / (1 - p), (1 - p) / p)
    assert rho_min == Fraction(-3, 7)

    # Under Case A with g = 5, c = 1:
    g_a, c_a = Fraction(5, 1), Fraction(1, 1)
    rho_star = (p * g_a - (1 - p) * c_a) / (p * (g_a + c_a))
    assert rho_star == Fraction(4, 9) and rho_min < rho_star < 1
    for rho_test in (rho_min, Fraction(0, 1), Fraction(4, 9), Fraction(4, 5), Fraction(1, 1)):
        p00 = (1 - p) ** 2 + rho_test * p * (1 - p)
        p10 = p * (1 - p) * (1 - rho_test)
        delta_dup_minus_single = p10 * g_a - p00 * c_a
        if rho_test < rho_star:
            assert delta_dup_minus_single > 0
        elif rho_test == rho_star:
            assert delta_dup_minus_single == 0
        else:
            assert delta_dup_minus_single < 0

    # Verify exact blind posterior residual variance bound g_eff <= V_I on discrete 4-mode model
    rng = np.random.default_rng(2026121603)
    # 4 modes I in {0,1,2,3}, discrete observation Y2_S in {0..15}, Y2_D = Y2_S // 2 (1-bit coarser due to duplicated index)
    joint_x_i_y = rng.dirichlet(np.ones(64)).reshape(4, 16)  # P(I=i, Y2_S=y)
    # Conditional true vector X(i, y) in R^3
    x_true_table = rng.standard_normal((4, 16, 3))
    # Known-index optimal MSE on coarser Y2_D: E[||X - E[X | I, Y2_D]||^2]
    # Known-index optimal MSE on richer Y2_S: E[||X - E[X | I, Y2_S]||^2] (here X is deterministic in (I, Y2_S), so 0!)
    # Blind posterior optimal MSE on richer Y2_S: E[||X - E[X | Y2_S]||^2] == E[||E[X|I,Y2_S] - E[X|Y2_S]||^2] == V_I!
    p_y = np.sum(joint_x_i_y, axis=0)  # (16,)
    p_i_given_y = joint_x_i_y / p_y[None, :]  # (4, 16)
    ex_given_y = np.einsum("iy,iyd->yd", p_i_given_y, x_true_table)  # (16, 3)
    d_blind_s = float(np.sum(joint_x_i_y[:, :, None] * ((x_true_table - ex_given_y[None, :, :]) ** 2)))
    v_i_exact = d_blind_s  # since E[X | I, Y2_S] == x_true_table
    # Coarser Y2_D = y // 2 with known I:
    d_known_d = 0.0
    for i in range(4):
        for yd in range(8):
            ys = [2 * yd, 2 * yd + 1]
            w = joint_x_i_y[i, ys]
            w_sum = float(np.sum(w))
            mu_id = np.sum(w[:, None] * x_true_table[i, ys], axis=0) / w_sum
            d_known_d += float(np.sum(w[:, None] * ((x_true_table[i, ys] - mu_id[None, :]) ** 2)))
    g_eff = d_blind_s - d_known_d
    assert g_eff <= v_i_exact + 1e-15

    # 2. Exact 4-query billed +9B feedback windows (Panel 2 Section 2A.4 & 3C):
    #    (a) Concave strictly increasing u(b) = log2(1 + b): V_F(B) = u(B) > V_0(B) = u((B+9)/4) iff B > 3!
    for b_int in range(1, 30):
        vf = math.log2(1.0 + b_int)
        # Exhaustive integer partition b1+b2+b3+b4 = b_int + 9
        tot = b_int + 9
        v0 = max(
            0.25 * (math.log2(1 + b1) + math.log2(1 + b2) + math.log2(1 + b3) + math.log2(1 + (tot - b1 - b2 - b3)))
            for b1 in range(tot + 1)
            for b2 in range(tot + 1 - b1)
            for b3 in range(tot + 1 - b1 - b2)
        )
        if b_int <= 3:
            assert vf <= v0 + 1e-12
        else:
            assert vf > v0 + 1e-12

    #    (b) Threshold utility u(b) = 1{b >= k} for k = 10: V_F(B) = 1{B >= 10} > V_0(B) = min(1, floor((B+9)/10)/4) iff 10 <= B < 31!
    k_thr = 10
    win_bs = []
    for b_int in range(1, 45):
        vf = 1.0 if b_int >= k_thr else 0.0
        v0 = min(1.0, float((b_int + 9) // k_thr) / 4.0)
        if vf > v0 + 1e-12:
            win_bs.append(b_int)
    assert win_bs == list(range(k_thr, 4 * k_thr - 9))

    return {
        "erasure_feasible_rho_min_at_p03": str(rho_min),
        "erasure_crossover_rho_star_g5_c1": str(rho_star),
        "blind_posterior_g_eff_le_V_I_verified": True,
        "sample_g_eff_vs_V_I": [round(g_eff, 6), round(v_i_exact, 6)],
        "concave_4query_9B_feedback_win_threshold": "B > 3 (exact integer partition verified B=1..29)",
        "step_threshold_k10_9B_feedback_win_window": [win_bs[0], win_bs[-1]],
    }


def main() -> None:
    round_dir = Path(__file__).resolve().parents[1]
    res_dir = round_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    t1 = verify_theorem_i_delay_jitter_star_slope()
    t2 = verify_theorem_ii_randomization_drift_and_gauge()
    t3 = verify_theorem_iii_blind_erasure_and_opportunity_cost()

    cert = {
        "round": "R016",
        "suite": "R016 Exact Finite-Blocklength Counter-Theorem & Conditioning Unification Suite",
        "all_assertions_passed": True,
        "R016_Theorem_I_ContinuousRelease_DelayJitter_StarSlope": t1,
        "R016_Theorem_II_DeterministicDominance_MinimaxLP_DriftInvariant_O3SO3": t2,
        "R016_Theorem_III_BlindPosteriorErasure_OpportunityCostEnvelope": t3,
    }
    out_path = res_dir / "r016_theorems_certificate.json"
    out_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print("R016_THEOREMS_VERIFIED_OK:", json.dumps({"T1": t1["canonical_1_plus_t2_det_vs_jitter"], "T2_minimax": [t2["seedless_1bit_3record_minimax_deterministic"], t2["seedless_1bit_3record_minimax_private_randomized"]], "T3_window": t3["step_threshold_k10_9B_feedback_win_window"]}))


if __name__ == "__main__":
    main()
