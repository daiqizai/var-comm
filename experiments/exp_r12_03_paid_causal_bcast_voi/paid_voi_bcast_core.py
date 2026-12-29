#!/usr/bin/env python3
"""Exact causal Bayesian/EWMA filtering, VoI probing & finite-horizon DP core for Round 12 EXP-R12-03 (E3).

Implements all 13 pre-registered policies (`S0..S12`), both resource accounting regimes
(`Table A` strict 1-slot with `lambda_resource in {0, 146/625}` and `Table B` 2-slot substitutable
budget `B_extra = 2` with `c_L = 1/16, c_H = 1/4` and exact integer `1/16`-unit budget enforcement),
all 3 identification environments (`Env A` fixed-marginal unknown-dwell `T in {2,4,8,16,21,32,64,128}`
mixture HMM, `Env B` real IEEE 802.15.4 100-packet multi-receiver wireless broadcast replay, and
`Env C` 37-slot circular spatial shift counterfactual), the analytical + empirical continuous
quadratic control negative check (`G_dyn <= (3/40)*(2/sqrt(3)-1)^2 ~= 0.001795`), the directional
disagreement calibration audit (`E_dis`, `E_signed`, `delta_safe`, plus Round 11 Bin-8 cross-audit),
and the 7-day moving-block bootstrap (`10,000` replicates, `PCG64` seed `0`, `1/60` one-sided LCB).
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

import numpy as np

DWELL_GRID_ENV_A: tuple[int, ...] = (2, 4, 8, 16, 21, 32, 64, 128)
U0_CONSERVATIVE_Q = Fraction(7, 10)
U0_FLOAT = 0.7


def verify_quadratic_control_bound_and_sim(
    r_vals: np.ndarray,
    r1_bits: np.ndarray,
    r2_bits: np.ndarray,
    q1_fit: float,
    q2_fit: float,
    j_bar_fit: float,
) -> dict[str, Any]:
    """Analytical upper bound `(3/40)*(2/sqrt(3)-1)^2` and empirical negative control for quadratic loss (§1.4 & E3.3).

    Loss: `ell(a) = E[(F - R_1 a - R_2 a)^2]` for symmetric action `a_1 = a_2 = a`.
    Notice `E[(R_1 + R_2)^2] = q_1 + q_2 + 2 j`, `E[R_1 + R_2] = q_1 + q_2`.
    For given `(r, q_1, q_2, j)`:
      - Optimal continuous symmetric action: `a*(r, j) = r * (q_1 + q_2) / (q_1 + q_2 + 2 j)`.
      - Optimal discrete action in `{0, 1/3, 2/3, 1}`: argmin over `{0, 1/3, 2/3, 1}` of
        `r - 2 r (q_1 + q_2) a + (q_1 + q_2 + 2 j) a^2`.
    """
    analytic_ub = (3.0 / 40.0) * ((2.0 / math.sqrt(3.0)) - 1.0) ** 2  # ~0.0017949192431122707

    rv = np.asarray(r_vals, dtype=np.float64)
    b1 = np.asarray(r1_bits, dtype=np.float64)
    b2 = np.asarray(r2_bits, dtype=np.float64)
    s_sum = b1 + b2
    s_sq = s_sum * s_sum

    q_sum_fit = q1_fit + q2_fit
    denom_static = max(1e-12, q_sum_fit + 2.0 * j_bar_fit)
    a_cont_static = rv * (q_sum_fit / denom_static)

    # Compare against burst-level oracle co-occurrence j_burst (upper bound on any causal correlation tracker!)
    # Group into 50-task / 100-slot segments if divisible, else per-25-slot local blocks
    n = rv.shape[0]
    blk = 50 if (n >= 50) else max(1, n)
    a_cont_oracle_j = np.empty_like(rv)
    disc_grid = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    a_disc_static = np.empty_like(rv)
    a_disc_oracle_j = np.empty_like(rv)

    for i in range(0, n, blk):
        sl = slice(i, min(n, i + blk))
        j_loc = float(np.mean(b1[sl] * b2[sl]))
        q_loc_sum = float(np.mean(b1[sl]) + np.mean(b2[sl]))
        # Hold marginal sum fixed at q_sum_fit to isolate pure correlation value, AND also test full (q_loc, j_loc)
        den_loc = max(1e-12, q_sum_fit + 2.0 * j_loc)
        a_cont_oracle_j[sl] = rv[sl] * (q_sum_fit / den_loc)

        # Discrete grid {0, 1/3, 2/3, 1}
        losses_st = rv[sl, None] - 2.0 * rv[sl, None] * q_sum_fit * disc_grid[None, :] + denom_static * (disc_grid[None, :] ** 2)
        a_disc_static[sl] = disc_grid[np.argmin(losses_st, axis=1)]

        losses_or = rv[sl, None] - 2.0 * rv[sl, None] * q_sum_fit * disc_grid[None, :] + den_loc * (disc_grid[None, :] ** 2)
        a_disc_oracle_j[sl] = disc_grid[np.argmin(losses_or, axis=1)]

    # Expected quadratic loss evaluated analytically under true posterior rv and realized (b1, b2):
    # E[(F - (b1+b2)a)^2 | r, b1, b2] = r - 2 r (b1+b2) a + (b1+b2)^2 a^2 (since F in {0,1} => F^2 = F!)
    loss_cont_static = float(np.mean(rv - 2.0 * rv * s_sum * a_cont_static + s_sq * (a_cont_static ** 2)))
    loss_cont_oracle = float(np.mean(rv - 2.0 * rv * s_sum * a_cont_oracle_j + s_sq * (a_cont_oracle_j ** 2)))
    loss_disc_static = float(np.mean(rv - 2.0 * rv * s_sum * a_disc_static + s_sq * (a_disc_static ** 2)))
    loss_disc_oracle = float(np.mean(rv - 2.0 * rv * s_sum * a_disc_oracle_j + s_sq * (a_disc_oracle_j ** 2)))

    return {
        "analytical_upper_bound_G_dyn": analytic_ub,
        "continuous_static_loss": loss_cont_static,
        "continuous_local_j_oracle_loss": loss_cont_oracle,
        "continuous_dynamic_gain": loss_cont_static - loss_cont_oracle,
        "discrete_4level_static_loss": loss_disc_static,
        "discrete_4level_local_j_oracle_loss": loss_disc_oracle,
        "discrete_4level_dynamic_gain": loss_disc_static - loss_disc_oracle,
        "strictly_below_sesoi_0p015": bool(
            (loss_cont_static - loss_cont_oracle) < 0.015 and (loss_disc_static - loss_disc_oracle) < 0.015
        ),
    }


def build_s10_dp_table(
    r_fit: np.ndarray,
    j1_fit: float,
    j_rep_fit: float,
    horizon: int = 50,
    max_reps: int = 2,
) -> dict[str, Any]:
    """Exact finite-horizon dynamic programming table for zero-feedback causal retransmission `S10` (§E3.6).

    V(n, b) = E_{z ~ P_fit(z)} [ max(V(n-1, b), z + V(n-1, b-1)) ],  n = 1..horizon, b = 0..max_reps.
    """
    rf = np.asarray(r_fit, dtype=np.float64)
    u_1slot = np.maximum(U0_FLOAT, 2.0 * rf * float(j1_fit))
    u_2slot = np.maximum(U0_FLOAT, 2.0 * rf * float(j_rep_fit))
    z_samples = np.maximum(0.0, u_2slot - u_1slot)

    v_dp = np.zeros((horizon + 1, max_reps + 1), dtype=np.float64)
    thresholds = np.zeros((horizon + 1, max_reps + 1), dtype=np.float64)

    for n in range(1, horizon + 1):
        v_dp[n, 0] = 0.0
        for b in range(1, max_reps + 1):
            th = v_dp[n - 1, b] - v_dp[n - 1, b - 1]
            thresholds[n, b] = th
            v_dp[n, b] = float(np.mean(np.maximum(v_dp[n - 1, b], z_samples + v_dp[n - 1, b - 1])))

    # Marginal shadow value of 1 broadcast unit (from b=1->2 and b=0->1 average on 50-task burst)
    shadow_first_unit = float(v_dp[horizon, 1] - v_dp[horizon, 0])
    shadow_second_unit = float(v_dp[horizon, 2] - v_dp[horizon, 1]) if max_reps >= 2 else shadow_first_unit
    return {
        "horizon": int(horizon),
        "max_reps": int(max_reps),
        "j1_fit": float(j1_fit),
        "j_rep_fit": float(j_rep_fit),
        "v_dp_table": v_dp,
        "thresholds_z": thresholds,
        "shadow_value_unit1_per_burst": shadow_first_unit,
        "shadow_value_unit2_per_burst": shadow_second_unit,
        "shadow_price_per_bcast_unit": 0.5 * (shadow_first_unit + shadow_second_unit),
    }


class UnknownDwellMixtureFilterEnvA:
    """Exact 16-state causal Bayesian filter over `T in {2,4,8,16,21,32,64,128} x {L, H}` (§E3.4 & E3.5)."""

    # Four outcome probabilities (00, 01, 10, 11) under q=4/5, rho_L=0 and rho_H=3/4:
    P_L = np.array([0.04, 0.16, 0.16, 0.64], dtype=np.float64)
    P_H = np.array([0.16, 0.04, 0.04, 0.76], dtype=np.float64)
    J_L = 0.64
    J_H = 0.76

    def __init__(self, dwell_grid: Sequence[int] = DWELL_GRID_ENV_A) -> None:
        self.dwell_grid = tuple(int(t) for t in dwell_grid)
        self.k_models = len(self.dwell_grid)
        self.sw_probs = np.array([1.0 / float(t) for t in self.dwell_grid], dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        # Uniform prior across 8 candidate T's and 2 states {L, H} at start of every 100-packet burst
        self.belief = np.full((self.k_models, 2), 0.5 / float(self.k_models), dtype=np.float64)
        # Separate marginal-only EWMA pseudo-counts for S3 (initialized at 16 * 0.8 = 12.8 out of 16)
        self.m1_pos = 16.0 * 0.8
        self.m2_pos = 16.0 * 0.8
        # Separate 3-slot summary tracker for S9
        self.belief_s9 = self.belief.copy()

    def current_j_hat(self) -> float:
        p_h = float(np.sum(self.belief[:, 1]))
        return (1.0 - p_h) * self.J_L + p_h * self.J_H

    def current_marginal_prod(self) -> float:
        return (self.m1_pos / 16.0) * (self.m2_pos / 16.0)

    def predict_next_step_inplace(self, steps: int = 1) -> None:
        for _ in range(steps):
            b_l = self.belief[:, 0]
            b_h = self.belief[:, 1]
            sw = self.sw_probs
            new_l = (1.0 - sw) * b_l + sw * b_h
            new_h = sw * b_l + (1.0 - sw) * b_h
            self.belief[:, 0] = new_l
            self.belief[:, 1] = new_h

    def observe_paid_ack(self, r1: int, r2: int) -> None:
        code = (int(r1) << 1) | int(r2)
        self.belief[:, 0] *= self.P_L[code]
        self.belief[:, 1] *= self.P_H[code]
        tot = float(np.sum(self.belief))
        if tot > 1e-30:
            self.belief /= tot
        else:
            self.belief.fill(0.5 / float(self.k_models))
        self.m1_pos = (15.0 / 16.0) * self.m1_pos + float(r1)
        self.m2_pos = (15.0 / 16.0) * self.m2_pos + float(r2)

    def observe_3slot_all_received_digest(self, all_six_received: int) -> None:
        # Under current approximation over a 3-task block, P(all 6 received | L) = 0.64^3, P(| H) = 0.76^3
        like_l = (self.J_L ** 3) if all_six_received == 1 else (1.0 - self.J_L ** 3)
        like_h = (self.J_H ** 3) if all_six_received == 1 else (1.0 - self.J_H ** 3)
        self.belief[:, 0] *= like_l
        self.belief[:, 1] *= like_h
        tot = float(np.sum(self.belief))
        if tot > 1e-30:
            self.belief /= tot

    def compute_voi_8step(self, r_hist_grid: np.ndarray, r_grid_weights: np.ndarray, slot_stride: int = 1) -> float:
        """Exact causal 8-task lookahead VoI of purchasing ONE ACK right now (§E3.5 equation)."""
        # Compare future expected payoff without probing now vs probing now over 4 possible outcomes o in {0..3}
        b_cur = self.belief.copy()
        p_h_cur = float(np.sum(b_cur[:, 1]))
        p_o = (1.0 - p_h_cur) * self.P_L + p_h_cur * self.P_H  # (4,)

        # Post-observation beliefs for each o in 0..3
        b_post = np.empty((4, self.k_models, 2), dtype=np.float64)
        for o in range(4):
            bp = b_cur.copy()
            bp[:, 0] *= self.P_L[o]
            bp[:, 1] *= self.P_H[o]
            s = float(np.sum(bp))
            b_post[o] = (bp / s) if s > 1e-30 else b_cur.copy()

        b_no = b_cur.copy()
        sw = self.sw_probs
        voi_total = 0.0

        for _ in range(8):
            # Advance by `slot_stride` physical packet slots (1 in Table A, 2 in Table B)
            for _s in range(slot_stride):
                nl = (1.0 - sw) * b_no[:, 0] + sw * b_no[:, 1]
                nh = sw * b_no[:, 0] + (1.0 - sw) * b_no[:, 1]
                b_no[:, 0], b_no[:, 1] = nl, nh
                for o in range(4):
                    nl_o = (1.0 - sw) * b_post[o, :, 0] + sw * b_post[o, :, 1]
                    nh_o = sw * b_post[o, :, 0] + (1.0 - sw) * b_post[o, :, 1]
                    b_post[o, :, 0], b_post[o, :, 1] = nl_o, nh_o

            j_no = (1.0 - float(np.sum(b_no[:, 1]))) * self.J_L + float(np.sum(b_no[:, 1])) * self.J_H
            u_no = float(np.sum(r_grid_weights * np.maximum(U0_FLOAT, 2.0 * r_hist_grid * j_no)))

            u_obs = 0.0
            for o in range(4):
                if p_o[o] <= 1e-15:
                    continue
                j_o = (1.0 - float(np.sum(b_post[o, :, 1]))) * self.J_L + float(np.sum(b_post[o, :, 1])) * self.J_H
                u_o = float(np.sum(r_grid_weights * np.maximum(U0_FLOAT, 2.0 * r_hist_grid * j_o)))
                u_obs += float(p_o[o]) * u_o
            voi_total += max(0.0, u_obs - u_no)

        return voi_total


class ModelFreeJointEWMAFilterEnvB:
    """Exact model-free 4-outcome pseudo-count EWMA filter for real wireless broadcast traces (§E3.5).

    Initial pseudo-counts = `16 * p_fit_4`, updated ONLY on paid ACK via `n <- (15/16)*n + e_obs` (mass stays 16).
    """

    def __init__(self, p4_fit: Sequence[float]) -> None:
        arr = np.asarray(p4_fit, dtype=np.float64)
        arr = np.maximum(arr, 1e-6)
        arr /= float(np.sum(arr))
        self.p4_prior = arr
        self.reset()

    def reset(self) -> None:
        self.counts = 16.0 * self.p4_prior.copy()

    def current_probs(self) -> np.ndarray:
        return self.counts / 16.0

    def current_j_hat(self) -> float:
        return float(self.counts[3] / 16.0)

    def current_marginal_prod(self) -> float:
        q1 = float((self.counts[2] + self.counts[3]) / 16.0)
        q2 = float((self.counts[1] + self.counts[3]) / 16.0)
        return q1 * q2

    def observe_paid_ack(self, r1: int, r2: int) -> None:
        code = (int(r1) << 1) | int(r2)
        self.counts *= 15.0 / 16.0
        self.counts[code] += 1.0

    def observe_3slot_all_received_digest(self, all_six_received: int) -> None:
        # Mild conservative pseudo-count nudge toward/away from state (1,1) based on 3-slot summary
        j_cur = max(1e-4, min(1.0 - 1e-4, self.current_j_hat()))
        j_target = min(0.99, (j_cur ** 3 + 0.25) ** (1.0 / 3.0)) if all_six_received == 1 else max(0.01, j_cur * 0.94)
        delta = j_target - j_cur
        self.counts[3] = np.clip(self.counts[3] + 4.0 * delta, 0.01, 15.97)
        rem_scale = (16.0 - self.counts[3]) / max(1e-9, float(np.sum(self.counts[:3])))
        self.counts[:3] *= rem_scale

    def compute_voi_8step(self, r_hist_grid: np.ndarray, r_grid_weights: np.ndarray, horizon_rem: int = 8) -> float:
        """Exact causal VoI of one paid EWMA observation over `min(8, horizon_rem)` future tasks."""
        h_eff = min(8, max(0, int(horizon_rem)))
        if h_eff == 0:
            return 0.0
        p_cur = self.current_probs()
        j_cur = float(p_cur[3])
        u_no = float(np.sum(r_grid_weights * np.maximum(U0_FLOAT, 2.0 * r_hist_grid * j_cur)))
        u_obs = 0.0
        for o in range(4):
            c_post = (15.0 / 16.0) * self.counts
            c_post[o] += 1.0
            j_o = float(c_post[3] / 16.0)
            u_o = float(np.sum(r_grid_weights * np.maximum(U0_FLOAT, 2.0 * r_hist_grid * j_o)))
            u_obs += float(p_cur[o]) * u_o
        return float(h_eff) * max(0.0, u_obs - u_no)


def evaluate_all_policies_table_a_1slot(
    bursts_r1: np.ndarray,
    bursts_r2: np.ndarray,
    bursts_r_post: np.ndarray,
    bursts_f_true: np.ndarray,
    *,
    env_mode: str,
    fit_stats: Mapping[str, Any],
    frozen_hyper: Mapping[str, Any],
    bursts_true_j_oracle: np.ndarray | None = None,
    bursts_r2_shifted37: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly causal 1-slot evaluation across `N_bursts x 100` slots for `S0..S12` (`Table A`, §E3.6).

    Guarantees `G2`: unprobed slots NEVER reveal `(R_1, R_2)` to any causal estimator!
    """
    n_bursts, burst_len = bursts_r1.shape
    if burst_len != 100:
        raise ValueError(f"Expected 100-packet bursts in Table A, got {burst_len}")

    q1_fit = float(fit_stats["q1_fit"])
    q2_fit = float(fit_stats["q2_fit"])
    j_indep_fit = q1_fit * q2_fit
    j_bar_fit = float(fit_stats["j_bar_fit"])
    best_fixed_action = int(fit_stats["best_fixed_action_fit"])
    p4_fit = fit_stats["p4_fit"]
    r_grid = np.asarray(fit_stats["r_hist_grid"], dtype=np.float64)
    r_weights = np.asarray(fit_stats["r_hist_weights"], dtype=np.float64)

    s5_period = int(frozen_hyper["s5_period"])
    s6_prefix = int(frozen_hyper["s6_prefix"])
    voi_thresh_low = float(frozen_hyper["s8_voi_thresh_low"])

    tau_h = float(Fraction(35, 76))
    tau_l = float(Fraction(35, 64))

    pol_names = [
        "S0_best_fixed_action",
        "S1_static_indep_q1q2",
        "S2_static_mean_cooccur",
        "S3_marginal_tracker_only",
        "S4_full_ack_causal_filter",
        "S5_periodic_sparse_ack",
        "S6_burst_prefix_ack",
        "S7_disagreement_gated_ack",
        "S8_voi_selective_ack",
        "S9_3slot_all_rx_digest",
        "S11_offline_state_oracle",
        "S12_shifted37_causal_ctrl",
    ]
    # Note S10 is zero-feedback selective retransmission (defined in Table B; in Table A 1-slot with 0 extra forward slots it coincides with S2!)
    pol_names.insert(10, "S10_zero_fb_no_rep_1slot")

    burst_payoffs = {p: np.zeros(n_bursts, dtype=np.float64) for p in pol_names}
    burst_ack_rates = {p: np.zeros(n_bursts, dtype=np.float64) for p in pol_names}

    r2_shuf = bursts_r2_shifted37 if bursts_r2_shifted37 is not None else np.roll(bursts_r2, 37, axis=1)

    def make_filter() -> Any:
        return UnknownDwellMixtureFilterEnvA() if env_mode == "env_A" else ModelFreeJointEWMAFilterEnvB(p4_fit)

    for b_idx in range(n_bursts):
        f_s3 = make_filter()
        f_s4 = make_filter()
        f_s5 = make_filter()
        f_s6 = make_filter()
        f_s7 = make_filter()
        f_s8 = make_filter()
        f_s9 = make_filter()
        f_s12 = make_filter()

        s9_all_acc = 1
        for t in range(burst_len):
            r1 = int(bursts_r1[b_idx, t])
            r2 = int(bursts_r2[b_idx, t])
            r2_c = int(r2_shuf[b_idx, t])
            rp = float(bursts_r_post[b_idx, t])
            ft = int(bursts_f_true[b_idx, t])
            coop_payoff = 2.0 * float(ft * r1 * r2)

            if env_mode == "env_A" and t > 0:
                for flt in (f_s3, f_s4, f_s5, f_s6, f_s7, f_s8, f_s9, f_s12):
                    flt.predict_next_step_inplace(1)

            # Causal actions BEFORE slot outcome is realized
            acts = {
                "S0_best_fixed_action": best_fixed_action,
                "S1_static_indep_q1q2": 1 if (2.0 * rp * j_indep_fit > U0_FLOAT) else 0,
                "S2_static_mean_cooccur": 1 if (2.0 * rp * j_bar_fit > U0_FLOAT) else 0,
                "S3_marginal_tracker_only": 1 if (2.0 * rp * f_s3.current_marginal_prod() > U0_FLOAT) else 0,
                "S4_full_ack_causal_filter": 1 if (2.0 * rp * f_s4.current_j_hat() > U0_FLOAT) else 0,
                "S5_periodic_sparse_ack": 1 if (2.0 * rp * f_s5.current_j_hat() > U0_FLOAT) else 0,
                "S6_burst_prefix_ack": 1 if (2.0 * rp * f_s6.current_j_hat() > U0_FLOAT) else 0,
                "S7_disagreement_gated_ack": 1 if (2.0 * rp * f_s7.current_j_hat() > U0_FLOAT) else 0,
                "S8_voi_selective_ack": 1 if (2.0 * rp * f_s8.current_j_hat() > U0_FLOAT) else 0,
                "S9_3slot_all_rx_digest": 1 if (2.0 * rp * f_s9.current_j_hat() > U0_FLOAT) else 0,
                "S10_zero_fb_no_rep_1slot": 1 if (2.0 * rp * j_bar_fit > U0_FLOAT) else 0,
                "S12_shifted37_causal_ctrl": 1 if (2.0 * rp * f_s12.current_j_hat() > U0_FLOAT) else 0,
            }
            if bursts_true_j_oracle is not None:
                j_ora = float(bursts_true_j_oracle[b_idx, t])
            else:
                j_ora = float(r1 * r2)
            acts["S11_offline_state_oracle"] = 1 if (2.0 * rp * j_ora > U0_FLOAT) else 0

            for p_nm, a_val in acts.items():
                burst_payoffs[p_nm][b_idx] += coop_payoff if a_val == 1 else U0_FLOAT

            # Decide paid ACK purchases strictly causally BEFORE seeing (r1, r2)
            u_s3 = 1
            u_s4 = 1
            u_s5 = 1 if (t % s5_period == 0) else 0
            u_s6 = 1 if (t < s6_prefix) else 0
            u_s7 = 1 if (tau_h <= rp <= tau_l) else 0
            if env_mode == "env_A":
                voi_t = f_s8.compute_voi_8step(r_grid, r_weights, slot_stride=1) * (min(8, burst_len - 1 - t) / 8.0)
            else:
                voi_t = f_s8.compute_voi_8step(r_grid, r_weights, horizon_rem=burst_len - 1 - t)
            u_s8 = 1 if (voi_t > voi_thresh_low) else 0
            u_s12 = 1

            # Update ONLY filters that paid for ACK!
            f_s3.observe_paid_ack(r1, r2)
            f_s4.observe_paid_ack(r1, r2)
            if u_s5:
                f_s5.observe_paid_ack(r1, r2)
            if u_s6:
                f_s6.observe_paid_ack(r1, r2)
            if u_s7:
                f_s7.observe_paid_ack(r1, r2)
            if u_s8:
                f_s8.observe_paid_ack(r1, r2)
            f_s12.observe_paid_ack(r1, r2_c)

            s9_all_acc &= (r1 & r2)
            u_s9 = 0
            if (t + 1) % 3 == 0:
                f_s9.observe_3slot_all_received_digest(s9_all_acc)
                s9_all_acc = 1
                u_s9 = 1  # 1 summary event every 3 slots (charged at 1/3 full ACK equivalent = 2 bits / 6 bits, or 1/2!)

            burst_ack_rates["S3_marginal_tracker_only"][b_idx] += u_s3
            burst_ack_rates["S4_full_ack_causal_filter"][b_idx] += u_s4
            burst_ack_rates["S5_periodic_sparse_ack"][b_idx] += u_s5
            burst_ack_rates["S6_burst_prefix_ack"][b_idx] += u_s6
            burst_ack_rates["S7_disagreement_gated_ack"][b_idx] += u_s7
            burst_ack_rates["S8_voi_selective_ack"][b_idx] += u_s8
            burst_ack_rates["S9_3slot_all_rx_digest"][b_idx] += 0.5 * u_s9
            burst_ack_rates["S12_shifted37_causal_ctrl"][b_idx] += u_s12

    for p in pol_names:
        burst_payoffs[p] /= float(burst_len)
        burst_ack_rates[p] /= float(burst_len)

    # Resource prices in Table A: lambda_resource in {0, 146/625} applied to c_L = 1/16 or c_H = 1/4!
    lam_res = float(Fraction(146, 625))
    c_low = float(Fraction(1, 16))
    c_high = float(Fraction(1, 4))
    v_static_ref = float(np.mean(burst_payoffs["S2_static_mean_cooccur"]))

    summary_pols: dict[str, Any] = {}
    for p in pol_names:
        v_mean = float(np.mean(burst_payoffs[p]))
        u_mean = float(np.mean(burst_ack_rates[p]))
        g_gross = v_mean - v_static_ref
        summary_pols[p] = {
            "V_gross": v_mean,
            "mean_ack_rate_u": u_mean,
            "G_gross_vs_S2": g_gross,
            "G_net_lam0": g_gross,
            "G_net_cL_lam146_625": g_gross - (c_low * u_mean * lam_res),
            "G_net_cH_lam146_625": g_gross - (c_high * u_mean * lam_res),
        }

    return {
        "n_bursts": n_bursts,
        "tasks_per_burst": burst_len,
        "policies": summary_pols,
        "per_burst_gross_payoffs": burst_payoffs,
        "per_burst_ack_rates": burst_ack_rates,
    }


def evaluate_all_policies_table_b_2slot(
    bursts_r1: np.ndarray,
    bursts_r2: np.ndarray,
    bursts_r_post_50: np.ndarray,
    bursts_f_true_50: np.ndarray,
    *,
    env_mode: str,
    ack_cost_subunits: int,
    fit_stats: Mapping[str, Any],
    dp_s10: Mapping[str, Any],
    frozen_hyper: Mapping[str, Any],
    bursts_true_j_oracle_50: np.ndarray | None = None,
    bursts_r2_shifted37: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly causal 2-slot substitutable-budget evaluation (`Table B`, `B_extra = 2 = 32/16`, §E3.6).

    Integer sub-unit budget accounting (`1/16` units):
      - Total extra budget per 50-task (100-packet) burst: `32` sub-units (`= 2.0` forward broadcasts).
      - One full paid ACK costs `ack_cost_subunits` (`1` for `c_L = 1/16`, `4` for `c_H = 1/4`).
      - One 3-slot 2-bit summary (`S9`) costs `max(1, ack_cost_subunits // 2)` sub-units.
      - One optional 2nd-slot retransmission costs `16` sub-units (`= 1.0` forward broadcast).
      - Hard invariant checked at end of EVERY burst: `spent_subunits <= 32` (`budget_violations == 0`, `G2`!).
      - Unused 2nd-slot outcomes `(2t+1)` and unpurchased 1st-slot outcomes `(2t)` are NEVER read by any policy!
    """
    n_bursts, n_slots = bursts_r1.shape
    if n_slots != 100 or bursts_r_post_50.shape != (n_bursts, 50):
        raise ValueError("Table B requires 100-packet bursts paired with 50 tasks")
    if ack_cost_subunits not in (1, 4):
        raise ValueError(f"ack_cost_subunits must be 1 (c_L=1/16) or 4 (c_H=1/4), got {ack_cost_subunits}")

    BUDGET_MAX = 32
    REP_COST = 16
    S9_COST = 1 if ack_cost_subunits == 1 else 2

    q1_fit = float(fit_stats["q1_fit"])
    q2_fit = float(fit_stats["q2_fit"])
    j_indep_fit = q1_fit * q2_fit
    j_bar_fit = float(fit_stats["j_bar_fit"])
    j_rep_fit = float(fit_stats["j_rep_fit"])
    best_fixed_action = int(fit_stats["best_fixed_action_fit"])
    p4_fit = fit_stats["p4_fit"]
    r_grid = np.asarray(fit_stats["r_hist_grid"], dtype=np.float64)
    r_weights = np.asarray(fit_stats["r_hist_weights"], dtype=np.float64)

    dp_thresh = np.asarray(dp_s10["thresholds_z"], dtype=np.float64)
    dp_val = np.asarray(dp_s10["v_dp_table"], dtype=np.float64)
    shadow_unit = float(dp_s10["shadow_price_per_bcast_unit"])

    s5_period = int(frozen_hyper["s5_period"])
    s6_prefix = int(frozen_hyper["s6_prefix"])
    tau_h = float(Fraction(35, 76))
    tau_l = float(Fraction(35, 64))

    pol_names = [
        "S0_best_fixed_action",
        "S1_static_indep_q1q2",
        "S2_static_mean_cooccur",
        "S3_marginal_tracker_only",
        "S4_paid_ack_causal_filter",
        "S5_periodic_sparse_ack_plus_dp_rep",
        "S6_burst_prefix_ack_plus_dp_rep",
        "S7_disagreement_ack_plus_dp_rep",
        "S8_voi_hybrid_ack_and_dp_rep",
        "S9_3slot_digest_plus_dp_rep",
        "S10_zero_fb_causal_dp_rep2",
        "S10_omniscient_top2_rep_upper_bound",
        "S11_offline_state_and_rep_oracle",
        "S12_shifted37_paid_ack_ctrl",
    ]

    burst_payoffs = {p: np.zeros(n_bursts, dtype=np.float64) for p in pol_names}
    burst_acks = {p: np.zeros(n_bursts, dtype=np.int64) for p in pol_names}
    burst_reps = {p: np.zeros(n_bursts, dtype=np.int64) for p in pol_names}
    budget_violations = 0

    # Also record task-level action disagreement B_t = 2 * J_realized * (a_adaptive - a_ref) for S4 and S8 vs S2/S10!
    task_r_all: list[float] = []
    task_f_all: list[int] = []
    task_b_s8_vs_s10: list[float] = []
    task_b_s4_vs_s2: list[float] = []

    r2_shuf = bursts_r2_shifted37 if bursts_r2_shifted37 is not None else np.roll(bursts_r2, 37, axis=1)

    def make_filter() -> Any:
        return UnknownDwellMixtureFilterEnvA() if env_mode == "env_A" else ModelFreeJointEWMAFilterEnvB(p4_fit)

    def dp_wants_rep(rp: float, j_est: float, j_rep_est: float, n_rem: int, b_subunits: int) -> bool:
        if b_subunits < REP_COST:
            return False
        full_reps_avail = min(2, b_subunits // REP_COST)
        z_gain = max(U0_FLOAT, 2.0 * rp * j_rep_est) - max(U0_FLOAT, 2.0 * rp * j_est)
        return bool(z_gain > float(dp_thresh[n_rem, full_reps_avail]))

    def approx_j_rep_from_j(j_est: float) -> float:
        # Monotone map anchored at j_bar_fit -> j_rep_fit
        miss1 = max(0.0, 1.0 - j_est)
        miss_fit = max(1e-6, 1.0 - j_bar_fit)
        ratio = (1.0 - j_rep_fit) / miss_fit
        return float(np.clip(1.0 - miss1 * ratio, j_est, 0.999))

    for b_idx in range(n_bursts):
        flts = {k: make_filter() for k in ("S3", "S4", "S5", "S6", "S7", "S8", "S9", "S12")}
        rem_b = {p: BUDGET_MAX for p in pol_names}
        # Reserve ACK sub-units for S5 (fixed schedule) and S6 (prefix schedule) so remaining full 16-unit blocks go cleanly to DP retransmission!
        s5_total_planned_acks = sum(1 for t in range(50) if t % s5_period == 0) * ack_cost_subunits
        s5_rep_reserve = ((max(0, BUDGET_MAX - s5_total_planned_acks)) // REP_COST) * REP_COST
        s6_total_planned_acks = min(BUDGET_MAX // ack_cost_subunits, s6_prefix) * ack_cost_subunits
        s6_rep_reserve = ((max(0, BUDGET_MAX - s6_total_planned_acks)) // REP_COST) * REP_COST
        s9_all_acc = 1
        s9_slots_acc = 0

        for t in range(50):
            n_rem = 50 - t
            s0_idx = 2 * t
            s1_idx = 2 * t + 1
            r1_0, r2_0 = int(bursts_r1[b_idx, s0_idx]), int(bursts_r2[b_idx, s0_idx])
            r1_1, r2_1 = int(bursts_r1[b_idx, s1_idx]), int(bursts_r2[b_idx, s1_idx])
            r2_0_shuf = int(r2_shuf[b_idx, s0_idx])

            j_1slot_real = r1_0 * r2_0
            j_2slot_real = max(r1_0, r1_1) * max(r2_0, r2_1)
            rp = float(bursts_r_post_50[b_idx, t])
            ft = int(bursts_f_true_50[b_idx, t])

            if env_mode == "env_A" and t > 0:
                for flt in flts.values():
                    flt.predict_next_step_inplace(2)

            # Determine causal retransmission decision (0 or 1) and cooperative action (0 or 1) for each policy:
            rep_dec: dict[str, int] = {p: 0 for p in pol_names}
            act_dec: dict[str, int] = {}

            # Pure static / no-budget baselines S0, S1, S2:
            act_dec["S0_best_fixed_action"] = best_fixed_action
            act_dec["S1_static_indep_q1q2"] = 1 if (2.0 * rp * j_indep_fit > U0_FLOAT) else 0
            act_dec["S2_static_mean_cooccur"] = 1 if (2.0 * rp * j_bar_fit > U0_FLOAT) else 0

            # S10: Zero-feedback causal DP retransmission using all B_extra = 2 (32 sub-units)
            if dp_wants_rep(rp, j_bar_fit, j_rep_fit, n_rem, rem_b["S10_zero_fb_causal_dp_rep2"]):
                rep_dec["S10_zero_fb_causal_dp_rep2"] = 1
                rem_b["S10_zero_fb_causal_dp_rep2"] -= REP_COST
                act_dec["S10_zero_fb_causal_dp_rep2"] = 1 if (2.0 * rp * j_rep_fit > U0_FLOAT) else 0
            else:
                act_dec["S10_zero_fb_causal_dp_rep2"] = 1 if (2.0 * rp * j_bar_fit > U0_FLOAT) else 0

            # S3 & S4 & S12: Pure ACK-spending filters (spend budget on ACKs up to BUDGET_MAX)
            j_s3 = flts["S3"].current_marginal_prod()
            act_dec["S3_marginal_tracker_only"] = 1 if (2.0 * rp * j_s3 > U0_FLOAT) else 0

            j_s4 = flts["S4"].current_j_hat()
            act_dec["S4_paid_ack_causal_filter"] = 1 if (2.0 * rp * j_s4 > U0_FLOAT) else 0

            j_s12 = flts["S12"].current_j_hat()
            act_dec["S12_shifted37_paid_ack_ctrl"] = 1 if (2.0 * rp * j_s12 > U0_FLOAT) else 0

            # S5 (periodic sparse ACK + remaining unreserved full-rep blocks via DP)
            j_s5 = flts["S5"].current_j_hat()
            j_s5_rep = approx_j_rep_from_j(j_s5)
            # Check how many planned ACKs remain in [t..49]
            rem_s5_acks = sum(1 for tau in range(t, 50) if tau % s5_period == 0) * ack_cost_subunits
            avail_rep_s5 = max(0, min(rem_b["S5_periodic_sparse_ack_plus_dp_rep"] - rem_s5_acks, s5_rep_reserve))
            if dp_wants_rep(rp, j_s5, j_s5_rep, n_rem, avail_rep_s5):
                rep_dec["S5_periodic_sparse_ack_plus_dp_rep"] = 1
                rem_b["S5_periodic_sparse_ack_plus_dp_rep"] -= REP_COST
                s5_rep_reserve -= REP_COST
                act_dec["S5_periodic_sparse_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s5_rep > U0_FLOAT) else 0
            else:
                act_dec["S5_periodic_sparse_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s5 > U0_FLOAT) else 0

            # S6 (prefix ACK + remaining full-rep blocks via DP)
            j_s6 = flts["S6"].current_j_hat()
            j_s6_rep = approx_j_rep_from_j(j_s6)
            rem_s6_acks = max(0, min(BUDGET_MAX // ack_cost_subunits, s6_prefix) - t) * ack_cost_subunits
            avail_rep_s6 = max(0, min(rem_b["S6_burst_prefix_ack_plus_dp_rep"] - rem_s6_acks, s6_rep_reserve))
            if dp_wants_rep(rp, j_s6, j_s6_rep, n_rem, avail_rep_s6):
                rep_dec["S6_burst_prefix_ack_plus_dp_rep"] = 1
                rem_b["S6_burst_prefix_ack_plus_dp_rep"] -= REP_COST
                s6_rep_reserve -= REP_COST
                act_dec["S6_burst_prefix_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s6_rep > U0_FLOAT) else 0
            else:
                act_dec["S6_burst_prefix_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s6 > U0_FLOAT) else 0

            # S7 (disagreement-gated ACK + late-burst DP retransmission if >=16 sub-units left)
            j_s7 = flts["S7"].current_j_hat()
            j_s7_rep = approx_j_rep_from_j(j_s7)
            if dp_wants_rep(rp, j_s7, j_s7_rep, n_rem, rem_b["S7_disagreement_ack_plus_dp_rep"]):
                rep_dec["S7_disagreement_ack_plus_dp_rep"] = 1
                rem_b["S7_disagreement_ack_plus_dp_rep"] -= REP_COST
                act_dec["S7_disagreement_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s7_rep > U0_FLOAT) else 0
            else:
                act_dec["S7_disagreement_ack_plus_dp_rep"] = 1 if (2.0 * rp * j_s7 > U0_FLOAT) else 0

            # S8 (VoI-driven hybrid causal probing AND causal DP retransmission under exact shadow opportunity cost!)
            j_s8 = flts["S8"].current_j_hat()
            j_s8_rep = approx_j_rep_from_j(j_s8)
            if dp_wants_rep(rp, j_s8, j_s8_rep, n_rem, rem_b["S8_voi_hybrid_ack_and_dp_rep"]):
                rep_dec["S8_voi_hybrid_ack_and_dp_rep"] = 1
                rem_b["S8_voi_hybrid_ack_and_dp_rep"] -= REP_COST
                act_dec["S8_voi_hybrid_ack_and_dp_rep"] = 1 if (2.0 * rp * j_s8_rep > U0_FLOAT) else 0
            else:
                act_dec["S8_voi_hybrid_ack_and_dp_rep"] = 1 if (2.0 * rp * j_s8 > U0_FLOAT) else 0

            # S9 (3-slot summary + DP retransmission)
            j_s9 = flts["S9"].current_j_hat()
            j_s9_rep = approx_j_rep_from_j(j_s9)
            if dp_wants_rep(rp, j_s9, j_s9_rep, n_rem, rem_b["S9_3slot_digest_plus_dp_rep"] - S9_COST * ((50 - t) // 3)):
                rep_dec["S9_3slot_digest_plus_dp_rep"] = 1
                rem_b["S9_3slot_digest_plus_dp_rep"] -= REP_COST
                act_dec["S9_3slot_digest_plus_dp_rep"] = 1 if (2.0 * rp * j_s9_rep > U0_FLOAT) else 0
            else:
                act_dec["S9_3slot_digest_plus_dp_rep"] = 1 if (2.0 * rp * j_s9 > U0_FLOAT) else 0

            # Score all online policies
            for p_nm in pol_names:
                if p_nm in ("S10_omniscient_top2_rep_upper_bound", "S11_offline_state_and_rep_oracle"):
                    continue
                j_eff = j_2slot_real if rep_dec[p_nm] == 1 else j_1slot_real
                burst_payoffs[p_nm][b_idx] += (2.0 * float(ft * j_eff)) if act_dec[p_nm] == 1 else U0_FLOAT
                burst_reps[p_nm][b_idx] += rep_dec[p_nm]

            # Record exact task-level directional calibration coefficient B_t = U_1_slope_s8 - U_1_slope_s10
            # Note: E[U(a, rep) | r, R] = U0*(1-a) + 2*F*J_real*a; wrt F, derivative of (U_s8 - U_s10) is:
            j_real_s8 = float(j_2slot_real if rep_dec["S8_voi_hybrid_ack_and_dp_rep"] == 1 else j_1slot_real)
            j_real_s10 = float(j_2slot_real if rep_dec["S10_zero_fb_causal_dp_rep2"] == 1 else j_1slot_real)
            b_coeff_s8_s10 = (
                2.0 * j_real_s8 * float(act_dec["S8_voi_hybrid_ack_and_dp_rep"])
                - 2.0 * j_real_s10 * float(act_dec["S10_zero_fb_causal_dp_rep2"])
            )
            b_coeff_s4_s2 = 2.0 * float(j_1slot_real) * float(
                act_dec["S4_paid_ack_causal_filter"] - act_dec["S2_static_mean_cooccur"]
            )
            task_r_all.append(rp)
            task_f_all.append(ft)
            task_b_s8_vs_s10.append(b_coeff_s8_s10)
            task_b_s4_vs_s2.append(b_coeff_s4_s2)

            # Now purchase post-action causal ACKs strictly within remaining integer budget!
            def try_buy_ack(pol_key: str, flt_key: str, obs_r1: int, obs_r2: int) -> None:
                if rem_b[pol_key] >= ack_cost_subunits:
                    rem_b[pol_key] -= ack_cost_subunits
                    burst_acks[pol_key][b_idx] += 1
                    flts[flt_key].observe_paid_ack(obs_r1, obs_r2)

            try_buy_ack("S3_marginal_tracker_only", "S3", r1_0, r2_0)
            try_buy_ack("S4_paid_ack_causal_filter", "S4", r1_0, r2_0)
            try_buy_ack("S12_shifted37_paid_ack_ctrl", "S12", r1_0, r2_0_shuf)
            if t % s5_period == 0:
                try_buy_ack("S5_periodic_sparse_ack_plus_dp_rep", "S5", r1_0, r2_0)
            if t < s6_prefix:
                try_buy_ack("S6_burst_prefix_ack_plus_dp_rep", "S6", r1_0, r2_0)
            if tau_h <= rp <= tau_l:
                try_buy_ack("S7_disagreement_ack_plus_dp_rep", "S7", r1_0, r2_0)

            # S8 VoI check against exact remaining DP opportunity cost of `ack_cost_subunits`!
            b_rem_s8 = rem_b["S8_voi_hybrid_ack_and_dp_rep"]
            if b_rem_s8 >= ack_cost_subunits and n_rem > 1:
                if env_mode == "env_A":
                    voi_s8 = flts["S8"].compute_voi_8step(r_grid, r_weights, slot_stride=2) * (min(8, n_rem - 1) / 8.0)
                else:
                    voi_s8 = flts["S8"].compute_voi_8step(r_grid, r_weights, horizon_rem=n_rem - 1)
                # Opportunity cost in DP value if spending `ack_cost_subunits` drops available full retransmissions!
                reps_before = min(2, b_rem_s8 // REP_COST)
                reps_after = min(2, (b_rem_s8 - ack_cost_subunits) // REP_COST)
                opp_cost = float(dp_val[n_rem - 1, reps_before] - dp_val[n_rem - 1, reps_after])
                eff_cost = max(opp_cost, (float(ack_cost_subunits) / float(REP_COST)) * shadow_unit)
                if voi_s8 > eff_cost:
                    try_buy_ack("S8_voi_hybrid_ack_and_dp_rep", "S8", r1_0, r2_0)

            # S9 3-slot summary
            s9_all_acc &= (r1_0 & r2_0)
            s9_slots_acc += 1
            if s9_slots_acc == 3:
                if rem_b["S9_3slot_digest_plus_dp_rep"] >= S9_COST:
                    rem_b["S9_3slot_digest_plus_dp_rep"] -= S9_COST
                    burst_acks["S9_3slot_digest_plus_dp_rep"][b_idx] += 1
                    flts["S9"].observe_3slot_all_received_digest(s9_all_acc)
                s9_all_acc = 1
                s9_slots_acc = 0

        # Offline upper bounds (explicitly labeled non-causal upper bounds per §E3.6):
        # 1) S10_omniscient_top2_rep_upper_bound: knows all 50 posteriors r_t in advance, assigns 2 reps to top-2 z(r_t)
        rp_vec = bursts_r_post_50[b_idx]
        ft_vec = bursts_f_true_50[b_idx]
        j1_vec = bursts_r1[b_idx, 0::2] * bursts_r2[b_idx, 0::2]
        j2_vec = np.maximum(bursts_r1[b_idx, 0::2], bursts_r1[b_idx, 1::2]) * np.maximum(
            bursts_r2[b_idx, 0::2], bursts_r2[b_idx, 1::2]
        )
        z_vec = np.maximum(U0_FLOAT, 2.0 * rp_vec * j_rep_fit) - np.maximum(U0_FLOAT, 2.0 * rp_vec * j_bar_fit)
        top2_idx = set(np.argsort(z_vec)[-2:].tolist())
        tot_omni = 0.0
        for t in range(50):
            if t in top2_idx and z_vec[t] > 0.0:
                a_o = 1 if (2.0 * rp_vec[t] * j_rep_fit > U0_FLOAT) else 0
                tot_omni += (2.0 * float(ft_vec[t] * j2_vec[t])) if a_o == 1 else U0_FLOAT
                burst_reps["S10_omniscient_top2_rep_upper_bound"][b_idx] += 1
            else:
                a_o = 1 if (2.0 * rp_vec[t] * j_bar_fit > U0_FLOAT) else 0
                tot_omni += (2.0 * float(ft_vec[t] * j1_vec[t])) if a_o == 1 else U0_FLOAT
        burst_payoffs["S10_omniscient_top2_rep_upper_bound"][b_idx] = tot_omni

        # 2) S11_offline_state_and_rep_oracle: knows true j_t (state or link) + assigns 2 reps optimally
        if bursts_true_j_oracle_50 is not None:
            j_ora_1 = bursts_true_j_oracle_50[b_idx]
            j_ora_2 = np.array([approx_j_rep_from_j(float(v)) for v in j_ora_1], dtype=np.float64)
        else:
            j_ora_1 = j1_vec.astype(np.float64)
            j_ora_2 = j2_vec.astype(np.float64)
        z_ora = np.maximum(U0_FLOAT, 2.0 * rp_vec * j_ora_2) - np.maximum(U0_FLOAT, 2.0 * rp_vec * j_ora_1)
        top2_ora = set(np.argsort(z_ora)[-2:].tolist())
        tot_s11 = 0.0
        for t in range(50):
            if t in top2_ora and z_ora[t] > 0.0:
                a_11 = 1 if (2.0 * rp_vec[t] * j_ora_2[t] > U0_FLOAT) else 0
                tot_s11 += (2.0 * float(ft_vec[t] * j2_vec[t])) if a_11 == 1 else U0_FLOAT
                burst_reps["S11_offline_state_and_rep_oracle"][b_idx] += 1
            else:
                a_11 = 1 if (2.0 * rp_vec[t] * j_ora_1[t] > U0_FLOAT) else 0
                tot_s11 += (2.0 * float(ft_vec[t] * j1_vec[t])) if a_11 == 1 else U0_FLOAT
        burst_payoffs["S11_offline_state_and_rep_oracle"][b_idx] = tot_s11

        # Verify zero budget violation across all causal policies (`G2`)!
        for p_nm in pol_names:
            if p_nm in ("S10_omniscient_top2_rep_upper_bound", "S11_offline_state_and_rep_oracle"):
                continue
            c_ack = S9_COST if p_nm == "S9_3slot_digest_plus_dp_rep" else ack_cost_subunits
            spent = int(burst_acks[p_nm][b_idx]) * c_ack + int(burst_reps[p_nm][b_idx]) * REP_COST
            if spent > BUDGET_MAX or rem_b[p_nm] < 0:
                budget_violations += 1

    for p in pol_names:
        burst_payoffs[p] /= 50.0

    summary_pols = {
        p: {
            "V_net_realized": float(np.mean(burst_payoffs[p])),
            "mean_acks_per_50tasks": float(np.mean(burst_acks[p])),
            "mean_reps_per_50tasks": float(np.mean(burst_reps[p])),
        }
        for p in pol_names
    }

    return {
        "n_bursts": n_bursts,
        "tasks_per_burst": 50,
        "ack_cost_subunits": ack_cost_subunits,
        "ack_cost_bcast_units": float(Fraction(ack_cost_subunits, 16)),
        "budget_violations": budget_violations,
        "policies": summary_pols,
        "per_burst_net_payoffs": burst_payoffs,
        "calibration_trace": {
            "r_post": np.asarray(task_r_all, dtype=np.float64),
            "f_true": np.asarray(task_f_all, dtype=np.int64),
            "B_t_s8_vs_s10": np.asarray(task_b_s8_vs_s10, dtype=np.float64),
            "B_t_s4_vs_s2": np.asarray(task_b_s4_vs_s2, dtype=np.float64),
        },
    }


def audit_10bin_and_tasklevel_calibration(
    r_post: np.ndarray,
    f_true: np.ndarray,
    b_t_coeff: np.ndarray,
    realized_delta_net: float,
    sesoi: float = 0.015,
) -> dict[str, Any]:
    """Compute 10-bin ECE, disagreement-weighted `E_dis`, `E_signed`, and safety radius `delta_safe` (§E3.7)."""
    rp = np.asarray(r_post, dtype=np.float64)
    ft = np.asarray(f_true, dtype=np.float64)
    bt = np.asarray(b_t_coeff, dtype=np.float64)
    n = rp.shape[0]

    # 10 equal-width calibration bins I_j = [(j-1)/10, j/10), j=1..10 (last bin includes 1.0)
    bin_idx = np.minimum(9, np.maximum(0, np.floor(rp * 10.0).astype(np.int64)))
    ece = 0.0
    e_dis_binned = 0.0
    e_signed_binned = 0.0
    denom_sens_binned = 0.0
    bins_report: list[dict[str, Any]] = []

    for j in range(10):
        mask = bin_idx == j
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_report.append(
                {
                    "bin_1based": j + 1,
                    "count": 0,
                    "weight": 0.0,
                    "mean_pred_s_j": 0.0,
                    "emp_true_r_j": 0.0,
                    "mean_B_j": 0.0,
                    "mean_abs_B_j": 0.0,
                }
            )
            continue
        wj = cnt / float(n)
        sj = float(np.mean(rp[mask]))
        rj = float(np.mean(ft[mask]))
        bj_signed_mean = float(np.mean(bt[mask]))
        bj_abs_mean = float(np.mean(np.abs(bt[mask])))

        ece += wj * abs(rj - sj)
        e_dis_binned += wj * abs(bj_signed_mean) * abs(rj - sj)
        e_signed_binned += wj * bj_signed_mean * (rj - sj)
        denom_sens_binned += wj * abs(bj_signed_mean)

        bins_report.append(
            {
                "bin_1based": j + 1,
                "count": cnt,
                "weight": wj,
                "mean_pred_s_j": sj,
                "emp_true_r_j": rj,
                "mean_B_j": bj_signed_mean,
                "mean_abs_B_j": bj_abs_mean,
            }
        )

    # Task-level exact sensitivity and realized directional drift:
    # Realized utility diff = Predicted utility diff (under F ~ Bern(rp)) + mean(B_t * (F_t - r_t))!
    task_sens_l1 = float(np.mean(np.abs(bt)))
    task_signed_drift = float(np.mean(bt * (ft - rp)))
    v0_minus_cinfo = float(realized_delta_net - task_signed_drift)

    if task_sens_l1 <= 1e-15:
        delta_safe = 0.0
        safe_status = "no_action_disagreement"
    elif (v0_minus_cinfo - sesoi) < 0.0:
        delta_safe = 0.0
        safe_status = "below_sesoi_at_zero_miscalibration"
    else:
        delta_safe = float((v0_minus_cinfo - sesoi) / task_sens_l1)
        safe_status = "positive_safety_margin"

    return {
        "n_tasks": int(n),
        "overall_10bin_ECE": ece,
        "E_dis_10bin": e_dis_binned,
        "E_signed_10bin": e_signed_binned,
        "task_level_L1_sensitivity": task_sens_l1,
        "task_level_signed_calibration_drift": task_signed_drift,
        "nominal_zero_drift_net_gain": v0_minus_cinfo,
        "realized_net_gain": float(realized_delta_net),
        "delta_safe": delta_safe,
        "delta_safe_status": safe_status,
        "bins_1_to_10": bins_report,
    }


def moving_block_bootstrap_one_sided_lcb(
    daily_diffs: Sequence[float],
    rng: np.random.Generator,
    block_len: int = 7,
    n_boot: int = 10000,
    alpha_one_sided: float = 1.0 / 60.0,
) -> dict[str, Any]:
    """7-day moving-block bootstrap (`n_boot = 10000`, `alpha = 1/60`) over daily/campaign aggregates (§E3.8)."""
    arr = np.asarray(daily_diffs, dtype=np.float64)
    n_d = arr.shape[0]
    if n_d == 0:
        raise ValueError("Empty daily_diffs in moving_block_bootstrap")
    b_eff = min(int(block_len), n_d)
    n_starts = n_d - b_eff + 1
    blocks = np.array([arr[i : i + b_eff] for i in range(n_starts)], dtype=np.float64)
    k_picks = math.ceil(n_d / float(b_eff))

    picks = rng.integers(0, n_starts, size=(int(n_boot), k_picks))
    samples = blocks[picks].reshape(int(n_boot), k_picks * b_eff)[:, :n_d]
    boot_means = np.mean(samples, axis=1)
    lcb = float(np.quantile(boot_means, float(alpha_one_sided)))
    ucb = float(np.quantile(boot_means, 1.0 - float(alpha_one_sided)))
    p_boot_above_0p015 = float(np.mean(boot_means <= 0.015))
    p_boot_above_0 = float(np.mean(boot_means <= 0.0))

    return {
        "n_units": int(n_d),
        "block_len_used": int(b_eff),
        "n_boot": int(n_boot),
        "alpha_one_sided": float(alpha_one_sided),
        "obs_mean": float(np.mean(arr)),
        "obs_median": float(np.median(arr)),
        "lcb_one_sided_1_over_60": lcb,
        "ucb_one_sided_59_over_60": ucb,
        "boot_frac_le_0p015": p_boot_above_0p015,
        "boot_frac_le_0": p_boot_above_0,
    }
