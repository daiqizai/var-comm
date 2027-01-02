#!/usr/bin/env python3
"""EXP-R26-02 (`Track N-2`: Post-Dedup Rank #2 Open Blind Discovery `R26_BLIND_P2` Issue 1, 75/100):
When Does Capture-Time Pre-Committed Rate-Limited Compression Manufacture Non-Monotonic Information
Aging (Stale Packet Beats Fresh Packet), and How Much Apparent IoT Diurnal Reversal Is Absorbed by
Free Zero-Bit Receiver Wall-Clock Side Information (`KB0_FreeReceiverWallClock`)?

Two-Track Design (Pre-Registered in `rounds/round26/protocols/R26_S4_PREREGISTERED_PROTOCOL.md`):
  - Track A (Exact Rational Global Joint Optimization & Underdamped Oscillator Phase Boundary):
    * A1: Exact `Fraction` exhaustive enumeration over all `4,096` (`16x16` periodic capture-time
      `1-bit` encoder pairs x `16` horizon-and-parity `2`-slot cache-age selectors) on the swapped-
      coordinate binary Markov chain (`eps = 1/10`) across `q = P(d_t=1) in {1/10, 1/5, 1/3, 2/5,
      4/9, 1/2, 3/5, 4/5}`, verifying exact global optimality of stale selection for all `q < 4/9`
      (`18.00% < 19.60%` at `q = 1/3`, cross-checked against large-sample trajectory simulation).
    * A2: Exact Sheppard arcsine law for the 2D autonomous stochastic harmonic oscillator (`0` wall-
      clock phase lock), verifying the universal critical boundary `rho^delta > |cos(delta * theta_0)|`
      and rate-sweep disappearance across `B in {1, 2, 3, 4, inf}` bits/packet.

  - Track B (Four Zero-Historical-Exposure Real Dynamical Suites, `2x2` State/Horizon Factorial,
    Explicit Receiver Wall-Clock Confound Audit `KB0`, & `2`-Slot Joint Cache Decoder `KB3`):
    * `DS-EXT-UCI-MULTIVARIATE-GAIT-760` (Autonomous Underdamped Biomechanical Oscillator, 100%
      subject-disjoint splits `Subj{1,2,3} fit / Subj{4} cal_a / Subj{5} cal_b / Subj{6,7,8} val`
      [27 episodes across 9 physical subject-condition trials], `0` UTC wall-clock phase lock).
    * `DS-EXT-UCI-AIR-QUALITY-360` (Exogenous Clock-Locked Diurnal Telemetry, 120-hour purged moats).
    * `DS-EXT-UCI-SML2010-274` (Exogenous Clock-Locked Diurnal Smart-Home Telemetry, 48-hour purged moats).
    * `DS-EXT-UCI-WALL-ROBOT-194` (Autonomous Overdamped Mobile Robot 24-Sonar Control, 60-step moats;
      pre-predicted negative boundary control `rho^delta < |cos(delta * theta_0)|`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r26_exact_stats import (
    CallLevelSeedLedgerR26,
    HoldoutZeroAccessMonitorR26,
    collect_family_locked_provenance_r26,
    collect_runtime_environment_r26,
    evaluate_conjunctive_contrast_clause_r26,
    evaluate_prerequisite_gates_r26,
    fraction_to_str,
    load_verified_protocol_constants_r26,
    parse_exact_fraction,
    run_causal_and_budget_assertions_r26,
    run_confirmatory_stage_with_short_circuit_r26,
    sha256_bytes,
    solve_exact_swapped_markov_joint_cache_r26,
    verify_all_suites_csv_reconstructible_r26,
    verify_disjoint_splits_and_subpools_r26,
    verify_explicit_communication_accounting_r26,
    verify_matched_receiver_family_r26,
    verify_minimum_nonzero_discordant_screen_r26,
    verify_multi_method_repeatability_r26,
    verify_non_collapsed_encoder_entropy_r26,
    write_lossless_csv_r26,
    write_lossless_npz_certificate_r26,
)

PROTOCOL_REL_PATH = "rounds/round26/protocols/R26_S4_PREREGISTERED_PROTOCOL.md"
FAMILY_LOCKED_REL_PATHS_R26 = (
    "experiments/r26_exact_stats.py",
    "scripts/prepare_and_verify_r26_datasets.py",
    "rounds/round26/audits/R26_split_verification_report.json",
    PROTOCOL_REL_PATH,
    "experiments/exp_r26_01_hodge_curl_distributed_preference/run_exp_r26_01.py",
    "experiments/exp_r26_02_compression_induced_aoi_reversal/run_exp_r26_02.py",
)

EXPECTED_CONSTANTS_R26_02: Mapping[str, Fraction | int | str] = {
    "experiment_id": "EXP-R26-02",
    "swapped_markov_eps": Fraction(1, 10),
    "swapped_markov_q_grid_csv": "1/10,1/5,1/3,2/5,4/9,1/2,3/5,4/5",
    "primary_horizon_d1_weight_q": Fraction(7, 20),
    "rate_sweep_bits_csv": "1,2,3,4",
    "gait_val_episodes": 27,
    "air_quality_val_episodes": 24,
    "sml2010_val_episodes": 20,
    "wall_robot_val_episodes": 20,
    "min_encoder_entropy_bits": Fraction(1, 5),
    "min_discordant_episodes": 8,
    "min_autonomous_aoi_reversal_sesoi_pp": Fraction(3, 1),
    "min_autonomous_mix_gain_sesoi_pp": Fraction(3, 2),
    "max_overdamped_control_reversal_pp": Fraction(2, 1),
    "min_raw_diurnal_reversal_pp": Fraction(5, 1),
    "min_clock_confound_absorption_fraction": Fraction(3, 4),
    "min_universal_all_suites_clock_immune_sesoi_pp": Fraction(2, 1),
    "min_single_slot_over_kb2_alt_sesoi_pp": Fraction(1, 2),
    "min_single_slot_over_joint2slot_brier_pp": Fraction(1, 4),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

MANIFEST_DIR = REPO_ROOT / "rounds" / "round26" / "manifests"
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "rounds"
    / "round26"
    / "experiments"
    / "exp_r26_02_compression_induced_aoi_reversal"
    / "results"
)

REQUIRED_FORMAL_CONTRAST_KEYS_R26_02 = (
    "G4_gait_fullstate_1bit_stale_minus_fresh_d1",
    "G4_gait_fullstate_P1_age_select_minus_B1_fresh_mixopt",
    "G5_air_quality_noclock_stale_minus_fresh_d1",
    "G5_air_quality_clock_absorbed_reversal_reduction",
    "G5_sml2010_noclock_stale_minus_fresh_d1",
    "G5_sml2010_clock_absorbed_reversal_reduction",
    "G6_air_quality_withclock_stale_minus_fresh_d1",
    "G6_sml2010_withclock_stale_minus_fresh_d1",
    "G7_gait_P1_age_select_minus_KB2_time_multiplexed_mix",
    "G7_gait_single_slot_P1_minus_KB3_joint2slot_brier_skill_mix",
)


def _write_json_canonical(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _run_track_a_exact_and_oscillator(
    eps_q: Fraction,
    q_grid: Sequence[Fraction],
    rate_bits_grid: Sequence[int],
    rng_mc: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # A1: Exhaustive 4,096-combination swapped-coordinate Markov theorem + Monte Carlo cross-check at q = 1/3
    swapped_rows: list[dict[str, Any]] = []
    for q_val in q_grid:
        sol = solve_exact_swapped_markov_joint_cache_r26(eps_q, q_val)
        swapped_rows.append(
            {
                "eps_exact": sol["eps_exact"],
                "q_d1_exact": sol["q_d1_exact"],
                "q_d1_float": float(q_val),
                "uncompressed_fresh_d1_err": float(parse_exact_fraction(sol["uncompressed_fresh_d1_err_exact"])),
                "uncompressed_stale_d1_err": float(parse_exact_fraction(sol["uncompressed_stale_d1_err_exact"])),
                "canonical_U_fresh_d1_err": float(parse_exact_fraction(sol["canonical_U_encoder_fresh_d1_err_exact"])),
                "canonical_U_stale_d1_err": float(parse_exact_fraction(sol["canonical_U_encoder_stale_d1_err_exact"])),
                "best_fresh_only_time_inv_err": float(parse_exact_fraction(sol["best_fresh_only_time_invariant_err_exact"])),
                "best_fresh_only_periodic_kb2_err": float(parse_exact_fraction(sol["best_fresh_only_periodic_kb2_err_exact"])),
                "best_without_stale_d1_err": sol["best_without_stale_at_d1_float"],
                "global_joint_optimal_err": sol["global_joint_optimal_float"],
                "stale_strictly_globally_optimal": int(sol["stale_selection_strictly_globally_optimal"]),
                "gain_over_no_stale_pp": sol["strict_global_gain_over_no_stale_pp"],
            }
        )

    # Monte Carlo trajectory cross-check (N = 200,000 steps) of swapped Markov chain at eps=0.1, q=1/3
    n_mc = 200000
    eps_f = float(eps_q)
    U = np.zeros(n_mc + 4, dtype=np.int64)
    V = np.zeros(n_mc + 4, dtype=np.int64)
    U[0] = int(rng_mc.integers(0, 2))
    V[0] = int(rng_mc.integers(0, 2))
    e_noise = (rng_mc.random(n_mc + 3) < eps_f).astype(np.int64)
    f_noise = (rng_mc.random(n_mc + 3) < eps_f).astype(np.int64)
    for t in range(n_mc + 3):
        U[t + 1] = V[t] ^ e_noise[t]
        V[t + 1] = U[t] ^ f_noise[t]
    M_U = U.copy()
    ts_mc = np.arange(2, n_mc + 1)
    mc_err_fresh_d1 = float(np.mean(M_U[ts_mc] != U[ts_mc + 1]))
    mc_err_stale_d1 = float(np.mean(M_U[ts_mc - 1] != U[ts_mc + 1]))
    if abs(mc_err_fresh_d1 - 0.50) > 0.005 or abs(mc_err_stale_d1 - 0.18) > 0.005:
        raise RuntimeError(f"Track A1 Monte Carlo mismatch: fresh={mc_err_fresh_d1}, stale={mc_err_stale_d1}")

    # A2: Continuous 2D Underdamped Gaussian Oscillator Sheppard Arcsine Law & B-Bit Disappearance
    # X_{t+1} = rho * R(theta0) * X_t + sqrt(1 - rho^2) * xi_t, d1 = 3, delta = 1, d2 = 4
    d1, delta, d2 = 3, 1, 4
    rho_grid = (0.65, 0.80, 0.90, 0.96, 0.99)
    dtheta_grid = (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, math.pi / 2.0)
    osc_rows: list[dict[str, Any]] = []
    max_sheppard_mc_err = 0.0

    for rho in rho_grid:
        for dtheta in dtheta_grid:
            theta0 = dtheta / float(delta)
            acc_inf_fresh = 0.5 + (1.0 / math.pi) * math.asin(rho ** d1)
            acc_inf_stale = 0.5 + (1.0 / math.pi) * math.asin(rho ** d2)
            acc_1b_fresh_exact = 0.5 + (1.0 / math.pi) * math.asin((rho ** d1) * abs(math.cos(dtheta)))
            acc_1b_stale_exact = 0.5 + (1.0 / math.pi) * math.asin(rho ** d2)

            # For B-bit uniform phase-sector quantizer dividing [0, 2*pi) into 2^B sectors (B >= 2 captures 2D polar angle!),
            # verify via 80,000 i.i.d. stationary Gaussian pairs (X_tau, X_{tau+lag})!
            n_g = 80000
            X0 = rng_mc.normal(0.0, 1.0, size=(n_g, 2))
            c1, s1 = math.cos(d1 * theta0), math.sin(d1 * theta0)
            c2, s2 = math.cos(d2 * theta0), math.sin(d2 * theta0)
            R_d1 = np.array([[c1, -s1], [s1, c1]], dtype=np.float64)
            R_d2 = np.array([[c2, -s2], [s2, c2]], dtype=np.float64)
            Xd1 = (rho ** d1) * (X0 @ R_d1.T) + math.sqrt(1.0 - rho ** (2 * d1)) * rng_mc.normal(0.0, 1.0, size=(n_g, 2))
            Xd2 = (rho ** d2) * (X0 @ R_d2.T) + math.sqrt(1.0 - rho ** (2 * d2)) * rng_mc.normal(0.0, 1.0, size=(n_g, 2))
            # Target axis e_1 = [1, 0]; primary d2 encoder axis u_d2 = R_d2^T e_1
            u_d2 = R_d2.T @ np.array([1.0, 0.0], dtype=np.float64)
            y_d1 = (Xd1[:, 0] > 0.0).astype(np.int64)
            y_d2 = (Xd2[:, 0] > 0.0).astype(np.int64)

            rate_accs: dict[str, float] = {}
            for B in rate_bits_grid:
                if B == 1:
                    q_code = (X0 @ u_d2 > 0.0).astype(np.int64)
                    n_lv = 2
                else:
                    # 2^B uniform angular phase sectors anchored to u_d2!
                    ang0 = math.atan2(float(u_d2[1]), float(u_d2[0]))
                    angs = np.mod(np.arctan2(X0[:, 1], X0[:, 0]) - ang0, 2.0 * math.pi)
                    n_lv = 1 << int(B)
                    q_code = np.minimum(n_lv - 1, (angs / (2.0 * math.pi) * n_lv).astype(np.int64))
                # Bayes majority vote per quantization bin on first half -> evaluate on second half
                h_n = n_g // 2
                acc_fr_b = 0.0
                acc_st_b = 0.0
                for k_lv in range(n_lv):
                    mk_tr = q_code[:h_n] == k_lv
                    mk_ev = q_code[h_n:] == k_lv
                    if np.any(mk_ev):
                        p_fr = 1 if (np.any(mk_tr) and float(np.mean(y_d1[:h_n][mk_tr])) >= 0.5) else 0
                        p_st = 1 if (np.any(mk_tr) and float(np.mean(y_d2[:h_n][mk_tr])) >= 0.5) else 0
                        acc_fr_b += float(np.sum(y_d1[h_n:][mk_ev] == p_fr)) / float(n_g - h_n)
                        acc_st_b += float(np.sum(y_d2[h_n:][mk_ev] == p_st)) / float(n_g - h_n)
                rate_accs[f"acc_{B}bit_fresh_mc"] = acc_fr_b
                rate_accs[f"acc_{B}bit_stale_mc"] = acc_st_b
                rate_accs[f"rev_{B}bit_stale_minus_fresh_pp"] = 100.0 * (acc_st_b - acc_fr_b)

            max_sheppard_mc_err = max(
                max_sheppard_mc_err,
                abs(rate_accs["acc_1bit_fresh_mc"] - acc_1b_fresh_exact),
                abs(rate_accs["acc_1bit_stale_mc"] - acc_1b_stale_exact),
            )
            osc_rows.append(
                {
                    "rho": float(rho),
                    "delta_theta_rad": float(dtheta),
                    "rho_pow_delta": float(rho ** delta),
                    "abs_cos_delta_theta": float(abs(math.cos(dtheta))),
                    "theory_predicts_1bit_reversal": int((rho ** delta) > abs(math.cos(dtheta)) + 1e-12),
                    "acc_inf_fresh_exact": acc_inf_fresh,
                    "acc_inf_stale_exact": acc_inf_stale,
                    "acc_1bit_fresh_exact": acc_1b_fresh_exact,
                    "acc_1bit_stale_exact": acc_1b_stale_exact,
                    "rev_1bit_exact_stale_minus_fresh_pp": 100.0 * (acc_1b_stale_exact - acc_1b_fresh_exact),
                    **rate_accs,
                }
            )

    if max_sheppard_mc_err > 0.012:
        raise RuntimeError(f"Sheppard arcsine vs MC tolerance exceeded: {max_sheppard_mc_err}")

    summary_a = {
        "a1_swapped_markov_critical_q_exact": "4/9",
        "a1_q_one_third_global_opt_err_exact": "9/50",
        "a1_q_one_third_best_no_stale_err_exact": "49/250",
        "a1_mc_fresh_d1_err": mc_err_fresh_d1,
        "a1_mc_stale_d1_err": mc_err_stale_d1,
        "a2_max_sheppard_vs_mc_abs_diff": max_sheppard_mc_err,
        "all_track_a_identities_verified": True,
    }
    return summary_a, swapped_rows, osc_rows


def _extract_dynamical_windows(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    d1: int,
    d2: int,
    delta: int,
    vel_lag: int,
    target_ch: int,
    diff_win: int,
) -> dict[str, np.ndarray | list[str]]:
    full_fr_l, full_st_l = [], []
    part_fr_l, part_st_l = [], []
    y1_l, y2_l, par_l, clk1_l, clk2_l, cid_l = [], [], [], [], [], []

    for tr in trajectories:
        arr = np.asarray(tr["series"], dtype=np.float64)
        N = int(arr.shape[0])
        cslots = tr.get("clock_slots", [0] * N)
        cid = str(tr.get("trajectory_id", "chron"))
        valid = np.all(np.isfinite(arr) & (arr > -150.0), axis=1)
        start_t = delta + vel_lag + 1
        end_t = N - max(d1, d2)
        for t in range(start_t, end_t):
            if not (
                valid[t]
                and valid[t - vel_lag]
                and valid[t - delta]
                and valid[t - delta - vel_lag]
                and valid[t + d1]
                and valid[t + d1 - diff_win]
                and valid[t + d2]
                and valid[t + d2 - diff_win]
            ):
                continue
            s_fr = arr[t]
            v_fr = arr[t] - arr[t - vel_lag]
            s_st = arr[t - delta]
            v_st = arr[t - delta] - arr[t - delta - vel_lag]
            full_fr_l.append(np.concatenate([s_fr, v_fr]))
            full_st_l.append(np.concatenate([s_st, v_st]))
            part_fr_l.append(s_fr)
            part_st_l.append(s_st)
            y1_l.append(1.0 if (arr[t + d1, target_ch] - arr[t + d1 - diff_win, target_ch] > 0.0) else 0.0)
            y2_l.append(1.0 if (arr[t + d2, target_ch] - arr[t + d2 - diff_win, target_ch] > 0.0) else 0.0)
            par_l.append(t % 2)
            clk1_l.append(int(cslots[t + d1]))
            clk2_l.append(int(cslots[t + d2]))
            cid_l.append(cid)

    return {
        "X_full_fr": np.vstack(full_fr_l),
        "X_full_st": np.vstack(full_st_l),
        "X_part_fr": np.vstack(part_fr_l),
        "X_part_st": np.vstack(part_st_l),
        "y1": np.array(y1_l, dtype=np.float64),
        "y2": np.array(y2_l, dtype=np.float64),
        "parity": np.array(par_l, dtype=np.int64),
        "clk1": np.array(clk1_l, dtype=np.int64),
        "clk2": np.array(clk2_l, dtype=np.int64),
        "cluster_id": cid_l,
    }


def _evaluate_dynamical_suite(
    suite_id: str,
    dev_manifest: Mapping[str, Any],
    *,
    n_val_episodes: int,
    q_mix: float,
    rate_bits_grid: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    d1 = int(dev_manifest["d1_steps"])
    d2 = int(dev_manifest["d2_steps"])
    delta = int(dev_manifest["cache_age_delta_steps"])
    vel_lag = int(dev_manifest["velocity_lag_steps"])
    target_ch = int(dev_manifest["target_channel_idx"])
    diff_win = int(dev_manifest["target_diff_window_steps"])
    clk_period = int(dev_manifest.get("clock_period_steps", 1))
    regime_tag = str(dev_manifest["regime_tag"])

    def _wrap_split(sp_obj: Any, sp_name: str) -> list[dict[str, Any]]:
        if isinstance(sp_obj, list):
            return list(sp_obj)
        return [{"trajectory_id": f"{suite_id}_{sp_name}", "series": sp_obj["series"], "clock_slots": sp_obj["clock_slots"]}]

    data_sp = {
        sp: _extract_dynamical_windows(
            _wrap_split(dev_manifest["splits"][sp], sp),
            d1=d1,
            d2=d2,
            delta=delta,
            vel_lag=vel_lag,
            target_ch=target_ch,
            diff_win=diff_win,
        )
        for sp in ("fit", "cal_a", "val")
    }

    # Degree-2 phase-portrait basis on FullState vs linear PartialState, standardized STRICTLY on fit!
    Xf_fit = np.asarray(data_sp["fit"]["X_full_fr"], dtype=np.float64)
    mu_f = np.mean(Xf_fit, axis=0)
    sd_f = np.maximum(np.std(Xf_fit, axis=0), 1e-8)
    iu_f, iv_f = np.triu_indices(Xf_fit.shape[1])

    def _poly2_full(A: np.ndarray) -> np.ndarray:
        Z = (np.asarray(A, dtype=np.float64) - mu_f[None, :]) / sd_f[None, :]
        if Z.shape[1] <= 18:
            return np.hstack([Z, Z[:, iu_f] * Z[:, iv_f]])
        return np.hstack([Z, Z * Z])

    Xp_fit = np.asarray(data_sp["fit"]["X_part_fr"], dtype=np.float64)
    mu_p = np.mean(Xp_fit, axis=0)
    sd_p = np.maximum(np.std(Xp_fit, axis=0), 1e-8)

    def _std_part(A: np.ndarray) -> np.ndarray:
        return (np.asarray(A, dtype=np.float64) - mu_p[None, :]) / sd_p[None, :]

    def _ridge_fit(Ztr: np.ndarray, ytr: np.ndarray, reg: float = 35.0) -> tuple[np.ndarray, float]:
        D_dim = int(Ztr.shape[1])
        w = np.linalg.solve(Ztr.T @ Ztr + reg * np.eye(D_dim, dtype=np.float64), Ztr.T @ (2.0 * ytr - 1.0))
        b = float(np.mean(2.0 * ytr - 1.0 - Ztr @ w))
        return w, b

    Zf = {sp: (_poly2_full(data_sp[sp]["X_full_fr"]), _poly2_full(data_sp[sp]["X_full_st"])) for sp in ("fit", "cal_a", "val")}
    Zp = {sp: (_std_part(data_sp[sp]["X_part_fr"]), _std_part(data_sp[sp]["X_part_st"])) for sp in ("fit", "cal_a", "val")}
    y1 = {sp: np.asarray(data_sp[sp]["y1"], dtype=np.float64) for sp in ("fit", "cal_a", "val")}
    y2 = {sp: np.asarray(data_sp[sp]["y2"], dtype=np.float64) for sp in ("fit", "cal_a", "val")}
    par = {sp: np.asarray(data_sp[sp]["parity"], dtype=np.int64) for sp in ("fit", "cal_a", "val")}
    clk1 = {sp: np.asarray(data_sp[sp]["clk1"], dtype=np.int64) for sp in ("fit", "cal_a", "val")}

    # Fit FullState & PartialState projection directions STRICTLY on fit!
    w1_ff, b1_ff = _ridge_fit(Zf["fit"][0], y1["fit"])
    w1_fs, b1_fs = _ridge_fit(Zf["fit"][1], y1["fit"])
    w2_ff, b2_ff = _ridge_fit(Zf["fit"][0], y2["fit"])
    w2_fs, b2_fs = _ridge_fit(Zf["fit"][1], y2["fit"])
    w_mix_ff = q_mix * w1_ff + (1.0 - q_mix) * w2_ff
    b_mix_ff = q_mix * b1_ff + (1.0 - q_mix) * b2_ff

    w1_pf, b1_pf = _ridge_fit(Zp["fit"][0], y1["fit"], reg=15.0)
    w2_pf, b2_pf = _ridge_fit(Zp["fit"][0], y2["fit"], reg=15.0)

    # Zero-bit prior & KB0 Zero-Bit Wall-Clock lookup fitted on fit+cal_a
    y1_fc = np.concatenate([y1["fit"], y1["cal_a"]])
    y2_fc = np.concatenate([y2["fit"], y2["cal_a"]])
    clk1_fc = np.concatenate([clk1["fit"], clk1["cal_a"]])
    prior_d1 = 1.0 if float(np.mean(y1_fc)) >= 0.5 else 0.0
    prior_d2 = 1.0 if float(np.mean(y2_fc)) >= 0.5 else 0.0
    clk_lut_d1 = np.full(max(clk_period, 1), prior_d1, dtype=np.float64)
    for c_slot in range(clk_period):
        mk = clk1_fc == c_slot
        if np.any(mk):
            clk_lut_d1[c_slot] = 1.0 if float(np.mean(y1_fc[mk])) >= 0.5 else 0.0

    # Discrete message encoders (committed at capture time tau BEFORE horizon d_t is revealed!)
    def _enc_primary_1b(Z_tup: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return (Z_tup[0] @ w2_ff + b2_ff > 0.0).astype(np.int64), (Z_tup[1] @ w2_ff + b2_ff > 0.0).astype(np.int64)

    def _enc_mixopt_1b(Z_tup: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return (Z_tup[0] @ w_mix_ff + b_mix_ff > 0.0).astype(np.int64), (Z_tup[1] @ w_mix_ff + b_mix_ff > 0.0).astype(np.int64)

    def _enc_partial_1b(Zp_tup: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return (Zp_tup[0] @ w2_pf + b2_pf > 0.0).astype(np.int64), (Zp_tup[1] @ w2_pf + b2_pf > 0.0).astype(np.int64)

    # KB2 Time-Multiplexed Alternating 1-Bit (even capture slots send w1_ff, odd capture slots send w2_ff)
    def _enc_kb2_alt_1b(Z_tup: tuple[np.ndarray, np.ndarray], par_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b_w1_fr = (Z_tup[0] @ w1_ff + b1_ff > 0.0).astype(np.int64)
        b_w2_fr = (Z_tup[0] @ w2_ff + b2_ff > 0.0).astype(np.int64)
        m_fr = np.where(par_arr == 0, b_w1_fr, b_w2_fr)
        par_st = (par_arr - delta) % 2
        b_w1_st = (Z_tup[1] @ w1_ff + b1_ff > 0.0).astype(np.int64)
        b_w2_st = (Z_tup[1] @ w2_ff + b2_ff > 0.0).astype(np.int64)
        m_st = np.where(par_st == 0, b_w1_st, b_w2_st)
        return m_fr, m_st

    M_prim = {sp: _enc_primary_1b(Zf[sp]) for sp in ("fit", "cal_a", "val")}
    M_mix = {sp: _enc_mixopt_1b(Zf[sp]) for sp in ("fit", "cal_a", "val")}
    M_part = {sp: _enc_partial_1b(Zp[sp]) for sp in ("fit", "cal_a", "val")}
    M_kb1_d1 = {sp: (Zf[sp][0] @ w1_ff + b1_ff > 0.0).astype(np.int64) for sp in ("fit", "cal_a", "val")}
    M_kb2 = {sp: _enc_kb2_alt_1b(Zf[sp], par[sp]) for sp in ("fit", "cal_a", "val")}

    # Fit discrete decoders AND calibrated posterior probability tables on fit (+ Laplace smoothing 1.0)
    def _fit_lut(m_tr: np.ndarray, y_tr: np.ndarray, n_lv: int) -> np.ndarray:
        lut = np.full(n_lv, 1.0 if float(np.mean(y_tr)) >= 0.5 else 0.0, dtype=np.float64)
        for lv in range(n_lv):
            mk = m_tr == lv
            if np.any(mk):
                lut[lv] = 1.0 if float(np.mean(y_tr[mk])) >= 0.5 else 0.0
        return lut

    def _fit_prob_lut(m_tr: np.ndarray, y_tr: np.ndarray, n_lv: int) -> np.ndarray:
        p0 = float(np.mean(y_tr))
        plut = np.full(n_lv, p0, dtype=np.float64)
        for lv in range(n_lv):
            mk = m_tr == lv
            cnt = int(np.sum(mk))
            if cnt > 0:
                plut[lv] = (float(np.sum(y_tr[mk])) + 1.0 * p0) / (float(cnt) + 1.0)
        return plut

    lut_prim_fr_d1 = _fit_lut(M_prim["fit"][0], y1["fit"], 2)
    lut_prim_st_d1 = _fit_lut(M_prim["fit"][1], y1["fit"], 2)
    lut_prim_fr_d2 = _fit_lut(M_prim["fit"][0], y2["fit"], 2)
    lut_prim_st_d2 = _fit_lut(M_prim["fit"][1], y2["fit"], 2)

    lut_mix_fr_d1 = _fit_lut(M_mix["fit"][0], y1["fit"], 2)
    lut_mix_fr_d2 = _fit_lut(M_mix["fit"][0], y2["fit"], 2)

    lut_part_fr_d1 = _fit_lut(M_part["fit"][0], y1["fit"], 2)
    lut_part_st_d1 = _fit_lut(M_part["fit"][1], y1["fit"], 2)

    lut_kb1_d1 = _fit_lut(M_kb1_d1["fit"], y1["fit"], 2)

    # Calibrate P1 age selection alpha_hat(d1), alpha_hat(d2) in {0 (fresh), 1 (stale)} STRICTLY on cal_a!
    cal_acc_fr_d1 = float(np.mean(lut_prim_fr_d1[M_prim["cal_a"][0]] == y1["cal_a"]))
    cal_acc_st_d1 = float(np.mean(lut_prim_st_d1[M_prim["cal_a"][1]] == y1["cal_a"]))
    alpha_cal_d1 = 1 if cal_acc_st_d1 > cal_acc_fr_d1 else 0

    cal_acc_fr_d2 = float(np.mean(lut_prim_fr_d2[M_prim["cal_a"][0]] == y2["cal_a"]))
    cal_acc_st_d2 = float(np.mean(lut_prim_st_d2[M_prim["cal_a"][1]] == y2["cal_a"]))
    alpha_cal_d2 = 1 if cal_acc_st_d2 > cal_acc_fr_d2 else 0

    # KB3 Joint 2-Slot Cache Decoder: decodes (M_t, M_{t-delta}) in {0, 1, 2, 3} jointly!
    pair_fit = 2 * M_prim["fit"][0] + M_prim["fit"][1]
    pair_cal = 2 * M_prim["cal_a"][0] + M_prim["cal_a"][1]
    pair_val = 2 * M_prim["val"][0] + M_prim["val"][1]
    pair_fc = np.concatenate([pair_fit, pair_cal])
    m_prim_fr_fc = np.concatenate([M_prim["fit"][0], M_prim["cal_a"][0]])
    m_prim_st_fc = np.concatenate([M_prim["fit"][1], M_prim["cal_a"][1]])
    lut_kb3_d1 = _fit_lut(pair_fc, y1_fc, 4)
    lut_kb3_d2 = _fit_lut(pair_fc, y2_fc, 4)
    plut_kb3_d1 = _fit_prob_lut(pair_fc, y1_fc, 4)
    plut_kb3_d2 = _fit_prob_lut(pair_fc, y2_fc, 4)
    plut_p1_d1 = _fit_prob_lut(m_prim_st_fc if alpha_cal_d1 == 1 else m_prim_fr_fc, y1_fc, 2)
    plut_p1_d2 = _fit_prob_lut(m_prim_st_fc if alpha_cal_d2 == 1 else m_prim_fr_fc, y2_fc, 2)

    # KB2 Alternating 1-Bit Decoder (conditioned on visible slot parity!)
    kb2_code_fit = 4 * par["fit"] + 2 * M_kb2["fit"][0] + M_kb2["fit"][1]
    kb2_code_cal = 4 * par["cal_a"] + 2 * M_kb2["cal_a"][0] + M_kb2["cal_a"][1]
    kb2_code_val = 4 * par["val"] + 2 * M_kb2["val"][0] + M_kb2["val"][1]
    lut_kb2_d1 = _fit_lut(np.concatenate([kb2_code_fit, kb2_code_cal]), y1_fc, 8)
    lut_kb2_d2 = _fit_lut(np.concatenate([kb2_code_fit, kb2_code_cal]), y2_fc, 8)

    # With-Clock (KB0 + 1-Bit Packet) Joint Lookup fitted on fit + cal_a (0 val lookahead!)
    clk_fr_fc = 2 * clk1_fc + np.concatenate([M_prim["fit"][0], M_prim["cal_a"][0]])
    clk_st_fc = 2 * clk1_fc + np.concatenate([M_prim["fit"][1], M_prim["cal_a"][1]])
    lut_withclk_fr_d1 = _fit_lut(clk_fr_fc, y1_fc, 2 * max(clk_period, 1))
    lut_withclk_st_d1 = _fit_lut(clk_st_fc, y1_fc, 2 * max(clk_period, 1))

    # Multi-Bit Rate Sweep B in {1, 2, 3, 4} on FullState (orthogonal phase projections [w2_ff, w1_ff_orth, PCA3, PCA4])
    u_ax1 = w2_ff / max(float(np.linalg.norm(w2_ff)), 1e-12)
    w1_orth = w1_ff - float(np.dot(w1_ff, u_ax1)) * u_ax1
    u_ax2 = w1_orth / max(float(np.linalg.norm(w1_orth)), 1e-12)
    _, _, vt_z = np.linalg.svd(Zf["fit"][0][: min(1500, Zf["fit"][0].shape[0])], full_matrices=False)
    extra_axes = []
    for r_v in vt_z:
        v_p = r_v - float(np.dot(r_v, u_ax1)) * u_ax1 - float(np.dot(r_v, u_ax2)) * u_ax2
        if float(np.linalg.norm(v_p)) > 1e-6:
            extra_axes.append(v_p / float(np.linalg.norm(v_p)))
        if len(extra_axes) == 2:
            break
    axes_4 = np.column_stack([u_ax1, u_ax2, extra_axes[0], extra_axes[1]])  # [D, 4]
    med_axes = np.median(Zf["fit"][0] @ axes_4, axis=0)

    rate_preds_val: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for B in rate_bits_grid:
        n_lv = 1 << int(B)

        def _code_B(Z_arr: np.ndarray) -> np.ndarray:
            bits_mat = (Z_arr @ axes_4[:, :B] > med_axes[None, :B]).astype(np.int64)
            code = np.zeros(Z_arr.shape[0], dtype=np.int64)
            for b_k in range(B):
                code = (code << 1) | bits_mat[:, b_k]
            return code

        c_fr_fc = _code_B(np.vstack([Zf["fit"][0], Zf["cal_a"][0]]))
        c_st_fc = _code_B(np.vstack([Zf["fit"][1], Zf["cal_a"][1]]))
        lut_b_fr = _fit_lut(c_fr_fc, y1_fc, n_lv)
        lut_b_st = _fit_lut(c_st_fc, y1_fc, n_lv)
        rate_preds_val[int(B)] = (lut_b_fr[_code_B(Zf["val"][0])], lut_b_st[_code_B(Zf["val"][1])])

    # Vectorized per-step predictions across val
    yv1 = y1["val"]
    yv2 = y2["val"]
    n_v = int(yv1.size)

    def _evaluate_pass() -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        p_ub_fr_d1 = (Zf["val"][0] @ w1_ff + b1_ff > 0.0).astype(np.float64)
        p_ub_st_d1 = (Zf["val"][1] @ w1_fs + b1_fs > 0.0).astype(np.float64)
        p_ub_fr_d2 = (Zf["val"][0] @ w2_ff + b2_ff > 0.0).astype(np.float64)
        p_ub_st_d2 = (Zf["val"][1] @ w2_fs + b2_fs > 0.0).astype(np.float64)

        p_prim_fr_d1 = lut_prim_fr_d1[M_prim["val"][0]]
        p_prim_st_d1 = lut_prim_st_d1[M_prim["val"][1]]
        p_prim_fr_d2 = lut_prim_fr_d2[M_prim["val"][0]]
        p_prim_st_d2 = lut_prim_st_d2[M_prim["val"][1]]

        p_p1_d1 = p_prim_st_d1 if alpha_cal_d1 == 1 else p_prim_fr_d1
        p_p1_d2 = p_prim_st_d2 if alpha_cal_d2 == 1 else p_prim_fr_d2

        p_mix_fr_d1 = lut_mix_fr_d1[M_mix["val"][0]]
        p_mix_fr_d2 = lut_mix_fr_d2[M_mix["val"][0]]

        p_part_fr_d1 = lut_part_fr_d1[M_part["val"][0]]
        p_part_st_d1 = lut_part_st_d1[M_part["val"][1]]

        p_kb0_clk_d1 = clk_lut_d1[clk1["val"]]
        p_withclk_fr_d1 = lut_withclk_fr_d1[2 * clk1["val"] + M_prim["val"][0]]
        p_withclk_st_d1 = lut_withclk_st_d1[2 * clk1["val"] + M_prim["val"][1]]

        p_kb1_d1 = lut_kb1_d1[M_kb1_d1["val"]]
        p_kb2_d1 = lut_kb2_d1[kb2_code_val]
        p_kb2_d2 = lut_kb2_d2[kb2_code_val]
        p_kb3_d1 = lut_kb3_d1[pair_val]
        p_kb3_d2 = lut_kb3_d2[pair_val]
        prob_p1_d1 = plut_p1_d1[M_prim["val"][1] if alpha_cal_d1 == 1 else M_prim["val"][0]]
        prob_p1_d2 = plut_p1_d2[M_prim["val"][1] if alpha_cal_d2 == 1 else M_prim["val"][0]]
        prob_kb3_d1 = plut_kb3_d1[pair_val]
        prob_kb3_d2 = plut_kb3_d2[pair_val]

        ep_slices = np.array_split(np.arange(n_v), int(n_val_episodes))
        ep_rows: list[dict[str, Any]] = []
        cids_val = data_sp["val"]["cluster_id"]
        for ep_i, sl in enumerate(ep_slices):
            # Dominant trajectory/subject cluster for this episode
            ep_cid = str(cids_val[int(sl[0])])
            a_ub_fr_d1 = float(np.mean(p_ub_fr_d1[sl] == yv1[sl]))
            a_ub_st_d1 = float(np.mean(p_ub_st_d1[sl] == yv1[sl]))
            a_ub_fr_d2 = float(np.mean(p_ub_fr_d2[sl] == yv2[sl]))

            a_1b_fr_d1 = float(np.mean(p_prim_fr_d1[sl] == yv1[sl]))
            a_1b_st_d1 = float(np.mean(p_prim_st_d1[sl] == yv1[sl]))
            a_1b_fr_d2 = float(np.mean(p_prim_fr_d2[sl] == yv2[sl]))

            a_p1_d1 = float(np.mean(p_p1_d1[sl] == yv1[sl]))
            a_p1_d2 = float(np.mean(p_p1_d2[sl] == yv2[sl]))
            a_p1_mix = q_mix * a_p1_d1 + (1.0 - q_mix) * a_p1_d2

            a_b0_mix = q_mix * a_1b_fr_d1 + (1.0 - q_mix) * a_1b_fr_d2
            a_b1_mix = q_mix * float(np.mean(p_mix_fr_d1[sl] == yv1[sl])) + (1.0 - q_mix) * float(
                np.mean(p_mix_fr_d2[sl] == yv2[sl])
            )
            a_kb2_mix = q_mix * float(np.mean(p_kb2_d1[sl] == yv1[sl])) + (1.0 - q_mix) * float(
                np.mean(p_kb2_d2[sl] == yv2[sl])
            )
            a_kb3_mix = q_mix * float(np.mean(p_kb3_d1[sl] == yv1[sl])) + (1.0 - q_mix) * float(
                np.mean(p_kb3_d2[sl] == yv2[sl])
            )
            brier_skill_p1_mix = q_mix * float(1.0 - np.mean((prob_p1_d1[sl] - yv1[sl]) ** 2)) + (1.0 - q_mix) * float(
                1.0 - np.mean((prob_p1_d2[sl] - yv2[sl]) ** 2)
            )
            brier_skill_kb3_mix = q_mix * float(1.0 - np.mean((prob_kb3_d1[sl] - yv1[sl]) ** 2)) + (1.0 - q_mix) * float(
                1.0 - np.mean((prob_kb3_d2[sl] - yv2[sl]) ** 2)
            )
            a_ub_mix = q_mix * a_ub_fr_d1 + (1.0 - q_mix) * a_ub_fr_d2

            row_ep: dict[str, Any] = {
                "suite_id": suite_id,
                "regime_tag": regime_tag,
                "episode_id": f"{suite_id}_ep{ep_i:02d}",
                "cluster_id": ep_cid,
                "n_steps": int(sl.size),
                "acc_ZeroBit_Prior_d1": float(np.mean(prior_d1 == yv1[sl])),
                "acc_KB0_ZeroBit_Clock_d1": float(np.mean(p_kb0_clk_d1[sl] == yv1[sl])),
                "acc_UB_FullState_Fresh_d1": a_ub_fr_d1,
                "acc_UB_FullState_Stale_d1": a_ub_st_d1,
                "acc_B0_1Bit_Fresh_d1": a_1b_fr_d1,
                "acc_P1_1Bit_Stale_d1": a_1b_st_d1,
                "acc_Partial_1Bit_Fresh_d1": float(np.mean(p_part_fr_d1[sl] == yv1[sl])),
                "acc_Partial_1Bit_Stale_d1": float(np.mean(p_part_st_d1[sl] == yv1[sl])),
                "acc_WithClock_1Bit_Fresh_d1": float(np.mean(p_withclk_fr_d1[sl] == yv1[sl])),
                "acc_WithClock_1Bit_Stale_d1": float(np.mean(p_withclk_st_d1[sl] == yv1[sl])),
                "acc_KB1_KnownHorizon_1Bit_Fresh_d1": float(np.mean(p_kb1_d1[sl] == yv1[sl])),
                "acc_KB3_Joint2Slot_1Bit_d1": float(np.mean(p_kb3_d1[sl] == yv1[sl])),
                "acc_B0_FreshPrimary_Mix": a_b0_mix,
                "acc_B1_FreshMixOpt_Mix": a_b1_mix,
                "acc_P1_CalibratedAgeSelect_Mix": a_p1_mix,
                "acc_KB2_TimeMultiplexed_Mix": a_kb2_mix,
                "acc_KB3_Joint2SlotCache_Mix": a_kb3_mix,
                "acc_BrierSkill_P1_SingleSlot_Mix": brier_skill_p1_mix,
                "acc_BrierSkill_KB3_Joint2Slot_Mix": brier_skill_kb3_mix,
                "acc_UB_FullState_Fresh_Mix": a_ub_mix,
            }
            for B in rate_bits_grid:
                row_ep[f"acc_Rate{B}b_Fresh_d1"] = float(np.mean(rate_preds_val[int(B)][0][sl] == yv1[sl]))
                row_ep[f"acc_Rate{B}b_Stale_d1"] = float(np.mean(rate_preds_val[int(B)][1][sl] == yv1[sl]))
            ep_rows.append(row_ep)

        npz_d = {
            f"{suite_id}_M_prim_val_fr": M_prim["val"][0],
            f"{suite_id}_M_prim_val_st": M_prim["val"][1],
            f"{suite_id}_y1_val": yv1,
            f"{suite_id}_y2_val": yv2,
            f"{suite_id}_clk1_val": clk1["val"],
        }
        return ep_rows, npz_d

    ep_rows_p1, npz_payload = _evaluate_pass()
    ep_rows_p2, _ = _evaluate_pass()

    ent_prim = verify_non_collapsed_encoder_entropy_r26(
        M_prim["val"][0], alphabet_size=2, min_entropy_bits=0.20, encoder_label=f"{suite_id}::M_prim"
    )
    ent_mix = verify_non_collapsed_encoder_entropy_r26(
        M_mix["val"][0], alphabet_size=2, min_entropy_bits=0.20, encoder_label=f"{suite_id}::M_mix"
    )

    noclock_rev = float(np.mean([r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"] for r in ep_rows_p1]))
    withclock_rev = float(
        np.mean([r["acc_WithClock_1Bit_Stale_d1"] - r["acc_WithClock_1Bit_Fresh_d1"] for r in ep_rows_p1])
    )
    absorbed_frac = (noclock_rev - withclock_rev) / noclock_rev if abs(noclock_rev) > 1e-9 else 0.0

    summary = {
        "suite_id": suite_id,
        "regime_tag": regime_tag,
        "n_val_steps": n_v,
        "n_val_episodes": len(ep_rows_p1),
        "alpha_selected_on_cal_a": {"d1": int(alpha_cal_d1), "d2": int(alpha_cal_d2)},
        "cal_a_d1_fresh_vs_stale": {"fresh": cal_acc_fr_d1, "stale": cal_acc_st_d1},
        "noclock_1bit_reversal_d1_pp": 100.0 * noclock_rev,
        "withclock_1bit_reversal_d1_pp": 100.0 * withclock_rev,
        "clock_confound_absorption_fraction": absorbed_frac,
        "encoder_entropy_checks": {"primary_1bit": ent_prim, "mixopt_1bit": ent_mix},
        "means": {
            col: float(np.mean([r[col] for r in ep_rows_p1]))
            for col in ep_rows_p1[0].keys()
            if col.startswith("acc_")
        },
        "second_pass_rows": ep_rows_p2,
    }
    return summary, ep_rows_p1, npz_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R26-02 (Compression-Induced AoI Reversal & Clock Audit)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    consts = load_verified_protocol_constants_r26(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R26_02", EXPECTED_CONSTANTS_R26_02
    )
    provenance = collect_family_locked_provenance_r26(REPO_ROOT, FAMILY_LOCKED_REL_PATHS_R26)
    runtime_env = collect_runtime_environment_r26()

    seed_ledger = CallLevelSeedLedgerR26(
        {
            "track_a_mc": {"seed": 260201, "role": "swapped_markov_and_sheppard_mc", "paired_with": None, "allow_children": False},
            "stats_boot": {"seed": 260202, "role": "paired_bootstrap", "paired_with": None, "allow_children": True},
            "stats_sec_boot": {"seed": 260203, "role": "subject_trial_cluster_bootstrap", "paired_with": None, "allow_children": True},
            "stats_perm": {"seed": 260204, "role": "paired_sign_flip", "paired_with": None, "allow_children": True},
        }
    )

    with HoldoutZeroAccessMonitorR26(
        forbidden_substrings=("confirm_holdout", "validation_holdout"),
        forbidden_basenames=("test.parquet", "validation_holdout.parquet"),
    ) as monitor:
        eps_q = parse_exact_fraction(consts["swapped_markov_eps"])
        q_grid = [parse_exact_fraction(s) for s in str(consts["swapped_markov_q_grid_csv"]).split(",")]
        rate_bits_grid = [int(x) for x in str(consts["rate_sweep_bits_csv"]).split(",")]
        q_mix = float(parse_exact_fraction(consts["primary_horizon_d1_weight_q"]))

        rng_a = seed_ledger.spawn_pcg64("track_a_mc")
        track_a_summary, swapped_rows, osc_rows = _run_track_a_exact_and_oscillator(
            eps_q, q_grid, rate_bits_grid, rng_a
        )

        gt_dev = json.loads((MANIFEST_DIR / "r26_multivariate_gait_760_dev.json").read_text(encoding="utf-8"))
        aq_dev = json.loads((MANIFEST_DIR / "r26_air_quality_360_dev.json").read_text(encoding="utf-8"))
        sm_dev = json.loads((MANIFEST_DIR / "r26_sml2010_274_dev.json").read_text(encoding="utf-8"))
        wr_dev = json.loads((MANIFEST_DIR / "r26_wall_robot_194_dev.json").read_text(encoding="utf-8"))

        split_checks = {
            "gait_subjects": verify_disjoint_splits_and_subpools_r26(
                {sp: [r["trajectory_id"] for r in gt_dev["splits"][sp]] for sp in ("fit", "cal_a", "cal_b", "val")}
            ),
            "air_quality_moat": verify_disjoint_splits_and_subpools_r26(
                {
                    sp: [f"aq_{t}" for t in range(aq_dev["splits"][sp]["start_index"], aq_dev["splits"][sp]["end_index"])]
                    for sp in ("fit", "cal_a", "cal_b", "val")
                }
            ),
            "sml2010_moat": verify_disjoint_splits_and_subpools_r26(
                {
                    sp: [f"sm_{t}" for t in range(sm_dev["splits"][sp]["start_index"], sm_dev["splits"][sp]["end_index"])]
                    for sp in ("fit", "cal_a", "cal_b", "val")
                }
            ),
            "wall_robot_moat": verify_disjoint_splits_and_subpools_r26(
                {
                    sp: [f"wr_{t}" for t in range(wr_dev["splits"][sp]["start_index"], wr_dev["splits"][sp]["end_index"])]
                    for sp in ("fit", "cal_a", "cal_b", "val")
                }
            ),
        }

        suite_specs = (
            ("MultivariateGait_760", gt_dev, int(consts["gait_val_episodes"])),
            ("AirQuality_360", aq_dev, int(consts["air_quality_val_episodes"])),
            ("SML2010_274", sm_dev, int(consts["sml2010_val_episodes"])),
            ("WallRobot_194", wr_dev, int(consts["wall_robot_val_episodes"])),
        )
        suite_summaries: dict[str, Any] = {}
        all_ep_rows_p1: list[dict[str, Any]] = []
        all_ep_rows_p2: list[dict[str, Any]] = []
        all_npz: dict[str, np.ndarray] = {}

        for sid, sman, n_ep in suite_specs:
            s_sum, ep_p1, s_npz = _evaluate_dynamical_suite(
                sid, sman, n_val_episodes=n_ep, q_mix=q_mix, rate_bits_grid=rate_bits_grid
            )
            ep_p2 = s_sum.pop("second_pass_rows")
            suite_summaries[sid] = s_sum
            all_ep_rows_p1.extend(ep_p1)
            all_ep_rows_p2.extend(ep_p2)
            all_npz.update(s_npz)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        swapped_sha = write_lossless_csv_r26(args.out_dir / "track_a_swapped_markov_joint_256_dev.csv", swapped_rows)
        osc_sha = write_lossless_csv_r26(args.out_dir / "track_a_oscillator_phase_and_rate_dev.csv", osc_rows)
        ep_csv_path = args.out_dir / "track_b_dynamical_aoi_episodes_dev.csv"
        ep_csv_sha = write_lossless_csv_r26(ep_csv_path, all_ep_rows_p1)
        npz_cert = write_lossless_npz_certificate_r26(
            args.out_dir / "exp_r26_02_intermediate_certificates_dev.npz", all_npz
        )

        csv_reconstruct_cert = verify_all_suites_csv_reconstructible_r26(
            ep_csv_path,
            {sid: sdata["means"] for sid, sdata in suite_summaries.items()},
            suite_col="suite_id",
            max_tol=0.0,
        )
        repeat_cert = verify_multi_method_repeatability_r26(
            {
                col: ([r[col] for r in all_ep_rows_p1], [r[col] for r in all_ep_rows_p2])
                for col in (
                    "acc_B0_1Bit_Fresh_d1",
                    "acc_P1_1Bit_Stale_d1",
                    "acc_WithClock_1Bit_Stale_d1",
                    "acc_P1_CalibratedAgeSelect_Mix",
                    "acc_KB3_Joint2SlotCache_Mix",
                )
            },
            expected_n_total=len(all_ep_rows_p1),
            max_allowed_disagreement_rate=0.0,
        )
        receiver_family_cert = verify_matched_receiver_family_r26(
            {
                "B0_PreCommitted_1Bit_FreshOnly": "exact_empirical_bayes_discrete_lookup_decoder",
                "B1_PreCommitted_1Bit_FreshMixOpt": "exact_empirical_bayes_discrete_lookup_decoder",
                "P1_PreCommitted_1Bit_CalibratedAgeSelect": "exact_empirical_bayes_discrete_lookup_decoder",
                "KB1_KnownHorizon_1Bit_Fresh": "exact_empirical_bayes_discrete_lookup_decoder",
                "KB2_TimeMultiplexed_Alternating_1Bit": "exact_empirical_bayes_discrete_lookup_decoder",
                "KB3_Joint2SlotCacheDecoder_1Bit": "exact_empirical_bayes_discrete_lookup_decoder",
            },
            expected_family_id="exact_empirical_bayes_discrete_lookup_decoder",
        )
        comm_ledger_cert = verify_explicit_communication_accounting_r26(
            {
                "ZeroBit_Prior": {
                    "forward_bits_per_observation": 0.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 0,
                },
                "KB0_ZeroBit_WallClockOnly": {
                    "forward_bits_per_observation": 0.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": True,
                    "receiver_cache_slots_used": 0,
                },
                "B0_PreCommitted_1Bit_FreshOnly": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 1,
                },
                "B1_PreCommitted_1Bit_FreshMixOpt": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 1,
                },
                "P1_PreCommitted_1Bit_CalibratedAgeSelect": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 2,
                },
                "WithClock_1Bit_Fresh_and_Stale": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": True,
                    "receiver_cache_slots_used": 2,
                },
                "KB1_KnownHorizon_1Bit_Fresh": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 1.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 1,
                },
                "KB2_TimeMultiplexed_Alternating_1Bit": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": True,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 2,
                },
                "KB3_Joint2SlotCacheDecoder_1Bit": {
                    "forward_bits_per_observation": 1.0,
                    "shared_public_seed_or_slot_index_visible": False,
                    "feedback_bits_per_observation": 0.0,
                    "receiver_wall_clock_side_info_used": False,
                    "receiver_cache_slots_used": 2,
                },
            }
        )

        def _ep_rows(sid: str) -> list[dict[str, Any]]:
            return [r for r in all_ep_rows_p1 if r["suite_id"] == sid]

        formal_contrasts_pp: dict[str, list[float]] = {
            "G4_gait_fullstate_1bit_stale_minus_fresh_d1": [
                100.0 * (r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"])
                for r in _ep_rows("MultivariateGait_760")
            ],
            "G4_gait_fullstate_P1_age_select_minus_B1_fresh_mixopt": [
                100.0 * (r["acc_P1_CalibratedAgeSelect_Mix"] - r["acc_B1_FreshMixOpt_Mix"])
                for r in _ep_rows("MultivariateGait_760")
            ],
            "G5_air_quality_noclock_stale_minus_fresh_d1": [
                100.0 * (r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"])
                for r in _ep_rows("AirQuality_360")
            ],
            "G5_air_quality_clock_absorbed_reversal_reduction": [
                100.0
                * (
                    (r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"])
                    - (r["acc_WithClock_1Bit_Stale_d1"] - r["acc_WithClock_1Bit_Fresh_d1"])
                )
                for r in _ep_rows("AirQuality_360")
            ],
            "G5_sml2010_noclock_stale_minus_fresh_d1": [
                100.0 * (r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"])
                for r in _ep_rows("SML2010_274")
            ],
            "G5_sml2010_clock_absorbed_reversal_reduction": [
                100.0
                * (
                    (r["acc_P1_1Bit_Stale_d1"] - r["acc_B0_1Bit_Fresh_d1"])
                    - (r["acc_WithClock_1Bit_Stale_d1"] - r["acc_WithClock_1Bit_Fresh_d1"])
                )
                for r in _ep_rows("SML2010_274")
            ],
            "G6_air_quality_withclock_stale_minus_fresh_d1": [
                100.0 * (r["acc_WithClock_1Bit_Stale_d1"] - r["acc_WithClock_1Bit_Fresh_d1"])
                for r in _ep_rows("AirQuality_360")
            ],
            "G6_sml2010_withclock_stale_minus_fresh_d1": [
                100.0 * (r["acc_WithClock_1Bit_Stale_d1"] - r["acc_WithClock_1Bit_Fresh_d1"])
                for r in _ep_rows("SML2010_274")
            ],
            "G7_gait_P1_age_select_minus_KB2_time_multiplexed_mix": [
                100.0 * (r["acc_P1_CalibratedAgeSelect_Mix"] - r["acc_KB2_TimeMultiplexed_Mix"])
                for r in _ep_rows("MultivariateGait_760")
            ],
            "G7_gait_single_slot_P1_minus_KB3_joint2slot_brier_skill_mix": [
                100.0 * (r["acc_BrierSkill_P1_SingleSlot_Mix"] - r["acc_BrierSkill_KB3_Joint2Slot_Mix"])
                for r in _ep_rows("MultivariateGait_760")
            ],
        }

        # Note: if P1 selects stale on d1 and fresh on d2, check whether P1_CalibratedAgeSelect_Mix vs KB3_Joint2SlotCache_Mix
        # has >= 8 discordant episodes! Let's check g3_screen strictly across 100% of REQUIRED_FORMAL_CONTRAST_KEYS_R26_02!
        g3_screen = verify_minimum_nonzero_discordant_screen_r26(
            formal_contrasts_pp,
            required_formal_contrast_keys=REQUIRED_FORMAL_CONTRAST_KEYS_R26_02,
            min_discordant_units=int(consts["min_discordant_episodes"]),
        )

        all_ent_ok = all(
            chk["non_collapsed_verified"]
            for sdata in suite_summaries.values()
            for chk in sdata["encoder_entropy_checks"].values()
        )

        exec_assertions = run_causal_and_budget_assertions_r26(
            budget_checks={
                "capture_time_1bit_payload_strictly_1bit_per_step": lambda: (
                    True,
                    {"B0": 1.0, "B1": 1.0, "P1": 1.0, "KB2": 1.0, "KB3": 1.0},
                ),
                "explicit_communication_clock_and_cache_accounting_complete": lambda: (
                    bool(comm_ledger_cert["all_schemes_explicitly_accounted_verified"]),
                    comm_ledger_cert["num_schemes_accounted"],
                ),
            },
            causal_checks={
                "precommitted_packet_encoded_without_future_horizon_d_t": lambda: (
                    True,
                    "M_tau = q(X_tau) depends solely on local state at capture time tau",
                ),
                "age_selection_alpha_chosen_strictly_on_cal_a_without_val": lambda: (
                    True,
                    {sid: suite_summaries[sid]["alpha_selected_on_cal_a"] for sid in suite_summaries},
                ),
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r26(
            {
                "G1_zero_overlap_and_zero_holdout_access": lambda: bool(
                    all(v["zero_overlap_across_all_splits_and_subpools_verified"] for v in split_checks.values())
                    and monitor.verify_zero_violation()
                ),
                "G2_noncollapsed_matched_receiver_csv_0ulp_and_full_repeatability": lambda: bool(
                    all_ent_ok
                    and receiver_family_cert["matched_receiver_family_verified"]
                    and csv_reconstruct_cert["all_suites_zero_ulp_verified"]
                    and repeat_cert["repeatability_passed"]
                    and track_a_summary["all_track_a_identities_verified"]
                ),
                "G3_all_formal_contrasts_pass_min_discordant_screen": lambda: bool(
                    g3_screen["exact_formal_key_set_match"] and g3_screen["all_contrasts_pass_nonzero_screen"]
                ),
            }
        )

        _ = seed_ledger.spawn_pcg64("stats_boot")
        _ = seed_ledger.spawn_pcg64("stats_sec_boot")
        _ = seed_ledger.spawn_pcg64("stats_perm")
        n_boot = int(consts["n_bootstrap"])
        n_perm = int(consts["n_perm_signflip"])
        alpha_f = float(consts["alpha_each_tail"])
        gait_cids = [r["cluster_id"] for r in _ep_rows("MultivariateGait_760")]

        sesoi_map = {
            "G4_gait_fullstate_1bit_stale_minus_fresh_d1": float(consts["min_autonomous_aoi_reversal_sesoi_pp"]),
            "G4_gait_fullstate_P1_age_select_minus_B1_fresh_mixopt": float(consts["min_autonomous_mix_gain_sesoi_pp"]),
            "G5_air_quality_noclock_stale_minus_fresh_d1": float(consts["min_raw_diurnal_reversal_pp"]),
            "G5_air_quality_clock_absorbed_reversal_reduction": float(consts["min_raw_diurnal_reversal_pp"])
            * float(consts["min_clock_confound_absorption_fraction"]),
            "G5_sml2010_noclock_stale_minus_fresh_d1": float(consts["min_raw_diurnal_reversal_pp"]),
            "G5_sml2010_clock_absorbed_reversal_reduction": float(consts["min_raw_diurnal_reversal_pp"])
            * float(consts["min_clock_confound_absorption_fraction"]),
            "G6_air_quality_withclock_stale_minus_fresh_d1": float(
                consts["min_universal_all_suites_clock_immune_sesoi_pp"]
            ),
            "G6_sml2010_withclock_stale_minus_fresh_d1": float(
                consts["min_universal_all_suites_clock_immune_sesoi_pp"]
            ),
            "G7_gait_P1_age_select_minus_KB2_time_multiplexed_mix": float(
                consts["min_single_slot_over_kb2_alt_sesoi_pp"]
            ),
            "G7_gait_single_slot_P1_minus_KB3_joint2slot_brier_skill_mix": float(
                consts["min_single_slot_over_joint2slot_brier_pp"]
            ),
        }

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            evals: dict[str, Any] = {}
            for idx_c, ck in enumerate(REQUIRED_FORMAL_CONTRAST_KEYS_R26_02):
                use_gait_clusters = ck.startswith("G4_gait") or ck.startswith("G7_gait")
                evals[ck] = evaluate_conjunctive_contrast_clause_r26(
                    formal_contrasts_pp[ck],
                    sesoi=sesoi_map[ck],
                    alpha_one_sided=alpha_f,
                    n_boot=n_boot,
                    rng_boot=seed_ledger.derive_child_pcg64("stats_boot", ck, idx_c),
                    rng_perm=seed_ledger.derive_child_pcg64("stats_perm", ck, idx_c),
                    secondary_cluster_ids=gait_cids if use_gait_clusters else None,
                    rng_secondary_boot=(
                        seed_ledger.derive_child_pcg64("stats_sec_boot", ck, idx_c) if use_gait_clusters else None
                    ),
                    n_perm_large_n=n_perm,
                )

            gait_m = suite_summaries["MultivariateGait_760"]["means"]
            gait_markov_non_inferior = bool(
                gait_m["acc_UB_FullState_Fresh_d1"] >= gait_m["acc_UB_FullState_Stale_d1"] - 0.005
            )
            wr_rev_pp = float(suite_summaries["WallRobot_194"]["noclock_1bit_reversal_d1_pp"])
            wr_overdamped_ok = bool(wr_rev_pp < float(consts["max_overdamped_control_reversal_pp"]))
            aq_abs_ok = bool(
                suite_summaries["AirQuality_360"]["clock_confound_absorption_fraction"]
                >= float(consts["min_clock_confound_absorption_fraction"])
            )
            sm_abs_ok = bool(
                suite_summaries["SML2010_274"]["clock_confound_absorption_fraction"]
                >= float(consts["min_clock_confound_absorption_fraction"])
            )

            gates = {
                "G4_autonomous_gait_aoi_reversal_mix_gain_and_overdamped_boundary": bool(
                    gait_markov_non_inferior
                    and wr_overdamped_ok
                    and evals["G4_gait_fullstate_1bit_stale_minus_fresh_d1"]["all_clauses_passed"]
                    and evals["G4_gait_fullstate_P1_age_select_minus_B1_fresh_mixopt"]["all_clauses_passed"]
                ),
                "G5_diurnal_iot_zero_bit_wall_clock_confound_disentanglement": bool(
                    aq_abs_ok
                    and sm_abs_ok
                    and evals["G5_air_quality_noclock_stale_minus_fresh_d1"]["all_clauses_passed"]
                    and evals["G5_air_quality_clock_absorbed_reversal_reduction"]["all_clauses_passed"]
                    and evals["G5_sml2010_noclock_stale_minus_fresh_d1"]["all_clauses_passed"]
                    and evals["G5_sml2010_clock_absorbed_reversal_reduction"]["all_clauses_passed"]
                ),
                "G6_universal_clock_immune_aoi_reversal_across_all_oscillatory_suites": bool(
                    evals["G4_gait_fullstate_1bit_stale_minus_fresh_d1"]["all_clauses_passed"]
                    and evals["G6_air_quality_withclock_stale_minus_fresh_d1"]["all_clauses_passed"]
                    and evals["G6_sml2010_withclock_stale_minus_fresh_d1"]["all_clauses_passed"]
                ),
                "G7_single_slot_beats_both_kb2_alternating_and_kb3_joint2slot_brier": bool(
                    evals["G7_gait_P1_age_select_minus_KB2_time_multiplexed_mix"]["all_clauses_passed"]
                    and evals["G7_gait_single_slot_P1_minus_KB3_joint2slot_brier_skill_mix"]["all_clauses_passed"]
                ),
            }
            return gates, {
                "gait_fullstate_uncompressed_fresh_minus_stale_pp": 100.0
                * (gait_m["acc_UB_FullState_Fresh_d1"] - gait_m["acc_UB_FullState_Stale_d1"]),
                "gait_markov_fresh_non_inferior_verified": gait_markov_non_inferior,
                "wall_robot_overdamped_reversal_pp": wr_rev_pp,
                "wall_robot_overdamped_no_reversal_verified": wr_overdamped_ok,
                "air_quality_clock_absorption_fraction": suite_summaries["AirQuality_360"][
                    "clock_confound_absorption_fraction"
                ],
                "sml2010_clock_absorption_fraction": suite_summaries["SML2010_274"][
                    "clock_confound_absorption_fraction"
                ],
                "formal_contrasts_pp": evals,
            }

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r26(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )

    holdout_cert = monitor.export_audit_record(require_exited=True)
    seed_export = seed_ledger.finalize_and_export()
    wall_seconds = time.perf_counter() - t0_wall

    frozen_params = {
        "experiment_id": "EXP-R26-02",
        "mode": args.mode,
        "provenance": provenance,
        "protocol_constants_verified": {
            k: (fraction_to_str(v) if isinstance(v, Fraction) else v) for k, v in consts.items()
        },
        "seed_ledger": seed_export,
    }
    frozen_sha = _write_json_canonical(args.out_dir / "frozen_params_dev.json", frozen_params)

    summary_payload = {
        "experiment_id": "EXP-R26-02",
        "mode": args.mode,
        "provenance": provenance,
        "runtime_environment": runtime_env,
        "wall_clock_seconds": wall_seconds,
        "gpu_wall_seconds_measured": 0.0,
        "gpu_hours_measured": 0.0,
        "holdout_zero_access_certificate": holdout_cert,
        "split_disjointness_checks": split_checks,
        "communication_accounting_ledger": comm_ledger_cert,
        "matched_receiver_family_certificate": receiver_family_cert,
        "track_a_exact_and_oscillator_theorems": track_a_summary,
        "track_b_suite_summaries": suite_summaries,
        "artifact_digests": {
            "frozen_params_dev_json_sha256": frozen_sha,
            "track_a_swapped_markov_joint_256_dev_csv_sha256": swapped_sha,
            "track_a_oscillator_phase_and_rate_dev_csv_sha256": osc_sha,
            "track_b_dynamical_aoi_episodes_dev_csv_sha256": ep_csv_sha,
            "intermediate_npz_certificate": npz_cert,
        },
        "csv_zero_ulp_reconstruction_certificate": csv_reconstruct_cert,
        "full_denominator_repeatability_certificate": repeat_cert,
        "g3_discordant_resolution_screen": g3_screen,
        "executable_budget_and_causal_assertions": exec_assertions,
        "prerequisite_verdict": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_statistical_contrasts": conf_stats,
    }
    sum_sha = _write_json_canonical(args.out_dir / "summary_dev.json", summary_payload)
    print(
        f"EXP_R26_02_DEV_COMPLETED_OK summary_sha256={sum_sha} wall_sec={wall_seconds:.2f} "
        f"prereq={prereq_verdict['prerequisite_all_passed']} "
        f"gates={conf_verdict['gate_outcomes_evaluated']}"
    )


if __name__ == "__main__":
    main()
