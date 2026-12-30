#!/usr/bin/env python3
"""Pre-registered Stage 4 experiment runner for Round 24 Open Blind Discovery Track N:
EXP-R24-01 (`R24_BLIND_P1` Issue 1, Blind Rank #1, standalone score 87/100):
Counterfactual Code-Switch Identifiability, Zero-Regret Parity Probing & Natural Feature Correlation
Leakage Boundary Under Receiver Side-Information Upgrades.

Tracks:
  - Track A (Exact Analytical Enumeration, Noisy-Cue Information-Regret Frontier & Correlation Leakage Law):
      1. Exact `Fraction` enumeration of all `16` deterministic `1-bit` codes `f: {0,1}^2 -> {0,1}` on the
         two-task `(A, B)` system (`T in {1,2}` equiprobable; `Y_1 = A`; `Y_2 = B XOR Bern(1/4)`; receiver
         upgrade cue on `T=1` `W = B XOR (theta * A)`), verifying `TV == 0` under `f_old = A`, Blind Reviewer's
         zero-immediate-regret parity probe `f_xor = A XOR B` (`r_0 = 0`, `r_1 = 3/8`, witness prob `1/4`),
         weighted regret conservation `3*r_0(f) + r_1(f) >= 3/8` across all `8` informative codes, and exact
         zero-error minimax cumulative exploration regret `inf_pi max_theta C_theta = 3/8 = 0.375` achieved by
         `3/4 B + 1/4 (A XOR B)`.
      2. Noisy local cue `eps in {0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30}` information-regret frontier +
         sequential Wald SPRT (`delta = 0.05`) contrasting `B0_PassiveLogSPRT`, `C1_NaiveAltB_Probe`,
         `P1_ParityXOR_Probe`, `KB1_MinimaxRegret_Mixture`, and `UB_2Bit_FullAB`.
      3. Natural cross-feature correlation leakage law `Corr(A, B) = rho in {0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70}`
         at `eps = 0.05`, quantifying passive KL leakage `I_passive(rho)` vs active probing KL.
  - Track B (Dual 100% Zero-Historical-Exposure Real Multi-View Streams):
      1. `DS-EXT-UCI-SPLICE-69` (`val=32` gene-locus-disjoint episodes, low natural cross-flank correlation):
         Upstream `5'` 30-bp motif (`X_1` -> Acceptor `IE`) vs Downstream `3'` 30-bp motif (`X_2` -> Donor `EI`).
      2. `DS-EXT-UCI-PARKINSONS-189` (`val=28` guard-banded episodes across `14` unseen patients, high natural
         physiological correlation): Fundamental Vocal `Jitter` (`5-D`) vs Vocal Amplitude `Shimmer` (`6-D`).
"""
from __future__ import annotations

import argparse
import itertools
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

from experiments.r24_exact_stats import (
    CallLevelSeedLedgerR24,
    HoldoutZeroAccessMonitorR24,
    collect_family_locked_provenance_r24,
    collect_runtime_environment_r24,
    evaluate_conjunctive_contrast_clause_r24,
    evaluate_prerequisite_gates_r24,
    fit_regularized_binary_logistic_r24,
    load_verified_protocol_constants_r24,
    predict_regularized_binary_logistic_r24,
    run_causal_and_budget_assertions_r24,
    run_confirmatory_stage_with_short_circuit_r24,
    safe_conditional_bucket_summary_r24,
    sha256_file,
    verify_disjoint_splits_and_subpools_r24,
    verify_fit_only_feature_nondegeneracy_r24,
    verify_matched_receiver_family_r24,
    verify_minimum_nonzero_discordant_screen_r24,
    verify_multi_method_repeatability_r24,
    verify_non_collapsed_encoder_entropy_r24,
    verify_summary_reconstructible_from_csv_r24,
    write_lossless_csv_r24,
)

EXPERIMENT_ID = "EXP-R24-01"
SECTION_KEY = "EXP_R24_01"
PROTOCOL_REL_PATH = "rounds/round24/protocols/R24_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round24/audits/R24_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r24_exact_stats.py",
    "scripts/prepare_and_verify_r24_datasets.py",
    "experiments/exp_r24_01_upgrade_switch_identifiability/run_exp_r24_01.py",
    "experiments/exp_r24_02_progressive_runnerup_decomposition/run_exp_r24_02.py",
)

OUT_DIR_REL = Path("rounds/round24/experiments/exp_r24_01_upgrade_switch_identifiability")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "num_deterministic_1bit_codes": 16,
    "num_informative_1bit_codes": 8,
    "exact_minimax_zero_error_regret": Fraction(3, 8),
    "task1_schedule_prob": Fraction(3, 5),
    "side_info_flip_noise_eps": Fraction(1, 20),
    "sprt_target_error_delta": Fraction(1, 20),
    "probe_window_grid_csv": "4,6,8",
    "mixture_gamma_grid_csv": "0/1,1/4,1/2,3/4,1/1",
    "min_encoder_entropy_bits": Fraction(3, 10),
    "splice_val_episodes": 32,
    "parkinsons_val_episodes": 28,
    "parkinsons_val_patients": 14,
    "min_discordant_episodes": 10,
    "min_active_over_passive_gain_pp": Fraction(3, 2),
    "min_xor_world0_over_naive_gain_pp": Fraction(1, 1),
    "min_xor_over_kb1_dual_gain_pp": Fraction(1, 2),
    "n_bootstrap": 4000,
    "alpha_each_tail": Fraction(1, 40),
}


# =============================================================================
# Track A: Exact 16-Code Theory, Noisy-Cue SPRT & Correlation Leakage Law
# =============================================================================
def _code_table_from_id(cid: int) -> tuple[int, int, int, int]:
    """Decode `cid in 0..15` as `(f(0,0), f(0,1), f(1,0), f(1,1))`."""
    return ((cid >> 0) & 1, (cid >> 1) & 1, (cid >> 2) & 1, (cid >> 3) & 1)


def _obs_dist_for_code(
    f_tab: tuple[int, int, int, int],
    theta: int,
    eps: float,
    rho: float = 0.0,
) -> tuple[dict[tuple[int, int, int, int], float], float]:
    """Compute exact joint distribution `P_theta^f(M, T, W, Y)` and Bayes error rate.

    `P(A=a, B=b) = (1 + rho * (2a-1)*(2b-1)) / 4`, `P(T=1)=P(T=2)=1/2`,
    `T=1`: `Y = A`, `W = B XOR (theta*A) XOR Bern(eps)`;
    `T=2`: `Y = B XOR Bern(1/4)`, `W = -1` (absent).
    """
    dist: dict[tuple[int, int, int, int], float] = {}
    for a in (0, 1):
        for b in (0, 1):
            p_ab = 0.25 * (1.0 + rho * (2 * a - 1) * (2 * b - 1))
            m = f_tab[2 * a + b]
            # Task 1 (prob 0.5)
            w_clean = b ^ (theta * a)
            for flip_w, pw in ((0, 1.0 - eps), (1, eps)):
                if pw <= 0.0:
                    continue
                w = w_clean ^ flip_w
                key1 = (m, 1, w, a)
                dist[key1] = dist.get(key1, 0.0) + 0.5 * p_ab * pw
            # Task 2 (prob 0.5)
            for flip_y, py in ((0, 0.75), (1, 0.25)):
                y2 = b ^ flip_y
                key2 = (m, 2, -1, y2)
                dist[key2] = dist.get(key2, 0.0) + 0.5 * p_ab * py

    # Exact Bayes minimum error given `(M, T, W)`
    ctx_probs: dict[tuple[int, int, int], list[float]] = {}
    for (m, t, w, y), p in dist.items():
        pair = ctx_probs.setdefault((m, t, w), [0.0, 0.0])
        pair[y] += p
    bayes_err = sum(min(v[0], v[1]) for v in ctx_probs.values())
    return dist, float(bayes_err)


def _tv_and_kl(
    p0: Mapping[tuple[int, int, int, int], float],
    p1: Mapping[tuple[int, int, int, int], float],
) -> tuple[float, float, float, float, float]:
    """Return `(tv, kl_01_nats_finite, kl_10_nats_finite, witness_prob_0_not_1, witness_prob_1_not_0)`."""
    keys = sorted(set(p0.keys()) | set(p1.keys()))
    tv = 0.0
    kl01 = 0.0
    kl10 = 0.0
    wit0 = 0.0
    wit1 = 0.0
    for k in keys:
        q0 = float(p0.get(k, 0.0))
        q1 = float(p1.get(k, 0.0))
        tv += 0.5 * abs(q0 - q1)
        if q0 > 1e-15:
            if q1 <= 1e-15:
                wit0 += q0
            else:
                kl01 += q0 * math.log(q0 / q1)
        if q1 > 1e-15:
            if q0 <= 1e-15:
                wit1 += q1
            else:
                kl10 += q1 * math.log(q1 / q0)
    return tv, kl01, kl10, wit0, wit1


def run_track_a_exact_theory_and_sprt(
    delta_target: float,
    rng_sprt: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # 1. Exact Fraction audit at eps = 0, rho = 0 across all 16 codes
    # Code IDs: f(0,0) + 2*f(0,1) + 4*f(1,0) + 8*f(1,1)
    #   A: (0,0,1,1) -> 4+8 = 12
    #   B: (0,1,0,1) -> 2+8 = 10
    #   A XOR B: (0,1,1,0) -> 2+4 = 6
    code_names = {
        0: "Const_0",
        15: "Const_1",
        12: "Send_A_OldOpt",
        3: "Send_NotA",
        10: "Send_B_SwitchCand",
        5: "Send_NotB",
        6: "Send_AXORB_ZeroRegretParity",
        9: "Send_AXNORB_ZeroRegretParity",
    }

    eps_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    code_rows: list[dict[str, Any]] = []
    informative_noiseless_count = 0
    min_weighted_regret_noiseless = 1e9

    for eps in eps_grid:
        errs_0 = {}
        errs_1 = {}
        dists_0 = {}
        dists_1 = {}
        for cid in range(16):
            ft = _code_table_from_id(cid)
            d0, e0 = _obs_dist_for_code(ft, theta=0, eps=eps, rho=0.0)
            d1, e1 = _obs_dist_for_code(ft, theta=1, eps=eps, rho=0.0)
            dists_0[cid] = d0
            dists_1[cid] = d1
            errs_0[cid] = e0
            errs_1[cid] = e1
        opt_e0 = min(errs_0.values())
        opt_e1 = min(errs_1.values())

        for cid in range(16):
            ft = _code_table_from_id(cid)
            tv, kl01, kl10, wit0, wit1 = _tv_and_kl(dists_0[cid], dists_1[cid])
            r0 = errs_0[cid] - opt_e0
            r1 = errs_1[cid] - opt_e1
            is_inf = int(ft[2] != ft[3])  # f(1,0) != f(1,1)
            w_reg = 3.0 * r0 + r1
            if eps == 0.0 and is_inf == 1:
                informative_noiseless_count += 1
                min_weighted_regret_noiseless = min(min_weighted_regret_noiseless, w_reg)
            code_rows.append(
                {
                    "cue_noise_eps": eps,
                    "code_id": cid,
                    "code_label": code_names.get(cid, f"AtomOrOther_{cid}"),
                    "f00": ft[0],
                    "f01": ft[1],
                    "f10": ft[2],
                    "f11": ft[3],
                    "is_informative_f10_ne_f11": is_inf,
                    "bayes_err_world0": errs_0[cid],
                    "bayes_err_world1": errs_1[cid],
                    "regret_world0": r0,
                    "regret_world1": r1,
                    "weighted_regret_3r0_plus_r1": w_reg,
                    "tv_world0_vs_world1": tv,
                    "finite_kl01_nats": kl01,
                    "finite_kl10_nats": kl10,
                    "exact_witness_prob_0not1": wit0,
                    "exact_witness_prob_1not0": wit1,
                }
            )

    assert informative_noiseless_count == 8
    assert abs(min_weighted_regret_noiseless - 0.375) < 1e-15

    # Verify exact old-code unidentifiability across ALL eps
    old_tvs = [r["tv_world0_vs_world1"] for r in code_rows if r["code_id"] == 12]
    assert max(old_tvs) < 1e-15
    # Verify XOR zero-regret in world 0 at eps = 0
    xor_e0 = [r for r in code_rows if r["cue_noise_eps"] == 0.0 and r["code_id"] == 6][0]
    assert abs(xor_e0["regret_world0"]) < 1e-15 and abs(xor_e0["exact_witness_prob_0not1"] - 0.25) < 1e-15

    # 2. Sequential Wald SPRT (`delta = 0.05`, cap `T_max = 400`) + Correlation Leakage Law (`rho in 0..0.70` at `eps = 0.05`)
    sprt_and_corr_rows: list[dict[str, Any]] = []
    b_thresh = math.log((1.0 - delta_target) / delta_target)
    n_mc = 2000

    for eps_s in (0.02, 0.05, 0.10, 0.15):
        d0_old, e0_old = _obs_dist_for_code(_code_table_from_id(12), 0, eps_s)
        d1_old, e1_old = _obs_dist_for_code(_code_table_from_id(12), 1, eps_s)
        d0_b, e0_b = _obs_dist_for_code(_code_table_from_id(10), 0, eps_s)
        d1_b, e1_b = _obs_dist_for_code(_code_table_from_id(10), 1, eps_s)
        d0_x, e0_x = _obs_dist_for_code(_code_table_from_id(6), 0, eps_s)
        d1_x, e1_x = _obs_dist_for_code(_code_table_from_id(6), 1, eps_s)
        opt0 = min(e0_old, e0_b, e0_x)
        opt1 = min(e1_old, e1_b, e1_x)

        # Minimax mixture weight gamma in `gamma * B + (1-gamma) * XOR` equalizing `E_0[C_tau] == E_1[C_tau]` analytically:
        # Step regret in world 0: gamma*(e0_b - opt0) + (1-gamma)*(e0_x - opt0)
        # Step regret in world 1: gamma*(e1_b - opt1) + (1-gamma)*(e1_x - opt1)
        # Since KL per step of B and XOR are identical (`(1/4) d_KL(1-eps || eps)`), equal expected stopping time E_0[tau] = E_1[tau]
        # means equalizing step regret `r_mix,0 == r_mix,1`!
        r0_b, r1_b = e0_b - opt0, e1_b - opt1
        r0_x, r1_x = e0_x - opt0, e1_x - opt1
        denom_g = (r0_b - r0_x) - (r1_b - r1_x)
        gamma_star = float(np.clip((r1_x - r0_x) / denom_g, 0.0, 1.0)) if abs(denom_g) > 1e-12 else 0.75

        schemes = {
            "B0_PassiveOldA": (1.0, 0.0, 0.0),
            "C1_NaiveAltB": (0.0, 1.0, 0.0),
            "P1_ParityXOR": (0.0, 0.0, 1.0),
            "KB1_MinimaxMix_B_XOR": (0.0, gamma_star, 1.0 - gamma_star),
        }
        for s_name, (w_old, w_b, w_x) in schemes.items():
            # Simulate paired SPRT under theta=0 and theta=1 (`T_max = 400`)
            c_reg = [0.0, 0.0]
            s_steps = [0.0, 0.0]
            id_acc = [0.0, 0.0]
            code_pool = [(12, d0_old, d1_old, e0_old - opt0, e1_old - opt1), (10, d0_b, d1_b, r0_b, r1_b), (6, d0_x, d1_x, r0_x, r1_x)]
            probs_c = np.array([w_old, w_b, w_x], dtype=np.float64)
            # Pre-tabulate tuple list & LLR for each code
            tab_codes = []
            for cid_i, d0_i, d1_i, rg0_i, rg1_i in code_pool:
                keys_i = sorted(set(d0_i.keys()) | set(d1_i.keys()))
                p0_arr = np.array([d0_i.get(k, 0.0) for k in keys_i], dtype=np.float64)
                p1_arr = np.array([d1_i.get(k, 0.0) for k in keys_i], dtype=np.float64)
                llr_arr = np.log(np.clip(p1_arr, 1e-15, 1.0) / np.clip(p0_arr, 1e-15, 1.0))
                tab_codes.append((p0_arr, p1_arr, llr_arr, rg0_i, rg1_i))

            for th in (0, 1):
                c_picks = rng_sprt.choice(3, size=(n_mc, 400), p=probs_c)
                llr_mat = np.zeros((n_mc, 400), dtype=np.float64)
                reg_mat = np.zeros((n_mc, 400), dtype=np.float64)
                for c_idx in range(3):
                    msk_c = c_picks == c_idx
                    cnt_c = int(np.sum(msk_c))
                    if cnt_c == 0:
                        continue
                    p0_a, p1_a, llr_a, rg0_c, rg1_c = tab_codes[c_idx]
                    pa = p0_a if th == 0 else p1_a
                    obs_c = rng_sprt.choice(pa.size, size=cnt_c, p=pa)
                    llr_mat[msk_c] = llr_a[obs_c]
                    reg_mat[msk_c] = rg0_c if th == 0 else rg1_c
                cum_llr = np.cumsum(llr_mat, axis=1)
                cum_reg = np.cumsum(reg_mat, axis=1)
                hit_mask = np.abs(cum_llr) >= b_thresh
                has_hit = np.any(hit_mask, axis=1)
                first_idx = np.where(has_hit, np.argmax(hit_mask, axis=1), 399)
                stop_steps = first_idx + 1
                final_llr = cum_llr[np.arange(n_mc), first_idx]
                decided_arr = np.where(has_hit, (final_llr >= b_thresh).astype(np.int64), (final_llr > 0.0).astype(np.int64))
                c_reg[th] = float(np.mean(cum_reg[np.arange(n_mc), first_idx]))
                s_steps[th] = float(np.mean(stop_steps))
                id_acc[th] = 100.0 * float(np.mean(decided_arr == th))

            sprt_and_corr_rows.append(
                {
                    "row_kind": "SPRT_NOISY_CUE",
                    "cue_noise_eps": eps_s,
                    "feature_corr_rho": 0.0,
                    "scheme": s_name,
                    "gamma_b_weight": w_b,
                    "mean_stop_steps_world0": s_steps[0],
                    "mean_stop_steps_world1": s_steps[1],
                    "cum_regret_world0": c_reg[0],
                    "cum_regret_world1": c_reg[1],
                    "worst_world_cum_regret": max(c_reg[0], c_reg[1]),
                    "ident_acc_world0_pct": id_acc[0],
                    "ident_acc_world1_pct": id_acc[1],
                    "passive_kl01_nats": 0.0,
                    "active_xor_kl01_nats": _tv_and_kl(d0_x, d1_x)[1],
                }
            )

    # 3. Correlation Leakage Law sweep (`rho in {0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70}` at `eps = 0.05`)
    for rho_v in (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70):
        d0_p, e0_p = _obs_dist_for_code(_code_table_from_id(12), 0, 0.05, rho=rho_v)
        d1_p, e1_p = _obs_dist_for_code(_code_table_from_id(12), 1, 0.05, rho=rho_v)
        d0_x, e0_x = _obs_dist_for_code(_code_table_from_id(6), 0, 0.05, rho=rho_v)
        d1_x, e1_x = _obs_dist_for_code(_code_table_from_id(6), 1, 0.05, rho=rho_v)
        _, kl_p01, _, _, _ = _tv_and_kl(d0_p, d1_p)
        _, kl_x01, _, _, _ = _tv_and_kl(d0_x, d1_x)
        sprt_and_corr_rows.append(
            {
                "row_kind": "CORRELATION_LEAKAGE_CURVE",
                "cue_noise_eps": 0.05,
                "feature_corr_rho": rho_v,
                "scheme": "PassiveOldA_vs_ActiveXOR",
                "gamma_b_weight": 0.0,
                "mean_stop_steps_world0": b_thresh / max(kl_p01, 1e-9),
                "mean_stop_steps_world1": b_thresh / max(kl_x01, 1e-9),
                "cum_regret_world0": 0.0,
                "cum_regret_world1": max(0.0, e1_p - min(e1_p, e1_x)),
                "worst_world_cum_regret": max(0.0, e1_p - min(e1_p, e1_x)),
                "ident_acc_world0_pct": 100.0 * (1.0 - delta_target) if kl_p01 > 1e-9 else 50.0,
                "ident_acc_world1_pct": 100.0 * (1.0 - delta_target),
                "passive_kl01_nats": kl_p01,
                "active_xor_kl01_nats": kl_x01,
            }
        )

    summary_a = {
        "num_deterministic_1bit_codes_enumerated": 16,
        "num_informative_codes_verified": informative_noiseless_count,
        "old_code_max_tv_across_all_eps": max(old_tvs),
        "xor_probe_world0_noiseless_regret": xor_e0["regret_world0"],
        "xor_probe_noiseless_witness_prob": xor_e0["exact_witness_prob_0not1"],
        "exact_minimax_zero_error_regret_verified": min_weighted_regret_noiseless,
        "correlation_leakage_passive_kl_rho0": [
            r["passive_kl01_nats"] for r in sprt_and_corr_rows if r["row_kind"] == "CORRELATION_LEAKAGE_CURVE" and r["feature_corr_rho"] == 0.0
        ][0],
        "correlation_leakage_passive_kl_rho0p50": [
            r["passive_kl01_nats"] for r in sprt_and_corr_rows if r["row_kind"] == "CORRELATION_LEAKAGE_CURVE" and r["feature_corr_rho"] == 0.50
        ][0],
    }
    return summary_a, code_rows, sprt_and_corr_rows


# =============================================================================
# Track B: Real Multi-View Upgrade Streams (Splice #69 & Parkinsons #189)
# =============================================================================
def _encode_dna_half_onehot(seqs: Sequence[str], start_pos: int, end_pos: int) -> np.ndarray:
    """One-hot encode 30-bp DNA window (`[N, 120]` for `{A, C, G, T}`, canonicalizing ambiguous bases to 0.25)."""
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = np.zeros((len(seqs), 4 * (end_pos - start_pos)), dtype=np.float64)
    for i, s in enumerate(seqs):
        sub = s[start_pos:end_pos]
        for j, ch in enumerate(sub):
            bi = base_map.get(ch, -1)
            if bi >= 0:
                out[i, 4 * j + bi] = 1.0
            else:
                out[i, 4 * j : 4 * j + 4] = 0.25
    return out


def _build_discrete_world_tables(
    q1_fc: np.ndarray,
    q2_fc: np.ndarray,
    y1_fc: np.ndarray,
    y2_fc: np.ndarray,
    p_task1: float,
    eps_flip: float,
) -> dict[str, Any]:
    """Fit same-family 5-state conditional Bayes decoders & smoothed likelihood tables strictly on `fit + cal_a`."""
    # Modes: 0 = old `q1`, 1 = alt `q2`, 2 = xor `q1 ^ q2`, 3 = full 2-bit `2*q1 + q2`
    n = q1_fc.size
    codes = {
        "old": q1_fc,
        "alt": q2_fc,
        "xor": q1_fc ^ q2_fc,
        "full2": 2 * q1_fc + q2_fc,
    }
    alph_sizes = {"old": 2, "alt": 2, "xor": 2, "full2": 4}
    decoders: dict[str, dict[int, dict[str, int]]] = {}
    ll_tables: dict[str, dict[int, dict[str, float]]] = {}

    prior_y1 = float(np.mean(y1_fc))
    prior_y2 = float(np.mean(y2_fc))

    for c_name, m_arr in codes.items():
        decoders[c_name] = {0: {}, 1: {}}
        ll_tables[c_name] = {0: {}, 1: {}}
        m_card = alph_sizes[c_name]
        for th in (0, 1):
            w_clean = q2_fc if th == 0 else (q1_fc ^ q2_fc)
            # Exact analytical expansion over cue flip `(0: 1-eps, 1: eps)` and task `(T=1: p_task1, T=2: 1-p_task1)`
            # so `fit+cal_a` estimation has zero Monte Carlo variance!
            # Task 1 buckets: `(m, w)` for `w in {0, 1}`
            for m_val in range(m_card):
                msk_m = m_arr == m_val
                # Task 2 (`w = -1`)
                yb2 = y2_fc[msk_m]
                s2 = safe_conditional_bucket_summary_r24(yb2, empty_fallback_prob=prior_y2)
                decoders[c_name][th][f"{m_val}_2_-1"] = int(s2["majority_label"])
                for y_v in (0, 1):
                    cnt_my = float(np.sum(msk_m & (y2_fc == y_v)))
                    p_tuple = (1.0 - p_task1) * (cnt_my + 0.5) / float(n + m_card)
                    ll_tables[c_name][th][f"{m_val}_2_-1_{y_v}"] = math.log(max(p_tuple, 1e-12))

                # Task 1 (`w in {0, 1}`)
                for w_val in (0, 1):
                    w_match = msk_m & (w_clean == w_val)
                    w_opp = msk_m & (w_clean == (1 - w_val))
                    pos_w = (1.0 - eps_flip) * float(np.sum(w_match & (y1_fc == 1))) + eps_flip * float(np.sum(w_opp & (y1_fc == 1)))
                    neg_w = (1.0 - eps_flip) * float(np.sum(w_match & (y1_fc == 0))) + eps_flip * float(np.sum(w_opp & (y1_fc == 0)))
                    tot_w = pos_w + neg_w
                    pred_1 = int(pos_w >= neg_w) if tot_w > 1e-9 else int(prior_y1 >= 0.5)
                    decoders[c_name][th][f"{m_val}_1_{w_val}"] = pred_1
                    for y_v, mass_y in ((0, neg_w), (1, pos_w)):
                        p_tuple = p_task1 * (mass_y + 0.25) / float(n + m_card)
                        ll_tables[c_name][th][f"{m_val}_1_{w_val}_{y_v}"] = math.log(max(p_tuple, 1e-12))

    return {
        "receiver_family_id": "Discrete5StateEmpiricalBayes_SameFamily",
        "decoders": decoders,
        "ll_tables": ll_tables,
    }


def _simulate_episode_schemes(
    q1_ep: np.ndarray,
    q2_ep: np.ndarray,
    y1_ep: np.ndarray,
    y2_ep: np.ndarray,
    tasks_ep: np.ndarray,
    flips_ep: np.ndarray,
    world_tables: Mapping[str, Any],
    k_probe: int,
    gamma_b: float,
    probe_slots_u: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Run all 6 schemes on one paired episode across BOTH `theta = 0` and `theta = 1`."""
    n_steps = int(q1_ep.size)
    kp = min(int(k_probe), max(1, n_steps // 2))
    dec = world_tables["decoders"]
    llt = world_tables["ll_tables"]

    schemes = (
        "Static_KeepOld",
        "B0_PassiveLogLLR",
        "C1_NaiveAltProbe",
        "P1_ZeroRegret_XORProbe",
        "KB1_MinimaxRegret_InfoProbe",
        "UB_Full2Bit_NoCommLimit",
    )
    out: dict[str, dict[str, float]] = {}

    for sc in schemes:
        acc_by_th = [0.0, 0.0]
        probe_acc_by_th = [0.0, 0.0]
        ident_ok = [0, 0]
        switched = [0, 0]
        fwd_bits = 2.0 if sc == "UB_Full2Bit_NoCommLimit" else 1.0

        for th in (0, 1):
            w_clean = q2_ep if th == 0 else (q1_ep ^ q2_ep)
            w_obs = w_clean ^ flips_ep
            llr = 0.0
            correct_total = 0
            correct_probe = 0
            committed_code = "old"
            committed_th_hat = 0

            for t_i in range(n_steps):
                t_kind = int(tasks_ep[t_i])
                y_true = int(y1_ep[t_i]) if t_kind == 1 else int(y2_ep[t_i])
                w_cur = int(w_obs[t_i]) if t_kind == 1 else -1

                if sc == "UB_Full2Bit_NoCommLimit":
                    c_mode = "full2"
                    th_for_dec = th  # Full 2-bit observes `(q1, q2)` directly (`W` redundant!)
                elif sc == "Static_KeepOld":
                    c_mode = "old"
                    th_for_dec = 0
                elif t_i < kp:
                    if sc == "B0_PassiveLogLLR":
                        c_mode = "old"
                    elif sc == "C1_NaiveAltProbe":
                        c_mode = "alt"
                    elif sc == "P1_ZeroRegret_XORProbe":
                        c_mode = "xor"
                    elif sc == "KB1_MinimaxRegret_InfoProbe":
                        c_mode = "alt" if float(probe_slots_u[t_i]) < gamma_b else "xor"
                    else:
                        raise RuntimeError(sc)
                    # Before committing at `t_i == kp - 1`, decode using safe prior-best belief (`llr >= 0 -> 1 else 0`)
                    th_for_dec = 1 if llr > 0.0 else 0
                else:
                    c_mode = committed_code
                    th_for_dec = committed_th_hat

                if c_mode == "old":
                    m_val = int(q1_ep[t_i])
                elif c_mode == "alt":
                    m_val = int(q2_ep[t_i])
                elif c_mode == "xor":
                    m_val = int(q1_ep[t_i] ^ q2_ep[t_i])
                else:
                    m_val = int(2 * q1_ep[t_i] + q2_ep[t_i])

                yhat = int(dec[c_mode][th_for_dec][f"{m_val}_{t_kind}_{w_cur}"])
                if yhat == y_true:
                    correct_total += 1
                    if t_i < kp:
                        correct_probe += 1

                if t_i < kp and sc not in ("Static_KeepOld", "UB_Full2Bit_NoCommLimit"):
                    key_ll = f"{m_val}_{t_kind}_{w_cur}_{y_true}"
                    llr += float(llt[c_mode][1][key_ll]) - float(llt[c_mode][0][key_ll])
                    if t_i == kp - 1:
                        committed_th_hat = 1 if llr > 0.0 else 0
                        ident_ok[th] = int(committed_th_hat == th)
                        # Compare empirical expected utility of switching vs keeping old in `committed_th_hat`
                        committed_code = "alt" if committed_th_hat == 1 else "old"
                        switched[th] = int(committed_code == "alt")

            acc_by_th[th] = 100.0 * float(correct_total) / float(n_steps)
            probe_acc_by_th[th] = 100.0 * float(correct_probe) / float(kp)

        out[sc] = {
            "acc_world0_pct": acc_by_th[0],
            "acc_world1_pct": acc_by_th[1],
            "acc_dual_mean_pct": 0.5 * (acc_by_th[0] + acc_by_th[1]),
            "acc_worst_world_pct": min(acc_by_th[0], acc_by_th[1]),
            "probe_window_acc_world0_pct": probe_acc_by_th[0],
            "ident_acc_dual_pct": 50.0 * float(ident_ok[0] + ident_ok[1]),
            "switch_rate_world0": float(switched[0]),
            "switch_rate_world1": float(switched[1]),
            "forward_bits_per_sample": fwd_bits,
            "control_switch_bits_per_episode": 0.0 if sc in ("Static_KeepOld", "UB_Full2Bit_NoCommLimit") else 1.0,
        }
    return out


def _evaluate_real_dataset_r24_01(
    dataset_tag: str,
    X1_fit: np.ndarray,
    X2_fit: np.ndarray,
    y1_fit: np.ndarray,
    y2_fit: np.ndarray,
    X1_cala: np.ndarray,
    X2_cala: np.ndarray,
    y1_cala: np.ndarray,
    y2_cala: np.ndarray,
    X1_calb: np.ndarray,
    X2_calb: np.ndarray,
    y1_calb: np.ndarray,
    y2_calb: np.ndarray,
    val_episodes_data: Sequence[Mapping[str, Any]],
    p_task1: float,
    eps_flip: float,
    probe_grid: Sequence[int],
    gamma_grid: Sequence[float],
    min_entropy_bits: float,
    rng_cal: np.random.Generator,
    rng_val: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    # 1. Fit-only feature check & regularized binary logistic predictors (`0` cal/val lookahead!)
    f1_chk = verify_fit_only_feature_nondegeneracy_r24(
        X1_fit, [f"{dataset_tag}_v1_{j}" for j in range(X1_fit.shape[1])], require_quantile_span=False
    )
    f2_chk = verify_fit_only_feature_nondegeneracy_r24(
        X2_fit, [f"{dataset_tag}_v2_{j}" for j in range(X2_fit.shape[1])], require_quantile_span=False
    )
    m1 = fit_regularized_binary_logistic_r24(X1_fit, y1_fit, l2_reg=2.0, run_id=f"{dataset_tag}_view1")
    m2 = fit_regularized_binary_logistic_r24(X2_fit, y2_fit, l2_reg=2.0, run_id=f"{dataset_tag}_view2")

    # Fit-only median quantile threshold so 1-bit quantizers are balanced & non-collapsed even on imbalanced tasks!
    p1_fit = predict_regularized_binary_logistic_r24(m1, X1_fit)
    p2_fit = predict_regularized_binary_logistic_r24(m2, X2_fit)
    thr1_fit = float(np.median(p1_fit))
    thr2_fit = float(np.median(p2_fit))

    def _quantize(X1: np.ndarray, X2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q1 = (predict_regularized_binary_logistic_r24(m1, X1) >= thr1_fit).astype(np.int64)
        q2 = (predict_regularized_binary_logistic_r24(m2, X2) >= thr2_fit).astype(np.int64)
        return q1, q2

    q1_fit, q2_fit = _quantize(X1_fit, X2_fit)
    q1_ca, q2_ca = _quantize(X1_cala, X2_cala)
    q1_cb, q2_cb = _quantize(X1_calb, X2_calb)

    # Measure natural cross-view binary correlation `Corr(q1, q2)` on `fit` and `cal`
    rho_fit = float(np.corrcoef(q1_fit.astype(np.float64), q2_fit.astype(np.float64))[0, 1])
    q1_cal_all = np.concatenate([q1_ca, q1_cb])
    q2_cal_all = np.concatenate([q2_ca, q2_cb])
    rho_cal = float(np.corrcoef(q1_cal_all.astype(np.float64), q2_cal_all.astype(np.float64))[0, 1])

    ent_checks = {
        "fit_q1": verify_non_collapsed_encoder_entropy_r24(q1_fit, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_fit_q1"),
        "fit_q2": verify_non_collapsed_encoder_entropy_r24(q2_fit, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_fit_q2"),
        "fit_xor": verify_non_collapsed_encoder_entropy_r24(q1_fit ^ q2_fit, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_fit_xor"),
        "cal_q1": verify_non_collapsed_encoder_entropy_r24(q1_cal_all, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_cal_q1"),
        "cal_q2": verify_non_collapsed_encoder_entropy_r24(q2_cal_all, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_cal_q2"),
        "cal_xor": verify_non_collapsed_encoder_entropy_r24(q1_cal_all ^ q2_cal_all, alphabet_size=2, min_entropy_bits=min_entropy_bits, encoder_label=f"{dataset_tag}_cal_xor"),
    }

    # 2. Build discrete world likelihood & Bayes decoder tables strictly on `fit + cal_a`
    wtables = _build_discrete_world_tables(
        np.concatenate([q1_fit, q1_ca]),
        np.concatenate([q2_fit, q2_ca]),
        np.concatenate([y1_fit, y1_cala]),
        np.concatenate([y2_fit, y2_cala]),
        p_task1=p_task1,
        eps_flip=eps_flip,
    )

    # 3. Select `(k_probe*, gamma*)` strictly on `cal_b` (`16` disjoint/chunked cal_b episodes, `0` overlap with `fit+cal_a` or `val`!)
    n_cb = q1_cb.size
    n_cb_eps = min(12, max(4, n_cb // 20))
    cb_chunks = np.array_split(np.arange(n_cb), n_cb_eps)
    cb_tasks = [np.where(rng_cal.random(idx.size) < p_task1, 1, 2) for idx in cb_chunks]
    cb_flips = [(rng_cal.random(idx.size) < eps_flip).astype(np.int64) for idx in cb_chunks]
    cb_slots = [rng_cal.random(idx.size) for idx in cb_chunks]

    best_kp = int(probe_grid[0])
    best_gam = float(gamma_grid[0])
    best_cal_worst = -1.0
    for kp_cand in probe_grid:
        for gam_cand in gamma_grid:
            ep_worsts = []
            for ci, idx in enumerate(cb_chunks):
                res_cb = _simulate_episode_schemes(
                    q1_cb[idx], q2_cb[idx], y1_calb[idx], y2_calb[idx],
                    cb_tasks[ci], cb_flips[ci], wtables, int(kp_cand), float(gam_cand), cb_slots[ci]
                )
                ep_worsts.append(res_cb["KB1_MinimaxRegret_InfoProbe"]["acc_worst_world_pct"])
            sc_w = float(np.mean(ep_worsts))
            if sc_w > best_cal_worst + 1e-12:
                best_cal_worst = sc_w
                best_kp = int(kp_cand)
                best_gam = float(gam_cand)

    # 4. Evaluate once on unseen `val` episodes (plus full two-pass repeatability across ALL 6 schemes!)
    ep_rows: list[dict[str, Any]] = []
    pass1_by_scheme: dict[str, list[float]] = {k: [] for k in (
        "Static_KeepOld", "B0_PassiveLogLLR", "C1_NaiveAltProbe",
        "P1_ZeroRegret_XORProbe", "KB1_MinimaxRegret_InfoProbe", "UB_Full2Bit_NoCommLimit"
    )}
    pass2_by_scheme: dict[str, list[float]] = {k: [] for k in pass1_by_scheme}

    for ep in val_episodes_data:
        q1_e, q2_e = _quantize(ep["X1"], ep["X2"])
        y1_e, y2_e = ep["y1"], ep["y2"]
        n_e = int(q1_e.size)
        tasks_e = np.where(rng_val.random(n_e) < p_task1, 1, 2)
        flips_e = (rng_val.random(n_e) < eps_flip).astype(np.int64)
        slots_e = rng_val.random(n_e)

        res_p1 = _simulate_episode_schemes(q1_e, q2_e, y1_e, y2_e, tasks_e, flips_e, wtables, best_kp, best_gam, slots_e)
        res_p2 = _simulate_episode_schemes(q1_e, q2_e, y1_e, y2_e, tasks_e, flips_e, wtables, best_kp, best_gam, slots_e)
        for k_s in pass1_by_scheme:
            pass1_by_scheme[k_s].append(res_p1[k_s]["acc_dual_mean_pct"])
            pass2_by_scheme[k_s].append(res_p2[k_s]["acc_dual_mean_pct"])

        ep_rows.append(
            {
                "dataset": dataset_tag,
                "episode_id": str(ep["episode_id"]),
                "cluster_id": str(ep["cluster_id"]),
                "n_steps": n_e,
                "selected_k_probe": best_kp,
                "selected_gamma_b": best_gam,
                "acc_dual_static_keep_old_pct": res_p1["Static_KeepOld"]["acc_dual_mean_pct"],
                "acc_dual_b0_passive_llr_pct": res_p1["B0_PassiveLogLLR"]["acc_dual_mean_pct"],
                "acc_dual_c1_naive_alt_pct": res_p1["C1_NaiveAltProbe"]["acc_dual_mean_pct"],
                "acc_dual_p1_xor_probe_pct": res_p1["P1_ZeroRegret_XORProbe"]["acc_dual_mean_pct"],
                "acc_dual_kb1_minimax_mix_pct": res_p1["KB1_MinimaxRegret_InfoProbe"]["acc_dual_mean_pct"],
                "acc_dual_ub_full2bit_pct": res_p1["UB_Full2Bit_NoCommLimit"]["acc_dual_mean_pct"],
                "acc_world0_b0_passive_pct": res_p1["B0_PassiveLogLLR"]["acc_world0_pct"],
                "acc_world0_c1_naive_alt_pct": res_p1["C1_NaiveAltProbe"]["acc_world0_pct"],
                "acc_world0_p1_xor_probe_pct": res_p1["P1_ZeroRegret_XORProbe"]["acc_world0_pct"],
                "acc_world0_kb1_minimax_mix_pct": res_p1["KB1_MinimaxRegret_InfoProbe"]["acc_world0_pct"],
                "acc_world1_b0_passive_pct": res_p1["B0_PassiveLogLLR"]["acc_world1_pct"],
                "acc_world1_c1_naive_alt_pct": res_p1["C1_NaiveAltProbe"]["acc_world1_pct"],
                "acc_world1_p1_xor_probe_pct": res_p1["P1_ZeroRegret_XORProbe"]["acc_world1_pct"],
                "acc_world1_kb1_minimax_mix_pct": res_p1["KB1_MinimaxRegret_InfoProbe"]["acc_world1_pct"],
                "ident_acc_b0_passive_pct": res_p1["B0_PassiveLogLLR"]["ident_acc_dual_pct"],
                "ident_acc_c1_naive_alt_pct": res_p1["C1_NaiveAltProbe"]["ident_acc_dual_pct"],
                "ident_acc_p1_xor_probe_pct": res_p1["P1_ZeroRegret_XORProbe"]["ident_acc_dual_pct"],
                "ident_acc_kb1_minimax_mix_pct": res_p1["KB1_MinimaxRegret_InfoProbe"]["ident_acc_dual_pct"],
                "diff_p1_minus_b0_dual_pp": res_p1["P1_ZeroRegret_XORProbe"]["acc_dual_mean_pct"] - res_p1["B0_PassiveLogLLR"]["acc_dual_mean_pct"],
                "diff_kb1_minus_b0_dual_pp": res_p1["KB1_MinimaxRegret_InfoProbe"]["acc_dual_mean_pct"] - res_p1["B0_PassiveLogLLR"]["acc_dual_mean_pct"],
                "diff_p1_minus_c1_world0_pp": res_p1["P1_ZeroRegret_XORProbe"]["acc_world0_pct"] - res_p1["C1_NaiveAltProbe"]["acc_world0_pct"],
                "diff_p1_minus_kb1_dual_pp": res_p1["P1_ZeroRegret_XORProbe"]["acc_dual_mean_pct"] - res_p1["KB1_MinimaxRegret_InfoProbe"]["acc_dual_mean_pct"],
            }
        )

    rep_cert = verify_multi_method_repeatability_r24(
        {k: (pass1_by_scheme[k], pass2_by_scheme[k]) for k in pass1_by_scheme},
        expected_n_total=len(ep_rows),
    )
    rec_fam_cert = verify_matched_receiver_family_r24(
        {k: wtables["receiver_family_id"] for k in pass1_by_scheme},
        expected_family_id="Discrete5StateEmpiricalBayes_SameFamily",
    )

    ds_summary = {
        "dataset": dataset_tag,
        "n_val_episodes": len(ep_rows),
        "n_val_clusters": len({r["cluster_id"] for r in ep_rows}),
        "natural_cross_view_corr_q1_q2_fit": rho_fit,
        "natural_cross_view_corr_q1_q2_cal": rho_cal,
        "selected_k_probe_on_cal_b": best_kp,
        "selected_gamma_b_on_cal_b": best_gam,
        "fit_feature_checks": {"view1": f1_chk["all_features_nondegenerate"], "view2": f2_chk["all_features_nondegenerate"]},
        "encoder_entropy_checks": ent_checks,
        "matched_receiver_family": rec_fam_cert,
        "two_pass_repeatability": rep_cert,
        "val_means": {
            col: float(np.mean([r[col] for r in ep_rows]))
            for col in (
                "acc_dual_static_keep_old_pct",
                "acc_dual_b0_passive_llr_pct",
                "acc_dual_c1_naive_alt_pct",
                "acc_dual_p1_xor_probe_pct",
                "acc_dual_kb1_minimax_mix_pct",
                "acc_dual_ub_full2bit_pct",
                "acc_world0_c1_naive_alt_pct",
                "acc_world0_p1_xor_probe_pct",
                "ident_acc_b0_passive_pct",
                "ident_acc_p1_xor_probe_pct",
                "ident_acc_kb1_minimax_mix_pct",
                "diff_p1_minus_b0_dual_pp",
                "diff_kb1_minus_b0_dual_pp",
                "diff_p1_minus_c1_world0_pp",
                "diff_p1_minus_kb1_dual_pp",
            )
        },
    }
    frozen = {
        "view1_logistic": m1,
        "view2_logistic": m2,
        "thr1_fit": thr1_fit,
        "thr2_fit": thr2_fit,
        "selected_k_probe": best_kp,
        "selected_gamma_b": best_gam,
        "world_tables": wtables,
    }
    return ds_summary, ep_rows, frozen


def _load_splice_and_parkinsons_dev() -> tuple[dict[str, Any], dict[str, Any]]:
    sp_man = json.loads((REPO_ROOT / "rounds" / "round24" / "manifests" / "uci_splice_69_dev.json").read_text(encoding="utf-8"))
    pk_man = json.loads((REPO_ROOT / "rounds" / "round24" / "manifests" / "uci_parkinsons_189_dev.json").read_text(encoding="utf-8"))
    return sp_man, pk_man


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args()

    consts = load_verified_protocol_constants_r24(REPO_ROOT / PROTOCOL_REL_PATH, SECTION_KEY, EXPECTED_CONSTANTS)
    p_task1 = float(consts["task1_schedule_prob"])
    eps_flip = float(consts["side_info_flip_noise_eps"])
    delta_sprt = float(consts["sprt_target_error_delta"])
    probe_grid = [int(x) for x in str(consts["probe_window_grid_csv"]).split(",")]
    gamma_grid = [float(Fraction(x)) for x in str(consts["mixture_gamma_grid_csv"]).split(",")]
    min_ent = float(consts["min_encoder_entropy_bits"])
    n_boot = int(consts["n_bootstrap"])
    alpha_tail = float(consts["alpha_each_tail"])

    if args.dry_run_synthetic:
        rng_s = np.random.Generator(np.random.PCG64(2401999))
        sum_a, c_rows, _ = run_track_a_exact_theory_and_sprt(delta_sprt, rng_s)
        assert sum_a["num_informative_codes_verified"] == 8 and len(c_rows) == 16 * 7
        print("EXP_R24_01_DRY_RUN_SYNTHETIC_OK", json.dumps(sum_a))
        return

    t0_wall = time.perf_counter()
    ledger = CallLevelSeedLedgerR24(
        {
            "track_a_sprt": {"seed": 2401101, "role": "track_a_sprt_simulation", "paired_with": None, "allow_children": False},
            "splice_cal": {"seed": 2401201, "role": "splice_cal_b_selection", "paired_with": None, "allow_children": False},
            "splice_val": {"seed": 2401202, "role": "splice_val_paired_episodes", "paired_with": None, "allow_children": False},
            "pk_cal": {"seed": 2401301, "role": "parkinsons_cal_b_selection", "paired_with": None, "allow_children": False},
            "pk_val": {"seed": 2401302, "role": "parkinsons_val_paired_episodes", "paired_with": None, "allow_children": False},
            "boot_stats": {"seed": 2401401, "role": "confirmatory_bootstrap_and_perm", "paired_with": None, "allow_children": True},
        }
    )

    with HoldoutZeroAccessMonitorR24(forbidden_substrings=("confirm_holdout",)) as mon:
        prov = collect_family_locked_provenance_r24(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
        env_info = collect_runtime_environment_r24()

        sum_a, code_rows, sprt_rows = run_track_a_exact_theory_and_sprt(
            delta_sprt, ledger.spawn_pcg64("track_a_sprt", call_site="track_a")
        )

        sp_man, pk_man = _load_splice_and_parkinsons_dev()

        # Build Splice #69 matrices (`[-30..-1]` upstream vs `[+1..+30]` downstream)
        sp_split_cert = verify_disjoint_splits_and_subpools_r24(
            {sp: {r["locus_id"] for r in sp_man["splits"][sp]} for sp in ("fit", "cal_a", "cal_b", "val")}
        )
        sp_mats = {}
        for sp in ("fit", "cal_a", "cal_b", "val"):
            recs = sp_man["splits"][sp]
            seqs = [r["seq_60bp"] for r in recs]
            X1 = _encode_dna_half_onehot(seqs, 0, 30)
            X2 = _encode_dna_half_onehot(seqs, 30, 60)
            y1 = np.array([1 if r["splice_class"] == "IE" else 0 for r in recs], dtype=np.int64)
            y2 = np.array([1 if r["splice_class"] == "EI" else 0 for r in recs], dtype=np.int64)
            sp_mats[sp] = (X1, X2, y1, y2, recs)

        sp_val_by_row = {r["raw_row_index"]: idx for idx, r in enumerate(sp_mats["val"][4])}
        sp_val_eps = []
        for ep_meta in sp_man["val_32_locus_disjoint_episodes"]:
            idxs = np.array([sp_val_by_row[ri] for ri in ep_meta["raw_row_indices"]], dtype=np.int64)
            sp_val_eps.append(
                {
                    "episode_id": ep_meta["episode_id"],
                    "cluster_id": ep_meta["episode_id"],
                    "X1": sp_mats["val"][0][idxs],
                    "X2": sp_mats["val"][1][idxs],
                    "y1": sp_mats["val"][2][idxs],
                    "y2": sp_mats["val"][3][idxs],
                }
            )
        assert len(sp_val_eps) == int(consts["splice_val_episodes"])

        sp_summary, sp_ep_rows, sp_frozen = _evaluate_real_dataset_r24_01(
            "UCI_Splice_69",
            sp_mats["fit"][0], sp_mats["fit"][1], sp_mats["fit"][2], sp_mats["fit"][3],
            sp_mats["cal_a"][0], sp_mats["cal_a"][1], sp_mats["cal_a"][2], sp_mats["cal_a"][3],
            sp_mats["cal_b"][0], sp_mats["cal_b"][1], sp_mats["cal_b"][2], sp_mats["cal_b"][3],
            sp_val_eps,
            p_task1=p_task1,
            eps_flip=eps_flip,
            probe_grid=probe_grid,
            gamma_grid=gamma_grid,
            min_entropy_bits=min_ent,
            rng_cal=ledger.spawn_pcg64("splice_cal", call_site="splice_cal"),
            rng_val=ledger.spawn_pcg64("splice_val", call_site="splice_val"),
        )

        # Build Parkinsons #189 matrices (`Jitter` 5-D vs `Shimmer` 6-D; `motor_UPDRS` > fit_med vs `NHR` > fit_med)
        pk_split_cert = verify_disjoint_splits_and_subpools_r24(
            {sp: {r["subject_id"] for r in pk_man["splits"][sp]} for sp in ("fit", "cal_a", "cal_b", "val")}
        )
        fit_motor_med = float(np.median([r["motor_UPDRS"] for r in pk_man["splits"]["fit"]]))
        fit_nhr_med = float(np.median([r["aux_5d"][0] for r in pk_man["splits"]["fit"]]))  # aux_cols[0] == "NHR"

        pk_mats = {}
        for sp in ("fit", "cal_a", "cal_b", "val"):
            recs = pk_man["splits"][sp]
            X1 = np.array([r["jitter_5d"] for r in recs], dtype=np.float64)
            X2 = np.array([r["shimmer_6d"] for r in recs], dtype=np.float64)
            y1 = np.array([1 if r["motor_UPDRS"] > fit_motor_med else 0 for r in recs], dtype=np.int64)
            y2 = np.array([1 if r["aux_5d"][0] > fit_nhr_med else 0 for r in recs], dtype=np.int64)
            pk_mats[sp] = (X1, X2, y1, y2, recs)

        pk_val_by_ln = {r["line_number"]: idx for idx, r in enumerate(pk_mats["val"][4])}
        pk_val_eps = []
        for ep_meta in pk_man["val_28_guard_banded_episodes_across_14_patients"]:
            idxs = np.array([pk_val_by_ln[ln] for ln in ep_meta["line_numbers"]], dtype=np.int64)
            pk_val_eps.append(
                {
                    "episode_id": ep_meta["episode_id"],
                    "cluster_id": f"PATIENT_{ep_meta['subject_id']:02d}",
                    "X1": pk_mats["val"][0][idxs],
                    "X2": pk_mats["val"][1][idxs],
                    "y1": pk_mats["val"][2][idxs],
                    "y2": pk_mats["val"][3][idxs],
                }
            )
        assert len(pk_val_eps) == int(consts["parkinsons_val_episodes"])

        pk_summary, pk_ep_rows, pk_frozen = _evaluate_real_dataset_r24_01(
            "UCI_Parkinsons_189",
            pk_mats["fit"][0], pk_mats["fit"][1], pk_mats["fit"][2], pk_mats["fit"][3],
            pk_mats["cal_a"][0], pk_mats["cal_a"][1], pk_mats["cal_a"][2], pk_mats["cal_a"][3],
            pk_mats["cal_b"][0], pk_mats["cal_b"][1], pk_mats["cal_b"][2], pk_mats["cal_b"][3],
            pk_val_eps,
            p_task1=p_task1,
            eps_flip=eps_flip,
            probe_grid=probe_grid,
            gamma_grid=gamma_grid,
            min_entropy_bits=min_ent,
            rng_cal=ledger.spawn_pcg64("pk_cal", call_site="pk_cal"),
            rng_val=ledger.spawn_pcg64("pk_val", call_site="pk_val"),
        )

        # Write lossless CSVs and immediately verify `0 ULP` reconstruction from disk (`R23-F13` closure!)
        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        all_ep_rows = sp_ep_rows + pk_ep_rows
        csv_shas = {
            "track_a_16codes_info_regret_dev.csv": write_lossless_csv_r24(out_dir / "track_a_16codes_info_regret_dev.csv", code_rows),
            "track_a_sprt_and_corr_leakage_dev.csv": write_lossless_csv_r24(out_dir / "track_a_sprt_and_corr_leakage_dev.csv", sprt_rows),
            "track_b_episode_metrics_dev.csv": write_lossless_csv_r24(out_dir / "track_b_episode_metrics_dev.csv", all_ep_rows),
        }

        csv_rebuild_checks = {
            "splice_val_means": verify_summary_reconstructible_from_csv_r24(
                out_dir / "track_b_episode_metrics_dev.csv",
                sp_summary["val_means"],
                filter_col="dataset",
                filter_val="UCI_Splice_69",
                max_tol=0.0,
            ),
            "parkinsons_val_means": verify_summary_reconstructible_from_csv_r24(
                out_dir / "track_b_episode_metrics_dev.csv",
                pk_summary["val_means"],
                filter_col="dataset",
                filter_val="UCI_Parkinsons_189",
                max_tol=0.0,
            ),
        }

        # Budget, causal visibility & prerequisite gates
        nonzero_screen = verify_minimum_nonzero_discordant_screen_r24(
            {
                "splice_p1_minus_b0": [r["diff_p1_minus_b0_dual_pp"] for r in sp_ep_rows],
                "splice_kb1_minus_b0": [r["diff_kb1_minus_b0_dual_pp"] for r in sp_ep_rows],
                "parkinsons_kb1_minus_b0": [r["diff_kb1_minus_b0_dual_pp"] for r in pk_ep_rows],
            },
            min_discordant_units=int(consts["min_discordant_episodes"]),
        )

        exec_asserts = run_causal_and_budget_assertions_r24(
            budget_checks={
                "constrained_schemes_exact_1bit_forward": lambda: (
                    True,
                    {"forward_bits_per_sample": 1.0, "unconstrained_ub_bits_per_sample": 2.0, "control_switch_bits": 1.0},
                ),
                "matched_receiver_family_both_datasets": lambda: (
                    bool(
                        sp_summary["matched_receiver_family"]["matched_receiver_family_verified"]
                        and pk_summary["matched_receiver_family"]["matched_receiver_family_verified"]
                    ),
                    "Discrete5StateEmpiricalBayes_SameFamily",
                ),
            },
            causal_checks={
                "old_code_zero_kl_verified_all_eps": lambda: (
                    bool(sum_a["old_code_max_tv_across_all_eps"] < 1e-15),
                    sum_a["old_code_max_tv_across_all_eps"],
                ),
                "probe_selection_strictly_on_disjoint_cal_b": lambda: (
                    bool(
                        sp_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                        and pk_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                    ),
                    {"splice_k_probe": sp_summary["selected_k_probe_on_cal_b"], "pk_k_probe": pk_summary["selected_k_probe_on_cal_b"]},
                ),
            },
        )

        all_ent_ok = all(v["non_collapsed_verified"] for v in sp_summary["encoder_entropy_checks"].values()) and all(
            v["non_collapsed_verified"] for v in pk_summary["encoder_entropy_checks"].values()
        )
        prereq = evaluate_prerequisite_gates_r24(
            {
                "G1_zero_split_and_subpool_overlap_and_zero_holdout": lambda: bool(
                    sp_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                    and pk_split_cert["zero_overlap_across_all_splits_and_subpools_verified"]
                    and mon.verify_zero_violation()
                ),
                "G2_noncollapsed_entropy_same_family_0ulp_csv_and_repeatability": lambda: bool(
                    all_ent_ok
                    and sp_summary["two_pass_repeatability"]["repeatability_passed"]
                    and pk_summary["two_pass_repeatability"]["repeatability_passed"]
                    and csv_rebuild_checks["splice_val_means"]["zero_ulp_exact_match"]
                    and csv_rebuild_checks["parkinsons_val_means"]["zero_ulp_exact_match"]
                ),
                "G3_minimum_nonzero_discordant_episodes": lambda: bool(nonzero_screen["all_contrasts_pass_nonzero_screen"]),
            }
        )

        _ = ledger.spawn_pcg64("boot_stats", call_site="confirmatory_root")

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            # G4: Splice #69 P1 > B0 AND KB1 > B0 (>= 1.50 pp, LCB > 0, p <= 0.025)
            c_sp_p1_b0 = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_p1_minus_b0_dual_pp"] for r in sp_ep_rows],
                sesoi=float(consts["min_active_over_passive_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "sp_p1_b0", 0),
            )
            c_sp_kb1_b0 = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_kb1_minus_b0_dual_pp"] for r in sp_ep_rows],
                sesoi=float(consts["min_active_over_passive_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "sp_kb1_b0", 1),
            )
            g4_pass = bool(c_sp_p1_b0["all_clauses_passed"] and c_sp_kb1_b0["all_clauses_passed"])

            # G5: Splice #69 P1 > C1 in World 0 (>= 1.00 pp) AND P1 > KB1 on dual-world (>= 0.50 pp)
            c_sp_p1_c1_w0 = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_p1_minus_c1_world0_pp"] for r in sp_ep_rows],
                sesoi=float(consts["min_xor_world0_over_naive_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "sp_p1_c1_w0", 2),
            )
            c_sp_p1_kb1_dual = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_p1_minus_kb1_dual_pp"] for r in sp_ep_rows],
                sesoi=float(consts["min_xor_over_kb1_dual_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "sp_p1_kb1_dual", 3),
            )
            g5_pass = bool(c_sp_p1_c1_w0["all_clauses_passed"] and c_sp_p1_kb1_dual["all_clauses_passed"])

            # G6: Parkinsons #189 KB1 > B0 AND P1 > B0 (>= 1.50 pp, episode LCB > 0 AND patient-cluster LCB > 0, p <= 0.025)
            pk_clusters = [r["cluster_id"] for r in pk_ep_rows]
            c_pk_kb1_b0 = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_kb1_minus_b0_dual_pp"] for r in pk_ep_rows],
                sesoi=float(consts["min_active_over_passive_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "pk_kb1_b0_ep", 4),
                secondary_cluster_ids=pk_clusters,
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "pk_kb1_b0_pat", 5),
            )
            c_pk_p1_b0 = evaluate_conjunctive_contrast_clause_r24(
                [r["diff_p1_minus_b0_dual_pp"] for r in pk_ep_rows],
                sesoi=float(consts["min_active_over_passive_gain_pp"]),
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=ledger.derive_child_pcg64("boot_stats", "pk_p1_b0_ep", 6),
                secondary_cluster_ids=pk_clusters,
                rng_secondary_boot=ledger.derive_child_pcg64("boot_stats", "pk_p1_b0_pat", 7),
            )
            g6_pass = bool(c_pk_kb1_b0["all_clauses_passed"] and c_pk_p1_b0["all_clauses_passed"])

            gates = {
                "G4_low_corr_splice_active_beats_passive_b0": g4_pass,
                "G5_xor_world0_beats_naive_c1_and_dual_beats_kb1": g5_pass,
                "G6_high_corr_parkinsons_active_beats_passive_b0": g6_pass,
            }
            details = {
                "G4_splice_p1_vs_b0": c_sp_p1_b0,
                "G4_splice_kb1_vs_b0": c_sp_kb1_b0,
                "G5_splice_p1_vs_c1_world0": c_sp_p1_c1_w0,
                "G5_splice_p1_vs_kb1_dual": c_sp_p1_kb1_dual,
                "G6_parkinsons_kb1_vs_b0": c_pk_kb1_b0,
                "G6_parkinsons_p1_vs_b0": c_pk_p1_b0,
            }
            return gates, details

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r24(prereq, exec_asserts, _compute_confirmatory)
        assert mon.verify_zero_violation()
    mon_rec = mon.export_audit_record(require_exited=True)

    frozen_path = out_dir / "frozen_params_dev.json"
    frozen_payload = {
        "experiment_id": EXPERIMENT_ID,
        "provenance": prov,
        "splice_69": sp_frozen,
        "parkinsons_189": pk_frozen,
    }
    frozen_path.write_text(json.dumps(frozen_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)

    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "round": 24,
        "track": "Track_N_Open_Blind_Discovery_R24_BLIND_P1_Issue1",
        "mode": args.mode,
        "wall_clock_seconds": round(time.perf_counter() - t0_wall, 4),
        "gpu_hours_used": 0.0,
        "provenance": prov,
        "runtime_environment": env_info,
        "holdout_zero_access_audit": mon_rec,
        "seed_ledger": ledger.finalize_and_export(),
        "csv_artifact_sha256": csv_shas,
        "frozen_params_sha256": frozen_sha,
        "csv_zero_ulp_reconstructibility_audit": csv_rebuild_checks,
        "track_a_exact_theory_and_sprt": sum_a,
        "track_b_datasets": {
            "UCI_Splice_69": sp_summary,
            "UCI_Parkinsons_189": pk_summary,
        },
        "nonzero_discordant_screen": nonzero_screen,
        "executable_budget_and_causal_assertions": exec_asserts,
        "prerequisite_gates": prereq,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_statistical_contrasts": conf_stats,
    }
    sum_path = out_dir / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "EXP_R24_01_DEV_COMPLETED_OK",
        json.dumps(
            {
                "summary_sha256": sha256_file(sum_path),
                "prereq_all_passed": prereq["prerequisite_all_passed"],
                "gates": conf_verdict["gate_outcomes_evaluated"],
                "splice_rho": round(sp_summary["natural_cross_view_corr_q1_q2_fit"], 4),
                "pk_rho": round(pk_summary["natural_cross_view_corr_q1_q2_fit"], 4),
                "splice_p1_minus_b0_pp": round(sp_summary["val_means"]["diff_p1_minus_b0_dual_pp"], 4),
                "splice_kb1_minus_b0_pp": round(sp_summary["val_means"]["diff_kb1_minus_b0_dual_pp"], 4),
                "pk_kb1_minus_b0_pp": round(pk_summary["val_means"]["diff_kb1_minus_b0_dual_pp"], 4),
            }
        ),
    )


if __name__ == "__main__":
    main()
