#!/usr/bin/env python3
"""Execute R015-EXP2 on DS-048 (PhysioNet PTB-XL v1.0.3 Unique Clinical ECG Patients).

Strictly evaluates dev_train / dev_cal / dev_eval ONLY (never opens 0400 holdout_locked).
Outputs:
  - results/dev_summary.json
  - results/per_entity_dev_eval.csv.gz
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

EXP_DIR = Path(__file__).resolve().parent
ROUND_DIR = EXP_DIR.parent
sys.path.insert(0, str(ROUND_DIR / "scripts"))

from stage_ds048_ptbxl_patients import parse_and_verify_wfdb100  # noqa: E402
from features_models import fit_l2_logistic, fit_witness_classifiers, infer_witness_logodds  # noqa: E402
from fusion_rules import (  # noqa: E402
    compute_third_order_error_anatomy,
    decode_and_fuse_patient_packets,
    fit_fusion_parameters_on_dev_cal,
    FUSION_METHODS,
    select_cost_specific_choices_on_dev_cal,
)
from wire import (  # noqa: E402
    dequantize_logodds_u8,
    exhaustive_single_bit_crc_audit_9b,
    MODE_HARD_1BIT,
    MODE_SOFT_8BIT,
    pack_witness_packet,
    quantize_logodds_u8,
    unpack_witness_packet_no_slot,
)


HARD_1BIT_METHODS = (
    "M1_BestSingleWitness_Chow",
    "M2_FixedPair_Minimax",
    "M3_RandomPair_Symmetric",
    "M4_Hard_Majority_UnanimityFirst",
    "M5_Hard_NaiveBayes_Indep",
    "M6_Hard_PairwiseMaxEnt",
    "M7_Hard_8State_EmpBayes",
)
PRIMARY_COST_C = 0.065
COST_GRID = (0.03, 0.065, 0.10, 0.15)


def paired_bootstrap_ci(diff: np.ndarray, n_draws: int = 10000, seed: int = 20261215) -> dict:
    g = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_draws, g))
    means = np.sort(np.mean(diff[idx], axis=1))
    return {
        "n_entities": g,
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "ci9875_low": float(means[int(0.00625 * n_draws)]),
        "ci9875_high": float(means[int(0.99375 * n_draws) - 1]),
        "ci95_low": float(means[int(0.025 * n_draws)]),
        "ci95_high": float(means[int(0.975 * n_draws) - 1]),
    }


def bootstrap_dissent_gap(hard_votes: np.ndarray, y_true: np.ndarray, n_draws: int = 10000, seed: int = 2026121533) -> dict:
    """Patient-level bootstrap of Delta_dissent = r_U - r_S on natural dev_eval."""
    g = len(y_true)
    rng = np.random.default_rng(seed)
    errs = (hard_votes != y_true[:, None]).astype(np.float64)
    err_sum = np.sum(errs, axis=1)
    unan = ((err_sum == 0.0) | (err_sum == 3.0)).astype(np.float64)
    split = 1.0 - unan
    maj_err = (err_sum >= 2.0).astype(np.float64)

    idx = rng.integers(0, g, size=(n_draws, g))
    u_num = np.sum((unan * maj_err)[idx], axis=1)
    u_den = np.maximum(np.sum(unan[idx], axis=1), 1.0)
    s_num = np.sum((split * maj_err)[idx], axis=1)
    s_den = np.maximum(np.sum(split[idx], axis=1), 1.0)
    deltas = np.sort((u_num / u_den) - (s_num / s_den))
    obs = float((np.sum(unan * maj_err) / max(np.sum(unan), 1.0)) - (np.sum(split * maj_err) / max(np.sum(split), 1.0)))
    return {
        "n_patients": g,
        "observed_delta_rU_minus_rS": obs,
        "ci9875_low": float(deltas[int(0.00625 * n_draws)]),
        "ci9875_high": float(deltas[int(0.99375 * n_draws) - 1]),
        "ci95_low": float(deltas[int(0.025 * n_draws)]),
        "ci95_high": float(deltas[int(0.975 * n_draws) - 1]),
    }


def load_pool_from_raw_wfdb(rows: list[dict], ds_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sigs = np.empty((len(rows), 12, 1000), dtype=np.float64)
    ys = np.empty(len(rows), dtype=np.int32)
    folds = np.empty(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        hp = ds_dir / r["hea_rel"]
        dp = ds_dir / r["dat_rel"]
        assert hashlib.sha256(hp.read_bytes()).hexdigest() == r["hea_sha256"]
        assert hashlib.sha256(dp.read_bytes()).hexdigest() == r["dat_sha256"]
        sig_mv, ein_rmse = parse_and_verify_wfdb100(hp, dp)
        assert abs(ein_rmse - r["einthoven_rmse_mv"]) < 1e-5
        sigs[i] = sig_mv
        ys[i] = int(r["label_mi"])
        folds[i] = int(r["strat_fold"])
    return sigs, ys, folds


def serialize_pool_packets(
    sigs: np.ndarray,
    witness_models: dict,
) -> tuple[list[tuple[bytes, bytes, bytes]], list[tuple[bytes, bytes, bytes]], list[bytes], np.ndarray]:
    hard_triplets = []
    soft_triplets = []
    central_9b_pkts = []
    hard_mat = np.empty((len(sigs), 3), dtype=np.int32)

    for slot, sig in enumerate(sigs):
        h_list = []
        s_list = []
        for wid in (1, 2, 3):
            ell, _, hbit = infer_witness_logodds(sig, witness_models[wid])
            q8 = quantize_logodds_u8(ell)
            ph = pack_witness_packet(wid, MODE_HARD_1BIT, slot, hbit)
            ps = pack_witness_packet(wid, MODE_SOFT_8BIT, slot, q8)
            assert len(ph) == 9 and len(ps) == 9
            h_list.append(ph)
            s_list.append(ps)
            hard_mat[slot, wid - 1] = hbit
        hard_triplets.append((h_list[0], h_list[1], h_list[2]))
        soft_triplets.append((s_list[0], s_list[1], s_list[2]))

        ell_c, _, _ = infer_witness_logodds(sig, witness_models[0])
        pc = pack_witness_packet(0, MODE_SOFT_8BIT, slot, quantize_logodds_u8(ell_c))
        assert len(pc) == 9
        central_9b_pkts.append(pc)

    return hard_triplets, soft_triplets, central_9b_pkts, hard_mat


def evaluate_controlled_third_order_sweep(anat_eval: dict, c_cost: float) -> dict:
    """Controlled moment-locked sweep I_third_order over exact Frechet interval [t_min, t_max] (reported strictly separate from natural ECG!)."""
    p1, p2, p3 = anat_eval["p_single_errors"]
    p12 = anat_eval["p_pairwise_errors"]["p12"]
    p13 = anat_eval["p_pairwise_errors"]["p13"]
    p23 = anat_eval["p_pairwise_errors"]["p23"]
    s1 = p1 + p2 + p3
    s2 = p12 + p13 + p23
    u_const = 1.0 - s1 + s2
    t_min = max(0.0, p12 + p13 - p1, p12 + p23 - p2, p13 + p23 - p3)
    t_max = min(p12, p13, p23, u_const)
    t_rev = (u_const * s2) / (1.0 + 2.0 * u_const)

    t_grid = np.linspace(t_min, t_max, 25)
    curve = []
    # Minimax best fixed 2-witness risk (independent of 3rd-order t!)
    best_pair_risk = min(
        (1.0 - p1 - p2 + 2.0 * p12) * min(pij / max(1.0 - pi - pj + 2.0 * pij, 1e-12), c_cost)
        + (pi + pj - 2.0 * pij) * c_cost
        for (pi, pj, pij) in ((p1, p2, p12), (p1, p3, p13), (p2, p3, p23))
    )
    for t in t_grid:
        tf = float(t)
        ru = tf / max(u_const, 1e-12)
        rs = (s2 - 3.0 * tf) / max(1.0 - u_const, 1e-12)
        # Optimal symmetric/shell selective risk given true t vs Unanimity-First monotone ceiling
        opt_shell_risk = u_const * min(ru, c_cost) + (1.0 - u_const) * min(rs, c_cost)
        monotone_unan_first_risk = min(
            c_cost,
            u_const * ru + (1.0 - u_const) * c_cost,
            u_const * ru + (1.0 - u_const) * rs,
        )
        curve.append(
            {
                "t": round(tf, 6),
                "r_U": round(ru, 6),
                "r_S": round(rs, 6),
                "r_U_gt_r_S": bool(ru > rs + 1e-12),
                "optimal_shell_selective_risk": round(opt_shell_risk, 6),
                "unanimity_first_monotone_risk": round(monotone_unan_first_risk, 6),
                "fixed_pair_2witness_risk_t_invariant": round(best_pair_risk, 6),
            }
        )
    return {
        "WARNING_CONTROLLED_SYNTHETIC_MOMENT_SWEEP_NOT_NATURAL_CLINICAL_OBSERVATION": True,
        "locked_natural_1st_2nd_moments_from_dev_eval": {
            "p_single": [p1, p2, p3],
            "p_pairwise": [p12, p13, p23],
            "U": round(u_const, 6),
            "t_min": round(t_min, 6),
            "t_max": round(t_max, 6),
            "t_rev": round(t_rev, 6),
            "t_emp_natural": anat_eval["t_emp_observed"],
        },
        "sweep_points": curve,
    }


def main() -> None:
    local_env = os.environ.get("SEMCOM_LOCAL_STATE_DIR")
    if not local_env:
        raise RuntimeError("SEMCOM_LOCAL_STATE_DIR environment variable must be set")
    local_root = Path(local_env).resolve()

    dev_manifest_path = local_root / "splits" / "R015_exp2_dev_splits.json"
    dev_raw = dev_manifest_path.read_bytes()
    dev_sha = hashlib.sha256(dev_raw).hexdigest()
    cert = json.loads((ROUND_DIR / "splits_exp2_cert.json").read_text(encoding="utf-8"))
    assert dev_sha == cert["dev_manifest_sha256"], "EXP2 dev manifest SHA-256 mismatch!"

    dev_obj = json.loads(dev_raw)
    ds_dir = local_root / dev_obj["ptbxl_rel_dir"]
    rows_tr = dev_obj["splits"]["dev_train"]
    rows_cal = dev_obj["splits"]["dev_cal"]
    rows_ev = dev_obj["splits"]["dev_eval"]

    print(f"Loading & WFDB-verifying DS-048 patients ({len(rows_tr)} train, {len(rows_cal)} cal, {len(rows_ev)} eval)...", flush=True)
    sigs_tr, y_tr, folds_tr = load_pool_from_raw_wfdb(rows_tr, ds_dir)
    sigs_cal, y_cal, _ = load_pool_from_raw_wfdb(rows_cal, ds_dir)
    sigs_ev, y_ev, _ = load_pool_from_raw_wfdb(rows_ev, ds_dir)

    print("Training frozen anatomical lead-group L2 logistic classifiers strictly on dev_train & calibrating on dev_cal...", flush=True)
    witness_models = fit_witness_classifiers(sigs_tr, y_tr, folds_tr, sigs_cal, y_cal)

    hard_cal_pkts, soft_cal_pkts, cent_cal_pkts, hard_mat_cal = serialize_pool_packets(sigs_cal, witness_models)
    hard_ev_pkts, soft_ev_pkts, cent_ev_pkts, hard_mat_ev = serialize_pool_packets(sigs_ev, witness_models)

    # Fit Centralized 9 B calibrator on dev_cal quantized 8-bit packet payloads
    cent_cal_ells = np.array([[dequantize_logodds_u8(unpack_witness_packet_no_slot(p)[2])] for p in cent_cal_pkts])
    wc_9b, bc_9b = fit_l2_logistic(cent_cal_ells, y_cal, l2_reg=0.1)

    fusion_fit = fit_fusion_parameters_on_dev_cal(hard_cal_pkts, soft_cal_pkts, y_cal)

    # Exhaustive single-bit CRC-16 flip audit on all dev_eval 9 B packets (K05)
    all_eval_9b = [p for trip in hard_ev_pkts for p in trip] + [p for trip in soft_ev_pkts for p in trip] + cent_ev_pkts
    crc_audit = exhaustive_single_bit_crc_audit_9b(all_eval_9b)
    assert crc_audit["unrejected_single_bit_flips"] == 0

    # Natural third-order error anatomy on dev_cal and dev_eval
    anat_cal = compute_third_order_error_anatomy(hard_mat_cal, y_cal)
    anat_ev = compute_third_order_error_anatomy(hard_mat_ev, y_ev)
    dissent_boot = bootstrap_dissent_gap(hard_mat_ev, y_ev, n_draws=10000, seed=2026121533)

    # Evaluate M1..M8 + Diag_Centralized12Lead_9B across COST_GRID
    cost_results = {}
    primary_per_patient_losses: dict[str, np.ndarray] = {}
    primary_per_patient_acc: dict[str, np.ndarray] = {}
    primary_per_patient_q: dict[str, np.ndarray] = {}

    for c_val in COST_GRID:
        choices = select_cost_specific_choices_on_dev_cal(fusion_fit, y_cal, c_val)
        m_table = {}
        losses_by_m: dict[str, np.ndarray] = {}
        for mname in FUSION_METHODS:
            losses = np.empty(len(y_ev), dtype=np.float64)
            accs = np.empty(len(y_ev), dtype=np.float64)
            err_acc = np.empty(len(y_ev), dtype=np.float64)
            qs = np.empty(len(y_ev), dtype=np.float64)
            for i in range(len(y_ev)):
                acc_w, pred_y, q_post = decode_and_fuse_patient_packets(
                    hard_ev_pkts[i], soft_ev_pkts[i], mname, c_val, fusion_fit, choices
                )
                wrong = 1.0 if int(pred_y) != int(y_ev[i]) else 0.0
                losses[i] = acc_w * wrong + (1.0 - acc_w) * c_val
                accs[i] = acc_w
                err_acc[i] = acc_w * wrong
                qs[i] = q_post
            losses_by_m[mname] = losses
            cov = float(np.mean(accs))
            cond_err = float(np.sum(err_acc) / max(float(np.sum(accs)), 1e-12)) if cov > 1e-9 else 0.0
            m_table[mname] = {
                "total_wire_bytes": 27,
                "selective_risk_Lc": round(float(np.mean(losses)), 6),
                "coverage": round(cov, 6),
                "accepted_error_rate": round(cond_err, 6),
            }
            if abs(c_val - PRIMARY_COST_C) < 1e-12:
                primary_per_patient_losses[mname] = losses
                primary_per_patient_acc[mname] = accs
                primary_per_patient_q[mname] = qs

        # Centralized 12-lead 9 B diagnostic
        c_losses = np.empty(len(y_ev), dtype=np.float64)
        c_accs = np.empty(len(y_ev), dtype=np.float64)
        c_err_acc = np.empty(len(y_ev), dtype=np.float64)
        for i in range(len(y_ev)):
            wid, mode, pay = unpack_witness_packet_no_slot(cent_ev_pkts[i])
            assert wid == 0 and mode == MODE_SOFT_8BIT
            ell_c = dequantize_logodds_u8(pay)
            q_c = float(expit(wc_9b[0] * ell_c + bc_9b))
            acc_w = 1.0 if min(q_c, 1.0 - q_c) <= c_val else 0.0
            pred_y = 1 if q_c >= 0.5 else 0
            wrong = 1.0 if pred_y != int(y_ev[i]) else 0.0
            c_losses[i] = acc_w * wrong + (1.0 - acc_w) * c_val
            c_accs[i] = acc_w
            c_err_acc[i] = acc_w * wrong
        m_table["Diag_Centralized12Lead_Soft8bit_9B"] = {
            "total_wire_bytes": 9,
            "selective_risk_Lc": round(float(np.mean(c_losses)), 6),
            "coverage": round(float(np.mean(c_accs)), 6),
            "accepted_error_rate": round(float(np.sum(c_err_acc) / max(float(np.sum(c_accs)), 1e-12)), 6),
        }

        best_hard = min(HARD_1BIT_METHODS, key=lambda m: float(np.mean(losses_by_m[m])))
        cost_results[f"c_{c_val:.3f}"] = {
            "abstention_cost_c": c_val,
            "dev_cal_locked_choices": {
                "m1_best_witness": choices["m1_best_witness_idx"] + 1,
                "m2_best_pair": [choices["m2_best_pair"][0] + 1, choices["m2_best_pair"][1] + 1],
                "m4_monotone_mode": choices["m4_monotone_mode"],
            },
            "best_1bit_hard_method": best_hard,
            "methods": m_table,
        }

    # Shuffled-patient negative control on M8 at c = 0.065 (K15): mismatch W2 & W3 packets across patients!
    choices_065 = select_cost_specific_choices_on_dev_cal(fusion_fit, y_cal, PRIMARY_COST_C)
    shuf_m8_losses = np.empty(len(y_ev), dtype=np.float64)
    n_ev = len(y_ev)
    for i in range(n_ev):
        shuf_trip = (
            soft_ev_pkts[i][0],
            soft_ev_pkts[(i + 73) % n_ev][1],
            soft_ev_pkts[(i + 149) % n_ev][2],
        )
        acc_w, pred_y, _ = decode_and_fuse_patient_packets(
            hard_ev_pkts[i], shuf_trip, "M8_Soft8bit_LogOdds_Fusion", PRIMARY_COST_C, fusion_fit, choices_065
        )
        wrong = 1.0 if int(pred_y) != int(y_ev[i]) else 0.0
        shuf_m8_losses[i] = acc_w * wrong + (1.0 - acc_w) * PRIMARY_COST_C

    # Paired bootstrap hypothesis tests at primary c = 0.065 (Bonferroni alpha = 0.0125 -> 98.75% CI)
    best_hard_065 = cost_results["c_0.065"]["best_1bit_hard_method"]
    loss_best_hard = primary_per_patient_losses[best_hard_065]
    loss_m6 = primary_per_patient_losses["M6_Hard_PairwiseMaxEnt"]
    loss_m7 = primary_per_patient_losses["M7_Hard_8State_EmpBayes"]
    loss_m8 = primary_per_patient_losses["M8_Soft8bit_LogOdds_Fusion"]

    boot_m6_minus_m7 = paired_bootstrap_ci(loss_m6 - loss_m7, n_draws=10000, seed=2026121567)
    boot_besthard_minus_m8 = paired_bootstrap_ci(loss_best_hard - loss_m8, n_draws=10000, seed=2026121588)
    rel_gain_m8_vs_besthard = (float(np.mean(loss_best_hard)) - float(np.mean(loss_m8))) / max(float(np.mean(loss_best_hard)), 1e-12)

    h3_natural_reversal_pass = bool(
        anat_ev["delta_dissent_rU_minus_rS"] > 0.0
        and dissent_boot["ci9875_low"] > 0.0
    )
    m7_beats_m6_sig = bool(boot_m6_minus_m7["mean_diff"] > 0.0 and boot_m6_minus_m7["ci9875_low"] > 0.0)
    h4_soft_vs_hard_pass = bool(
        rel_gain_m8_vs_besthard >= 0.10
        and boot_besthard_minus_m8["ci9875_low"] > 0.0
    )
    m8_beats_all_hard = bool(float(np.mean(loss_m8)) < float(np.mean(loss_best_hard)))

    controlled_sweep = evaluate_controlled_third_order_sweep(anat_ev, PRIMARY_COST_C)

    gates = {
        "K02_patient_count_or_wfdb_sha256_triggered": False,
        "K03_cross_split_overlap_triggered": False,
        "K04_packet_length_or_sidechannel_triggered": False,
        "K05_single_bit_crc_failure_triggered": bool(crc_audit["unrejected_single_bit_flips"] != 0),
        "K11_natural_ECG_unanimity_reversal_falsified_triggered": not h3_natural_reversal_pass,
        "K12_M7_8state_fails_to_beat_M6_pairwise_maxent_triggered": not m7_beats_m6_sig,
        "K13_M8_soft8bit_dominates_all_1bit_hard_rules_triggered": m8_beats_all_hard,
        "K14_H4_soft8bit_10pct_gain_failed_triggered": not h4_soft_vs_hard_pass,
        "K15_shuffled_witness_control_failed_to_degrade_triggered": bool(
            float(np.mean(shuf_m8_losses)) <= float(np.mean(loss_m8)) + 0.01
        ),
    }

    # Per PREREGISTRATION_zh.md Section 4.2: DS-048 holdout unlocks ONLY if K02..K05, K11, K12 are ALL false!
    unlock_holdout = not any(
        gates[k]
        for k in (
            "K02_patient_count_or_wfdb_sha256_triggered",
            "K03_cross_split_overlap_triggered",
            "K04_packet_length_or_sidechannel_triggered",
            "K05_single_bit_crc_failure_triggered",
            "K11_natural_ECG_unanimity_reversal_falsified_triggered",
            "K12_M7_8state_fails_to_beat_M6_pairwise_maxent_triggered",
            "K15_shuffled_witness_control_failed_to_degrade_triggered",
        )
    )

    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    csv_gz_path = res_dir / "per_entity_dev_eval.csv.gz"
    with gzip.open(csv_gz_path, "wt", encoding="utf-8", newline="") as gz:
        fields = [
            "patient_id",
            "strat_fold",
            "label_mi",
            "mi_territory",
            "hard_w1_limb",
            "hard_w2_ant",
            "hard_w3_lat",
            "soft_u8_w1",
            "soft_u8_w2",
            "soft_u8_w3",
            "loss_c065_M1_Single",
            "loss_c065_M2_FixedPair",
            "loss_c065_M4_UnanFirst",
            "loss_c065_M6_PairwiseMaxEnt",
            "loss_c065_M7_8StateEmp",
            "loss_c065_M8_Soft8bit",
            "acc_c065_M8_Soft8bit",
            "post_q_M8_Soft8bit",
        ]
        writer = csv.DictWriter(gz, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows_ev):
            writer.writerow(
                {
                    "patient_id": r["patient_id"],
                    "strat_fold": r["strat_fold"],
                    "label_mi": int(y_ev[i]),
                    "mi_territory": r["mi_territory"],
                    "hard_w1_limb": int(hard_mat_ev[i, 0]),
                    "hard_w2_ant": int(hard_mat_ev[i, 1]),
                    "hard_w3_lat": int(hard_mat_ev[i, 2]),
                    "soft_u8_w1": unpack_witness_packet_no_slot(soft_ev_pkts[i][0])[2],
                    "soft_u8_w2": unpack_witness_packet_no_slot(soft_ev_pkts[i][1])[2],
                    "soft_u8_w3": unpack_witness_packet_no_slot(soft_ev_pkts[i][2])[2],
                    "loss_c065_M1_Single": round(float(primary_per_patient_losses["M1_BestSingleWitness_Chow"][i]), 6),
                    "loss_c065_M2_FixedPair": round(float(primary_per_patient_losses["M2_FixedPair_Minimax"][i]), 6),
                    "loss_c065_M4_UnanFirst": round(float(primary_per_patient_losses["M4_Hard_Majority_UnanimityFirst"][i]), 6),
                    "loss_c065_M6_PairwiseMaxEnt": round(float(loss_m6[i]), 6),
                    "loss_c065_M7_8StateEmp": round(float(loss_m7[i]), 6),
                    "loss_c065_M8_Soft8bit": round(float(loss_m8[i]), 6),
                    "acc_c065_M8_Soft8bit": round(float(primary_per_patient_acc["M8_Soft8bit_LogOdds_Fusion"][i]), 6),
                    "post_q_M8_Soft8bit": round(float(primary_per_patient_q["M8_Soft8bit_LogOdds_Fusion"][i]), 6),
                }
            )

    summary = {
        "round": "R015",
        "experiment": "R015-EXP2",
        "dataset_id": "DS-048",
        "dev_manifest_sha256": dev_sha,
        "pool_counts": {
            "dev_train_unique_patients": len(rows_tr),
            "dev_cal_unique_patients": len(rows_cal),
            "dev_eval_unique_patients": len(rows_ev),
        },
        "witness_classifier_summaries": {
            m["name"]: {
                "witness_id": wid,
                "leads": list(m["leads"]),
                "l2_reg_selected_on_dev_train": m["l2_reg_selected_on_dev_train"],
                "dev_train_cv_logloss": m["dev_train_cv_logloss"],
                "dev_cal_hard_error_rate": m["dev_cal_hard_error_rate"],
            }
            for wid, m in sorted(witness_models.items())
        },
        "crc16_exhaustive_single_bit_flip_audit": crc_audit,
        "natural_clinical_third_order_error_anatomy": {
            "dev_cal": anat_cal,
            "dev_eval": anat_ev,
            "dev_eval_dissent_gap_bootstrap_rU_minus_rS": dissent_boot,
            "dev_cal_8state_empirical_table": fusion_fit["counts_emp8_dev_cal"],
        },
        "primary_c065_comparisons": {
            "best_1bit_hard_method": best_hard_065,
            "best_1bit_hard_selective_risk": round(float(np.mean(loss_best_hard)), 6),
            "M6_pairwise_maxent_selective_risk": round(float(np.mean(loss_m6)), 6),
            "M7_8state_empbayes_selective_risk": round(float(np.mean(loss_m7)), 6),
            "M8_soft8bit_logodds_selective_risk": round(float(np.mean(loss_m8)), 6),
            "rel_risk_reduction_M8_vs_best_1bit_hard": round(rel_gain_m8_vs_besthard, 6),
            "paired_bootstrap_M6_minus_M7": boot_m6_minus_m7,
            "paired_bootstrap_best_hard_minus_M8": boot_besthard_minus_m8,
            "shuffled_patient_M8_negative_control_risk": round(float(np.mean(shuf_m8_losses)), 6),
        },
        "cost_sweep_results": cost_results,
        "controlled_moment_locked_third_order_sweep_c065": controlled_sweep,
        "hypotheses": {
            "H3_EXP2_NaturalUnanimityReversal_pass": h3_natural_reversal_pass,
            "M7_beats_M6_pairwise_maxent_significant": m7_beats_m6_sig,
            "H4_EXP2_Soft8bit_vs_Hard1bit_27B_10pct_pass": h4_soft_vs_hard_pass,
        },
        "kill_gates": gates,
        "unlock_holdout_recommendation": unlock_holdout,
    }

    (res_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        "R015-EXP2_COMPLETE:",
        f"Natural dev_eval r_U={anat_ev['r_U_unanimity_error_rate']:.4f}, r_S={anat_ev['r_S_split_error_rate']:.4f}",
        f"(t_emp={anat_ev['t_emp_observed']:.4f} vs t_rev={anat_ev['t_rev_threshold']:.4f}, [t_min,t_max]=[{anat_ev['frechet_t_min']:.4f},{anat_ev['frechet_t_max']:.4f}]),",
        f"best_hard={best_hard_065} ({np.mean(loss_best_hard):.4f}), M6={np.mean(loss_m6):.4f}, M7={np.mean(loss_m7):.4f}, M8_Soft8bit={np.mean(loss_m8):.4f}",
        f"(-{100.0*rel_gain_m8_vs_besthard:.2f}%), H3={h3_natural_reversal_pass}, H4={h4_soft_vs_hard_pass}, UNLOCK_HOLDOUT={unlock_holdout}",
        flush=True,
    )


if __name__ == "__main__":
    main()
