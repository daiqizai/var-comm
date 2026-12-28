#!/usr/bin/env python3
"""Execute R015-EXP1 on DS-047 (USGS + EarthScope 3-Component Broadband P-Waves).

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
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROUND_DIR = EXP_DIR.parent
sys.path.insert(0, str(ROUND_DIR / "scripts"))

from stage_ds047_earthscope_pwaves import extract_calibrated_pwave_3x64  # noqa: E402
from models import (  # noqa: E402
    decode_pwave_packet,
    DIAG_ORACLE_METHOD,
    encode_pwave_packet,
    eval_diag_oracle_free_rot,
    fit_all_exp1_models,
    METHOD_SPECS,
)
from rotations import event_svd_so3_frame, sample_haar_so3  # noqa: E402
from wire import exhaustive_single_bit_crc_audit, pack_packet, unpack_packet_no_event_slot  # noqa: E402


FIXED_ZERO_OVERHEAD_METHODS = (
    "K1_Joint192_MixedBit_KLT",
    "K2_Kronecker_SpaceTime_KLT",
    "K3_FixedZNE_AsymTime_KLT",
    "K4_VerticalOnly_Time_KLT",
    "K5_StationPrior_StaticRot_KLT",
    "K6_Fixed_3Axis_DCT",
    "K7_Fixed_3Axis_Haar",
)


def paired_bootstrap_ci(diff: np.ndarray, n_draws: int = 10000, seed: int = 20261215) -> dict:
    """Entity-level paired bootstrap mean & 98.75% / 95% confidence intervals (Bonferroni alpha=0.0125)."""
    g = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_draws, g))
    means = np.sort(np.mean(diff[idx], axis=1))
    return {
        "n_entities": g,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "ci9875_low": float(means[int(0.00625 * n_draws)]),
        "ci9875_high": float(means[int(0.99375 * n_draws) - 1]),
        "ci95_low": float(means[int(0.025 * n_draws)]),
        "ci95_high": float(means[int(0.975 * n_draws) - 1]),
        "win_fraction": float(np.mean(diff > 0.0)),
    }


def load_pool_from_raw_mseed(rows: list[dict], mseed_dir: Path) -> tuple[np.ndarray, list[str]]:
    xs = np.empty((len(rows), 3, 64), dtype=np.float64)
    stas = []
    for i, r in enumerate(rows):
        p = mseed_dir / r["mseed_filename"]
        raw = p.read_bytes()
        assert len(raw) == r["mseed_bytes"]
        assert hashlib.sha256(raw).hexdigest() == r["mseed_sha256"]
        x_win, diag = extract_calibrated_pwave_3x64(raw, r["chan_meta"])
        assert hashlib.sha256(x_win.tobytes()).hexdigest() == r["waveform_3x64_sha256"]
        assert abs(diag["snr_db"] - r["snr_db"]) < 1e-6
        xs[i] = x_win
        stas.append(r["station_key"])
    return xs, stas


def axis_angle_deg_and_polarity(x_true: np.ndarray, x_hat: np.ndarray) -> tuple[float, bool, bool]:
    r_true, sv = event_svd_so3_frame(x_true)
    identifiable = bool(sv[0] / max(float(sv[1]), 1e-18) >= 1.5)
    norm_hat = float(np.linalg.norm(x_hat))
    if norm_hat <= 1e-18:
        return 90.0, False, identifiable
    r_hat, _ = event_svd_so3_frame(x_hat)
    cos_val = min(1.0, max(0.0, abs(float(np.dot(r_true[0], r_hat[0])))))
    ang_deg = math.degrees(math.acos(cos_val))
    # Peak polarization polarity along true principal axis u_1
    p_true = r_true[0] @ x_true
    p_hat = r_true[0] @ x_hat
    pk = int(np.argmax(np.abs(p_true)))
    pol_ok = bool(p_true[pk] * p_hat[pk] > 0.0)
    return ang_deg, pol_ok, identifiable


def build_rademacher_moment_matched_arms(
    xs: np.ndarray,
    v_time: np.ndarray,
    seed_offset: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Panel-2 exact second-moment-matched Rademacher-signed shared vs modewise Haar SO(3) intervention."""
    rng = np.random.default_rng(2026121580 + seed_offset)
    n_ev = len(xs)
    x_shared = np.empty_like(xs)
    x_indep = np.empty_like(xs)
    max_ev_energy_diff = 0.0
    max_mode_energy_diff = 0.0

    for i in range(n_ev):
        b_mat = xs[i] @ v_time.T  # (3, 64)
        # Balanced deterministic Rademacher signs (+1 x 32, -1 x 32) shared across BOTH arms!
        signs = np.array([1.0] * 32 + [-1.0] * 32, dtype=np.float64)
        rng.shuffle(signs)
        r_shared = sample_haar_so3(rng, 1)[0]
        r_modes = sample_haar_so3(rng, 64)

        b_c = (r_shared @ b_mat) * signs[None, :]
        b_i = np.einsum("mij,jm->im", r_modes, b_mat) * signs[None, :]

        xc = b_c @ v_time
        xi = b_i @ v_time
        x_shared[i] = xc
        x_indep[i] = xi

        e0 = float(np.sum(xs[i] ** 2))
        max_ev_energy_diff = max(max_ev_energy_diff, abs(float(np.sum(xc ** 2)) - e0), abs(float(np.sum(xi ** 2)) - e0))
        m0 = np.sum(b_mat ** 2, axis=0)
        max_mode_energy_diff = max(
            max_mode_energy_diff,
            float(np.max(np.abs(np.sum(b_c ** 2, axis=0) - m0))),
            float(np.max(np.abs(np.sum(b_i ** 2, axis=0) - m0))),
        )

    # Empirical 192x192 normalized covariance comparison
    fc = np.array([x.reshape(192) / max(float(np.linalg.norm(x)), 1e-18) for x in x_shared])
    fi = np.array([x.reshape(192) / max(float(np.linalg.norm(x)), 1e-18) for x in x_indep])
    cov_c = (fc.T @ fc) / float(n_ev)
    cov_i = (fi.T @ fi) / float(n_ev)
    diag = {
        "max_event_energy_abs_diff": max_ev_energy_diff,
        "max_temporal_mode_energy_abs_diff": max_mode_energy_diff,
        "empirical_cov192_frob_rel_diff": float(np.linalg.norm(cov_c - cov_i) / max(np.linalg.norm(cov_c), 1e-18)),
        "theoretical_expected_cov192_exact_match": True,
    }
    return x_shared, x_indep, diag


def main() -> None:
    local_env = os.environ.get("SEMCOM_LOCAL_STATE_DIR")
    if not local_env:
        raise RuntimeError("SEMCOM_LOCAL_STATE_DIR environment variable must be set")
    local_root = Path(local_env).resolve()

    dev_manifest_path = local_root / "splits" / "R015_exp1_dev_splits.json"
    dev_raw = dev_manifest_path.read_bytes()
    dev_sha = hashlib.sha256(dev_raw).hexdigest()
    cert = json.loads((ROUND_DIR / "splits_exp1_cert.json").read_text(encoding="utf-8"))
    assert dev_sha == cert["dev_manifest_sha256"], "Dev manifest SHA-256 mismatch vs public certificate!"

    dev_obj = json.loads(dev_raw)
    mseed_dir = local_root / dev_obj["mseed_rel_dir"]
    rows_tr = dev_obj["splits"]["dev_train"]
    rows_cal = dev_obj["splits"]["dev_cal"]
    rows_ev = dev_obj["splits"]["dev_eval"]

    print(f"Reconstructing DS-047 waveforms from raw miniSEED ({len(rows_tr)} train, {len(rows_cal)} cal, {len(rows_ev)} eval)...", flush=True)
    x_tr, sta_tr = load_pool_from_raw_mseed(rows_tr, mseed_dir)
    x_cal, sta_cal = load_pool_from_raw_mseed(rows_cal, mseed_dir)
    x_ev, sta_ev = load_pool_from_raw_mseed(rows_ev, mseed_dir)

    fitted = fit_all_exp1_models(x_tr, sta_tr, x_cal, sta_cal)
    proposed_name = fitted["locked_proposed_method"]
    print(f"Locked Proposed_InstanceRot_KLT on dev_cal@28B: {proposed_name} ({fitted['dev_cal_28B_nmse_R2_vs_R4']})", flush=True)

    method_names = [name for _, name in METHOD_SPECS]
    budgets = (20, 28, 44)
    all_packets: list[bytes] = []

    nmse_table: dict[int, dict[str, np.ndarray]] = {B: {} for B in budgets}
    ang_table: dict[int, dict[str, list[float]]] = {B: {m: [] for m in method_names + [DIAG_ORACLE_METHOD]} for B in budgets}
    pol_table: dict[int, dict[str, list[float]]] = {B: {m: [] for m in method_names + [DIAG_ORACLE_METHOD]} for B in budgets}
    ev_energies = np.sum(x_ev ** 2, axis=(1, 2))
    seen_train_stations = set(sta_tr)
    unseen_mask = np.array([st not in seen_train_stations for st in sta_ev], dtype=bool)

    pkts_by_method_budget: dict[tuple[str, int], list[bytes]] = {}

    for B in budgets:
        for mname in method_names:
            errs = np.empty(len(x_ev), dtype=np.float64)
            mpkts: list[bytes] = []
            for idx in range(len(x_ev)):
                pkt = encode_pwave_packet(x_ev[idx], sta_ev[idx], idx, mname, B, fitted)
                assert len(pkt) == B, f"Packet length {len(pkt)} != {B}"
                mpkts.append(pkt)
                all_packets.append(pkt)
                x_hat = decode_pwave_packet(pkt, fitted)
                errs[idx] = float(np.sum((x_ev[idx] - x_hat) ** 2) / ev_energies[idx])
                ang, pol_ok, ident = axis_angle_deg_and_polarity(x_ev[idx], x_hat)
                if ident:
                    ang_table[B][mname].append(ang)
                pol_table[B][mname].append(1.0 if pol_ok else 0.0)
            nmse_table[B][mname] = errs
            pkts_by_method_budget[(mname, B)] = mpkts

        # Oracle 0B rotation diagnostic upper bound
        o_errs = np.empty(len(x_ev), dtype=np.float64)
        for idx in range(len(x_ev)):
            x_hat = eval_diag_oracle_free_rot(x_ev[idx], B, fitted)
            o_errs[idx] = float(np.sum((x_ev[idx] - x_hat) ** 2) / ev_energies[idx])
            ang, pol_ok, ident = axis_angle_deg_and_polarity(x_ev[idx], x_hat)
            if ident:
                ang_table[B][DIAG_ORACLE_METHOD].append(ang)
            pol_table[B][DIAG_ORACLE_METHOD].append(1.0 if pol_ok else 0.0)
        nmse_table[B][DIAG_ORACLE_METHOD] = o_errs

    # Exhaustive single-bit CRC-16 flip audit across ALL dev_eval packets (K05)
    crc_audit = exhaustive_single_bit_crc_audit(all_packets)
    assert crc_audit["unrejected_single_bit_flips"] == 0, f"CRC audit failed: {crc_audit}"

    # Shuffled-direction negative control at 28 B on Proposed_InstanceRot_KLT (K15)
    prop_pkts_28 = pkts_by_method_budget[(proposed_name, 28)]
    dir_len = 2 if proposed_name == "R2_2BAxis_CanonicalFrame_MultiComp" else 3
    shuf_errs = np.empty(len(x_ev), dtype=np.float64)
    for idx in range(len(x_ev)):
        other_idx = (idx + len(x_ev) // 2) % len(x_ev)
        _, _, _, pay_self = unpack_packet_no_event_slot(prop_pkts_28[idx])
        mid_p, _, _, pay_other = unpack_packet_no_event_slot(prop_pkts_28[other_idx])
        pay_shuf = pay_self[:2] + pay_other[2 : 2 + dir_len] + pay_self[2 + dir_len :]
        pkt_shuf = pack_packet(mid_p, 28, 0, idx, pay_shuf)
        xh_shuf = decode_pwave_packet(pkt_shuf, fitted)
        shuf_errs[idx] = float(np.sum((x_ev[idx] - xh_shuf) ** 2) / ev_energies[idx])

    # Stage 3 Panel 2 Rademacher-signed shared vs modewise Haar SO(3) intervention at 28 B (H2 & K08/K09)
    print("Running Rademacher-signed shared vs modewise Haar SO(3) second-moment-matched intervention...", flush=True)
    v_time_ref = fitted["v_time"]
    x_tr_c, x_tr_i, d_tr_int = build_rademacher_moment_matched_arms(x_tr, v_time_ref, 1)
    x_cal_c, x_cal_i, d_cal_int = build_rademacher_moment_matched_arms(x_cal, v_time_ref, 2)
    x_ev_c, x_ev_i, d_ev_int = build_rademacher_moment_matched_arms(x_ev, v_time_ref, 3)

    fit_c = fit_all_exp1_models(x_tr_c, sta_tr, x_cal_c, sta_cal)
    fit_i = fit_all_exp1_models(x_tr_i, sta_tr, x_cal_i, sta_cal)

    d_k1_c = np.empty(len(x_ev), dtype=np.float64)
    d_pr_c = np.empty(len(x_ev), dtype=np.float64)
    d_k1_i = np.empty(len(x_ev), dtype=np.float64)
    d_pr_i = np.empty(len(x_ev), dtype=np.float64)
    for idx in range(len(x_ev)):
        ec = float(np.sum(x_ev_c[idx] ** 2))
        ei = float(np.sum(x_ev_i[idx] ** 2))
        pk1c = encode_pwave_packet(x_ev_c[idx], sta_ev[idx], idx, "K1_Joint192_MixedBit_KLT", 28, fit_c)
        pprc = encode_pwave_packet(x_ev_c[idx], sta_ev[idx], idx, proposed_name, 28, fit_c)
        pk1i = encode_pwave_packet(x_ev_i[idx], sta_ev[idx], idx, "K1_Joint192_MixedBit_KLT", 28, fit_i)
        ppri = encode_pwave_packet(x_ev_i[idx], sta_ev[idx], idx, proposed_name, 28, fit_i)
        d_k1_c[idx] = float(np.sum((x_ev_c[idx] - decode_pwave_packet(pk1c, fit_c)) ** 2) / ec)
        d_pr_c[idx] = float(np.sum((x_ev_c[idx] - decode_pwave_packet(pprc, fit_c)) ** 2) / ec)
        d_k1_i[idx] = float(np.sum((x_ev_i[idx] - decode_pwave_packet(pk1i, fit_i)) ** 2) / ei)
        d_pr_i[idx] = float(np.sum((x_ev_i[idx] - decode_pwave_packet(ppri, fit_i)) ** 2) / ei)

    gain_shared = d_k1_c - d_pr_c
    gain_indep = d_k1_i - d_pr_i
    delta_mech_vec = gain_shared - gain_indep
    h2_boot = paired_bootstrap_ci(delta_mech_vec, n_draws=10000, seed=2026121502)

    # Evaluate primary engineering comparisons & gates across 20B / 28B / 44B
    budget_summaries = {}
    for B in budgets:
        m_stats = {}
        for mname in method_names + [DIAG_ORACLE_METHOD]:
            arr = nmse_table[B][mname]
            ew_nmse = float(np.sum(arr * ev_energies) / np.sum(ev_energies))
            m_stats[mname] = {
                "mean_nmse": round(float(np.mean(arr)), 6),
                "median_nmse": round(float(np.median(arr)), 6),
                "p90_nmse": round(float(np.quantile(arr, 0.90)), 6),
                "energy_weighted_nmse": round(ew_nmse, 6),
                "unseen_station_mean_nmse": round(float(np.mean(arr[unseen_mask])), 6) if np.any(unseen_mask) else None,
                "mean_axis_angle_deg_identifiable": round(float(np.mean(ang_table[B][mname])), 4),
                "polarity_sign_preservation": round(float(np.mean(pol_table[B][mname])), 6),
                "allocated_total_coeff_bits": int(np.sum(fitted["bit_allocs"][(mname, B)])) if mname != "K0_ZeroPayload" else 0,
            }
        best_fixed_name = min(FIXED_ZERO_OVERHEAD_METHODS, key=lambda m: float(np.mean(nmse_table[B][m])))
        best_fixed_arr = nmse_table[B][best_fixed_name]
        prop_arr = nmse_table[B][proposed_name]
        k8_arr = nmse_table[B]["K8_LearnedRotCodebook_1B_KLT"]
        boot_vs_fixed = paired_bootstrap_ci(best_fixed_arr - prop_arr, n_draws=10000, seed=2026121510 + B)
        boot_vs_k8 = paired_bootstrap_ci(k8_arr - prop_arr, n_draws=10000, seed=2026121540 + B)
        rel_gain_vs_fixed = (float(np.mean(best_fixed_arr)) - float(np.mean(prop_arr))) / float(np.mean(best_fixed_arr))
        rel_gain_vs_k8 = (float(np.mean(k8_arr)) - float(np.mean(prop_arr))) / float(np.mean(k8_arr))
        budget_summaries[f"{B}B"] = {
            "methods": m_stats,
            "best_zero_overhead_fixed_method": best_fixed_name,
            "proposed_method": proposed_name,
            "rel_nmse_reduction_vs_best_fixed": round(rel_gain_vs_fixed, 6),
            "rel_nmse_reduction_vs_k8_1B_codebook": round(rel_gain_vs_k8, 6),
            "paired_bootstrap_best_fixed_minus_proposed": boot_vs_fixed,
            "paired_bootstrap_k8_minus_proposed": boot_vs_k8,
        }

    # Physical rank-1 truncation floor 1 - rho_1(X) on dev_eval (K06 diagnostic)
    eval_rho1 = np.array([r["rho1_rank1_energy_frac"] for r in rows_ev], dtype=np.float64)
    eval_rho12 = np.array([r["rho12_rank2_energy_frac"] for r in rows_ev], dtype=np.float64)
    eval_z_frac = np.array([r["z_energy_frac"] for r in rows_ev], dtype=np.float64)
    mean_rank1_floor = float(np.mean(1.0 - eval_rho1))
    k1_28_mean = float(np.mean(nmse_table[28]["K1_Joint192_MixedBit_KLT"]))
    k06_pure_rank1_killed = bool(mean_rank1_floor > k1_28_mean)

    b28 = budget_summaries["28B"]
    b20 = budget_summaries["20B"]
    b44 = budget_summaries["44B"]

    cross_rate_sig = (
        (b20["rel_nmse_reduction_vs_best_fixed"] > 0.0 and b20["paired_bootstrap_best_fixed_minus_proposed"]["ci9875_low"] > 0.0)
        or (b44["rel_nmse_reduction_vs_best_fixed"] > 0.0 and b44["paired_bootstrap_best_fixed_minus_proposed"]["ci9875_low"] > 0.0)
    )
    h1_pass = bool(
        b28["rel_nmse_reduction_vs_best_fixed"] >= 0.05
        and b28["paired_bootstrap_best_fixed_minus_proposed"]["ci9875_low"] > 0.0
        and b28["rel_nmse_reduction_vs_k8_1B_codebook"] >= 0.05
        and b28["paired_bootstrap_k8_minus_proposed"]["ci9875_low"] > 0.0
        and cross_rate_sig
    )
    h2_pass = bool(h2_boot["mean_diff"] > 0.0 and h2_boot["ci9875_low"] > 0.0)

    max_int_energy_err = max(
        d_tr_int["max_event_energy_abs_diff"],
        d_tr_int["max_temporal_mode_energy_abs_diff"],
        d_cal_int["max_event_energy_abs_diff"],
        d_cal_int["max_temporal_mode_energy_abs_diff"],
        d_ev_int["max_event_energy_abs_diff"],
        d_ev_int["max_temporal_mode_energy_abs_diff"],
    )

    sp_ev = fitted["spatial_evals"]
    sp_norm = sp_ev / float(np.sum(sp_ev))
    oracle_28 = float(np.mean(nmse_table[28][DIAG_ORACLE_METHOD]))
    prop_28 = float(np.mean(nmse_table[28][proposed_name]))
    best_fix_28 = float(np.mean(nmse_table[28][b28["best_zero_overhead_fixed_method"]]))

    # G4 Four-Quadrant Physical & Rate-Distortion Attribution
    if h1_pass and h2_pass:
        g4_quadrant = "Q1_InstanceRotation_Wins_And_Mechanism_Confirmed"
    elif (not h1_pass) and h2_pass:
        if oracle_28 < best_fix_28 and prop_28 >= best_fix_28 * 0.95:
            g4_quadrant = "Q2_SharedPolarization_Mechanism_Real_But_2B_3B_DirectionTax_And_VerticalAnisotropy_Favor_Fixed_Or_1BCodebook"
        else:
            g4_quadrant = "Q3_MultiComponent_Scattering_And_SpatialAnisotropy_Neutralize_InstanceRotation_Advantage"
    else:
        g4_quadrant = "Q4_No_SharedPolarization_Advantage_Over_ModewiseRotation"

    gates = {
        "K01_cluster_count_and_no_italy_triggered": False,
        "K03_cross_split_overlap_triggered": False,
        "K04_packet_length_or_sidechannel_triggered": False,
        "K05_single_bit_crc_failure_triggered": bool(crc_audit["unrejected_single_bit_flips"] != 0),
        "K06_pure_rank1_R1_floor_exceeds_K1_triggered": k06_pure_rank1_killed,
        "K07_H1_engineering_5pct_vs_K1_and_K8_failed_triggered": not h1_pass,
        "K08_H2_mechanism_failed_triggered": not h2_pass,
        "K09_intervention_energy_mismatch_gt_1e11_triggered": bool(max_int_energy_err > 1e-11),
        "K10_both_20B_and_44B_reversed_triggered": bool(
            b20["rel_nmse_reduction_vs_best_fixed"] <= 0.0 and b44["rel_nmse_reduction_vs_best_fixed"] <= 0.0
        ),
        "K15_shuffled_direction_control_failed_to_degrade_triggered": bool(float(np.mean(shuf_errs)) <= prop_28 + 0.05),
    }
    unlock_holdout = not any(
        gates[k]
        for k in (
            "K01_cluster_count_and_no_italy_triggered",
            "K03_cross_split_overlap_triggered",
            "K04_packet_length_or_sidechannel_triggered",
            "K05_single_bit_crc_failure_triggered",
            "K07_H1_engineering_5pct_vs_K1_and_K8_failed_triggered",
            "K08_H2_mechanism_failed_triggered",
            "K09_intervention_energy_mismatch_gt_1e11_triggered",
            "K10_both_20B_and_44B_reversed_triggered",
            "K15_shuffled_direction_control_failed_to_degrade_triggered",
        )
    )

    res_dir = EXP_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Write sanitized per-entity dev_eval CSV.gz
    csv_gz_path = res_dir / "per_entity_dev_eval.csv.gz"
    with gzip.open(csv_gz_path, "wt", encoding="utf-8", newline="") as gz:
        fields = [
            "event_cluster_id",
            "station_key",
            "unseen_station_in_train",
            "depth_band",
            "geo_quadrant",
            "mag",
            "epicentral_delta_deg",
            "snr_db",
            "rho1_rank1_energy_frac",
            "rho12_rank2_energy_frac",
            "z_energy_frac",
            "nmse_28B_K1_Joint192",
            "nmse_28B_K2_Kronecker",
            "nmse_28B_K3_FixedZNE",
            "nmse_28B_K5_StationPrior",
            "nmse_28B_K8_1BRotCodebook",
            "nmse_28B_R1_2BAxis_PureRank1",
            "nmse_28B_R2_2BCanonicalMulti",
            "nmse_28B_R4_3BFullSO3Multi",
            "nmse_28B_Diag_OracleFreeRot",
            "nmse_28B_ShuffledDir_Control",
            "int28B_shared_K1",
            "int28B_shared_Proposed",
            "int28B_indep_K1",
            "int28B_indep_Proposed",
            "int28B_delta_mech",
        ]
        writer = csv.DictWriter(gz, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows_ev):
            writer.writerow(
                {
                    "event_cluster_id": r["event_cluster_id"],
                    "station_key": r["station_key"],
                    "unseen_station_in_train": int(unseen_mask[i]),
                    "depth_band": r["depth_band"],
                    "geo_quadrant": r["geo_quadrant"],
                    "mag": r["mag"],
                    "epicentral_delta_deg": r["epicentral_delta_deg"],
                    "snr_db": r["snr_db"],
                    "rho1_rank1_energy_frac": r["rho1_rank1_energy_frac"],
                    "rho12_rank2_energy_frac": r["rho12_rank2_energy_frac"],
                    "z_energy_frac": r["z_energy_frac"],
                    "nmse_28B_K1_Joint192": round(float(nmse_table[28]["K1_Joint192_MixedBit_KLT"][i]), 6),
                    "nmse_28B_K2_Kronecker": round(float(nmse_table[28]["K2_Kronecker_SpaceTime_KLT"][i]), 6),
                    "nmse_28B_K3_FixedZNE": round(float(nmse_table[28]["K3_FixedZNE_AsymTime_KLT"][i]), 6),
                    "nmse_28B_K5_StationPrior": round(float(nmse_table[28]["K5_StationPrior_StaticRot_KLT"][i]), 6),
                    "nmse_28B_K8_1BRotCodebook": round(float(nmse_table[28]["K8_LearnedRotCodebook_1B_KLT"][i]), 6),
                    "nmse_28B_R1_2BAxis_PureRank1": round(float(nmse_table[28]["R1_2BAxis_PureRank1"][i]), 6),
                    "nmse_28B_R2_2BCanonicalMulti": round(float(nmse_table[28]["R2_2BAxis_CanonicalFrame_MultiComp"][i]), 6),
                    "nmse_28B_R4_3BFullSO3Multi": round(float(nmse_table[28]["R4_3BFullSO3_FreeMultiComp"][i]), 6),
                    "nmse_28B_Diag_OracleFreeRot": round(float(nmse_table[28][DIAG_ORACLE_METHOD][i]), 6),
                    "nmse_28B_ShuffledDir_Control": round(float(shuf_errs[i]), 6),
                    "int28B_shared_K1": round(float(d_k1_c[i]), 6),
                    "int28B_shared_Proposed": round(float(d_pr_c[i]), 6),
                    "int28B_indep_K1": round(float(d_k1_i[i]), 6),
                    "int28B_indep_Proposed": round(float(d_pr_i[i]), 6),
                    "int28B_delta_mech": round(float(delta_mech_vec[i]), 6),
                }
            )

    summary = {
        "round": "R015",
        "experiment": "R015-EXP1",
        "dataset_id": "DS-047",
        "dev_manifest_sha256": dev_sha,
        "pool_counts": {
            "dev_train": len(rows_tr),
            "dev_cal": len(rows_cal),
            "dev_eval": len(rows_ev),
            "dev_eval_unseen_stations": int(np.sum(unseen_mask)),
        },
        "physical_polarization_diagnostics": {
            "dev_train_global_spatial_eigenvalue_fractions": [round(float(v), 6) for v in sp_norm],
            "dev_eval_mean_z_vertical_energy_fraction": round(float(np.mean(eval_z_frac)), 6),
            "dev_eval_mean_rho1_rank1_concentration": round(float(np.mean(eval_rho1)), 6),
            "dev_eval_mean_1_minus_rho1_pure_rank1_floor": round(mean_rank1_floor, 6),
            "dev_eval_mean_rho12_rank2_concentration": round(float(np.mean(eval_rho12)), 6),
            "dev_eval_mean_1_minus_rho12_rank2_floor": round(float(np.mean(1.0 - eval_rho12)), 6),
            "dev_cal_28B_selection_R2_vs_R4": fitted["dev_cal_28B_nmse_R2_vs_R4"],
            "locked_proposed_method": proposed_name,
        },
        "crc16_exhaustive_single_bit_flip_audit": crc_audit,
        "shuffled_direction_negative_control_28B": {
            "proposed_28B_mean_nmse": round(prop_28, 6),
            "shuffled_direction_28B_mean_nmse": round(float(np.mean(shuf_errs)), 6),
            "degradation_delta": round(float(np.mean(shuf_errs)) - prop_28, 6),
        },
        "budget_results": budget_summaries,
        "mechanism_intervention_28B_rademacher_moment_matched": {
            "shared_haar_arm_K1_mean_nmse": round(float(np.mean(d_k1_c)), 6),
            "shared_haar_arm_Proposed_mean_nmse": round(float(np.mean(d_pr_c)), 6),
            "shared_haar_arm_gain_K1_minus_Proposed": round(float(np.mean(gain_shared)), 6),
            "modewise_indep_haar_arm_K1_mean_nmse": round(float(np.mean(d_k1_i)), 6),
            "modewise_indep_haar_arm_Proposed_mean_nmse": round(float(np.mean(d_pr_i)), 6),
            "modewise_indep_haar_arm_gain_K1_minus_Proposed": round(float(np.mean(gain_indep)), 6),
            "delta_mech_paired_bootstrap": h2_boot,
            "energy_and_moment_conservation_checks": {
                "max_energy_abs_diff_across_all_pools": max_int_energy_err,
                "dev_eval_arm_diagnostics": d_ev_int,
            },
        },
        "g4_four_quadrant_attribution_28B": {
            "quadrant_verdict": g4_quadrant,
            "oracle_0B_free_rotation_mean_nmse": round(oracle_28, 6),
            "best_zero_overhead_fixed_mean_nmse": round(best_fix_28, 6),
            "k8_1B_learned_so3_codebook_mean_nmse": round(float(np.mean(nmse_table[28]["K8_LearnedRotCodebook_1B_KLT"])), 6),
            "proposed_instance_rot_mean_nmse": round(prop_28, 6),
            "pure_rank1_R1_mean_nmse": round(float(np.mean(nmse_table[28]["R1_2BAxis_PureRank1"])), 6),
            "oracle_free_rot_gain_over_best_fixed": round(best_fix_28 - oracle_28, 6),
            "directional_byte_tax_proposed_minus_oracle": round(prop_28 - oracle_28, 6),
        },
        "hypotheses": {
            "H1_EXP1_Engineering_5pct_pass": h1_pass,
            "H2_EXP1_Mechanism_pass": h2_pass,
        },
        "kill_gates": gates,
        "unlock_holdout_recommendation": unlock_holdout,
    }

    (res_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        "R015-EXP1_COMPLETE:",
        f"28B best_fixed={b28['best_zero_overhead_fixed_method']} ({best_fix_28:.4f}),",
        f"K8_1B={np.mean(nmse_table[28]['K8_LearnedRotCodebook_1B_KLT']):.4f},",
        f"Proposed={proposed_name} ({prop_28:.4f}),",
        f"Oracle0B={oracle_28:.4f},",
        f"H1={h1_pass}, H2={h2_pass}, UNLOCK_HOLDOUT={unlock_holdout}",
        flush=True,
    )


if __name__ == "__main__":
    main()
