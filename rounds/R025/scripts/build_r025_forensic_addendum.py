#!/usr/bin/env python3
r"""Deterministic Stage-5 Forensic Reconciliation & Round-Wide 6-Hypothesis Holm Certificate Builder (`R025`).

Without retraining any neural weights (`0` changes to Phase-A `dev_cal_selection_lock.json` or reconstructed pixels),
this script:
  1. Recomputes `H1b_R025` contrasts of `I-9` against ALL FIVE zero-retraining frozen overlay baselines
     (`I-2`, `I-3`, `I-4`, `I-5`, `I-5b`) AND computes the preregistered joint dual-endpoint (`W_c` readability +
     pooled linear `-MSE_whole` and `-MSE_ink`) `80%` absorption statistics `C_80` directly from
     `ds057_c1_item_level_ledger.csv` and `ds058_native_c1_item_level_ledger.csv` using `SEED_BOOT_20K = 2026123188`.
  2. Recomputes `H2c_R025` hash `C_80 < 0` absorption-rejection bootstrap p-value (`p_boot_C80_lt_0_reject_absorption`)
     directly from `ds058/ds057/ds059_harq_item_level_ledger.csv` using `SEED_BOOT_20K = 2026123295` and includes it
     in `H2c_R025`'s composite p-value; explicitly marks exact count-matched `H2b` controls as retrospective diagnostics.
  3. Dynamically derives three-state hypothesis verdicts (`PASS` / `FAIL_FALSIFIED_AND_ABSORBED` / `FAIL_ABSORBED` /
     `FAIL_FALSIFIED` / `FAIL_INCONCLUSIVE`) purely from computed statistical outcomes (`0` hardcoded verdict maps),
     writes `rounds/R025/results/r025_stage5_forensic_addendum.json`, and synchronizes `EXP1` & `EXP2` `dev_summary.json`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
EXP1_DIR = ROUND_DIR / "exp1_compositing_vs_frozen_overlay_and_fusion"
EXP2_DIR = ROUND_DIR / "exp2_billed_harq_syndrome_vs_hash_and_static"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def holm_step_down_6(p_map: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, object]]:
    items = sorted(p_map.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, Dict[str, object]] = {}
    run_max = 0.0
    rejecting = True
    for r_i, (k, pv) in enumerate(items):
        mult = m - r_i
        adj = min(1.0, pv * mult)
        run_max = max(run_max, adj)
        thr = alpha / float(mult)
        if pv > thr:
            rejecting = False
        out[k] = {
            "raw_composite_p": pv,
            "holm_rank": r_i + 1,
            "holm_multiplier": mult,
            "holm_adjusted_p_6gate": run_max,
            "holm_alpha_threshold": thr,
            "pass_holm_at_0p05": bool(rejecting),
        }
    return out


def derive_dynamic_three_state_verdict(pass_holm: bool, min_margin_slack: float, is_absorbed_80pct: bool) -> str:
    """Purely data-driven three-state verdict classifier (zero hardcoded hypothesis->verdict map)."""
    if pass_holm and (not is_absorbed_80pct) and (min_margin_slack > 0.0):
        return "PASS"
    if is_absorbed_80pct and (min_margin_slack <= 0.0):
        return "FAIL_FALSIFIED_AND_ABSORBED"
    if is_absorbed_80pct:
        return "FAIL_ABSORBED"
    if min_margin_slack <= 0.0:
        return "FAIL_FALSIFIED"
    return "FAIL_INCONCLUSIVE"


def main() -> None:
    m1 = _load_mod("r025_exp1_mod", EXP1_DIR / "run_exp1.py")
    m2 = _load_mod("r025_exp2_mod", EXP2_DIR / "run_exp2.py")
    fw = m1.verify_triple_holdout_firewalls()

    exp1_p = EXP1_DIR / "results" / "dev_summary.json"
    exp2_p = EXP2_DIR / "results" / "dev_summary.json"
    exp1 = json.loads(exp1_p.read_text(encoding="utf-8"))
    exp2 = json.loads(exp2_p.read_text(encoding="utf-8"))

    short_to_full = {
        "I0": "I0_Joint_THardMBR",
        "I1": "I1_DirectTemplate_AP",
        "I2": "I2_Frozen_HardPaste",
        "I3": "I3_Frozen_4ParamShrinkageRGB",
        "I4": "I4_Frozen_1ParamHighFreqResidual",
        "I5": "I5_Frozen_CalibratedContrastOverlay",
        "I5b": "I5b_Frozen_MorphRingInpaintOverlay",
        "I6": "I6_Joint_LossWeightBest",
        "I7": "I7_Joint_TextBoostAttnFusion",
        "I8": "I8_DedicatedBg_PlainAlpha",
        "I9": "I9_DedicatedBg_ContrastCompositor",
    }
    frozen_5_shorts = ("I2", "I3", "I4", "I5", "I5b")

    def compute_exp1_frozen_and_dual_absorption(csv_p: Path, seed_boot: int, is_cluster: bool) -> Dict[str, object]:
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n_items = len(rows)
        cids = np.array([int(r["cluster_id"]) for r in rows], dtype=np.int32) if is_cluster else np.arange(n_items, dtype=np.int32)
        wb = m1.build_cluster_weight_matrix(cids, m1.N_BOOT, seed_boot)

        dt = np.array([float(int(r["d_eq_t"]) == 1) for r in rows], dtype=np.float64)
        den_w = np.full(n_items, 32.0 * 64.0, dtype=np.float64)
        den_i = np.array([float(r["pix_ink"]) for r in rows], dtype=np.float64)

        v0_dt_rd = np.array([float(int(r["d_eq_t"]) == 1 and r["I0_prim"] == r["dec_str"]) for r in rows], dtype=np.float64)
        v9_dt_rd = np.array([float(int(r["d_eq_t"]) == 1 and r["I9_prim"] == r["dec_str"]) for r in rows], dtype=np.float64)
        sq0_w = np.array([float(r["I0_sq_whole"]) for r in rows], dtype=np.float64)
        sq9_w = np.array([float(r["I9_sq_whole"]) for r in rows], dtype=np.float64)
        sq0_i = np.array([float(r["I0_sq_ink"]) for r in rows], dtype=np.float64)
        sq9_i = np.array([float(r["I9_sq_ink"]) for r in rows], dtype=np.float64)

        # Also verify I-5b vs I-0 whole-PSNR inferential 1-sided 95% lower bound!
        sq5b_w = np.array([float(r["I5b_sq_whole"]) for r in rows], dtype=np.float64)
        i5b_vs_i0_psnr_w = m1.boot_pooled_psnr_diff(sq5b_w, sq0_w, den_w, wb, -0.20)

        out_wc: Dict[str, Dict[str, object]] = {}
        out_dual_abs: Dict[str, Dict[str, object]] = {}

        b_den_dt = np.maximum(wb @ dt, 1.0)
        b_den_w = np.maximum(wb @ den_w, 1.0)
        b_den_i = np.maximum(wb @ den_i, 1.0)

        b_wc_0 = 100.0 * (wb @ v0_dt_rd) / b_den_dt
        b_wc_9 = 100.0 * (wb @ v9_dt_rd) / b_den_dt
        b_umse_w_0 = -(wb @ sq0_w) / b_den_w
        b_umse_w_9 = -(wb @ sq9_w) / b_den_w
        b_umse_i_0 = -(wb @ sq0_i) / b_den_i
        b_umse_i_9 = -(wb @ sq9_i) / b_den_i

        pt_wc_0 = 100.0 * float(np.sum(v0_dt_rd) / max(np.sum(dt), 1.0))
        pt_wc_9 = 100.0 * float(np.sum(v9_dt_rd) / max(np.sum(dt), 1.0))
        pt_umse_w_0 = -float(np.sum(sq0_w) / np.sum(den_w))
        pt_umse_w_9 = -float(np.sum(sq9_w) / np.sum(den_w))
        pt_umse_i_0 = -float(np.sum(sq0_i) / np.sum(den_i))
        pt_umse_i_9 = -float(np.sum(sq9_i) / np.sum(den_i))

        wb_i64 = np.rint(wb).astype(np.int64)
        v0_i64 = np.rint(v0_dt_rd).astype(np.int64)
        v9_i64 = np.rint(v9_dt_rd).astype(np.int64)
        sq0_w_i64 = np.rint(sq0_w * 65025.0).astype(np.int64)
        sq9_w_i64 = np.rint(sq9_w * 65025.0).astype(np.int64)
        sq0_i_i64 = np.rint(sq0_i * 65025.0).astype(np.int64)
        sq9_i_i64 = np.rint(sq9_i * 65025.0).astype(np.int64)

        for sk in frozen_5_shorts:
            fk = short_to_full[sk]
            vk_dt_rd = np.array([float(int(r["d_eq_t"]) == 1 and r[f"{sk}_prim"] == r["dec_str"]) for r in rows], dtype=np.float64)
            sqk_w = np.array([float(r[f"{sk}_sq_whole"]) for r in rows], dtype=np.float64)
            sqk_i = np.array([float(r[f"{sk}_sq_ink"]) for r in rows], dtype=np.float64)
            out_wc[fk] = m1.boot_ratio_diff_and_c80(v9_dt_rd, vk_dt_rd, v0_dt_rd, dt, wb, 100.0, 1.00)

            b_wc_k = 100.0 * (wb @ vk_dt_rd) / b_den_dt
            b_umse_w_k = -(wb @ sqk_w) / b_den_w
            b_umse_i_k = -(wb @ sqk_i) / b_den_i

            pt_wc_k = 100.0 * float(np.sum(vk_dt_rd) / max(np.sum(dt), 1.0))
            pt_umse_w_k = -float(np.sum(sqk_w) / np.sum(den_w))
            pt_umse_i_k = -float(np.sum(sqk_i) / np.sum(den_i))

            b_c80_wc = (b_wc_k - b_wc_0) - 0.80 * (b_wc_9 - b_wc_0)
            b_c80_mw = (b_umse_w_k - b_umse_w_0) - 0.80 * (b_umse_w_9 - b_umse_w_0)
            b_c80_mi = (b_umse_i_k - b_umse_i_0) - 0.80 * (b_umse_i_9 - b_umse_i_0)

            # Exact 64-bit integer zero-tie evaluation for joint dual-endpoint 80% absorption:
            # W_c C_80 >= 0  <=>  5*sum(vk) - 4*sum(v9) - sum(v0) >= 0
            # -MSE C_80 >= 0 <=>  5*sum(sqk) - 4*sum(sq9) - sum(sq0) <= 0  (in exact 255^2=65025 integer RGB units!)
            vk_i64 = np.rint(vk_dt_rd).astype(np.int64)
            sqk_w_i64 = np.rint(sqk_w * 65025.0).astype(np.int64)
            sqk_i_i64 = np.rint(sqk_i * 65025.0).astype(np.int64)
            wc_ge0_i64 = (wb_i64 @ (5 * vk_i64 - 4 * v9_i64 - v0_i64)) >= 0
            mw_ge0_i64 = (wb_i64 @ (5 * sqk_w_i64 - 4 * sq9_w_i64 - sq0_w_i64)) <= 0
            mi_ge0_i64 = (wb_i64 @ (5 * sqk_i_i64 - 4 * sq9_i_i64 - sq0_i_i64)) <= 0
            joint_abs_draws = wc_ge0_i64 & mw_ge0_i64 & mi_ge0_i64
            p_reject_joint_abs = float((int(np.sum(joint_abs_draws)) + 1) / (len(joint_abs_draws) + 1))
            out_dual_abs[fk] = {
                "C80_Wc_pp": (pt_wc_k - pt_wc_0) - 0.80 * (pt_wc_9 - pt_wc_0),
                "C80_Wc_lower95_1sided_pp": float(np.quantile(b_c80_wc, 0.05)),
                "C80_negMSE_whole": (pt_umse_w_k - pt_umse_w_0) - 0.80 * (pt_umse_w_9 - pt_umse_w_0),
                "C80_negMSE_whole_lower95_1sided": float(np.quantile(b_c80_mw, 0.05)),
                "C80_negMSE_ink": (pt_umse_i_k - pt_umse_i_0) - 0.80 * (pt_umse_i_9 - pt_umse_i_0),
                "C80_negMSE_ink_lower95_1sided": float(np.quantile(b_c80_mi, 0.05)),
                "joint_dual_endpoint_absorbed_80pct_statistically": bool(
                    np.quantile(b_c80_wc, 0.05) >= 0.0
                    and np.quantile(b_c80_mw, 0.05) >= 0.0
                    and np.quantile(b_c80_mi, 0.05) >= 0.0
                ),
                "p_boot_reject_joint_dual_absorption": p_reject_joint_abs,
            }

        return {
            "all_5_wc": out_wc,
            "all_5_dual_endpoint_absorption": out_dual_abs,
            "I5b_vs_I0_psnr_whole_inferential": i5b_vs_i0_psnr_w,
        }

    f57 = compute_exp1_frozen_and_dual_absorption(
        EXP1_DIR / "results" / "ds057_c1_item_level_ledger.csv", m1.SEED_BOOT_20K, is_cluster=False
    )
    f58 = compute_exp1_frozen_and_dual_absorption(
        EXP1_DIR / "results" / "ds058_native_c1_item_level_ledger.csv", m1.SEED_BOOT_20K + 7, is_cluster=True
    )

    g57 = exp1["confirmatory_gates"]["ds057_c1"]
    g58 = exp1["confirmatory_gates"]["ds058_native_c1"]
    g57["H1b"]["primary_Wc_I9_vs_all_5_frozen_overlays"] = f57["all_5_wc"]
    g57["H1b"]["dual_endpoint_Wc_and_linearMSE_80pct_absorption"] = f57["all_5_dual_endpoint_absorption"]
    g57["I5b_vs_I0_psnr_whole_inferential"] = f57["I5b_vs_I0_psnr_whole_inferential"]
    g58["H1b"]["primary_Wc_I9_vs_all_5_frozen_overlays"] = f58["all_5_wc"]
    g58["H1b"]["dual_endpoint_Wc_and_linearMSE_80pct_absorption"] = f58["all_5_dual_endpoint_absorption"]

    p_h1a_full = float(exp1["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"]["H1a_R025"])
    p_h1b_full = max(
        float(g57["H1b"]["primary_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),
        float(g57["H1b"]["secondary_BiGRU_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),
        float(g57["H1b"]["psnr_whole_I9_vs_locked_assassin"]["p_boot_gt_floor"]),
        float(g57["H1b"]["psnr_ink_I9_vs_locked_assassin"]["p_boot_gt_floor"]),
        max(float(v["p_boot_P_minus_A_gt_margin"]) for v in f57["all_5_wc"].values()),  # type: ignore[union-attr]
        max(float(v["p_boot_reject_joint_dual_absorption"]) for v in f57["all_5_dual_endpoint_absorption"].values()),  # type: ignore[union-attr]
        float(g58["H1b"]["primary_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),
        float(g58["H1b"]["secondary_BiGRU_Wc_I9_vs_locked_assassin"]["p_boot_P_minus_A_gt_margin"]),
        float(g58["H1b"]["psnr_whole_I9_vs_locked_assassin"]["p_boot_gt_floor"]),
        float(g58["H1b"]["psnr_ink_I9_vs_locked_assassin"]["p_boot_gt_floor"]),
        max(float(v["p_boot_P_minus_A_gt_margin"]) for v in f58["all_5_wc"].values()),  # type: ignore[union-attr]
        max(float(v["p_boot_reject_joint_dual_absorption"]) for v in f58["all_5_dual_endpoint_absorption"].values()),  # type: ignore[union-attr]
    )
    p_h1c_full = float(exp1["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"]["H1c_R025"])
    exp1["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"]["H1b_R025"] = p_h1b_full

    # Reconcile EXP2 H2b (locked-threshold confirmatory primary + retrospective matched-B diagnostic flag)
    # and H2c (include `p_boot_C80_lt_0_reject_absorption` on 4-bit random hash!) across ALL pooled & secondary analyses!
    def update_exp2_h2b_h2c(csv_p: Path, seed_boot: int, is_cluster: bool, hyp_blocks: Dict[str, Dict[str, object]]) -> None:
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cids = np.array([int(r["cluster_id"]) for r in rows], dtype=np.int32) if is_cluster else np.arange(len(rows), dtype=np.int32)
        uc = np.unique(cids)
        c2p = {int(c): i for i, c in enumerate(uc.tolist())}
        ic = np.array([c2p[int(c)] for c in cids.tolist()], dtype=np.int32)
        rng = np.random.default_rng(seed_boot)
        dr = rng.integers(0, len(uc), size=(m2.N_BOOT, len(uc)), dtype=np.int32)
        mt = np.zeros((m2.N_BOOT, len(uc)), dtype=np.float64)
        for b in range(m2.N_BOOT):
            mt[b] = np.bincount(dr[b], minlength=len(uc)).astype(np.float64)
        wb = mt[:, ic]

        v_base = np.array([float(r["fast_II6_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_ocr = np.array([float(r["fast_II9_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_gensem = np.array([float(r["fast_II10_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_chase = np.array([float(r["fast_II11_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_hash = np.array([float(r["fast_II12_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_nonmds = np.array([float(r["fast_II12b_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_rs3 = np.array([float(r["fast_II13_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        v_voi = np.array([float(r["fast_II14_pred"] == r["true_str"]) for r in rows], dtype=np.float64)
        is_hi_m3 = np.array([float(int(r["is_high_M3"]) == 1) for r in rows], dtype=np.float64)
        is_lo_m3 = 1.0 - is_hi_m3

        loc_rec = np.array([int(r["local_receipt_idx"]) for r in rows], dtype=np.int32)
        rec_cnt = np.bincount(loc_rec)
        weight_map = {
            "pooled": np.ones(len(rows), dtype=np.float64),
            "receipt_equal": 1.0 / np.maximum(rec_cnt[loc_rec].astype(np.float64), 1.0),
            "single_per_receipt": np.array([float(int(r["is_single_per_receipt"]) == 1) for r in rows], dtype=np.float64),
        }

        for w_kind, hyp_block in hyp_blocks.items():
            w_vec = weight_map[w_kind]
            # Recompute all margin_pp==0.0 and H2c contrasts with exact integer LCM zero-tie handling!
            hyp_block["H2b_trigger_and_fading"]["voi_vs_ocr"] = m2.paired_cluster_contrast(v_voi, v_ocr, v_base, w_vec, wb, margin_pp=0.0)  # type: ignore[index]
            hyp_block["H2b_trigger_and_fading"]["voi_vs_confidence_disc"] = m2.paired_cluster_contrast(v_voi, v_rs3, v_base, w_vec, wb, margin_pp=0.0)  # type: ignore[index]
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_II10_gensem_latent_mrc"] = m2.paired_cluster_contrast(v_rs3, v_gensem, v_base, w_vec, wb, margin_pp=0.5)  # type: ignore[index]
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_II11_chase_syndrome_rep"] = m2.paired_cluster_contrast(v_rs3, v_chase, v_base, w_vec, wb, margin_pp=0.5)  # type: ignore[index]
            hash_res = m2.paired_cluster_contrast(v_rs3, v_hash, v_base, w_vec, wb, margin_pp=0.0)
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"] = hash_res  # type: ignore[index]
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_II12b_non_mds_linear_gf16"] = m2.paired_cluster_contrast(v_rs3, v_nonmds, v_base, w_vec, wb, margin_pp=0.0)  # type: ignore[index]
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_hash4_in_high_M3"] = m2.paired_cluster_contrast(v_rs3, v_hash, v_base, w_vec * is_hi_m3, wb, margin_pp=0.0)  # type: ignore[index]
            hyp_block["H2c_payload_and_m3_collision"]["rs3_vs_hash4_in_low_M3"] = m2.paired_cluster_contrast(v_rs3, v_hash, v_base, w_vec * is_lo_m3, wb, margin_pp=0.0)  # type: ignore[index]
            hyp_block["H2b_trigger_and_fading"]["matched_B_audits"]["retrospective_eval_count_matched_diagnostic"] = True  # type: ignore[index]

            # Confirmatory H2b uses dev_cal-locked thresholds (`voi_vs_random`, `voi_vs_csi_only`)
            hyp_block["p_H2b"] = max(
                float(hyp_block["H2b_trigger_and_fading"]["voi_vs_random"]["p_boot_gt_margin"]),  # type: ignore[index]
                float(hyp_block["H2b_trigger_and_fading"]["voi_vs_csi_only"]["p_boot_gt_margin"]),  # type: ignore[index]
            )
            # Confirmatory H2c enforces `rs3 > gensem + 0.5`, `rs3 > chase + 0.5`, `rs3 > hash4`, `C80_hash < 0`, AND `M3_interaction > 0`!
            h2c_sub = hyp_block["H2c_payload_and_m3_collision"]  # type: ignore[assignment]
            hyp_block["p_H2c"] = max(
                float(h2c_sub["rs3_vs_II10_gensem_latent_mrc"]["p_boot_gt_margin"]),  # type: ignore[index]
                float(h2c_sub["rs3_vs_II11_chase_syndrome_rep"]["p_boot_gt_margin"]),  # type: ignore[index]
                float(hash_res["p_boot_gt_margin"]),
                float(hash_res["p_boot_C80_lt_0_reject_absorption"]),
                float(h2c_sub["rs3_vs_hash4_high_minus_low_M3_interaction"]["p_boot_gt_0"]),  # type: ignore[index]
            )

    update_exp2_h2b_h2c(
        EXP2_DIR / "results" / "ds058_harq_item_level_ledger.csv", m2.SEED_BOOT_20K, True,
        {
            "pooled": exp2["ds058_sroie_l3to4_9900"]["hypothesis_tests_pooled"],
            "receipt_equal": exp2["ds058_sroie_l3to4_9900"]["hypothesis_tests_receipt_equal"],
            "single_per_receipt": exp2["ds058_sroie_l3to4_9900"]["hypothesis_tests_single_per_receipt"],
        },
    )
    update_exp2_h2b_h2c(
        EXP2_DIR / "results" / "ds057_harq_item_level_ledger.csv", m2.SEED_BOOT_20K + 11, False,
        {"pooled": exp2["ds057_svhn_l2to4_11100"]["hypothesis_tests"]},
    )
    update_exp2_h2b_h2c(
        EXP2_DIR / "results" / "ds059_l3to5_harq_item_level_ledger.csv", m2.SEED_BOOT_20K + 22, True,
        {"pooled": exp2["ds059_sroie_l3to5_99900"]["hypothesis_tests"]},
    )

    # Synchronize `reverse_feedback_sensitivity` key names & `dev_eval_16arms_harq_matrix.csv` label
    rfs = exp2["ds058_sroie_l3to4_9900"]["reverse_feedback_sensitivity"]
    exp2["ds058_sroie_l3to4_9900"]["reverse_feedback_sensitivity"] = {
        "noiseless_0pct_empirical_flip_rate_pct": rfs["noiseless_0pct_empirical_flip_rate_pct"],
        "primary_sigma0p62_empirical_flip_rate_pct": rfs["primary_sigma0p62_empirical_flip_rate_pct"],
        "severe_sigma0p85_empirical_flip_rate_pct": rfs["severe_sigma0p85_empirical_flip_rate_pct"],
        "noiseless_0pct_II14_em_pct": rfs["noiseless_0pct_II14_em_pct"],
        "primary_noisy_sigma0p62_II14_em_pct": rfs["primary_noisy_sigma0p62_II14_em_pct"],
        "severe_noisy_sigma0p85_II14_em_pct": rfs["severe_noisy_sigma0p85_II14_em_pct"],
        "noiseless_0pct_II13_em_pct": rfs["noiseless_0pct_II13_em_pct"],
        "primary_noisy_sigma0p62_II13_em_pct": rfs["primary_noisy_sigma0p62_II13_em_pct"],
        "severe_noisy_sigma0p85_II13_em_pct": rfs["severe_noisy_sigma0p85_II13_em_pct"],
    }

    hyp58 = exp2["ds058_sroie_l3to4_9900"]["hypothesis_tests_pooled"]
    hyp57 = exp2["ds057_svhn_l2to4_11100"]["hypothesis_tests"]
    hyp59 = exp2["ds059_sroie_l3to5_99900"]["hypothesis_tests"]

    p_h2a_full = max(float(hyp58["p_H2a"]), float(hyp57["p_H2a"]))
    p_h2b_full = max(float(hyp58["p_H2b"]), float(hyp57["p_H2b"]))
    p_h2c_full = max(float(hyp58["p_H2c"]), float(hyp57["p_H2c"]))
    exp2["confirmatory_gates"]["raw_composite_p_values_for_round_wide_6gate_holm"] = {
        "H2a_R025": p_h2a_full,
        "H2b_R025": p_h2b_full,
        "H2c_R025": p_h2c_full,
    }
    exp2["confirmatory_gates"]["within_exp2_holm_preview"] = m1.r024_exp1.holm_step_down_adjust(
        {"H2a_R025": p_h2a_full, "H2b_R025": p_h2b_full, "H2c_R025": p_h2c_full}, alpha=0.05
    )

    p_raw_6 = {
        "H1a_R025": p_h1a_full,
        "H1b_R025": p_h1b_full,
        "H1c_R025": p_h1c_full,
        "H2a_R025": p_h2a_full,
        "H2b_R025": p_h2b_full,
        "H2c_R025": p_h2c_full,
    }
    holm6 = holm_step_down_6(p_raw_6, alpha=0.05)

    # Dynamic margin slacks & 80% absorption flags computed directly from empirical metrics!
    jit = exp1["gate_I4_controlled_translation_uncertainty_sweep"]
    st58_best = str(hyp58["strongest_eval_static_arm"])
    st57_best = str(hyp57["strongest_eval_static_arm"])

    slack_and_abs = {
        "H1a_R025": (
            min(
                float(g57["H1a"]["psnr_whole_I9_vs_I0"]["delta_psnr_db"]) + 0.20,
                float(g58["H1a"]["psnr_whole_I9_vs_I0"]["delta_psnr_db"]) + 0.20,
                float(g57["H1a"]["Wc_I9_vs_I1_AP"]["delta_P_minus_A"]) + 2.00,
                float(g58["H1a"]["Wc_I9_vs_I1_AP"]["delta_P_minus_A"]) + 2.00,
            ),
            False,
        ),
        "H1b_R025": (
            min(
                float(g57["H1b"]["primary_Wc_I9_vs_locked_assassin"]["delta_P_minus_A"]) - 1.00,
                float(g58["H1b"]["primary_Wc_I9_vs_locked_assassin"]["delta_P_minus_A"]) - 1.00,
            ),
            any(bool(v["joint_dual_endpoint_absorbed_80pct_statistically"]) for v in f57["all_5_dual_endpoint_absorption"].values())  # type: ignore[union-attr]
            or any(bool(v["joint_dual_endpoint_absorbed_80pct_statistically"]) for v in f58["all_5_dual_endpoint_absorption"].values()),  # type: ignore[union-attr]
        ),
        "H1c_R025": (
            min(
                float(jit["interaction_test"]["interaction_g1p0_minus_g0p0_pp"]) - 2.00,
                1.00 - abs(float(jit["interaction_test"]["delta_Wc_at_sigma0_pp"])),
            ),
            False,
        ),
        "H2a_R025": (
            min(
                float(hyp58["H2a_vs_all_statics"][st58_best]["delta_P_minus_A_pp"]) - 1.00,
                float(hyp57["H2a_vs_all_statics"][st57_best]["delta_P_minus_A_pp"]) - 1.00,
            ),
            False,
        ),
        "H2b_R025": (
            min(
                float(hyp58["H2b_trigger_and_fading"]["voi_vs_random"]["delta_P_minus_A_pp"]) - 0.50,
                float(hyp58["H2b_trigger_and_fading"]["voi_vs_csi_only"]["delta_P_minus_A_pp"]) - 0.50,
                float(hyp57["H2b_trigger_and_fading"]["voi_vs_random"]["delta_P_minus_A_pp"]) - 0.50,
                float(hyp57["H2b_trigger_and_fading"]["voi_vs_csi_only"]["delta_P_minus_A_pp"]) - 0.50,
            ),
            False,
        ),
        "H2c_R025": (
            min(
                float(hyp58["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]["delta_P_minus_A_pp"]),
                float(hyp57["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]["delta_P_minus_A_pp"]),
            ),
            bool(hyp58["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]["absorbed_80pct_statistically"])
            or bool(hyp57["H2c_payload_and_m3_collision"]["rs3_vs_II12_4bit_random_hash"]["absorbed_80pct_statistically"]),
        ),
    }
    for hk, hv in holm6.items():
        slk, abf = slack_and_abs[hk]
        hv["min_required_margin_slack"] = slk
        hv["absorbed_80pct_flag"] = abf
        hv["three_state_verdict"] = derive_dynamic_three_state_verdict(bool(hv["pass_holm_at_0p05"]), slk, abf)

    all_pass = all(hv["three_state_verdict"] == "PASS" for hv in holm6.values())
    round_wide_block = {
        "family_size_m": 6,
        "alpha_fwer": 0.05,
        "n_passed": sum(1 for hv in holm6.values() if hv["three_state_verdict"] == "PASS"),
        "all_6_passed": all_pass,
        "unlock_holdout": all_pass,
        "holdout_decision": "YES" if all_pass else "NO",
        "hypotheses": holm6,
    }

    exp1["confirmatory_gates"]["round_wide_6gate_holm_and_verdicts"] = round_wide_block
    exp2["confirmatory_gates"]["round_wide_6gate_holm_and_verdicts"] = round_wide_block
    exp1_p.write_text(json.dumps(exp1, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    exp2_p.write_text(json.dumps(exp2, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    d58 = exp2["ds058_sroie_l3to4_9900"]
    d57 = exp2["ds057_svhn_l2to4_11100"]
    d59 = exp2["ds059_sroie_l3to5_99900"]
    addendum = {
        "round": "R025",
        "purpose": "Stage-5 complete preregistered 6-hypothesis Holm reconciliation, dual-endpoint (Wc + linear-MSE) 80% absorption audit, exact-tie hash C80 rejection p-value, Phase-A calibration ranking scope disclosure, retrospective matched-B qualification, and static crossover CI",
        "triple_holdout_firewalls": fw,
        "round_wide_6gate_holm_and_verdicts": round_wide_block,
        "exp1_all_5_frozen_overlays_and_dual_absorption_audit": {
            "phase_a_lock_ranking_scope_disclosure": (
                "Historical pre-evaluation Phase-A lock (dev_cal_selection_lock.json) evaluated dev_cal Teacher-A readability "
                "only across the two contrast-projected frozen overlays {I5, I5b} (selecting I5b on both datasets) without "
                "pre-evaluation dev_cal readability ranking for unprojected {I2, I3, I4}; the all-5-candidate (I2..I5b) "
                "comparisons and dual-endpoint absorption tests below are retrospective Stage-5 forensic evaluations."
            ),
            "ds057_c1_I9_vs_I2_to_I5b_Wc": f57["all_5_wc"],
            "ds057_c1_dual_endpoint_Wc_and_linearMSE_absorption": f57["all_5_dual_endpoint_absorption"],
            "ds057_I5b_vs_I0_psnr_whole_inferential": f57["I5b_vs_I0_psnr_whole_inferential"],
            "ds058_native_c1_I9_vs_I2_to_I5b_Wc": f58["all_5_wc"],
            "ds058_native_c1_dual_endpoint_Wc_and_linearMSE_absorption": f58["all_5_dual_endpoint_absorption"],
        },
        "exp2_static_crossover_and_feedback_flip_audit": {
            "ds058_static_II0_minus_II2": d58["hypothesis_tests_pooled"]["static_crossover_II0_16p8_minus_II2_24p0"],
            "ds057_static_II0_minus_II2": d57["hypothesis_tests"]["static_crossover_II0_16p8_minus_II2_24p0"],
            "ds059_static_II0_minus_II2": d59["hypothesis_tests"]["static_crossover_II0_16p8_minus_II2_24p0"],
            "ds058_reverse_feedback_sensitivity": d58["reverse_feedback_sensitivity"],
            "ds058_H2b_retrospective_matched_B_audits": d58["hypothesis_tests_pooled"]["H2b_trigger_and_fading"]["matched_B_audits"],
            "ds057_H2b_retrospective_matched_B_audits": d57["hypothesis_tests"]["H2b_trigger_and_fading"]["matched_B_audits"],
            "ds058_H2c_M3_interaction": d58["hypothesis_tests_pooled"]["H2c_payload_and_m3_collision"]["rs3_vs_hash4_high_minus_low_M3_interaction"],
            "ds057_H2c_M3_interaction": d57["hypothesis_tests"]["H2c_payload_and_m3_collision"]["rs3_vs_hash4_high_minus_low_M3_interaction"],
            "ds059_H2c_M3_interaction": d59["hypothesis_tests"]["H2c_payload_and_m3_collision"]["rs3_vs_hash4_high_minus_low_M3_interaction"],
        },
    }
    out_add = ROUND_DIR / "results" / "r025_stage5_forensic_addendum.json"
    out_add.write_text(json.dumps(addendum, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R025 FORENSIC ADDENDUM V2 BUILT] {out_add} ({out_add.stat().st_size} B) | UNLOCK_HOLDOUT={round_wide_block['holdout_decision']}")


if __name__ == "__main__":
    main()
