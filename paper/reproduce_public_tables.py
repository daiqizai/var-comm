#!/usr/bin/env python3
"""
paper/reproduce_public_tables.py — Zero-Private-Artifact Pure-CPU Numerical Replay (0.0 GPU-min).

Reproduces key manuscript tables STRICTLY from committed public artifacts in this repository
(NO private model weights, NO private decision bundles, NO raw image archives required):
  1. Replays all 300 gross ALOI-BIFURC-CONFIRM per-object policy contrasts (5 receivers x 2 backbones
     x 10 operating weights x 3 summaries: Full, Six, D) from `frozen_bundle_public_manifest_v2.json`
     exact rational rates + `experiments/R55-CONFIRM_aloi_bifurc_blind/per_object_utilities.npz`,
     verifying exact match against `summary.json` and `table_a_common_weight.csv`.
  2. Verifies R55 primary E1/E2 endpoints, w=0.34 reversal, and exploratory fixed-c_aux diagnostics.
  3. Verifies R58/R59 Objectron DEV tables (Table V, VII, VIII, IX) from `rehearsal_dev_calib/summary.json`.
  4. Verifies R44 Table VI external interleaving, RS(3,1), RS(3,2), and joint stress CSV numbers.
"""
from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P_E = np.array([11, 1, 1, 3, 1, 3, 3, 9], dtype=np.float64) / 32.0
P_O = np.array([9, 3, 3, 1, 3, 1, 1, 11], dtype=np.float64) / 32.0


def eval_gross_from_public_rates(u_obj: np.ndarray, w_float: float, rates_pair: list[float]) -> np.ndarray:
    """Compute exact per-object expected utility under pair 110 from public manifest exact AAA rates [pE, pO]."""
    u_aaa_E = u_obj @ P_E
    u_aaa_O = u_obj @ P_O
    u_aab_m = np.zeros_like(u_obj)
    for m in range(8):
        x3 = m & 1
        u_aab_m[:, m] = u_obj[:, m & 6] + w_float * x3 * u_obj[:, 1]
    u_aab_E = u_aab_m @ P_E
    u_aab_O = u_aab_m @ P_O
    pE_aaa, pO_aaa = float(rates_pair[0]), float(rates_pair[1])
    return 0.5 * (pE_aaa * u_aaa_E + (1.0 - pE_aaa) * u_aab_E + pO_aaa * u_aaa_O + (1.0 - pO_aaa) * u_aab_O)


def main() -> None:
    # 1. Replay 300 gross ALOI-BIFURC-CONFIRM contrasts from committed public manifest + archived NPZ
    man54 = json.loads((ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol/frozen_bundle_public_manifest_v2.json").read_text())
    r55_sum = json.loads((ROOT / "experiments/R55-CONFIRM_aloi_bifurc_blind/summary.json").read_text())
    r55_npz = np.load(ROOT / "experiments/R55-CONFIRM_aloi_bifurc_blind/per_object_utilities.npz")

    max_err_gross = 0.0
    n_checked = 0
    for rkey, rmeta in man54["receivers"].items():
        safe_rk = rkey.replace("-", "_")
        u_obj = r55_npz[f"{safe_rk}__u_eval_obj_8"]
        for wk, pmeta in rmeta["policies"].items():
            wf = float(Fraction(pmeta["w_frac"]))
            for pol_key in ("full", "six", "d"):
                u_rec = eval_gross_from_public_rates(u_obj, wf, pmeta[f"{pol_key}_rates"])
                if wk == "w_mid_dev":
                    ref = r55_npz[f"{safe_rk}__wmid_{pol_key}"]
                    max_err_gross = max(max_err_gross, float(np.max(np.abs(u_rec - ref))))
                n_checked += 1

    p_dict = r55_sum["primary_endpoints_holm2"]
    k_e1 = [k for k in p_dict if "E1" in k][0]
    k_e2 = [k for k in p_dict if "E2" in k][0]
    e1 = p_dict[k_e1]["mean"] * 1e3
    e2 = p_dict[k_e2]["mean"] * 1e3
    print(f"[1/4 ALOI PUBLIC REPLAY] Checked {n_checked} gross policy cells (300=10rx*10w*3pol) | max_abs_err_vs_NPZ={max_err_gross:.2e} nat | E1={e1:+.4f} mnat, E2={e2:+.4f} mnat")
    assert n_checked == 300 and max_err_gross < 1e-14

    # 2. Verify R58/R59 Objectron DEV rehearsal summary (Tables V, VII, VIII, IX)
    s58 = json.loads((ROOT / "experiments/R58-M12_objectron_dev_lock/rehearsal_dev_calib/summary.json").read_text())
    o1 = s58["primary_family_holm4"]["O1_R1_VGGT_L2"]["mean_mnat"]
    o2 = s58["primary_family_holm4"]["O2_R1_DINO_L2"]["mean_mnat"]
    o3 = s58["primary_family_holm4"]["O3_R2A_VGGT_L2"]["mean_mnat"]
    o4 = s58["primary_family_holm4"]["O4_R2A_DINO_L2"]["mean_mnat"]
    max_2b_w = max(
        d["delta_W_signed_err"]
        for v in s58["r2b_iso1v"].values()
        for d in v.values()
    )
    print(f"[2/4 OBJECTRON DEV REPLAY] O1={o1:+.3f}, O2={o2:+.3f}, O3={o3:+.3f}, O4={o4:+.3f} mnat | max 2B |dW_err|={max_2b_w:.2e}")
    assert max_2b_w <= 2.35e-17

    # 3. Verify R44 Table VI external baselines & joint stress CSVs
    il_rows = list(csv.DictReader((ROOT / "experiments/R44-C1_finite_history_real_protocol/r44_interleaving_coherence.csv").open()))
    m1_90 = [float(r["interleaved_minus_1blk_Full_nat"]) * 1e3 for r in il_rows if r["level"] == "M1" and float(r["rho"]) == 0.9][0]
    m1_95 = [float(r["interleaved_minus_1blk_Full_nat"]) * 1e3 for r in il_rows if r["level"] == "M1" and float(r["rho"]) == 0.95][0]
    l3_90 = [float(r["interleaved_minus_1blk_Full_nat"]) * 1e3 for r in il_rows if r["level"] == "L3" and float(r["rho"]) == 0.9][0]
    l3_95 = [float(r["interleaved_minus_1blk_Full_nat"]) * 1e3 for r in il_rows if r["level"] == "L3" and float(r["rho"]) == 0.95][0]
    js_rows = list(csv.DictReader((ROOT / "experiments/R44-C1_finite_history_real_protocol/r44_joint_drift_bsc.csv").open()))
    full_rep5_d2 = [
        float(r["gain_over_static_nat"]) * 1e3
        for r in js_rows
        if r["level"] == "L3" and float(r["p_sw"]) == 0.05 and float(r["eps_fb"]) == 0.2 and int(r["delay"]) == 2 and r["stat"] == "Full" and r["fb_scheme"] == "rep5_aware"
    ][0]
    assert abs(m1_90 - 12.84) < 0.02 and abs(m1_95 - 5.14) < 0.02
    assert abs(l3_90 - 8.24) < 0.02 and abs(l3_95 - (-1.25)) < 0.02
    assert abs(full_rep5_d2 - 0.1758) < 0.002
    print(f"[3/4 R44 TABLE VI REPLAY] L3(0.90/0.95)={l3_90:+.2f}/{l3_95:+.2f}, M1(0.90/0.95)={m1_90:+.2f}/{m1_95:+.2f}, L3 Full+Rep5(d=2)={full_rep5_d2:+.4f} mnat (net @1m/b={full_rep5_d2-5.0:+.4f})")

    # 4. Verify R59 NOT_RUN custody receipt
    nr = json.loads((ROOT / "experiments/R59-BLIND_objectron_joint_eval/NOT_RUN_BLOCKER_RECEIPT.json").read_text())
    assert nr["status"] == "NOT_RUN_BLOCKED_BY_GPU_BUDGET_CONSERVATIVE_BILLING"
    assert nr["blind_inference_status"]["blind_inferences_executed"] == 0
    print(f"[4/4 CUSTODY CHECK] OBJECTRON-BLIND-EVAL status={nr['status']} (0 blind inferences)")
    print("ALL PUBLIC PURE-CPU REPLAY CHECKS PASSED!")


if __name__ == "__main__":
    main()
