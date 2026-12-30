#!/usr/bin/env python3
r"""Publication-grade 4-panel diagnostic figure for Round R023 (`plot_r023_diagnostic.py`).

Follows `scientific-figure-making` (`figures4papers`) conventions:
  - High-contrast minimalist layout (`axes.spines.top = False`, `axes.spines.right = False`, `axes.linewidth = 1.6`)
  - Print-safe semantic palette + hatching + black bar edges (`pdf.fonttype = 42` vector PDF + `300 DPI` PNG)
  - Recomputes exact 61-point fixed-pixel risk-coverage curves directly from `slot_level_fixed_pixel_aurc_reg2.csv`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Tuple

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROUND_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE_DARK = "#0F4D92"
C_BLUE_MID = "#3775BA"
C_GREEN_DARK = "#2B7A4B"
C_GREEN_LIGHT = "#8BCF8B"
C_RED_DARK = "#B64342"
C_RED_LIGHT = "#E5989B"
C_GOLD = "#C88A00"
C_PURPLE = "#7B4F9D"
C_GRAY_DARK = "#4D4D4D"
C_GRAY_LIGHT = "#BDBDBD"


def compute_rc_curve_61(errors_01: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    n = len(errors_01)
    order_desc = np.lexsort((np.arange(n), scores))[::-1]
    err_sorted = errors_01[order_desc].astype(np.float64)
    err_oracle = np.sort(errors_01.astype(np.float64))
    covs = np.linspace(0.4, 1.0, 61)
    ks = np.maximum(np.round(covs * n).astype(np.int32), 1)
    risks = 100.0 * np.cumsum(err_sorted)[ks - 1] / ks.astype(np.float64)
    oracles = 100.0 * np.cumsum(err_oracle)[ks - 1] / ks.astype(np.float64)
    aurc = float(np.trapezoid(risks, covs) / 0.6)
    eaurc = float(np.trapezoid(risks - oracles, covs) / 0.6)
    return covs, risks, aurc, eaurc


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((ROUND_DIR / "exp1_spatial_glyph_canvas_and_teacher_shortcut" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_partner_decision_value_and_fixed_pixel_aurc" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    lock2 = json.loads((ROUND_DIR / "exp2_partner_decision_value_and_fixed_pixel_aurc" / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16.6, 10.8))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -----------------------------------------------------------------------
    # Panel (a): R023-EXP1 B=24 C3 (16+8) C0_AWGN Writing Gap Decomposition
    # -----------------------------------------------------------------------
    b24_c0 = exp1["operating_points"]["B24_C3_16p8__C0_AWGN"]["arms"]
    arm_order = [
        ("Legacy_R022_Dec24", "Leg\nR22", C_GRAY_LIGHT),
        ("A0_GlobalCond_ZeroCE", "A0\nGlob0", "#D9D9D9"),
        ("A1_TA_GlobalCond_TeacherA", "A1_TA\nGlobA", C_GRAY_DARK),
        ("A1_TB_GlobalCond_TeacherB", "A1_TB\nGlobB", "#7A7A7A"),
        ("B0_SpatialNoGlyph_ZeroCE", "B0\nNoGly0", "#F2D08A"),
        ("B1_TA_SpatialNoGlyph_TeacherA", "B1_TA\nNoGlyA", C_GOLD),
        ("B1_TB_SpatialNoGlyph_TeacherB", "B1_TB\nNoGlyB", "#D49B35"),
        ("C0_CanonicalGlyph_ZeroCE", "C0\nGlyph0", C_BLUE_MID),
        ("C1_TA_CanonicalGlyph_TeacherA", "C1_TA\nGlyphA", C_GREEN_DARK),
        ("C1_TB_CanonicalGlyph_TeacherB", "C1_TB\nGlyphB", C_BLUE_DARK),
    ]
    x_a = np.arange(len(arm_order))
    w_a = 0.27
    dec_em_line = b24_c0["Legacy_R022_Dec24"]["decoded_msg_em_pct"]

    em_vals = [b24_c0[k]["iso_blind_pixel_em_pct"] for k, _, _ in arm_order]
    em_lo = [em_vals[i] - b24_c0[arm_order[i][0]]["iso_blind_pixel_em_ci95_lo"] for i in range(len(arm_order))]
    em_hi = [b24_c0[arm_order[i][0]]["iso_blind_pixel_em_ci95_hi"] - em_vals[i] for i in range(len(arm_order))]

    wc_vals = [b24_c0[k]["W_correct_plate_pct"] for k, _, _ in arm_order]
    wc_lo = [wc_vals[i] - b24_c0[arm_order[i][0]]["W_correct_plate_ci95_lo"] for i in range(len(arm_order))]
    wc_hi = [b24_c0[arm_order[i][0]]["W_correct_plate_ci95_hi"] - wc_vals[i] for i in range(len(arm_order))]

    ww_vals = [b24_c0[k]["W_wrong_plate_pct"] for k, _, _ in arm_order]

    cols_a = [c for _, _, c in arm_order]
    ax_a.bar(x_a - w_a, wc_vals, width=w_a, color=cols_a, edgecolor="black", linewidth=1.0, yerr=[wc_lo, wc_hi], capsize=2.0, label="W_correct = P(R=D | D=T)")
    ax_a.bar(x_a, em_vals, width=w_a, color=cols_a, edgecolor="black", linewidth=1.0, hatch="//", alpha=0.88, yerr=[em_lo, em_hi], capsize=2.0, label="Overall Blind Pixel EM P(R=T)")
    ax_a.bar(x_a + w_a, ww_vals, width=w_a, color=C_RED_LIGHT, edgecolor="black", linewidth=0.9, hatch="..", alpha=0.85, label="W_wrong = P(R=D | D!=T)")
    ax_a.axhline(dec_em_line, color=C_RED_DARK, linestyle="--", linewidth=1.5, label=f"Decoded Msg EM P(D=T) = {dec_em_line:.1f}%")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.4)
    ax_a.set_ylabel("Whole-Plate Rate (%) [Isolated Blind Reader]")
    ax_a.set_ylim(0.0, max(max(wc_vals) + 12.0, dec_em_line + 14.0))
    ax_a.set_title("(a) EXP1 3x3 Writing Decomposition at B=24 C3 (16+8, C0_AWGN)")
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_a.legend(loc="upper left", fontsize=8.3, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (b): Dual-Teacher Shortcut S_teacher & Slot-1 Counterfactual Locality
    # -----------------------------------------------------------------------
    st_raw = exp1["operating_points"]["B24_C3_16p8__C0_AWGN"]["dual_teacher_shortcut_interaction_S_teacher"]
    st_lp = exp1["frequency_specificity_lowpass_0p75px_diagnostics"]["by_spatial_architecture"]
    cf_d = exp1["counterfactual_slot1_flip_locality_b24_c0"]

    archs = ["A_GlobalCond", "B_SpatialNoGlyph", "C_CanonicalGlyph"]
    arch_lbls = ["A: Global\nCond", "B: Spatial\nNo-Glyph", "C: Canonical\nGlyph"]
    cf_keys = ["A1_TA_GlobalCond_TeacherA", "B1_TA_SpatialNoGlyph_TeacherA", "C0_CanonicalGlyph_ZeroCE", "C1_TA_CanonicalGlyph_TeacherA"]
    cf_lbls = ["CF: A1_TA", "CF: B1_TA", "CF: C0\n(ZeroCE)", "CF: C1_TA"]

    xb_left = np.arange(3)
    xb_right = np.arange(4) + 3.8
    wb = 0.34

    s_before = [st_raw[a]["S_teacher_plate_em_pp"] for a in archs]
    s_bef_lo = [s_before[i] - st_raw[archs[i]]["S_teacher_plate_em_ci95"][0] for i in range(3)]
    s_bef_hi = [st_raw[archs[i]]["S_teacher_plate_em_ci95"][1] - s_before[i] for i in range(3)]

    s_after = [st_lp[a]["S_teacher_plate_em_after_lp0p75_pp"] for a in archs]
    s_aft_lo = [s_after[i] - st_lp[archs[i]]["S_teacher_plate_em_after_lp0p75_ci95"][0] for i in range(3)]
    s_aft_hi = [st_lp[archs[i]]["S_teacher_plate_em_after_lp0p75_ci95"][1] - s_after[i] for i in range(3)]

    cf_follow = [cf_d[k]["target_slot1_iso_follow_pct"] for k in cf_keys]
    cf_keep0 = [cf_d[k]["neighbor_slot0_iso_invariance_pct"] for k in cf_keys]

    ax_b.bar(xb_left - wb / 2, s_before, width=wb, color=C_RED_DARK, edgecolor="black", linewidth=1.0, yerr=[s_bef_lo, s_bef_hi], capsize=2.4, label="S_teacher Raw (pp)")
    ax_b.bar(xb_left + wb / 2, s_after, width=wb, color=C_RED_LIGHT, edgecolor="black", linewidth=1.0, hatch="//", yerr=[s_aft_lo, s_aft_hi], capsize=2.4, label="S_teacher After 0.75px LP (pp)")
    ax_b.bar(xb_right - wb / 2, cf_follow, width=wb, color=C_GREEN_DARK, edgecolor="black", linewidth=1.0, label="Slot-1 Target Flip Follow (%)")
    ax_b.bar(xb_right + wb / 2, cf_keep0, width=wb, color=C_BLUE_MID, edgecolor="black", linewidth=1.0, hatch="..", label="Neighbor Slot-0 Invariance (%)")

    ax_b.axvline(3.15, color="#888888", linestyle=":", linewidth=1.2)
    ax_b.axhline(0.0, color="#444444", linewidth=0.9)
    ax_b.set_xticks(list(xb_left) + list(xb_right))
    ax_b.set_xticklabels(arch_lbls + cf_lbls, fontsize=8.5)
    ax_b.set_ylabel("Interaction Effect (pp)  |  Locality Rate (%)")
    all_b_vals = s_before + s_after + cf_follow + cf_keep0
    ax_b.set_ylim(min(-3.0, min(all_b_vals) - 5.0), max(105.0, max(all_b_vals) + 12.0))
    ax_b.set_title("(b) EXP1 Dual-Teacher Shortcut S_teacher & Slot-1 Counterfactual Edit")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_b.legend(loc="upper left", fontsize=8.3, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (c): R023-EXP2 Part A Partner Decision Value Across REG1 / REG2 / REG3
    # -----------------------------------------------------------------------
    wz_t = exp2["preregistered_H2_R023_gates"]["selected_wz_target"]
    regs = [
        ("REG1_HomogHorizBlur", "REG1: Homog\nHoriz Blur"),
        ("REG2_HeterogLocalStrokeOcc_Intact", "REG2: Heterog\nStroke-Occ (Intact J)"),
        ("REG3_HeterogLocalStrokeOcc_RandPartner", "REG3: Heterog\nStroke-Occ (Rand J)"),
    ]
    sdiag = exp2["source_regime_diagnostics_dev_eval"]
    cls_res = exp2["classification_results"]

    arms_c = [
        ("D1_Hard4Bit_CalibratedJoint_8p8", "D1 Hard 10-State (8+8)", C_GRAY_DARK, "s", "--"),
        ("D3b_PartnerBlind16_8p8", "D3b Partner-Blind 16 (8+8)", C_RED_DARK, "o", "-"),
        ("P2u_UnorderedPair16_8p8", "P2u Unordered Pair 16 (8+8)", C_GOLD, "D", "-."),
        ("P2o_OrderedPartner16_8p8", "P2o Ordered Partner 16 (8+8)", C_BLUE_MID, "^", "-"),
        ("Q2o_NR16_Ordered100_16p0", "Q2o NR16 All-90 OrdPair (16+0)", C_GREEN_DARK, "*", "-"),
    ]
    xc = np.arange(len(regs))
    all_c_ys = []
    for ak, lbl, col, mk, ls in arms_c:
        ys = [cls_res[rk][wz_t]["C1_Fading_BurstErasure"]["arms"][ak]["high_src_ambiguity_top1_pct"] for rk, _ in regs]
        los = [ys[i] - cls_res[regs[i][0]][wz_t]["C1_Fading_BurstErasure"]["arms"][ak]["high_src_ambiguity_ci95_lo"] for i in range(3)]
        his = [cls_res[regs[i][0]][wz_t]["C1_Fading_BurstErasure"]["arms"][ak]["high_src_ambiguity_ci95_hi"] - ys[i] for i in range(3)]
        all_c_ys.extend(ys)
        ax_c.errorbar(xc, ys, yerr=[los, his], color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=8.5 if mk == "*" else 6.8, capsize=2.8, label=lbl)

    xtick_c = []
    for rk, rlbl in regs:
        h_jk = sdiag[rk]["empirical_H_J_given_K_bits_dev_eval"]
        dp = sdiag[rk]["estimated_Delta_partner_by_wz"][wz_t]["estimated_Delta_partner_ambig_pp"]
        xtick_c.append(f"{rlbl}\nH(J|K)={h_jk:.2f}b, dP={dp:+.1f}pp")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(xtick_c, fontsize=8.4)
    ax_c.set_ylabel(f"High-Ambiguity Top-1 Acc (%) [{wz_t}, C1]")
    ax_c.set_ylim(max(0.0, min(all_c_ys) - 6.5), min(100.0, max(all_c_ys) + 7.5))
    ax_c.set_title(f"(c) EXP2 Matched-Acc (~72%) Partner Value Test ({wz_t}, C1)")
    ax_c.grid(True, linestyle=":", alpha=0.35)
    ax_c.legend(loc="best", fontsize=8.3)

    # -----------------------------------------------------------------------
    # Panel (d): R023-EXP2 Part B Fixed-Pixel 3-Reader Selective Risk Curves
    # -----------------------------------------------------------------------
    p_star = exp2["preregistered_H2_R023_gates"]["selected_partner_arm"]
    p_tag = p_star.split("_")[0]
    al_joint = float(lock2["locked_part_b_rendering_and_scoring_params"][f"REG2_HeterogLocalStrokeOcc_Intact__{p_star}"]["S_joint_alpha_disc"])

    slot_csv = ROUND_DIR / "exp2_partner_decision_value_and_fixed_pixel_aurc" / "results" / "slot_level_fixed_pixel_aurc_reg2.csv"
    with slot_csv.open("r", encoding="utf-8") as f:
        rows_s = list(csv.DictReader(f))

    err_p_g0 = np.array([float(r[f"err_{p_tag}_G0"]) for r in rows_s])
    err_p_g3 = np.array([float(r[f"err_{p_tag}_G3"]) for r in rows_s])
    err_p_g1 = np.array([float(r[f"err_{p_tag}_G1"]) for r in rows_s])
    err_d1_g1 = np.array([float(r["err_D1_G1"]) for r in rows_s])

    s_disc_p = np.array([float(r[f"sdisc_{p_tag}"]) for r in rows_s])
    s_ocr_p_g1 = np.array([float(r[f"socr_{p_tag}_G1"]) for r in rows_s])
    s_joint_p_g1 = np.exp(al_joint * np.log(np.clip(s_disc_p, 1e-12, 1.0)) + (1.0 - al_joint) * np.log(np.clip(s_ocr_p_g1, 1e-12, 1.0)))
    s_disc_d1 = np.array([float(r["sdisc_D1"]) for r in rows_s])

    curves_d = [
        (err_p_g0, s_disc_p, f"{p_tag} + G0(1.0) + S_disc", C_GRAY_DARK, "--", 1.8),
        (err_p_g3, s_disc_p, f"{p_tag} + G3(EntGate) + S_disc", C_PURPLE, "-.", 1.9),
        (err_p_g1, s_ocr_p_g1, f"{p_tag} + G1(1.60) + S_ocr [Fixed Pix]", C_RED_DARK, "-", 2.1),
        (err_p_g1, s_disc_p, f"{p_tag} + G1(1.60) + S_disc [Fixed Pix]", C_BLUE_DARK, "-", 2.3),
        (err_p_g1, s_joint_p_g1, f"{p_tag} + G1(1.60) + S_joint [Fixed Pix]", C_GREEN_DARK, "-", 2.2),
        (err_d1_g1, s_disc_d1, "D1 + G1(1.60) + S_disc", C_GOLD, ":", 2.0),
    ]
    all_d_r = []
    for ev_v, sc_v, lbl_base, col, ls, lw in curves_d:
        covs, r_curve, aurc_v, eaurc_v = compute_rc_curve_61(ev_v, sc_v)
        all_d_r.extend(r_curve.tolist())
        ax_d.plot(100.0 * covs, r_curve, color=col, linestyle=ls, linewidth=lw, label=f"{lbl_base} (AURC={aurc_v:.1f}%, eAURC={eaurc_v:.1f}%)")

    ax_d.set_xlabel("Accepted Pixel Coverage c (%) [Ranked by Decoupled Confidence Score]")
    ax_d.set_ylabel("Blind-Eval Pixel Error Risk (%) [Lower = Safer]")
    ax_d.set_xlim(40.0, 100.0)
    ax_d.set_ylim(max(0.0, min(all_d_r) - 2.5), min(100.0, max(all_d_r) + 4.5))
    ax_d.set_title("(d) EXP2 Fixed-Pixel 3-Reader Selective Risk (REG2, WZ2_Ortho, C1)")
    ax_d.grid(True, linestyle=":", alpha=0.35)
    ax_d.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout(pad=1.6)
    png_p = FIG_DIR / "fig_r023_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r023_diagnostic.pdf"
    fig.savefig(png_p, dpi=300, facecolor="white")
    fig.savefig(pdf_p, facecolor="white")
    plt.close(fig)
    print(f"[R023 FIGURE SAVED] {png_p} ({png_p.stat().st_size} B) & {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
