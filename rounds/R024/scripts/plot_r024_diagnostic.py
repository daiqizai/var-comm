#!/usr/bin/env python3
r"""Publication-grade 4-panel diagnostic figure for Round R024 (`plot_r024_diagnostic.py`).

Follows `scientific-figure-making` (`figures4papers`) house conventions and uses the frozen
`Matplotlib 3.10.9` runtime (`frozen_visual_py310/bin/python`) for byte-reproducible vector PDF + 300 DPI PNG:
  - Panel (a): R024-EXP1 Whole-Plate Sharpening 2x2 Shapley & 3x3 + A-P / A-N Assassins (`B=24 C3 · C1`)
  - Panel (b): R024-EXP1 Whole-Plate 3-Reader Expected-Tie-Block Selective Risk Curves (`DS-057`)
  - Panel (c): R024-EXP2 `DS-058` `ICDAR2019-SROIE` Prior Tempering & Causal Suffix Transplant (`FullyScrubbed` & `Native`)
  - Panel (d): R024-EXP2 `DS-058` `ICDAR2019-SROIE` Fixed-Pixel 3-Reader Expected-Tie-Block Selective Risk & Cross-Domain Ladder
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROUND_DIR / "figures"
if str(ROUND_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROUND_DIR / "scripts"))

from verify_r024_theory_and_tieblock_aurc import expected_tieblock_rc_and_aurc  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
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


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((ROUND_DIR / "exp1_posterior_sharpening_and_plate_aurc" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    lock1 = json.loads((ROUND_DIR / "exp1_posterior_sharpening_and_plate_aurc" / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_sroie_prior_conflict_and_transfer" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    lock2 = json.loads((ROUND_DIR / "exp2_sroie_prior_conflict_and_transfer" / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.0))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -----------------------------------------------------------------------
    # Panel (a): R024-EXP1 2x2 Shapley, 3x3 Matrix & Assassins on B=24 C3 C1
    # -----------------------------------------------------------------------
    c1_k = "B24_C3_16p8__C1_Fading_BurstErasure"
    moda_c1 = exp1["module_a_dual_2x2_and_mechanisms"][c1_k]
    modb_c1 = exp1["module_b_3x3_train_test_and_assassins"][c1_k]["arms"]
    fac_j_cells = moda_c1["Factorial_J_JointMBR"]["cells"]
    fac_m_cells = moda_c1["Factorial_M_MarginalMode"]["cells"]
    eff_j = moda_c1["Factorial_J_JointMBR"]["effects_blind_em_pp"]

    bars_a = [
        ("Soft\n(J00)", fac_j_cells["00_SoftLen_SoftDig"], C_GRAY_DARK),
        ("OccFix\nSoft", moda_c1["A_OccFix_Soft"], C_GRAY_LIGHT),
        ("HardLen\n(J10)", fac_j_cells["10_HardLen_SoftDig"], "#6FA8DC"),
        ("HardDig\n(J01)", fac_j_cells["01_SoftLen_HardDig"], C_BLUE_MID),
        ("MargMode\n(A-M)", fac_m_cells["11_HardLen_HardDig"], C_PURPLE),
        ("JointMBR\n(A-J)", fac_j_cells["11_HardLen_HardDig"], C_BLUE_DARK),
        ("NoGlyph\n(A-N)", modb_c1["A_N_NoGlyph__Inf_HardMBR"], C_GOLD),
        ("0-Conv\n(A-P)", modb_c1["A_P_DirectTemplateTypesetter"], "#D9822B"),
        ("T_Hard\n+Hard", modb_c1["T_HardMBR__Inf_HardMBR"], C_GREEN_DARK),
        ("T_Adapt\n+Adapt", modb_c1["T_AdaptTemp__Inf_AdaptTemp"], C_GREEN_LIGHT),
    ]
    xa = np.arange(len(bars_a))
    wa = 0.27
    dec_em_c1 = float(modb_c1["T_Soft__Inf_Soft"]["decoded_msg_em_pct"])

    wc_a = [float(d["W_c_plate_pct"]) for _, d, _ in bars_a]
    em_a = [float(d["blind_pixel_em_pct"]) for _, d, _ in bars_a]
    em_lo_a = [em_a[i] - float(bars_a[i][1]["blind_pixel_em_ci95_lo"]) for i in range(len(bars_a))]
    em_hi_a = [float(bars_a[i][1]["blind_pixel_em_ci95_hi"]) - em_a[i] for i in range(len(bars_a))]
    hc_a = [float(d["H_copy_unconditional_pct"]) for _, d, _ in bars_a]
    cols_a = [c for _, _, c in bars_a]

    ax_a.bar(xa - wa, wc_a, width=wa, color=cols_a, edgecolor="black", linewidth=0.95, label="W_c = P(R=D | D=T)")
    ax_a.bar(xa, em_a, width=wa, color=cols_a, edgecolor="black", linewidth=0.95, hatch="//", alpha=0.90, yerr=[em_lo_a, em_hi_a], capsize=2.0, label="Blind Pixel EM P(R=T)")
    ax_a.bar(xa + wa, hc_a, width=wa, color=C_RED_LIGHT, edgecolor="black", linewidth=0.9, hatch="..", alpha=0.88, label="H_copy = P(R=D, D!=T)")
    ax_a.axhline(dec_em_c1, color=C_RED_DARK, linestyle="--", linewidth=1.4, label=f"Decoded Msg EM = {dec_em_c1:.1f}%")

    phi_l = float(eff_j["phi_L_shapley"]["delta"])
    phi_g = float(eff_j["phi_G_shapley"]["delta"])
    ax_a.text(
        0.02, 0.77,
        f"Shapley (J): phi_L={phi_l:+.2f} pp, phi_G={phi_g:+.2f} pp\n"
        f"A-J - A-M = {float(moda_c1['A_J_minus_A_M_blind_em_pp']['delta']):+.2f} pp",
        transform=ax_a.transAxes, fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for lbl, _, _ in bars_a], fontsize=8.2)
    ax_a.set_ylabel("Whole-Plate Rate (%) [DS-057, B=24 C3 C1]")
    ax_a.set_ylim(0.0, max(max(wc_a) + 14.0, 92.0))
    ax_a.set_title("(a) EXP1 Whole-Plate Sharpening 2x2 Shapley & Assassins (B=24 C3, C1)")
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_a.legend(loc="upper left", fontsize=8.1, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (b): R024-EXP1 Whole-Plate Expected-Tie-Block Selective Risk Curves
    # -----------------------------------------------------------------------
    prim_arm = exp1["module_c_expected_tieblock_selective_risk"]["primary_hard_arm"]
    short_prim = "tH_iH" if prim_arm == "T_HardMBR__Inf_HardMBR" else "tS_iH"
    al_j1 = float(lock1["locked_S_plate_joint_alpha_disc"][prim_arm])

    p_csv = ROUND_DIR / "exp1_posterior_sharpening_and_plate_aurc" / "results" / "plate_level_part_c_selective_risk.csv"
    with p_csv.open("r", encoding="utf-8") as f:
        rows_p1 = list(csv.DictReader(f))

    err_soft = np.array([float(r["err_tS_iS"]) for r in rows_p1])
    s_ocr_soft = np.array([float(r["socr_tS_iS"]) for r in rows_p1])
    err_adap = np.array([float(r["err_tA_iA"]) for r in rows_p1])
    s_ocr_adap = np.array([float(r["socr_tA_iA"]) for r in rows_p1])

    err_prim = np.array([float(r[f"err_{short_prim}"]) for r in rows_p1])
    s_disc1 = np.array([float(r["s_plate_disc"]) for r in rows_p1])
    s_ocr_prim = np.array([float(r[f"socr_{short_prim}"]) for r in rows_p1])
    p_ocr_d_prim = np.array([float(r[f"pocrD_{short_prim}"]) for r in rows_p1])
    s_copy1 = s_disc1 * p_ocr_d_prim
    s_joint1 = np.exp(al_j1 * np.log(np.clip(s_disc1, 1e-12, 1.0)) + (1.0 - al_j1) * np.log(np.clip(s_ocr_prim, 1e-12, 1.0)))

    curves_b = [
        (err_soft, s_ocr_soft, "T_Soft + S_plate_ocr", C_GRAY_DARK, "--", 1.7),
        (err_prim, s_ocr_prim, f"{prim_arm.split('__')[0]} + S_plate_ocr [Fixed Pix]", C_RED_DARK, "-", 2.1),
        (err_adap, s_ocr_adap, "T_AdaptTemp + S_plate_ocr", C_PURPLE, "-.", 1.9),
        (err_prim, s_disc1, f"{prim_arm.split('__')[0]} + S_plate_disc [Fixed Pix]", C_BLUE_MID, ":", 2.1, "o"),
        (err_prim, s_copy1, f"{prim_arm.split('__')[0]} + S_copy (Param-Free)", C_GOLD, "--", 2.1, None),
        (err_prim, s_joint1, f"{prim_arm.split('__')[0]} + S_plate_joint [alpha*={al_j1:.2f}]", C_GREEN_DARK, "-", 2.1, None),
    ]
    all_b_r = []
    for item_b in curves_b:
        ev_v, sc_v, lbl_b, col, ls, lw = item_b[:6]
        mk_b = item_b[6] if len(item_b) > 6 else None
        covs, r_grid, aurc_v, _, eaurc_v = expected_tieblock_rc_and_aurc(ev_v, sc_v)
        all_b_r.extend(r_grid.tolist())
        ax_b.plot(
            100.0 * covs, r_grid, color=col, linestyle=ls, linewidth=lw,
            marker=mk_b, markevery=6 if mk_b else None, markersize=4.4,
            label=f"{lbl_b} (AURC={aurc_v:.1f}%, eAURC={eaurc_v:.1f}%)",
        )

    ax_b.set_xlabel("Accepted Plate Coverage c (%) [Expected Uniform-Tie-Block Ranking]")
    ax_b.set_ylabel("Whole-Plate Blind Error Risk (%) [Lower = Safer]")
    ax_b.set_xlim(40.0, 100.0)
    ax_b.set_ylim(max(0.0, min(all_b_r) - 3.0), min(100.0, max(all_b_r) + 5.0))
    ax_b.set_title("(b) EXP1 Whole-Plate 3-Reader Expected-Tie-Block Risk (DS-057, C1)")
    ax_b.grid(True, linestyle=":", alpha=0.35)
    ax_b.legend(loc="lower right", fontsize=7.9)

    # -----------------------------------------------------------------------
    # Panel (c): R024-EXP2 DS-058 SROIE Prior Conflict, Tempering & Transplant
    # -----------------------------------------------------------------------
    scr_c1 = exp2["scrubbed_operating_points"]["B24_C3_16p8__C1_Primary"]["decoders"]
    nat_c1 = exp2["native_b24_c3_c1_primary"]["decoders"]
    b_star_scr = float(lock2["locked_scrubbed_operating_points"]["B24_C3_16p8__C1_Primary"]["locked_beta_star"])

    dec_order = [
        ("P0_UniformWithinLen_Beta0", "P0: Unif\n(beta=0)"),
        ("P1_PosIndependent_Beta1", "P1: Pos\nIndep"),
        ("P2_Suffix2Only_Beta1", "P2: Suffix2\nOnly"),
        ("P3_FullReceiptGrammar_Beta1", "P3: Full\n(beta=1)"),
        ("P4_TemperedGrammar_BetaCal", f"P4: Temper\n(beta*={b_star_scr:.2g})"),
        ("P5_TransplantedSuffix_Beta1", "P5: Suffix\nTransplant"),
    ]
    xc = np.arange(len(dec_order))
    wc_bar = 0.21

    ov_em = [float(scr_c1[k]["overall_em_pooled_pct"]["est"]) for k, _ in dec_order]
    rnd_em = [float(scr_c1[k]["round_R2_em_pct"]) for k, _ in dec_order]
    nonrnd_em = [float(scr_c1[k]["nonround_elig_em_pct"]) for k, _ in dec_order]
    kr_ov = [float(scr_c1[k]["K_round_override_elig_pct"]) for k, _ in dec_order]
    kp_ov = [float(scr_c1[k]["K_placebo_override_elig_pct"]) for k, _ in dec_order]

    ax_c.bar(xc - 1.5 * wc_bar, ov_em, width=wc_bar, color=C_BLUE_DARK, edgecolor="black", linewidth=0.9, label="Overall EM (%)")
    ax_c.bar(xc - 0.5 * wc_bar, rnd_em, width=wc_bar, color=C_GREEN_DARK, edgecolor="black", linewidth=0.9, label="Round R2 (.00/.50) EM (%)")
    ax_c.bar(xc + 0.5 * wc_bar, nonrnd_em, width=wc_bar, color=C_BLUE_MID, edgecolor="black", linewidth=0.9, hatch="//", label="Non-Round Eligible EM (%)")
    ax_c.bar(xc + 1.5 * wc_bar, kr_ov, width=wc_bar, color=C_RED_DARK, edgecolor="black", linewidth=0.9, label="K_round Override (%)")
    ax_c.plot(xc + 1.5 * wc_bar, kp_ov, color=C_GOLD, marker="D", markersize=6.8, linewidth=1.8, linestyle="--", label="K_placebo (.37/.87) Override (%)")

    mig_scr = float(exp2["primary_c1_paired_contrasts"]["FullyScrubbed"]["directional_transplant_migration_elig_pooled"]["est"])
    mig_nat = float(exp2["primary_c1_paired_contrasts"]["Native"]["directional_transplant_migration_elig_pooled"]["est"])
    ret_pct = float(exp2["gate_B2_format_shortcut_audit"]["transplant_migration_formatting_retention_pct"])
    nonr_p4_minus_p3 = float(exp2["primary_c1_paired_contrasts"]["FullyScrubbed"]["nonround_P4_Tempered_minus_P3_pooled"]["est"])
    unseen_p3 = float(scr_c1["P3_FullReceiptGrammar_Beta1"]["unseen_price_em_pct"])
    unseen_p4 = float(scr_c1["P4_TemperedGrammar_BetaCal"]["unseen_price_em_pct"])
    ax_c.text(
        0.02, 0.81,
        f"Transplant Migration (Scrubbed / Native): {mig_scr:+.2f} / {mig_nat:+.2f} pp ({ret_pct:.0f}%)\n"
        f"P4 (beta*={b_star_scr:.2g}) vs P3 (beta=1): Non-Round {nonr_p4_minus_p3:+.2f} pp, Unseen {unseen_p3:.1f}%->{unseen_p4:.1f}%",
        transform=ax_c.transAxes, fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFDF7", "edgecolor": "#CCCCCC"},
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in dec_order], fontsize=8.4)
    ax_c.set_ylabel("Receipt Amount Rate (%) [DS-058 Scrubbed, B=24 C3 C1]")
    ax_c.set_ylim(0.0, max(max(rnd_em) + 24.0, 75.0))
    ax_c.set_title("(c) EXP2 SROIE Economic Prior Conflict, Tempering & Suffix Transplant")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_c.legend(loc="upper right", fontsize=7.9, ncol=2)

    # -----------------------------------------------------------------------
    # Panel (d): R024-EXP2 DS-058 SROIE Fixed-Pixel 3-Reader Selective Risk
    # -----------------------------------------------------------------------
    s_csv = ROUND_DIR / "exp2_sroie_prior_conflict_and_transfer" / "results" / "sroie_dev_eval_item_level_ledger.csv"
    with s_csv.open("r", encoding="utf-8") as f:
        rows_s2 = list(csv.DictReader(f))

    err2 = np.array([float(r["err_GlyphHard_P4"]) for r in rows_s2])
    sd2 = np.array([float(r["s_plate_disc"]) for r in rows_s2])
    so2 = np.array([float(r["s_plate_ocr"]) for r in rows_s2])
    sc2 = np.array([float(r["s_copy_paramfree"]) for r in rows_s2])
    sj2 = np.array([float(r["s_plate_joint"]) for r in rows_s2])
    sr2 = np.full(len(err2), 0.5, dtype=np.float64)

    al_j2 = float(lock2["locked_S_plate_joint_alpha_disc"])
    curves_d = [
        (err2, sr2, "S_random (Tie-Block Baseline)", C_GRAY_LIGHT, "--", 1.6),
        (err2, so2, "S_plate_ocr (Uncoupled Receipt OCR)", C_RED_DARK, "-", 2.1),
        (err2, sd2, "S_plate_disc (Comm Whole-String Post.)", C_BLUE_MID, ":", 2.1, "o"),
        (err2, sc2, "S_copy (Param-Free P_rx * P_OCR(D))", C_GOLD, "--", 2.1, None),
        (err2, sj2, f"S_plate_joint (Calibrated alpha*={al_j2:.2f})", C_GREEN_DARK, "-", 2.1, None),
    ]
    all_d_r = []
    for item_d in curves_d:
        ev_v, sc_v, lbl_d, col, ls, lw = item_d[:6]
        mk_d = item_d[6] if len(item_d) > 6 else None
        covs, r_grid, aurc_v, _, eaurc_v = expected_tieblock_rc_and_aurc(ev_v, sc_v)
        all_d_r.extend(r_grid.tolist())
        ax_d.plot(
            100.0 * covs, r_grid, color=col, linestyle=ls, linewidth=lw,
            marker=mk_d, markevery=6 if mk_d else None, markersize=4.4,
            label=f"{lbl_d} (AURC={aurc_v:.1f}%, eAURC={eaurc_v:.1f}%)",
        )

    w0_em = float(exp2["scrubbed_operating_points"]["B24_W0_0p24__C1_Primary"]["decoders"]["P4_TemperedGrammar_BetaCal"]["overall_em_pooled_pct"]["est"])
    w4b_em = float(exp2["scrubbed_operating_points"]["B24_W4b_8p16__C1_Primary"]["decoders"]["P4_TemperedGrammar_BetaCal"]["overall_em_pooled_pct"]["est"])
    c3_em = float(exp2["scrubbed_operating_points"]["B24_C3_16p8__C1_Primary"]["decoders"]["P4_TemperedGrammar_BetaCal"]["overall_em_pooled_pct"]["est"])
    ng_em = float(exp2["rendering_and_3reader_selective_risk_b24_c3_c1"]["rendering_arms"]["NoGlyph_Hard_P4"]["blind_pixel_em_pooled"]["est"])
    gh_em = float(exp2["rendering_and_3reader_selective_risk_b24_c3_c1"]["rendering_arms"]["Glyph_Hard_P4"]["blind_pixel_em_pooled"]["est"])
    ap_em = float(exp2["rendering_and_3reader_selective_risk_b24_c3_c1"]["rendering_arms"]["DirectTypesetter_AP_P4"]["blind_pixel_em_pooled"]["est"])

    ax_d.text(
        0.02, 0.78,
        f"Codebook EM (B=24 C1): W0={w0_em:.1f}% -> W4b={w4b_em:.1f}% -> C3={c3_em:.1f}%\n"
        f"Blind Pixel EM: A-P={ap_em:.1f}%, NoGlyph={ng_em:.1f}%, GlyphHard={gh_em:.1f}%",
        transform=ax_d.transAxes, fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F9FC", "edgecolor": "#CCCCCC"},
    )
    ax_d.set_xlabel("Accepted Receipt Amount Coverage c (%) [Expected Uniform-Tie-Block Ranking]")
    ax_d.set_ylabel("Blind-Judge Pixel Error Risk (%) [Lower = Safer]")
    ax_d.set_xlim(40.0, 100.0)
    ax_d.set_ylim(max(0.0, min(all_d_r) - 3.0), min(100.0, max(all_d_r) + 6.0))
    ax_d.set_title("(d) EXP2 SROIE Fixed-Pixel 3-Reader Selective Risk (Glyph_Hard_P4, C1)")
    ax_d.grid(True, linestyle=":", alpha=0.35)
    ax_d.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(pad=1.6)
    png_p = FIG_DIR / "fig_r024_diagnostic.png"
    pdf_p = FIG_DIR / "fig_r024_diagnostic.pdf"
    fig.savefig(png_p, dpi=300, facecolor="white")
    fig.savefig(pdf_p, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[R024 FIGURE SAVED] {png_p} ({png_p.stat().st_size} B) & {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
