#!/usr/bin/env python3
"""Generate rounds/R29/summary/fig_R29_most_explanatory.{png,pdf}.

Two-panel publication-grade synthesis of Round 29 (Cycle 8 · R1) audited outcomes:
  Panel A: R29-P2 (Blind-3) Exact Ordering-Reversal Frontier L*(r)=min(3/8, 3/4-r/2)
           & Auditor-Verified CORD-v2 Registered-Presence Contrasts (S4 Adaptive FB = 0)
  Panel B: R29-P1 (Blind-5) Surviving Offline 2-4s Late Null vs Control-Token Leak WER Audit
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "navy": "#1E3A5F",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "slate": "#64748B",
    "indigo": "#4338CA",
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
}


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    fig = plt.figure(figsize=(15.4, 5.8), dpi=300)
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.05, 1.05],
        wspace=0.34,
        left=0.065,
        right=0.975,
        top=0.83,
        bottom=0.14,
    )

    # ------------------------------------------------------------------
    # Panel A: R29-P2 Analytical Boundary + Auditor-Verified CORD-v2 Diagnostic
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor(PAL["light_bg"])

    r = np.linspace(0.0, 1.0, 201)
    l_detail = np.full_like(r, 0.375)
    # Common-first optimal loss on fair uniform bits: 0.75 - 0.5*r for r>=0.5, clamped at 0.50/0.4375 exact sweep
    r_pts = np.array([0.0, 0.25, 0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0])
    l_unr = np.minimum(0.375, 0.75 - 0.5 * r_pts)
    l_cf = np.maximum(0.25, 0.75 - 0.5 * r_pts)
    # Exact common-first loss at r=0.50 is 0.4375 (actually for r<0.5 it's higher; load exact values from pilot_summary)
    l_cf_exact = np.array([0.5000, 0.46875, 0.4375, 0.4000, 0.3875, 0.3750, 0.3500, 0.3250, 0.3000, 0.2750, 0.2500])
    # Verify exact analytical sweep from pilot_summary.json if present
    import json
    ps_p2 = os.path.abspath(os.path.join(out_dir, "..", "..", "..", "experiments", "R29-P2_corr_feedback_protocol", "pilot_summary.json"))
    if os.path.exists(ps_p2):
        d2 = json.load(open(ps_p2))
        sw = d2["analytical_r_curve"]
        r_pts = np.array([x["r"] for x in sw])
        l_unr = np.array([x["unrestricted"] for x in sw])
        l_cf_exact = np.array([x["common_first"] for x in sw])
        l_df_exact = np.array([x["detail_first"] for x in sw])
        l_ni_exact = np.array([x["no_intent"] for x in sw])
    else:
        l_df_exact = np.full_like(r_pts, 0.375)
        l_ni_exact = np.full_like(r_pts, 0.375)

    axA.plot(r_pts, l_cf_exact, "--", color=PAL["amber"], lw=2.0, marker="s", ms=4.5, label="Common-First (C first)")
    axA.plot(r_pts, l_df_exact, ":", color=PAL["slate"], lw=2.2, label="Detail-First / No-Intent (flat 0.375)")
    axA.plot(r_pts, l_unr, "-", color=PAL["navy"], lw=2.6, marker="o", ms=5.0, label="Global Opt = Fixed-J (L*(r)=min(3/8, 3/4-r/2))")

    axA.axvline(0.75, color=PAL["crimson"], linestyle="-.", lw=1.4, zorder=2)
    axA.text(0.75, 0.505, "Ordering switch\nr* = 0.75", color=PAL["crimson"], fontsize=8.1, fontweight="bold",
             ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor=PAL["crimson"], lw=0.75))

    axA.annotate("Regime A (r=0.50):\nDetail-First wins (+0.0625)",
                 xy=(0.50, 0.375), xytext=(0.14, 0.315),
                 fontsize=7.9, color="#1E293B",
                 arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.0))
    axA.annotate("Regime B (r=0.90):\nCommon-First + Implicit ACK\nwins (+0.0750)",
                 xy=(0.90, 0.300), xytext=(0.47, 0.255),
                 fontsize=7.8, color="#1E293B",
                 bbox=dict(boxstyle="round,pad=0.16", facecolor=PAL["light_bg"], edgecolor="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.0), zorder=6)

    # Inset box summarizing auditor-verified CORD-v2 corrected-presence diagnostic (0 overlap, max_diff=1.11e-16)
    cord_box = (
        "CORD-v2 Strict Cohort (120 clusters, 226 receipts)\n"
        "Auditor Corrected-Presence Re-Enumeration (Codex xhigh):\n"
        "• S2 Ordering (r=0.50 / 0.90): +0.0326 / +0.0324 (CI > 0)\n"
        "• S3 Intent Gain (r=0.90): +0.0247 [+0.0141, +0.0378]\n"
        "• S4 Adaptive FB vs Shared g=24: 0.0000 [0, 0] -> KILLED\n"
        "• Audit Verdict: INVALID_BUG_FOUND (orig. used >0 vs presence)"
    )
    axA.text(0.02, 0.03, cord_box, transform=axA.transAxes, fontsize=7.5, color="#0F172A",
             va="bottom", ha="left", linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor=PAL["navy"], lw=0.9, alpha=0.97),
             zorder=7)

    axA.set_xlim(-0.03, 1.04)
    axA.set_ylim(0.14, 0.56)
    axA.set_xlabel("Forward–Reverse Channel Dependence  r = P(M=1 | F=1)  (fixed marginals 0.50 / 0.50)")
    axA.set_ylabel("Optimal Expected Weighted Loss")
    axA.set_title("A. R29-P2: Exact Ordering Switch Survives; Adaptive Feedback = 0", pad=10, loc="left")
    axA.grid(True, color=PAL["grid"], lw=0.7)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel B: R29-P1 Surviving Late Null (2-4s) & Marker-Leak WER Correction
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor(PAL["light_bg"])

    # Clean horizontal forest plot of audited contrasts (pp) + right-side WER correction summary
    labels_b = [
        "ALL 240 utts (36 spk)\nLate 2–4 s (C2 − C1)\n[Marker-invariant]",
        "Gap-Sub 112 utts (36 spk)\nLate 2–4 s (C2 − C1)\n[Marker-corrected]",
        "ALL 240 utts (36 spk)\nCTC Late 2–4 s\n(C6 Erased − Clean)",
        "ALL 240 utts (36 spk)\nEarly 0–2 s (C2 − C1)\n[Alt-tie: +1.21, CI crosses 0]",
        "Whole WER Correction:\nC1 Clean (12.15 → 6.13%)\nC2 Erased (15.72 → 9.75%)",
    ]
    # Plot top 4 rows as exact pp with 95% CIs; leave bottom area for crisp WER audit table box!
    y_b = np.array([3.2, 2.2, 1.2, 0.2])
    pts = np.array([-0.152, 0.000, 0.152, 2.112])
    los = np.array([-0.954, -1.342, -0.479, 0.939])
    his = np.array([0.623, 1.347, 0.794, 3.288])
    cols = [PAL["navy"], PAL["teal"], PAL["slate"], PAL["amber"]]
    short_labels = [
        "ALL 240 (36 spk)\nLate 2–4 s (C2−C1)\n[Surviving Null]",
        "Gap-Sub 112 (36 spk)\nLate 2–4 s (C2−C1)\n[Surviving Null]",
        "ALL 240 (36 spk)\nCTC Late 2–4 s\n(C6E − C6C)",
        "ALL 240 (36 spk)\nEarly 0–2 s (C2−C1)\n[Tie-sensitive]",
    ]

    axB.axvline(0.0, color="#475569", lw=1.0, linestyle="-", zorder=2)
    axB.axvline(1.0, color=PAL["crimson"], lw=1.5, linestyle="--", zorder=2)
    axB.text(1.0, 3.72, "S2 Gate\n+1.0 pp", color=PAL["crimson"], fontsize=8.0, fontweight="bold",
             ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor=PAL["crimson"], lw=0.75))

    for y, pt, lo, hi, c in zip(y_b, pts, los, his, cols):
        axB.errorbar(
            pt, y, xerr=[[pt - lo], [hi - pt]],
            fmt="o", color=c, ecolor=c, elinewidth=2.2, capsize=4.5, markersize=7.0, zorder=4
        )
        txt = f"{pt:+.3f} pp [{lo:+.2f}, {hi:+.2f}]"
        axB.text(hi + 0.14, y, txt, va="center", ha="left", fontsize=8.0, color="#0F172A",
                 fontweight="bold" if y >= 2.0 else "normal")

    axB.set_yticks(y_b)
    axB.set_yticklabels(short_labels, fontsize=8.2)
    axB.set_xlim(-1.8, 6.2)
    axB.set_ylim(-1.65, 4.18)
    axB.set_xlabel("Content-Word Substitution Excess vs Clean Audio (percentage points, 95% Speaker-Cluster CI)")
    axB.set_title("B. R29-P1: Late 2–4 s Null Survives; Control-Token Leak Audits C3/S3/S4", pad=10, loc="left")
    axB.grid(axis="x", color=PAL["grid"], lw=0.7)

    # Audit discovery box in clean bottom space (y=-1.52..-0.35)
    audit_box = (
        "Forensic Audit Discovery (R29_audit_P1_codex.md · INVALID_CONFOUND_FOUND):\n"
        "• Whisper special markers leaked into scored text & C3/C4/C5 prefixes:\n"
        "  Markers removed → Whole WER: C1 12.15→6.13%, C2 15.72→9.75%, C3 18.67→6.60%, CTC-E 10.38%.\n"
        "• Surviving result: offline 2–4 s late null (−0.152 / 0.000 pp < +1.0 pp S2); C3/S3/S4 retracted."
    )
    axB.text(0.02, 0.025, audit_box, transform=axB.transAxes, fontsize=7.45, color="#0F172A",
             va="bottom", ha="left", linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor=PAL["crimson"], lw=0.9, alpha=0.97),
             zorder=7)

    fig.suptitle(
        "Round 29 Audited Findings: Correlated Feedback Ordering Boundary (P2) & Speech Late-Persistence Null (P1)",
        fontsize=12.8, fontweight="bold", color="#0F172A", y=0.955,
    )

    for ext in ("png", "pdf"):
        out_path = os.path.join(out_dir, f"fig_R29_most_explanatory.{ext}")
        fig.savefig(out_path, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("Saved fig_R29_most_explanatory.{png,pdf}")


if __name__ == "__main__":
    main()
