#!/usr/bin/env python3
"""Generate rounds/R28/summary/fig_R28_most_explanatory.{png,pdf}.

Two-panel publication-grade summary of Round 28 (Cycle 7 · R4):
  Panel A: R28-C1 (ALOI-VIEW Phase-B) S1 Forensic Timeline & Resource-Breach Breakdown
  Panel B: Cycle 7 (R25-R28) Cross-Track Audit Scorecard & Cumulative GPU Budget
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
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
    fig = plt.figure(figsize=(15.4, 5.9), dpi=300)
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.12, 1.05],
        wspace=0.46,
        left=0.16,
        right=0.975,
        top=0.84,
        bottom=0.13,
    )

    # ------------------------------------------------------------------
    # Panel A: R28-C1 Forensic Stage-S1 Monotonic Wall Timeline
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor(PALETTE["light_bg"])

    segments = [
        ("1. Supervisor init", 0.000, 0.144, PALETTE["slate"], "0.14 s", "right"),
        ("2. Startup, imports &\n    CUDA init (uninstrumented)", 0.144, 67.042, PALETTE["crimson"], "66.90 s (>60 s cap!)", "right"),
        ("3. Firewall selftest, ckpt &\n    100-img CALIB SHA-256", 67.042, 70.592, PALETTE["teal"], "3.55 s", "right"),
        ("4. DINOv2 GPU load &\n    equiv check (0.9881<0.995)", 70.592, 85.079, PALETTE["amber"], "14.49 s (ValueError)", "right"),
        ("5. Supervisor teardown\n    (external wall)", 85.079, 99.042, PALETTE["indigo"], "13.96 s", "right"),
    ]

    y_pos = np.arange(len(segments))[::-1]
    for y, (label, start, end, color, note, side) in zip(y_pos, segments):
        dur = max(end - start, 0.6)  # tiny visual sliver for 0.14 s
        axA.barh(y, dur, left=start, height=0.54, color=color, edgecolor="#0F172A", linewidth=0.7, alpha=0.92, zorder=3)
        axA.text(
            end + 2.0, y, note,
            va="center", ha="left", fontsize=8.2, color="#0F172A",
            fontweight="bold" if "cap" in note else "normal",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=PALETTE["light_bg"], edgecolor="none", alpha=0.88),
            zorder=5,
        )

    # Vertical reference lines with clean non-overlapping top callouts
    axA.axvline(60.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.6, zorder=4)
    axA.text(
        60.0, 4.55, "S1 Cap\n60.0 s",
        color=PALETTE["crimson"], fontsize=8.1, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=0.8),
        zorder=6,
    )

    axA.axvline(85.079, color="#B45309", linestyle=":", linewidth=1.3, zorder=2)
    axA.text(
        85.079, 4.55, "In-proc\n85.08 s",
        color="#92400E", fontsize=7.9, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.7),
        zorder=6,
    )

    axA.axvline(99.042, color=PALETTE["indigo"], linestyle=":", linewidth=1.3, zorder=2)
    axA.text(
        104.0, 4.55, "Ext. wall\n99.04 s",
        color=PALETTE["indigo"], fontsize=7.9, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EEF2FF", edgecolor=PALETTE["indigo"], lw=0.7),
        zorder=6,
    )

    axA.set_yticks(y_pos)
    axA.set_yticklabels([s[0] for s in segments], fontsize=8.4)
    axA.set_xlim(0, 129)
    axA.set_ylim(-0.65, 5.25)
    axA.set_xlabel("Cumulative Monotonic Wall Time from Supervisor Start (seconds)")
    axA.set_title("A. R28-C1 (ALOI-VIEW Phase-B) Forensic S1 Kill-Stop Timeline", pad=10, loc="left")
    axA.grid(axis="x", color=PALETTE["grid"], linestyle="-", linewidth=0.7, zorder=0)
    axA.set_axisbelow(True)

    # Custody / Audit summary box cleanly placed in wide empty lower-left quadrant (x=2..57, y=-0.45..1.95)
    custody_text = (
        "Audited Custody & Findings (Codex xhigh)\n"
        "• Verdict: INVALID_OR_KILL_STOP\n"
        "  (S1 breach +25.08 s; 0 retries)\n"
        "• ALOI-CONFIRM: 0 reads observed\n"
        "  (presumptively unpeeked; SEALED)\n"
        "• Charged: 0.0275 GPU-h\n"
        "• 7 latent P0 code/receipt bugs\n"
        "  caught pre-S2 before CONFIRM"
    )
    axA.text(
        2.5, -0.45, custody_text,
        fontsize=7.7, color="#1E293B", va="bottom", ha="left", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#94A3B8", lw=0.9, alpha=0.98),
        zorder=7,
    )

    # ------------------------------------------------------------------
    # Panel B: Cycle 7 (R25-R28) Audited Outcomes & GPU Budget Breakdown
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    axB.set_facecolor(PALETTE["light_bg"])

    tracks = [
        ("R25-P1 · VAR-d16\n(Law 25: Bifurcation vs MMSE)", 7.025, PALETTE["amber"], "7.03 min  |  KILL-S2 / Cond. Bayes"),
        ("R25+R26-C1 · DINOv2\n(Law 22/24A: COIL Stage-3A)", 7.377, PALETTE["teal"], "7.38 min  |  PHASE_A_MIXED"),
        ("R26-P1 · Team Multicast\n(Law 26: Static Proxy Wins)", 12.815, PALETTE["slate"], "12.82 min  |  KILL-S2 (Archived)"),
        ("R27-P1 · EnCodec+Whisper\n(Law 27: Interleave Wins)", 11.626, PALETTE["navy"], "11.63 min  |  KILL-S2 (Opposite)"),
        ("R28-C1 · ALOI Phase-B\n(DINOv2 External Transfer)", 1.651, PALETTE["crimson"], "1.65 min  |  KILL-S1 Breach"),
        ("R28-C2/C3 · Soft FEC /\nPerceptual Beam Search", 0.000, "#CBD5E1", "0.00 min  |  0 GPU (Defer / Kill)"),
    ]

    yb = np.arange(len(tracks))[::-1]
    mins = [t[1] for t in tracks]
    cols = [t[2] for t in tracks]
    labels = [t[3] for t in tracks]

    axB.barh(yb, mins, height=0.54, color=cols, edgecolor="#0F172A", linewidth=0.7, alpha=0.92, zorder=3)
    for y, m, lab in zip(yb, mins, labels):
        axB.text(
            m + 0.45, y, lab,
            va="center", ha="left", fontsize=8.0, color="#0F172A",
            fontweight="bold" if ("PHASE_A" in lab or "KILL-S1" in lab) else "normal",
            zorder=5,
        )

    axB.set_yticks(yb)
    axB.set_yticklabels([t[0] for t in tracks], fontsize=8.3)
    axB.set_xlim(0, 27.5)
    axB.set_ylim(-0.65, 5.85)
    axB.set_xlabel("Actual Audited A800 GPU Compute Charged in Cycle 7 (GPU-minutes)")
    axB.set_title("B. Cycle 7 (R25–R28) Audited Dispositions & GPU Spend", pad=10, loc="left")
    axB.grid(axis="x", color=PALETTE["grid"], linestyle="-", linewidth=0.7, zorder=0)
    axB.set_axisbelow(True)

    # Budget rollup banner cleanly placed in empty lower-right corner (x=13.6..27.0, y=-0.45..1.65)
    # Note: R28-C1 bar ends at x=1.65 + label ends around x=13.5, and R28-C2/C3 label ends around x=13.5 -> x=15.0..27.0 is 100% clear!
    budget_text = (
        "28-Round Cumulative Budget\n"
        "• Cycle 7 (R25–R28): 40.49 GPU-min\n"
        "• Total R1–R28: 90.04 / 360 min\n"
        "  (1.5007 / 6.00 A800 GPU-h · 75.0% left)\n"
        "• Locked Holdouts: 0 / 18 opened"
    )
    axB.text(
        27.0, -0.45, budget_text,
        fontsize=7.6, color="#1E293B", va="bottom", ha="right", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=PALETTE["teal"], lw=0.95, alpha=0.98),
        zorder=7,
    )

    fig.suptitle(
        "Round 28 Forensic Audit & Cycle 7 (R25–R28) Survivor-Challenge Synthesis",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=0.955,
    )

    for ext in ("png", "pdf"):
        out_path = os.path.join(out_dir, f"fig_R28_most_explanatory.{ext}")
        fig.savefig(out_path, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("Saved fig_R28_most_explanatory.{png,pdf}")


if __name__ == "__main__":
    main()
