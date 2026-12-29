#!/usr/bin/env python3
"""
Generate post-audit honest 4-panel Round 47 explanatory figure (`fig_R47_most_explanatory.{png,pdf}`).
Reflects the exact binding R47-QUAL-AUDIT (xhigh) NO-GO verdict: 3 PASS, 13 FAIL_BLOCKER,
0.0 GPU-min, ALOI-CONFIRM kept 100% sealed (0 opens, 0 confirmation attempts consumed).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_3": "#2E7D32",
    "red_1": "#F6CFCB",
    "red_strong": "#B64342",
    "amber_1": "#FDEBD0",
    "highlight": "#D48806",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#7A3E7A",
}

WT = Path("<WORKTREE>")
OUT_DIR = WT / "rounds/R47/summary"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.4))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.89, bottom=0.06, wspace=0.38, hspace=0.33)
    fig.suptitle(
        "Round 47 (R47-QUAL + R47-QUAL-AUDIT xhigh): Pre-Unseal Audit Verdict = NO-GO (ALOI-CONFIRM KEPT 100% SEALED)\n"
        "0.0 GPU-min  |  11/11 Package Digests & Core Math PASS  |  16 Live-Reproduced P0 Blockers Caught Before Irreversible Launch",
        fontsize=12.6, fontweight="bold", y=0.968, color="#1A1A1A",
    )

    # ------------------------------------------------------------------
    # Panel A: Binding Patch 1–16 Audit Scorecard (3 PASS vs 13 FAIL_BLOCKER)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    patches = [f"P{i:02d}" for i in range(1, 17)]
    passed_set = {1, 9, 12}
    vals = [1 if i in passed_set else -1 for i in range(1, 17)]
    cols = [PALETTE["green_3"] if i in passed_set else PALETTE["red_strong"] for i in range(1, 17)]
    y_p = np.arange(16)
    ax.barh(y_p, [1.0] * 16, height=0.68, color=cols, alpha=0.90, edgecolor="#222222", linewidth=0.6)
    ax.set_yticks(y_p)
    ax.set_yticklabels(patches, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.4)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("A. R47-QUAL-AUDIT Patch 1–16 Verdicts (3 PASS / 13 BLOCKER)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    notes_p = [
        "PASS — Governing hierarchy, R26 disclosures, exact-M1",
        "FAIL — Allow-by-default gap; HF import blocked; mount/manifest",
        "FAIL — Firewall breaks runtime; artificial gal_parity=1.0",
        "FAIL — Brent vs Newton 1.84e-12 > 1e-12; NaN fit; alt mask",
        "FAIL — Acc1 exact, but execution fails can escape precedence",
        "FAIL — Exact D=0 symmetry tie flips 0.0748; feedback charge",
        "FAIL — Zero Gate B denom crash; 0_I boot nulls T/J CIs",
        "FAIL — Flush/RS schedule & full wire-to-Gate-C cal incomplete",
        "PASS — All 12/12 (Gate A x B x C) -> 7 branches exact",
        "FAIL — Freeze receipt overwriteable; omits seed/codec freezes",
        "FAIL — Slope subtraction cancellation passes exact 1e-12",
        "PASS — P2 thresholds, P3 null ratio & unfiltered linear NI",
        "FAIL — Hardcoded custody=True; ledger written before replay",
        "FAIL — Relative --out-root crash; late marker race; S1 timing",
        "FAIL — Replay omits hist/M1/aux/all-1110-beta/trace regen",
        "FAIL — Synth tests skip prod imports & delete temp receipts",
    ]
    for yi, i_num, nt in zip(y_p, range(1, 17), notes_p):
        tag_c = PALETTE["green_3"] if i_num in passed_set else "#7A1C1C"
        ax.text(1.08, yi, nt, va="center", ha="left", fontsize=7.9, color=tag_c,
                fontweight=("bold" if i_num in passed_set else "normal"))

    # ------------------------------------------------------------------
    # Panel B: Highest-Impact Reproduced Quantitative Failure Modes
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    labels_b = [
        "D=0 Tie Symmetry Flip\n(P0-07: E/O float drift)",
        "Rep-5 Rate Drift on Tie\n(P0-07: downstream)",
        "Brent vs Newton Beta\n(P0-06: x10^12 vs 1.0 tol)",
        "Slope Subtraction Leak\n(P0-11: x10^12 vs 1.0 tol)",
    ]
    # Show on normalized severity / ratio-to-tolerance or explicit labeled bars
    vals_b = [7.48, 6.61, 1.84, 1.0000003]
    y_b = np.arange(len(labels_b))
    cols_b = [PALETTE["red_strong"], PALETTE["red_strong"], PALETTE["highlight"], PALETTE["violet"]]
    ax.barh(y_b, vals_b, height=0.55, color=cols_b, alpha=0.90, edgecolor="#222222", linewidth=0.9)
    ax.set_yticks(y_b)
    ax.set_yticklabels(labels_b, fontsize=9.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 11.2)
    ax.set_xlabel("Magnitude (Top 2: % Action Rate Shift | Bottom 2: Multiple of 1e-12 Tol)", fontsize=9.2)
    ax.set_title("B. Quantitative Edge-Case Bugs Independently Reproduced by xhigh", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1)
    ann_b = [
        "0.0748 rate flip (0.1403 -> 0.0655)",
        "0.0661 Rep-5 shift on dc=[-1,+1]",
        "1.840e-12 > 1.0e-12 replay tol",
        "1.00000024e-12 accepted equality!",
    ]
    for yi, vb, ab in zip(y_b, vals_b, ann_b):
        ax.text(vb + 0.16, yi, ab, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#222222")

    # ------------------------------------------------------------------
    # Panel C: Four Live Production-Killing Traps Caught at 0.0 GPU-min
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    ax.set_title("C. Why Pre-Unseal Audit Saved Our One-Shot ALOI-CONFIRM Attempt", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    traps = [
        (0.15, 7.80, 9.7, 1.95, PALETTE["red_1"], PALETTE["red_strong"],
         "1. P0-01 & P0-02: Guaranteed Production Startup Crashes (Reproduced)",
         "Relative --out-root + cwd=out_dir broke mount_receipt.txt redirection before exec;\n"
         "open_audit_confirm.so raised PermissionError on HF _safetensors.py inside assets/."),
        (0.15, 5.45, 9.7, 1.95, PALETTE["amber_1"], PALETTE["highlight"],
         "2. P0-06, P0-07 & P0-11: Silent Numerical / Replay Boundary Traps",
         "GPU Brent vs CPU Newton drifted 1.84e-12 > 1e-12; D=0 symmetry broke by 2.5e-16\n"
         "flipping action rate by 0.0748; f0-f1 subtraction accepted exact 1e-12 slope tie."),
        (0.15, 3.10, 9.7, 1.95, "#E8EEF5", PALETTE["blue_secondary"],
         "3. P0-03, P0-04, P0-12 & P0-13: Custody, Watchdog & Adjudication Gaps",
         "Firewall defaulted allow on unknown paths; late stage markers passed before check;\n"
         "runner hardcoded custody=True and wrote final ledger before replay/supervisor exit."),
        (0.15, 0.75, 9.7, 1.95, PALETTE["green_1"], PALETTE["green_3"],
         "4. Zero-Cost Value Preserved -> R48-QUAL2 Clean Remediation Plan",
         "ALOI-CONFIRM stays 100% sealed (0 opens, 0/1 attempts used, 0.0 GPU-min spent);\n"
         "all 11 hashes, CALIB transport (30/30 betas), Acc1, 7-branch & NI95 math verified."),
    ]
    for bx, by, bw, bh, fc, ec, title, sub in traps:
        patch = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.10,rounding_size=0.16",
                               facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(bx + 0.22, by + bh - 0.26, title, fontsize=8.5, fontweight="bold", color="#1A1A1A", va="top", ha="left")
        ax.text(bx + 0.22, by + bh - 0.74, sub, fontsize=7.9, color="#2D2D2D", va="top", ha="left", linespacing=1.32)

    # ------------------------------------------------------------------
    # Panel D: Rolling 6.00 GPU-h Quota & Unseal Gate Discipline (R1–R47)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cats = ["Used R1–R45\n(All Runs)", "Used R46\n(CALIB Fix)", "Used R47\n(QUAL+Audit)", "Max R48-C1\nCap (Locked)", "Remaining\nHeadroom"]
    gmins = [149.3828, 29.8631, 0.0, 25.0, 155.7541]
    cols_d = [PALETTE["neutral"], PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["highlight"], PALETTE["green_3"]]
    x_d = np.arange(len(cats))
    bars_d = ax.bar(x_d, gmins, width=0.58, color=cols_d, edgecolor="#222222", linewidth=0.9)
    for bar, gm in zip(bars_d, gmins):
        ax.text(bar.get_x() + bar.get_width() / 2.0, gm + 4.0, f"{gm:.1f}m\n({gm/60:.2f}h)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1A1A1A")
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, 195)
    ax.set_ylabel("A800 GPU-Minutes (Total Window = 360.0 min)", fontsize=9.8)
    ax.set_title("D. Exact Rolling GPU Accounting (0.0 GPU-min in R47; 50.2% Free)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.text(0.03, 0.87, "Holdout Status: 18/18 Historical Sealed  |  ALOI-CONFIRM Sealed (0 Opens)\n"
                        "Next Action: R48-QUAL2 (0.0 GPU-min) fixing P0-01..P0-16 -> Fresh xhigh Audit",
            transform=ax.transAxes, fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BBBBBB"), color="#222222")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"fig_R47_most_explanatory.{ext}"
        fig.savefig(str(out_p), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("SAVED_POSTAUDIT_R47_FIGURE_OK")


if __name__ == "__main__":
    main()
