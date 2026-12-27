#!/usr/bin/env python3
"""Generate publication-ready 4-panel R008 diagnostic figure from verified CSV/JSON outputs.

Follows scientific-figure-making conventions:
- Non-interactive Agg backend, PALETTE semantic colors, top/right spines hidden,
  frameless legends, 300 DPI PNG + vector PDF export.
- Zero private paths; all paths relative to round directory.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#5AAE61",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#7F7F7F",
    "amber": "#D9822B",
}


def apply_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": 11,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "xtick.major.width": 1.3,
        "ytick.major.width": 1.3,
        "legend.frameon": False,
        "legend.fontsize": 9.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_r008(round_dir: Path) -> list[Path]:
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.935, bottom=0.075, wspace=0.22, hspace=0.31)

    # ------------------------------------------------------------------
    # Panel A: R008-EXP1 (Caltech Camera Traps 24 Unseen Camera Locations)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    exp1_rows = load_csv(round_dir / "exp1_cct_ood_sketch_vs_roi" / "results" / "sketch_vs_killers_curve.csv")
    exp1_json = json.loads((round_dir / "exp1_cct_ood_sketch_vs_roi" / "results" / "dev_summary.json").read_text())

    sub_p0 = [
        r for r in exp1_rows
        if r["B"] == "256" and float(r["p"]) == 0.0 and r["box_B"] == "0"
        and r["role"] == "dev_eval_unseen_loc" and r["K"] == "16"
    ]
    sub_p20 = [
        r for r in exp1_rows
        if r["B"] == "256" and abs(float(r["p"]) - 0.2) < 1e-6 and r["box_B"] == "0"
        and r["role"] == "dev_eval_unseen_loc" and r["K"] == "16"
    ]

    sketch_p0 = sorted(
        [r for r in sub_p0 if r["method"] == "RandomSketch_Clean" and float(r["beta"]) == 0.0],
        key=lambda r: int(r["bits"]),
    )
    sketch_p20 = sorted(
        [r for r in sub_p20 if r["method"] == "RandomSketch_Clean" and float(r["beta"]) == 0.0],
        key=lambda r: int(r["bits"]),
    )

    bits_p0 = [int(r["bits"]) for r in sketch_p0]
    q_p0 = [100.0 * float(r["Q"]) for r in sketch_p0]
    bits_p20 = [int(r["bits"]) for r in sketch_p20]
    q_p20 = [100.0 * float(r["Q"]) for r in sketch_p20]

    by_m_p0 = {r["method"]: r for r in sub_p0 if r["method"] != "RandomSketch_Clean"}
    q_idx5 = 100.0 * float(by_m_p0["Deployable_CandIndex_5bit"]["Q"])
    q_fact = 100.0 * float(by_m_p0["Direct_FrozenFact_Bypass"]["Q"])
    q_roi = 100.0 * float(by_m_p0["Classical_MicroROI_DCT_RS"]["Q"])
    d_roi = float(by_m_p0["Classical_MicroROI_DCT_RS"]["D"])
    d_sk = float([r for r in sketch_p0 if int(r["bits"]) == 64][0]["D"])
    cf_val = 100.0 * float(sketch_p0[0]["c_F"])

    x_idx = np.arange(len(bits_p0))
    ax.plot(x_idx, q_p0, "-o", color=PALETTE["blue_main"], lw=2.3, ms=6.2,
            label="RandomSketch (p=0, primary b=64: 12.8%)")
    x_idx20 = [bits_p0.index(b) for b in bits_p20 if b in bits_p0]
    ax.plot(x_idx20, q_p20, "--s", color=PALETTE["blue_secondary"], lw=1.9, ms=5.4,
            label="RandomSketch (p=0.20 RS)")

    ax.axhline(q_idx5, color=PALETTE["red_strong"], ls="-", lw=2.1,
               label=f"Deployable 5-bit CandIndex / DirectFact ({q_idx5:.1f}%)")
    ax.axhline(q_roi, color=PALETTE["green_3"], ls="-.", lw=2.1,
               label=f"Classical Micro-ROI DCT ({q_roi:.1f}%, MSE {d_roi:.4f})")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(b) for b in bits_p0])
    ax.set_xlabel("Random Hyperplane Sketch Length b (bits) at 256 B Wire Cap")
    ax.set_ylabel("Unseen-Location Correct Accept Q (%)")
    ax.set_title("A. R008-EXP1: OOD Wildlife Sketch vs 5-bit Index & Micro-ROI")
    ax.set_ylim(3.8, 25.8)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.legend(loc="upper left", ncol=1)

    ax.text(
        0.98, 0.04,
        f"24 unseen camera locs (K=16, c_F={cf_val:.1f}%)\n"
        f"Delta_sketch(b=64) = -4.47 pp (LCB99.4 = -14.4 pp)\n"
        f"Micro-ROI cuts pixel MSE by {d_sk/d_roi:.1f}x vs 64b sketch",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9),
    )

    # ------------------------------------------------------------------
    # Panel B: R008-EXP2 (Hodge Curl Scaling Law vs 24.1 B Ternary Table)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    curl_rows = load_csv(round_dir / "exp2_hodge_curl_scaling_vs_55b" / "results" / "curl_scaling_law.csv")
    exp2_json = json.loads((round_dir / "exp2_hodge_curl_scaling_vs_55b" / "results" / "dev_summary.json").read_text())

    iid_r = sorted([r for r in curl_rows if r["domain"] == "iid" and int(r["M"]) == 24], key=lambda r: int(r["U"]))
    eu_r = sorted([r for r in curl_rows if r["domain"] == "Europe" and r["rule"] == "ordinal"], key=lambda r: int(r["U"]))
    as_r = sorted([r for r in curl_rows if r["domain"] == "Asia" and r["rule"] == "ordinal"], key=lambda r: int(r["U"]))

    ax.plot([int(r["U"]) for r in iid_r], [float(r["observed"]) for r in iid_r],
            ":^", color=PALETTE["neutral"], lw=2.0, ms=5.8,
            label="Uniform Random Orders: 84.33 / U -> 0")
    ax.plot([int(r["U"]) for r in eu_r], [float(r["observed"]) for r in eu_r],
            "-o", color=PALETTE["blue_main"], lw=2.4, ms=6.2,
            label="Europe (UCI #485, M=24) Observed Curl")
    ax.plot([int(r["U"]) for r in eu_r], [float(r["theory"]) for r in eu_r],
            "--", color=PALETTE["red_strong"], lw=1.7,
            label="Finite-Pool Exact Law ||Z_bar||^2 + (N-U)B_N/[U(N-1)]")
    ax.plot([int(r["U"]) for r in as_r], [float(r["observed"]) for r in as_r],
            "-s", color=PALETTE["teal"], lw=2.2, ms=5.6,
            label="East Asia (UCI #484, M=10) Observed Curl")

    a_eu = exp2_json["mechanism"]["Europe_ordinal"]["train_cross"]["estimate"]
    ax.axhline(a_eu, color=PALETTE["blue_secondary"], ls="-.", lw=1.3, alpha=0.75)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([8, 16, 32, 64, 128, 256, 512, 1024])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Aggregated Committee Size U (Disjoint Human Users)")
    ax.set_ylabel("Curl Energy ||R_U||_E^2 (Log Scale)")
    ax.set_title("B. R008-EXP2: Intrinsic Curl Plateau vs 24 B Ternary Assassin")
    ax.set_ylim(0.012, 42.0)
    ax.grid(True, which="major", color="#E6E6E6", lw=0.8)
    ax.legend(loc="upper right", fontsize=8.5)

    tri_losses = exp2_json["primary"]["Europe_ordinal"]["tri"]["loss_by_mode"]
    ax.text(
        0.025, 0.04,
        f"Intrinsic curl A_hat = {a_eu:.2f} > 0 (LCB99.4 = 3.26, U* = 20.8)\n"
        f"Yet at U=64, 128 B, p=0.20 (30 committees):\n"
        f"  Ternary Table (24.1 B + RS): L_tri = {100*tri_losses[0]:.3f}%\n"
        f"  Borda + Sign-Flips:          L_tri = {100*tri_losses[3]:.3f}%\n"
        f"  Hodge Grad + Sparse Curl:    L_tri = {100*tri_losses[5]:.3f}% (77x worse)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF9F5", edgecolor="#D8B8A8", lw=0.9),
    )

    # ------------------------------------------------------------------
    # Panel C: R008-EXP3 (Ozarow EPI vs UCI HAPT 6-Axis Inertial Streams)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    exp3_rows = load_csv(round_dir / "exp3_dual_link_epi_hapt" / "results" / "budget_and_noise_ablations.csv")
    exp3_json = json.loads((round_dir / "exp3_dual_link_epi_hapt" / "results" / "dev_summary.json").read_text())

    budgets = [256, 512, 960, 1024, 2080, 4096]
    def get_series(pol: str) -> list[float]:
        m = {
            int(r["C"]): float(r["nmse"])
            for r in exp3_rows
            if r["regime"] == "main" and r["policy"] == pol
        }
        return [m[b] for b in budgets]

    y_fixed = get_series("Fixed_TimeSharing_LowerEnvelope")
    y_paid = get_series("Adaptive_PaidCSI_PredTransform")
    y_noise10 = get_series("Adaptive_PaidCSI_Noisy_0.1")
    y_shuf = get_series("Adaptive_PaidCSI_Shuffled")

    xb = np.arange(len(budgets))
    ax.plot(xb, y_fixed, "-s", color=PALETTE["red_strong"], lw=2.4, ms=6.2,
            label="Best Fixed Envelope (Odd/Even + Wiener @ 2080 B)")
    ax.plot(xb, y_paid, "-o", color=PALETTE["blue_main"], lw=2.4, ms=6.2,
            label="Paid-CSI Adaptive Pred+KLT+Zstd (-16 B ctrl/link)")
    ax.plot(xb, y_noise10, "--^", color=PALETTE["amber"], lw=2.0, ms=5.8,
            label="Paid-CSI with 10% State Misprediction (Cliff)")
    ax.plot(xb, y_shuf, ":d", color=PALETTE["neutral"], lw=1.8, ms=5.4,
            label="Shuffled CSI Control (Same Fee & Marginals)")

    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Per-Link Gross Wire Budget C_link (Bytes, Non-Nested 0.09/0.11/0.80)")
    ax.set_ylabel("12-Participant Mean NMSE (Log Scale)")
    ax.set_title("C. R008-EXP3: EPI Separation vs Polyphase Wiener & CSI Noise Cliff")
    ax.set_ylim(8e-5, 2.2)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.legend(loc="lower left", fontsize=8.6)

    d_outer = exp3_json["track_a"]["outer"]
    ax.text(
        0.98, 0.96,
        f"Track A i.i.d. Uniform (2080 B):\n"
        f"  Paid-CSI 0.01563 < EPI {d_outer:.5f} (+9.5%)\n"
        f"Track B HAPT @ 2080 B (0/12 wins):\n"
        f"  Fixed Wiener 0.00533 < Paid 0.00780\n"
        f"  (G3 = -46.3%, 10% err = -383.1%)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9),
    )

    # ------------------------------------------------------------------
    # Panel D: R008-EXP4 (SocioPatterns Temporal Reachability Quotient)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    exp4_rows = load_csv(round_dir / "exp4_temporal_reachability_quotient" / "results" / "time_order_and_budget_sweep.csv")
    b4_list = [128, 256, 512, 1024, 2048]

    def get_sfhh(m_code: str) -> list[float]:
        sub = {
            int(r["budget_B"]): float(r["L5_global"])
            for r in exp4_rows
            if r["site"] == "SFHH" and r["seconds"] == "3600"
            and r["order"] == "Orig_Order" and abs(float(r["p"]) - 0.2) < 1e-6
            and r["method"] == m_code
        }
        return [sub[b] for b in b4_list]

    x4 = np.arange(len(b4_list))
    ax.plot(x4, get_sfhh("B1"), ":^", color=PALETTE["neutral"], lw=1.9, ms=5.6,
            label="B1 Raw Temporal Events + Delta + Zstd + RS")
    ax.plot(x4, get_sfhh("B2"), "--s", color=PALETTE["amber"], lw=2.0, ms=5.6,
            label="B2 Direct Reachability Bitmap + XOR/Zstd + RS")
    ax.plot(x4, get_sfhh("B5"), "-.d", color=PALETTE["red_strong"], lw=2.1, ms=5.8,
            label="B5 Static Components + Exact Exceptions (1-Layer RS)")
    ax.plot(x4, get_sfhh("B6"), "--o", color=PALETTE["teal"], lw=2.1, ms=5.8,
            label="B6 Quotient Density + Progressive Slices (Equal RS)")
    ax.plot(x4, get_sfhh("UEP"), "-o", color=PALETTE["blue_main"], lw=2.5, ms=6.4,
            label="Proposed Quotient + Cost-Ranked Exception UEP")

    ax.set_xticks(x4)
    ax.set_xticklabels([str(b) for b in b4_list])
    ax.set_xlabel("Gross Wire Budget B_wire (Bytes, 1-Hour Window, p_erase = 0.20)")
    ax.set_ylabel("Asymmetric Decision Risk L5 (SFHH 403 Nodes)")
    ax.set_title("D. R008-EXP4: Over-Capacity Quotient Slicing vs Small-Site Saturation")
    ax.set_ylim(0.0, 0.325)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.legend(loc="lower left", fontsize=8.4)

    ax.text(
        0.98, 0.96,
        "SFHH (403 nodes, ~202 active/hr @ 512 B):\n"
        "  UEP 0.1756 vs B6 0.1882 vs B5 0.2337 (-24.9%)\n"
        "Workplace (92 nodes, ~27 active/hr @ 512 B):\n"
        "  Micro-payload fits 1-2 pkts: B5 0.00024 < UEP 0.00150\n"
        "HighSchool sealed (n=3 deployments firewall)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.9),
    )

    fig.suptitle(
        "R008 Cycle-2 Finale: Survivor Challenges, Full-Byte Accounting & Physical Boundary Diagnostics (0/4 Holdouts Unlocked)",
        fontsize=13.5, fontweight="bold", y=0.978,
    )

    out_dir = round_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_r008_diagnostic.png"
    pdf_path = out_dir / "fig_r008_diagnostic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return [png_path, pdf_path]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    saved = plot_r008(args.round_dir)
    for p in saved:
        print(f"Saved: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
