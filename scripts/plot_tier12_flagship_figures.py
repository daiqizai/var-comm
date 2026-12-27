#!/usr/bin/env python3
"""Generate 3 publication-ready vector PDF + 300-DPI PNG multi-panel summary figures
directly from the 5 audited JSON artifacts in results/.

Follows scientific-figure-making conventions:
- Semantic palette (Blues: Proposed, Greens: Positive variants, Reds/Oranges: Baselines, Gray: Oracle/Uncorrected)
- Print-safe bar edges (edgecolor='black') and distinct hatching
- Dynamic y-axis scaling and non-overlapping external/dedicated legends
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parents[1]
RES = LAB / "results"
FIG = LAB / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path("/root/.liulu-isolated/home/.gemini/antigravity/brain/b278e8c7-b85b-44f2-a10d-48f7a0502c2e")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE_DARK = "#1B4F72"
C_BLUE_MAIN = "#2874A6"
C_BLUE_LIGHT = "#5DADE2"
C_GREEN = "#1E8449"
C_GREEN_LIGHT = "#52BE80"
C_RED = "#C0392B"
C_ORANGE = "#D35400"
C_GOLD = "#B7950B"
C_GRAY_DARK = "#4D5656"
C_GRAY_LIGHT = "#AAB7B8"


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG / f"{stem}.pdf"
    png_p = FIG / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copy2(png_p, ARTIFACT_DIR / png_p.name)
    print(f"Saved {pdf_p} and {png_p}")


def plot_fig1_vecflow() -> None:
    t1 = json.loads((RES / "track1_vecflow.json").read_text(encoding="utf-8"))
    summ = t1["part1b"]["summary"]
    snrs = [-2, 2, 6, 10]
    p_keys = [f"Rayleigh_{s}dB" for s in snrs]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

    # Panel A: Rayleigh PSNR & LPIPS curves across SNRs (dual-metric via clean twin / LPIPS panel? Better: Panel A = PSNR, Panel B = LPIPS + Extreme Subband Profiles, Panel C = Zero-Retraining RDP Frontier)
    series = [
        ("VecFlow_MMSE_1Step", "VecFlow 1-Step Mean (NFE=1)", C_BLUE_DARK, "-o", 2.4),
        ("VecFlow_RDP_Knob_eta0.5", "VecFlow RDP Knob (η=0.5)", C_BLUE_MAIN, "-s", 2.4),
        ("VecFlow_Simultaneous_NFE2", "VecFlow Generative (NFE=2)", C_GREEN, "-^", 2.2),
        ("ScalarFlow_Direct_tmean", "ScalarFlow Direct (t_mean, NFE=4)", C_ORANGE, "--D", 1.9),
        ("Linear_MMSE_Wiener", "Linear MMSE Wiener", C_GRAY_DARK, ":v", 1.9),
        ("ScalarFlow_ReNoise_tmax", "ScalarFlow Re-Noised (t_max, NFE=4)", C_RED, "--x", 1.9),
    ]

    ax = axes[0]
    for key, lbl, col, sty, lw in series:
        ys = [summ[pk]["Pooled374"]["means"][key]["psnr"] for pk in p_keys]
        ax.plot(snrs, ys, sty, color=col, linewidth=lw, markersize=6.5, label=lbl)
    ax.set_title("(a) 4-Subband Rayleigh Fading: Fidelity (PSNR ↑)")
    ax.set_xlabel("Average Channel SNR (dB)")
    ax.set_ylabel("PSNR (dB) across 374 Held-Out Images")
    ax.set_xticks(snrs)
    ax.set_ylim(13.2, 21.3)
    ax.legend(fontsize=8.3, loc="lower right")

    # Panel B: Extreme Heterogeneous Subband Profiles (LF-Clean vs LF-Faded) — Grouped Bars on PSNR & LPIPS
    ax = axes[1]
    prof_keys = ["Profile-LowFreqClean", "Profile-LowFreqFaded", "Rayleigh_average"]
    prof_labels = ["LF-Clean\n(12,4,0,-6 dB)", "LF-Faded\n(-6,0,4,12 dB)", "Rayleigh Avg\n(-2..10 dB)"]
    bar_methods = [
        ("Linear_MMSE_Wiener", "Linear Wiener", C_GRAY_LIGHT, "//"),
        ("ScalarFlow_ReNoise_tmax", "Scalar ReNoise (t_max)", C_RED, "\\\\"),
        ("ScalarFlow_Direct_tmean", "Scalar Direct (t_mean)", C_ORANGE, ".."),
        ("VecFlow_RDP_Knob_eta0.5", "VecFlow η=0.5 (Proposed)", C_BLUE_MAIN, ""),
        ("VecFlow_Simultaneous_NFE2", "VecFlow NFE=2 (Proposed)", C_GREEN, ""),
    ]
    x = np.arange(len(prof_keys))
    w = 0.155
    for idx, (m_key, lbl, col, hat) in enumerate(bar_methods):
        vals = [summ[pk]["Pooled374"]["means"][m_key]["lpips_alex"] for pk in prof_keys]
        offs = (idx - 2) * w
        bars = ax.bar(
            x + offs, vals, width=w * 0.92, color=col, edgecolor="black",
            linewidth=1.1, hatch=hat, label=lbl,
        )
        for b, v in zip(bars, vals):
            if m_key in ("VecFlow_Simultaneous_NFE2", "ScalarFlow_Direct_tmean"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_title("(b) Perceptual Distortion Under Heterogeneous Fading (LPIPS ↓)")
    ax.set_ylabel("LPIPS-Alex (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(prof_labels)
    ax.set_ylim(0.22, 0.62)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel C: Continuous Zero-Retraining Rate-Distortion-Perception Curve + Order Commutativity Check
    ax = axes[2]
    r_avg = summ["Rayleigh_average"]["Pooled374"]["means"]
    etas = [
        ("VecFlow_RDP_Knob_eta0.0", "η=0.0 (1-Step Mean)"),
        ("VecFlow_RDP_Knob_eta0.5", "η=0.5 (DINO Peak)"),
        ("VecFlow_RDP_Knob_eta0.75", "η=0.75 (LPIPS Min)"),
        ("VecFlow_RDP_Knob_eta1.0", "η=1.0 (Full Flow NFE=4)"),
    ]
    rx = [r_avg[k]["lpips_alex"] for k, _ in etas]
    ry = [r_avg[k]["psnr"] for k, _ in etas]
    ax.plot(rx, ry, "-o", color=C_BLUE_DARK, linewidth=2.5, markersize=8, label="VecFlow Zero-Retraining RDP Curve")
    for (k, txt), px, py in zip(etas, rx, ry):
        dx, dy = (0.004, 0.06) if "0.75" not in txt else (0.004, -0.18)
        ax.annotate(txt, (px, py), xytext=(px + dx, py + dy), fontsize=8.3, fontweight="bold", color=C_BLUE_DARK)

    # Plot single-point comparators on the same (LPIPS, PSNR) plane
    comps = [
        ("VecFlow_Simultaneous_NFE2", "VecFlow NFE=2", C_GREEN, "^", 95),
        ("VecFlow_CleanFirst_NFE16", "VecFlow CleanFirst (NFE=16)", C_BLUE_LIGHT, "P", 80),
        ("VecFlow_NoisyFirst_NFE16", "VecFlow NoisyFirst (NFE=16)", "#7D3C98", "X", 80),
        ("ScalarFlow_Direct_tmean", "Scalar Direct (t_mean)", C_ORANGE, "D", 85),
        ("Linear_MMSE_Wiener", "Linear Wiener", C_GRAY_DARK, "v", 85),
        ("ScalarFlow_ReNoise_tmax", "Scalar ReNoise (t_max)", C_RED, "s", 85),
    ]
    for k, lbl, col, mk, sz in comps:
        ax.scatter(
            [r_avg[k]["lpips_alex"]], [r_avg[k]["psnr"]],
            color=col, marker=mk, s=sz, edgecolors="black", linewidths=0.9, zorder=5, label=lbl,
        )
    ax.set_title("(c) Distortion–Perception Frontier (Rayleigh Avg: Top-Left Ideal)")
    ax.set_xlabel("Perceptual Distortion LPIPS-Alex (↓ Better)")
    ax.set_ylabel("Pixel Fidelity PSNR in dB (↑ Better)")
    ax.set_xlim(0.325, 0.515)
    ax.set_ylim(15.6, 19.05)
    ax.legend(fontsize=7.9, loc="lower left")

    fig.suptitle("Flagship Direction 1 — VecFlow-JSCC: Anisotropic Vector-Time Fading-Boundary Rectified Flow", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig1_vecflow_fading_and_rdp")


def plot_fig2_codecpilot() -> None:
    t3 = json.loads((RES / "track3_copulapilot.json").read_text(encoding="utf-8"))
    t5 = json.loads((RES / "track5_codecpilot_clincher.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.3))

    # Panel A: Discrete Quarter-Turn Synchronization & Cross-Image Shuffled Causal Falsification
    ax = axes[0]
    mA = t3["regimes"]["A"]["pooled"]["methods"]
    mC = t3["regimes"]["C"]["pooled"]["methods"]
    names = ["PHY M4\nKurtosis", "Marginal\nPilot", "Copula\nDepOnly", "Copula\nFull", "Supervised\n4-Way", "CodecPilot\n(0-Train)", "Oracle\nCSI"]
    intact_rel = [
        mA["Classical_M4_Moment"]["tuple_accuracy"] * 100,
        mA["MarginalPilot"]["tuple_accuracy"] * 100,
        mA["CopulaPilot_DepOnly"]["relative_accuracy"] * 100,
        mA["CopulaPilot_Full"]["tuple_accuracy"] * 100,
        mA["Supervised_4Way_PhaseCls"]["tuple_accuracy"] * 100,
        mA["Cycle_ReEncode_Consistency"]["tuple_accuracy"] * 100,
        mA["Oracle_CSI"]["tuple_accuracy"] * 100,
    ]
    cols_a = [C_RED, C_ORANGE, C_GREEN_LIGHT, C_GREEN, C_GOLD, C_BLUE_MAIN, C_GRAY_LIGHT]
    x = np.arange(len(names))
    bars = ax.bar(x, intact_rel, width=0.62, color=cols_a, edgecolor="black", linewidth=1.2, label="Intact Coherent Image")
    for b, v in zip(bars, intact_rel):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Overlay Cross-Image Shuffled Falsification markers on Marginal, DepOnly, CopulaFull
    shuf_idx = [1, 2, 3]
    shuf_vals = [
        mC["MarginalPilot"]["tuple_accuracy"] * 100,
        mC["CopulaPilot_DepOnly"]["relative_accuracy"] * 100,
        mC["CopulaPilot_Full"]["tuple_accuracy"] * 100,
    ]
    ax.scatter(shuf_idx, shuf_vals, color="#922B21", marker="X", s=110, edgecolors="white", linewidths=0.8, zorder=6,
               label="Cross-Image Shuffled Control")
    shuf_offsets = [(-0.02, -9.5), (0.0, 5.5), (0.0, 6.0)]
    for (xi, sv), (dx, dy) in zip(zip(shuf_idx, shuf_vals), shuf_offsets):
        col_txt = "white" if dy < 0 else "#922B21"
        ax.annotate(f"Shuf:\n{sv:.1f}%", (xi, sv), xytext=(xi + dx, sv + dy),
                    ha="center", fontsize=7.5, color=col_txt, fontweight="bold")

    ax.set_title("(a) Zero-Pilot Phase Sync & Shuffled Causal Control")
    ax.set_ylabel("4-Packet Joint Sync Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.6)
    ax.set_ylim(0, 114)
    ax.legend(fontsize=8.3, loc="upper left")

    # Panel B: OOD Continuous Drift (5A) & Unknown Joint Gain+Phase (5B) PSNR
    ax = axes[1]
    m5A = t5["experiments"]["A"]["pooled"]["methods"]
    m5B = t5["experiments"]["B"]["pooled"]["methods"]

    cats = ["5A: Continuous Phase\nφ_g ~ U(0, 2π)⁴", "5B: Unknown Gain + Phase\nα_g exp(jφ_g) (0 Pilots)"]
    b_uncorr = [m5A["Uncorrected"]["psnr"], m5B["Uncorrected"]["psnr"]]
    b_phy_or_sup = [m5A["Supervised_4Way_PhaseCls"]["psnr"], m5B["Blind_PowerNorm+M4_Phase"]["psnr"]]
    b_copula_or_agc = [m5A["CopulaPilot_Full_ContRefine"]["psnr"], m5B["Coarse_8PSK"]["psnr"]]
    b_codecpilot = [m5A["CodecPilot_Cont"]["psnr"], m5B["CodecPilot_GainPhase"]["psnr"]]
    b_oracle = [m5A["Oracle_CSI"]["psnr"], m5B["Oracle_GainPhase_CSI"]["psnr"]]

    xb = np.arange(2)
    wb = 0.155
    specs = [
        (b_uncorr, "Uncorrected", C_RED, "//"),
        (b_phy_or_sup, "Supervised (5A) / AGC+M4 (5B)", C_ORANGE, "\\\\"),
        (b_copula_or_agc, "CopulaPilot (5A) / Coarse 8-PSK (5B)", C_GREEN, ".."),
        (b_codecpilot, "CodecPilot Differentiable (Proposed)", C_BLUE_MAIN, ""),
        (b_oracle, "Oracle CSI Ceiling", C_GRAY_LIGHT, ""),
    ]
    for i, (vals, lbl, col, hat) in enumerate(specs):
        bs = ax.bar(xb + (i - 2) * wb, vals, width=wb * 0.92, color=col, edgecolor="black", linewidth=1.1, hatch=hat, label=lbl)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_title("(b) Differentiable CodecPilot on Continuous Gain/Phase Drift")
    ax.set_ylabel("PSNR (dB) on Frozen SwinJSCC")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(8.0, 35.5)
    ax.legend(fontsize=7.8, loc="upper left", ncol=1)

    # Panel C: OOD Impulsive Interference (5C) & Contractive vs Surjective Manifold Boundary (5D)
    ax = axes[2]
    m5C = t5["experiments"]["C"]["pooled"]["methods"]
    m5Dq = t5["experiments"]["D_quarter"]["pooled"]["methods"]["Blind_VAE_CycleSync+VecFlow_RDP_eta0.75_NFE2"]

    c_names = ["Naive\nSwinJSCC", "PHY Hard\nBlanking", "PHY Huber\nRadial Clip", "CodecPilot\n2-Pass Shrink", "Oracle\nImpulse Mask"]
    c_psnr = [
        m5C["Standard_SwinJSCC"]["psnr"],
        m5C["PHY_HardBlank"]["psnr"],
        m5C["PHY_Huber_AmplitudeClip"]["psnr"],
        m5C["CodecPilot_ManifoldBlanking"]["psnr"],
        m5C["Oracle_ImpulseMask"]["psnr"],
    ]
    c_cols = [C_RED, C_ORANGE, C_GOLD, C_BLUE_MAIN, C_GRAY_LIGHT]
    xc = np.arange(len(c_names))
    bs = ax.bar(xc, c_psnr, width=0.58, color=c_cols, edgecolor="black", linewidth=1.2)
    for b, v in zip(bs, c_psnr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    # Add clean text box highlighting 5D Boundary Condition discovery
    box_txt = (
        "Manifold Boundary Discovery (5A vs 5D):\n"
        f"• Contractive SwinJSCC: {m5A['CodecPilot_Cont']['block_accuracy']*100:.1f}% sync (0.9% flips)\n"
        f"• Near-Surjective SD1.5 VAE: LL {m5Dq['LL_accuracy']*100:.1f}% vs HH {m5Dq['HH_accuracy']*100:.1f}%\n"
        "→ Self-sync requires off-manifold contraction!"
    )
    ax.text(
        0.03, 0.96, box_txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor=C_BLUE_MAIN, linewidth=1.1),
    )

    ax.set_title("(c) Test-Time OOD Impulsive Noise Rejection (5C, PSNR ↑)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names, fontsize=8.6)
    ax.set_ylim(14.5, 29.5)

    fig.suptitle("Flagship Direction 2 — Codec-as-Pilot: Zero-Training Autoencoder Manifold Synchronization & OOD Repair", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig2_codecpilot_blind_sync_and_ood")


def plot_fig3_falsifications() -> None:
    t2 = json.loads((RES / "track2_momentmac.json").read_text(encoding="utf-8"))
    t4 = json.loads((RES / "track4_aliasbit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))

    # Panel A: Track 2 MomentMAC vs Unstructured PIT vs Killer Baseline Equal-Energy TDMA
    ax = axes[0]
    p2 = t2["results"]["Pooled-237Pairs"]
    ch_keys = ["AWGN_0dB", "AWGN_5dB", "AWGN_10dB", "AWGN_15dB", "AWGN_20dB"]
    snrs = [0, 5, 10, 15, 20]
    for m_key, lbl, col, sty, lw in [
        ("EqualEnergy_TDMA", "Equal-Energy Orthogonal TDMA (Wins 24/24!)", C_RED, "-s", 2.5),
        ("MomentMAC_Full", "MomentMAC (Algebraic Quad + Spatial Edges)", C_BLUE_MAIN, "-o", 2.3),
        ("LocalQuad_MAC", "LocalQuad-MAC (No Spatial Edges)", C_GREEN, "--^", 1.9),
        ("Unstructured_PIT_MAC", "Unstructured Identical-Encoder PIT-MAC", C_ORANGE, ":D", 2.0),
    ]:
        ys = [p2[ck][m_key]["psnr"] for ck in ch_keys]
        ax.plot(snrs, ys, sty, color=col, linewidth=lw, markersize=6.5, label=lbl)

    gap_pit = p2["AWGN_10dB"]["Unstructured_PIT_MAC"]["pixel_binding_gap_db"]
    gap_mm = p2["AWGN_10dB"]["MomentMAC_Full"]["pixel_binding_gap_db"]
    ax.text(
        0.04, 0.60,
        f"Falsification Verdict (237 Pairs):\n"
        f"• MomentMAC halves BindingGap vs PIT\n"
        f"  ({gap_pit:.2f} → {gap_mm:.2f} dB @ 10 dB) & beats PIT PSNR\n"
        f"• BUT Equal-Energy TDMA leads by +2.4~3.1 dB\n"
        f"  across ALL 24 cells → Drop scheduled-MAC claim!",
        transform=ax.transAxes, fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FDEDEC", edgecolor=C_RED, linewidth=1.1),
    )
    ax.set_title("(a) Track 2 Audit: MomentMAC vs Equal-Energy TDMA")
    ax.set_xlabel("Per-User Channel SNR (dB)")
    ax.set_ylabel("Pooled PSNR (dB) across 237 Colliding Pairs")
    ax.set_xticks(snrs)
    ax.set_ylim(15.4, 21.6)
    ax.legend(fontsize=8.3, loc="lower right")

    # Panel B: Track 4 AliasBit vs RandomHash vs Killer Baseline Pure Continuous Latent Regression
    ax = axes[1]
    sw_map = {(s["B"], s["channel"], s["dataset"]): s["means"] for s in t4["sweeps"]}
    conds = [
        ((4, "awgn", "pooled"), "B=4 AWGN\n(CBR 1/384)"),
        ((6, "awgn", "pooled"), "B=6 AWGN\n(CBR 1/256)"),
        ((4, "rayleigh", "pooled"), "B=4 Rayleigh\n(CBR 1/384)"),
    ]
    x4 = np.arange(len(conds))
    w4 = 0.165
    m4_specs = [
        ("Digital_PAM_Index", "Uncoded Digital PAM Index", C_GRAY_LIGHT, "//"),
        ("AliasBit_JointFT", "AliasBit Posterior-Mean", C_BLUE_LIGHT, ".."),
        ("Pure_Analog_TokenPosterior_B_MAP", "All-Analog Token MAP", C_GREEN, "\\\\"),
        ("AliasBit_JointFT_MAP", "AliasBit JointFT MAP", C_BLUE_MAIN, ""),
        ("Pure_Continuous_Latent_B", "Pure Continuous Latent (Wins 54/54!)", C_RED, ""),
    ]
    for i, (mk, lbl, col, hat) in enumerate(m4_specs):
        vals = [sw_map[ck][mk]["psnr"] for ck, _ in conds]
        bs = ax.bar(x4 + (i - 2) * w4, vals, width=w4 * 0.92, color=col, edgecolor="black", linewidth=1.1, hatch=hat, label=lbl)
        for b, v in zip(bs, vals):
            if mk in ("Pure_Continuous_Latent_B", "AliasBit_JointFT_MAP", "Digital_PAM_Index"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold")

    ax.text(
        0.03, 0.96,
        "Falsification Verdict (105,468 Reconstructions):\n"
        "• Risk identity verified to 5.4e-15; beats RandomHash on VQ MSE\n"
        "• BUT single-scale discrete VQ bottleneck loses 2.0~2.8 dB RGB PSNR\n"
        "  to Pure Continuous Regression in 54/54 cells!",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FDEDEC", edgecolor=C_RED, linewidth=1.1),
    )
    ax.set_title("(b) Track 4 Audit: AliasBit Hybrid VQ vs Continuous Latent JSCC")
    ax.set_ylabel("Pooled RGB PSNR (dB)")
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, lbl in conds])
    ax.set_ylim(11.0, 17.5)
    ax.legend(fontsize=8.0, loc="lower right")

    fig.suptitle("No-Mercy Reviewer Falsification Audit — Avoiding Dead-End Directions Before Manuscript Investment", fontsize=13.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig3_falsification_audit_mac_and_aliasbit")


if __name__ == "__main__":
    plot_fig1_vecflow()
    plot_fig2_codecpilot()
    plot_fig3_falsifications()
