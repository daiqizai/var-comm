#!/usr/bin/env python3
"""
Publication-grade 2x2 explanatory figure for Round 46 (R46-C1 Remediation + R46-V0 CPU Codebook Geometry):
  Panel A: Corrected R28 3-Way kappa3 Decomposition on ALOI-CALIB L2 (fixed_beta1 = {1:b1,2:b1,3:b1}, 0.0 singleton diff)
  Panel B: Truly Object-Disjoint 50/50 Validation on ALOI-CALIB L2 at w=0.20 (Independent Betas; 4/4 Pass on Pair 110)
  Panel C: Hardened Two-Phase Host-PID External GPU Monitor Trajectory (1,397/1,397 Positive, 0 UNKNOWN, Peak 5,878 MiB)
  Panel D: Auxiliary R46-V0 Frozen VAR-d16 Codebook Geometry & BPSK/AWGN Hard-vs-MMSE Additive Decomposition (0.0 GPU-min)
"""
import csv
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#4E9F50",
    "red_strong": "#B64342",
    "teal": "#2B8A93",
    "violet": "#8A4B8C",
    "neutral": "#6B7280",
    "light_gray": "#E5E7EB",
    "dark": "#1F2933",
    "amber": "#C97A16",
}

WT = Path(__file__).resolve().parents[3]
EXP_C1 = WT / "experiments/R46-C1_aloi_calib_remediation_lock"
EXP_V0 = WT / "experiments/R46-V0_var_codebook_geometry_cpu"
OUT_DIR = WT / "rounds/R46/summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with Path(path).open("r", newline="") as f:
        return list(csv.DictReader(f))


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    gates = json.loads((EXP_C1 / "r46_gate_a_b_c.json").read_text())
    s50_rows = load_csv(EXP_C1 / "r46_aloi_calib_50_50_sensitivity.csv")
    mon_lines = [json.loads(ln) for ln in (EXP_C1 / "external_device_monitor.jsonl").read_text().splitlines() if ln.strip()]
    rec_lines = [json.loads(ln) for ln in (EXP_C1 / "supervisor_receipts.jsonl").read_text().splitlines() if ln.strip()]
    awgn_rows = load_csv(EXP_V0 / "r46_v0_awgn_hard_vs_mmse.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    plt.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.075, wspace=0.24, hspace=0.36)
    fig.suptitle(
        "Round 46: Remediated ALOI-CALIB Verification (fixed_beta1 = b1, 0.0 Replay Err) & VAR-d16 Codebook Geometry",
        fontsize=13.5, fontweight="bold", color=PALETTE["dark"], y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A: Corrected R28 3-Way kappa3 Decomposition on ALOI-CALIB L2
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_ax(ax)
    gb = gates["gate_b"]["L2"]
    items = [
        ("Total\n$T$", gb["T"], gb["T_ci95"], PALETTE["blue_main"]),
        ("Ord. Rep.\n$R$", gb["R"], gb["R_ci95"], PALETTE["blue_secondary"]),
        ("Ord. Align\n$A$", gb["A"], gb["A_ci95"], PALETTE["teal"]),
        ("Ord. Calib\n$B$", gb["B"], gb["B_ci95"], PALETTE["amber"]),
        ("Rev. Calib\n$B'$", gb["B_prime"], gb["B_prime_ci95"], PALETTE["neutral"]),
        ("Rev. Align\n$A'$", gb["A_prime"], gb["A_prime_ci95"], PALETTE["green_3"]),
        ("Synergy\n$J=B'-B$", gb["J"], gb["J_ci95"], PALETTE["red_strong"]),
    ]
    xs = np.arange(len(items))
    vals = [it[1] for it in items]
    lo_err = [it[1] - it[2][0] for it in items]
    hi_err = [it[2][1] - it[1] for it in items]
    cols = [it[3] for it in items]

    bars = ax.bar(xs, vals, width=0.62, color=cols, alpha=0.90, edgecolor=PALETTE["dark"], linewidth=0.9)
    ax.errorbar(xs, vals, yerr=[lo_err, hi_err], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.4, capsize=4, capthick=1.2)
    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in items])
    ax.set_ylabel("Normalized $\\kappa_3$ Suppression Contribution")
    ax.set_title("A. Corrected R28 3-Way Decomposition (ALOI-CALIB L2, N=100)", pad=8, color=PALETTE["dark"])
    ax.set_ylim(-0.22, 0.55)

    for i, (v, hi_e, lo_e) in enumerate(zip(vals, hi_err, lo_err)):
        if v >= 0:
            ax.text(i, v + hi_e + 0.015, f"{v:+.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["dark"])
        else:
            ax.text(i, v - lo_e - 0.015, f"{v:+.3f}", ha="center", va="top", fontsize=8.6, fontweight="bold", color=PALETTE["red_strong"])

    ax.text(
        0.98, 0.97,
        "P0 fixed: max|u_fix − u_sub| = 0.000e+00 (108k checks)\n"
        "Pass: T, A, J (U95=−0.0005), |FA|−|C1|, 0_D, 0_I\n"
        "R & B pos. point, CI straddles 0 (SUPPRESSION_ONLY)",
        transform=ax.transAxes, va="top", ha="right", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
    )

    # ------------------------------------------------------------------
    # Panel B: True Object-Disjoint 50/50 Validation on ALOI-CALIB L2 (w=0.20)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_ax(ax)
    parts = [
        ("first50_to_last50", "First50\n→Last50"),
        ("last50_to_first50", "Last50\n→First50"),
        ("even50_to_odd50", "Even50\n→Odd50"),
        ("odd50_to_even50", "Odd50\n→Even50"),
    ]
    lookup = {(r["partition"], r["route_mode"], r["pair"], r["w"]): r for r in s50_rows}
    series_cfg = [
        ("refit_beta_fixed_FFCFFCC", "110", "Fixed FFCFFCC (110) [4/4 L95>0]", PALETTE["blue_main"], -0.24),
        ("refit_beta_and_route_on_cal50", "110", "Refit Route (110) [4/4 L95>0]", PALETTE["teal"], 0.0),
        ("refit_beta_and_route_on_cal50", "101", "Refit Route (101) [Sens., 3/4]", PALETTE["red_strong"], +0.24),
    ]
    x_p = np.arange(len(parts))
    for rmode, pair, label, col, dx in series_cfg:
        pts, lo_e, hi_e = [], [], []
        for pk, _ in parts:
            r = lookup[(pk, rmode, pair, "0.2")]
            v = float(r["Full_minus_Static_nat"]) * 1e3
            lo = float(r["Full_ci95_lo"]) * 1e3
            hi = float(r["Full_ci95_hi"]) * 1e3
            pts.append(v)
            lo_e.append(v - lo)
            hi_e.append(hi - v)
        ax.bar(x_p + dx, pts, width=0.22, color=col, alpha=0.88, edgecolor=PALETTE["dark"], linewidth=0.8, label=label)
        ax.errorbar(x_p + dx, pts, yerr=[lo_e, hi_e], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=3)

    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.0)
    ax.set_xticks(x_p)
    ax.set_xticklabels([lbl for _, lbl in parts])
    ax.set_ylabel("Held-Out Full − Static (×10⁻³ nat, 95% CI)")
    ax.set_title("B. Object-Disjoint 50/50 Split (L2, w=0.20, Indep. Betas)", pad=8, color=PALETTE["dark"])
    ax.set_ylim(-10.5, 25.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.text(
        0.98, 0.04,
        "Full−Six L95>0 on 8/8 (110) splits\n101 sensitivity straddles 0 on Last50→First50",
        transform=ax.transAxes, va="bottom", ha="right", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=0.8),
    )

    # ------------------------------------------------------------------
    # Panel C: Hardened Two-Phase Host-PID External GPU Monitor Trajectory
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_ax(ax)
    t_mon = np.array([m["t_query_end"] for m in mon_lines], dtype=np.float64)
    v_mon = np.array([float(m["gpu_mib"]) for m in mon_lines], dtype=np.float64)
    r_spike = next(r for r in rec_lines if r["event"] == "HOST_PID_SPIKE_DETECTED")
    r_free = next(r for r in rec_lines if r["event"] == "HOST_PID_BOUND_VERIFIED")
    t_sp, v_sp = r_spike["mono_s"], r_spike["payload"]["spike_gpu_mib"]
    t_fr, v_fr = r_free["mono_s"], r_free["payload"]["free_gpu_mib"]

    ax.plot(t_mon, v_mon, color=PALETTE["blue_main"], linewidth=1.6, label="External nvidia-smi PID 454636 (1,397/1,397 pos.)")
    ax.fill_between(t_mon, 0, v_mon, color=PALETTE["blue_secondary"], alpha=0.14)
    ax.plot([t_sp, t_fr], [v_sp, v_fr], color=PALETTE["amber"], linewidth=2.0, linestyle="-", marker="o", markersize=5, label="Verified 2-Phase Handshake (1182→414 = −768 MiB)")
    ax.axhline(16384.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.4, label="Hard VRAM Ceiling (16,384 MiB)")
    ax.axhline(5878.0, color=PALETTE["teal"], linestyle=":", linewidth=1.2, label="Observed External Peak (5,878 MiB)")

    ax.set_xlabel("Supervisor Elapsed Time (s)")
    ax.set_ylabel("Host-PID GPU Memory (MiB)")
    ax.set_title("C. Hardened External GPU Monitor (0 UNKNOWN, Max Gap 2.73 s)", pad=8, color=PALETTE["dark"])
    ax.set_xlim(0, 920)
    ax.set_ylim(0, 18200)
    ax.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.annotate(
        "Phase A/B Handshake\n−768 MiB verified",
        xy=(t_fr, v_fr), xytext=(245, 2050),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.3),
        fontsize=8.3, fontweight="bold", color=PALETTE["amber"],
    )
    ax.text(
        0.02, 0.77,
        "14.82 GPU-min (cap 20.0) | 7,200 single-read PNGs\n0 ALOI-CONFIRM opens | Post-exit snap verified",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=0.8),
    )

    # ------------------------------------------------------------------
    # Panel D: R46-V0 Frozen VAR-d16 BPSK/AWGN Hard-vs-MMSE + Index Geometry
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_ax(ax)
    snrs = sorted(set(float(r["snr_db"]) for r in awgn_rows))
    aw_map = {(r["assignment"], float(r["snr_db"])): r for r in awgn_rows}

    curves = [
        ("native_0_4095", "mse_hard", "Hard Native (99.8% of random)", PALETTE["red_strong"], "-", "o"),
        ("pca_tree_2opt", "mse_hard", "Hard PCA-2opt (0 extra bits, −18.3% d1²)", PALETTE["amber"], "--", "s"),
        ("native_0_4095", "mse_mmse_emp", "Bayesian MMSE Native (Emp. S6 Prior)", PALETTE["blue_secondary"], "-.", "^"),
        ("pca_tree_2opt", "mse_mmse_emp", "Bayesian MMSE + PCA-2opt (−50.1% @0 dB)", PALETTE["blue_main"], "-", "D"),
    ]
    for asgn, col_k, label, col, ls, mk in curves:
        ys = [float(aw_map[(asgn, s)][col_k]) for s in snrs]
        ax.plot(snrs, ys, color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=2.0, label=label)

    ax.set_xlabel("Channel SNR $E_b/N_0$ (dB, BPSK/AWGN, 12 uses/token)")
    ax.set_ylabel("Scale-6 Codebook Embedding MSE")
    ax.set_title("D. Aux. R46-V0: VAR-d16 Index Geometry + Soft MMSE (0 GPU-min)", pad=8, color=PALETTE["dark"])
    ax.set_xlim(-4.3, 8.3)
    ax.set_ylim(-0.02, 1.18)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.annotate(
        "Complementary: −11.7% on\ntop of MMSE at 0 dB\n(common-src −17.5% @+4 dB)",
        xy=(0.0, float(aw_map[("pca_tree_2opt", 0.0)]["mse_mmse_emp"])),
        xytext=(1.45, 0.56),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.2),
        fontsize=8.0, fontweight="bold", color=PALETTE["blue_main"],
    )
    ax.text(
        0.02, 0.05,
        "Scale-6 marginal H = 11.80 b/tok (1.64% redundancy only)\n→ 432-use FEC needs AR cond. prior or payload cut",
        transform=ax.transAxes, va="bottom", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
    )

    out_png = OUT_DIR / "fig_R46_most_explanatory.png"
    out_pdf = OUT_DIR / "fig_R46_most_explanatory.pdf"
    fig.savefig(str(out_png), dpi=300)
    fig.savefig(str(out_pdf))
    plt.close(fig)
    print(f"SAVED: {out_png} ({out_png.stat().st_size} B) & {out_pdf} ({out_pdf.stat().st_size} B)")


if __name__ == "__main__":
    main()
