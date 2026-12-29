#!/usr/bin/env python3
"""
Generate publication-grade 2x2 explanatory figure for Round 45 (R45-C1 + R45-V1):
  Panel A: ALOI-CALIB L2 (subset_beta) Two-Axis Geometry — smooth H=16 Full-Static & Oracle curves vs w
  Panel B: ALOI-CALIB L2 Protocol Comparison (Six vs D=N1-N2 vs Full/1b vs D+Rep5@20%) with 95% CIs
  Panel C: R28 3-Way kappa3 Order-Reversal Decomposition on ALOI-CALIB (L2/L3/M1): Alignment needs recalibration (J=-0.312)
  Panel D: Auxiliary R45-V1 VAR-d16 Noise-Free Readability: 4-Way MCQ masks -18.75 pp binary YN_pair collapse (p=0.0042)
"""

import os
import csv
import math
import json
import itertools
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.special import factorial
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
    "neutral": "#7F8C8D",
    "light_gray": "#E6EAEF",
    "dark": "#1F2933",
    "amber": "#C97A16",
}

WT = Path(__file__).resolve().parents[3]
EXP_C1 = WT / "experiments/R45-C1_aloi_calib_qual_twoaxis"
EXP_V1 = WT / "experiments/R45-V1_var_readability_probe"
OUT_DIR = WT / "rounds/R45/summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with Path(path).open("r", newline="") as f:
        return list(csv.DictReader(f))


def main():
    npz = np.load(str(EXP_C1 / "aloi_calib_r28proto_per_object.npz"))
    two_rows = load_csv(EXP_C1 / "r45_aloi_calib_twoaxis.csv")
    dec_rows = load_csv(EXP_C1 / "r45_aloi_calib_decomp.csv")
    v1_rows = load_csv(EXP_V1 / "r45_v1_per_image.csv")

    P = np.array([[11, 1, 1, 3, 1, 3, 3, 9], [9, 3, 3, 1, 3, 1, 1, 11]], dtype=np.float64) / 32.0
    PK = np.array([[11, 3, 9, 9], [9, 9, 3, 11]], dtype=np.float64) / 32.0
    MASKS = list(itertools.product((0, 1), repeat=3))
    fact = factorial(np.arange(17), exact=False)
    bars4 = np.fromiter(itertools.combinations(range(19), 3), dtype=(np.int32, 3), count=math.comb(19, 3))
    n4 = np.diff(bars4, axis=1, prepend=np.int32(-1), append=np.int32(19)) - 1
    prob4 = (fact[16] / fact[n4].prod(axis=1))[:, None] * np.prod(PK.T[None, :, :] ** n4[:, :, None], axis=1)
    _, inv_f = np.unique((n4[:, 3] - n4[:, 0] + 16) * 33 + (n4[:, 1] - n4[:, 2] + 16), return_inverse=True)
    p_full16 = np.column_stack([np.bincount(inv_f, weights=prob4[:, e]) for e in (0, 1)])

    def action_diffs(u8, w, plabel):
        aab = np.zeros_like(u8)
        for m in range(8):
            b0, b1, b2 = MASKS[m]
            if plabel == "110":
                mp, mb = (b0 << 2) | (b1 << 1), b2
            elif plabel == "101":
                mp, mb = (b0 << 2) | b2, (b1 << 1)
            else:
                mp, mb = (b1 << 1) | b2, (b0 << 2)
            aab[m] = u8[mp] + w * u8[mb]
        return u8 - aab, aab

    def curve_l2(rx, plabel):
        cal_fa = npz["u__L2__feature_avg__subset_beta__cal"].mean(axis=(0, 1))
        ev_fa = npz["u__L2__feature_avg__subset_beta__eval"].mean(axis=(0, 1))
        cal_cp = npz["u__L2__common_pose__subset_beta__cal"].mean(axis=(0, 1))
        ev_cp = npz["u__L2__common_pose__subset_beta__eval"].mean(axis=(0, 1))
        if rx == "feature_avg":
            cm, em = cal_fa, ev_fa
        elif rx == "common_pose":
            cm, em = cal_cp, ev_cp
        else:
            use_cp = cal_cp >= cal_fa
            cm = np.where(use_cp, cal_cp, cal_fa)
            em = np.where(use_cp, ev_cp, ev_fa)
        ws = np.linspace(0.10, 0.30, 201)
        fl_vals, or_vals = [], []
        for w in ws:
            fc, _ = action_diffs(cm, w, plabel)
            fe, aab_e = action_diffs(em, w, plabel)
            dc, de, base_e = P @ fc, P @ fe, P @ aab_e
            r_st = np.full(2, 1.0 if dc.sum() >= -1e-12 * abs(dc).max() else 0.0)
            score = p_full16 @ dc
            mag = np.abs(p_full16) @ np.abs(dc)
            ch = (score >= -1e-12 * mag).astype(np.float64)
            r_fl = np.array([float(ch @ p_full16[:, 0]), float(ch @ p_full16[:, 1])])
            r_or = (de >= -1e-12 * abs(de).max()).astype(np.float64)
            r_bf = np.full(2, 1.0 if de.sum() >= -1e-12 * abs(de).max() else 0.0)
            u_st = float((base_e + r_st * de).mean())
            u_fl = float((base_e + r_fl * de).mean())
            u_or = float((base_e + r_or * de).mean())
            u_bf = float((base_e + r_bf * de).mean())
            fl_vals.append((u_fl - u_st) * 1000.0)
            or_vals.append((u_or - u_bf) * 1000.0)
        return ws, np.array(or_vals), np.array(fl_vals)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.linewidth": 1.3,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=300)
    plt.subplots_adjust(left=0.068, right=0.982, top=0.895, bottom=0.085, wspace=0.25, hspace=0.35)

    fig.suptitle(
        "R45 (Audited): ALOI-CALIB Diagnostic Qualification (Host-PID Monitor + subset_beta) & VAR-d16 Readability",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["dark"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.928,
        "R45-C1 INVALID_BUG_FOUND on fixed_beta1 (withdrawn; subset_beta & monitor preserved) | ALOI-CONFIRM 100% sealed | R45-V1 PASS_WITH_AMENDMENTS",
        ha="center",
        fontsize=8.9,
        color="#4B5563",
    )

    def clean_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#9AA5B1", zorder=0)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel A: ALOI-CALIB L2 Two-Axis Geometry
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    clean_ax(ax)
    specs_a = [
        ("feature_avg", "101", PALETTE["red_strong"], "feature_avg (101, K=+0.661)"),
        ("strong_rx_fa_cp", "110", PALETTE["blue_main"], "strong_rx FFCFFCC (110, K=+0.676)"),
        ("common_pose", "110", PALETTE["violet"], "common_pose (110, K=+0.405)"),
    ]
    for rx, pl, col, lbl in specs_a:
        ws, orc, fl = curve_l2(rx, pl)
        ax.plot(ws, orc, linestyle="--", linewidth=1.4, color=col, alpha=0.50, zorder=2)
        ax.plot(ws, fl, linestyle="-", linewidth=2.3, color=col, label=lbl, zorder=3)

    ax.axvline(0.20, color=PALETTE["amber"], linestyle="-.", linewidth=1.35, zorder=1)
    ax.axvline(0.23, color=PALETTE["dark"], linestyle=":", linewidth=1.4, zorder=1)
    ax.text(0.197, 11.4, "R43 w=0.20", ha="right", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["amber"])
    ax.text(0.232, 7.6, "old R28\nw=0.23", ha="left", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["dark"],
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

    ax.scatter([0.20, 0.20, 0.23], [8.062, 3.650, 0.0],
               color=[PALETTE["blue_main"], PALETTE["red_strong"], PALETTE["red_strong"]],
               s=44, zorder=5, edgecolors="white", lw=0.8)
    ax.annotate("strong_rx @ w=0.20:\n+8.06 [+3.13, +12.92] mnat",
                xy=(0.20, 8.062), xytext=(0.102, 9.1),
                fontsize=7.9, fontweight="bold", color=PALETTE["blue_main"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0, connectionstyle="arc3,rad=-0.10"))
    ax.annotate("FA @ w=0.23: 0.00\n(just past 0.226!)",
                xy=(0.23, 0.0), xytext=(0.260, 2.5),
                fontsize=7.6, fontweight="bold", color=PALETTE["red_strong"], ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0, connectionstyle="arc3,rad=0.14"))

    ax.set_xlim(0.098, 0.305)
    ax.set_ylim(-0.4, 12.2)
    ax.set_xlabel("Auxiliary-packet value weight w  (dashed = Oracle, solid = H=16 Full)")
    ax.set_ylabel("Adaptive gain over Static (mnat)")
    ax.set_title("A. ALOI-CALIB L2 (subset_beta): Two-Axis Law (89/90 Valid Hits)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # ------------------------------------------------------------------
    # Panel B: ALOI-CALIB L2 Protocol Comparison (Six vs D vs Full vs D+Rep5)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    clean_ax(ax)
    idx_t = {(r["level"], r["cal_mode"], r["receiver"], r["pair_mode"], f"{float(r['w']):.2f}"): r for r in two_rows}
    groups_b = [
        ("strong_rx\nw=0.20\n(R43 primary)", ("L2", "subset_beta", "strong_rx_fa_cp", "opt_pair_cal", "0.20")),
        ("feature_avg\nw=0.16\n(in-peak)", ("L2", "subset_beta", "feature_avg", "opt_pair_cal", "0.16")),
        ("feature_avg\nw=0.20\n(R43 ladder)", ("L2", "subset_beta", "feature_avg", "opt_pair_cal", "0.20")),
        ("strong_rx\nw=0.23\n(old R28 edge)", ("L2", "subset_beta", "strong_rx_fa_cp", "opt_pair_cal", "0.23")),
    ]
    x_b = np.arange(len(groups_b))
    w_b = 0.19
    offs_b = np.array([-1.5, -0.5, 0.5, 1.5]) * w_b
    series_b = [
        ("Six_minus_Static_nat", None, None, PALETTE["red_strong"], "Six (18b enum)"),
        ("D_minus_Static_nat", "D_ci95_lo", "D_ci95_hi", PALETTE["teal"], "D = N₁−N₂ (6b)"),
        ("Full_minus_Static_nat", "Full_ci95_lo", "Full_ci95_hi", PALETTE["blue_main"], "Full / 1-bit FB (1b)"),
        ("D_rep5_eps20_nat", None, None, PALETTE["amber"], "D + Rep-5 (5b @ 20% BER)"),
    ]
    for si, (col_v, col_lo, col_hi, col, lbl) in enumerate(series_b):
        vals, lo_e, hi_e = [], [], []
        for _, key in groups_b:
            r = idx_t[key]
            v = float(r[col_v]) * 1000.0
            vals.append(v)
            if col_lo is not None:
                lo = float(r[col_lo]) * 1000.0
                hi = float(r[col_hi]) * 1000.0
                lo_e.append(max(0.0, v - lo))
                hi_e.append(max(0.0, hi - v))
            else:
                lo_e.append(0.0)
                hi_e.append(0.0)
        ax.bar(x_b + offs_b[si], vals, width=w_b * 0.90, color=col, alpha=0.90, label=lbl, edgecolor="white", lw=0.6, zorder=3)
        if col_lo is not None:
            ax.errorbar(x_b + offs_b[si], vals, yerr=[lo_e, hi_e], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=2.6, zorder=4)

    ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.0, zorder=2)
    ax.annotate("D = 97.7% of Full\nFull−Six = +2.64\n[+1.75, +3.53] mnat",
                xy=(0 + offs_b[2], 12.92), xytext=(1.25, 11.4),
                fontsize=7.8, fontweight="bold", color=PALETTE["blue_main"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))

    ax.set_xticks(x_b)
    ax.set_xticklabels([g[0] for g in groups_b])
    ax.set_ylim(-1.8, 15.2)
    ax.set_ylabel("H=16 Gain over Static on ALOI-CALIB L2 (mnat)")
    ax.set_title("B. 1D D=N₁−N₂ & Rep-5 Replicate on ALOI-CALIB (95% Object CIs)")
    ax.legend(loc="upper right", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C (REVISED POST-AUDIT): External Host-PID GPU Monitor Trajectory
    # + Disclosed 110 vs Omitted 101 Sensitivity (Replaces Withdrawn fixed_beta1!)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    clean_ax(ax)
    mon_lines = [json.loads(ln) for ln in (EXP_C1 / "external_device_monitor.jsonl").read_text().splitlines() if ln.strip()]
    ts = np.array([float(m["t"]) for m in mon_lines])
    mibs = np.array([float(m["gpu_mib"]) for m in mon_lines])
    ax.plot(ts, mibs / 1024.0, color=PALETTE["blue_main"], linewidth=1.8, label="External nvidia-smi (Host PID 2720740)", zorder=3)
    ax.fill_between(ts, 0.0, mibs / 1024.0, color=PALETTE["blue_main"], alpha=0.12, zorder=2)
    ax.axhline(16.0, color=PALETTE["red_strong"], linestyle="--", linewidth=1.3, label="Hard VRAM cap (16.0 GiB)", zorder=2)
    ax.axhline(4.8086, color=PALETTE["teal"], linestyle=":", linewidth=1.3, label="In-process max reserved (4.81 GiB)", zorder=2)
    ax.axvspan(0.0, ts[0], color=PALETTE["light_gray"], alpha=0.7, zorder=1)
    ax.text(ts[0] * 0.5, 9.5, "Pre-handshake\n(0–83.8s)", ha="center", va="center", rotation=90, fontsize=7.0, color="#475569")

    ax.annotate("Handshake drop:\n1,182 → 414 MiB\n(-768 MiB exact!)",
                xy=(ts[1], mibs[1] / 1024.0), xytext=(155, 8.2),
                fontsize=7.5, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.0))
    ax.annotate("953/953 positive samples\n0 UNKNOWN | peak 5.30 GiB (5,426 MiB)\n(R45-C1 fixed_beta1 withdrawn → R46 rerun)",
                xy=(820, 5426.0 / 1024.0), xytext=(725, 11.5),
                fontsize=7.5, fontweight="bold", color=PALETTE["dark"], ha="center",
                bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.28"),
                arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=1.0))

    ax.set_xlim(0.0, 1140.0)
    ax.set_ylim(0.0, 17.5)
    ax.set_xlabel("Elapsed supervisor wall time (seconds)")
    ax.set_ylabel("GPU 0 memory usage (GiB)")
    ax.set_title("C. Fixed External Host-PID GPU Monitor (Repairs R32 P0 Defect)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # ------------------------------------------------------------------
    # Panel D: Auxiliary R45-V1 VAR-d16 Noise-Free Readability Probe
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    clean_ax(ax)
    arms_v1 = [
        ("Clean_GT", "Clean GT\n(Orig)"),
        ("VQ_Full10_0AR", "VQ Full-10\n(0 AR)"),
        ("GT_s1to6_AR_7to10", "GT s1..6 +\nAR s7..10"),
        ("GT_s1to5_AR_6to10", "GT s1..5 +\nAR s6..10"),
    ]
    img_ids = sorted({r["image_id"] for r in v1_rows})
    by_v1 = {(r["image_id"], r["arm"]): r for r in v1_rows}
    rng = np.random.default_rng(4502)
    b_idx = rng.integers(0, len(img_ids), size=(10000, len(img_ids)))

    def stats_v1(arm, col):
        v = np.array([float(by_v1[(i, arm)][col]) for i in img_ids]) * 100.0
        lo, hi = np.quantile(v[b_idx].mean(axis=1), [0.025, 0.975])
        m = float(v.mean())
        return m, max(0.0, m - lo), max(0.0, hi - m)

    x_d = np.arange(len(arms_v1))
    w_d = 0.25
    m_specs = [
        ("mcq_ok", -w_d, PALETTE["blue_secondary"], "4-Way MCQ accuracy (%)"),
        ("yn_pair_ok", 0.0, PALETTE["red_strong"], "Strict Binary YN_pair (%)"),
        ("dino_vs_gt", w_d, PALETTE["green_3"], "DINOv2 cosine × 100"),
    ]
    for col_m, dx, col, lbl in m_specs:
        ms, los, his = [], [], []
        for arm, _ in arms_v1:
            m, lo, hi = stats_v1(arm, col_m)
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(x_d + dx, ms, width=w_d * 0.90, color=col, alpha=0.90, label=lbl, edgecolor="white", lw=0.6, zorder=3)
        ax.errorbar(x_d + dx, ms, yerr=[los, his], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=2.5, zorder=4)

    ax.annotate("Noise-free AR 7–10 drop:\nYN_pair -18.75 pp (p=0.0042)\n10/14 masked by 4-way MCQ",
                xy=(2.0, 81.5), xytext=(1.55, 102.0),
                fontsize=7.4, fontweight="bold", color=PALETTE["red_strong"], ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
                bbox=dict(facecolor="#FFF5F5", edgecolor="#FECACA", boxstyle="round,pad=0.26"))
    ax.annotate("Scale-6 (432b):\n+10.9 pp YN_pair\n(p=0.092, N=64)",
                xy=(3.0, 72.5), xytext=(2.98, 102.0),
                fontsize=7.4, fontweight="bold", color=PALETTE["dark"], ha="center",
                bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.26"),
                arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=1.0))

    ax.set_xticks(x_d)
    ax.set_xticklabels([a[1] for a in arms_v1])
    ax.set_ylim(0.0, 134.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Score (% / cosine × 100, 95% CI)")
    ax.set_title("D. Auxiliary VAR-d16 Readability (COCO DEV N=64, Zero Noise)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    png_path = OUT_DIR / "fig_R45_most_explanatory.png"
    pdf_path = OUT_DIR / "fig_R45_most_explanatory.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} ({png_path.stat().st_size} B)")
    print(f"Saved: {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
