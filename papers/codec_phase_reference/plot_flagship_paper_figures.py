#!/usr/bin/env python3
"""Generate the 5-part publication-ready flagship paper figure suite for:
'When Can a Frozen Neural Codec Serve as a Phase Reference?
 Ambiguity and Precision in Blind Deep JSCC Synchronization'

Matches Section 11 ('论文主图与写作顺序: 1.现象 -> 2.原因 -> 3.机制 -> 4.预测 -> 5.价值')
of tracks/track5_codecpilot_clincher/phase_analysis/README.md and follows
scientific-figure-making conventions (semantic palette, print-safe black edges
& hatches, dynamic y-limits, dedicated/clean legends, vector PDF + 300-DPI PNG).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
RES = LAB / "results"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path("/root/.liulu-isolated/home/.gemini/antigravity/brain/b278e8c7-b85b-44f2-a10d-48f7a0502c2e")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Semantic palette aligned with scientific-figure-making
C_BLUE_DARK = "#0F4D92"
C_BLUE_MAIN = "#2874A6"
C_BLUE_LIGHT = "#5DADE2"
C_GREEN = "#1E8449"
C_GREEN_LIGHT = "#8BCF8B"
C_RED = "#B64342"
C_RED_LIGHT = "#E9A6A1"
C_ORANGE = "#D35400"
C_TEAL = "#42949E"
C_VIOLET = "#9A4D8E"
C_GOLD = "#B7950B"
C_GRAY_DARK = "#4D5656"
C_GRAY_LIGHT = "#CFCECE"


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG / f"{stem}.pdf"
    png_p = FIG / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copy2(png_p, ARTIFACT_DIR / png_p.name)
    print(f"[Saved] {pdf_p} & {png_p}")


def _decode_fig1_visual_examples(r2a: dict) -> dict:
    """Decode two real COCO 4 dB frames on GPU through frozen SwinJSCC:
    - A typical successful frame (coarse <45 deg -> 12-step Adam <10 deg)
    - A coarse wrong-direction frame (COCO 4 dB idx 0, Delta = +0.0077 > 0,
      where 0123 coarse + Adam stays trapped, while RevisitFlip2 rescues it).
    """
    sys.path.insert(0, str(LAB / "src"))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(LAB / "tracks/track5_codecpilot_clincher"))
    import torch
    from protocol import SWIN_DATA, inputs, load, unpack, rotate, CACHE
    from common_protocol import load_official_swinjscc, swinjscc_decode

    data = load(SWIN_DATA / "coco.pt")
    r, s, phi, _ = inputs("coco", 4, data, False)
    rgb_gt = data["rgb"].cuda().float() / 255.0
    old = load(CACHE / "A-coco-4.pt")
    est_coarse_0123 = old["coarse"].cuda()
    est_adam_0123 = old["phase"].cuda()

    # First 200 entries in r2a["audit"] are coco 4 dB
    err_rev_rad = torch.tensor(r2a["audit"]["err_rad"]["CodecPilot_RevisitFlip2"][:200], device="cuda", dtype=phi.dtype)
    est_rev = (phi + err_rev_rad) % (2.0 * math.pi)

    def wrap_deg(e_rad: torch.Tensor) -> np.ndarray:
        w = torch.atan2(torch.sin(e_rad), torch.cos(e_rad)).abs() * (180.0 / math.pi)
        return w.detach().cpu().numpy()

    err_c = wrap_deg(est_coarse_0123 - phi)
    err_a = wrap_deg(est_adam_0123 - phi)
    err_r = wrap_deg(est_rev - phi)

    # Pick a clean typical success index where coarse max error is ~20-35 deg (visible tint/blur)
    # and Adam brings all 4 blocks < 5 deg with high PSNR
    succ_idx = 1
    best_gain = -1.0
    model, channels = load_official_swinjscc(256)
    for cand in range(40):
        if err_c[cand].max() < 42.0 and err_c[cand].max() > 18.0 and err_a[cand].max() < 6.0:
            with torch.no_grad():
                rc = swinjscc_decode(model, channels, unpack(rotate(r[cand:cand+1], -est_coarse_0123[cand:cand+1])), s[cand:cand+1], 256, 4, 1)
                ra = swinjscc_decode(model, channels, unpack(rotate(r[cand:cand+1], -est_adam_0123[cand:cand+1])), s[cand:cand+1], 256, 4, 1)
                gt = rgb_gt[cand:cand+1].cuda()
                pc = -10.0 * (gt - rc).square().mean().log10().item()
                pa = -10.0 * (gt - ra).square().mean().log10().item()
                if pa > 25.0 and (pa - pc) > best_gain:
                    best_gain = pa - pc
                    succ_idx = cand

    fail_idx = 0  # COCO 4 dB idx 0 (Delta = +0.00766 > 0, classic early-step wrong direction)

    out = {}
    for tag, idx in [("success", succ_idx), ("wrong_dir", fail_idx)]:
        gt = rgb_gt[idx:idx+1].cuda()
        angles_map = {
            "coarse": est_coarse_0123[idx:idx+1],
            "adam": est_adam_0123[idx:idx+1],
            "revisit": est_rev[idx:idx+1],
            "oracle": phi[idx:idx+1],
        }
        imgs = {}
        for k, ang in angles_map.items():
            with torch.no_grad():
                rec = swinjscc_decode(model, channels, unpack(rotate(r[idx:idx+1], -ang)), s[idx:idx+1], 256, 4, 1)
                psnr = -10.0 * (gt - rec).square().mean().clamp_min(1e-12).log10().item()
                edeg = wrap_deg(ang - phi[idx:idx+1])[0]
            imgs[k] = {
                "rgb": rec[0].permute(1, 2, 0).detach().cpu().clamp(0, 1).numpy(),
                "psnr": psnr,
                "max_deg": float(edeg.max()),
                "degs": [float(x) for x in edeg],
            }
        out[tag] = {"index": idx, "stages": imgs}
    return out


def plot_fig1_phenomenon_and_order(r1: dict, r2a: dict) -> None:
    vis = _decode_fig1_visual_examples(r2a)

    fig = plt.figure(figsize=(19.8, 6.2))
    gs_main = GridSpec(1, 2, figure=fig, width_ratios=[4.0, 4.45], wspace=0.14)
    gs_left = gs_main[0].subgridspec(2, 4, hspace=0.34, wspace=0.10)
    gs_right = gs_main[1].subgridspec(1, 2, wspace=0.30)

    col_titles = [
        "8-PSK Coarse\n(0123, 29 evals)",
        "+ 12-Step Adam\n(from 0123)",
        "RevisitFlip2 + Adam\n(53 evals, Proposed)",
        "Known True Phase\n(Oracle CSI)",
    ]
    row_specs = [
        ("success", f"(a1) Typical Success (COCO 4dB #{vis['success']['index']})"),
        ("wrong_dir", f"(a2) Coarse Wrong-Dir (COCO 4dB #{vis['wrong_dir']['index']})"),
    ]
    stage_keys = ["coarse", "adam", "revisit", "oracle"]

    for r_i, (tag, row_lbl) in enumerate(row_specs):
        for c_i, sk in enumerate(stage_keys):
            ax = fig.add_subplot(gs_left[r_i, c_i])
            st = vis[tag]["stages"][sk]
            ax.imshow(st["rgb"])
            ax.set_xticks([])
            ax.set_yticks([])
            bad = st["max_deg"] >= 45.0
            border_col = C_RED if bad else (C_BLUE_DARK if sk == "revisit" else C_GREEN)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.2 if bad or sk == "revisit" else 1.2)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.4, fontweight="bold", pad=6)
            badge_col = "#FDEDEC" if bad else "#EBF5FB"
            txt_col = C_RED if bad else "#1B2631"
            ax.set_xlabel(
                f"{st['psnr']:.1f} dB | max|e|={st['max_deg']:.1f}°",
                fontsize=8.3, fontweight="bold", color=txt_col, labelpad=3,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=badge_col, edgecolor="none"),
            )
            if c_i == 0:
                ax.text(
                    -0.08, 0.5, "Success\n(94.9%)" if r_i == 0 else "Wrong-Dir\n(5.1%)",
                    transform=ax.transAxes, rotation=90, va="center", ha="right",
                    fontsize=9.2, fontweight="bold", color=C_GREEN if r_i == 0 else C_RED,
                )

    # Panel (b): Two-Stage Transition & Low-Cost Search Rescue Cascade (1,122 frames)
    ax_b = fig.add_subplot(gs_right[0, 0])
    methods_b = ["0123 + Adam\n(29 scores)", "+ Flip2\n(32 scores)", "+ Revisit\n(50 scores)", "+ RevisitFlip2\n(53 scores)"]
    ref_d = r1["refined_12step_adam"]
    keys_b = ["ord_0123", "ord_0123_flip2_32evals", "ord_0123_revisit_50evals", "ord_0123_flip2_revisit_53evals"]
    fail_pct = [(1.0 - ref_d[k]["all4_lt45"]) * 100.0 for k in keys_b]
    fine_pct = [ref_d[k]["all4_lt10"] * 100.0 for k in keys_b]
    halfturn_cnt = [sum(ref_d[k]["half_turn_by_physical_quadrant"]) for k in keys_b]

    xb = np.arange(len(methods_b))
    bars = ax_b.bar(
        xb, fail_pct, width=0.54,
        color=[C_RED, C_ORANGE, C_BLUE_LIGHT, C_BLUE_DARK],
        edgecolor="black", linewidth=1.2, hatch=["//", "..", "", ""],
    )
    for b, fp, ht, fn in zip(bars, fail_pct, halfturn_cnt, fine_pct):
        ax_b.text(
            b.get_x() + b.get_width() / 2, fp + 0.14,
            f"{fp:.2f}%\n({ht} ≥135°)\n<10°:{fn:.1f}%",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax_b.set_title("(b) Two-Stage Anomaly & Rescue (1,122 Frames)", pad=8, fontsize=10.5)
    ax_b.set_ylabel("Whole-Frame Failure Rate (Any Block ≥45°, %)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(methods_b, fontsize=8.4)
    ax_b.set_ylim(0, 8.6)

    trans_txt = (
        "Original 0123 → 12-Step Adam Transition:\n"
        "• Coarse Pass → Adam Pass: 1,065  |  Pass → Fail: 1\n"
        "• Coarse Fail → Adam Pass: 0      |  Fail → Fail: 56\n"
        "• 5.08% failed frames cause 93.1% of PSNR gap!\n"
        "• 54/56 (96.4%) have Δ>0 on 8⁴ grid (search misses)\n"
        "• RevisitFlip2: R=53, H=0 → 26.55 dB (Oracle 26.65)"
    )
    ax_b.text(
        0.98, 0.97, trans_txt, transform=ax_b.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF9E7", edgecolor=C_GOLD, linewidth=1.1),
    )

    # Panel (c): Causal Decomposition of [35, 26, 10, 0] Across 4 Balanced Cyclic Orders
    ax_c = fig.add_subplot(gs_right[0, 1])
    cyc = r1["cyclic_orders_coarse"]
    orders4 = ["ord_0123", "ord_1230", "ord_2301", "ord_3012"]
    default_0123 = np.array(cyc["ord_0123"]["bad_by_physical_quadrant_TL_TR_BL_BR"], dtype=float)
    step_mean = np.mean([cyc[o]["bad_by_search_step_0_1_2_3"] for o in orders4], axis=0)
    quad_mean = np.mean([cyc[o]["bad_by_physical_quadrant_TL_TR_BL_BR"] for o in orders4], axis=0)

    xc = np.arange(4)
    wc = 0.26
    b1 = ax_c.bar(xc - wc, default_0123, width=wc * 0.93, color=C_RED, edgecolor="black", linewidth=1.1, hatch="//",
                  label="Default 0123 (Confounded)")
    b2 = ax_c.bar(xc, step_mean, width=wc * 0.93, color=C_BLUE_DARK, edgecolor="black", linewidth=1.1,
                  label="Balanced Mean by Search Step 1..4")
    b3 = ax_c.bar(xc + wc, quad_mean, width=wc * 0.93, color=C_TEAL, edgecolor="black", linewidth=1.1, hatch="..",
                  label="Balanced Mean by Quadrant TL..BR")

    for bs in (b1, b2, b3):
        for b in bs:
            v = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.1f}" if bs != b1 else f"{int(v)}",
                      ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax_c.set_title("(c) Causal Split of [35, 26, 10, 0] Asymmetry", pad=8, fontsize=10.5)
    ax_c.set_ylabel("Failed Blocks ≥45° (per 1,122 Frames)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Step 1 /\nTL (Sky)", "Step 2 /\nTR (Sky)", "Step 3 /\nBL (Ground)", "Step 4 /\nBR (Ground)"], fontsize=8.4)
    ax_c.set_ylim(0, 52.0)
    ax_c.legend(fontsize=7.8, loc="upper right")
    ax_c.text(
        0.98, 0.72,
        "• Step-1 / Step-4 ratio = 6.9× (104 vs 15)\n  → Unaligned suffix interference dominates\n"
        "• Antithetic π-pair variance V_p/V = 0.332 < 0.5\n"
        "• Upper sky (TL 84, TR 65) > Lower (BR 24)",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#EBF5FB", edgecolor=C_BLUE_MAIN, linewidth=1.0),
    )

    fig.suptitle(
        "Figure 1 — Phenomenon & Search Asymmetry: Fine Local Precision Coexists with Early-Step Wrong-Direction Traps",
        fontsize=13.0, fontweight="bold", y=1.01,
    )
    _save(fig, "paper_fig1_phenomenon_and_order")


def plot_fig2_landscape_and_divergence(r2a: dict) -> None:
    lands = r2a["A4"]["landscapes"]
    L_pos = lands[0]  # COCO 4dB idx 0, Delta = +0.00766
    L_neg = lands[1]  # COCO 4dB idx 169, Delta = -0.00404
    curves = r2a["A4"]["curves"]
    div = r2a["A4"]["divergence"]

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.4))

    for p_i, (L, title_tag) in enumerate([
        (L_pos, "(a) Search-Miss Slice (COCO 4dB #0, Δ = +0.0077 > 0)"),
        (L_neg, "(b) Rare Score-Miss Slice (COCO 4dB #169, Δ = −0.0040 < 0)"),
    ]):
        ax = axes[p_i]
        axis_deg = np.array(L["axis_rad"]) * (180.0 / math.pi)
        # Use 'true' slice for idx 169 or 'initial' slice? Wait: let's plot 'true' slice for (b) and 'initial' vs 'true' clearly!
        # Actually 'true' slice has last two blocks aligned so 4D global minimum vs (0,0) is directly visible,
        # while 'initial' slice shows unaligned blocks 2,3 at 0! Let's check: for (a) initial.J shows why early step misses (0,0),
        # and for (b) true.J shows the genuine scoring miss even when blocks 2,3 are at truth!
        surf_key = "initial" if p_i == 0 else "true"
        Z = np.array(L[surf_key]["J"], dtype=float)
        im = ax.contourf(
            axis_deg, axis_deg, Z, levels=22, cmap="YlGnBu_r",
        )
        ax.contour(axis_deg, axis_deg, Z, levels=10, colors="black", linewidths=0.35, alpha=0.45)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Cycle Score J(a) = ||F(u) − u||²/n", fontsize=8.6)

        # Mark (0, 0) truth and (±180, ±180) half-turns
        ax.scatter([0], [0], marker="*", s=210, color="#FFD700", edgecolors="black", linewidths=1.2, zorder=8, label="True Phase (0°, 0°)")
        for sx in (-175, 175):
            for sy in (-175, 175):
                ax.scatter([sx], [sy], marker="X", s=65, color=C_RED, edgecolors="white", linewidths=0.6, zorder=6)

        # Overlay projected trajectory (wrapped to [-180, 180])
        pe = np.array(L["path_error_rad"]) * (180.0 / math.pi)
        pe = ((pe + 180.0) % 360.0) - 180.0
        # Indices in scan path: 0=init, 1..4=0123 forward, 5=Flip2, 6..8=210 revisit, 8..20=12 Adam steps
        # Note rows vary a0-phi0 (y) and cols vary a1-phi1 (x)! Wait: in report: "Rows vary a0-phi0 and columns vary a1-phi1".
        # contourf(X=cols=a1-phi1, Y=rows=a0-phi0, Z) puts col (block 1) on x-axis and row (block 0) on y-axis!
        x_tr, y_tr = pe[:, 1], pe[:, 0]
        ax.plot(x_tr[:5], y_tr[:5], "--o", color=C_RED, linewidth=1.8, markersize=5.5, zorder=7, label="0123 Greedy Path")
        ax.plot(x_tr[4:], y_tr[4:], "-s", color="#FFD700" if p_i == 0 else C_ORANGE,
                markeredgecolor="black", linewidth=1.9, markersize=4.8, zorder=7,
                label="RevisitFlip2 + Adam" if p_i == 0 else "Unrescued by J alone")

        mi, mj = L[surf_key]["minimum_ij"]
        ax.scatter([axis_deg[mj]], [axis_deg[mi]], marker="D", s=85, color="white", edgecolors="black", linewidths=1.3, zorder=9,
                   label="Slice Minimum")

        ax.set_title(title_tag, fontsize=10.4)
        ax.set_xlabel("Block 1 Phase Error a₁ − φ₁ (deg)")
        ax.set_ylabel("Block 0 Phase Error a₀ − φ₀ (deg)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.legend(fontsize=7.6, loc="lower left")

        if p_i == 0:
            ax.text(
                0.97, 0.97, "Unaligned a₂,₃ = 0 slice:\nEarly greedy scan lands\nin wrong quadrant, rescued\nafter blocks 2,3 align!",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.90, edgecolor=C_BLUE_DARK),
            )
        else:
            ax.text(
                0.97, 0.97,
                "Hyvärinen Score Correction J_corr:\n"
                "J + (2v/n) div F(u) rescues BOTH\n"
                "rare Δ<0 frames (54/56 → 56/56, H=0):\n"
                "• #169: Δ −0.0040 → +0.0060\n"
                "• #198: Δ −0.0036 → +0.0094",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF9E7", alpha=0.95, edgecolor=C_GOLD, linewidth=1.2),
            )

    # Panel (c): Signed Half-Turn Flip Margin vs Blind Wrong-Sign Rate
    ax_c = axes[2]
    specs_c = [
        ("Zero_Init_Prefix", "context_8", "8-Way Scan | Zero Neighbor Prefix", C_RED, "-s"),
        ("Random_Prefix", "context_8", "8-Way Scan | Random Neighbor Prefix", C_ORANGE, "--^"),
        ("Zero_Init_Prefix", "adam_0123", "Blind 0123 + Adam (vs Zero-Prefix Margin)", C_VIOLET, "-.D"),
        ("True_Prefix", "context_8", "8-Way Scan | True Neighbor Prefix (100% m_π>0)", C_GREEN, "-o"),
        ("Zero_Init_Prefix", "RevisitFlip2", "Blind RevisitFlip2 + Adam (0.00% Sign Err!)", C_BLUE_DARK, "-*"),
    ]
    for p_key, w_key, lbl, col, sty in specs_c:
        xs, ys = [], []
        for b in curves[p_key]["bins"]:
            if b["n"] >= 7 and b["mean_m_pi"] is not None:
                xs.append(b["mean_m_pi"])
                ys.append(b["wrong_sign"][w_key]["rate"] * 100.0)
        ax_c.plot(xs, ys, sty, color=col, linewidth=2.1, markersize=6.2, label=lbl)

    ax_c.axvline(0.0, color="black", linestyle=":", linewidth=1.4)
    ax_c.set_title("(c) Signed π-Flip Margin vs Wrong-Sign Error (4,488 Blocks)", fontsize=10.4)
    ax_c.set_xlabel("Signed Half-Turn Margin  m_π = J(T_b u) − J(u)")
    ax_c.set_ylabel("Block Wrong-Sign Rate (|e_b| ≥ 90°, %)")
    ax_c.set_xlim(-0.032, 0.115)
    ax_c.set_ylim(-2.5, 103.0)
    ax_c.legend(fontsize=7.7, loc="upper right")
    ax_c.text(
        0.97, 0.50,
        "Exact Orthogonal Identity (err ≤ 1.3e-7):\n"
        "J(Tu) − J(u) = −(4/n)⟨F₊(u) − u, F₋(u)⟩\n"
        "• True prefix: 4,488 / 4,488 (100%) m_π > 0!\n"
        "• Zero prefix m_π < 0: 82.4% wrong sign\n"
        "• Zero prefix m_π ≥ 0: 0.88% wrong sign",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#EBF5FB", edgecolor=C_BLUE_MAIN, linewidth=1.0),
    )

    fig.suptitle(
        "Figure 2 — Landscape & Score Diagnosis: Search Traps (96.4%) vs Rare Tweedie-Divergence Score Flips (3.6%)",
        fontsize=13.0, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "paper_fig2_landscape_and_divergence")


def plot_fig3_mechanism_and_symmetry(r2a: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.3))

    # Panel (a): Hidden Fixed Template Null Hypothesis Falsification (28x-57x below Fisher threshold)
    ax_a = axes[0]
    tp = r2a["A2"]["template_power"]
    snrs = ["4", "7", "10"]
    x_a = np.arange(len(snrs))
    w_a = 0.16
    fisher_min = [2.07, 1.52, 0.76]  # From Section 5.3.1 Fisher lower bound K_2 / 1024
    train_intact = [tp[s]["train"]["intact"]["U_percent"] for s in snrs]
    coco_intact = [tp[s]["coco"]["intact"]["U_percent"] for s in snrs]
    inet_intact = [tp[s]["imagenet"]["intact"]["U_percent"] for s in snrs]
    held_zm = [tp[s]["all_test"]["zm"]["U_percent"] for s in snrs]

    series_a = [
        (fisher_min, "Fisher Min Required (H₀ Template)", C_RED, "//"),
        (train_intact, "Measured COCO train3500 (28× lower)", C_ORANGE, ".."),
        (coco_intact, "Measured COCO val200 (35× lower)", C_TEAL, ""),
        (inet_intact, "Measured ImageNet150 (57× lower)", C_BLUE_LIGHT, "\\\\"),
        (held_zm, "Held-Out After Mean Removal (0.03%)", C_BLUE_DARK, ""),
    ]
    for i, (vals, lbl, col, hat) in enumerate(series_a):
        bs = ax_a.bar(x_a + (i - 2) * w_a, vals, width=w_a * 0.92, color=col, edgecolor="black", linewidth=1.0, hatch=hat, label=lbl)
        for b, v in zip(bs, vals):
            if i in (0, 1, 4):
                ax_a.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}%" if i == 0 else f"{v:.3f}%",
                          ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    # 4 dB Fisher 95% CI errorbar [1.74%, 2.49%]
    ax_a.errorbar([x_a[0] - 2 * w_a], [2.07], yerr=[[2.07 - 1.74], [2.49 - 2.07]], fmt="none", ecolor="black", elinewidth=1.6, capsize=4, zorder=6)

    ax_a.set_title("(a) Hidden Pilot Template Falsification (28×–57× Gap)")
    ax_a.set_xlabel("Channel SNR (dB)")
    ax_a.set_ylabel("Deterministic Template Power Share (%)")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["4 dB", "7 dB", "10 dB"])
    ax_a.set_ylim(0, 2.75)
    ax_a.legend(fontsize=7.7, loc="upper right")

    # Panel (b): Separation of Modulo-pi Axis Precision vs Physical Sign & Whole-Frame <45
    ax_b = axes[1]
    own4 = r2a["A1"]["own_four"]
    a2 = r2a["A2"]
    rec_specs = [
        ("Direct\nMean", r2a["A1"]["direct"]["overall"]),
        ("2nd-Ord\nGauss", own4["SecondOrder_ImproperGaussian_IndepBlock"]["overall"]),
        ("Frame\nGauss+μ", own4["SecondOrder_ImproperGaussian_FullFrame_WithMean"]["overall"]),
        ("Symm\nScore F₊", a2["F_plus"]["overall"]),
        ("Hidden\nSign", a2["hidden_physical"]["overall"]),
        ("Cycle\nNo-Mean", a2["mean_removed"]["overall"]),
        ("Cycle\nIntact", a2["intact"]["overall"]),
    ]
    xb = np.arange(len(rec_specs))
    wb = 0.26
    mod10_vals = [d["block_mod_pi_lt10"] * 100.0 for _, d in rec_specs]
    sign_vals = [d["half_turn_binary_acc_lt90"] * 100.0 for _, d in rec_specs]
    f45_vals = [d["frame_all_lt45"] * 100.0 for _, d in rec_specs]

    ax_b.bar(xb - wb, mod10_vals, width=wb * 0.92, color=C_TEAL, edgecolor="black", linewidth=1.0, hatch="..",
             label="Local Axis (<10° mod π)")
    ax_b.bar(xb, sign_vals, width=wb * 0.92, color=C_ORANGE, edgecolor="black", linewidth=1.0, hatch="//",
             label="Physical Sign (|e| < 90°)")
    bs_f45 = ax_b.bar(xb + wb, f45_vals, width=wb * 0.92, color=C_BLUE_DARK, edgecolor="black", linewidth=1.0,
                      label="Whole-Frame All 4 < 45°")
    ax_b.axhline(50.0, color=C_RED, linestyle=":", linewidth=1.3, label="Random Sign Chance (50%)")

    for b, v in zip(bs_f45, f45_vals):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax_b.set_title("(b) Axis Precision vs Polarity: Low-Order & Symmetry Controls")
    ax_b.set_ylabel("Accuracy / Success Rate (%)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([n for n, _ in rec_specs], fontsize=8.1)
    ax_b.set_ylim(0, 119)
    ax_b.legend(fontsize=7.6, loc="upper left", ncol=2)

    # Panel (c): Content & Cross-Quadrant Coherence Interventions + Clamp/RMS Invariance
    ax_c = axes[2]
    a3 = r2a["A3"]
    regimes = [
        ("Intact\nCoherent Image", a3["Intact_Image"]),
        ("Intra-Image\nQuad Permute", a3["IntraImage_Quadrant_Permutation"]),
        ("Cross-Image\n4-Donor Mosaic", a3["CrossImage_4Quadrant_Mosaic"]),
    ]
    xc = np.arange(len(regimes))
    wc = 0.24
    c_sign = [d["overall"]["half_turn_binary_acc_lt90"] * 100.0 for _, d in regimes]
    c_f45 = [d["overall"]["frame_all_lt45"] * 100.0 for _, d in regimes]
    c_f10 = [d["overall"]["frame_all_lt10"] * 100.0 for _, d in regimes]

    b_s = ax_c.bar(xc - wc, c_sign, width=wc * 0.92, color=C_GREEN, edgecolor="black", linewidth=1.0, hatch="..", label="Block Sign (<90°)")
    b_45 = ax_c.bar(xc, c_f45, width=wc * 0.92, color=C_BLUE_DARK, edgecolor="black", linewidth=1.0, label="Frame < 45°")
    b_10 = ax_c.bar(xc + wc, c_f10, width=wc * 0.92, color=C_BLUE_LIGHT, edgecolor="black", linewidth=1.0, hatch="//", label="Frame < 10°")

    for bs in (b_s, b_45, b_10):
        for b in bs:
            v = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax_c.set_title("(c) Local Patch Polarity vs Cross-Block Seam Coherence")
    ax_c.set_ylabel("Blind Sync Success on COCO-600 (%)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([n for n, _ in regimes], fontsize=8.8)
    ax_c.set_ylim(75, 114.5)
    ax_c.legend(fontsize=7.8, loc="upper left")

    ax_c.text(
        0.98, 0.98,
        "Invariance Controls:\n"
        "• Mean-removed ΔPSNR: +0.003 dB\n"
        "• No RGB clamp[0,1]: 100% m_π > 0\n"
        "• True J: 0.074 → 0.082 → 0.092",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF9E7", edgecolor=C_GOLD, linewidth=1.0),
    )

    fig.suptitle(
        "Figure 3 — Mechanism Attribution: Second-Order Non-Circularity Fixes the Axis (mod π); Nonlinear Asymmetry Fixes the Sign",
        fontsize=12.8, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "paper_fig3_mechanism_and_symmetry")


def plot_fig4_predictive_generalization(r2b: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.4))

    # Panel (a): Locked Calibration Plane (Pi vs Kappa on ImageNet dev150) across 4 Codecs x 4 SNRs
    ax_a = axes[0]
    codec_meta = [
        ("swin_32", "SwinJSCC (k=32)", C_BLUE_DARK, "o"),
        ("standard_32", "Standard ConvNeXt-JSCC", C_ORANGE, "s"),
        ("odd_32", "OddSymmetric ConvNeXt (F₋=0)", C_GREEN, "^"),
        ("vae_4", "Matched SD1.5 VAE", C_VIOLET, "D"),
    ]
    snrs_b1 = [1, 4, 7, 10]
    sizes_b1 = [45, 75, 110, 150]

    # Shade locked policy quadrants
    ax_a.axvspan(1.0, 2.85, ymin=1.0 / 5.2, ymax=1.0, color="#EBF5FB", alpha=0.55, zorder=0)
    ax_a.axvspan(-0.15, 1.0, ymin=1.0 / 5.2, ymax=1.0, color="#EAFAF1", alpha=0.55, zorder=0)
    ax_a.axhspan(-0.15, 1.0, xmin=0.0, xmax=1.0, color="#FDEDEC", alpha=0.45, zorder=0)
    ax_a.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax_a.axhline(1.0, color="black", linestyle="--", linewidth=1.2)

    for prefix, lbl, col, mk in codec_meta:
        pis, kaps = [], []
        for s, sz in zip(snrs_b1, sizes_b1):
            dev_d = r2b["predictions"]["dev"][f"{prefix}_{s}_4_tile"]
            pi_v = dev_d["Pi_Flip_SNR"]
            kap_v = dev_d["Local_Curvature_Kappa"]
            pis.append(pi_v)
            kaps.append(kap_v)
            ax_a.scatter([pi_v], [kap_v], color=col, marker=mk, s=sz, edgecolors="black", linewidths=1.0, zorder=5)
        ax_a.plot(pis, kaps, "-", color=col, linewidth=1.3, alpha=0.75, label=lbl)

    ax_a.text(2.74, 4.88, "Policy: Pure Blind (K=0)\nPredict F45≥97%, Mod10≥90%", ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_BLUE_DARK)
    ax_a.text(0.03, 4.88, "Policy: Blind + Sign2 (K=2)\nExact Axis, Ambiguous Sign", ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_GREEN)
    ax_a.text(1.42, 0.42, "Policy: Conventional Pilot8 (K=8)\nWeak Local Restoring Force", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_RED)

    ax_a.set_title("(a) Locked Dev-150 Calibration Plane (14/16 B1 Correct)")
    ax_a.set_xlabel("Flip-Gap Consistency  Π = mean(Δ_π) / SD(Δ_π)")
    ax_a.set_ylabel("Local Curvature Consistency  κ = mean(C_δ) / SD(C_δ)")
    ax_a.set_xlim(-0.15, 2.82)
    ax_a.set_ylim(-0.15, 5.05)
    ax_a.legend(fontsize=7.7, loc="center", bbox_to_anchor=(0.43, 0.43))

    # Panel (b): 4-Codec Test Performance — Pure Blind Mod10, Pure Blind F45, and Locked Chosen Policy F45
    ax_b = axes[1]
    b1_agg = r2b["B1_aggregate"]
    c_keys = ["swin", "standard", "odd", "vae"]
    c_names = ["SwinJSCC\n(0 extra sym)", "Standard CNN\n(+4 sym avg)", "OddSym CNN\n(+8 sym Sign2)", "SD1.5 VAE\n(+32 sym Pilot8)"]

    # Compute pooled Mod10 across 1,4,7,10 dB from results
    prefix_map = {"swin": "swin_32", "standard": "standard_32", "odd": "odd_32", "vae": "vae_4"}
    mod10_pooled = []
    blind_f45 = []
    chosen_f45 = []
    for ck in c_keys:
        pf = prefix_map[ck]
        m10 = np.mean([r2b["results"][f"{pf}_{s}_4_tile_flip2"]["methods"]["blind"]["metrics"]["block_mod_pi_lt10"] * 100.0 for s in snrs_b1])
        mod10_pooled.append(m10)
        blind_f45.append(b1_agg[ck]["blind"]["frame_all_lt45"]["mean"] * 100.0)
        chosen_f45.append(b1_agg[ck]["selected"]["frame_all_lt45"]["mean"] * 100.0)

    xb = np.arange(len(c_keys))
    wb = 0.25
    b_m10 = ax_b.bar(xb - wb, mod10_pooled, width=wb * 0.92, color=C_TEAL, edgecolor="black", linewidth=1.0, hatch="..",
                     label="Pure Blind Block <10° mod π")
    b_bl = ax_b.bar(xb, blind_f45, width=wb * 0.92, color=C_ORANGE, edgecolor="black", linewidth=1.0, hatch="//",
                    label="Pure Blind Frame <45° (K=0)")
    b_ch = ax_b.bar(xb + wb, chosen_f45, width=wb * 0.92, color=C_BLUE_DARK, edgecolor="black", linewidth=1.0,
                    label="Locked Chosen Policy Frame <45°")

    for bs in (b_m10, b_bl, b_ch):
        for b in bs:
            v = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax_b.set_title("(b) Cross-Codec Held-Out Transfer (1, 4, 7, 10 dB Pooled)")
    ax_b.set_ylabel("Success Rate across 696 Transmissions/Codec (%)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(c_names, fontsize=8.3)
    ax_b.set_ylim(0, 129)
    ax_b.legend(fontsize=7.5, loc="upper right")
    ax_b.text(
        0.02, 0.98,
        "OddSym CNN Constructive Proof:\n• 2,400/2,400 exact score ties (Δ=0)\n• Blind F45=6.9% (≈1/16), Mod10=94.8%\n• Sign2 → 99.4% @ 4–10 dB (+12.3 dB!)",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EAFAF1", edgecolor=C_GREEN, linewidth=1.0),
    )

    # Panel (c): Coherence Block Count G & Contiguous Tile vs Stride Interleaving Boundary (B3 @ 7 dB)
    ax_c = axes[2]
    Gs_tot = [1, 2, 4, 8, 16]
    tile_tot = [r2b["results"][f"swin_32_7_{g}_tile_sweep"]["methods"]["blind"]["metrics"]["frame_all_lt45"] * 100.0 for g in Gs_tot]
    stride_tot = [r2b["results"][f"swin_32_7_{g}_stride_sweep"]["methods"]["blind"]["metrics"]["frame_all_lt45"] * 100.0 for g in Gs_tot]

    Gs_fix = [2, 4, 8]
    ks_fix = [8, 16, 32]
    tile_fix = [r2b["results"][f"swin_{k}_7_{g}_tile_sweep"]["methods"]["blind"]["metrics"]["frame_all_lt45"] * 100.0 for g, k in zip(Gs_fix, ks_fix)]
    stride_fix = [r2b["results"][f"swin_{k}_7_{g}_stride_sweep"]["methods"]["blind"]["metrics"]["frame_all_lt45"] * 100.0 for g, k in zip(Gs_fix, ks_fix)]

    ax_c.plot(Gs_tot, tile_tot, "-o", color=C_BLUE_DARK, linewidth=2.3, markersize=6.8, label="Contiguous Tile (Fixed 4096 Total)")
    ax_c.plot(Gs_tot, stride_tot, "--s", color=C_RED, linewidth=2.1, markersize=6.5, label="Stride Interleaved (Fixed 4096 Total)")
    ax_c.plot(Gs_fix, tile_fix, "-^", color=C_GREEN, linewidth=2.1, markersize=6.8, label="Contiguous Tile (Fixed 512/Block, k↑)")
    ax_c.plot(Gs_fix, stride_fix, ":D", color=C_ORANGE, linewidth=1.9, markersize=6.0, label="Stride Interleaved (Fixed 512/Block, k↑)")

    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(Gs_tot)
    ax_c.set_xticklabels([f"G={g}\n({4096//g} sym)" for g in Gs_tot], fontsize=8.3)
    ax_c.set_title("(c) Coherence-Block Scaling & Interleaving Boundary (7 dB)")
    ax_c.set_xlabel("Number of Independent Phase Blocks G (and Fixed-Total Block Length)")
    ax_c.set_ylabel("Whole-Frame All-G < 45° Success (%)")
    ax_c.set_ylim(14, 106)
    ax_c.legend(fontsize=7.5, loc="lower right")

    ax_c.text(
        0.03, 0.88,
        "Honest Boundary Discovery (B3):\n"
        "At G=4, k=32, Stride raises aligned\n"
        "probes (Π=3.12, κ=4.44) yet loses\n"
        "−19 pp F45 (100%→81%) & −3.63 dB!\n"
        "→ Aligned 1-block probes miss multi-\n"
        "  block unaligned search coupling.",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FDEDEC", edgecolor=C_RED, linewidth=1.0),
    )

    fig.suptitle(
        "Figure 4 — Predictive Generalization & Boundary: Two Calibration Probes Screen Fixed-Tile Codecs, Bounded by Multi-Block Coupling",
        fontsize=12.6, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "paper_fig4_predictive_generalization")


def plot_fig5_blindtest_and_pareto(r3: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.5))

    # Panel (a): 5-Seed Disjoint Blind Test (3,000 Fresh Transmissions on Unseen COCO + OpenImages)
    ax_a = axes[0]
    c1_rows = r3["C1"]["rows"]
    c1_specs = [
        ("K0/Exact_Float32_RMS/SingleSweep_0123", "SingleSweep\n0123 (29)", C_RED, "//"),
        ("K0/Exact_Float32_RMS/BottomFirst_2301", "BottomFirst\n2301 (29)", C_ORANGE, ".."),
        ("K0/Exact_Float32_RMS/CodecPilot_Flip2", "Flip2\n(32)", C_GOLD, "\\\\"),
        ("K0/Exact_Float32_RMS/CodecPilot_AdaptiveAlarm", "Adaptive\nAlarm (30.6)", C_TEAL, ""),
        ("K0/Exact_Float32_RMS/CodecPilot_Revisit", "Revisit\n(50)", C_BLUE_LIGHT, ""),
        ("K0/Exact_Float32_RMS/CodecPilot_RevisitFlip2", "RevisitFlip2\n(53, Proposed)", C_BLUE_DARK, ""),
    ]
    xa = np.arange(len(c1_specs))
    means_a = [c1_rows[k]["all"]["frame_fail_ge45"] * 100.0 for k, _, _, _ in c1_specs]
    lo_a = [means_a[i] - c1_rows[k]["all"]["failure_ci95"][0] * 100.0 for i, (k, _, _, _) in enumerate(c1_specs)]
    hi_a = [c1_rows[k]["all"]["failure_ci95"][1] * 100.0 - means_a[i] for i, (k, _, _, _) in enumerate(c1_specs)]
    psnrs_a = [c1_rows[k]["all"]["PSNR"] for k, _, _, _ in c1_specs]
    p5_a = [c1_rows[k]["all"]["P5_PSNR"] for k, _, _, _ in c1_specs]

    for i, (_, lbl, col, hat) in enumerate(c1_specs):
        b = ax_a.bar(xa[i], means_a[i], width=0.56, color=col, edgecolor="black", linewidth=1.1, hatch=hat)
        ax_a.errorbar([xa[i]], [means_a[i]], yerr=[[lo_a[i]], [hi_a[i]]], fmt="none", ecolor="black", elinewidth=1.5, capsize=4, zorder=6)
        ax_a.text(
            xa[i], means_a[i] + hi_a[i] + 0.14,
            f"{means_a[i]:.2f}%\n{psnrs_a[i]:.2f} dB",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )

    ax_a.set_title("(a) 5-Seed Disjoint Blind Test (3,000 Fresh Frames, 4–10 dB)")
    ax_a.set_ylabel("Whole-Frame Failure Rate ≥45° (%) [95% CI]")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl, _, _ in c1_specs], fontsize=8.0)
    ax_a.set_ylim(0, 7.3)

    oracle_psnr = c1_rows["K0/Exact_Float32_RMS/Oracle_Phase_CSI"]["all"]["PSNR"]
    stress_fail = r3["stress"]["rows"]["K0/Exact_Float32_RMS/CodecPilot_RevisitFlip2"]["all"]["frame_fail_ge45"] * 100.0
    ax_a.text(
        0.98, 0.97,
        f"Unseen COCO-120 + OpenImages-80 × 5 Seeds:\n"
        f"• BottomFirst vs 0123: −0.97 pp [−2.00, +0.10] (NS)\n"
        f"• RevisitFlip2: 0.33% [0.10%, 0.63%] (10/3000 fails)\n"
        f"• Mean PSNR: 26.87 vs {oracle_psnr:.2f} dB Oracle (−0.086 dB)\n"
        f"• Tail P5 PSNR: {p5_a[0]:.2f} → {p5_a[-1]:.2f} dB; Seed-SD: 2.89 → 0.39 dB\n"
        f"• Low-SNR Boundary @ 1 dB: fail rises to {stress_fail:.1f}%",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#EBF5FB", edgecolor=C_BLUE_MAIN, linewidth=1.0),
    )

    # Panel (b): Equal-4,096-Symbol, Equal-4,096-Energy Punctured-Pilot Pareto (Fine <10 deg & PSNR Trade-off)
    ax_b = axes[1]
    c2 = r3["C2"]["rows"]
    ks_p = [1, 2, 4, 8, 16]
    xs_map = {0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5}

    ml_fine = [c2[f"K{k}/Exact_Float32_RMS/PilotOnly_ML"]["all"]["frame_all_lt10"] * 100.0 for k in ks_p]
    pi_fine = [c2[f"K{k}/Exact_Float32_RMS/PilotInit + CodecPilot_12Step"]["all"]["frame_all_lt10"] * 100.0 for k in ks_p]
    hy_ks = [1, 2, 4]
    hy_fine = [c2[f"K{k}/Exact_Float32_RMS/Hybrid_BlindRevisit_Plus_PilotSign"]["all"]["frame_all_lt10"] * 100.0 for k in hy_ks]
    z_rev_fine = c2["K0/Exact_Float32_RMS/ZeroPilot_RevisitFlip2"]["all"]["frame_all_lt10"] * 100.0
    z_alm_fine = c2["K0/Exact_Float32_RMS/ZeroPilot_AdaptiveAlarm"]["all"]["frame_all_lt10"] * 100.0

    ax_b.plot([xs_map[k] for k in ks_p], ml_fine, "--s", color=C_RED, linewidth=2.2, markersize=6.8, label="PilotOnly ML (~9 ms, No Cycle)")
    ax_b.plot([xs_map[k] for k in ks_p], pi_fine, "-o", color=C_BLUE_DARK, linewidth=2.4, markersize=7.0, label="PilotInit + 12-Step Cycle (~543 ms)")
    ax_b.plot([xs_map[k] for k in hy_ks], hy_fine, ":^", color=C_GREEN, linewidth=2.1, markersize=6.8, label="Hybrid BlindRevisit + PilotSign (~1.5 s)")
    ax_b.scatter([0.0], [z_rev_fine], color=C_VIOLET, marker="*", s=195, edgecolors="black", linewidths=1.1, zorder=7,
                 label=f"K=0 ZeroPilot RevisitFlip2 ({z_rev_fine:.1f}%, 1.56 s)")
    ax_b.scatter([0.16], [z_alm_fine], color=C_TEAL, marker="D", s=85, edgecolors="black", linewidths=1.0, zorder=6,
                 label=f"K=0 ZeroPilot AdaptiveAlarm ({z_alm_fine:.1f}%, 1.08 s)")

    ax_b.set_title("(b) Equal-4,096-Symbol, Equal-Energy Pilot Pareto")
    ax_b.set_xlabel("Punctured Pilots K per Quadrant (4K Symbols/Frame, Energy = 4,096.0)")
    ax_b.set_ylabel("Fine Phase Precision: All 4 Blocks < 10° (%)")
    ax_b.set_xticks(range(6))
    ax_b.set_xticklabels(["K=0\n(0%)", "K=1\n(0.10%)", "K=2\n(0.20%)", "K=4\n(0.39%)", "K=8\n(0.78%)", "K=16\n(1.56%)"], fontsize=8.2)
    ax_b.set_ylim(0, 105)
    ax_b.legend(fontsize=7.5, loc="lower right")

    ax_b.text(
        0.03, 0.56,
        "Equal-Resource Trade-Off (|ΔE| ≤ 1.8e-12):\n"
        "• K=2: Pilot ML <10° is 13.9% → +Cycle 82.2% (+0.68 dB)\n"
        "• Peak Mean PSNR @ K=4 PilotInit: 25.43 dB (0.11% fail,\n"
        "  puncture −0.039 dB + sync −0.041 dB, 2.9× faster vs K=0)\n"
        "• K=16 puncture costs −0.169 dB vs −0.014 dB sync!",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF9E7", edgecolor=C_GOLD, linewidth=1.0),
    )

    # Panel (c): RMS Header Bit-Budget Audit (32-bit Float vs 8-bit vs 6-bit vs 0-bit TrainMean vs 0-bit Cycle Self-Calib)
    ax_c = axes[2]
    rms_modes = [
        ("Exact_Float32_RMS", "32-bit\nFloat32"),
        ("Quantized_8Bit_LogRMS", "8-bit\nLog-RMS"),
        ("Quantized_6Bit_LogRMS", "6-bit\nLog-RMS"),
        ("ZeroBit_FixedTrainMean_RMS", "0-bit\nTrain Mean"),
        ("ZeroBit_SelfCalibrated_RMS", "0-bit\nCycle Calib"),
    ]
    xc = np.arange(len(rms_modes))
    wc = 0.26
    k0_psnr = [c2[f"K0/{m}/ZeroPilot_RevisitFlip2"]["all"]["PSNR"] for m, _ in rms_modes]
    k2_pi_psnr = [c2[f"K2/{m}/PilotInit + CodecPilot_12Step"]["all"]["PSNR"] for m, _ in rms_modes]
    k2_ml_psnr = [c2[f"K2/{m}/PilotOnly_ML"]["all"]["PSNR"] for m, _ in rms_modes]

    b_k0 = ax_c.bar(xc - wc, k0_psnr, width=wc * 0.92, color=C_VIOLET, edgecolor="black", linewidth=1.0, hatch="..",
                    label="K=0 ZeroPilot RevisitFlip2")
    b_pi = ax_c.bar(xc, k2_pi_psnr, width=wc * 0.92, color=C_BLUE_DARK, edgecolor="black", linewidth=1.0,
                    label="K=2 PilotInit + 12-Step Cycle")
    b_ml = ax_c.bar(xc + wc, k2_ml_psnr, width=wc * 0.92, color=C_RED, edgecolor="black", linewidth=1.0, hatch="//",
                    label="K=2 PilotOnly ML")

    for i in range(len(rms_modes)):
        ax_c.text(xc[i], k2_pi_psnr[i] + 0.10, f"{k2_pi_psnr[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax_c.set_title("(c) Side-Information Audit: RMS Header Quantization")
    ax_c.set_xlabel("Per-Frame Amplitude RMS Metadata Mode")
    ax_c.set_ylabel("End-to-End RGB PSNR (dB)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in rms_modes], fontsize=8.3)
    ax_c.set_ylim(20.5, 27.15)
    ax_c.legend(fontsize=7.6, loc="upper right")

    ax_c.text(
        0.98, 0.72,
        "• 6/8-bit Log-RMS: ≤ 0.018 dB vs Float32!\n"
        "• 0-bit Mean keeps sync (95.6–98.8% <45°)\n"
        "  but loses 1.1–1.5 dB amplitude scale;\n"
        "  0-bit cycle scale calib loses 3.3 dB.",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDEDEC", edgecolor=C_RED, linewidth=1.0),
    )

    fig.suptitle(
        "Figure 5 — Engineering Value & Equal-Resource Pareto: Blind Revisit Wins at K=0; Tiny Pilots + Cycle Refinement Win Speed–Precision",
        fontsize=12.6, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "paper_fig5_blindtest_and_equal_resource_pareto")


def main() -> None:
    r1 = json.loads((LAB / "tracks/track5_codecpilot_clincher/phase_analysis/gpu_verification_results.json").read_text(encoding="utf-8"))
    r2a = json.loads((RES / "phase_ref_r2a_mechanism.json").read_text(encoding="utf-8"))
    r2b = json.loads((RES / "phase_ref_r2b_generalization.json").read_text(encoding="utf-8"))
    r3 = json.loads((RES / "phase_ref_r3_pareto_and_blindtest.json").read_text(encoding="utf-8"))

    plot_fig1_phenomenon_and_order(r1, r2a)
    plot_fig2_landscape_and_divergence(r2a)
    plot_fig3_mechanism_and_symmetry(r2a)
    plot_fig4_predictive_generalization(r2b)
    plot_fig5_blindtest_and_pareto(r3)
    print("All 5 flagship figures generated successfully.")


if __name__ == "__main__":
    main()
