"""Rebuild the Round-2 TCCN vector figure suite on CPU (CUDA_VISIBLE_DEVICES='')."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import subprocess
import sys
import shutil

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Circle
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
from pathlib import Path

from v31_publication_data import (D, D32, W, Z, H, R, G, P, L, B, O, KN, C, K, E, LAT,
    ROOT, FIG, CACHE, row, pair, accuracy, gate_rates, constellation, latency)

STEMS = ["system_architecture", "main_comparison", "ci_and_probe_ablation",
         "uncertainty_and_operator_pca", "visual_rgb_plate", "rdp_and_multicbr",
         "overhead_nfe_latency"]
INK = "#162D45"
BLUE, TEAL, RED, GOLD, VIOLET, GRAY, ORANGE = "#095EA7", "#007761", "#B03E52", "#BC6708", "#7652A6", "#576776", "#C75A11"
STYLE = {
    W: ("Ours-Det", BLUE, "o", "-"),
    "JS": ("Ours-Det (JS-Smooth)", "#053B75", "o", "-"),
    Z: ("Ours-ZC", "#388C9E", "v", "--"),
    H: ("Chu-ICL", TEAL, "^", "--"),
    R: ("Hua-ICL (ZC)", VIOLET, "D", "-."),
    G: ("Hua-ICL (Gauss)", GOLD, "s", "--"),
    L: ("Subband-LMMSE", GRAY, "x", ":"),
    B: ("BPG+NR (EVM-CQI)", RED, "P", "-"),
    P: ("Ours-Perc", ORANGE, "d", "-"),
    O: ("Official SwinJSCC (0% pilot)", INK, "*", "None"),
    KN: ("Known-PA Bussgang + ZC", GRAY, "x", ":"),
    "NLG": ("Bayes NL-Genie", INK, "+", ":"),
    "ZC_Scram_ICL": ("ZC-Scram-ICL", VIOLET, "D", ":"),
}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4, "axes.titlesize": 8,
    "axes.titleweight": "bold", "axes.titlepad": 5, "axes.labelsize": 7.6,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#748599",
    "axes.linewidth": .55, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2, "ytick.major.size": 2, "legend.fontsize": 7.0,
    "legend.frameon": False, "legend.handlelength": 1.9, "legend.columnspacing": 1.15,
    "legend.handletextpad": .45, "legend.borderaxespad": 0, "pdf.fonttype": 42,
    "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "v32", "hatch.linewidth": .32,
    "mathtext.fontset": "dejavusans", "axes.axisbelow": True})
WIDTH = 7.16
PSNR = "PSNR (dB)"
AX = D["sweep_axes"]


def canvas(height):
    return plt.figure(figsize=(WIDTH, height))


def axis(f, x, y, w, h, title="", xlabel="", ylabel=PSNR):
    a = f.add_axes([x, y, w, h])
    a.set(title=title, xlabel=xlabel, ylabel=ylabel)
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.grid(axis="y", color="#D6DFE6", lw=.5)
    a.margins(x=.08, y=.13)
    return a


def save(f, n):
    base = FIG / f"figA{n}_{STEMS[n]}"
    for ext in ["pdf", "svg", "png"]:
        f.savefig(base.with_suffix("." + ext), dpi=600, facecolor="white")
    plt.close(f)


def style(t):
    label, color, marker, ls = STYLE[t]
    return dict(color=color, marker=marker, ls=ls, ms=5.8 if t == O else 3.2,
                mfc=color if t in (W, "JS", O) else "white", mew=.8,
                lw=1.35 if t in (W, "JS") else 1.0, label=label)


def legend(f, tags, x, y, n, **kw):
    handles = [Line2D([], [], **style(t)) for t in tags]
    f.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=n, **kw)


def trend(a, x, vals, t):
    assert len(x) == len(vals)
    sd = [r[1] for r in vals] if len(vals[0]) == 9 else None
    a.errorbar(x, [r[0] for r in vals], yerr=sd, **style(t), capsize=1.5, elinewidth=.7)


def sweep(a, group, tags):
    x = AX[group]
    for t in tags:
        trend(a, x, [row(group + str(v), t) for v in x], t)
    a.set_xticks(x)


def main_plot():
    f = canvas(4.64)
    tags = [B, L, G, R, Z, H, W]
    legend(f, [O, *tags], .5, .948, 4, fontsize=6.55, columnspacing=.95)
    for i, (group, title) in enumerate(zip(["AWGN", "Rapp", "Saleh"],
            ["(a) C1 · AWGN", "(b) C2 · Rapp SSPA + AM/PM", "(c) Unseen Saleh TWT"])):
        a = axis(f, .067 + i * .331, .570, .255, .250, title, "SNR (dB)" if i == 0 else "IBO (dB)", PSNR if i == 0 else "")
        sweep(a, group, tags)
        if not i:
            trend(a, [D["conditions"]["C1"][1]], [row("C1", O)], O)
    bars = [B, L, G, H, W, P]
    for i, (ds, m, title, y) in enumerate([(K, 3, "(d) Kodak24 · independent LPIPS-VGG ↓", "Distance"),
                                           (E, 5, "(e) ImageNet-Ext200 · top-1 accuracy ↑", "Accuracy (%)")]):
        a = axis(f, .074 + i * .498, .065, .411, .282, title, "", y)
        handles = []
        for j, t in enumerate(bars):
            vals = [row(c, t, m, ds) for c in C]
            err = [r[1] for r in vals] if len(vals[0]) == 9 else None
            label, color, *_ = STYLE[t]
            label += {W: r" ($\alpha=0$)", P: r" ($\alpha=1$)"}.get(t, "")
            fmt = dict(facecolor=color, edgecolor=INK, linewidth=.30, hatch=["////", "", "....", "xx", "", "\\\\"][j])
            a.bar(np.arange(len(C)) + .142 * (j - 2.5), [r[0] for r in vals], .132, yerr=err,
                  error_kw=dict(capsize=1.2, elinewidth=.65, capthick=.6), **fmt)
            handles.append(Patch(label=label, **fmt))
        a.set_xticks(range(len(C)), C)
        a.set_xlim(-.54, 4.54)
    f.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .432), ncol=3, fontsize=6.55,
             handlelength=1.2, columnspacing=1.05)
    save(f, 1)


def probes():
    """Fig. 3: (a) Prop. 1 Gain MSE vs Empirical PA Sharpness (N2), (b) 2x2x2 Factorial BCa CIs (N1),
    (c) Independently Trained Single-Carrier & OFDM Pilot Benchmark (N4, zero legend overlap)."""
    f = canvas(4.78)
    f.text(.025, .966, "(a) PA knee sharpness at 12 dB (IBO = 1 dB): Prop. 1 gain MSE vs. Kodak24 PSNR", weight="bold", fontsize=8.3)
    pa_keys = ["Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter"]
    pa_ticks = ["Saleh", "Rapp\np=1", "Rapp\np=2", "Rapp\np=4", "Soft\nLimiter"]
    xs = np.arange(len(pa_keys))

    a = axis(f, .082, .645, .302, .235, "", "", "LS gain MSE")
    for t, pkey, label in [(R, "ZC_1Ring", "1-Ring ZC"), (G, "Gaussian_frame64", "Gaussian (frame)"),
                           (H, "CO_2Ring", "CO-2Ring"), (W, "Chu_CO_4Ring", "2D Chu-CO-4Ring")]:
        vals = [D32["n2_pa_theory"][f"{fam}_1"]["pilots"][pkey]["mse_12dB"] for fam in pa_keys]
        a.plot(xs, vals, **{**style(t), "label": label})
    a.set_xticks(xs, pa_ticks, fontsize=6.4)
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=6.35, handlelength=1.25)

    ins = f.add_axes([.404, .650, .165, .240], aspect="equal", xlim=(-1.55, 1.55), ylim=(-1.55, 1.55))
    ins.axis("off")
    for z, color in zip(constellation(), [RED, GOLD, TEAL, BLUE]):
        ins.add_patch(Circle((0, 0), abs(z), fill=False, ec=color, lw=.6))
        ins.plot(z.real, z.imag, "o", color=color, ms=3.9)
    ins.axhline(0, lw=.4, zorder=-1, color=GRAY)
    ins.axvline(0, lw=.4, zorder=-1, color=GRAY)
    f.text(.486, .622, "First subband\n4-ring probes", ha="center", fontsize=6.5)

    b = axis(f, .655, .645, .318, .235, "", "", PSNR)
    for t, ekey in [("NLG", "Nonlinear_Genie_Tuned"), (W, "Chu4_WLDA"), (Z, "ZC1_WLDA"),
                    (H, "Chu4_ICL"), ("ZC_Scram_ICL", "ZC1_Scram_ICL")]:
        vals = [D32["n2_pa_empirical"][fam]["ibo1"][ekey] for fam in pa_keys]
        trend(b, xs, vals, t)
    b.set_xticks(xs, pa_ticks, fontsize=6.4)
    b.legend(loc="upper center", bbox_to_anchor=(.48, -.28), ncol=2, fontsize=6.25, handlelength=1.2, columnspacing=.8)

    # Panel (b): N1 2x2x2 Factorial decomposition on C2 & C4 (Kodak24, 95% BCa intervals)
    ax_b = axis(f, .148, .120, .310, .275, "(b) 2×2×2 factorial 95% BCa effects", "Paired PSNR effect (dB)", "")
    ax_b.axvline(0, color=INK, lw=.75, ls="--")
    eff_items = [
        ("C2 · Pilot | ICL", D32["n1_factorial_effects"][K]["C2"]["ICL_pilot_main"], BLUE, "o"),
        ("C2 · Pilot | WL-DA", D32["n1_factorial_effects"][K]["C2"]["WLDA_pilot_main"], "#388C9E", "v"),
        ("C2 · Scram | ICL", D32["n1_factorial_effects"][K]["C2"]["ICL_scram_main"], GOLD, "s"),
        ("C2 · WL-DA − Chu-ICL", D32["n1_factorial_effects"][K]["C2"]["Matched_WLDA_minus_ChuICL"], TEAL, "^"),
        ("C4 · Scram | ICL", D32["n1_factorial_effects"][K]["C4"]["ICL_scram_main"], GOLD, "s"),
        ("C4 · Pilot | Scram ICL", D32["n1_factorial_effects"][K]["C4"]["ICL_pilot_given_scram"], BLUE, "o"),
        ("C4 · Pilot | WL-DA", D32["n1_factorial_effects"][K]["C4"]["WLDA_pilot_main"], "#388C9E", "v"),
        ("C4 · WL-DA − Chu-ICL", D32["n1_factorial_effects"][K]["C4"]["Matched_WLDA_minus_ChuICL"], TEAL, "^"),
    ]
    ys = np.arange(len(eff_items))[::-1]
    ax_b.axhspan(-.45, 3.48, color="#EDF3F7", zorder=-2)
    for y_pos, (lbl, vals, col, mk) in zip(ys, eff_items):
        mu, lo, hi = vals[0], vals[1], vals[2]
        ax_b.hlines(y_pos, lo, hi, color=col, lw=1.2)
        ax_b.plot(mu, y_pos, marker=mk, color=col, ms=3.3)
    ax_b.set_yticks(ys, [x[0] for x in eff_items], fontsize=6.2)
    ax_b.set_ylim(-.55, len(eff_items) - .45)
    ax_b.grid(axis="y", visible=False)

    # Panel (c): N4 Confounder-free independently trained OFDM benchmark (legend placed outside below!)
    ax_c = axis(f, .548, .148, .425, .247, "(c) Independently trained single-carrier & OFDM", "", PSNR)
    ofdm_conds = ["C2", "OFDM_Rapp", "OFDM_SoftLimiter", "OFDM_IQ"]
    ofdm_xlabels = ["C2 (SC)", "OFDM\nRapp", "OFDM\nSoftLim", "OFDM\nI/Q"]
    ofdm_bars = [
        ("Chu4_WLDA", "2D Chu-4Ring (0 dB)", BLUE, ""),
        ("Chu1_WLDA", "1-Ring 2D Chu (0 dB)", TEAL, ".."),
        ("Rand4_WLDA", "Rand-Phase 4Ring (3.1 dB)", GOLD, "\\\\"),
        ("Ramp4_WLDA", "Trained Ramp 4Ring (12.0 dB)", RED, "///"),
    ]
    b_handles = []
    for j, (okey, blab, col, hch) in enumerate(ofdm_bars):
        vals = [D32["n4_ofdm_table"][c][okey] for c in ofdm_conds]
        fmt = dict(facecolor=col, edgecolor=INK, linewidth=.32, hatch=hch)
        xpos = np.arange(len(ofdm_conds)) + .195 * (j - 1.5)
        ax_c.bar(xpos, [r[0] for r in vals], .180, yerr=[r[1] for r in vals],
                 error_kw=dict(capsize=1.4, elinewidth=.7, capthick=.55), **fmt)
        b_handles.append(Patch(label=blab, **fmt))
    ax_c.set_xticks(range(len(ofdm_conds)), ofdm_xlabels, fontsize=6.5)
    ax_c.set_ylim(0, 31.5)
    ax_c.set_yticks([0, 10, 20, 30])
    # Annotate Chu4 vs Trained Ramp4 cleanly on OFDM Rapp and OFDM SoftLim without colliding with any legend
    for ci, ckey in [(1, "OFDM_Rapp"), (2, "OFDM_SoftLimiter")]:
        v_chu4 = D32["n4_ofdm_table"][ckey]["Chu4_WLDA"][0]
        v_ramp = D32["n4_ofdm_table"][ckey]["Ramp4_WLDA"][0]
        ax_c.text(ci - .29, v_chu4 + 1.0, f"{v_chu4:.1f}", ha="center", color=BLUE, fontsize=5.6, weight="bold")
        ax_c.text(ci + .29, v_ramp + 1.0, f"{v_ramp:.1f}", ha="center", color=RED, fontsize=5.6, weight="bold")
    f.legend(handles=b_handles, loc="center", bbox_to_anchor=(.760, .036), ncol=2,
             fontsize=6.15, handlelength=1.15, columnspacing=.85, labelspacing=.28)
    save(f, 2)


def fisher():
    """Fig. 4: (a) IRR 12..36 dB sweep including zero-parameter JS-Smooth cure (N6), (b)-(c) validation-fitted Fisher LDA."""
    f = canvas(3.46)
    irr_vals = [12, 16, 20, 24, 28, 32, 36]
    tags_top = [L, R, H, W, "JS"]
    top_handles = []
    a = axis(f, .077, .498, .265, .302, "(a) I/Q sensitivity (12–36 dB)")
    key_map = {L: "LMMSE", R: "ZC_Raw_ICL", H: "Chu_ICL", W: "V31_Ours_Det", "JS": "N6_JS_Smooth_Ours"}
    for t in tags_top:
        vals = [D32["n6_irr_sweep"][f"IRR{v}"][key_map[t]] for v in irr_vals]
        opts = style(t)
        if t == W:
            opts.update(color="#5B9BD5", ls="--", mfc="white", label="Ours-Det (fixed smooth)")
        a.errorbar(irr_vals, [r[0] for r in vals],
                   yerr=[r[1] for r in vals] if len(vals[0]) == 9 else None,
                   **opts, capsize=1.4, elinewidth=.65)
        top_handles.append(Line2D([], [], **opts))
    f.legend(handles=top_handles, loc="center", bbox_to_anchor=(.5, .955), ncol=5, fontsize=6.35, columnspacing=.80)
    a.set_xticks(irr_vals)
    a.tick_params(labelbottom=False)

    b = axis(f, .077, .212, .265, .220, "", "Image rejection IRR (dB)", "Weight")
    g_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["gate_mean"] for n in irr_vals]
    s_old = [D32["n6_irr_gates"][f"IRR{n}"]["V31_Ours_Det"]["smoothing_mean"] for n in irr_vals]
    s_js = [D32["n6_irr_gates"][f"IRR{n}"]["N6_JS_Smooth_Ours"]["smoothing_mean"] for n in irr_vals]
    b.plot(irr_vals, g_js, color="#053B75", marker="o", ms=2.8, lw=1.1, label=r"$g_{\rm WL}$")
    b.plot(irr_vals, s_old, color="#B03E52", marker="x", ms=3.0, lw=.95, ls=":", label=r"$\lambda$ (fixed)")
    b.plot(irr_vals, s_js, color=TEAL, marker="^", ms=2.8, lw=1.05, ls="--", label=r"$\lambda_{\rm EB}$ (null-var)")
    b.set(xticks=irr_vals, yticks=[0, .5, 1], ylim=(-.08, 1.08))
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.46), ncol=3, fontsize=5.85, handlelength=1.1, columnspacing=.55)

    i = 1
    diag = D["fisher"][i]
    with np.load(ROOT / f"cache/v31/projection_{i}.npz") as data:
        xyz = data["xyz"]
    np.testing.assert_allclose(xyz.mean(1), diag["kodak_centroids"], rtol=1e-6)
    h = f.add_axes([.356, .207, .322, .598], projection="3d")
    h.view_init(elev=22, azim=-53)
    h.tick_params(labelsize=6, pad=-4)
    h.set(xlabel="LD1", ylabel="LD2", zlabel="LD3", xticks=[-80, -20, 40], yticks=[-30, 10, 60], zticks=[-20, 0, 15])
    for dim in [h.xaxis, h.yaxis, h.zaxis]:
        dim.labelpad = -5
        dim.pane.fill = False
        dim._axinfo["grid"].update(linewidth=.4, color="#D3E1E8")
    f.text(.515, .825, "(b) Held-out Fisher space", ha="center", weight="bold", fontsize=8)
    f.text(.862, .825, "(c) Planar views", ha="center", weight="bold", fontsize=8)
    u = axis(f, .762, .565, .213, .218, "", "", "LD2")
    v = axis(f, .762, .181, .213, .218, "", "", "LD3")
    for ax, xlab in [(u, "LD1"), (v, "LD2")]:
        ax.set_xlabel(xlab, labelpad=0)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=6.5, pad=1)
    handles = []
    for j, (c, cloud) in enumerate(zip(C, xyz)):
        opts = dict(color=[BLUE, RED, GOLD, TEAL, VIOLET][j], marker="o^sDP"[j], s=3, linewidths=0, alpha=.4)
        h.scatter(*cloud.T, depthshade=False, **opts)
        u.scatter(*cloud[:, :2].T, **opts)
        v.scatter(*cloud[:, 1:].T, **opts)
        handles.append(Line2D([], [], ls="", color=opts["color"], marker=opts["marker"], ms=4, label=c))
    f.legend(handles=handles, ncol=5, loc="center", bbox_to_anchor=(.518, .172), handlelength=.7, columnspacing=.69)
    f.text(.685, .031, f"Validation-fitted diagnostic   ·   Three-seed Kodak mean {accuracy():.1f}%", ha="center", fontsize=6.9)
    save(f, 3)


def plate():
    data = json.loads((CACHE / "plate.json").read_text())
    assert data["device"] == "cpu" and data["base_seed"] == D["training"]["seeds"][0]
    f = canvas(4.05)
    headings = ["Original", "BPG + 5G NR\nEVM-CQI, clipped LLR", "Hua-ICL\n(Gauss)", "Chu-ICL\n(matched pilot)",
                "Ours-Det\n" + r"$\alpha=0$", "Ours-Perc\n" + r"$\alpha=1$"]
    for j, (stem, c, x, y) in enumerate([("kodim08", "C2", 548, 220), ("kodim23", "C3", 115, 166)]):
        top = .885 - .439 * j
        for i, (key, title) in enumerate(zip(["src", "bpg", "icl", "chu_icl", "det_a0", "perc_a1"], headings)):
            left = .004 + i * .166
            if not j:
                f.text(left + .08, .948, title, ha="center", va="center", fontsize=6.9, weight="bold",
                       color=[INK, RED, GOLD, TEAL, BLUE, ORANGE][i])
            pic = np.asarray(Image.open(CACHE / f"{stem}_{key}.png"))
            assert pic.shape == (512, 768, 3)
            for k, im in enumerate([pic, pic[y:y + 104, x:x + 156]]):
                a = f.add_axes([left, top - .191 - .197 * k, .16, .191])
                a.axis("off")
                a.imshow(im, interpolation="none")
                if k == 0:
                    for color, lw in [(INK, 1.35), ("#FFE87B", .68)]:
                        a.add_patch(Rectangle((x - .5, y - .5), 156, 104, fill=False, ec=color, lw=lw))
            if i:
                ps, lp = data["images"][stem][key]
                label = f"{ps:.2f} / {lp:.4f}"
            else:
                label = f"{stem}   ·   {c}"
            f.text(left + .08, top - .419, label, ha="center", va="center", fontsize=7.3, weight="bold" if not i else "normal")
    save(f, 4)


def control():
    f = canvas(3.11)
    tags = [L, G, H, W]
    legend(f, tags, .655, .93, 4, fontsize=6.8, columnspacing=.88)
    f.text(.17, .948, r"(a) One model, increasing $\alpha$", weight="bold", ha="center", fontsize=7.6)
    f.text(.17, .872, r"$0\,\rightarrow\,0.25\,\rightarrow\,0.5\,\rightarrow\,0.75\,\rightarrow\,1$", ha="center")
    for i, m in enumerate([3, 2]):
        a = axis(f, .082, .546 - i * .355, .218, .278, "", "" if i == 0 else PSNR,
                 ["LPIPS-VGG", "LPIPS-Alex"][i])
        for c, color, mark in [("C2", BLUE, "o"), ("C4", RED, "^")]:
            vals = np.array([D["alpha"][c][k] for k in sorted(D["alpha"][c], key=float)])
            a.errorbar(vals[:, 0, 0], vals[:, m, 0], xerr=vals[:, 0, 1], yerr=vals[:, m, 1],
                       marker=mark, color=color, lw=1, elinewidth=.65, ms=3, label=c, capsize=1)
            a.plot(vals[0, 0, 0], vals[0, m, 0], marker=mark, zorder=5, ms=4.3, mec=color, mfc="white")
        a.yaxis.set_major_locator(MaxNLocator(3))
        a.set_xticks([26.3, 27, 27.7])
        if not i:
            a.tick_params(labelbottom=False)
    f.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.187, .035), ncol=2)
    a = axis(f, .406, .22, .234, .521, "(b) C2 · multi-rate", "Nominal CBR")
    ks = sorted({k for k, r in D["rates"]})
    for t in tags:
        trend(a, range(len(ks)), [row("C2" if k == 32 else f"C2_k{k}_R4", t) for k in ks], t)
    a.set_xticks(range(len(ks)), [f"1/{1536 // k}" for k in ks])
    a.margins(x=.15)
    a = axis(f, .745, .458, .231, .283, "(c) C5 · stale CQI")
    sweep(a, "stale", tags)
    a.tick_params(labelbottom=False)
    a.yaxis.set_major_locator(MaxNLocator(3))
    a = axis(f, .745, .22, .231, .183, "", "Nominal SNR (dB)", "Digital PSNR (dB)")
    sweep(a, "stale", [B])
    a.set_yticks([13, 17, 21])
    legend(f, [B], .861, .04, 1)
    save(f, 5)


def scaling():
    f = canvas(2.75)
    tags = [L, H, W]
    legend(f, tags, .5, .932, 3)
    rs = sorted({r for k, r in D["rates"]})
    a = axis(f, .08, .26, .23, .486, "(a) C2, C4, C5", "Pilots per frame")
    for t in tags:
        vals = []
        for r in rs:
            data = np.array([row(c if r == 4 else f"{c}_k32_R{r}", t) for c in ("C2", "C4", "C5")])
            agg = data.mean(0)
            if agg.size == 9:
                agg[1] = agg[2:5].std(ddof=1)
            vals.append(agg)
        trend(a, range(len(rs)), vals, t)
    a.set_xticks(range(len(rs)), [str(16 * r) for r in rs])
    a = axis(f, .418, .26, .23, .486, "(b) Residual CFO", "Drift per block (degrees)")
    sweep(a, "drift", tags)
    a = axis(f, .752, .26, .222, .486, "(c) A800 equalizer", r"Payload length $N_d$", "Latency (ms)")
    lengths = list(map(int, LAT))
    for t in tags:
        for mode in ["eager", "graph"]:
            opts = style(t)
            opts.update(ls="-" if mode == "eager" else "--", mfc=opts["color"] if mode == "eager" else "white")
            a.plot(lengths, [latency(n, t, mode) for n in lengths], **opts)
    a.set_yscale("log")
    a.set_xticks(lengths)
    a.set_yticks([.1, .2, .5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    a.minorticks_off()
    f.legend(handles=[Line2D([], [], color=INK, ls=s, lw=1.2, label=l) for s, l in
             [("-", "Eager (scripted WL anchor)"), ("--", "CUDA Graph replay")]],
             loc="center", bbox_to_anchor=(.716, .052), ncol=2)
    save(f, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", choices=range(7), default=range(7))
    parser.add_argument("--reuse-plate", action="store_true", help="Reuse the CPU render in cache/step3")
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    if {0, 4}.intersection(args.only) and not args.reuse_plate:
        subprocess.run([sys.executable, str(ROOT / "scripts/v31_plate.py")], check=True)
    for n in args.only:
        if n == 0:
            subprocess.run([sys.executable, str(ROOT / "scripts/build_editable_figA0_architecture.py")], check=True)
        else:
            [main_plot, probes, fisher, plate, control, scaling][n - 1]()
        if args.copy_to:
            args.copy_to.mkdir(exist_ok=True, parents=True)
            for ext in ("pdf", "png"):
                shutil.copy2(FIG / f"figA{n}_{STEMS[n]}.{ext}", args.copy_to)


if __name__ == "__main__":
    main()
