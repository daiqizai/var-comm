"""Rebuild the four Track A plates from the audited JSONs and paired RGB cache."""

import json
from itertools import combinations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
BLUE, TEAL, PURPLE, GOLD, RED, GRAY = (
    "#0F4D92", "#138579", "#88508E", "#C77B19", "#B64342", "#637280"
)
INK, GRID, LIGHT = "#172B3A", "#DCE5EC", "#EFF5FA"
STREAMS = [BLUE, TEAL, PURPLE, GOLD]
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#A6B6C2",
    "xtick.color": "#344A5B", "ytick.color": "#344A5B", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "lines.linewidth": 2.35,
})


FILES = {
    "a1": "trackA_a1_whitening_and_basis.json",
    "a2": "trackA_a2_robustness_and_scaling.json",
    "a3": "trackA_a3_cross_backbone_vqvae.json",
}


def read(study):
    return json.loads((RESULTS / FILES[study]).read_text())


def text(f, x, y, s, size=12, color=INK, bold=False, ha="left"):
    return f.text(x, y, s, va="center", ha=ha, color=color, fontsize=size,
                  weight="bold" if bold else "normal")


def page(title, subtitle, height=8.1):
    f = plt.figure(figsize=(13, height))
    text(f, .025, .956, title, 20, bold=True)
    text(f, .026, .905, subtitle, 12.5, GRAY)
    return f


def head(f, x, y, letter, title):
    text(f, x, y, letter, 13, BLUE, True)
    text(f, x+.026, y, title, 13.5, bold=True)


def legend(f, x, y, handles, size=11.5, gap=1.25):
    f.legend(handles=handles, ncol=len(handles), loc="center", bbox_to_anchor=(x, y),
             borderaxespad=0, borderpad=0, fontsize=size, columnspacing=gap,
             handletextpad=.48, handlelength=1.65)


def line(label, color, marker, ls="-"):
    return Line2D([], [], color=color, marker=marker, ms=7, ls=ls, label=label)


def stream_key():
    return [Patch(color=c, label=f"Stream {i+1}") for i, c in enumerate(STREAMS)]


def axis(f, box, horizontal=False):
    ax = f.add_axes(box)
    ax.grid(axis="x" if horizontal else "y", lw=.85, color=GRID)
    ax.tick_params(length=3.5, pad=5)
    if horizontal:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    return ax


def rows(ax, names, size=11.5):
    ax.set_ylim(len(names)-.45, -.55)
    ax.set_yticks(range(len(names)), names, fontsize=size)


def dot(ax, y, triple, c, marker="o", ms=7):
    v, lo, hi = triple
    ax.errorbar(v, y, xerr=[[v-lo], [hi-v]], color=c, fmt=marker, ms=ms,
                capsize=3.2, elinewidth=1.8, capthick=1.45)


def right(ax, y, s, color, bold=False, size=11.5):
    ax.text(1.04, y, s, transform=ax.get_yaxis_transform(), va="center", fontsize=size,
            color=color, weight="bold" if bold else "normal")


def energy(ax, cal, names, labels, all_values=False):
    data = np.array([cal[n]["energy_pct"] for n in names])
    np.testing.assert_allclose(data.sum(1), 100)
    rows(ax, labels)
    left = np.zeros(len(names))
    for j, (c, vals) in enumerate(zip(STREAMS, data.T)):
        ax.barh(range(len(vals)), vals, height=.7, left=left, color=c, edgecolor="white", lw=.85)
        if j == 0 or all_values:
            for i, v in enumerate(vals):
                ax.text(left[i]+v/2, i, f"{v:.1f}" if all_values else f"{v:.2f}",
                        va="center", ha="center", color="white" if j < 3 else "#191919",
                        weight="bold", fontsize=11)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Pooled energy share (%)")


def save(f, name):
    # Use the same renderer and resolution as the PNG. Matplotlib creates
    # out-of-view ticks which never get painted, so inspect drawn labels only.
    f.set_dpi(300)
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    labels = list(f.texts)
    for ax in f.axes:
        labels.extend(ax.texts + [ax.xaxis.label, ax.yaxis.label])
        if ax.axison:
            for scale in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(scale.get_view_interval())
                labels.extend(tick.label1 for tick in scale.get_major_ticks()
                              if lo <= tick.get_loc() <= hi)
    for legend_band in f.legends:
        labels.extend(legend_band.get_texts())
    boxes = [(item.get_text(), item.get_window_extent(renderer))
             for item in labels if item.get_visible() and item.get_text()]
    for label, box in boxes:
        assert f.bbox.contains(*box.min) and f.bbox.contains(*box.max), label
    for (a, box), (b, other) in combinations(boxes, 2):
        assert not box.overlaps(other), (name, a, b)
    print(name, len(boxes), "text extents checked")
    for ext in ("pdf", "png"):
        f.savefig(OUT / f"trackA_{name}.{ext}", facecolor="white", dpi=300)
    plt.close(f)


def fig1(a):
    cal = a["calibration_power"]["4"]
    names = ["RawIdentity16", "SpatialHaar16", "SepHaarPCA16", "FullKLT16",
             "SepDCT4x4PCA64", "FullKLT64"]
    labels = ["Raw", "Haar", "Haar–PCA", "KLT16", "DCT–PCA", "KLT64"]
    gap = cal[names[3]]["energy_pct"][0] - cal[names[2]]["energy_pct"][0]
    f = page("Source energy and reconstruction quality under orthogonal routing",
             f"SD 1.5   /   {a['calibration']} calibration images   /   Four test sets   /   "
             f"4×4 MIMO   /   Three channels   /   0, 6 and 12 dB", 8.9)
    head(f, .025, .836, "A", "Stream energy by basis")
    head(f, .385, .836, "B", "Wiener PSNR ↑")
    head(f, .743, .836, "C", "DDIM-4 LPIPS ↓")
    legend(f, .198, .78, stream_key(), 10.5, .7)
    legend(f, .68, .78, [line("Raw", GRAY, "o", ""), line("Natural", BLUE, "o", ""),
                         line("EqCal (β=0)", TEAL, "D", ""), line("95% bootstrap CI", GRAY, "|")])
    ax = axis(f, [.106, .50, .238, .245], True)
    energy(ax, cal, names, labels)
    text(f, .026, .376, f"KLT16 gains {gap:.2f} percentage points over Haar–PCA on stream 1.", 11, BLUE)
    basis = ["RawIdentity16_Nat"] + [
        n+s for s in ("_Nat", "_EqCal") for n in (names[2], names[3], names[4])]
    for j, (rx, metric, x, w, lim, ticks) in enumerate([
        ("Wiener", "psnr", .495, .152, (15.3, 20.9), [16, 18, 20]),
        ("DDIM_S4", "lpips_alex", .735, .18, (.317, .522), [.35, .40, .45, .50]),
    ]):
        ax = axis(f, [x, .50, w, .245], True)
        vals = [a["basis_macro"][rx+"/all"]["scores"][b][metric] for b in basis]
        rows(ax, ["Raw", "Haar–PCA", "KLT16", "DCT–PCA", "Haar–PCA", "KLT16", "DCT–PCA"]
             if not j else [""]*7)
        ax.set(xlim=lim, xticks=ticks, xlabel="LPIPS" if j else "PSNR (dB)")
        ax.axhspan(3.5, 6.5, fc=LIGHT, zorder=-1)
        best = np.argmin(np.array(vals)[:, 0] * (1 if j else -1))
        for i, data in enumerate(vals):
            c = GRAY if i == 0 else BLUE if i <= 3 else TEAL
            dot(ax, i, data, c, "D" if i >= 4 else "o", 6.5)
            right(ax, i, f"{data[0]:.4f}" if j else f"{data[0]:.2f}", c, i == best)
    text(f, .551, .376, f"EqCal   /   Haar–PCA vs. KLT16 LPIPS gap  {abs(vals[4][0]-vals[5][0]):.4f}",
         11, TEAL, True)
    with np.load(RESULTS / "cache/trackA_visual_plate.npz") as plate:
        i = list(plate["datasets"]).index("kodak512")
        k = list(plate["csi_nmse_db"]).index("perfect")
        head(f, .025, .327, "D", "Kodak 01   ·   perfect CSI")
        text(f, .975, .327, f"4×4 {plate['channel']}   /   {plate['snr_db']} dB   /   "
             f"seed {plate['seed']}   /   PSNR (dB)  /  LPIPS", 11.5, GRAY, ha="right")
        captions = ["Reference", "Raw · DDIM-4", "MMSE · Wiener", "MMSE · DDIM-4",
                    "Natural · DDIM-4", "EqCal · DDIM-4"]
        for j, img in enumerate(plate["rgb"][i, k]):
            x = .025 + j*.1595
            ax = f.add_axes([x, .084, .152, .222])
            ax.imshow(img)
            ax.set_axis_off()
            text(f, x+.076, .057, captions[j], 11.1, TEAL if j == 5 else INK, True, "center")
            s = f"{plate['psnr'][i,k,j]:.2f}  /  {plate['lpips_alex'][i,k,j]:.4f}" if j else "Original crop"
            text(f, x+.076, .024, s, 11.2, GRAY, ha="center")
    save(f, "fig1_mechanism_and_basis")


def fig2(a):
    f = page("Power allocation depends on the receiver",
             "Haar–PCA   /   4×4 MIMO   /   A–C include all channels    •    D uses Rayleigh and Kron0.85")
    head(f, .025, .836, "A", "Wiener reconstruction")
    head(f, .527, .836, "B", "DDIM-4 reconstruction")
    series = [("snr0", "0 dB", RED, "^"), ("snr6", "6 dB", GOLD, "s"),
              ("snr12", "12 dB", TEAL, "D"), ("all", "Macro", BLUE, "o")]
    legend(f, .495, .78, [line(s, c, m, "--" if s == "6 dB" else "-") for _, s, c, m in series] +
           [line("MMSE waterfill", GRAY, "X", ""), line("Per-image blind", GRAY, "P", "")])
    main = a["sweep_4step_macro"]
    keys = list(main["Wiener/all"]["scores"])
    assert keys[0] == "Beta_0.00_EqCal" and keys[4] == "Beta_1.00_Nat"
    for left, rx, metric, ylabel in [(.08, "Wiener", "psnr", "PSNR (dB) ↑"),
                                    (.585, "DDIM_S4", "lpips_alex", "LPIPS ↓")]:
        ax = axis(f, [left, .523, .39, .215])
        ax.axvspan(4.55, 7.15, color=LIGHT, zorder=-2)
        ax.set_xlim(-.27, 7.15)
        for j, (key, _, c, mk) in enumerate(series):
            scores = main[rx+"/"+key]["scores"]
            v = [scores[k][metric][0] for k in keys]
            ax.plot(range(5), v[:5], color=c, marker=mk, ms=5 if j == 3 else 7,
                    mfc=c if j != 1 else "white", mew=1.3, ls="--" if j == 1 else "-",
                    lw=2.5 if j == 3 else 1.9)
            for x, marker, y in zip([5.28, 6.55], ["X", "P"], v[5:]):
                ax.scatter(x+(j-1.5)*.20, y, s=80, marker=marker, color=c, ec="white", lw=.6, zorder=4)
        ax.set_xticks([0, 1, 2, 3, 4, 5.28, 6.55], ["0", ".25", ".50", ".75", "1", "MMSE", "Blind"])
        ax.set_ylabel(ylabel)
        ax.margins(y=.14)
        ax.text(.31, -.272, "Whitening exponent β", ha="center", transform=ax.transAxes, fontsize=11)
        note = f"MMSE  {v[5]:.2f} dB" if rx == "Wiener" else f"EqCal  {v[0]:.4f}"
        ax.text(.83, -.272, note, ha="center", color=BLUE, weight="bold",
                transform=ax.transAxes, fontsize=11)
    head(f, .025, .404, "C", "EqCal minus natural power")
    head(f, .527, .404, "D", "DDIM sampling depth")
    legend(f, .277, .35, [line("Wiener", PURPLE, "s", ""), line("DDIM-4", TEAL, "o", "")])
    ax = axis(f, [.167, .093, .303, .215], True)
    rows(ax, ["PSNR / 1 dB", "MS-SSIM / .05", "−LPIPS / .05", "DINOv2 / .10"])
    ax.axvline(0, color=GRAY, lw=1.25)
    ax.axvspan(0, 1.04, color="#F0F8F6", zorder=-2)
    for j, (metric, scale) in enumerate([("psnr", 1), ("ms_ssim", .05),
                                         ("lpips_alex", -.05), ("dinov2_cos", .1)]):
        for rx, shift, c, mk in [("Wiener", -.155, PURPLE, "s"), ("DDIM_S4", .155, TEAL, "o")]:
            data = main[rx+"/all"][keys[0]+" minus comparator"][keys[4]][metric]
            v, lo, hi = np.array(data)/scale
            dot(ax, j+shift, (v, min(lo, hi), max(lo, hi)), c, mk)
    ax.set(xlim=(-.65, 1.04), xticks=[-.5, 0, .5, 1], xlabel="Scaled gain with 95% CI   →   favors EqCal")
    steps = [2, 4, 8, 12]
    ax = axis(f, [.585, .093, .39, .215])
    handles = []
    for i, (label, c, mk) in enumerate(zip(["β=0", ".25", ".50", ".75", "1", "MMSE"],
                                           [TEAL, BLUE, GRAY, PURPLE, RED, GOLD], "o^sDvX")):
        v = [a["sweep_steps_macro"][f"DDIM_S{s}/all"]["scores"][keys[i]]["lpips_alex"][0]
             for s in steps]
        ls = "--" if i == 5 else "-"
        ax.plot(steps, v, color=c, marker=mk, ms=6, ls=ls, lw=2)
        handles.append(line(label, c, mk, ls))
    legend(f, .762, .35, handles, 10.4, .69)
    fast = a["sweep_steps_macro"]["DDIM_S2/all"]["scores"][keys[0]]["lpips_alex"][0]
    ax.set(xticks=steps, ylabel="LPIPS ↓", ylim=(.321, .441),
           xlabel=f"UNet calls     •     EqCal (2)  {fast:.4f}     /     MMSE (12)  {v[-1]:.4f}")
    save(f, "fig2_power_duality_and_steps")


def fig3(a):
    f = page("Power policies under channel estimation error and array scaling",
             "Three paired seeds   /   A–B  4×4 at 6 and 12 dB    •    C–D  perfect CSI at 0, 6 and 12 dB   /   95% image bootstrap CIs")
    series = [("RawIdentity", "Raw", GRAY, "s"), ("OrthoRoute_Natural", "Natural", BLUE, "^"),
              ("OrthoRoute_MMSECal", "MMSE waterfill", GOLD, "X"),
              ("OrthoRoute_EqCal", "EqCal", TEAL, "o")]
    legend(f, .5, .835, [line(s, c, mk) for _, s, c, mk in series], 12, 2.4)
    for i, (title, rx, metric, ylabel) in enumerate([
        ("CSI error and perceptual distance", "DDIM_S4", "lpips_alex", "DDIM-4 LPIPS ↓"),
        ("CSI error and semantic similarity", "DDIM_S4", "dinov2_cos", "DDIM-4 DINOv2 ↑"),
        ("Array size and linear fidelity", "Wiener", "psnr", "Wiener PSNR (dB) ↑"),
        ("Array size and perceptual distance", "DDIM_S4", "lpips_alex", "DDIM-4 LPIPS ↓"),
    ]):
        dx, dy = .5*(i % 2), .35*(i//2)
        head(f, .025+dx, .764-dy, "ABCD"[i], title)
        ax = axis(f, [.088+dx, .514-dy, .38, .211])
        csi = i < 2
        names = ["Perfect", "−20 dB", "−15 dB", "−10 dB"] if csi else ["2×2", "4×4", "8×8"]
        tags = ["nmse_perfect", "nmse_-20", "nmse_-15", "nmse_-10"] if csi else ["M2", "M4", "M8"]
        macro = a["csi_macro" if csi else "scaling_macro"]
        for j, (k, _, c, marker) in enumerate(series):
            v, lo, hi = np.array([macro[f"{rx}/{tag}_all"]["scores"][k][metric] for tag in tags]).T
            ax.errorbar(np.arange(len(tags))+(j-1.5)*.114, v, yerr=[v-lo, hi-v], marker=marker,
                        color=c, lw=2.1, elinewidth=1.35, capsize=3, ms=7, capthick=1.3)
        ax.set_xticks(range(len(tags)), names)
        ax.set_ylabel(ylabel)
        ax.margins(x=.07, y=.12)
    sd = max(a["scaling_macro"][f"DDIM_S4/{tag}_all"]["seed_std"]["OrthoRoute_EqCal"]["psnr"]
             for tag in tags)
    text(f, .026, .047, "Fixed budget   /   1/32 complex symbols per pixel across antennas", 11.5, GRAY)
    text(f, .974, .047, f"DDIM-4 EqCal   /   max. PSNR seed SD  {sd:.3f} dB", 11.5, TEAL, True, "right")
    save(f, "fig3_wireless_robustness_and_scaling")


def fig4(a, c):
    cont, quant = c["macro"]["Continuous_Wiener/all"], c["macro"]["MSVQ_Wiener/all"]
    joint, raw = "JointKLT128_Nat", "RawIdentity32_Nat"
    anti = "JointKLT128_AntiSorted"
    contrasts = cont[joint+" minus comparator"]
    f = page("Routing and power allocation on a second latent backbone",
             f"32-channel VQVAE   /   Continuous Wiener   /   Joint KLT gains "
             f"{contrasts[raw]['psnr'][0]:.2f} dB over raw routing and "
             f"{contrasts[anti]['psnr'][0]:.2f} dB over reversed ordering", 8.4)
    head(f, .025, .833, "A", "Energy by stream")
    head(f, .53, .833, "B", "Routing and the reversal control")
    legend(f, .265, .776, stream_key(), 11.5, 1.2)
    legend(f, .765, .776, [line("Continuous Wiener", BLUE, "o", ""),
                            line("MSVQ Wiener", PURPLE, "s", "")])
    ax = axis(f, [.145, .515, .325, .217], True)
    energy(ax, c["calibration_power"], ["RawIdentity32", "ChannelKLT32", "JointKLT128",
                                         "GlobalDCT16xKLT32"],
           ["Raw", "Channel KLT", "Joint KLT", "Global DCT"], True)
    names = [raw, "RandomOrtho32_Nat", "ChannelKLT32_Nat", joint,
             "GlobalDCT16xKLT32_Nat", "JointKLT128_MMSE_Cal", anti]
    labels = ["Raw", "Random", "Channel KLT", "Joint KLT", "Global DCT", "Joint + MMSE", "Reversed"]
    ax = axis(f, [.667, .515, .305, .217], True)
    rows(ax, labels)
    ax.axhspan(5.55, 6.45, color="#FBEEEE")
    for j, n in enumerate(names):
        x = [t["scores"][n]["psnr"][0] for t in [cont, quant]]
        ax.plot(x, [j, j], color="#B7C6D1", lw=2)
        ax.plot(x[0], j, "o", color=BLUE, ms=7)
        ax.plot(x[1], j, "s", color=PURPLE, ms=6)
    ax.set(xlim=(12.65, 21.5), xticks=[13, 15, 17, 19, 21], xlabel="PSNR (dB) ↑")
    head(f, .025, .393, "C", "Continuous Wiener")
    head(f, .53, .393, "D", "EqCal minus natural power")
    for j, (metric, label, col) in enumerate([("lpips_alex", "LPIPS ↓", RED),
                                            ("dinov2_cos", "DINOv2 cosine ↑", BLUE)]):
        x = .156 + j*.171
        text(f, x+.065, .343, label, 11.5, col, True, "center")
        ax = axis(f, [x, .093, .095, .215], True)
        rows(ax, labels if j == 0 else [""]*len(names))
        ax.set(xlim=(0, .9 if j else .6), xticks=[0, .4, .8] if j else [0, .3, .6])
        ax.tick_params(axis="x", labelsize=10.5)
        for i, n in enumerate(names):
            v = cont["scores"][n][metric][0]
            ax.barh(i, v, height=.57, color=col)
            right(ax, i, f"{v:.4f}", INK, size=10.5)
    ax = axis(f, [.706, .093, .213, .215], True)
    text(f, .754, .343, "Paired PSNR difference with 95% CI", 11.4, GRAY, ha="center")
    eq = "JointKLT128_Beta0.00_EqCal"
    values = [t[eq+" minus comparator"][joint]["psnr"]
              for t in (cont, quant, c["macro"]["MSVQ_Unshrunk/all"])]
    values += [a["sweep_4step_macro"][rx+"/all"]["Beta_0.00_EqCal minus comparator"]
               ["Beta_1.00_Nat"]["psnr"] for rx in ("Wiener", "DDIM_S4")]
    rows(ax, ["VQ · continuous W.", "VQ · MSVQ W.", "VQ · unshrunk", "SD · Wiener", "SD · DDIM-4"])
    ax.axvline(0, color=GRAY, lw=1.45)
    ax.axhline(2.5, color=GRID, lw=1.1)
    ax.set(xlim=(-.28, .70), xticks=[-.2, 0, .2, .4, .6], xlabel="Δ PSNR (dB)")
    for i, data in enumerate(values):
        color = TEAL if data[0] > 0 else PURPLE
        dot(ax, i, data, color, "o" if data[0] > 0 else "s")
        right(ax, i, f"{data[0]:+.3f}", color, True, 11)
    save(f, "fig4_cross_backbone_vqvae")


if __name__ == "__main__":
    a1, a2, a3 = (read(study) for study in ("a1", "a2", "a3"))
    fig1(a1)
    fig2(a1)
    fig3(a2)
    fig4(a1, a3)
