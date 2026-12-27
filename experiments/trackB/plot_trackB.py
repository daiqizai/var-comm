"""Publication panels from Track B macro estimates and physical entropy draws."""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache/trackB"
OUT = ROOT / "figures"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlepad": 12, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#253746", "text.color": "#172B3A",
    "axes.edgecolor": "#94A3AE", "xtick.color": "#344A5B", "ytick.color": "#344A5B",
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "lines.linewidth": 2, "lines.markersize": 6,
})
blue, red, teal, purple, gold, gray = "#0F4D92", "#B64342", "#138579", "#88508E", "#C77B19", "#637280"
COLORS = [gray, gold, purple, teal, blue, red]
MARKS = ["o", "s", "^", "D", "o", "v"]
NAMES = ["Standard", "Matched random", "Weak-only", "Equal prefix", "2-bit Kappa", "Continuous"]
CORE = [0, 3, 4]
SHORT = ["Balanced", "Moderate", "Rank 2", "Rank 1", "Fixed mod.", "Fixed R1", "Rayleigh",
         "Kron 0.70", "Kron 0.92", "Rician", "Keyhole"]
B1 = json.loads((RESULTS / "trackB_b1_kappa_matryoshka_3seed.json").read_text())
M = B1["macro"]
METHODS = B1["methods"]
CHANNELS = [f"{a}/{b}" for a, b, _ in B1["channels"]]
HIGH, MID, LOW, ALL = [k for k in M if k.startswith("regime/")]
PHYS = "regime/Physical5"


def base(title, subtitle):
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    fig.text(.047, .952, title, fontsize=20, weight="bold")
    fig.text(.048, .916, subtitle, fontsize=11.4, color=gray)
    return fig


def panel(f, i, title, ylabel="", left=0., right=0., grid=True):
    x = [.085, .572][i % 2]
    y = [.565, .111][i // 2]
    f.text(x-.024, y+.316, "ABCD"[i], fontsize=12, weight="bold", color="white",
           bbox=dict(boxstyle="round,pad=.23", facecolor=blue, edgecolor="none"))
    f.text(x+.008, y+.316, title, weight="bold", fontsize=13)
    if not grid:
        return x, y
    return axis(f, [x+left, y, .399-left-right, .282], ylabel)


def axis(f, rect, label):
    ax = f.add_axes(rect)
    ax.set_ylabel(label)
    ax.grid(axis="y", color="#DFE6EB", linewidth=.8)
    ax.tick_params(length=3, labelsize=10)
    return ax


def line(ax, x, y, i, **kw):
    style = dict(color=COLORS[i], marker=MARKS[i], label=NAMES[i],
                 lw=2.3 if i == 4 else 1.7, ls="--" if i in (0, 5) else "-",
                 mfc="white" if i in (0, 5) else COLORS[i], mew=1.3)
    ax.plot(x, y, **{**style, **kw})


def legend(f, handles, x, y, cols, size=10, spacing=1.4):
    f.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=cols,
             columnspacing=spacing, handlelength=2, handletextpad=.55, fontsize=size)


def method_key(indices):
    return [Line2D([], [], marker=MARKS[i], color=COLORS[i], label=NAMES[i],
                   ls="--" if i in (0, 5) else "-", mfc="white" if i in (0, 5) else COLORS[i])
            for i in indices]


def finish(f, i):
    path = OUT / f"trackB_fig{i}"
    for ext in ("pdf", "png"):
        f.savefig(path.with_suffix("." + ext), dpi=300, facecolor="white",
                  metadata={"Creator": "Track B"})
    f.savefig(CACHE / f"trackB_preview{i}.png", dpi=95)
    plt.close(f)
    print(path, flush=True)


def b1(key, i, metric="psnr", field="seed_mean"):
    return M[key][field][METHODS[i]][metric]


def b2(name, key=ALL, metric="psnr", field="seed_mean"):
    table = B2["temporal_aging"][name] if name.endswith("_aging") else B2[name]
    return np.asarray(table["macro"][key][field])[:, table["metrics"].index(metric)]


def figure1(entropy):
    f = base("Two feedback bits narrow the spectrum trade-off",
             "Study B1   /   Four datasets weighted equally   ·   5, 12 and 20 dB   ·   Three training seeds   ·   CBR 1/12")
    x, y = panel(f, 0, "Spectrum entropy and prefix weights", grid=False)
    a = axis(f, [x+.035, y, .167, .28], "")
    b = axis(f, [x+.255, y, .148, .28], "")
    for ax in (a, b):
        for k, col in enumerate([gold, purple, teal, blue]):
            ax.axvspan(.25*k, .25*(k+1), color=col, alpha=.085, ec="none")
        ax.set_xticks(np.arange(5)/4, ["0", ".25", ".50", ".75", "1"], fontsize=9)
        ax.set_xlim(-.025, 1.025)
    idx = np.argsort(entropy)
    a.set_yticks(np.arange(11), [SHORT[i] for i in idx], fontsize=9)
    a.hlines(np.arange(11), 0, entropy[idx], color="#B7C5CE", lw=1.4)
    a.scatter(entropy[idx], np.arange(11), s=34, color=blue, zorder=3)
    a.set_xlabel(r"Mean $H_{\mathrm{spec}}$")
    t = np.linspace(0, 1, 401)
    w = (1+np.cos(np.pi*np.clip((t-.2)/.4, 0, 1)))/8
    for v, col, label in [(1-3*w, blue, r"$w_4$"), (w, teal, r"$w_1, w_2, w_3$")]:
        b.plot(t, v, lw=2.4, color=col, label=label)
        b.scatter(t[50::100], v[50::100], s=38, color=col, zorder=3)
    b.set_xlabel(r"Feedback $\hat{h}$")
    b.set_yticks([0, .25, .5, .75, 1])
    b.set_ylim(-.045, 1.05)
    b.text(.82, .88, r"$w_4$", ha="center", color=blue, weight="bold")
    b.text(.77, .115, r"$w_1,w_2,w_3$", ha="center", color=teal)
    a = panel(f, 1, "High and low entropy frontier", "Low-entropy PSNR (dB)")
    a.set_xlabel("High-entropy PSNR (dB)")
    a.grid(axis="x", color="#DFE6EB", lw=.8)
    a.set_xlim(22.62, 24.12)
    a.set_ylim(21.38, 22.88)
    a.plot([b1(HIGH, i) for i in (3, 4, 0)], [b1(LOW, i) for i in (3, 4, 0)],
           ls=":", lw=1.6, color="#84949F")
    for i in [0, 1, 2, 3, 5, 4]:
        xx, yy = b1(HIGH, i), b1(LOW, i)
        if i < 4:
            a.errorbar(xx, yy, xerr=b1(HIGH, i, field="seed_std"),
                       yerr=b1(LOW, i, field="seed_std"), color=COLORS[i],
                       marker=MARKS[i], lw=1.35, capsize=3, ms=7)
        else:
            a.scatter(xx, yy, color=COLORS[i], marker=MARKS[i], s=155 if i==5 else 41,
                      zorder=4, edgecolor="white", linewidth=.6)
    a.text(.04, .08, "Whiskers show ±1 seed SD", transform=a.transAxes, color=gray, fontsize=9)
    # The nearby Kappa points have separate marginal intervals to avoid occlusion.
    for left, regime, title in [(.31, HIGH, "High"), (.565, LOW, "Low")]:
        mini = a.inset_axes([left, .235, .20, .245])
        for j, i in enumerate([5, 4]):
            mini.errorbar(b1(regime, i), j, xerr=b1(regime, i, field="seed_std"),
                          marker=MARKS[i], color=COLORS[i], lw=1.4, capsize=2, ms=5)
        mini.set_title(title + " (dB)", fontsize=9, pad=3, weight="normal")
        mini.set_ylim(-.55, 1.55)
        mini.set_yticks([])
        mini.tick_params(axis="x", labelsize=8, length=2)
        mini.spines["left"].set_visible(False)
        mini.set_xticks([23.66, 23.74] if regime == HIGH else [22.56, 22.60])
        mini.ticklabel_format(useOffset=False, axis="x")
    for ix, ids, title in [(2, range(6), "Controlled singular spectra"),
                           (3, range(6, 11), "Physical MIMO channels")]:
        a = panel(f, ix, title, "PSNR (dB)")
        for j, i in enumerate([0, 1, 2, 3, 5, 4]):
            line(a, np.arange(len(ids)) + .047*(j-2.5),
                 [b1(CHANNELS[k], i) for k in ids], i, ms=5.5)
        a.set_xticks(range(len(ids)), [("Rician\n10 dB" if k==9 else SHORT[k]) for k in ids],
                     fontsize=9)
        a.set_ylim(20.48, 24.4)
    legend(f, method_key(range(6)), .51, .023, 6, 10.5, 2.1)
    finish(f, 1)


def figure2():
    f = base("What does packet ordering contribute?",
             "Study B1   /   Paired differences use the same images and noise   ·   Weak shuffling fixes mode 1 and deranges modes 2–4")
    a = panel(f, 0, "PSNR gains from ordered training", "Paired gain (dB)")
    keys = [HIGH, MID, LOW, ALL]
    names = ["High", "Mid", "Low", "All 11"]
    a.axhline(0, color=gray, lw=1)
    for j, (i, k, lab) in enumerate([(2, 1, "Weak-only − matched"), (3, 2, "Prefix − weak-only"),
                                     (4, 2, "2-bit − weak-only")]):
        key = METHODS[i]+" minus "+METHODS[k]
        m, lo, hi = np.array([M[r]["contrasts"][key]["psnr"]["mean_95"] for r in keys]).T
        a.errorbar(np.arange(4)+.19*(j-1), m, yerr=[m-lo, hi-m], ls="none", label=lab,
                   marker=MARKS[i], color=COLORS[i], lw=1.65, capsize=4, ms=6)
    a.set_xticks(range(4), names)
    a.margins(x=.12, y=.12)
    a.set_ylabel("PSNR gain with 95% CI (dB)")
    legend(f, a.get_legend_handles_labels()[0], .282, .497, 3, 9, .95)
    a = panel(f, 1, "Loss under counterfactual gain shuffling", "PSNR loss (dB)")
    ranks = [0, 1, 2, 3, 10]
    for j, i in enumerate([2, 3, 4]):
        for metric, ls in [("order_db", "-"), ("weak_order_db", "--")]:
            line(a, np.arange(len(ranks)) + .064*(j-1),
                 [b1(CHANNELS[k], i, metric) for k in ranks], i, ls=ls, ms=5,
                 mfc="white" if ls == "--" else COLORS[i])
    a.set_xticks(range(5), [SHORT[k] for k in ranks])
    legend(f, [Line2D([], [], color=gray, label="All four modes"),
               Line2D([], [], color=gray, ls="--", label="Weak modes only")], .772, .497, 2)
    for ix, k, title, label in [(2, "lpips_alex", "Perceptual distortion", "LPIPS (AlexNet)   ↓"),
                                (3, "dinov2_cos", "Semantic fidelity", "DINOv2 cosine   ↑")]:
        a = panel(f, ix, title, label)
        for j, i in enumerate([0, 1, 2, 3, 4]):
            line(a, np.arange(4)+.025*(j-2), [b1(r, i, k) for r in keys], i)
        a.set_xticks(range(4), names)
        a.margins(x=.10, y=.12)
    legend(f, method_key(range(5)), .51, .032, 5, 10.5, 2.3)
    finish(f, 2)


def figure3():
    f = base("Feedback precision and channel tracking",
             "Study B2   /   Three seeds   ·   Aging and pilot tests average five physical channels   ·   CBR 1/12")
    a = panel(f, 0, "Feedback budget", "PSNR (dB)")
    for group, i, name in [(HIGH, 4, "High entropy"), (ALL, 3, "All 11"), (LOW, 2, "Low entropy")]:
        line(a, np.arange(6), b2("bit_budget", group), i, label=name)
    a.set_xticks(range(6), ["0", "0 matched", "1", "2", "3", "∞"])
    a.margins(x=.08, y=.12)
    legend(f, a.get_lines(), .285, .498, 3)
    x, y = panel(f, 1, "Bit errors and blockage vs. current feedback", grid=False)
    a = axis(f, [x+.008, y, .137, .282], "Δ PSNR (dB)")
    for group, i in [(HIGH, 4), (ALL, 3), (LOW, 2)]:
        val = b2("ber_sweep", group)[2:]
        line(a, [0, 1, 2], val-val[0], i)
    a.set_xticks(range(3), ["0%", "5%", "15%"])
    a.set_xlabel("Feedback BER")
    a.margins(x=.1, y=.12)
    b = axis(f, [x+.207, y, .192, .282], "")
    for key, i, name in [(0, 4, "Balanced"), (6, 3, "Rayleigh"), (8, 2, "Kron 0.92"), (10, 1, "Keyhole")]:
        v = b2("stale_bin_mismatch", CHANNELS[key])
        line(b, np.arange(4)+.025*(i-2.5), v[1:]-v[0], i, label=name, ms=5)
    b.set_xticks(range(4))
    b.set_xlabel("Forced feedback bin")
    b.margins(x=.09, y=.12)
    legend(f, b.get_lines(), .78, .487, 4, 9, 1.)
    a = panel(f, 2, "Outdated feedback and precoding", "PSNR (dB)")
    for mode, ls in [("semantic_only_aging", "-"), ("joint_precoder_and_semantic_aging", "--")]:
        vals = b2(mode, PHYS).reshape(4, 3)
        for j, i in enumerate(CORE):
            line(a, np.arange(4)+.055*(j-1), vals[:, j], i, ls=ls,
                 mfc="white" if ls=="--" else COLORS[i])
    a.set_xticks(range(4), ["1.0", "0.9", "0.7", "0.0"])
    a.set_xlabel(r"Temporal correlation $\rho_{\mathrm{time}}$")
    legend(f, [Line2D([], [], color=gray, label="Stale feedback"),
               Line2D([], [], color=gray, ls="--", label="Stale feedback and precoder")],
           .285, .022, 2)
    a = panel(f, 3, "Imperfect pilot CSI", "PSNR (dB)")
    vals = b2("pilot_csi", PHYS).reshape(3, 3)
    for j, i in enumerate(CORE):
        line(a, np.arange(3)+.032*(j-1), vals[:, j], i)
    a.set_xticks(range(3), ["Perfect", "−20 dB", "−10 dB"])
    a.set_xlabel("Pilot NMSE")
    legend(f, method_key(CORE), .77, .022, 3, 10)
    finish(f, 3)


def figure4():
    f = base("Power allocation and the channel bandwidth ratio",
             "Study B2   /   Equal power and KKT waterfilling at CBR 1/12   ·   Rate sweeps use equal power   ·   Three training seeds")
    a = panel(f, 0, "Equal power and waterfilling", "PSNR (dB)")
    b = panel(f, 1, "Waterfilling gain with paired 95% intervals", "Δ PSNR (dB)")
    keys = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    for ax in (a, b):
        ax.set_xticks(range(11), [SHORT[k] for k in keys], rotation=38, ha="right", fontsize=9)
        ax.margins(x=.045, y=.12)
        ax.axvline(5.5, color="#A6B5C0", ls=":", lw=1.1)
    b.axhline(0, color=gray, lw=1)
    for j, i in enumerate(CORE):
        xx = np.arange(11)+.22*(j-1)
        eq = [b2("waterfilling", CHANNELS[k], "eq_psnr")[j] for k in keys]
        wf = [b2("waterfilling", CHANNELS[k], "wf_psnr")[j] for k in keys]
        a.vlines(xx, eq, wf, color=COLORS[i], lw=1.7)
        for val, fill in [(eq, "white"), (wf, COLORS[i])]:
            a.scatter(xx, val, s=26, facecolors=fill, edgecolors=COLORS[i], lw=1.35, zorder=3)
        gain = np.array([b2("waterfilling", CHANNELS[k], "wf_gain_db")[j] for k in keys])
        lo, hi = np.array([b2("waterfilling", CHANNELS[k], "wf_gain_db", "mean_95")[j]
                           for k in keys]).T
        b.errorbar(xx, gain, yerr=[gain-lo, hi-gain], color=COLORS[i], marker=MARKS[i],
                   ls="none", ms=4.5, capsize=2.5, lw=1.4)
    legend(f, [Line2D([], [], marker="o", mfc=fill, color=gray, ls="none", label=name)
               for fill, name in [("white", "Equal power"), (gray, "Waterfilling")]],
           .285, .472, 2)
    legend(f, method_key(CORE), .762, .472, 3, 10.5)
    a = panel(f, 2, "Rate–distortion by entropy regime", "PSNR (dB)")
    for key, ls in [(HIGH, "-"), (LOW, "--")]:
        val = b2("multi_cbr", key).reshape(3, 3)
        for j, i in enumerate(CORE):
            line(a, np.arange(3)+.045*(j-1), val[:, j], i, ls=ls,
                 mfc=COLORS[i] if ls=="-" else "white")
    legend(f, [Line2D([], [], color=gray, label="High entropy"),
               Line2D([], [], color=gray, ls="--", label="Low entropy")], .285, .022, 2)
    x, y = panel(f, 3, "Perception and semantics across all channels", grid=False)
    b = axis(f, [x, y, .158, .282], "LPIPS   ↓")
    c = axis(f, [x+.24, y, .159, .282], "DINOv2 cosine   ↑")
    for ax, k in [(b, "lpips_alex"), (c, "dinov2_cos")]:
        val = b2("multi_cbr", ALL, k).reshape(3, 3)
        for j, i in enumerate(CORE):
            line(ax, np.arange(3)+.05*(j-1), val[:, j], i)
    for ax in [a, b, c]:
        ax.set_xticks(range(3), ["1/24", "1/12", "1/6"])
        ax.set_xlabel("CBR")
        ax.margins(x=.10, y=.12)
    finish(f, 4)


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3"
    B2 = json.loads((RESULTS / "trackB_b2_practical_stress.json").read_text())
    means = []
    for dataset in B1["datasets"]:
        with np.load(CACHE / ("b2_entropy_"+dataset+".npz")) as f:
            assert f["channels"].tolist() == CHANNELS
            means.append(f["values"].mean(0))
    figure1(np.mean(means, 0))
    figure2()
    figure3()
    figure4()
