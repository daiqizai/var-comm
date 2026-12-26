"""Rebuild publication panels directly from verified experiment files."""

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#253746",
        "text.color": "#172B3A",
        "axes.edgecolor": "#94A3AE",
        "xtick.color": "#344A5B",
        "ytick.color": "#344A5B",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "lines.linewidth": 2.25,
    }
)
blue, red, teal, purple, gold, gray = (
    "#0F4D92",
    "#B64342",
    "#138579",
    "#88508E",
    "#C77B19",
    "#637280",
)
colors = [gray, gold, teal, purple, blue, red]
files = [
    "fig1_wave1_falsification_laws",
    "fig2_exp3_adardp_pareto_and_isosinr",
    "fig3_exp4_matryoshka_mimo_collapse",
    "fig4_exp5_subband_mimo_diff_and_visuals",
]


def load(i):
    (path,) = (ROOT / "results").glob(f"exp{i}_*.json")
    return json.loads(path.read_text())


def base(title, subtitle):
    f, axs = plt.subplots(2, 2, figsize=(13, 9))
    f.subplots_adjust(left=0.085, right=0.974, top=0.815, bottom=0.09, wspace=0.24, hspace=0.48)
    f.text(0.046, 0.954, title, fontsize=20, weight="bold")
    f.text(0.047, 0.915, subtitle, fontsize=11.5, color=gray)
    return f, axs.flatten()


def finish(f, i):
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "results/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = OUT / files[i - 1]
    for fmt in ["pdf", "png"]:
        f.savefig(path.with_suffix("." + fmt), dpi=300, facecolor="white")
    f.savefig(cache_dir / f"preview{i}.png", dpi=95)
    plt.close(f)


def style(ax, title, label):
    ax.set_title(title, loc="left")
    ax.set_ylabel(label)
    ax.grid(axis="y", color="#DFE6EB", linewidth=0.8)
    ax.tick_params(length=3)


def points(ax, labels, values, cols):
    for i, (label, v, c) in enumerate(zip(labels, values, cols)):
        ax.plot(i, v, "o", color=c, ms=10)
        ax.annotate(
            label,
            (i, v),
            xytext=(0, 11),
            textcoords="offset points",
            color=c,
            ha="center",
            weight="bold",
            fontsize=10,
        )
    ax.margins(y=0.24, x=0.13)


def fig1():
    a = next(
        r
        for r in load(1)["cells"]
        if r["dataset"] == "test150"
        and r["part"] == "learned"
        and r["snr"] == 20
        and r["nmse"] == -5
    )
    b = next(
        r
        for r in load(2)["cells"]
        if r["dataset"] == "test150"
        and r["codec"] == "frozen"
        and r["snr"] == 24
        and r["nmse"] == -5
        and r["rho"] == 0
    )
    f, ax = base(
        "Lower estimation error does not guarantee better images",
        "ImageNet test150   /   CSI NMSE −5 dB   /   Top row: learned codec, 20 dB SNR   /   Bottom row: spread = interleaved, frozen VAE, 24 dB, ρ = 0",
    )
    f.text(
        0.047,
        0.86,
        "Shell power NMSE was 30.5× lower than with the extra pilot. The pilot gained 1.85 dB PSNR.",
        color=blue,
        weight="bold",
    )
    names = ["Global\npilot", "Global\nBayes", "Extra\npilot", "Shell\npilot", "Shell\nfused"]
    labels = [
        "Spread",
        "Spread\n+ covariance",
        "Haar",
        "Random",
        "Shared\nfade",
        "Shared\n+ covariance",
    ]
    for j, (key, title, y) in enumerate(
        [
            ("power_nmse", "A   Channel power estimation", "Power NMSE  ↓"),
            ("psnr", "B   Reconstruction fidelity", "PSNR (dB)  ↑"),
            ("diff_mse", "C   Error in adjacent differences", "Latent differential MSE  ↓"),
            ("lpips_alex", "D   Perceptual error", "LPIPS (AlexNet)  ↓"),
        ]
    ):
        top = j < 2
        vals = [m[key] for m in (a if top else b)["means"].values()][: 5 if top else 6]
        cs = [gray, teal, red, purple, blue] if top else [gray, red, purple, gold, blue, teal]
        style(ax[j], title, y)
        if j == 0:
            ax[j].set_yscale("log")
        points(ax[j], [f"{v:.3g}" if j == 0 else f"{v:.3f}" for v in vals], vals, cs)
        ax[j].set_xticks(range(len(vals)), names if top else labels, fontsize=10)
    finish(f, 1)


def fig3():
    rows = load(4)["cells"]
    f, ax = base(
        "Spectral prefix training trades balanced quality for rank robustness",
        "Equal-weight averages across COCO, ImageNet and Kodak at 5, 12 and 20 dB SNR   /   Equal stream power   /   Higher PSNR is better",
    )
    cs = [gray, gold, teal, blue]
    for j, (family, channels, labels, title) in enumerate(
        [
            (
                "norm",
                ["Balanced", "Moderate", "Rank2", "Rank1"],
                ["Balanced", "Moderate", "Near rank 2", "Near rank 1"],
                "A   Fixed total channel gain",
            ),
            (
                "fixed",
                ["Balanced", "Moderate", "Rank1"],
                ["Balanced", "Moderate", "Near rank 1"],
                "B   Fixed strongest singular value",
            ),
            (
                "physical",
                ["Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole"],
                ["Rayleigh", "ρ = .70", "ρ = .92", "Rician", "Keyhole"],
                "C   Physical channel families",
            ),
            (
                "norm",
                ["Balanced", "Moderate", "Rank2", "Rank1"],
                ["Balanced", "Moderate", "Near rank 2", "Near rank 1"],
                "D   Cost of shuffling the packets",
            ),
        ]
    ):
        key = "order_db" if j == 3 else "psnr"
        style(ax[j], title, "Sorted − shuffled PSNR (dB)" if j == 3 else "PSNR (dB)")
        vals = np.array(
            [
                np.mean(
                    [
                        [v[key] for v in row["means"].values()]
                        for row in rows
                        if row["family"] == family and row["channel"] == name
                    ],
                    0,
                )
                for name in channels
            ]
        )
        for i, (name, c) in enumerate(
            zip(["Standard", "Random subset", "Agnostic prefix", "Spectral prefix"], cs)
        ):
            ax[j].plot(
                range(len(channels)),
                vals[:, i],
                marker="os^D"[i],
                color=c,
                label=name,
                ls=["--", ":", "-.", "-"][i],
                ms=6,
            )
        ax[j].set_xticks(range(len(channels)), labels, fontsize=10)
        ax[j].margins(x=0.07, y=0.1)
    f.legend(
        *ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.906), ncol=4
    )
    finish(f, 3)


def fig2():
    result = load(3)["projected"]
    rows = [r for r in result["cells"] if r["dataset"] == "test150" and r["condition"] == "mixed"]
    f, ax = base(
        "The gate responds to CSI uncertainty, with little gain at matched PSNR",
        "ImageNet test150   /   35% DDIM residual   /   Mixed fading in A–C   /   Fixed SINR in D   /   95% bootstrap intervals",
    )
    labels = ["Global", "Image only", "Channel only", "Effective SINR", "Full gate", "Patch oracle"]
    methods = list(rows[0]["means"])[2:]
    matched = next(
        q for q in result["matched"] if q["dataset"] == "test150" and q["condition"] == "mixed"
    )
    style(ax[0], "A   Nondominated operating points", "LPIPS  ↓")
    style(ax[1], "B   Semantic preservation", "DINOv2 cosine  ↑")
    style(ax[2], "C   LPIPS reduction vs global", "Absolute reduction  ↑")
    style(ax[3], "D   Gate response at λ = 0.15", "Mean generative weight")
    for j, m in enumerate(methods):
        a = np.array(
            [[r["means"][m][k] for k in ["psnr", "lpips_alex", "dinov2_cos"]] for r in rows]
        )
        p = np.unique(a[:, :2], axis=0)[::-1]
        p = p[np.r_[True, p[1:, 1] < np.minimum.accumulate(p[:-1, 1])]]
        ax[0].plot(*p.T, color=colors[j], marker="os^Dpv"[j], ms=5, label=labels[j])
        ax[1].plot(range(7), a[:, 2], color=colors[j], marker="os^Dpv"[j], ms=5)
        v, lo, hi = matched["methods"][m]["lpips_reduction_vs_global"]
        ax[2].bar(j, v, width=0.67, color=colors[j])
        ax[2].vlines(j, lo, hi, color="#172B3A", lw=1.5)
        ax[2].hlines([lo, hi], j - 0.09, j + 0.09, color="#172B3A", lw=1.5)
    ax[0].axvline(matched["psnr_target"], ls=":", color=gray, lw=1.25)
    ax[0].set_xlabel("PSNR (dB)  ↑")
    ax[1].set_xticks(range(7), ["0", ".05", ".15", ".35", ".75", "1.5", "3"])
    ax[1].set_xlabel("Perceptual weight λ")
    ax[2].set_xticks(
        range(6), ["Global", "Image", "Channel", "Eff. SINR", "Full", "Oracle"], fontsize=10
    )
    ax[2].axhline(0, color=gray, lw=0.8)
    ax[2].set_xlabel(f"Matched PSNR = {matched['psnr_target']:.3f} dB", fontsize=10)
    for j, (e, c, label) in enumerate(
        [(0.001, gray, "Thermal"), (0.15, teal, "CSI 0.15"), (0.3, blue, "CSI 0.30")]
    ):
        rr = [
            next(
                r
                for r in result["cells"]
                if r["dataset"] == "test150" and r["condition"] == f"{s}_{e}" and r["lam"] == 0.15
            )
            for s in [3, 6, 10]
        ]
        y = np.array([r["means"][methods[4]]["alpha"] for r in rr])
        b = np.array([r["mean_95"][methods[4]]["alpha"] for r in rr]).T
        ax[3].errorbar(
            [3, 6, 10], y, yerr=np.abs(b - y), color=c, marker="os^"[j], capsize=3, label=label
        )
    ax[3].legend(fontsize=10)
    ax[3].set_xticks([3, 6, 10])
    ax[3].set_xlabel("Effective SINR (dB)")
    f.legend(
        *ax[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=6,
        fontsize=10,
    )
    finish(f, 2)


def fig4():
    results = load(5)
    rows = results.get("consistent", results)["cells"]
    ms = list(rows[0]["means"])
    f = plt.figure(figsize=(14, 9.5))
    grid = f.add_gridspec(
        2,
        2,
        left=0.15,
        right=0.97,
        top=0.834,
        bottom=0.09,
        wspace=0.57,
        hspace=0.5,
        height_ratios=[1, 1],
    )
    f.text(0.045, 0.952, "Four-step restoration over 4 × 4 MIMO", fontsize=20, weight="bold")
    f.text(
        0.046,
        0.913,
        "Equal dataset weights for Kodak24 and ImageNet test150   /   Bold values mark each column’s best score   /   ρ = 0.85",
        color=gray,
    )
    short = [
        "Raw Wiener",
        "Raw DDIM",
        "Raw channel",
        "Routed channel",
        "Routed local",
        "Routed shuffled",
        "Routed Wiener",
        "Routed DDIM",
        "Isotropic DDIM",
    ]
    for j, (metric, title) in enumerate(
        [("psnr", "A   PSNR (dB)  ↑"), ("lpips_alex", "B   LPIPS  ↓")]
    ):
        ax = f.add_subplot(grid[0, j])
        vals = np.array(
            [
                [
                    np.mean(
                        [
                            r["means"][m][metric]
                            for r in rows
                            if r["channel"] == kind and r["snr"] == s
                        ]
                    )
                    for kind in ["Rayleigh", "Kron0.85"]
                    for s in [0, 6, 12]
                ]
                for m in ms
            ]
        )
        rank = vals if j == 0 else -vals
        scaled = (rank - rank.min(0)) / np.ptp(rank, axis=0)
        ax.imshow(
            scaled,
            cmap=mpl.colors.LinearSegmentedColormap.from_list(
                "gain", ["#f3f5f7", "#C6DFE9", "#0F4D92"]
            ),
            vmin=0,
            vmax=1,
            aspect="auto",
        )
        for (i, k), v in np.ndenumerate(vals):
            ax.text(
                k,
                i,
                f"{v:.2f}" if j == 0 else f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if scaled[i, k] > 0.77 else "#132432",
                weight="bold" if scaled[i, k] == 1 else "normal",
            )
        ax.set_yticks(range(len(ms)), short[: len(ms)], fontsize=10)
        ax.set_xticks(range(6), ["0 dB", "6 dB", "12 dB"] * 2, fontsize=10)
        ax.axvline(2.5, color="white", lw=3)
        ax.set_title(title, loc="left", pad=30)
        ax.text(0.25, 1.031, "Rayleigh", ha="center", transform=ax.transAxes)
        ax.text(0.75, 1.031, "Correlated", ha="center", transform=ax.transAxes)
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    f.text(
        0.045,
        0.414,
        "C   Kodak image 01    /    Correlated channel, 6 dB SNR",
        weight="bold",
        fontsize=14,
    )
    f.text(
        0.046,
        0.377,
        "The same center crop, channel and noise draws are used for each reconstruction.",
        color=gray,
    )
    img = np.load(
        ROOT / "results/cache" / ("kodak_consistent.npz" if len(ms) == 9 else "kodak_plate.npz")
    )
    order = [-1, 6, 1, 7 if len(ms) > 7 else 0, 3, 4]
    for i, idx in enumerate(order):
        ax = f.add_axes([0.04 + i * 0.155, 0.093, 0.146, 0.24])
        key = "reference" if idx < 0 else ms[idx]
        ax.imshow(img[key].transpose(1, 2, 0).clip(0, 1))
        ax.set_axis_off()
        ax.set_title("Reference" if idx < 0 else short[idx], fontsize=11, pad=8)
    f.text(
        0.046,
        0.055,
        "Channel = channel precision only     /     Local = source and channel precision     /     Shuffled = permuted source precision",
        color=gray,
        fontsize=10.5,
    )
    finish(f, 4)


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or [1, 2, 3, 4]:
        [fig1, fig2, fig3, fig4][i - 1]()
