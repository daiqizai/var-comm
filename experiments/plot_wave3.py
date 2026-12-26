"""Publication figure, using audited macro statistics with equal dataset weights."""

import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_all_figures import OUT, ROOT, blue, gold, gray, purple, red, style, teal


def read(tag):
    return json.loads(next((ROOT / "results").glob("exp" + tag + "_*.json")).read_text())["macro"]


def route_panel(ax, table, metric, title):
    labels = [
        "Raw identity",
        "Random orthogonal",
        "Channel PCA",
        "Spatial Haar",
        "Joint · equal power",
        "Joint · natural energy",
        "Joint · MMSE power",
        "Joint · reversed",
    ]
    items = list(table["scores"].values())
    data = np.array([p[metric] for p in items])
    ax.axvline(data[0, 0], ls=":", lw=1.3, color=gray)
    ax.axhspan(4.54, 5.46, color="#E5F0FB", zorder=-2)
    for i, ((v, lo, hi), c) in enumerate(
        zip(data, [gray, gray, teal, teal, purple, blue, gold, red])
    ):
        ax.errorbar(
            v, i, xerr=np.array([[v - lo], [hi - v]]), fmt="o", capsize=3, color=c, ms=7, lw=1.7
        )
        if i in (4, 6):
            ax.scatter(
                items[i]["blind_" + metric][0],
                i + 0.34,
                marker="D",
                s=31,
                facecolors="white",
                edgecolors=c,
                lw=1.3,
            )
        elif metric == "psnr":
            ax.scatter(
                items[i]["prior_psnr"][0],
                i + 0.34,
                marker="^",
                s=38,
                facecolors="white",
                edgecolors=c,
                lw=1.3,
            )
        ax.text(
            1.014,
            i,
            f"{v:.2f}" if metric == "psnr" else f"{v:.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10,
            weight="bold"
            if i == int(np.argmax(data[:, 0]) if metric == "psnr" else np.argmin(data[:, 0]))
            else "normal",
            color=c,
        )
    ax.set_ylim(7.6, -0.6)
    ax.set_yticks(range(8), labels, fontsize=10)
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlabel("PSNR (dB)   ↑" if metric == "psnr" else "LPIPS   ↓")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.grid(axis="x", color="#e1e7ec")
    ax.margins(x=0.08)


def packet_panel(ax, table, cases, labels, title):
    style(ax, title, "PSNR (dB)   ↑")
    for j, (idx, name, marker, c, ls) in enumerate(
        [
            (0, "Standard", "o", gray, "--"),
            (4, "Matched random subset", "s", gold, ":"),
            (3, "Equal prefix", "^", teal, "-."),
            (5, "Telescoping prefix", "D", blue, "-"),
        ]
    ):
        values = np.array([list(table[k]["scores"].values())[idx]["psnr"] for k in cases])
        ax.plot(
            np.arange(len(cases)) + (j - 1.5) * 0.026,
            values[:, 0],
            marker=marker,
            ms=6,
            ls=ls,
            color=c,
            label=name,
        )
    ax.set_xticks(range(len(cases)), labels, fontsize=10)
    ax.set_ylim(20.2, 24.3)
    ax.margins(x=0.065)


def main():
    routing = read("5b")
    packet = read("4b")
    f = plt.figure(figsize=(14, 10.5))
    f.text(0.041, 0.95, "Source routing and ordered MIMO packets", fontsize=21, weight="bold")
    f.text(
        0.042,
        0.913,
        "A–B   /   Three datasets and three MIMO channels at 0, 6 and 12 dB   /   Error bars show 95% image bootstrap intervals",
        color=gray,
    )
    route_panel(
        f.add_axes([0.168, 0.563, 0.276, 0.285]),
        routing["Wiener/all"],
        "psnr",
        "A   Wiener reconstruction",
    )
    route_panel(
        f.add_axes([0.666, 0.563, 0.276, 0.285]),
        routing["DDIM/all"],
        "lpips_alex",
        "B   Four-step DDIM",
    )
    f.text(
        0.042,
        0.48,
        "Circles use exact relative scales for rescaled bands. Diamonds use calibrated scales. Triangles in A use a band-aware Wiener prior.",
        fontsize=10,
        color=gray,
    )
    f.add_artist(
        plt.Line2D([0.04, 0.96], [0.453, 0.453], transform=f.transFigure, lw=0.75, color="#CAD5DF")
    )
    ax = f.add_axes([0.085, 0.088, 0.385, 0.26])
    packet_panel(
        ax,
        packet,
        ["norm/" + k for k in ("Balanced", "Moderate", "Rank2", "Rank1")],
        ["Balanced", "Moderate", "Near rank 2", "Near rank 1"],
        "C   Normalized singular spectra",
    )
    packet_panel(
        f.add_axes([0.565, 0.088, 0.39, 0.26]),
        packet,
        ["physical/" + k for k in ("Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole")],
        ["Rayleigh", "ρ = .70", "ρ = .92", "Rician", "Keyhole"],
        "D   Physical MIMO channels",
    )
    f.legend(
        *ax.get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.446),
        fontsize=11,
    )
    f.text(
        0.042,
        0.022,
        "C–D   /   Equal stream power, sorted assignment   /   COCO, ImageNet and Kodak at 5, 12 and 20 dB SNR",
        fontsize=10,
        color=gray,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "results/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        f.savefig(OUT / f"fig5_wave3_clinchers.{ext}", dpi=300, facecolor="white")
    f.savefig(cache_dir / "preview5.png", dpi=95)
    plt.close(f)


if __name__ == "__main__":
    main()
