"""Plot preregistered mean contrasts for the within-frame reliability mechanism."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
CONTRASTS = [
    ("oracle", "blind", "True vs blind"),
    ("estimated", "blind", "Estimated vs blind"),
    ("oracle", "frame_mean", "True vs frame mean"),
    ("oracle", "shifted", "True vs misaligned"),
]
SETTINGS = [(4, "#0F4D92", "o", 0.11), (10, "#B64342", "s", -0.11)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, default=HERE / "analysis/paired_differences.csv")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    with args.paired.open(encoding="utf-8-sig", newline="") as stream:
        rows = {(float(r["condition"]), r["arm"], r["reference"], r["metric"]): r
                for r in csv.DictReader(stream) if r["stat"] == "mean"}
    args.output.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.linewidth": .7, "axes.spines.right": False,
                         "axes.spines.top": False, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
    fig.subplots_adjust(left=.205, right=.978, bottom=.245, top=.83, wspace=.20)
    for ax, (metric, title) in zip(axes, [("psnr", "PSNR difference (dB, higher is better)"),
                                          ("dists", "DISTS difference (lower is better)")]):
        ax.set_title(title, fontsize=9.3, loc="left", pad=7)
        ax.axvline(0, color="#585858", lw=.9, ls=(0, (3, 2)), zorder=1)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", width=.65, length=3, labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        limits = [0.]
        for snr, color, marker, off in SETTINGS:
            for i, (first, second, unused) in enumerate(CONTRASTS):
                row = rows[(snr, first, second, metric)]
                val, lo, hi = map(float, (row["estimate"], row["lower95"], row["upper95"]))
                if lo > hi:
                    raise ValueError("Reversed interval")
                y = len(CONTRASTS)-1-i + off
                ax.plot([lo, hi], [y, y], color=color, lw=1.3, solid_capstyle="butt")
                ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=4.8, mew=1., color=color)
                ax.plot(val, y, marker=marker, ms=4.7, mfc=color, mec="white", mew=.45)
                limits.extend((val, lo, hi))
        width = max(max(limits)-min(limits), 1e-6)
        ax.set_xlim(min(limits)-width*.10, max(limits)+width*.10)
    axes[0].set_yticks(range(len(CONTRASTS)), [c[2] for c in reversed(CONTRASTS)])
    axes[0].set_ylim(-.58, len(CONTRASTS)-.42)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.3, marker=m, markersize=4.5, label=f"{s} dB")
                        for s, c, m, _ in SETTINGS], loc="lower center", ncol=2,
               bbox_to_anchor=(.50, .012), borderaxespad=0, frameon=False, columnspacing=1.8,
               handlelength=1.7)
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"paired_effects.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
