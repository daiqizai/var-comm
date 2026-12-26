#!/usr/bin/env python3
"""Render figures 2–5 using the same result selectors as the tables."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import derive_tables as data

OUT = data.ROOT / "paper" / "figures"
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "stair": "#00734D",
    "green_3": "#4E9F50",
    "green_light": "#8BCF8B",
    "red_strong": "#B64342",
    "red_soft": "#E07A78",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "orange": "#D97724",
    "neutral": "#767676",
    "gray_light": "#CFCECE",
}


def apply_style(font_size: int = 12, lw: float = 1.8) -> None:
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"],
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": lw,
        "legend.frameon": False,
        "legend.fontsize": font_size - 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=.06, metadata=metadata)
    plt.close(fig)


def panel(ax, title, xlabel, ylabel, ticks=None):
    ax.set_title(title, pad=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALETTE["gray_light"], linewidth=.65, alpha=.65)


def line(ax, x, y, name, color, marker, style="-"):
    return ax.plot(x, y, label=name, color=PALETTE[color], marker=marker, ls=style,
                   lw=2.1, ms=6, markeredgecolor="white", markeredgewidth=.55)[0]


def legend(ax, handles, columns=2):
    # The inter-row and bottom margins reserve separate strips for these keys.
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.23),
              ncol=columns, fontsize=9, columnspacing=1.2, handlelength=2.4)


def budget_axis(ax, budgets):
    ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])


def fig2(master, add):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 4.95))
    fig.subplots_adjust(left=.05, right=.948, bottom=.31, top=.88, wspace=.33)
    budgets = data.BUDGETS
    x = np.arange(len(budgets))
    entries, sweeps = zip(*(data.phase(master, add, budget) for budget in budgets))
    panel(a, "(a) Spatial–spectral transition", "Complex symbols at 4 dB", "Zero-decode accuracy (%)")
    budget_axis(a, budgets)
    a.set_ylim(-3, 104)
    handles = []
    for g, color, marker in [(4, "blue_main", "o"), (8, "teal", "s"), (16, "orange", "^")]:
        points = [(i, m) for i, e in enumerate(entries) for size, _, m in data.grids(e) if size == g]
        for key, name, style in [(data.ZD, "Top-1", "-"), (data.RET, "Retrieval", "--")]:
            handles.append(line(a, [i for i, _ in points], [100*data.mean(m, key) for _, m in points],
                                f"g={g} {name}", color, marker, style))
    legend(a, handles, 3)

    panel(b, "(b) Generative falsification flip", "Complex symbols at 4 dB", "LPIPS (lower is better)")
    budget_axis(b, budgets)
    no_flow = [next(m for g, r, m in data.grids(e) if [g, r] == e["selected_g_r"]) for e in entries]
    repaint = {v["complex_symbols"]: v["snrs"]["4dB"]["arms"][data.REPAINT]
               for v in master["exp_p2b_ext200_snr_and_flow_benchmark"].values()}
    handles = []
    for name, series, color, marker, style in [
        ("No-Flow", no_flow, "neutral", "s", "--"),
        ("Uncond. RePaint", [repaint.get(k) for k in budgets], "red_strong", "v", "None"),
        ("Isotropic Cond-Flow", [e["arms"][data.ISO] for e in entries], "orange", "^", "-."),
        ("AnisoBridge-Stoch", [s["4dB"][data.STOCH] for s in sweeps], "blue_main", "o", "-"),
        ("AnisoBridge-Det", [s["4dB"][data.ADD_DET] for s in sweeps], "teal", "D", "--"),
    ]:
        handles.append(line(b, x, [data.mean(m, "lpips") if m else np.nan for m in series],
                            name, color, marker, style))
    legend(b, handles)

    panel(c, "(c) Ext200 at 8192 symbols", "SNR (dB)", "LPIPS", data.SNRS)
    right = c.twinx()
    right.set_ylabel("Decoded Top-1 (%)")
    handles = []
    for key, label, color, marker in [(data.ADD_NF, "No-Flow", "neutral", "s"),
                                      (data.ADD_DET, "Bridge-Det", "blue_main", "o")]:
        for axis, metric, scale, suffix, ls in [(c, "lpips", 1, "LPIPS", "-"),
                                                (right, data.PIX, 100, "Top-1", "--")]:
            y = [scale*data.mean(sweeps[3][f"{s}dB"][key], metric) for s in data.SNRS]
            handles.append(line(axis, data.SNRS, y, f"{label} {suffix}", color, marker, ls))
    legend(c, handles)
    save(fig, "fig2_kronecker_phase_and_falsification")


STYLES = {
    data.BPG: ("BPG + 5G NR LDPC", "neutral", "s", "--"),
    data.SD: ("SD-VAE EigenJSCC", "violet", "^", "-."),
    data.SWIN: ("Official SwinJSCC", "orange", "D", "-"),
    data.PCA: ("RAE 16×16 PCA", "red_strong", "v", ":"),
    data.NF: ("Kronecker No-Flow", "teal", "P", "--"),
    data.AUTO: ("Rectangular Auto", "blue_main", "o", "-"),
    data.STAIR: ("Staircase Bridge (Train10K)", "stair", "X", "-"),
}


def fig3(d, stair):
    fig, ((a, b), (c, e)) = plt.subplots(2, 2, figsize=(12, 8.8))
    fig.subplots_adjust(left=.085, right=.975, bottom=.147, top=.855, hspace=.62, wspace=.27)
    budgets, snrs = data.BUDGETS[:-1], data.SNRS
    panel(a, "(a) Ext200 at 4 dB", "Complex symbols / CBR", "LPIPS")
    a.set_xticks(range(4), [f"{k}\n{data.condition(d, 'ext200', k)['cbr']:.4f}" for k in budgets])
    panel(b, "(b) Ext200 at 4096 symbols", "SNR (dB)", "LPIPS", snrs)
    handles = []
    for key, spec in STYLES.items():
        def lpips(k, s):
            run = (data.staircase(stair, "Ext200", k, s) if key == data.STAIR
                   else data.condition(d, "ext200", k, s))
            return data.mean(run["arms"][key], "lpips")
        handles.append(line(a, range(4), [lpips(k, 4) for k in budgets], *spec))
        line(b, snrs, [lpips(4096, s) for s in snrs], *spec)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .996),
               ncol=4, columnspacing=2, handlelength=2.7, fontsize=10.5)
    panel(c, "(c) Ext200 recognition at 4 dB", "Complex symbols", "1000-class Top-1 (%)")
    # Both readouts share the same noisy R6 observation at each budget.
    stair_arms = [data.staircase(stair, "Ext200", k)["arms"][data.STAIR] for k in budgets]
    series_c = [
        ([100*data.mean(m, data.ZD) for m in stair_arms], "Staircase A (ZD)", "stair", "///"),
        ([100*data.mean(m, data.PIX) for m in stair_arms], "Staircase B", "stair", None),
    ]
    for key, label in [(data.AUTO, "Rectangular B"), (data.SWIN, "SwinJSCC"),
                       (data.SD, "SD-VAE"), (data.BPG, "BPG + NR")]:
        y = [100*data.mean(data.condition(d, "ext200", k)["arms"][key], data.PIX) for k in budgets]
        series_c.append((y, label, STYLES[key][1], None))
    handles = []
    for i, (y, name, color, hatch) in enumerate(series_c):
        handles.append(c.bar(np.arange(4)+(i-2.5)*.14, y, .133, label=name, hatch=hatch,
                             color="white" if hatch else PALETTE[color], edgecolor=PALETTE[color], lw=.8))
    c.set_xticks(range(4), budgets)
    c.set_ylim(0, 70)
    legend(c, handles, 3)
    panel(e, "(d) COCO100 human-caption alignment", "SNR (dB)", "Zero-reference CLIP-T", data.COCO_SNRS)
    for key in (data.BPG, data.SWIN, data.AUTO):
        name, color, marker, _ = STYLES[key]
        for k, ls in [(1024, "--"), (4096, "-")]:
            y = [data.mean(data.condition(d, "coco100", k, s)["arms"][key], "clip_t") for s in data.COCO_SNRS]
            line(e, data.COCO_SNRS, y, f"{k} symbols", color, marker, ls)
    # R6 has only one measured COCO SNR. Open/filled markers distinguish budgets.
    for k, fill in [(1024, "white"), (4096, PALETTE["stair"])]:
        y = data.mean(data.staircase(stair, "COCO100", k)["arms"][data.STAIR], "clip_t")
        e.plot(4, y, marker="X", ms=8, mec=PALETTE["stair"], mfc=fill, mew=1.5, ls="none")
    ceiling = data.mean(data.condition(d, "coco100", 4096)["arms"][data.CLEAN], "clip_t")
    h_ceil = e.axhline(ceiling, color=PALETTE["green_3"], ls=":", lw=2, label="Clean RAE")
    handles = [
        plt.Line2D([0], [0], color="#222222", lw=2.1, ls="--", label="1024 (dashed / open)"),
        plt.Line2D([0], [0], color="#222222", lw=2.1, ls="-", label="4096 (solid / filled)"),
        h_ceil,
    ]
    e.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.23),
             ncol=3, fontsize=8.8, columnspacing=1.0, handlelength=2.8)
    save(fig, "fig3_cross_paradigm_and_coco100")


def fig4(radio, stair):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 9.4))
    fig.subplots_adjust(left=.085, right=.975, bottom=.15, top=.94, hspace=.76, wspace=.28)
    panel(a, "(a) Receiver stochasticity", r"Noise temperature $\tau_{\mathrm{noise}}$", "Ext200 LPIPS", data.TAU)
    panel(b, "(b) Few-step convergence", "Bridge function evaluations", "Ext200 LPIPS", data.NFE)
    for key, label, color, marker in zip(data.R3_KEYS, ("2048 (8×8×64)", "8192 (16×16×64)"),
                                         ("orange", "blue_main"), ("s", "o")):
        tau = radio["R3"]["R3-A"][key]["Ext200"]["metrics"]
        nfe = radio["R3"]["R3-B"][key]["metrics"]
        line(a, data.TAU, [data.mean(tau[f"{t:.2f}"], "lpips") for t in data.TAU], label, color, marker)
        line(b, data.NFE, [data.mean(nfe[str(n)], "lpips") for n in data.NFE], label, color, marker)
    fig.legend(handles=a.lines, loc="center", bbox_to_anchor=(.53, .54), ncol=2, title="Complex symbols at 4 dB")
    # Separate aligned axes keep coefficient and decoded errors on their own scales.
    pair = c.get_subplotspec().subgridspec(1, 2, wspace=.52)
    c.remove()
    left, right = (fig.add_subplot(pair[i]) for i in range(2))
    left.set_title("(c) SISO, 120 km/h, one DMRS symbol", x=1.26, pad=11)
    for ax, metric, ylabel in [(left, "active_nmse", "Active NMSE"), (right, "lpips", "Decoded LPIPS")]:
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(data.SNRS)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALETTE["gray_light"], lw=.65, alpha=.65)
        for key, spec in [("Naive", ("Naive", "red_strong", "^", "--")),
                          ("Aware", ("CSI-aware", "blue_main", "o", "-"))]:
            y = [data.mean(data.high_doppler(stair, "Ext200_first100", 1, s)["arms"][key], metric)
                 for s in data.SNRS]
            curve = line(ax, data.SNRS, y, *spec)
            if key == "Aware":
                # Near-coincident estimates at 0 dB remain visible inside the ring.
                curve.set(ms=9, markerfacecolor="none", markeredgecolor=curve.get_color(),
                          markeredgewidth=1.5)
    left.legend(loc="upper center", bbox_to_anchor=(1.26, -.23), ncol=2)
    panel(d, "(d) A800 receiver latency", "Receiver", "Mean ms/image (log scale)")
    keys = [data.PATH_A, "rx_path_b_nfe2", "rx_path_b_nfe4", data.PATH_B, data.SWIN_RX]
    d.set_yscale("log")
    handles = []
    for bs, dx, color in [(1, -.19, "blue_main"), (16, .19, "teal")]:
        values = [radio["R5"][f"bs_{bs}"][key][data.MS] for key in keys]
        handles.append(d.bar(np.arange(5)+dx, values, .36, color=PALETTE[color], label=f"Batch {bs}"))
    d.set_xticks(range(5), ["Path A", "B (2)", "B (4)", "B (6)", "Swin +\nConvNeXt"])
    legend(d, handles)
    save(fig, "fig4_rdp_nfe_tdlc_and_latency")


def fig5():
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.15))
    fig.subplots_adjust(left=.045, right=.997, top=.91, bottom=.01, wspace=.025, hspace=.045)
    names = ["Reference", "BPG + 5G NR LDPC", "Official SwinJSCC", "RAE 16×16 PCA",
             "Kronecker No-Flow", "Ours AnisoBridge"]
    keys = ["reference", data.BPG, data.SWIN, data.PCA, data.NF, data.AUTO]
    gold = "#FFC439"
    with np.load(data.RES / "cross_paradigm_visuals.npz", allow_pickle=False) as images:
        for i, (ds, label, budget, index) in enumerate([
            ("ext200", "Ext200", 1024, 0), ("kodak24", "Kodak24", 1024, 0)
        ]):
            prefix = f"{ds}_B_{budget}_4dB_"
            # Find one textured patch on the reference, then reuse it for every receiver.
            ref = images[prefix+"reference"][index].astype(float).mean(axis=2)
            gy, gx = np.gradient(ref)
            energy = gx**2 + gy**2
            size = 48
            _, y, x = max((energy[y:y+size, x:x+size].mean(), y, x)
                          for y in range(32, 177, 8) for x in range(32, 177, 8)
                          if x+size < 144 or y+size < 144)
            for j, (key, title) in enumerate(zip(keys, names)):
                ax = axes[i, j]
                image = images[prefix+key][index]
                ax.imshow(image, interpolation="none")
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(title, fontsize=12, pad=8)
                if j == 0:
                    ax.text(-.09, .5, f"{label} · B={budget} · 4 dB", transform=ax.transAxes,
                            rotation=90, ha="center", va="center", fontsize=10, weight="bold")
                ax.add_patch(Rectangle((x-.5, y-.5), size, size, fill=False, ec=gold, lw=1.45))
                zoom = ax.inset_axes([.57, .018, .412, .412])
                zoom.imshow(image[y:y+size, x:x+size], interpolation="nearest")
                zoom.set_xticks([])
                zoom.set_yticks([])
                for spine in zoom.spines.values():
                    spine.set(visible=True, color=gold, linewidth=1.7)
    save(fig, "fig5_visual_comparison_plate")


def main():
    master, add, cross, radio, stair = data.load_results()
    apply_style(11, 1.6)
    fig2(master, add)
    fig3(cross, stair)
    fig4(radio, stair)
    fig5()


if __name__ == "__main__":
    main()
