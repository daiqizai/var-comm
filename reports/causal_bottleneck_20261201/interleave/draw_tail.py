"""Draw paired lower-tail PSNR differences for the two policies and symbol orders."""
import argparse
import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
CONTRASTS = [
    ("original_adaptive", "original_fixed", "原排列补发 − 原排列固定"),
    ("interleaved_fixed", "original_fixed", "交织固定 − 原排列固定"),
    ("interleaved_fixed", "original_adaptive", "交织固定 − 原排列补发"),
    ("interleaved_adaptive", "interleaved_fixed", "交织补发 − 交织固定"),
]
STYLES = {4:("#0F4D92", "o", .10), 10:("#AC562A", "D", -.10)}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["metric"] == "psnr" and r["stat"] == "p10"]


def read_effects(directory):
    summaries = {(int(r["snr_db"]), r["arm"]):float(r["estimate"]) for r in read(directory/"summary.csv")}
    raw = {(int(r["snr_db"]), r["arm"], r["reference"]):r for r in read(directory/"contrasts.csv")}
    selected = {}
    for row_number, (method, reference, _) in enumerate(CONTRASTS):
        for snr in STYLES:
            row=raw[snr,method,reference]
            delta, lo, hi = (float(row[k]) for k in ("delta", "lower95", "upper95"))
            if not all(math.isfinite(v) for v in (lo,delta,hi)) or not lo <= hi:
                raise ValueError(f"Invalid interval for {method}, {reference}, {snr}")
            if not math.isclose(delta, summaries[snr,method]-summaries[snr,reference], abs_tol=1e-9):
                raise ValueError(f"Unmatched point estimate for {method}, {reference}, {snr}")
            selected[row_number,snr] = delta,lo,hi
    return selected


def configure_font(font):
    if font:
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        family = next((s for s in ("DengXian", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if s in available), None)
        if family is None:
            raise RuntimeError("Specify an installed Chinese font with --font")
    plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"font.size":11,"axes.unicode_minus":False,
                         "text.color":"#213846","axes.labelcolor":"#213846","xtick.color":"#415866"})


def signed(number):
    return f"{number:+.2f}".replace("-", "−")


def plot(data, output):
    fig=plt.figure(figsize=(10.8,4.4),facecolor="white")
    ax=fig.add_axes([.265,.205,.392,.59])
    table=fig.add_axes([.684,.205,.305,.59],sharey=ax)
    table.set_xlim(0,1)
    table.set_axis_off()
    fig.text(.028,.933,"交织与按需补发对低画质图像的影响",fontsize=18,weight="bold")
    fig.text(.029,.85,"各源先平均四次信道实现，再比较 500 张图的 PSNR 第 10 百分位。正值表示前一方案更好。",fontsize=10.8)
    lo=min(0.0, *(min(v) for v in data.values()))
    hi=max(0.0, *(max(v) for v in data.values()))
    width=max(.25, hi-lo)
    ax.set_xlim(lo-.075*width,hi+.075*width)
    ax.set_ylim(-.52,3.58)
    ax.axvline(0,color="#52616A",lw=1.1,zorder=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.grid(axis="x",color="#DFE5E7",lw=.65,zorder=0)
    for spine in ("left","right","top"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#8799A4")
    ax.tick_params(axis="x",length=3)
    ax.tick_params(axis="y",length=0,pad=10, labelcolor="#1C3647")
    ax.set_yticks([3,2,1,0], labels=[c[-1] for c in CONTRASTS])
    ax.set_xlabel("PSNR 第 10 百分位的差值（dB）",labelpad=8)
    for snr,(color,mark,offset) in STYLES.items():
        col=.245 if snr==4 else .755
        table.text(col,1.035,f"{snr} dB", color=color,fontsize=11.3,weight="bold",ha="center",
                   va="bottom",transform=table.transAxes)
        for row in range(4):
            delta,lower,upper=data[row,snr]
            y=3-row+offset
            ax.plot([lower,upper],[y,y],color=color,lw=1.6,zorder=3)
            ax.plot([lower,upper],[y,y],"|",color=color,markersize=5,zorder=3)
            ax.plot(delta,y,marker=mark,mec=color,mfc=color if snr==4 else "white",ms=6,mew=1.4,zorder=4)
            table.text(col,3-row,f"{signed(delta)}\n[{signed(lower)}, {signed(upper)}]",color=color,ha="center",
                       va="center",fontsize=10.2,linespacing=1.3)
    for y in (.5,1.5,2.5):
        table.axhline(y,color="#E4E8EA",lw=.65)
    fig.text(.03,.044,"蓝色圆点为 4 dB，棕色空心菱形为 10 dB。横线和方括号给出来源配对的逐项 95% bootstrap 区间。",fontsize=10)
    fig.savefig(output,dpi=190,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE/"tail_comparison.png")
    default=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/Deng.ttf"
    parser.add_argument("--font",type=Path,default=default if default.is_file() else None)
    args=parser.parse_args()
    configure_font(args.font)
    plot(read_effects(args.input),args.output)


if __name__=="__main__":
    main()
