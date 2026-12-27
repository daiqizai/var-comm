"""Rebuild all Track C figures from the audited JSONs and the plate archive.

Run from any directory with the frozen visual runtime. No experiment imports,
training, GPU access, or intermediate figure files. Plate LPIPS is computed
directly on the displayed RGB arrays with the local AlexNet weights.
"""
import json
import warnings
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results", ROOT / "figures"
P, L = "Pixel-Blend", "Latent-Blend"
INK, BLUE, SKY = "#172B3A", "#0F4D92", "#3775BA"
TEAL, PURPLE, GOLD, RED, GRAY = "#138579", "#88508E", "#C77B19", "#B64342", "#637280"
GRID = "#DFE6EB"
# 9 and 10 are display aliases for the latent full and latent oracle methods.
COL = [GRAY, BLUE, GRAY, PURPLE, GOLD, TEAL, BLUE, RED, INK, SKY, INK]
MARK = ["o","s","o","^","v","P","o","s","D","s","D"]
STYLE = ["-","-","--","-","-.",":","-","--",":","--","--"]
NAMES = ["Fidelity μ","NoiseMatched","Global","Image only","Channel only","EffSINR",
         "Pixel full","Wave 2","Oracle","Latent full","Latent oracle"]
SPLITS = {"coco120":"COCO", "test150":"ImageNet", "kodak512":"Kodak",
          "openimages512":"OpenImages"}
SCREEN = 5  # protocol threshold, in percent
STYLE_RC = {
    "font.family":"sans-serif", "font.sans-serif":["DejaVu Sans","Arial","Helvetica","sans-serif"], "font.size":13,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#94A3AE",
    "axes.labelcolor":INK,"text.color":INK,"xtick.color":"#344A5B","ytick.color":"#344A5B",
    "axes.axisbelow":True, "legend.frameon":False, "legend.fontsize":12,
    "pdf.fonttype":42, "ps.fonttype":42, "savefig.dpi":300, "savefig.facecolor":"white",
    "figure.facecolor":"white", "axes.facecolor":"white", "lines.linewidth":2.4,
    "xtick.labelsize":12,"ytick.labelsize":12, "axes.labelsize":13,
    "axes.labelpad":7, "mathtext.default":"regular",
}


def read(name):
    return json.loads((RES / name).read_text())


def rows(cell, domain=P):
    return np.asarray(cell[domain]["rows"]["estimate"])


def matched(cell, method, field, domain=P):
    return cell[domain]["matched"][C1["methods"][method]][field]


def stat(series):
    return np.array([[v["estimate"], *v["ci95"]] for v in series]).T


def canvas(title, sub):
    f = plt.figure(figsize=(16,10.6))
    f.text(.032,.955,title,fontsize=23,weight="bold")
    f.text(.033,.916,sub,fontsize=14,color=GRAY)
    f.add_artist(Line2D([.033,.975],[.894,.894],lw=1.25,color=GRID,transform=f.transFigure))
    return f


def panel(f, index, title, note="", *, left=None, width=None, shrink=0, horizontal=False):
    col, row = index % 2, index // 2
    offset = .492*col
    y = .849 - .429*row
    f.text(.033+offset,y,chr(65+index),color=BLUE,weight="bold",fontsize=19)
    f.text(.058+offset,y,title,weight="bold",fontsize=16)
    if note:
        f.text(.058+offset,y-.031,note,fontsize=12.4,color=GRAY)
    if left is None:
        left = .086
    bottom = .515-.429*row
    ax = f.add_axes([left+offset,bottom+shrink,width or (.478-left),.259-shrink])
    ax.grid(axis="x" if horizontal else "y",lw=.85,color=GRID)
    ax.tick_params(length=3)
    return ax


def legend(f, index, handles, cols=None, shift=0):
    f.legend(handles=handles,loc="center",ncol=cols or len(handles),borderaxespad=0,
             handlelength=1.7,columnspacing=1.18,handletextpad=.47,labelspacing=.48,
             bbox_to_anchor=(.256+.492*(index%2),.806-.429*(index//2)+shift))


def line_opts(j):
    return dict(color=COL[j],marker=MARK[j],linestyle=STYLE[j],ms=7.5,mew=1.6,
                mfc="white" if j in (2,7,9,10) else COL[j])


def key(j, label=None):
    return Line2D([],[],label=label or NAMES[j],**line_opts(j))


def patch(j, label=None):
    return Patch(facecolor=COL[j],label=label or NAMES[j])


def interval(ax,x,summary,j,horizontal=False):
    v,lo,hi = stat(summary)
    if horizontal:
        ax.hlines(x,lo,hi,color=COL[j],lw=2)
        ax.scatter(v,x,marker=MARK[j],s=49,edgecolors=COL[j],lw=1.5,
                   facecolors="white" if j == 9 else COL[j],zorder=4)
    else:
        ax.vlines(x,lo,hi,color=COL[j],lw=1.7)
        for h in (lo,hi):
            ax.hlines(h,x-.066,x+.066,color=COL[j],lw=1.2)
        ax.plot(x,v,**line_opts(j))


def save(f, number):
    for ext in ("pdf","png"):
        f.savefig(OUT / f"trackC_fig{number}.{ext}", dpi=300, facecolor="white")
    plt.close(f)


def front(data, method):
    # One point per lambda, plus the two permitted shared endpoints.
    a = np.vstack([data[method], data[:2,0]])[:,[PSNR,LP]]
    a = a[np.lexsort((a[:,1], -a[:,0]))]
    keep = np.r_[True, np.diff(np.minimum.accumulate(a[:,1])) < 0]
    return a[keep][::-1].T


def cell_name(k):
    split, channel = k.split("_",1)
    return SPLITS[split] + (" OFDM" if channel == "ofdm_inhomog" else " IID")


def figure1():
    cells = C1["cells"]
    gain = "rel_lpips_reduction_pct_vs_global"
    ranges = [[matched(c,6,v)["estimate"] for c in cells.values()]
              for v in (gain,"oracle_gap_closed_pct")]
    f = canvas("Closing the spatial oracle gap",
               f"Pixel full reduces LPIPS vs global by {min(ranges[0]):.1f}–{max(ranges[0]):.1f}% at matched PSNR "
               f"and recovers {min(ranges[1]):.0f}–{max(ranges[1]):.0f}% of the patch-oracle gap across transfer cells.")
    ax = panel(f,0,"Endpoint quality by link strength")
    subset = [C1["probes"][k] for k in list(SPLITS)[:2]]
    y = np.concatenate([np.array(c["regions"])[:,:,1] for c in subset],axis=1)
    for i,j in enumerate((0,7,6)):
        ax.bar(np.arange(4)+(i-1)*.235,y[i],.224,color=COL[j])
    for i,c in enumerate(subset):
        db = np.diff(np.array(c["patch_psnr"])[1:,1])[0]
        ax.text(i*2+1, y[:,i*2+1].max()+.033, f"{db:+.2f} dB",ha="center",
                color=BLUE,weight="bold",size=13)
    ax.set_xticks(range(4),[name+"\n"+region for name in ("COCO","ImageNet")
                             for region in ("≤3 dB","≥12 dB")])
    ax.set_ylabel("Patch LPIPS ↓")
    ax.axvline(1.5,color=GRID,lw=1)
    legend(f,0,[patch(0),patch(7,"Fixed35"),patch(6,"NoiseMatched")])

    ax = panel(f,1,"ImageNet OFDM operating fronts")
    cell = cells["test150_ofdm_inhomog"]
    ids = [2,7,4,9,6,8]
    for j in ids:
        x,y = front(rows(cell,L if j==9 else P), 6 if j==9 else j)
        ax.plot(x,y,**line_opts(j))
    t = cell[P]["psnr_target"]["estimate"]
    ax.axvline(t,color=INK,lw=1.45,ls=(0,(4,3)))
    ax.set(xlabel="PSNR (dB) ↑",ylabel="AlexNet LPIPS ↓")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    legend(f,1,[key(j) for j in ids]+[Line2D([],[],ls="--",lw=1.4,color=INK,
             label=f"{t:.2f} dB")],4,shift=-.006)
    ax.set_position([.578,.515,.392,.242])

    ax = panel(f,2,"Improvement over each domain’s global scalar",shrink=.017)
    ids = [7,9,6,8]
    for i,j in enumerate(ids):
        s = [matched(c,6,gain,L) if j==9 else matched(c,j,gain) for c in cells.values()]
        v,lo,hi = stat(s)
        xs = np.arange(len(v))+(i-1.5)*.209
        ax.bar(xs,v,.197,color=COL[j],alpha=.90)
        ax.vlines(xs,lo,hi,color=INK,lw=1.1)
        for y in (lo,hi):
            ax.hlines(y,xs-.046,xs+.046,lw=1.1,color=INK)
        for u,ys in zip(np.linspace(-.058,.058,len(C1["seeds"])),np.array([a["per_seed"] for a in s]).T):
            ax.scatter(xs+u,ys,s=14,facecolor="white",edgecolor=INK,lw=.82,zorder=4)
    ax.axhline(SCREEN,color=TEAL,ls="--",lw=1.6)
    ax.axhline(0,color=GRAY,lw=.85)
    ax.set_xticks(range(len(cells)),[cell_name(k).replace(" ","\n") for k in cells],fontsize=10.8)
    ax.set_ylabel("Relative LPIPS reduction (%) ↑")
    ax.margins(x=.025)
    legend(f,2,[patch(j) for j in ids]+[Line2D([],[],ls="--",color=TEAL,label=f"{SCREEN}%")])
    f.text(.28,.024,"95% CIs and seed dots. The 5% line uses Global here.",
           color=GRAY,ha="center",size=11.4)

    contrast = lambda cell: cell["latent_minus_pixel"]["lpips_delta"]
    wins = lambda cells: sum(contrast(c)["estimate"][4]>0 for c in cells.values())
    total = len(cells)+len(C2["cells"])
    ax = panel(f,3,"Full CSI at a joint PSNR budget",
               f"Pixel wins {wins(cells)}/{len(cells)} transfer cells and {wins(cells)+wins(C2['cells'])}/{total} overall.",
               left=.153,horizontal=True)
    stats = [contrast(c) for c in cells.values()]
    v = np.array([s["estimate"][4] for s in stats])
    lo,hi = np.array([s["ci95"] for s in stats])[:,:,4].T
    yy = np.arange(len(v))[::-1]
    ax.errorbar(v,yy,xerr=[v-lo,hi-v],fmt="o",color=BLUE,capsize=4,ms=8)
    for h,t,q in zip(hi,yy,v):
        ax.text(h+.0007,t,f"{q:+.4f}",va="center",size=11.8,color=BLUE)
    ax.set_xlim(-.001,hi.max()*1.26)
    ax.set_ylim(-.6,len(v)-.4)
    ax.set_yticks(yy,[cell_name(k) for k in cells])
    ax.axvline(0,color=INK,lw=1.25)
    ax.set_xlabel("LPIPS, latent minus pixel   →   favors pixel")
    save(f,1)


def figure2():
    f = canvas("What does the gate learn from channel information?",
               "The two endpoint images carry useful link information. Separating CSI error from thermal noise helps more in controlled interventions.")
    ids = [7,4,3,5,6,8]
    ofdm = [c for k,c in C1["cells"].items() if k.endswith("ofdm_inhomog")]
    bounds = []
    pair = []
    for i,domain in enumerate((P,L)):
        ax = panel(f,i,["Pixel blending on OFDM","Latent blending on OFDM"][i],
                   left=.128,horizontal=True)
        pair.append(ax)
        for k,j in enumerate(ids):
            s = [matched(c,j,"lpips_reduction_vs_global",domain) for c in ofdm]
            bounds.extend(stat(s).ravel())
            v = 9 if i and j==6 else j
            interval(ax,np.arange(len(ofdm))[::-1]+(.5*(len(ids)-1)-k)*.134,s,v,True)
        ax.set_yticks(np.arange(len(ofdm))[::-1],list(SPLITS.values()))
        ax.set_ylim(-.5,len(ofdm)-.5)
        ax.axvline(0,color=INK,lw=1.1)
        ax.set_xlabel("LPIPS reduction vs global at matched PSNR ↑")
        ax.set_position([.128+.492*i,.52,.35,.244])
        legend(f,i,[Line2D([],[],lw=0,marker=MARK[j],ms=8,color=COL[j],
                          label=NAMES[j]) for j in [7,4,3,5,9 if i else 6,8]],3,-.006)
    for ax in pair:
        ax.set_xlim(min(0,min(bounds))-.004,max(bounds)+.003)
    ax = panel(f,2,"When does full CSI help?",
               "Pixel full vs each comparator. Dots show means, bars show cell IQRs.",
               left=.131,horizontal=True)
    methods = [2,7,4,3,5]
    for i,(study,col) in enumerate(((C1,GRAY),(C2,BLUE))):
        values = np.array([[matched(c,j,"full_lpips_reduction")["estimate"]
                            for c in study["cells"].values()] for j in methods])
        y = np.arange(len(methods))[::-1]+(.14 if not i else -.14)
        lo,hi = np.percentile(values,[25,75],axis=1)
        ax.hlines(y,lo,hi,color=col,lw=3.2,alpha=.67)
        ax.scatter(values.mean(1),y,s=92,color=col,edgecolor="white",marker="so"[i],zorder=5)
        for v,z in zip(values,y):
            ax.text(1.015,z,f"{sum(v>0)}/{len(v)}",color=col,va="center",
                    transform=ax.get_yaxis_transform(),size=11.5,weight="bold")
    ax.set_position([.131,.089,.296,.222])
    ax.set_yticks(range(len(methods))[::-1],[NAMES[j] for j in methods])
    ax.set_ylim(-.5,len(methods)-.5)
    ax.axvline(0,color=INK,lw=1,ls=":")
    ax.set_xlabel("Comparator LPIPS minus full CSI LPIPS")
    legend(f,2,[Line2D([],[],color=j,marker=m,label=t) for j,m,t in
                [(GRAY,"s","C1 transfer"),(BLUE,"o","C2 controlled")]],shift=-.035)
    ax.text(1.015,1.01,"Wins",weight="bold",transform=ax.transAxes,fontsize=11)
    ax = panel(f,3,"Semantic similarity on ImageNet OFDM")
    cell = C1["cells"]["test150_ofdm_inhomog"]
    ids = [2,7,4,3,9,6]
    for j in ids:
        y = rows(cell,L if j==9 else P)[6 if j==9 else j,:,DINO]
        ax.plot(C1["lambdas"],y,**line_opts(j))
    ax.set_position([.578,.089,.392,.239])
    ax.set_xscale("log")
    ax.set_xticks(C1["lambdas"],[f"{v:g}" for v in C1["lambdas"]])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set(xlabel="Perceptual weight λ (log scale)",ylabel="DINOv2 cosine ↑")
    legend(f,3,[key(j) for j in ids],3,-.005)
    save(f,2)


def figure3():
    natural = C2["natural"]
    ks = max(t["ks"] for t in natural.values())
    diff = max(t["max_abs"] for t in natural.values())
    f = canvas("Identical effective SINR, different responses to phase error",
               f"All {len(natural)} natural pairs have KS = {ks:.3f} and max |ΔSINR| = {diff:g}. "
               f"The phase sweep holds reported CSI fixed. Gate comparisons use λ = {LAM:g}.")
    cells = C2["cells"]
    surgical = C2["surgical"]
    ids = [(P,5,5),(P,6,6),(L,6,9),(P,8,8)]
    ax = panel(f,0,"Natural Rayleigh pairs")
    legend(f,0,[key(j) for _,_,j in ids])
    ax.remove()
    for i,n in enumerate(list(surgical)[:2]):
        ax = f.add_axes([.086+i*.205,.521,.189,.224])
        ax.grid(axis="y",color=GRID)
        data = sorted((cells[t["thermal"]]["settings"]["mean_sinr_db"],t)
                      for t in natural.values() if t["thermal"].startswith(n+"_"))
        db = np.array([k for k,_ in data])
        for q,(domain,m,j) in enumerate(ids):
            stats = []
            for _,t in data:
                s = t["c_minus_t"][domain]["alpha_delta"]
                stats.append(dict(estimate=s["estimate"][m][J],ci95=np.array(s["ci95"])[:,m,J]))
            interval(ax,db+(q-1.5)*.092,stats,j)
        ax.axhline(0,color=GRAY,lw=1)
        ax.set_xticks(db,[f"{t:g}" for t in db])
        ax.set_xlabel("Mean SINR (dB)")
        ax.set_title(SPLITS[n],fontsize=12.5,weight="bold")
        if not i:
            first = ax
            ax.set_ylabel("Mean α, CSI minus thermal")
        else:
            lo,hi = np.array([first.get_ylim(),ax.get_ylim()]).T
            for a in (ax,first):
                a.set_ylim(min(lo),max(hi))
            ax.tick_params(labelleft=False)
    ax = panel(f,1,"Separating rotation from radial error")
    variants = ["Regime-T","Regime-C-AmpOnly","Regime-C-PhaseOnly","Regime-C-Full"]
    def summary(k):
        group = [cells[t[k]] for t in surgical.values()]
        return np.mean([[*rows(c)[1,0,[LP,DINO]],c["diagnostics"]["iq_rotation_mse"],
                         c["diagnostics"]["radial_mse"]] for c in group],0)
    target = cells[next(iter(surgical.values()))["Regime-C-Full"]]["settings"]["mean_sinr_db"]
    mat = np.stack([summary(key) for key in variants])
    x = np.arange(len(mat))
    for j,col in enumerate((RED,TEAL)):
        bars = ax.bar(x+(j-.5)*.376,mat[:,j],.364,color=col)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=11)
    ax.set_ylim(0,mat[:,:2].max()*1.22)
    ax.set_xticks(x,["Thermal","Amp only","Phase only","Full CSI"])
    ax.set_position([.585,.559,.385,.21])
    ax.set_ylabel(f"Mean endpoint score at {target:g} dB")
    # Finite-block ZF diagnostics, averaged with equal weight per dataset.
    for i,label in enumerate((r"I/Q $\bar Q_N$",r"Radial $\bar R_N$")):
        ax.text(-.025,-.255-i*.112,label,ha="right",va="center",size=11.5,transform=ax.transAxes)
        for z,v in enumerate(mat[:,i+2]):
            ax.text(z,-.255-i*.112,f"{v:.3f}",ha="center",va="center",size=11.5,
                    transform=ax.get_xaxis_transform())
    legend(f,1,[Patch(color=RED,label="Generative LPIPS ↓"),Patch(color=TEAL,label="DINOv2 cosine ↑")])
    doses = sorted((cells[k]["settings"]["deg"],v) for v,k in next(iter(surgical.values())).items()
                   if v.startswith("phase"))
    degrees = [s for s,_ in doses]
    ax = panel(f,2,"Pure phase jitter degrades the generative endpoint")
    ax.remove()
    colors = [BLUE,RED,TEAL]
    handles = []
    for i,(metric,title) in enumerate(((LP,"LPIPS ↓"),(DINO,"DINOv2 cosine ↑"))):
        ax = f.add_axes([.071+.22*i,.096,.18,.218])
        ax.grid(axis="y",color=GRID)
        ax.set_title(title,fontsize=12.5,weight="bold")
        for j,(n,t) in enumerate(surgical.items()):
            curve = [rows(cells[t[k]])[1,0,metric] for _,k in doses]
            line, = ax.plot(degrees,curve,marker="os^"[j],ms=7,ls=["-","--","-."][j],
                            color=colors[j],label=SPLITS[n])
            if not i:
                handles.append(line)
        ax.set_xticks(degrees)
        ax.set_xlabel("Phase SD (degrees)")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    legend(f,2,handles)
    ax = panel(f,3,"Only the latent gate crosses its oracle")
    ids = [(P,8,8),(L,8,10),(P,6,6),(L,6,9)]
    for d,m,j in ids:
        values = np.mean([[rows(cells[t[k]],d)[m,J,ALPHA] for _,k in doses]
                          for t in list(surgical.values())[:2]],axis=0)
        ax.plot(degrees,values,**line_opts(j))
    ax.set_xticks(degrees)
    ax.set_position([.578,.096,.392,.234])
    ax.set(xlabel="Phase SD (degrees)",ylabel="Mean α on COCO and ImageNet")
    legend(f,3,[key(j,"Pixel oracle" if j==8 else None) for _,_,j in ids],2,-.005)
    save(f,3)


def plate_scores(net,ref,images):
    # Use the actual seed-mean gate reconstruction, not the mean of three LPIPS scores.
    import torch
    with torch.no_grad():
        y = torch.from_numpy(np.stack(images))
        x = torch.from_numpy(ref)[None].expand_as(y)
        lp = net(x,y,normalize=True).flatten()
        ps = -10*(x-y).square().mean((1,2,3)).log10()
        return list(zip(ps.tolist(),lp.tolist()))


def figure4(z):
    import lpips
    import torch
    torch.set_num_threads(4)
    # This pinned LPIPS version calls torchvision with pretrained=True. Limit
    # the compatibility filter to those two notices during construction.
    with warnings.catch_warnings():
        for message in ("The parameter 'pretrained' is deprecated",
                        "Arguments other than a weight enum or `None` for 'weights' are deprecated"):
            warnings.filterwarnings("ignore", message, UserWarning, r"torchvision\.models\._utils$")
        net = lpips.LPIPS(net="alex",verbose=False).eval().requires_grad_(False)
    f = plt.figure(figsize=(16,10.65))
    f.text(.022,.956,"Where the receiver uses generated detail",weight="bold",fontsize=23)
    f.text(.023,.918,f"Each strip uses the same crop in all columns. Numbers under RGB images give PSNR (dB) / AlexNet LPIPS.  "
           f"Pixel full uses the seed-mean gate at λ = {LAM:g}.",color=GRAY,fontsize=13.4)
    # Qualitative selection among the first four images of each high-resolution set.
    # Keep the indices fixed for reproducibility. Matched zooms are unmodified crops.
    examples = [("kodak512","ofdm_inhomog",2),("openimages512","phase_hallucination",0)]
    j = list(z["lambdas"]).index(LAM)
    for r,(dataset,mode,idx) in enumerate(examples):
        prefix = f"{dataset}_{mode}_"
        def item(key):
            return z[prefix+key][idx]
        ref,mu,g,y = [item(k) for k in ("x","mu","g","Pixel-Blend_full_rgb")]
        scores = plate_scores(net,ref,[mu,g,y])
        tag = f"Kodak {idx+1:02}" if not r else f"OpenImages {z['openimages'][idx]}"
        context = "Frequency-selective OFDM" if not r else "Multiplicative phase jitter"
        if r:
            phasekey = C2["surgical"]["kodak512"]["phase35"]
            deg = C2["cells"][phasekey]["settings"]["deg"]
            context += f" at {deg:g}°"
        print(tag,mode,scores)
        top = .86-r*.439
        f.text(.022,top,chr(65+r),color=BLUE,weight="bold",fontsize=19)
        f.text(.047,top,context,weight="bold",fontsize=17)
        f.text(.976,top,tag+f"   /   {ref.shape[-1]} × {ref.shape[-1]}",ha="right",fontsize=13)
        other = "oracle" if r else "wave2"
        base = item(f"Pixel-Blend_{other}_alpha")[j]
        full = item("Pixel-Blend_full_alpha")[j]
        physical = np.degrees(item("phase").squeeze()) if r else 10*np.log10(item("sinr").squeeze())
        titles = ["Reference","Phase (°)" if r else "SINR (dB)","Fidelity μ","Generative g",
                  "Patch oracle" if r else "Wave 2 gate","Pixel full gate","Reconstruction"]
        images = [ref,physical,mu,g,base,full,y]
        w = .1305
        h = w*16/10.65
        bottom = top-.052-h
        # Maximize local RGB disagreement in a fixed square on the RB lattice.
        side = ref.shape[-1]
        crop = side//4
        step = side//physical.shape[0]
        err = np.abs(mu-g).mean(0)
        _,yy,xx = max((err[a:a+crop,b:b+crop].mean(),a,b)
                      for a in range(0,side-crop+1,step) for b in range(0,side-crop+1,step))
        print("zoom x,y,side",xx,yy,crop)
        for k,(title,data) in enumerate(zip(titles,images)):
            left = .022+k*.1376
            ax = f.add_axes([left,bottom,w,h])
            ax.set_axis_off()
            ax.set_title(title,fontsize=13,weight="bold",pad=7)
            if k==1:
                radius = np.ceil(np.max(abs(data))/5)*5
                cmap = "RdBu_r" if r else "cividis"
                low = -radius if r else np.floor(data.min()/5)*5
                high = radius if r else np.ceil(data.max()/5)*5
                link = ax.imshow(data,cmap=cmap,vmin=low,vmax=high,interpolation="nearest")
                if not r:
                    # Starved NMSE range is separated from both other subbands.
                    a,b = np.where(np.exp(item("csi")[2])>.1)
                    ax.scatter(b,a,s=8,color="white",edgecolors=INK,linewidths=.5)
                cb = f.colorbar(link,cax=f.add_axes([left+.004,bottom-.025,w-.008,.011]),
                                orientation="horizontal",ticks=[low,0,high])
                cb.ax.tick_params(labelsize=10.5,length=2,pad=2)
            elif k in (4,5):
                heat = ax.imshow(data,cmap="viridis",vmin=0,vmax=1,interpolation="none")
                if k==5:
                    cb = f.colorbar(heat,cax=f.add_axes([left-.13,bottom-.025,.251,.011]),
                                    orientation="horizontal",ticks=[0,.25,.5,.75,1])
                    cb.ax.tick_params(labelsize=10.5,length=2,pad=2)
            else:
                ax.imshow(data.transpose(1,2,0),interpolation="none")
                if k:
                    ps,lp = scores[[2,3,6].index(k)]
                    f.text(left+w/2,bottom-.026,f"{ps:.2f} / {lp:.3f}",ha="center",size=12.6,
                           color=BLUE if k==6 else INK,weight="bold")
                else:
                    for color,lw in [(INK,2.8),("white",1.5)]:
                        ax.add_patch(Rectangle((xx-.5,yy-.5),crop,crop,fill=False,ec=color,lw=lw))
        # Detail row: exact aligned RGB crop, with no contrast or color adjustment.
        f.text(.023,bottom-.094,f"{crop} px detail",size=13.5,weight="bold")
        f.text(.023,bottom-.124,f"x = {xx}, y = {yy}",size=12,color=GRAY)
        for col,k in enumerate((0,2,3,6)):
            left = .17+col*.144
            zoom = f.add_axes([left,bottom-.16,.068,.068*16/10.65])
            zoom.imshow(images[k][:,yy:yy+crop,xx:xx+crop].transpose(1,2,0),interpolation="none")
            zoom.axis("off")
            f.text(left+.076,bottom-.110,["X","μ","g","ŷ"][col],size=16,color=BLUE,weight="bold")
        f.text(.737,bottom-.087,"Generative weight α",weight="bold",fontsize=13)
        f.text(.737,bottom-.115,"0  fidelity     /     1  generative",fontsize=12)
        f.text(.737,bottom-.147,"White dots mark CSI NMSE > −10 dB." if not r else
               "The phase map shows realized rotation.",size=11.5,color=GRAY)
    save(f,4)


if __name__ == "__main__":
    C1 = read("trackC_c1_context_gates_pareto.json")
    C2 = read("trackC_c2_natural_isosinr_and_hallucination.json")
    assert C1["methods"] == C2["methods"] and C1["metrics"] == C2["metrics"]
    PSNR,LP,DINO,ALPHA = [C1["metrics"].index(k) for k in ("psnr","lpips_alex","dinov2_cos","alpha")]
    with np.load(RES / "cache" / C2["visual_plates"]) as plates, mpl.rc_context(STYLE_RC):
        LAM = float(plates["rgb_lambda"])
        J = C2["lambdas"].index(LAM)
        figure1()
        figure2()
        figure3()
        figure4(plates)
