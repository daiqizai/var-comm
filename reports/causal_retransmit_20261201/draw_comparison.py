"""Show the lower end of the PSNR distribution and the prespecified source examples."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE=Path(__file__).resolve().parent
BLUE="#0F4D92"
GRAY="#686F78"
INK="#19384B"


def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def number(x):
    return f"{x:+.2f}".replace("-","−")


def plot_population(analysis, out, normal_font, fixed, adaptive):
    sources=rows(analysis/"source_means.csv")
    paired=rows(analysis/"paired.csv")
    table={(int(r["snr_db"]),r["arm"],r["stat"]):float(r["estimate"])
           for r in rows(analysis/"summary.csv") if r["metric"]=="psnr"}
    deltas={int(r["snr_db"]):r for r in paired if r["arm"]==adaptive and r["reference"]==fixed
            and r["stat"]=="p10" and r["metric"]=="psnr"}
    font_manager.fontManager.addfont(normal_font)
    family=font_manager.FontProperties(fname=normal_font).get_name()
    mpl.rcParams.update({"font.family":[family,"DejaVu Sans"],"font.size":10,
                         "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.75,"axes.labelcolor":INK,"text.color":INK,
                         "xtick.color":INK,"ytick.color":INK,"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.75),sharey=True)
    fig.subplots_adjust(left=.084,right=.975,top=.705,bottom=.23,wspace=.24)
    handles=[]
    for ax,snr in zip(axes,(4,10)):
        ax.axhline(.10,color="#A1AAB2",ls=(0,(2,3)),lw=.8,zorder=0)
        left,right=[],[]
        for arm,color,style,symbol,caption in [(fixed,GRAY,"--","s","固定保护"),
                                              (adaptive,BLUE,"-","o","自适应补发")]:
            vals=sorted(float(r["psnr"]) for r in sources if int(r["snr_db"])==snr and r["arm"]==arm)
            n=len(vals)
            if n!=500:raise ValueError("Incomplete population figure")
            left.append(vals[0]);right.append(np.quantile(vals,.255))
            line,=ax.step(vals,np.arange(1,n+1)/n,where="post",color=color,ls=style,lw=1.6,label=caption)
            if snr==4:handles.append(line)
            ax.plot(table[snr,arm,"p10"],.10,marker=symbol,ms=6.2,mec=color,mfc="white",mew=1.2,zorder=4)
        delta=deltas[snr]
        ax.set_title(f"{snr} dB",loc="left",fontweight="bold",fontsize=12,pad=9)
        ax.set_xlim(min(left)-.28,max(right)+.18)
        ax.set_ylim(0,.25);ax.set_yticks([0,.05,.10,.15,.20,.25]);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
        ax.tick_params(length=3,width=.75);ax.grid(axis="y",color="#DCE3E7",lw=.45)
        ax.set_xlabel("每张图像的平均 PSNR（dB）",labelpad=5)
        ci=f"{number(float(delta['lower95']))}, {number(float(delta['upper95']))}"
        ax.text(0,-.33,f"P10 差值  {number(float(delta['estimate']))} dB   [ {ci} ]",transform=ax.transAxes,
                fontsize=10.4,color=BLUE)
    axes[0].set_ylabel("画质低于横轴值的图像占比")
    fig.text(.083,.925,"相同总预算下，最差一成图像的画质",fontsize=16,fontweight="bold")
    fig.text(.083,.855,"横轴越靠右，重建质量越好。空心标记为第 10 百分位。",fontsize=10,color=GRAY)
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.977,.95),ncol=2,
               borderaxespad=0,columnspacing=1.2,frameon=False,fontsize=9.2)
    fig.text(.083,.022,"P10 差值为自适应补发减固定保护。方括号为 500 张源图的配对 bootstrap 95% 区间。",fontsize=8.2,color=GRAY)
    for suff in ("png","pdf"):
        fig.savefig(out/f"psnr_lower_tail.{suff}",dpi=220,facecolor="white")
    plt.close(fig)


def key(r):
    return int(r["snr_db"]),r["source_id"],int(r["repeat"]),r["arm"]


def open_display(root, path):
    fn=(root/path).resolve(strict=True)
    if root.resolve() not in fn.parents:raise ValueError(f"Unregistered path {path}")
    with Image.open(fn) as im:
        if im.mode!="RGB" or im.size!=(256,256) or im.format!="PNG":
            raise ValueError(f"Expected native-sized lossless RGB, got {fn}")
        return im.copy()


def plot_images(result, analysis, out, regular, bold, fixed, adaptive):
    selected=rows(analysis/"selected_examples.csv")
    event_rows=rows(result/"events.csv")
    display_rows=rows(result/"examples_manifest.csv")
    events={key(r):r for r in event_rows}
    displays={key(r):r for r in display_rows}
    if len(display_rows)!=len(displays) or len(event_rows)!=len(events):raise ValueError("Duplicate event")
    decision_rows=rows(result/"decisions.csv")
    decisions={(int(r["snr_db"]),r["source_id"],int(r["repeat"]),int(r["round"])):r for r in decision_rows}
    if len(decisions)!=len(decision_rows):raise ValueError("Duplicate feedback event")
    identity=json.loads((result/"common500.json").read_text(encoding="utf-8-sig"))
    expected_pixels=dict(zip(identity["ids"],identity["pixels"]))
    fonts={name:ImageFont.truetype(str(font),size) for name,font,size in [
        ("title",bold,29),("sub",regular,17),("header",bold,21),("label",regular,18),("id",bold,18)]}
    pages={}
    for snr in (4,10):
        for gallery in ("manifest_first","fixed_tail"):
            W,H=875,1165
            canvas=Image.new("RGB",(W,H),"white");p=ImageDraw.Draw(canvas)
            def label(pos,content,font,color=INK,anchor="ls"):
                f=fonts[font]
                left,top,right,bottom=p.textbbox(pos,content,font=f,anchor=anchor)
                if min(left,top)<0 or right>W or bottom>H:
                    raise ValueError(f"Caption outside page {content}")
                p.text(pos,content,font=f,fill=color,anchor=anchor)
            title="固定保护下画质较低的样本" if gallery=="fixed_tail" else "测试清单的前三张图像"
            label((25,44),f"{snr} dB  |  {title}","title")
            subtitle=("按固定保护的逐源平均 PSNR 由低至高取第 10、25、40 名，展示第一次信道实现。" if gallery=="fixed_tail"
                      else "按预先固定的清单顺序取图，展示第一次信道实现。")
            label((25,77),subtitle,"sub",GRAY)
            xs=[25,310,595]
            for x,title in zip(xs,("源图","固定保护","自适应补发")):
                label((x+128,114),title,"header",BLUE if title=="自适应补发" else INK,"ms")
            p.line((25,122,W-24,122),fill="#C9D5D9")
            group=sorted((r for r in selected if int(r["snr_db"])==snr and r["gallery"]==gallery),key=lambda r:int(r["row"]))
            if len(group)!=3:raise ValueError("Missing gallery rows")
            tiles=[];routes=[]
            for i,sel in enumerate(group):
                source=sel["source_id"];y=133+i*322;repeat=int(sel["repeat"])
                before=None
                for j,arm in enumerate((fixed,adaptive),start=1):
                    k=snr,source,repeat,arm;r=displays[k];native=events[k]
                    if any(abs(float(native[m])-float(r[m]))>5e-5 for m in ("psnr","dists")):
                        raise ValueError(f"Gallery/native metric mismatch {k}")
                    src=open_display(result,r["source"])
                    native_sha=hashlib.sha256(np.asarray(src).transpose(2,0,1).tobytes()).hexdigest()
                    if native_sha!=expected_pixels[source] or (before is not None and before!=native_sha):
                        raise ValueError(f"Source pixel mismatch {k}")
                    before=native_sha
                    if j==1:
                        tiles.append((xs[0],y,src));canvas.paste(src,(xs[0],y))
                        tag=f"源 {sel['manifest_order']}" if gallery=="manifest_first" else f"画质排序第 {sel['fixed_source_psnr_rank']} 名"
                        label((xs[0]+128,y+282),tag,"id",INK,"ms")
                    img=open_display(result,r["path"]);tiles.append((xs[j],y,img));canvas.paste(img,(xs[j],y))
                    label((xs[j]+128,y+282),f"{float(native['psnr']):.2f} dB  /  {float(native['dists']):.3f}","label",INK,"ms")
                route=[decisions[(snr,source,repeat,j)] for j in range(4)]
                requests=[j*8+int(r["requested"])+1 for j,r in enumerate(route)]
                accepts=sum(int(r["accepted"]) for r in route)
                wrong=sum(int(r["wrong_merge"]) for r in route)
                text="、".join(map(str,requests))
                detail=f"，其中 {wrong} 轮实际地址有误" if wrong else ""
                label((xs[0],y+307),f"自适应接收机依次请求第 {text} 块，回执通过 {accepts}/4 轮{detail}。","sub",GRAY)
                routes.append(dict(source_id=source,requested_blocks=requests,accepted_rounds=accepts,wrong_merges=wrong))
            p.line((25,H-59,W-24,H-59),fill="#C9D5D9")
            label((25,H-26),"图下为本次显示重建的 PSNR（越高越好）和 DISTS（越低越好）。","sub",GRAY)
            name=f"{gallery}_{snr}db.png";canvas.save(out/name,optimize=True)
            with Image.open(out/name) as proof:
                for x,y,im in tiles:
                    if proof.crop((x,y,x+256,y+256)).tobytes()!=im.tobytes():raise ValueError("Tile pixels changed")
            pages[name]=dict(selected=group, requested=routes, checked_native_tiles=len(tiles), sha256=digest(out/name))
    (out/"example_checks.json").write_text(json.dumps({"events_sha256":digest(result/"events.csv"),
        "manifest_sha256":digest(result/"examples_manifest.csv"),"pages":pages},indent=2)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result",type=Path,default=HERE/"result")
    p.add_argument("--analysis",type=Path,default=HERE/"analysis")
    p.add_argument("--output",type=Path,default=HERE/"figures")
    p.add_argument("--fixed",default="fixed");p.add_argument("--adaptive",default="adaptive")
    default_fonts=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    p.add_argument("--regular",type=Path,default=default_fonts/"Deng.ttf")
    p.add_argument("--bold",type=Path,default=default_fonts/"Dengb.ttf")
    p.add_argument("--only",choices=("population","examples","all"),default="all")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.only in ("population","all"):
        plot_population(args.analysis,args.output,args.regular,args.fixed,args.adaptive)
    if args.only in ("examples","all"):
        plot_images(args.result,args.analysis,args.output,args.regular,args.bold,args.fixed,args.adaptive)


if __name__=="__main__":
    main()
