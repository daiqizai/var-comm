"""Generate IEEEtran tables and inline results from the reviewed Step 2 release."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import statistics
from v31_publication_data import (ROOT, D, K, E, CO, W,H,R,G,Z,B,L,P,NC,GD,HD,
    KN,O,C,CAL,LAT,row,pair,accuracy,latency,constellation,gate_rates)

PAPER = ROOT/"paper_ieee"
TEX = PAPER/"swin_oma_flow_ieee_twc.tex"
TEMPLATE = ROOT/"scripts/ieee_v31.tex.in"
LABEL = {W:"Ours-Det", H:"Chu-ICL", R:"Hua-ICL (ZC)", G:"Hua-ICL (Gauss)",
         Z:"Ours-ZC", L:"Subband-LMMSE", "Official_LMMSE":"Official + LMMSE",
         "Official_genie":"Official + Genie", "Tuned_genie":"Tuned + Genie",
         P:"Ours-Perc", NC:"No context", HD:"Chu-ICL + head", GD:"Gauss-ICL + head",
         "WLDA":"Anchor only", B:"EVM-CQI", "BPG_pilot":"Pilot-CQI","BPG_oracle_MCS":"Oracle MCS"}


def pm(v, digits=2):
    assert len(v) in (5,9)
    s=f"{v[0]:.{digits}f}"
    if len(v)==9:
        assert abs(statistics.stdev(v[2:5])-v[1])<1e-5
        s+=rf"\pm{v[1]:.{digits}f}"
    return "$"+s+"$"


def table(label, caption, columns, rows, wide=False, compact=False):
    env="table*" if wide else "table"
    fsize=r"\scriptsize" if compact else r"\footnotesize"
    stretch="0.95" if compact else "1.02"
    out=[rf"\begin{{{env}}}[!t]",rf"\centering{fsize}",
         rf"\caption{{{caption}}}\label{{tab:{label}}}",
         rf"\setlength{{\tabcolsep}}{{2pt}}\renewcommand{{\arraystretch}}{{{stretch}}}",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"+"c"*(len(columns)-1)+r"@{}}\toprule",
         " & ".join(columns)+r"\\ \midrule"]
    for r in rows:
        if r is None:
            out.append(r"\midrule")
        else:
            assert len(r)==len(columns)
            out.append(" & ".join(r)+r"\\")
    return "\n".join(out+[r"\bottomrule\end{tabular*}",rf"\end{{{env}}}"])


def tables():
    data={}
    rows=[]
    for t in ["Official_genie","Official_LMMSE","Tuned_genie",L,None,G,R,H,Z,"WLDA",W,None,P]:
        rows.append(None if t is None else [LABEL[t]]+[pm(row(c,t),3) for c in C])
    data["dist"]=table("dist",
        r"Kodak24 PSNR (dB) at fixed frame length ($N=256$ symbols/subband, $k=32$, $R=4$). Analog rows assume protected 10-bit frame-gain signaling (in-band BCH-soft is evaluated in Table~\ref{tab:agc}); Genie rows provide known subband gains under identical framing. Trained rows show mean $\pm$ sample SD over three seeds.",
        ["Receiver",*C],rows,True)
    rows=[]
    for c in C:
        for t in ["BPG_pilot", B, "BPG_oracle_MCS"]:
            rows.append([c,LABEL[t],f"{row(c,t)[0]:.2f}",f"{row(c,t,3)[0]:.3f}",
                         f"{D['digital_outage_pct'][K][c][t]:.2f}"])
        rows.append(None)
    data["digital"]=table("digital",r"Kodak24 BPG + 5G NR. Outages enter the means. Oracle MCS is retrospective.",
        ["Link","Policy","PSNR (dB)","VGG","Outage (\\%)"],rows[:-1],compact=True)
    rows=[]
    for c in C:
        for t in (G,R,H,Z):
            mu,lo,hi,a,b,_,p=pair(c,t)
            mantissa,exp=f"{p:.2e}".split("e")
            sig=f"{p:.4f}" if p>=.001 else r"$%s\times10^{%d}$"%(mantissa,int(exp))
            rows.append([c,LABEL[t],f"{mu:+.4f}",f"$[{lo:.4f},{hi:.4f}]$",f"$[{a:.4f},{b:.4f}]$",sig])
        rows.append(None)
    data["contrasts"]=table("contrasts",r"Kodak24 paired PSNR differences in dB, Ours-Det minus comparator. Marginal 95\% intervals and two-sided Holm-adjusted tests.",
        ["Link","Comparator","Difference","BCa interval",r"Paired $t$ interval",r"Holm $p$"],rows[:-1],True,compact=True)
    rows=[]
    for c in C:
        for t in [B,G,H,W,HD,NC,P]:
            rows.append([c,LABEL[t],pm(row(c,t,0,E),3),pm(row(c,t,5,E)),
                         pm(row(c,t,0,CO),3),pm(row(c,t,5,CO),5)])
        rows.append(None)
    data["tasks"]=table("tasks",r"External image sets ($k=32$, $R=4$), mean $\pm$ seed SD where trained. Top-1 uses ImageNet-Ext200 and CLIP-T uses COCO-Val200; EVM-CQI experiences 100\% outage on C5.",
        ["Link","Receiver","ImageNet (dB)",r"Top-1 (\%)","COCO (dB)","CLIP-T"],rows[:-1],True,compact=True)
    rows=[]
    for c in C:
        for t in (W,GD,HD,NC,P):
            rows.append([c,LABEL[t],pm(row(c,t)),pm(row(c,t,3),4)])
        rows.append(None)
    data["heads"]=table("heads",r"Kodak24 perceptual endpoint controls across C1--C5. LPIPS-VGG was excluded from the training objective. Mean $\pm$ seed SD.",
        ["Link","Receiver","PSNR (dB)","LPIPS-VGG"],rows[:-1],compact=True)
    rows=[]
    for n,d in LAT.items():
        for tag,key in [(L,L),(H,D["methods"][H]),(W,D["methods"][W]+"_script")]:
            rows.append([n,LABEL[tag]]+[f"{d[key][k]:.3f}" for k in
                        ("equalizer_eager_ms","equalizer_graph_ms","full_rx_graph_ms")])
        rows.append(None)
    data["timing"]=table("timing",r"Median A800 time (ms). First two timing columns cover equalization. Last column includes decoding.",
        [r"$N_d$","Receiver","Eager","Graph","Full graph"],rows[:-1],compact=True)
    rows=[]
    for c,variants in D["agc"][K].items():
        for tag,v in variants.items():
            counts=[]
            for frame in v["frames"]:
                if frame["errors"]==0:
                    assert abs(frame["rule3_95"]-3/frame["trials"])<1e-8
                counts.append(str(frame["errors"]))
            rows.append([c,tag.replace("_",r"\_"),pm(v["psnr"],3),*counts])
        rows.append(None)
    n=D["agc"][K]["C1"]["BCH_soft"]["frames"][0]["trials"]
    data["agc"]=table("agc",rf"Kodak24 in-band gain control. Last columns count errors per {n} frames in seed order. Each zero gives a per-seed 95\% upper bound of $3/{n}={300/n:.3f}\%$ (rule of three).",
        ["Link","Decoder","PSNR (dB)","S1","S2","S3"],rows[:-1],compact=True)
    return data


def values():
    t=D["training"]
    ref=D["reference"]
    n=sum(ref[k]["n"] for k in (K,E,CO))
    matched=sum(ref[k]["identical_to_nested"] for k in (K,E,CO))
    assert n==matched
    checks=D["empirical_checks"]
    ofdm=checks["OFDM_Chu_minus_Ramp"]
    da=checks["WLDA_IRR24_minus_IRR20"]
    false,true=gate_rates()
    draws=D["channel_draws"]
    assert draws[E]==draws[CO] and len(draws[E])==3 and len(draws[K])==5
    for seq in draws.values():
        assert seq==list(range(seq[0],seq[-1]+1))
    a=dict(kodakdraws=f"{draws[K][0]}--{draws[K][-1]}",extdraws=f"{draws[E][0]}--{draws[E][-1]}",
        total=n, matched=matched, version=ref["reference"].split("+")[0],
        train=f"{D['data']['train']['n']:,}",val=CAL["n"],base=t["seeds"][0],head=t["head_seeds"][0],
        last=t["seeds"][-1],lasthead=t["head_seeds"][-1],bs=f"{t['base_steps']:,}",hs=f"{t['head_steps']:,}",
        cells=f"{D['cells']:,}",models=sum(map(len,t["hashes"].values())),
        radii=",".join(f"{abs(x):.3f}" for x in constellation()),
        low=f"{CAL['tau_low']:.4f}",high=f"{CAL['tau_high']:.4f}",quant=f"{100*CAL['quantile']:.1f}",
        fp=f"{100*false:.2f}",tp=f"{100*true:.0f}",diff=f"{ofdm[0]:.2f}",oflo=f"{ofdm[5]:.2f}",ofhi=f"{ofdm[6]:.2f}",
        irr_d=f"{da[0]:.3f}",irr_lo=f"{da[5]:.3f}",irr_hi=f"{da[6]:.3f}",
        fmean=f"{accuracy():.1f}",fmid=f"{100*D['fisher'][1]['frame_accuracy']:.1f}",mid=t["seeds"][1],
        speed=f"{latency(1020,H)/latency(1020,W):.1f}",short=f"{latency(252,W):.2f}",
        eager_short_w=f"{latency(252,W,'eager'):.2f}",eager_short_h=f"{latency(252,H,'eager'):.2f}",
        gap=f"{D['C1_gap'][K]['reference_minus_proposed_dB']:.2f}",
        drift=f"{row('C1',W)[0]-row('drift45',W)[0]:.2f}",
        papr=f"{D['pilots']['Ramp']['max_column_papr_db']:.2f}",
        c2gain=f"{pair('C2',G)[0]:.2f}",c4gain=f"{pair('C4',G)[0]:.2f}",
        c2matched=f"{pair('C2',H)[0]:.3f}",c4matched=f"{pair('C4',H)[0]:.3f}",
        c2matched2=f"{pair('C2',H)[0]:.2f}",c4matched2=f"{pair('C4',H)[0]:.2f}",
        c5p=f"{pair('C5',H)[6]:.3f}",saturation=f"{D['gates'][K]['IRR32'][0][0]:.2f}",
        smooth=f"{D['gates'][K]['C5'][3][0]:.3f}",draw=D["channel_draws"][K][0],
        taskgain=f"{row('C2',P,5,E)[0]-row('C2',W,5,E)[0]:.2f}",
        tgenie_c2_diff=f"{row('C2',W)[0]-row('C2','Tuned_genie')[0]:.2f}",
        tgenie_c4_gap=f"{row('C4','Tuned_genie')[0]-row('C4',W)[0]:.2f}",
        tgenie_c5_gap=f"{row('C5','Tuned_genie')[0]-row('C5',W)[0]:.2f}",
        irr32_w=f"{row('IRR32',W)[0]:.2f}",irr32_h=f"{row('IRR32',H)[0]:.2f}",
        bch_c5=f"{D['agc'][K]['C5']['BCH_soft']['psnr'][0]:.3f}",
        main_c5=f"{row('C5',W)[0]:.3f}",
        clip_c2_det=f"{row('C2',W,5,CO)[0]:.5f}",clip_c2_perc=f"{row('C2',P,5,CO)[0]:.5f}")
    for k,v in D["theory"]["PA"]["Rapp_1"]["pilots"].items():
        a["mse_"+k]=f"{v['mse_12dB']:.4f}"
    for key,c,tag in [("official","C1",O),("known","C2",KN),("bpg","C2",B),
            ("offc3","C3","Official_LMMSE"),("genie","C1","Official_genie"),("offl","C1","Official_LMMSE"),
            ("raw","C1","Dynamic"),("sc","C2",W),("scr","C2","Ramp"),("cp","C2",P),("zc","OFDM_Rapp",Z),
            ("chu","OFDM_Rapp",W),("ramp","OFDM_Rapp","Ramp"),("iq","OFDM_IQ",W),("iqr","OFDM_IQ","Ramp"),
            ("saleh0","Saleh0",W),("saleh6","Saleh6",W),("s4","stale4",W),("s16","stale16",W),
            ("blind","C1",W),("k64","C2_k64_R4",W),("k96","C2_k96_R4",W)]:
        a[key]=f"{row(c,tag)[0]:.2f}"
    for key,tag in [("vgg0",W),("vgg1",P),("vggB",B),("vggN",NC),("vggH",HD)]:
        a[key]=f"{row('C2',tag,3)[0]:.4f}"
    return {k:str(v) for k,v in a.items()}


def build_manuscript(res=None):
    if res is not None and res!=D:
        raise ValueError("The publication requires the reviewed V3.1 release.")
    data={**tables(),**values()}
    tex=re.sub(r"@(\w+)@",lambda m:data[m[1]],TEMPLATE.read_text())
    bib=re.findall(r"^@\w+\{([^,]+),",(PAPER/"references.bib").read_text(),re.M)
    cites={k for g in re.findall(r"\\cite\{([^}]+)\}",tex) for k in g.split(",")}
    assert len(bib)==len(set(bib))==48 and set(bib)==cites, set(bib)^cites
    assert len(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}",tex,re.S)[1].split())<195
    assert tex.count(r"\begin{table")==tex.count(r"\includegraphics")==7
    assert "---" not in tex and "`" not in tex and "**" not in tex
    return tex


if __name__=="__main__":
    TEX.write_text(build_manuscript())
    print(TEX)
