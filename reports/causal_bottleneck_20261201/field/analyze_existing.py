"""Inspect the measured error distribution of the earlier common-budget retransmission test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("first_only", "fixed", "fixed_spread", "adaptive")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_order(x):
    return np.argsort(x, kind="stable").argsort()


def midranks(x):
    _,inverse,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts) - (counts+1)/2)[inverse]


def measure(q, a, m, n, baseline, mask):
    p, d = a[...,0][mask] - q[...,0][mask], a[...,1][mask] - q[...,1][mask]
    old, new = m[mask], n[mask]
    return dict(baseline=baseline, events=p.size, mean_fixed_psnr=q[...,0][mask].mean(),
                mean_adaptive_psnr=a[...,0][mask].mean(), mean_delta_psnr=p.mean(),
                mean_delta_dists=d.mean(), median_delta_psnr=np.median(p),
                delta_psnr_q10=np.quantile(p,.1), delta_psnr_q90=np.quantile(p,.9),
                psnr_worse=(p<0).sum(), psnr_worse_at_least_1db=(p<=-1).sum(),
                psnr_better_at_least_1db=(p>=1).sum(), psnr_abs_under_0p2db=(np.abs(p)<.2).sum(),
                dists_worse=(d>0).sum(), both_metrics_worse=((p<0)&(d>0)).sum(),
                mean_fixed_mse=old.mean(), mean_adaptive_mse=new.mean(),
                mean_event_mse_reduction_pct=100*np.mean(1-new/old),
                pooled_mse_reduction_pct=100*(1-new.mean()/old.mean()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test", type=Path, help="Parent experiment directory containing result/events.csv")
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    result = args.test / "result"
    args.out.mkdir(exist_ok=True, parents=True)
    ids = sorted(json.loads((result/"common500.json").read_text())["ids"])
    assert len(ids)==len(set(ids))==500
    idx = {key:i for i,key in enumerate(ids)}
    scores = np.full((2, len(ARMS), 500,4,2), np.nan)
    for row in read(result/"events.csv"):
        k=( (4,10).index(int(row["snr_db"])), ARMS.index(row["arm"]), idx[row["source_id"]], int(row["repeat"]))
        assert np.isnan(scores[k]).all()
        scores[k]=float(row["psnr"]),float(row["dists"])
    assert np.isfinite(scores).all() and scores[...,0].max() < 120
    # PSNR uses normalized RGB MSE and peak 1; invert per measured image and repeat.
    err = 10**(-scores[...,0]/10)
    perms=np.random.default_rng(20261201).integers(0,500,(10000,500),dtype=np.int32)
    phases=["bad_address","deep_repair","weaker_repair","missed_weakest"]
    decisions=np.full((2,500,4,4,len(phases)),np.nan)
    for row in read(result/"decisions.csv"):
        snr=int(row["snr_db"])
        k=((4,10).index(snr),idx[row["source_id"]],int(row["repeat"]),int(row["round"]))
        g=float(row["repair_true_gain2"])
        decisions[k]=[not int(row["accepted"]) or bool(int(row["wrong_merge"])),
                      10*np.log10(g)+snr<0, g<=float(row["requested_true_gain2"]),
                      int(row["requested_gain_rank"])!=1]
    assert np.isfinite(decisions).all()
    overall,subgroups,folds,stability,uncertainty,variations=[],[],[],[],[],[]
    for s,snr in enumerate((4,10)):
        a=scores[s,3]
        n=err[s,3]
        for b in range(3):
            q=scores[s,b]
            m=err[s,b]
            baseline=ARMS[b]
            mask=np.ones((500,4),dtype=bool)
            overall.append(dict(snr_db=snr,**measure(q,a,m,n,baseline,mask)))
            ratio=100*(1-n.mean(1)[perms].mean(1)/m.mean(1)[perms].mean(1))
            uncertainty.append(dict(snr_db=snr,baseline=baseline,pooled_mse_reduction_pct=100*(1-n.mean()/m.mean()),
                                    lower95=np.quantile(ratio,.025),upper95=np.quantile(ratio,.975),replicates=len(perms)))
            if baseline!="fixed":
                continue
            gain=a[...,0]-q[...,0]
            for mode,score in (("fixed_psnr",q[...,0]),("adaptive_minus_fixed_psnr",gain)):
                left=score[:,:2].mean(1)
                right=score[:,2:].mean(1)
                low_left=source_order(left)<50
                low_right=source_order(right)<50
                within=score.var(axis=1,ddof=1).mean()
                between=score.mean(1).var(ddof=1)-within/4
                stability.append(dict(snr_db=snr,quantity=mode,split_half_pearson=np.corrcoef(left,right)[0,1],
                                      split_half_spearman=np.corrcoef(midranks(left),midranks(right))[0,1],
                                      bottom50_overlap=(low_left&low_right).sum(),within_source_sd_db=within**.5,
                                      between_source_sd_db=max(0,between)**.5,
                                      single_event_between_source_var_fraction=between/(between+within)))
            for ranking, evaluation in (([0,1],[2,3]),([2,3],[0,1])):
                low=source_order(q[:,ranking,0].mean(1))<50
                for tag, subset in (("hard50",low),("others450",~low)):
                    mask=np.zeros((500,4),dtype=bool)
                    mask[np.ix_(subset,evaluation)]=True
                    row=measure(q,a,m,n,baseline,mask)
                    folds.append(dict(snr_db=snr,define_draws="-".join(map(str,ranking)),
                                      evaluate_draws="-".join(map(str,evaluation)),group=tag,**row))
            for tag, subset in (("bottom50_fixed_source",source_order(q[...,0].mean(1))<50),
                                ("other450_fixed_source",source_order(q[...,0].mean(1))>=50)):
                mask=np.tile(subset[:,None],(1,4))
                subgroups.append(dict(snr_db=snr,group=tag,**measure(q,a,m,n,baseline,mask)))
            for j,phase in enumerate(phases):
                counts=decisions[s,...,j].sum(-1)
                for count in range(5):
                    mask=counts==count
                    if mask.any():
                        subgroups.append(dict(snr_db=snr,group=f"{phase}_{count}_of_4",**measure(q,a,m,n,baseline,mask)))
            # Compare channels with worse/better *observed* fixed PSNR within each
            # source (descriptive and exposed to selection effects via the baseline).
            order=np.argsort(q[...,0],axis=1).argsort(axis=1)
            for k in range(4):
                mask=order==k
                subgroups.append(dict(snr_db=snr,group=f"fixed_quality_within_source_rank_{k+1}",**measure(q,a,m,n,baseline,mask)))
            gsrc=gain.mean(1)
            variations.append(dict(snr_db=snr,n_sources=500,event_worse=int((gain<0).sum()),
                                   source_worse=int((gsrc<0).sum()),sources_with_any_worse=int((gain<0).any(1).sum()),
                                   sources_with_all_worse=int((gain<0).all(1).sum()),
                                   corr_source_fixed_psnr_with_gain=np.corrcoef(q[...,0].mean(1),gsrc)[0,1]))
    for name, data in (("overall.csv",overall),("mse_uncertainty.csv",uncertainty),("event_groups.csv",subgroups),
                       ("separate_draws.csv",folds),("source_stability.csv",stability),("draw_variation.csv",variations)):
        save(args.out/name,data)
    reg=dict(events_sha256=hashlib.sha256((result/"events.csv").read_bytes()).hexdigest(),
             decisions_sha256=hashlib.sha256((result/"decisions.csv").read_bytes()).hexdigest(),
             shape_per_snr=[500,4], decision_rounds=16000, normalized_rgb_mse="10**(-psnr_event/10)",
             pooled="100*(1 - sum(mse_adaptive)/sum(mse_baseline))", equal_event="100*mean(1 - mse_adaptive/mse_baseline)",
             bootstrap="10000 paired draws of 500 source indices; preserve all 4 repeats for each sampled source",
             scope="Secondary description of previously measured data. Joint, source- and channel-conditioned groups are observational.")
    (args.out/"receipt.json").write_text(json.dumps(reg,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
