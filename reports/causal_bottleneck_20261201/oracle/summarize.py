"""Pair source-level metric changes across all receiver diagnostics on the selected 128 images."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CONTRASTS=[
    ("adaptive","fixed"),("perfect_control","adaptive"),("true_weakest","perfect_control"),
    ("true_gain_merge","perfect_control"),("image_hindsight","perfect_control"),
    ("image_hindsight","true_weakest"),("image_hindsight","adaptive"),
    ("exact4","perfect_control"),("exact8","exact4"),("clean32","exact8"),
    ("clean32","adaptive"),("exact4","first_only"),("image_hindsight","fixed")]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(metric,values):
    result={"mean":values.mean(-1)}
    if metric=="psnr":
        result["p10"]=np.quantile(values,.1,axis=-1)
        result["bottom13_mean"]=np.partition(values,12,axis=-1)[...,:13].mean(-1)
    else:
        result["p90"]=np.quantile(values,.9,axis=-1)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--result",type=Path,default=HERE/"result")
    p.add_argument("--output",type=Path,default=HERE/"analysis")
    args=p.parse_args()
    args.output.mkdir(exist_ok=True)
    records=read(args.result/"events.csv")
    armnames=sorted({r["arm"] for r in records})
    ids=sorted(json.loads((args.result/"selection.json").read_text())["ids"])
    assert len(ids)==128
    raw={(r["source_id"],int(r["snr_db"]),int(r["repeat"]),r["arm"]):
         (float(r["psnr"]),float(r["dists"])) for r in records}
    assert len(raw)==len(records)==128*2*4*len(armnames)
    bank=np.random.default_rng(20261203).integers(0,128,size=(5000,128),dtype=np.int32)
    means=[]
    deltas=[]
    detail=[]
    matched_difficulty=[]
    for snr in (4,10):
        arr={a:np.array([[raw[s,snr,r,a] for r in range(4)] for s in ids]).mean(1) for a in armnames}
        # Image membership stays fixed across all counterfactuals. Selection uses the
        # fixed arm and its four draws, so these conditional summaries are descriptive.
        difficulty=np.argsort(arr['fixed'][:,0],kind='stable')
        for tag,indices in [('fixed_bottom13',difficulty[:13]),('fixed_middle102',difficulty[13:-13]),('fixed_top13',difficulty[-13:])]:
            for arm,values in arr.items():
                matched_difficulty.append(dict(snr_db=snr,group=tag,arm=arm,count=len(indices),
                    psnr=values[indices,0].mean(),dists=values[indices,1].mean(),
                    mean_psnr_gain_over_actual=(values[indices,0]-arr['adaptive'][indices,0]).mean()))
        for a,values in arr.items():
            for name,(p,d) in zip(ids,values):
                detail.append(dict(source_id=name,snr_db=snr,arm=a,psnr=p,dists=d))
        for j,metric in enumerate(("psnr","dists")):
            scored={}
            for a,values in arr.items():
                values=values[:,j]
                scored[a]=stats(metric,values),stats(metric,values[bank])
                for key,estimate in scored[a][0].items():
                    lb,ub=np.quantile(scored[a][1][key],[.025,.975])
                    means.append(dict(snr_db=snr,metric=metric,stat=key,arm=a,n_sources=len(ids),estimate=estimate,lower95=lb,upper95=ub))
            for a,b in CONTRASTS:
                for key,estimate in scored[a][0].items():
                    lb,ub=np.quantile(scored[a][1][key]-scored[b][1][key],[.025,.975])
                    deltas.append(dict(snr_db=snr,metric=metric,stat=key,arm=a,reference=b,n_sources=len(ids),
                                       estimate=estimate-scored[b][0][key],lower95=lb,upper95=ub))
    write(args.output/"summary.csv",means)
    write(args.output/"paired.csv",deltas)
    write(args.output/"source_means.csv",detail)
    write(args.output/"fixed_rank_means.csv",matched_difficulty)
    candidates=read(args.result/"candidate_scores.csv")
    assert len(candidates)==4096
    selection=[]
    for snr in (4,10):
        these=[r for r in candidates if int(r["snr_db"])==snr]
        for rid,records in [('all',these)]+[(str(i),[r for r in these if int(r['round'])==i]) for i in range(4)]:
            wins=[]
            gaps=[]
            for r in records:
                scores=[float(r['candidate_'+str(k)]) for k in range(8)]
                incumbent=float(r['incumbent_psnr'])
                assert abs(scores[int(r['original'])]-incumbent)<.0001
                assert abs(scores[int(r['selected'])]-max(scores))<.0001
                gaps.append(max(scores)-incumbent)
                wins.append(int(r['selected'])==int(r['original']))
            selection.append(dict(snr_db=snr,round=rid,count=len(wins),incumbent_is_best=sum(wins),
                                  fraction_incumbent_best=np.mean(wins),mean_step_gain_db=np.mean(gaps),
                                  median_step_gain_db=np.median(gaps),fraction_step_gain_over_0p1db=np.mean(np.array(gaps)>.1)))
    write(args.output/"address_choice.csv",selection)
    (args.output/"analysis_receipt.json").write_text(json.dumps(dict(bootstrap_unit="source within SNR, four repeats averaged",
        resamples=5000,seed=20261203,source_count=128,indices_sha256=hashlib.sha256(bank.tobytes()).hexdigest(),
        events_sha256=hashlib.sha256((args.result/"events.csv").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    main()
