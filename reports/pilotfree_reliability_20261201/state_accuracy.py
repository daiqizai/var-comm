"""Quantify channel estimates at the same 32 block positions as the test oracle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("--arrays",type=Path)
    args=parser.parse_args()
    spec=json.loads((args.result/"blocks_manifest.json").read_text())
    p=args.arrays or Path(spec["file"])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==spec["sha256"]
    with np.load(p,allow_pickle=False) as data:
        truth=data["truth_db"].astype(float)
        estimate=data["estimate_db"].astype(float)
    with (args.result/"frames.csv").open() as f:
        frames=list(csv.DictReader(f))
    assert truth.shape==estimate.shape==(len(frames),32)
    output=[]
    for snr in (4,10):
        idx=np.array([int(r["snr_db"])==snr for r in frames])
        true=truth[idx]
        pred=estimate[idx]
        err=pred-true
        t=true-true.mean(1,keepdims=True)
        e=pred-pred.mean(1,keepdims=True)
        corr=(t*e).sum(1) / np.sqrt(np.square(t).sum(1)*np.square(e).sum(1))
        assert np.isfinite(corr).all()
        outage=true<0
        declared=pred<0
        true_positive=np.sum(outage & declared)
        topworst_actual=np.argsort(true,axis=1)[:,:8]
        topworst_estimated=np.argsort(pred,axis=1)[:,:8]
        overlap=np.any(topworst_actual[:,:,None]==topworst_estimated[:,None,:],axis=2).mean(1)
        output.append(dict(snr_db=snr,frames=len(true),blocks=true.size,
            mean_true_db=true.mean(),mean_estimated_db=pred.mean(),bias_db=err.mean(),
            mae_db=np.abs(err).mean(),rmse_db=np.sqrt(np.square(err).mean()),
            mean_within_frame_pearson=corr.mean(),median_within_frame_pearson=np.median(corr),
            mean_fraction_true_bottom_8_recovered=overlap.mean(),
            true_below_0db=outage.sum(),estimated_below_0db=declared.sum(),
            overlap_below_0db=true_positive,recall_below_0db=true_positive/outage.sum(),
            precision_below_0db=true_positive/declared.sum() if declared.any() else None))
    with (args.result/"state_accuracy.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print(json.dumps(output,default=lambda v:v.item(),indent=2))


if __name__=="__main__":
    main()
