"""Locate repair gains and losses in the existing repeat-0 display arrays on CPU."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


BASE=Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
HERE=Path(__file__).resolve().parent


def remote_measure():
    import hashlib
    snapshot=BASE/"liberai-tmp/liulu/liulu-var-comm/replica_routing_20261127_v1/snapshot/experiments"
    for pkg in sorted(snapshot.iterdir()):sys.path.append(str(pkg/"src"))
    from dir2_zpac.datasets import load_split_u8
    original=load_split_u8("common500",allow_holdout=True)
    result=BASE/"code/liulu/analysis/var_comm_causal_retransmit_20261201/result"
    cache=BASE/"liberai-tmp/liulu/liulu-var-comm/causal_retransmit_20261201"
    manifest=json.loads((result/"common500.json").read_text())
    assert list(original.source_ids)==manifest["ids"]
    with (result/"events.csv").open() as f:
        data={(int(r["snr_db"]),r["source_id"],int(r["repeat"]),r["arm"]):r for r in csv.DictReader(f)}
    out=[]
    for snr in (4,10):
        arrays=[np.load(cache/f"display_{snr}_{arm}.npy",mmap_mode="r") for arm in ("fixed","adaptive")]
        assert all(a.shape==(500,256,256,3) and a.dtype==np.uint8 for a in arrays)
        ids=manifest["ids"]
        difficult=set(sorted(ids,key=lambda s:(sum(float(data[snr,s,i,"fixed"]["psnr"]) for i in range(4)),s))[:50])
        for i,s in enumerate(ids):
            source=original.images_u8[i].numpy()
            assert hashlib.sha256(source.tobytes()).hexdigest()==manifest["pixels"][i]
            actual=source.transpose(1,2,0).astype(np.float64)/255
            errors=[((a[i].astype(np.float64)/255-actual)**2).mean(2) for a in arrays]
            for arm, err in zip(("fixed","adaptive"), errors):
                native_rms=10**(-float(data[snr,s,0,arm]["psnr"])/20)
                assert abs(np.sqrt(err.mean())-native_rms)<=.5/255+1e-6
            tiles=(errors[0]-errors[1]).reshape(4,64,4,64).mean((1,3)).ravel()
            abs_tiles=np.sort(abs(tiles))
            denom=abs_tiles.sum()
            net=tiles.sum()
            assert denom>0
            out.append(dict(snr_db=snr,source_id=s,repeat=0,fixed_bottom_50=int(s in difficult),
                native_gain=float(data[snr,s,0,"adaptive"]["psnr"])-float(data[snr,s,0,"fixed"]["psnr"]),
                improved_tiles=int((tiles>0).sum()),worsened_tiles=int((tiles<0).sum()),
                mixed_sign=int(tiles.min()<0 and tiles.max()>0),net_over_abs_signed=net/denom,
                top1_abs_share=abs_tiles[-1]/denom,top4_abs_share=abs_tiles[-4:].sum()/denom,
                mse_reduction=net/16))
    print(json.dumps(out))


def write(path, values):
    with path.open("w", newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def run_client():
    # The same standalone script is streamed read-only to the frozen CPU runtime.
    cmd=f"env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {BASE.as_posix()}/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B - worker"
    completed=subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
                              "-p","8415","10.64.112.3",cmd],input=Path(__file__).read_bytes(),
                             stdout=subprocess.PIPE,check=True)
    rows=json.loads(completed.stdout)
    assert len(rows)==1000
    write(HERE/"spatial_events.csv",rows)
    summary=[]
    for snr in (4,10):
        for label in ("all", "fixed_tail"):
            subset=[r for r in rows if r["snr_db"]==snr and (label=="all" or r["fixed_bottom_50"])]
            positive=[r for r in subset if r["native_gain"]>0]
            negative=[r for r in subset if r["native_gain"]<0]
            summary.append(dict(snr_db=snr,pool=label,sources=len(subset),net_psnr_gainers=len(positive),
                net_psnr_losers=len(negative),mixed_sign_sources=sum(r["mixed_sign"] for r in subset),
                gainers_with_a_worsened_tile=sum(r["worsened_tiles"]>0 for r in positive),
                median_tiles_improved=np.median([r["improved_tiles"] for r in subset]),
                median_largest_tile_abs_share=np.median([r["top1_abs_share"] for r in subset]),
                median_largest_four_tiles_abs_share=np.median([r["top4_abs_share"] for r in subset])))
    write(HERE/"spatial_summary.csv",summary)


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:remote_measure()
    else:run_client()
