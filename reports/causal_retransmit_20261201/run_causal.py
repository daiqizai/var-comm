"""Evaluate online block retransmission with charged physical control and fixed comparators."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

import physical as air

ROOT = Path(__file__).resolve().parent
BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
PREV = BASE/"code/liulu/analysis/var_comm_pilotfree_reliability_20261201"
sys.path.insert(0,str(PREV))
import run_probe as old
from receiver import features, Equalizer, LocalNet

s=old.s
CFG=json.loads((ROOT/"protocol.json").read_text())
OUT=ROOT/"result"
TMP=s.TMP/"causal_retransmit_20261201"
ARMS=("first_only","fixed_spread","fixed","adaptive")


def source_setup():
    assert s.digest(PREV/"run_probe.py")==CFG["parent_run_sha256"]
    assert s.digest(PREV/"receiver.py")==CFG["parent_receiver_sha256"]
    previous_tmp=old.TMP
    old.OUT=OUT
    old.TMP=TMP
    model=old.setup()
    pt=previous_tmp/"pixel.pt"
    assert s.digest(pt)==CFG["checkpoint_sha256"]
    bundle=torch.load(pt,map_location="cuda",weights_only=False)
    head=Equalizer().cuda().eval()
    head.load_state_dict({k[6:]:v for k,v in bundle["heads"].items() if k.startswith("blind.")})
    reg=LocalNet(27,1).cuda().eval()
    reg.load_state_dict(bundle["reg"])
    # Recreate the unsaved population template and compute its per-coordinate variance.
    train=s.load_split_u8("train20k",max_train_shards=10)
    original=json.loads((PREV/"result/train1000.json").read_text())
    assert list(train.source_ids)==original["ids"]
    assert [hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for x in train.images_u8]==original["pixels"]
    tx=old.encode(model,train.images_u8)
    mu=tx.mean(0)
    variance=(tx-mu).abs().square().mean(0)
    s.save(OUT/"provenance.json",dict(current_protocol=s.digest(ROOT/"protocol.json"),checkpoint=s.digest(pt),
        templates_from_sources=1000,train_manifest=s.digest(PREV/"result/train1000.json"),
        coordinate_mean_sha256=hashlib.sha256(mu.cpu().numpy().tobytes()).hexdigest(),
        variance_sha256=hashlib.sha256(variance.cpu().numpy().tobytes()).hexdigest(),
        fixed_component_power=float(mu.abs().square().mean()),torch=torch.__version__,cuda=torch.version.cuda))
    return model,head,reg,mu,variance


def common_setup(tx,obs,model,head,mu,var,sigma):
    fade,base_noise,fwd,rev=obs
    raw,floor=air.round_observation(tx,fade,base_noise,sigma,mu,var)
    feats=features(raw.reshape(-1,32,384),mu)
    z=head(feats,torch.zeros_like(feats[2]),mu)
    return raw,z,floor


def simulate(kind,rule,blend,tx,raw,z,floor,mu,var,obs,sigma,reg):
    fade,_,fwd,rev=obs
    return air.protect(kind,rule,raw,tx,z,mu,var,floor,fade,fwd,rev,sigma,reg,blend)


def causal_checks(tx,mu,var,reg):
    obs=air.draws(len(tx),190341,"cuda")
    raw,floor=air.round_observation(tx,obs[0],obs[1],.5,mu,var)
    checks=0
    for r in range(3):
        indices=slice(r*8,r*8+8)
        changed=raw.clone()
        changed[:,r+1:]=changed[:,r+1:].conj()*17
        for rule in CFG["adaptive_candidates"]:
            a=air.request(rule,raw[:,r],mu[indices],var[indices],reg)
            b=air.request(rule,changed[:,r],mu[indices],var[indices],reg)
            assert torch.equal(a,b)
            checks+=len(a)
    words=air.walsh(tx.device)
    n=torch.arange(8,device=tx.device)
    h=torch.polar(torch.linspace(.2,2,8,device=tx.device),torch.linspace(-3,3,8,device=tx.device))
    assert torch.equal(n,air.receive_id(n,words,h,torch.zeros((8,32),device=tx.device)))
    s.save(OUT/"causal_checks.json",dict(future_perturbed_identical=checks,clean_control_ids_recovered=8,
        forward_noise_layout="indices [0:16] guard, [16:48] reverse, [48:64] guard, [64:96] echo, [96:480] repair",
        oracle_channel_arguments_to_request=[],fixed_coords_counts=[len(air.fixed_coords(k,0,"cuda")) for k in CFG["fixed_candidates"]]))


def choose(model,head,reg,mu,var,images,codes):
    scores=[]
    plans={}
    for snr in CFG["snr_db"]:
        sigma=10**(-snr/20)
        buckets={(kind,rule,blend):np.zeros((2,len(images))) for kind in ("adaptive","fixed")
                 for rule in CFG[kind+"_candidates"] for blend in CFG["blend"]}
        for repeat in range(2):
            for start in range(0,len(images),8):
                tx=codes[start:start+8]
                x=images[start:start+8].cuda().float()/255
                obs=air.draws(len(tx),3212000+snr*10000+repeat*1000+start,"cuda")
                raw,z,floor=common_setup(tx,obs,model,head,mu,var,sigma)
                for (kind,rule,blend),values in buckets.items():
                    rec,_,_=simulate(kind,rule,blend,tx,raw,z,floor,mu,var,obs,sigma,reg)
                    ps=s.compute_psnr_batch(x,old.decode(model,rec))
                    values[repeat,start:start+len(tx)]=ps.cpu().numpy()
        rank={}
        for cfg,values in buckets.items():
            averaged=values.mean(0)
            rank[cfg]=float(np.quantile(averaged,.1))
            scores.append(dict(snr_db=snr,arm=cfg[0],rule=cfg[1],blend=cfg[2],q10_psnr=rank[cfg],mean_psnr=averaged.mean()))
        chosen={}
        for arm in ("adaptive","fixed","fixed_spread"):
            candidates=[k for k in buckets if (k[0]=="fixed" and k[1]=="spread" if arm=="fixed_spread" else k[0]==arm)]
            chosen[arm]=max(candidates,key=rank.get)
        plans[snr]=chosen
        print("validation selected",snr,chosen,flush=True)
    s.rows(OUT/"validation.csv",scores)
    s.save(OUT/"freeze.json",plans)
    return plans


def image_rgb(x):
    return x.clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()


def dump_diagnostics(diag,ids,start,snr,repeat,ledger,fade):
    gain=fade.abs().square().cpu().numpy()
    nums=ledger.cpu().numpy()
    for i in range(len(nums)):
        for r in range(4):
            req,txidx,echo,ack,energy=nums[i,r]
            req,txidx,echo=map(int,(req,txidx,echo))
            rank=1+np.sum(gain[i,r,:8]<gain[i,r,req])
            diag.append(dict(source_id=ids[start+i],snr_db=snr,repeat=repeat,round=r,
                requested=req,tx_decoded=txidx,rx_echo=echo,accepted=int(ack),wrong_merge=int(bool(ack) and req!=txidx),
                requested_true_gain2=gain[i,r,req],requested_gain_rank=int(rank),repair_true_gain2=gain[i,r,8],
                repair_energy=float(energy)))


def test(model,head,reg,mu,var,images,ids,codes,plans):
    dists=s.scorer()
    tested=[]
    diag=[]
    budget=[]
    calls=0
    for snr in CFG["snr_db"]:
        sigma=10**(-snr/20)
        cache={}
        for arm in ("fixed","adaptive","first_only"):
            cache[arm]=np.lib.format.open_memmap(TMP/f"display_{snr}_{arm}.npy",mode="w+",dtype=np.uint8,shape=(500,256,256,3))
        for repeat in range(CFG["test_repeats"]):
            for start in range(0,len(ids),8):
                tx=codes[start:start+8]
                x=images[start:start+8].cuda().float()/255
                seed=4212000+snr*10000+repeat*1000+start
                obs=air.draws(len(tx),seed,"cuda")
                raw,z,floor=common_setup(tx,obs,model,head,mu,var,sigma)
                reuse={}
                for arm in ARMS:
                    plan=plans[snr].get(arm)
                    if plan not in reuse:
                        if arm=="first_only":
                            corrected=z
                            energy=tx.abs().square().sum((1,2))
                        else:
                            kind,rule,blend=plan
                            corrected,ledger,energy=simulate(kind,rule,blend,tx,raw,z,floor,mu,var,obs,sigma,reg)
                            if arm=="adaptive":
                                dump_diagnostics(diag,ids,start,snr,repeat,ledger,obs[0])
                        image=old.decode(model,corrected)
                        ps,ds=s.quality(x,image,dists)
                        reuse[plan]=(image,ps,ds,energy.cpu().numpy())
                        calls+=len(tx)
                    image,ps,ds,energy=reuse[plan]
                    if repeat==0 and arm in cache:
                        cache[arm][start:start+len(tx)]=image_rgb(image)
                    for j in range(len(tx)):
                        tested.append(dict(source_id=ids[start+j],snr_db=snr,repeat=repeat,arm=arm,
                            psnr=float(ps[j]),dists=float(ds[j]),total_energy=float(energy[j]),
                            occupied_symbol_periods=12288 if arm=="first_only" else 14208))
                del reuse
            print("tested",snr,repeat,len(tested),flush=True)
        for mem in cache.values(): mem.flush()
    s.rows(OUT/"events.csv",tested)
    s.rows(OUT/"decisions.csv",diag)
    for arm in ARMS:
        energies=[r["total_energy"] for r in tested if r["arm"]==arm]
        budget.append(dict(arm=arm,images_scored=len(energies),score_min_energy=min(energies),score_max_energy=max(energies),
            forward_symbols={"adaptive":13952,"first_only":12288}.get(arm,14208),reverse_symbols=128 if arm=="adaptive" else 0,
            guard_symbol_periods=128 if arm=="adaptive" else 0,clock_stop=13952+128+128 if arm=="adaptive" else (12288 if arm=="first_only" else 14208)))
    s.rows(OUT/"budget.csv",budget)
    return calls


def gallery(images,ids):
    with (OUT/"events.csv").open() as f:
        data=list(csv.DictReader(f))
    records=[]
    for snr in (4,10):
        sub=[r for r in data if int(r["snr_db"])==snr]
        score={(r["source_id"],r["arm"]):r for r in sub if int(r["repeat"])==0}
        fixed={sid:[] for sid in ids}
        for row in sub:
            if row["arm"]=="fixed":fixed[row["source_id"]].append(float(row["psnr"]))
        order=sorted(ids,key=lambda sid:(np.mean(fixed[sid]),sid))
        positions=sorted(set([0,1,2]+[ids.index(order[i-1]) for i in (10,25,40)]))
        arrays={a:np.load(TMP/f"display_{snr}_{a}.npy",mmap_mode="r",allow_pickle=False) for a in ("fixed","adaptive","first_only")}
        for i in positions:
            sid=ids[i]
            source_name=f"examples/src_{i}.png"
            if not (OUT/source_name).exists():Image.fromarray(images[i].permute(1,2,0).numpy()).save(OUT/source_name)
            for arm,bank in arrays.items():
                dest=f"examples/{snr}_{i}_{arm}.png"
                Image.fromarray(bank[i]).save(OUT/dest)
                row=score[(sid,arm)]
                records.append(dict(snr_db=snr,source_id=sid,repeat=0,arm=arm,source=source_name,path=dest,psnr=row["psnr"],dists=row["dists"]))
    s.rows(OUT/"examples_manifest.csv",records)


@torch.inference_mode()
def main():
    model,head,reg,mu,var=source_setup()
    val,vid=s.source("val256",OUT)
    v=old.encode(model,val[:64])
    causal_checks(v[:4],mu,var,reg)
    plans=choose(model,head,reg,mu,var,val[:64],v)
    images,ids=s.source("common500",OUT)
    assert list(ids)==json.loads((PREV/"result/common500.json").read_text())["ids"]
    original=json.loads((PREV/"result/train1000.json").read_text())
    current=json.loads((OUT/"common500.json").read_text())
    assert set(original["pixels"]).isdisjoint(current["pixels"]) and set(original["ids"]).isdisjoint(ids)
    calls=test(model,head,reg,mu,var,images,ids,old.encode(model,images),plans)
    gallery(images,ids)
    s.finish(OUT,test_sources=500,channel_draws=4,snrs=[4,10],logical_quality_events=16000,
             unique_science_decodes=calls,explicit_feedback_decisions=16000,train_gradient_steps=0)


if __name__=="__main__":
    main()
