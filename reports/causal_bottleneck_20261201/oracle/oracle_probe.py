"""Matched replay to distinguish feedback, addressing, repair observation, and waveform limits."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
BASE=Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
PARENT=BASE/"code/liulu/analysis/var_comm_causal_retransmit_20261201"
sys.path.insert(0,str(PARENT))
import run_causal as parent

air=parent.air
old=parent.old
s=parent.s
OUT=HERE/"result"
TMP=s.TMP/"causal_bottleneck_oracle_20261201"
PROTOCOL=json.loads((HERE/"protocol.json").read_text())
ORIGINAL=("first_only","fixed","fixed_spread","adaptive")


def read_csv(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def setup():
    for name, digest in PROTOCOL["parent_hashes"].items():
        assert s.digest(PARENT/name)==digest,name
    parent.OUT=OUT
    parent.TMP=TMP
    model,head,reg,mu,var=parent.source_setup()
    before=json.loads((PARENT/"result/provenance.json").read_text())
    now=json.loads((OUT/"provenance.json").read_text())
    assert before==now
    s.save(OUT/"bound.json",dict(protocol=s.digest(HERE/"protocol.json"),parent=PROTOCOL["parent_hashes"]))
    sources,ids=s.source("common500",OUT)
    before=json.loads((PARENT/"result/common500.json").read_text())
    now=json.loads((OUT/"common500.json").read_text())
    assert before==now
    return model,head,reg,mu,var,sources,ids


def input_metrics():
    return {(row["source_id"],int(row["snr_db"]),int(row["repeat"]),row["arm"]):
            (float(row["psnr"]),float(row["dists"])) for row in read_csv(PARENT/"result/events.csv")}


def input_decisions():
    return {(row["source_id"],int(row["snr_db"]),int(row["repeat"]),int(row["round"])):
            [int(row[q]) for q in ("requested","tx_decoded","rx_echo","accepted")]
            for row in read_csv(PARENT/"result/decisions.csv")}


def native_scores(model,dists,x,z):
    image=old.decode(model,z)
    p,d=s.quality(x,image,dists)
    return image, torch.as_tensor(p).numpy(), torch.as_tensor(d).numpy()


def save_examples(image,arm,snr):
    arr=parent.image_rgb(image[:3])
    for j,rgb in enumerate(arr):
        dest=OUT/"examples"/f"{snr}_{j}_{arm}.png"
        with dest.open("xb") as stream:
            Image.fromarray(rgb).save(stream,format="PNG")


def repair_bank(raw,z,tx,mu,var,floor,obs,sigma,blend):
    device=z.device
    ones=torch.ones(len(z),dtype=torch.bool,device=device)
    bank=[]
    for r in range(4):
        block=slice(8*r,8*r+8)
        candidates=[]
        for k in range(8):
            idx=torch.arange(k*384,(k+1)*384,device=device).expand(len(z),-1)
            rep,_=air.repeat_send(tx[:,block],idx,384,obs[0][:,r,8],obs[2][:,r,96:]*sigma)
            candidates.append(air.merge(z[:,block],raw[:,r],mu[block],var[block],idx,rep,ones,floor,blend))
        bank.append(torch.stack(candidates,dim=1))
    return torch.stack(bank,dim=1)


def select_wave(bank,addresses):
    batch=torch.arange(len(bank),device=bank.device)
    return torch.cat([bank[batch,r,addresses[:,r]] for r in range(4)],dim=1)


def clean_requested(z,tx,addresses):
    result=z.clone()
    batch=torch.arange(len(z),device=z.device)
    for r in range(4):
        k=8*r+addresses[:,r]
        result[batch,k]=tx[batch,k]
    return result


def gain_informed(z,tx,mu,var,first_h,repair_h,addresses,noise,sigma,blend):
    result=z.clone()
    batch=torch.arange(len(tx),device=tx.device)
    for r in range(4):
        k=addresses[:,r]
        absolute=8*r+k
        v=tx[batch,absolute]
        # Effective second gain includes private transmitter normalization, diagnostic use only.
        g2=repair_h[:,r]*(384/v.abs().square().sum(-1)).sqrt()
        y2=g2[:,None]*v+noise[:,r,96:]*sigma
        mean=mu[absolute]
        variance=var[absolute].clamp_min(.015)
        p1=first_h[batch,r,k].abs().square().unsqueeze(-1)
        p2=g2.abs().square().unsqueeze(-1)
        r2=mean+variance*g2.conj()[:,None]*(y2-g2[:,None]*mean)/(p2*variance+sigma*sigma)
        w=blend*p2/(p1+p2+sigma*sigma/variance)
        original=z[batch,absolute]
        result[batch,absolute]=original+w*(r2-original)
    return result


def image_sweep(model,x,bank,requested,start_psnr,ids,snr,repeat):
    batch=torch.arange(len(x),device=x.device)
    selected=requested.clone()
    current=select_wave(bank,selected)
    quality=torch.as_tensor(start_psnr,device=x.device)
    rows=[]
    for r in range(4):
        block=slice(8*r,8*r+8)
        values=[]
        for k in range(8):
            probe=current.clone()
            probe[:,block]=bank[:,r,k]
            values.append(s.compute_psnr_batch(x,old.decode(model,probe)))
        values=torch.stack(values,dim=1)
        incumbent=selected[:,r].clone()
        assert (values[batch,incumbent]-quality).abs().max()<1e-4
        top,choice=values.max(dim=1)
        selected[:,r]=torch.where(top>values[batch,incumbent],choice,incumbent)
        quality=values[batch,selected[:,r]]
        current[:,block]=bank[batch,r,selected[:,r]]
        scores=values.cpu().tolist()
        for j,sid in enumerate(ids):
            rows.append(dict(source_id=sid,snr_db=snr,repeat=repeat,round=r,original=int(incumbent[j]),
                selected=int(selected[j,r]),incumbent_psnr=scores[j][int(incumbent[j])],
                **{f"candidate_{i}":q for i,q in enumerate(scores[j])}))
    return current,quality,selected,rows


@torch.inference_mode()
def main():
    model,head,reg,mu,var,images,all_ids=setup()
    metric=s.scorer()
    previous=input_metrics()
    previous_ids=input_decisions()
    plans=json.loads((PARENT/"result/freeze.json").read_text())
    starts=list(range(0,481,32))
    indices=[i for start in starts for i in range(start,start+8)]
    assert len(indices)==128 and len(set(indices))==128
    waves=old.encode(model,images[indices])
    s.save(OUT/"selection.json",dict(source_indices=indices,ids=[all_ids[i] for i in indices],
        seed="4212000+snr*10000+repeat*1000+original_batch_start",original_batch_size=8))
    data,sweep_rows=[],[]
    max_dp=max_dd=0.
    replay_count=0
    for j in range(3):
        Image.fromarray(images[j].permute(1,2,0).numpy()).save(OUT/"examples"/f"source_{j}.png")
    for b,start in enumerate(starts):
        tx=waves[b*8:b*8+8]
        x=images[start:start+8].cuda().float()/255
        ids=all_ids[start:start+8]
        clean,clean_p,clean_d=native_scores(model,metric,x,tx)
        batch=torch.arange(len(tx),device=x.device)
        for snr in (4,10):
            _,rule,blend=plans[str(snr)]["adaptive"]
            sigma=10**(-snr/20)
            for repeat in range(4):
                obs=air.draws(8,4212000+snr*10000+repeat*1000+start,"cuda")
                raw,z,floor=parent.common_setup(tx,obs,model,head,mu,var,sigma)
                actual,ledger,_=parent.simulate("adaptive",rule,blend,tx,raw,z,floor,mu,var,obs,sigma,reg)
                empirical,actually_p,actually_d=native_scores(model,metric,x,actual)
                for j,sid in enumerate(ids):
                    key=(sid,snr,repeat)
                    for arm in ORIGINAL:
                        ps,ds=previous[key+(arm,)]
                        data.append(dict(source_id=sid,snr_db=snr,repeat=repeat,arm=arm,psnr=ps,dists=ds))
                    ps,ds=previous[key+("adaptive",)]
                    max_dp=max(max_dp,abs(ps-float(actually_p[j])))
                    max_dd=max(max_dd,abs(ds-float(actually_d[j])))
                    for r in range(4):
                        assert ledger[j,r,:4].int().tolist()==previous_ids[key+(r,)]
                    replay_count+=1
                assert max_dp<.0001 and max_dd<.00001,("replay",max_dp,max_dd)
                bank=repair_bank(raw,z,tx,mu,var,floor,obs,sigma,blend)
                req=ledger[:,:,0].long()
                h1=obs[0][:,:,:8]
                true_weak=h1.abs().square().argmin(-1)
                current=select_wave(bank,req)
                perfect,perfect_ps,perfect_ds=native_scores(model,metric,x,current)
                chosen4=clean_requested(z,tx,req)
                other=h1.abs().square().clone()
                other.scatter_(2,req.unsqueeze(-1),float("inf"))
                extra=other.argmin(-1)
                additional={
                    "true_weakest":select_wave(bank,true_weak),
                    "true_gain_merge":gain_informed(z,tx,mu,var,h1,obs[0][:,:,8],req,obs[2],sigma,blend),
                    "exact4":chosen4,
                    "exact8":clean_requested(chosen4,tx,extra)}
                greedy,greedy_ps,choices,address_rows=image_sweep(model,x,bank,req,perfect_ps,ids,snr,repeat)
                sweep_rows.extend(address_rows)
                additional["image_hindsight"]=greedy
                measured={"perfect_control":(perfect,perfect_ps,perfect_ds),"clean32":(clean,clean_p,clean_d)}
                for arm,latent in additional.items():
                    measured[arm]=native_scores(model,metric,x,latent)
                np.testing.assert_allclose(measured["image_hindsight"][1],greedy_ps.cpu().numpy(),atol=.0001,rtol=0)
                assert (measured["image_hindsight"][1]>=perfect_ps-.0001).all()
                for arm,(rec,ps,ds) in measured.items():
                    for j,sid in enumerate(ids):
                        data.append(dict(source_id=sid,snr_db=snr,repeat=repeat,arm=arm,psnr=float(ps[j]),dists=float(ds[j])))
                    if start==0 and repeat==0:save_examples(rec,arm,snr)
                if start==0 and repeat==0:save_examples(empirical,"adaptive",snr)
        print("finished sources",b*8+8,flush=True)
    assert replay_count==1024 and len(sweep_rows)==4096 and len(data)==11264
    s.rows(OUT/"events.csv",data)
    s.rows(OUT/"candidate_scores.csv",sweep_rows)
    s.save(OUT/"replay_check.json",dict(actual_events=replay_count,rounds_checked=replay_count*4,
        max_abs_psnr_error=max_dp,max_abs_dists_error=max_dd))
    s.finish(OUT,sources=128,channels_per_snr=4,snrs=[4,10],candidate_decodes=32768,
        oracle_events=len(data)-4*replay_count,physical_events_reused=replay_count,original_metrics_reused=4*replay_count,
        native_score_calls=7*replay_count+128,training_steps=0)


if __name__=="__main__":
    main()
