"""Fixed-waveform image reliability diagnostic. The oracle supplies block SNR only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from receiver import Equalizer, LocalNet, channel_draw, db, features, observe, pilot_transmit

HERE = Path(__file__).resolve().parent
BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
sys.path.insert(0,str(BASE/"code/liulu/analysis/var_comm_inband_image_frontiers_20261128"))
import study as s
from dir2_zpac.blind_v3 import BlindCSIFreeTransceiver
from dir2_zpac.models import load_swinjscc_backbone

OUT = HERE/"result"
TMP = s.TMP/"pilotfree_reliability_20261201"
WEIGHTS = s.CHECK/"dir2_blind_csifree_v3/blind_blackbox/best_blind_v3.pt"
CFG = json.loads((HERE/"protocol.json").read_text())
HEADS = ("blind","oracle","estimated","pilot4")
POWERS = CFG["pilot_symbol_power_candidates"]


def setup():
    OUT.mkdir(exist_ok=False)
    (OUT/"examples").mkdir()
    assert s.digest(WEIGHTS) == CFG["blind_weights_sha256"]
    assert s.digest(s.BACKBONE)==s.CFG["swin"]
    assert s.digest(s.SNAP/"manifest.json")==s.CFG["snapshot"]
    for name, wanted in json.loads((s.SNAP/"manifest.json").read_text())["files"].items():
        assert s.digest(s.SNAP/name)==wanted, name
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topology/v).read_text() for v in ("physical_package_id","core_id"))
        physical.setdefault(key,cpu)
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    cpus = list(physical.values())
    os.sched_setaffinity(0, [cpus[(gpu*4+j)%len(cpus)] for j in range(4)])
    s.configure_runtime_env(TMP/"cache",num_threads=4)
    g = s.admit_gpu(gpu,min_free_mib=20000)
    s.configure_torch_determinism(4)
    s.seed_everything(CFG["seed"])
    torch.cuda.set_per_process_memory_fraction(.30)
    s.save(OUT/"identity.json",dict(start=time.time(),gpu=g,cpus=sorted(os.sched_getaffinity(0)),
        torch=torch.__version__,cuda=torch.version.cuda,swin=s.digest(s.BACKBONE),blind=s.digest(WEIGHTS),
        sources=s.CFG["snapshot"],protocol=s.digest(HERE/"protocol.json"),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32))
    back=load_swinjscc_backbone(s.BACKBONE,model_mode="SwinJSCC_w/_SA",c_bottleneck=96,device="cuda:0")
    model=BlindCSIFreeTransceiver(back,method="blind_blackbox").cuda().eval()
    saved=torch.load(WEIGHTS,map_location="cpu",weights_only=False)
    assert saved["method"]=="blind_blackbox"
    trained = saved["state_dict"]
    expected = {name for name in model.state_dict() if not name.startswith("backbone.")}
    assert expected.issubset(trained), sorted(expected-set(trained))[:5]
    incompat=model.load_state_dict(trained,strict=False)
    assert not incompat.unexpected_keys and all(k.startswith("backbone.") for k in incompat.missing_keys)
    model.requires_grad_(False)
    return model


@torch.no_grad()
def encode(model, images):
    waves=[]
    for batch in images.split(8):
        tx=model.encode_blind_tx(model.extract_encoder_stem(batch.cuda().float()/255))
        waves.append(torch.view_as_complex(tx.contiguous()).reshape(-1,32,384))
    wave=torch.cat(waves)
    assert (wave.abs().square().mean((1,2))-1).abs().max()<2e-5
    return wave


def decode(model, wave):
    iq=torch.view_as_real(wave.contiguous()).reshape(len(wave),-1,2)
    return model.decode_blind_rx(iq)[0].clamp(0,1)


def packs(tx, h, noise, n0, mu, pilot_power):
    raw=observe(tx,h,noise,n0)
    ordinary=features(raw,mu)
    pilot=features(observe(pilot_transmit(tx,pilot_power),h,noise,n0),mu,pilot_power)
    truth=db(h.abs().square()/n0.view(-1,1))
    return raw, ordinary, pilot, truth


def adapt(arm, heads, reg, raw, normal, pilots, truth, mu):
    if arm=="frozen_blind":
        return raw
    key=arm if arm in HEADS else "oracle"
    if arm=="blind":
        state=torch.zeros_like(normal[2])
    elif arm=="pilot4":
        state=pilots[-1]
    elif arm=="estimated":
        state=reg(normal[0]).squeeze(-1).detach()*12
    elif arm=="shifted":
        state=torch.roll(truth,16,dims=1)
    elif arm=="frame_mean":
        state=db(torch.pow(10,truth/10).mean(1,keepdim=True)).expand_as(truth)
    else:
        assert arm=="oracle"
        state=truth
    return heads[key](pilots if arm=="pilot4" else normal,state,mu,pilot=arm=="pilot4")


def save_heads(label, heads, reg):
    p=TMP/(label+".pt")
    with p.open("xb") as f:
        torch.save(dict(heads=heads.state_dict(),reg=reg.state_dict()),f)
    return s.digest(p)


def training(model, images, codes, mu):
    rng=torch.Generator().manual_seed(261202)
    base=Equalizer().cuda()
    heads=nn.ModuleDict({a:copy.deepcopy(base) for a in HEADS})
    reg=LocalNet(27,1).cuda()
    opt=torch.optim.Adam(heads.parameters(),lr=.0015)
    regopt=torch.optim.Adam(reg.parameters(),lr=.0015)
    records=[]
    for step in range(288):
        pixel=step>=240
        if step==240:
            latent_hash=save_heads("latent",heads,reg)
            for group in opt.param_groups:
                group["lr"]=.0004
            print("latent training completed",flush=True)
        batch=4 if pixel else 24
        ids=torch.randint(len(images),(batch,),generator=rng)
        tx=codes[ids]
        h,noise=channel_draw(batch,200000+step)
        snr=torch.where(torch.rand(batch,generator=rng)>.5,4.,10.).cuda()
        n0=torch.pow(10.,-snr/10).view(-1,1,1)
        raw,normal,pilots,truth=packs(tx,h,noise,n0,mu,POWERS[step%3])
        if not pixel:
            regopt.zero_grad()
            smooth=nn.functional.smooth_l1_loss(reg(normal[0]).squeeze(-1),truth.clamp(-40,40)/12)
            smooth.backward()
            regopt.step()
        opt.zero_grad()
        losses={}
        for arm in HEADS:
            result=adapt(arm,heads,reg,raw,normal,pilots,truth,mu)
            if pixel:
                loss=nn.functional.mse_loss(decode(model,result),images[ids].cuda().float()/255)
            else:
                loss=(result-tx).abs().square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            losses[arm]=float(loss.detach())
        nn.utils.clip_grad_norm_(heads.parameters(),2)
        opt.step()
        if (step+1)%24==0:
            records.append(dict(step=step+1,target="pixel" if pixel else "symbol",**losses))
            print("train",records[-1],flush=True)
    pixel_hash=save_heads("pixel",heads,reg)
    s.rows(OUT/"training.csv",records)
    return heads,reg,{"latent":latent_hash,"pixel":pixel_hash}


@torch.no_grad()
def select(model, heads,reg,images,codes,mu,weights):
    scores=[]
    for tag in ("latent","pixel"):
        blob=torch.load(TMP/(tag+".pt"),map_location="cuda",weights_only=False)
        heads.load_state_dict(blob["heads"])
        reg.load_state_dict(blob["reg"])
        for snr in (4,10):
            totals={}
            for i in range(0,len(images),8):
                tx=codes[i:i+8]
                x=images[i:i+8].cuda().float()/255
                h,noise=channel_draw(len(x),500000+1000*snr+i)
                n0=torch.tensor(10**(-snr/10),device="cuda").view(1,1,1)
                for p in POWERS:
                    batch=packs(tx,h,noise,n0,mu,p)
                    arms=HEADS if p==1 else ("pilot4",)
                    for arm in arms:
                        rec=decode(model,adapt(arm,heads,reg,*batch,mu))
                        psnr=s.compute_psnr_batch(x,rec)
                        totals.setdefault((arm,p),[]).extend(psnr.tolist())
            scores.extend(dict(stage=tag,arm=a,pilot_power=p if a=="pilot4" else 0,
                        snr_db=snr,mean_psnr=np.mean(vals),sources=len(vals)) for (a,p),vals in totals.items())
    frozen={}
    for arm in HEADS:
        candidates={}
        for row in scores:
            if row["arm"]==arm:
                candidates.setdefault((row["stage"],row["pilot_power"]),[]).append(row["mean_psnr"])
        chosen=max(candidates,key=lambda k:np.mean(candidates[k]))
        frozen[arm]={"stage":chosen[0],"pilot_power":chosen[1],"weights_sha256":weights[chosen[0]]}
        state=torch.load(TMP/(chosen[0]+".pt"),map_location="cuda",weights_only=False)
        prefix=arm+"."
        heads[arm].load_state_dict({k[len(prefix):]:v for k,v in state["heads"].items() if k.startswith(prefix)})
        if arm=="estimated":
            reg.load_state_dict(state["reg"])
    s.rows(OUT/"validation.csv",scores)
    s.save(OUT/"freeze.json",frozen)
    print("frozen",frozen,flush=True)
    return frozen


def png(name,tensor):
    rel=Path("examples")/(name+".png")
    file=OUT/rel
    a=tensor.clamp(0,1).mul(255).round().byte().permute(1,2,0).contiguous().cpu().numpy()
    with file.open("xb") as f:
        Image.fromarray(a).save(f,format="PNG")
    return rel.as_posix()


@torch.inference_mode()
def testing(model, heads, reg, images, ids, mu, power):
    metric=s.scorer()
    codes=encode(model,images)
    events, examples, frames, truths, estimates=[],[],[],[],[]
    sources={i:png("source_"+str(i), images[i].float()/255) for i in range(3)}
    for snr in (4,10):
        n0=torch.tensor(10**(-snr/10),device="cuda").reshape(1,1,1)
        for repeat in (0,1):
            for i in range(0,len(ids),8):
                x=images[i:i+8].cuda().float()/255
                tx=codes[i:i+8]
                seed=1000000+snr*10000+repeat*1000+i
                h,noise=channel_draw(len(x),seed)
                batch=packs(tx,h,noise,n0,mu,power)
                truth=batch[-1]
                est=reg(batch[1][0]).squeeze(-1)*12
                truths.extend(truth.cpu().numpy())
                estimates.extend(est.cpu().numpy())
                for j in range(len(x)):
                    frames.append(dict(source_id=ids[i+j],snr_db=snr,repeat=repeat,seed=seed,
                        batch_index=j,true_mean_snr_db=float(db((10**(truth[j]/10)).mean())),
                        true_std_snr_db=float(truth[j].std(unbiased=False)),
                        true_min_snr_db=float(truth[j].min()),est_mae_db=float((truth[j]-est[j]).abs().mean()),
                        est_rmse_db=float((truth[j]-est[j]).square().mean().sqrt())))
                for arm in CFG["arms"]:
                    rec=decode(model,adapt(arm,heads,reg,*batch,mu))
                    psnr,dists=s.quality(x,rec,metric)
                    for j in range(len(x)):
                        row=dict(source_id=ids[i+j],snr_db=snr,repeat=repeat,arm=arm,psnr=float(psnr[j]),dists=float(dists[j]))
                        events.append(row)
                        if repeat==0 and i+j<3:
                            path=png(f"{snr}_{i+j}_{arm}",rec[j])
                            examples.append(dict(**row,source=sources[i+j],path=path))
            print("complete test",snr,repeat,len(events),flush=True)
    s.rows(OUT/"events.csv",events)
    s.rows(OUT/"examples_manifest.csv",examples)
    s.rows(OUT/"frames.csv",frames)
    with (TMP/"block_states.npz").open("xb") as f:
        np.savez_compressed(f,truth_db=np.stack(truths),estimate_db=np.stack(estimates))
    s.save(OUT/"blocks_manifest.json",dict(rows_order="frames.csv",shape=[len(frames),32],
        units="dB",file=str(TMP/"block_states.npz"),sha256=s.digest(TMP/"block_states.npz")))


def main():
    model=setup()
    train=s.load_split_u8("train20k",max_train_shards=10)
    pixels=[hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for x in train.images_u8]
    assert len(pixels)==1000
    s.save(OUT/"train1000.json",dict(ids=train.source_ids,pixels=pixels))
    val,vid=s.source("val256",OUT)
    vhash=json.loads((OUT/"val256.json").read_text())["pixels"]
    assert set(pixels).isdisjoint(vhash) and set(train.source_ids).isdisjoint(vid)
    tx=encode(model,train.images_u8)
    mu=tx.mean(0)
    a,b=tx[:500].mean(0),tx[500:].mean(0)
    cross=float((a*b.conj()).real.mean())
    s.save(OUT/"implicit_mean.json",dict(cross_split_stable_energy_fraction=cross,
        empirical_mean_energy_fraction=float(mu.abs().square().mean()),mean_tx_energy=float(tx.abs().square().mean()),
        sources=1000,template="fixed across all later sources/frames, includes all payload coordinates"))
    print("encoded training split",cross,flush=True)
    heads,reg,weights=training(model,train.images_u8,tx,mu)
    frozen=select(model,heads,reg,val[:64],encode(model,val[:64]),mu,weights)
    images,ids=s.source("common500",OUT)
    hashes=json.loads((OUT/"common500.json").read_text())["pixels"]
    assert set(hashes).isdisjoint(pixels) and set(ids).isdisjoint(train.source_ids)
    testing(model,heads,reg,images,ids,mu,frozen["pilot4"]["pilot_power"])
    s.finish(OUT,training_sources=1000,val_selection_sources=64,
        channel_events=2000,reconstruction_outputs=14000,split_native_pixels_disjoint=True,
        test_sources=500,draws=2,snr_db=[4,10],display_examples=42)


if __name__=="__main__":
    main()
