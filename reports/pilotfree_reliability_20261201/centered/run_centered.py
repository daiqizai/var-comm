"""Paid-power mean-removal probe on the identical frozen image transceiver."""
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_probe as main
from receiver import Equalizer, channel_draw, db, features, observe

s = main.s
ORIGINAL = main.OUT
ORIGINAL_TMP = main.TMP
OUT = HERE / "result"
TMP = ORIGINAL_TMP / "centered"
ARMS = ("center_blind", "center_oracle")


def read(path):
    return json.loads(path.read_text())


def center(raw, mean):
    residual = raw - mean
    rms = residual.abs().square().mean((1, 2), keepdim=True).sqrt()
    assert rms.min() > 1e-6
    new = residual / rms
    assert (new.abs().square().mean((1, 2)) - 1).abs().max() < 2e-5
    return new, rms


def prepare(wave, h, noise, n0, template):
    y = observe(wave, h, noise, n0)
    return features(y, template), db(h.abs().square() / n0.reshape(-1, 1))


def reconstruct(name, heads, received, oracle, template, decoder_mean, population_rms):
    state = torch.zeros_like(received[2]) if name == "center_blind" else oracle
    estimate = heads[name](received, state, template)
    return decoder_mean + population_rms * estimate


def checkpoint(tag, heads):
    path = TMP / (tag + ".pt")
    with path.open("xb") as output:
        torch.save(heads.state_dict(), output)
    return s.digest(path)


def train(model, images, original, transmitted, rx_args):
    base = Equalizer().cuda()
    heads = nn.ModuleDict({name: copy.deepcopy(base) for name in ARMS})
    opt = torch.optim.Adam(heads.parameters(), lr=.0015)
    rng = torch.Generator().manual_seed(261202)
    records, hashes = [], {}
    for step in range(288):
        pixel = step >= 240
        if step == 240:
            hashes["latent"] = checkpoint("latent", heads)
            for group in opt.param_groups:
                group["lr"] = .0004
        batch = 4 if pixel else 24
        ids = torch.randint(len(images), (batch,), generator=rng)
        h, noise = channel_draw(batch, 200000 + step)
        snr = torch.where(torch.rand(batch, generator=rng) > .5, 4., 10.).cuda()
        n0 = torch.pow(10., -snr/10).reshape(-1,1,1)
        received, truth = prepare(transmitted[ids], h, noise, n0, rx_args[0])
        opt.zero_grad()
        losses = {}
        for arm in ARMS:
            est = reconstruct(arm, heads, received, truth, *rx_args)
            if pixel:
                loss = nn.functional.mse_loss(main.decode(model, est), images[ids].cuda().float()/255)
            else:
                loss = (est-original[ids]).abs().square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            losses[arm] = float(loss.detach())
        nn.utils.clip_grad_norm_(heads.parameters(), 2)
        opt.step()
        if (step+1) % 24 == 0:
            records.append(dict(step=step+1, target="pixel" if pixel else "symbol", **losses))
            print("train", records[-1], flush=True)
    hashes["pixel"] = checkpoint("pixel", heads)
    s.rows(OUT/"training.csv", records)
    return heads, hashes


@torch.inference_mode()
def select(model, heads, hashes, images, transmitted, rx_args):
    rows = []
    for stage in ("latent","pixel"):
        heads.load_state_dict(torch.load(TMP/(stage + ".pt"), weights_only=True))
        for snr in (4,10):
            scores = {arm:[] for arm in ARMS}
            for i in range(0,len(images),8):
                x = images[i:i+8].cuda().float()/255
                h,noise = channel_draw(len(x),500000+1000*snr+i)
                n0 = torch.tensor(10**(-snr/10),device="cuda").reshape(1,1,1)
                received, truth = prepare(transmitted[i:i+8], h, noise, n0, rx_args[0])
                for arm in ARMS:
                    out = reconstruct(arm, heads, received, truth, *rx_args)
                    scores[arm].extend(s.compute_psnr_batch(x, main.decode(model,out)).tolist())
            rows.extend(dict(stage=stage, arm=arm, snr_db=snr, mean_psnr=np.mean(v), n=len(v))
                        for arm,v in scores.items())
    frozen = {}
    for arm in ARMS:
        candidates = {stage: np.mean([row["mean_psnr"] for row in rows if row["arm"]==arm and row["stage"]==stage])
                      for stage in ("latent","pixel")}
        choice = max(candidates, key=candidates.get)
        state = torch.load(TMP/(choice+".pt"), weights_only=True)
        heads[arm].load_state_dict({k[len(arm)+1:]:v for k,v in state.items() if k.startswith(arm+".")})
        frozen[arm] = dict(stage=choice, weights_sha256=hashes[choice])
    s.rows(OUT/"validation.csv",rows)
    s.save(OUT/"freeze.json",frozen)


def split_energy(codes):
    a,b = codes.chunk(2)
    return float((a.mean(0)*b.mean(0).conj()).real.mean()/codes.abs().square().mean())


@torch.inference_mode()
def test(model, heads, images, ids, rx_args):
    metric = s.scorer()
    raw = main.encode(model, images)
    centered, rates = center(raw, rx_args[1])
    s.save(OUT/"heldout_mean_and_power.json", dict(sources=len(ids),
        original_cross_half_fraction=split_energy(raw), centered_cross_half_fraction=split_energy(centered),
        min_tx_power=float(centered.abs().square().mean((1,2)).min()),
        max_tx_power=float(centered.abs().square().mean((1,2)).max()),
        private_residual_rms_mean=float(rates.mean()), private_residual_rms_sd=float(rates.std())))
    with (ORIGINAL/"frames.csv").open() as f:
        old={(r["source_id"],int(r["snr_db"]),int(r["repeat"])):r for r in csv.DictReader(f)}
    assert len(old)==2000
    events,examples=[],[]
    seen=set()
    for snr in (4,10):
        n0=torch.tensor(10**(-snr/10),device="cuda").reshape(1,1,1)
        for repeat in (0,1):
            for i in range(0,len(images),8):
                x=images[i:i+8].cuda().float()/255
                seed=1000000+snr*10000+repeat*1000+i
                h,noise=channel_draw(len(x),seed)
                received,truth=prepare(centered[i:i+8],h,noise,n0,rx_args[0])
                for j in range(len(x)):
                    key=ids[i+j],snr,repeat
                    row=old[key]
                    assert int(row["seed"])==seed and int(row["batch_index"])==j and key not in seen
                    assert abs(float(db((10**(truth[j]/10)).mean()))-float(row["true_mean_snr_db"]))<1e-5
                    assert abs(float(truth[j].std(unbiased=False))-float(row["true_std_snr_db"]))<1e-5
                    seen.add(key)
                for arm in ARMS:
                    out=reconstruct(arm,heads,received,truth,*rx_args)
                    rec=main.decode(model,out)
                    psnr,dists=s.quality(x,rec,metric)
                    for j in range(len(x)):
                        row=dict(source_id=ids[i+j],snr_db=snr,repeat=repeat,arm=arm,
                                 psnr=float(psnr[j]),dists=float(dists[j]))
                        events.append(row)
                        if repeat==0 and i+j<3:
                            examples.append(dict(**row,path=main.png(f"{snr}_{i+j}_{arm}",rec[j])))
            print("finished",snr,repeat,len(events),flush=True)
    assert len(seen)==2000 and len(events)==4000
    s.rows(OUT/"center_events.csv",events)
    s.rows(OUT/"example_manifest.csv",examples)
    s.finish(OUT,new_encoded_sources=1564,training_sources=1000,selection_sources=64,test_sources=500,
             matched_channel_events=len(seen),test_reconstructions=len(events),new_original_receptions=0,
             paired_heldout_pixels_and_ids_verified=True,stored_example_count=len(examples))


def main_run():
    assert read(ORIGINAL_TMP/"job/wait.json")["actual_wait"]==0
    assert read(ORIGINAL/"complete.json")["channel_events"]==2000
    trigger=read(ORIGINAL/"implicit_mean.json")["cross_split_stable_energy_fraction"]
    assert trigger>=.10
    main.OUT, main.TMP = OUT,TMP
    model=main.setup()
    gpu=read(OUT/"identity.json")["gpu"]
    assert gpu["uuid"]==read(ORIGINAL/"identity.json")["gpu"]["uuid"]
    train_set=s.load_split_u8("train20k",max_train_shards=10)
    original_train=read(ORIGINAL/"train1000.json")
    assert original_train["ids"]==train_set.source_ids
    assert original_train["pixels"]==[hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for x in train_set.images_u8]
    val,vid=s.source("val256",OUT)
    assert read(OUT/"val256.json")==read(ORIGINAL/"val256.json")
    original=main.encode(model,train_set.images_u8)
    mu=original.mean(0)
    measured=split_energy(original)
    assert abs(measured-trigger)<1e-5
    centered,private_rms=center(original,mu)
    rx_args=centered.mean(0),mu,private_rms.mean()
    s.save(OUT/"training_template.json",dict(original_mean_cross_energy=measured,
           centered_empirical_energy=float(rx_args[0].abs().square().mean()),
           decoder_population_rms=float(private_rms.mean()),train_source_manifest=s.digest(ORIGINAL/"train1000.json"),
           center_protocol=s.digest(HERE/"protocol.json")))
    heads,hashes=train(model,train_set.images_u8,original,centered,rx_args)
    v,_=center(main.encode(model,val[:64]),mu)
    select(model,heads,hashes,val[:64],v,rx_args)
    images,ids=s.source("common500",OUT)
    assert read(OUT/"common500.json")==read(ORIGINAL/"common500.json")
    test(model,heads,images,ids,rx_args)


if __name__=="__main__":
    main_run()
