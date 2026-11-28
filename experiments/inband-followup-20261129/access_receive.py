"""Deliver active images, penalize misses, and count hallucinated deliveries without a reference."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

WORK = Path(__file__).resolve().parent
BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
PREV = BASE / "code/liulu/analysis/var_comm_inband_image_frontiers_20261128"
RUN = BASE / "liberai-tmp/liulu/liulu-var-comm/inband_followup_20261129_v1"
sys.path.insert(0,str(PREV))
from access import load_external, prior, waveform, reference_stats, build_walsh_16_basis
from activity import predict
from study import CFG, SNAP, digest, scorer, quality, source, save, rows
from dir2_zpac.hygiene import configure_runtime_env, configure_torch_determinism, admit_gpu, seed_everything
from dir4_rn.noma_semsic_blind import sample_multiuser_uplink_channels

METHODS = ("force_one","allow_empty","calibrated_F")
LEVELS = {"spread14":[18,13,8,4],"edge":[-6,-9,-12,-15]}


def initialize():
    out=WORK/"access"
    out.mkdir(exist_ok=False)
    dev=int(os.environ["CUDA_VISIBLE_DEVICES"])
    physical={}
    for c in sorted(os.sched_getaffinity(0)):
        topo=Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        pair=tuple((topo/f).read_text().strip() for f in ("physical_package_id","core_id"))
        physical.setdefault(pair,c)
    choices=list(physical.values())
    cores=[choices[(dev*4+i)%len(choices)] for i in range(4)]
    os.sched_setaffinity(0,cores)
    configure_runtime_env(RUN/"cache_access",num_threads=4)
    gpu=admit_gpu(dev,min_free_mib=20000)
    configure_torch_determinism(4);seed_everything(281128)
    torch.cuda.set_per_process_memory_fraction(.22)
    assert digest(SNAP/"manifest.json")==CFG["snapshot"]
    for filename,sha in json.loads((SNAP/"manifest.json").read_text())["files"].items():
        assert digest(SNAP/filename)==sha
    ledger=json.loads((PREV/"ledger.json").read_text())
    for n in ("activity/mask_decisions.csv","activity/threshold.json","activity/common500.json"):
        assert digest(PREV/n)==ledger["files"][n]["sha256"]
    for name,sha in ledger["workers"]["activity"]["registration"]["sources"].items():
        assert digest(PREV/name)==sha
    save(out/"identity.json",dict(gpu=gpu,cores=cores,snapshot=CFG["snapshot"],torch=torch.__version__,
         cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32,threshold=digest(PREV/"activity/threshold.json"),
         original_decisions=digest(PREV/"activity/mask_decisions.csv"),source_ids=digest(PREV/"activity/common500.json"),
         parent_ledger=digest(PREV/"ledger.json"),protocol=digest(WORK/"access_protocol.json")))
    return out


def bit(mask,u):
    return (mask>>u)&1


def load_history():
    with (PREV/"activity/mask_decisions.csv").open() as f:
        hist={(r["condition"],int(r["draw"]),int(r["group"]),int(r["mask"])):tuple(int(r[k]) for k in METHODS)
              for r in csv.DictReader(f)}
    assert len(hist)==8000
    return hist


def registration(hist):
    examples={}
    seed=1001
    used=set()
    def add(case,condition,group):
        power=np.roll(LEVELS[condition],(group+seed)%4)
        u=int(np.argmin(power))
        key=(condition,seed,group,15,u)
        examples[key]=case
        used.add(key)
    add("nominal_first","spread14",0);add("edge_first","edge",0)
    for tag in ("rescued","still_missed","both_deliver"):
        for g in range(125):
            u=int(np.argmin(np.roll(LEVELS["edge"],(g+seed)%4)))
            key=("edge",seed,g,15,u)
            old,_,new=hist[key[:4]]
            ok={"rescued":bit(new,u) and not bit(old,u),"still_missed":not bit(new,u),
                "both_deliver":bit(new,u) and bit(old,u)}[tag]
            if ok and key not in used:
                add(tag,"edge",g);break
    for k,ds in sorted(hist.items(),key=lambda a:(a[0][1],a[0][2])):
        if k[0]=="edge" and k[3]==0 and ds[2]:
            u=next(i for i in range(4) if bit(ds[2],i))
            examples[(*k,u)]="empty_false_delivery";break
    assert len(examples)==6
    return examples


def png(path,tensor):
    img=(tensor.clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).contiguous().cpu().numpy()
    Image.fromarray(img).save(path)


@torch.inference_mode()
def main():
    start=time.time();out=initialize()
    hist=load_history();selected=registration(hist)
    exdir=out/"examples";exdir.mkdir()
    save(out/"example_selection.json",[dict(condition=k[0],draw=k[1],group=k[2],mask=k[3],user=k[4],case=v)
                                      for k,v in selected.items()])
    images,ids=source("common500",out)
    assert (out/"common500.json").read_bytes()==(PREV/"activity/common500.json").read_bytes()
    model=load_external();dists=scorer()
    threshold=json.loads((PREV/"activity/threshold.json").read_text())["threshold"]
    basis=build_walsh_16_basis(12,384,device="cuda",dtype=torch.float32)
    gray=torch.full((1,3,256,256),.5,device="cuda")
    gray_metrics=[]
    for i in range(0,500,8):
        x=images[i:i+8].cuda().float()/255.
        gp,gd=quality(x,gray.expand_as(x),dists)
        gray_metrics.extend(zip(gp.tolist(),gd.tolist()))
    events=[];frames=[];orphan=[];examples=[];qualification=[]
    draw_hash=hashlib.sha256()
    checks=0
    for seed in (1001,2002):
        modem=prior.modem_for(seed)
        assert abs(modem.cfar_mult-2.8)<1e-6
        for st in range(0,125,4):
            end=min(125,st+4);n=end-st
            x=images[4*st:4*end].cuda().float().reshape(n,4,3,256,256)/255.
            tx=model.transmit(x,modem)
            for condition,levels in LEVELS.items():
                for mask in range(16):
                    g=torch.Generator().manual_seed(97*seed+157*st+19009*mask)
                    hr,hi=sample_multiuser_uplink_channels(n,4,2,32,.85,generator=g)
                    eps=torch.randn(n,2,32,384,2,generator=g)
                    powers=torch.stack([torch.roll(torch.tensor(levels,dtype=torch.float32),(idx+seed)%4)
                                        for idx in range(st,end)])
                    actual=torch.tensor([bit(mask,u) for u in range(4)],device="cuda").bool()
                    y=waveform(tx,(hr,hi,eps,powers),slice(0,n),actual.expand(n,4).float())
                    score=reference_stats(y,basis);detections=predict(score,threshold)
                    packed=(detections.long()*torch.tensor([1,2,4,8],device="cuda")).sum(-1).T.tolist()
                    assert all(tuple(row)==hist[condition,seed,st+j,mask] for j,row in enumerate(packed))
                    if condition=="spread14":
                        for arr in (hr,hi,eps):draw_hash.update(arr.contiguous().numpy().tobytes())
                    # The frozen matched filter is separable by user. Compute its four candidates once.
                    # Neither channel nor nominal SNR nor the actual mask is supplied to that call.
                    modem.cfar_mult=-1.
                    candidates=model.receive(y,modem).clamp(0,1)
                    assert torch.isfinite(candidates).all()
                    if st==0 and seed==1001:
                        # Test the exact reuse identity against the native masked demixer, including
                        # signals whose old gate zeros their channel estimate but the new gate admits.
                        for name,thr,gate in (("force_one",2.8,detections[0]),("calibrated_F",threshold,detections[2])):
                            modem.cfar_mult=thr
                            direct=model.receive(y,modem).clamp(0,1)
                            count=int(gate.sum())
                            err=(direct[gate]-candidates[gate]).abs().max().item() if count else 0.
                            assert err<2e-5,(condition,mask,name,err)
                            qualification.append(dict(condition=condition,mask=mask,rule=name,images=count,max_abs=err))
                            checks+=n
                        modem.cfar_mult=-1.
                    pairs=[]
                    if mask:
                        active_x=x[:,actual].reshape(-1,3,256,256)
                        active_y=candidates[:,actual].reshape_as(active_x)
                        for j in range(0,len(active_x),8):
                            pp,dd=quality(active_x[j:j+8],active_y[j:j+8],dists)
                            pairs.extend(zip(pp.tolist(),dd.tolist()))
                    i=0
                    for j in range(n):
                        group=st+j;flags=packed[j]
                        row=dict(condition=condition,draw=seed,group=group,mask=mask)
                        frames.append(dict(**row,**dict(zip(METHODS,flags))))
                        pu=powers[j].tolist()
                        weak=min([u for u in range(4) if bit(mask,u)],key=pu.__getitem__) if mask else None
                        for u in range(4):
                            admitted=[bit(v,u) for v in flags]
                            key=(condition,seed,group,mask,u)
                            img=candidates[j,u]
                            k=4*group+u
                            if bit(mask,u):
                                pp,dd=pairs[i];i+=1;gp,gd=gray_metrics[k]
                                events.append(dict(**row,user=u,source_id=ids[k],assigned_db=pu[u],
                                    weakest_active=int(u==weak),registered_weakest=int(u==int(np.argmin(pu))),
                                    **dict(zip(METHODS,admitted)),rx_psnr=pp,rx_dists=dd,gray_psnr=gp,gray_dists=gd))
                            elif any(admitted):
                                orphan.append(dict(**row,user=u,**dict(zip(METHODS,admitted)),
                                                   rgb_mean=img.mean().item(),rgb_std=img.std().item()))
                            if key in selected:
                                tag=selected[key];path=exdir/tag;path.mkdir()
                                if bit(mask,u):
                                    png(path/"source.png",x[j,u]);png(path/"oracle_activity.png",img)
                                    for name,flag in zip(METHODS,admitted):
                                        png(path/(name+".png"),img if flag else gray[0])
                                        examples.append(dict(case=tag,**row,user=u,source_id=ids[k],assigned_db=pu[u],
                                            arm=name,status="delivered" if flag else "missed",psnr=pp if flag else gp,
                                            dists=dd if flag else gd,path="examples/"+tag+"/"+name+".png"))
                                    examples.append(dict(case=tag,**row,user=u,source_id=ids[k],assigned_db=pu[u],
                                        arm="oracle_activity",status="true-mask control",psnr=pp,dists=dd,path="examples/"+tag+"/oracle_activity.png"))
                                else:
                                    png(path/"false_delivery.png",img)
                                    examples.append(dict(case=tag,**row,user=u,source_id="",assigned_db="",arm="calibrated_F",
                                        status="false delivery; no source",psnr="",dists="",path="examples/"+tag+"/false_delivery.png"))
                    assert i==len(pairs)
            print(seed,st,flush=True)
    assert len(frames)==8000 and len(events)==16000 and len(examples)==21
    rows(out/"active_events.csv",events);rows(out/"frame_decisions.csv",frames)
    rows(out/"false_outputs.csv",orphan);rows(out/"examples_manifest.csv",examples)
    rows(out/"qualification.csv",qualification)
    save(out/"complete.json",dict(frames=len(frames),active_user_events=len(events),false_output_union=len(orphan),
         source_image_transmits=1000,common_sources=len(ids),all_slot_candidate_decodes=4*len(frames),
         additional_qualification_candidate_decodes=4*checks,gray_metric_pairs=500,active_metric_pairs=len(events),
         distinct_empty_draw_groups=250,verified_previous_mask_decisions=3*len(frames),channel_noise_tensor_stream_sha256=draw_hash.hexdigest(),
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,wall_seconds=time.time()-start,new_train_steps=0))


if __name__=="__main__":
    main()
