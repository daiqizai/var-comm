"""Compare frozen native SemSIC and external PNOMA on matched random access events."""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
ANALYSIS = BASE / "code/liulu/analysis"
FRONT = ANALYSIS / "var_comm_inband_image_frontiers_20261128"
PREVIOUS = ANALYSIS / "var_comm_inband_followup_20261129"
ROUTING = ANALYSIS / "var_comm_replica_routing_20261127"
TMP = BASE / "liberai-tmp/liulu/liulu-var-comm"
OUT = HERE / "physical"
PROTO = json.loads((HERE / "physical_protocol.json").read_text())
os.environ["STUDY_SCRATCH"] = str(TMP / "replica_routing_20261127_v1")
os.environ["STUDY_PARENT"] = str(ANALYSIS / "var_comm_overloaded_semsic_20261124")
sys.path.insert(0, str(FRONT))
from study import BACKBONE, CFG, SNAP, digest, quality, rows, save, scorer, source
from access import build_walsh_16_basis, load_external, prior, reference_stats, waveform
from separation import configure_filter, geometry
sys.path.insert(0, str(ROUTING))
import runtime as rt
from receiver import demix, decode_all
from dir2_zpac.hygiene import configure_runtime_env, configure_torch_determinism, admit_gpu, seed_everything
from dir4_rn.noma_semsic_blind import sample_multiuser_uplink_channels

PIN = {
    PREVIOUS/"access/active_events.csv": "55f98e9891f39fa2eb371a655eaac04f28641b65ca5f937a3ecdea13896b3dc9",
    PREVIOUS/"access/frame_decisions.csv": "c881fae5b7d83c51b4321a229ea48e74fddfaa160c0a64673a8ec0999b01ab43",
    PREVIOUS/"access/qualification.csv": "41262a8c22b234c653c8b2e51464e2489f64619d2ffddd6e2011cfbde6f4a8cc",
    FRONT/"activity/threshold.json": "790eb63a6534deab772ff7735a56d196c0a24a896c28089d6b4fe63b4ffe6568",
    FRONT/"separation.py": "4998527726808571b61a5c14e793965c6d8d6bf8474263a26ca84c2348dbade6",
    FRONT/"separation/freeze.json": "ae545841551d91266c3d801d323156182e36437238e66e185e4b2cce6979cebc",
    ROUTING/"runtime.py": "bf6146c65e7b5e84da37c864ed7ebed221d573df631fa280ce4178395f6dd624",
    ROUTING/"receiver.py": "a8a75d801899e9ed375f987986767a311abe1706331d3174e5cd14a8e841359e",
    ROUTING/"development/frozen.json": "7da6d5e13a817054f037e20795e3289f015e878494e3e60e159ce05c1539f43b",
}
ARMS = ("semsic_native", "pnoma_matched", "pnoma_overlap")


def setup():
    OUT.mkdir(exist_ok=False)
    for path, sha in PIN.items():
        assert digest(path) == sha, path
    assert digest(SNAP/"manifest.json") == CFG["snapshot"]
    assert digest(BACKBONE) == CFG["swin"]
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topo/f).read_text() for f in ("physical_package_id","core_id"))
        cores.setdefault(key,cpu)
    device = int(os.environ["CUDA_VISIBLE_DEVICES"])
    physical = list(cores.values())
    os.sched_setaffinity(0,[physical[(device*4+j)%len(physical)] for j in range(4)])
    configure_runtime_env(TMP/"weak_matched_20261130_v1/cache", num_threads=4)
    gpu = admit_gpu(device,min_free_mib=20000)
    configure_torch_determinism(4)
    seed_everything(281128)
    torch.cuda.set_per_process_memory_fraction(.30)
    gate = json.loads((FRONT/"activity/threshold.json").read_text())
    assert gate["public_false_alarm_family_target"] == .01
    spec = tuple(json.loads((ROUTING/"development/frozen.json").read_text())["policies"]["best_fixed"])
    assert spec == ("late","power")
    assert json.loads((FRONT/"separation/freeze.json").read_text())["selected"] == ["learned","overlap_mmse"]
    save(OUT/"identity.json",dict(dependencies={str(k):v for k,v in PIN.items()},threshold=gate,
         gpu=gpu,device_cpus=sorted(os.sched_getaffinity(0)),torch=torch.__version__,cuda=torch.version.cuda,
         tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
         protocol=digest(HERE/"physical_protocol.json"),analysis_protocol=digest(HERE/"protocol.json"),
         swin=digest(BACKBONE),native_weights=rt.PARENT_STATS["checkpoint_sha256"],
         frozen_pnoma=json.loads((prior.HERE/"train/freeze.json").read_text())["weight_sha256"]))
    return gate["threshold"],spec


def history(name, columns):
    with (PREVIOUS/"access"/name).open(newline="") as f:
        result = {}
        for row in csv.DictReader(f):
            if int(row["mask"]) not in (0,15):
                continue
            key = (row["condition"], *(int(row[k]) for k in columns))
            assert key not in result
            result[key] = row
    return result


def render_y(y, gate, decode):
    # Skip all-negative frames before the legacy strongest-slot guard can run.
    images = torch.full((len(y),4,3,256,256),.5,device=y.device)
    live = gate.any(dim=1)
    if live.any():
        pred = decode(y[live],gate[live])
        assert torch.isfinite(pred).all()
        images[live] = torch.where(gate[live,:,None,None,None],pred,0.5)
    return images


def dump_png(path,t):
    path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists()
    array = (t.clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).contiguous().cpu().numpy()
    Image.fromarray(array).save(path)


def draw_bank(seed,st,n,mask):
    gen = torch.Generator().manual_seed(97*seed+157*st+19009*mask)
    hr,hi = sample_multiuser_uplink_channels(n,4,2,32,.85,generator=gen)
    eps = torch.randn(n,2,32,384,2,generator=gen)
    return hr,hi,eps


@torch.inference_mode()
def main():
    start=time.time()
    threshold,spec=setup()
    prev_scores=history("active_events.csv",("draw","group","mask","user"))
    prev_gates=history("frame_decisions.csv",("draw","group","mask"))
    assert len(prev_scores)==2000 and len(prev_gates)==1000
    images,ids=source("common500",OUT)
    assert (OUT/"common500.json").read_bytes()==(PREVIOUS/"access/common500.json").read_bytes()
    external=load_external()
    bb=rt.load_swinjscc_backbone(BACKBONE,model_mode="SwinJSCC_w/_SA",c_bottleneck=96,device="cuda:0").eval()
    basis=build_walsh_16_basis(12,384,device="cuda",dtype=torch.float32)
    dists=scorer()
    overlap=geometry(torch.view_as_complex(external.projections.tx),torch.view_as_complex(external.projections.rx),"learned")[2]
    saved=[]; frames=[]; events=[]; hashbank=hashlib.sha256()
    max_error=0.; max_replay=0.; empty_diff=0.
    for seed in PROTO["test_draws"]:
        native=rt.weight(bb,seed).eval()
        modem=prior.modem_for(seed)
        original=modem._demix_single_stage
        modem.cfar_mult=native.modem.cfar_mult=threshold
        def native_decoder(y,admitted):
            ch,flag,_=demix(native,y,spec,False)
            assert torch.equal(flag.bool(),admitted)
            return decode_all(native,ch)
        for st in range(0,125,4):
            n=min(4,125-st)
            x=images[4*st:4*(st+n)].cuda().float().reshape(n,4,3,256,256)/255.
            stem=native.extract_encoder_stem(x.flatten(0,1))
            ntx=torch.stack([native.encode_single_user_stem(stem[u::4],u)[0] for u in range(4)],dim=1)
            ptx=external.transmit(x,modem)
            energy={k:float((tx.square().sum(-1).mean((2,3))-1).abs().max()) for k,tx in (("native",ntx),("pnoma",ptx))}
            assert max(energy.values())<3e-5 and ntx.shape==ptx.shape==(n,4,32,384,2)
            max_error=max(max_error,*energy.values())
            for mask in PROTO["physical_masks"]:
                hr,hi,noise=draw_bank(seed,st,n,mask)
                for tensor in (hr,hi,noise):
                    hashbank.update(tensor.contiguous().numpy().tobytes())
                enabled=torch.full((n,4),float(mask==15),device="cuda")
                for cond,levels in PROTO["power_db"].items():
                    powers=torch.stack([torch.roll(torch.tensor(levels,dtype=torch.float32),(g+seed)%4) for g in range(st,st+n)])
                    bank=(hr,hi,noise,powers)
                    ny=waveform(ntx,bank,slice(0,n),enabled)
                    py=waveform(ptx,bank,slice(0,n),enabled)
                    if mask==0:
                        empty_diff=max(empty_diff,float((ny-py).abs().max()))
                        assert torch.equal(ny,py)
                    ns=reference_stats(ny,basis)
                    ps=reference_stats(py,basis)
                    ng=ns>threshold; pg=ps>threshold
                    gates=dict(semsic_native=ng,pnoma_matched=pg,pnoma_overlap=pg)
                    for arm in ARMS:
                        packed=(gates[arm].long()*torch.tensor([1,2,4,8],device="cuda")).sum(1).tolist()
                        for j,pm in enumerate(packed):
                            hist=int(prev_gates[cond,seed,st+j,mask]["calibrated_F"])
                            if arm != "semsic_native" or mask==0:
                                assert pm==hist,(arm,cond,seed,st+j,mask,pm,hist)
                            frames.append(dict(condition=cond,draw=seed,group=st+j,mask=mask,arm=arm,
                                               detected_mask=pm,max_energy_error=energy["native" if arm=="semsic_native" else "pnoma"]))
                    if not mask:
                        continue
                    pix={"semsic_native":render_y(ny,ng,native_decoder)}
                    configure_filter(modem,original,"overlap_mmse",overlap)
                    pix["pnoma_overlap"]=render_y(py,pg,lambda obs,flags:external.receive(obs,modem).clamp(0,1))
                    sample=cond=="edge" and st==0
                    if sample:
                        configure_filter(modem,original,"matched",overlap)
                        pix["pnoma_matched"]=render_y(py[:1],pg[:1],lambda obs,flags:external.receive(obs,modem).clamp(0,1))
                    metrics={}
                    for arm,data in pix.items():
                        length=len(data)
                        p,d=quality(x[:length].flatten(0,1),data.flatten(0,1),dists)
                        metrics[arm]=(p.reshape(length,4),d.reshape(length,4))
                    for j in range(n):
                        weak=int(powers[j].argmin())
                        for u in range(4):
                            group=st+j
                            hist=prev_scores[cond,seed,group,15,u]
                            sid=ids[4*group+u]
                            gp,gd=float(hist["gray_psnr"]),float(hist["gray_dists"])
                            assert sid==hist["source_id"] and float(hist["assigned_db"])==float(powers[j,u])
                            if sample and j==0 and u==weak:
                                dump_png(OUT/f"examples/{seed}/source.png",x[j,u])
                            for arm in ARMS:
                                hit=bool(gates[arm][j,u])
                                if arm=="pnoma_matched":
                                    assert hit==bool(int(hist["calibrated_F"]))
                                    pp,dd=(float(hist["rx_psnr"]),float(hist["rx_dists"])) if hit else (gp,gd)
                                    if sample and j==0:
                                        rp,rd=metrics[arm]
                                        max_replay=max(max_replay,abs(float(rp[j,u])-pp),abs(float(rd[j,u])-dd))
                                        assert abs(float(rp[j,u])-pp)<.015 and abs(float(rd[j,u])-dd)<.001
                                else:
                                    p,d=metrics[arm]
                                    pp,dd=float(p[j,u]),float(d[j,u])
                                    if not hit:
                                        assert abs(pp-gp)<.012 and abs(dd-gd)<.001
                                        pp,dd=gp,gd
                                row=dict(condition=cond,draw=seed,group=group,mask=15,user=u,source_id=sid,
                                         assigned_db=float(powers[j,u]),weakest=int(u==weak),arm=arm,
                                         delivered=int(hit),psnr=pp,dists=dd,gray_psnr=gp,gray_dists=gd)
                                events.append(row)
                                if sample and j==0 and u==weak:
                                    rel=f"examples/{seed}/{arm}.png"
                                    dump_png(OUT/rel,pix[arm][j,u])
                                    saved.append(dict(**row,path=rel,source=f"examples/{seed}/source.png"))
            if st%32==0:
                print(seed,st,round(time.time()-start,1),flush=True)
    assert len(frames)==3000 and len(events)==6000 and len(saved)==6
    rows(OUT/"events.csv",events);rows(OUT/"frames.csv",frames);rows(OUT/"examples_manifest.csv",saved)
    save(OUT/"complete.json",dict(events=len(events),frames=len(frames),effective_separate_empty_frames=250,
         note="Same no-sender noise included in both power rows; count once.",pnoma_previous_metrics=2000,
         max_energy_error=max_error,max_anchor_metric_error=max_replay,empty_rx_max_difference=empty_diff,
         max_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20,wall_seconds=time.time()-start,
         sample_banks_sha256=hashbank.hexdigest(),train_steps=0))


if __name__=="__main__":
    main()
