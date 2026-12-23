"""Step 2. Launch once per physical GPU (1 and 3) with --gpu-worker ID.
Run --stage eval after training, then --stage report once on CPU.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
CACHE = ROOT/"cache"/"v31"
SEEDS_TRAIN = [20261234, 20261235, 20261236]
SEEDS_HEAD = [20261241, 20261242, 20261243]
W, Z, H, R, G = ("v31_"+x for x in ("chuco4ring_wlda", "1ringzc_wlda",
                                      "chuco4ring_huaicl", "rawzc_huaicl", "rawgauss_huaicl"))
CTX, BLIND, GH, HH = W+"_dirref_ctx", W+"_dirref_noctx", G+"_dirref", H+"_dirref"
BASE = {CTX: W, BLIND: W, GH: G, HH: H}
ARMS = (W, Z, H, R, G, CTX, BLIND, GH, HH)


def admission(gpu):
    # Query the one permitted physical device before even importing torch.
    if gpu not in (1, 3):
        raise ValueError(gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    uuid, util, mem = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    record = dict(gpu=gpu, uuid=uuid, util=int(util), memory_MiB=int(mem))
    print(record, flush=True)
    if int(util) != 0 or (gpu == 3 and int(mem) >= 25000):
        raise RuntimeError("GPU not idle")
    import torch
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uuid[4:]:
        raise RuntimeError("Unexpected physical GPU mapping")
    return record


def seed(arm, i):
    return (SEEDS_HEAD if arm in BASE else SEEDS_TRAIN)[i]


def checkpoint(arm, i):
    return ROOT/"checkpoints"/f"{arm}_s{seed(arm,i)}.pt"


def provenance():
    import wlda_bussgang_v3 as v
    return {p.name: v.sha(p) for p in map(Path, [__file__, v.__file__, v.fc.__file__, v.om.__file__])}


def restore(m, arm, i, cal):
    import wlda_bussgang_v3 as v
    meta = v.om.load_verified_ckpt(m, checkpoint(arm, i), v.DEVICE, expected_head_only=arm in BASE)
    expected = dict(name=arm, seed=seed(arm, i), steps=1600 if arm in BASE else 2200,
                    calibration=cal, sources=provenance(), train_size=15500, batch_size=16)
    if arm in BASE:
        expected.update(base_sha256=v.sha(checkpoint(BASE[arm], i)), fm_loss=0, flow_steps=1,
                        context=arm == CTX, lora_rank=24)
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError((arm, i, key, meta[key], value))
    return meta


def build(arm, i, cal):
    import wlda_bussgang_v3 as v
    base, head = BASE.get(arm, arm), arm in BASE
    if arm not in ARMS:
        raise ValueError(arm)
    kind = "subband_lmmse" if base in (W, Z) else "hua_icl_gauss" if base == G else "hua_icl_zc"
    m = v.om.build_seeded_codec(seed(arm, i), kind, use_flow=head, device=v.DEVICE,
                                flow_guidance="full" if arm == CTX else "direct_refiner",
                                fixed_zc_probes=base in (Z, R))
    m.variant, m.unscrambled, m.gaussian = base, base in (R, G), base == G
    if base in (W, Z):
        m.oma = v.FastWLDABussgangFrontendV3(cal["tau_low"], cal["tau_high"]).to(v.DEVICE)
    if head:
        restore(m, base, i, cal)
        m.freeze_base_for_flow_stage()
    return m


def jobs(shard):
    # Colocate every base with its heads. 25,000 vs 27,200 updates.
    owners = {W: (0, 1, 0), H: (1, 0, 1), G: (0, 1, 1), R: (1, 0, 0), Z: (0, 1, 1)}
    return [(a, i) for a in ARMS for i, owner in enumerate(owners[BASE.get(a, a)]) if owner == shard]


def train(shard):
    import wlda_bussgang_v3 as v
    train_data, val = v.fc.load_imagenet_train_val()
    if (len(train_data), len(val)) != (15500, 500):
        raise ValueError((len(train_data), len(val)))
    cal = v.calibrate(val)
    print(cal, flush=True)
    lp = None
    for arm, i in jobs(shard):
        path = checkpoint(arm, i)
        head = arm in BASE
        m = build(arm, i, cal)
        if not path.exists():
            if head and lp is None:
                lp = v.fc.build_offline_lpips_loss(v.DEVICE)
            v.fit(m, arm, path, seed(arm, i), 1600 if head else 2200, train_data,
                  cal, lp, v.DEVICE, head, checkpoint(BASE.get(arm, arm), i),
                  dict(sources=provenance(), lora_rank=24 if head else 0))
        restore(m, arm, i, cal)
        print("VERIFIED", path.name, v.sha(path), flush=True)
        del m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-worker", type=int, choices=(1, 3))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--stage", choices=("train", "eval", "latency", "digital", "report"), default="train")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import step2_report
        return step2_report.main()
    if args.gpu_worker is None:
        parser.error("--gpu-worker 1 or 3 required")
    shard = args.shard if args.shard is not None else int(args.gpu_worker == 3)
    with (CACHE/f"gpu{args.gpu_worker}.lock").open("a") as lock, (CACHE/f"{args.stage}{shard}.lock").open("a") as work:
        for f in (lock, work):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = admission(args.gpu_worker)
        if args.stage == "train":
            train(shard)
        else:
            import step2_eval
            step2_eval.main(args.stage, shard, record)


if __name__ == "__main__":
    main()
