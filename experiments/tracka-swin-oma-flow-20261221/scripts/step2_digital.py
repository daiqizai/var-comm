"""CPU NR transport simulation. Store exact per-image selections for later GPU scoring."""
import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_step2_multiseed_suite as suite
import step2_channels as ch
from step2_channels import s1, v

TAGS = {ch.KODAK: "kodak24", ch.EXT: "imagenet_ext200_v3_clean", ch.COCO: "coco256_val200"}
CPU = torch.device("cpu")


def identity():
    return {**suite.provenance(), **{p.name: v.sha(p) for p in map(Path, [
        __file__, ch.__file__, s1.__file__, s1.old.__file__, v.fc.NR_DECODE_CPP_SRC,
        suite.ROOT/"configs/nr5g_mcs_thresholds.json"]) }}


def path(ds, cond, k, r):
    return suite.CACHE/f"nr_{ds}_{cond}_{k}_{r}.npz"


def run(ds, shard, engine):
    if ds == ch.KODAK:
        raw = v.fc.load_kodak24_fullres()[1]
    elif ds == ch.EXT:
        raw = v.fc.load_imagenet_ext200()[0]
    else:
        raw = v.fc.load_coco256_val200()[0]
    dataset = SimpleNamespace(kodak=ds == ch.KODAK, raw=raw)
    prior = None
    for j, (cond, k, r) in enumerate(ch.grid(ds)):
        if j % 2 != shard:
            continue
        dst = path(ds, cond, k, r)
        if dst.exists():
            with np.load(dst) as d:
                assert str(d["source"]) == str(identity())
            continue
        if prior != (k, r):
            packets, codes = s1.prepare_digital(dataset, engine, k, r, TAGS[ds])
            prior = k, r
        draws = []
        for seed in ch.DRAWS[ds]:
            g = torch.Generator(device=CPU).manual_seed(seed)
            images = []
            for i, target in enumerate(raw):
                methods = []
                law = ch.spec(cond)[0]
                stale = ch.nominal(cond) if law == "multipath_mismatch" else None
                for rec, info in s1.digital_image(engine, codes, packets[i], target, cond, g, k=k, r=r,
                                                  device=CPU, link=ch.channel, law=law, stale_db=stale):
                    psnr = v.fc.batch_psnr(rec, torch.from_numpy(target).unsqueeze(0).float()/255)
                    methods.append([info["mcs"], info["outage_pct"], float(psnr),
                                    info.get("tb_bler", -1), info.get("candidates_tested", -1)])
                images.append(methods)
            draws.append(images)
        a = np.array(draws)
        assert a.shape == (len(ch.DRAWS[ds]), len(raw), 3, 5) and np.isfinite(a).all()
        with dst.with_suffix(".tmp").open("wb") as f:
            np.savez(f, source=str(identity()), data=a)
        dst.with_suffix(".tmp").replace(dst)
        print(dst.name, a[..., 2].mean((0, 1)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    idx = parser.parse_args().shard
    torch.set_num_threads(1)
    suite.CACHE.mkdir(exist_ok=True, parents=True)
    with (suite.CACHE/f"nr{idx}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        engine = v.fc.Authentic5GNRLDPCEngine()
        for ds in ch.DRAWS:
            run(ds, idx, engine)
