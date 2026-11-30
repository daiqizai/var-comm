"""Replay selected frozen weak-user images under the two registered power settings."""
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

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "var_comm_weak_matched_20261130"
CFG = json.loads((HERE / "gallery_protocol.json").read_text())
assert hashlib.sha256((OLD / "physical.py").read_bytes()).hexdigest() == CFG["original_physical_sha256"]
sys.path.insert(0, str(OLD))
import physical as p

OUT = HERE / "restore_all"
ARMS = CFG["arms"]


def load_index(name, keys):
    with (OLD / "physical" / name).open(newline="") as f:
        records = list(csv.DictReader(f))
    index = {tuple(row[k] for k in keys): row for row in records if row["mask"] == "15"}
    assert len(index) == sum(row["mask"] == "15" for row in records)
    return index


def prepare():
    OUT.mkdir(exist_ok=False)
    for path, checksum in CFG["original"].items():
        assert p.digest(OLD / path) == checksum, path
    for path, checksum in p.PIN.items():
        assert p.digest(path) == checksum, path
    identity = json.loads((OLD / "physical/identity.json").read_text())
    assert p.digest(p.SNAP / "manifest.json") == p.CFG["snapshot"]
    assert p.digest(p.BACKBONE) == identity["swin"] == p.CFG["swin"]
    assert p.digest(OLD / "physical_protocol.json") == identity["protocol"]
    assert p.rt.PARENT_STATS["checkpoint_sha256"] == identity["native_weights"]
    assert json.loads((p.prior.HERE / "train/freeze.json").read_text())["weight_sha256"] == identity["frozen_pnoma"]
    device = int(os.environ["CUDA_VISIBLE_DEVICES"])
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((path / n).read_text() for n in ("physical_package_id", "core_id"))
        cores.setdefault(key, cpu)
    physical = list(cores.values())
    os.sched_setaffinity(0, [physical[(device * 4 + j) % len(physical)] for j in range(4)])
    p.configure_runtime_env(p.TMP / "weak_gallery_20261130_v1/cache", num_threads=4)
    gpu = p.admit_gpu(device, min_free_mib=20000)
    p.configure_torch_determinism(4)
    p.seed_everything(281128)
    torch.cuda.set_per_process_memory_fraction(.30)
    assert torch.__version__ == identity["torch"] and torch.version.cuda == identity["cuda"]
    assert torch.backends.cuda.matmul.allow_tf32 == identity["tf32_matmul"]
    assert torch.backends.cudnn.allow_tf32 == identity["tf32_cudnn"]
    spec = tuple(json.loads((p.ROUTING / "development/frozen.json").read_text())["policies"]["best_fixed"])
    assert spec == ("late", "power")
    p.save(OUT / "identity.json", dict(original=identity, gpu=gpu, cpus=sorted(os.sched_getaffinity(0)),
           protocol_sha256=p.digest(HERE / "gallery_protocol.json"), script_sha256=p.digest(HERE / "restore_gallery.py")))
    return identity["threshold"]["threshold"], spec


def display(path, tensor, archived=None):
    array = tensor.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    assert array.shape == (256, 256, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    reuse = False
    if archived:
        with Image.open(archived) as im:
            reuse = np.array_equal(np.asarray(im.convert("RGB")), array)
    if not path.exists():
        if reuse:
            with path.open("xb") as f:
                f.write(archived.read_bytes())
        else:
            Image.fromarray(array).save(path)
    with Image.open(path) as im:
        assert np.array_equal(np.asarray(im.convert("RGB")), array)
    return p.digest(path), reuse


@torch.inference_mode()
def main():
    start = time.time()
    threshold, spec = prepare()
    events = load_index("events.csv", ("condition", "draw", "group", "arm", "user"))
    frames = load_index("frames.csv", ("condition", "draw", "group", "arm"))
    images, ids = p.source("common500", OUT)
    assert p.digest(OUT / "common500.json") == CFG["original"]["physical/common500.json"]
    pixels = json.loads((OUT / "common500.json").read_text())["pixels"]
    external = p.load_external()
    backbone = p.rt.load_swinjscc_backbone(p.BACKBONE, model_mode="SwinJSCC_w/_SA", c_bottleneck=96, device="cuda:0").eval()
    basis = p.build_walsh_16_basis(12, 384, device="cuda", dtype=torch.float32)
    dists = p.scorer()
    records = []
    display_reuse = set()
    frame_checks = 0
    masks = torch.tensor([1, 2, 4, 8], device="cuda")
    for seed in (1001, 2002):
        native = p.rt.weight(backbone, seed).eval()
        modem = p.prior.modem_for(seed)
        modem.cfar_mult = native.modem.cfar_mult = threshold
        def native_decoder(y, admitted):
            ch, flags, _ = p.demix(native, y, spec, False)
            assert torch.equal(flags.bool(), admitted)
            return p.decode_all(native, ch)

        for st in range(0, 24, 4):
            x = images[4 * st:4 * (st + 4)].cuda().float().reshape(4, 4, 3, 256, 256) / 255.
            stem = native.extract_encoder_stem(x.flatten(0, 1))
            ntx = torch.stack([native.encode_single_user_stem(stem[u::4], u)[0] for u in range(4)], dim=1)
            ptx = external.transmit(x, modem)
            for tx in (ntx, ptx):
                assert tx.shape == (4, 4, 32, 384, 2)
                assert float((tx.square().sum(-1).mean((2, 3)) - 1).abs().max()) < 3e-5
            hr, hi, noise = p.draw_bank(seed, st, 4, 15)
            enabled = torch.ones(4, 4, device="cuda")
            for cond in CFG["conditions"]:
                levels = p.PROTO["power_db"][cond]
                powers = torch.stack([torch.roll(torch.tensor(levels, dtype=torch.float32), (g + seed) % 4) for g in range(st, st + 4)])
                bank = (hr, hi, noise, powers)
                for arm, symbols in zip(ARMS, (ntx, ptx)):
                    y = p.waveform(symbols, bank, slice(0, 4), enabled)
                    gate = p.reference_stats(y, basis) > threshold
                    result = p.render_y(y, gate, native_decoder if arm == "semsic_native" else lambda obs, flags: external.receive(obs, modem).clamp(0, 1))
                    ps, ds = p.quality(x.flatten(0, 1), result.flatten(0, 1), dists)
                    for j in range(4):
                        group = st + j
                        u = int(powers[j].argmin())
                        index = 4 * group + u
                        key = (cond, str(seed), str(group), arm)
                        old = events[key + (str(u),)]
                        hit = int(gate[j, u])
                        assert int((gate[j].long() * masks).sum()) == int(frames[key]["detected_mask"])
                        assert (old["source_id"], int(old["delivered"]), int(old["weakest"])) == (ids[index], hit, 1)
                        assert float(old["assigned_db"]) == float(powers[j, u])
                        assert hit or bool(torch.all(result[j, u] == .5))
                        rp, rd = float(ps[4 * j + u]), float(ds[4 * j + u])
                        dp = abs(rp - float(old["psnr"]))
                        dd = abs(rd - float(old["dists"]))
                        assert dp < CFG["max_abs_rescore_error"]["psnr_db"] and dd < CFG["max_abs_rescore_error"]["dists"], (key, dp, dd)
                        source = f"png/group_{group:03d}/draw_{seed}/source.png"
                        path = f"png/group_{group:03d}/draw_{seed}/{cond}_{arm}.png"
                        archive = OLD / "physical/examples" / str(seed) if group == 0 else None
                        source_hash, reused_source = display(OUT / source, x[j, u], archive / "source.png" if archive else None)
                        arch_path = archive / f"{arm}.png" if archive and cond == "edge" else None
                        recon_hash, reused_receiver = display(OUT / path, result[j, u], arch_path)
                        if reused_source:
                            display_reuse.add(source)
                        if reused_receiver:
                            display_reuse.add(path)
                        records.append(dict(group=group, draw=seed, user=u, source_id=ids[index], condition=cond,
                              assigned_db=float(powers[j, u]), arm=arm, delivered=hit, psnr=old["psnr"], dists=old["dists"],
                              source=source, path=path, restored_psnr=rp, restored_dists=rd, detected_mask=frames[key]["detected_mask"],
                              source_chw_uint8_sha256=pixels[index], source_png_sha256=source_hash, png_sha256=recon_hash,
                              original_display_bytes_reused=int(reused_receiver)))
                        frame_checks += 1
            print("draw", seed, "quartet batch", st, "selected arm images",len(records),flush=True)
    assert len(records) == frame_checks == 192
    assert len({row["source_id"] for row in records}) == 48
    assert all(len({row["source"] for row in records if row["group"] == g}) == 2 for g in range(24))
    assert len(list((OUT / "png").rglob("*.png"))) == 240
    records.sort(key=lambda r:(r["group"], r["draw"], CFG["conditions"].index(r["condition"]), ARMS.index(r["arm"])))
    p.rows(OUT / "manifest.csv", records)
    p.save(OUT / "receipt.json", dict(source_count=48, selected_four_user_frames=96, selected_arm_images=192,
           original_batch_size=4, channel_draw_calls=12, waveform_batches=48, gate_and_render_batches=48,
           dists_batches_of_16=48, training_steps=0, cases_added_to_formal_sample=0, outputs_per_source=4,
           exported_pngs=240, reused_existing_display_bytes=sorted(display_reuse), original_score_checks=frame_checks,
           max_abs_psnr_difference=max(abs(float(v["psnr"])-v["restored_psnr"]) for v in records),
           max_abs_dists_difference=max(abs(float(v["dists"])-v["restored_dists"]) for v in records),
           misses_by_arm_and_condition={f"{c}/{a}":sum(1 for v in records if v["condition"]==c and v["arm"]==a and not v["delivered"])
                                       for c in CFG["conditions"] for a in ARMS},
           gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, wall_seconds=time.time()-start))


if __name__ == "__main__":
    main()
