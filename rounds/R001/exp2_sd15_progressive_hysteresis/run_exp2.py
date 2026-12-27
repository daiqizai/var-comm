"""Development-only paired SD1.5 experiment, including replay of the cluster analysis."""
from time import perf_counter

START = perf_counter()

import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess

import numpy as np

MANIFEST_SHA = "e3f3d0d9b4fa711f944e39c214f1ebca9b0ef1ae602435c848e5987b5483f0a2"
ALEX_SHA = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
RESAMPLES = 2000
BOOT_SEED = 20261227


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path):
    if path.resolve().parts[-2:] != ("dev_only", "exp2_dev_manifest.json"):
        raise ValueError("Expected the registered development manifest")
    assert digest(path) == MANIFEST_SHA
    data = json.loads(path.read_text())
    groups = data["groups"]
    assert data["experiment"] == "EXP-2" and data["split"] == "dev_explore"
    assert len(groups) == len({g["scene_group_id"] for g in groups}) == 80
    for g in groups:
        assert g["split"] == "dev_explore" and g["img_size"] == 512
        assert g["base_snr_db"] == 8 and sorted(g["quad_snr_db"]) == [-6, -6, 8, 10]
    return groups


def audit_receiver():
    # Closed module with no simulator imports, references or access to its globals.
    tree = ast.parse(inspect.getsource(rx))
    imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imports.update(alias.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                   for alias in n.names)
    assert imports == {"torch", "transformers", "diffusers"}
    names = {v.lower() for n in ast.walk(tree) for v in
             (getattr(n, "id", ""), getattr(n, "arg", ""), getattr(n, "attr", "")) if v}
    assert names.isdisjoint({"b", "sign", "group", "groups", "label", "target", "z_true",
                             "exec", "globals", "locals", "__import__"})
    assert not any("mask" in v or "binding" in v or "obj1" in v or "obj2" in v for v in names)
    assert list(inspect.signature(rx.Receiver.before).parameters) == [
        "self", "y0", "prompts", "noise"]
    assert list(inspect.signature(rx.Receiver.after).parameters) == [
        "self", "arm", "y0", "y1", "db", "context", "noise", "shallow", "deep"]


def render(g):
    rng = np.random.default_rng(g["bg_seed"])
    y, x = np.mgrid[:512, :512].astype(np.float32)
    texture = np.zeros_like(x)
    for freq, weight in zip((3, 7, 15, 31, 63), (4, 3, 2, 1, 1)):
        theta, phase = rng.uniform(0, 2 * np.pi, 2)
        texture += weight * np.sin((np.cos(theta)*x + np.sin(theta)*y)
                                   * (2*np.pi*freq/512) + phase)
    bg = 0.5 + (0.12/11) * texture
    assert bg.min() >= 0.38 and bg.max() <= 0.62
    regions = []
    for obj in (g["obj1"], g["obj2"]):
        q, (jx, jy), r = obj["quadrant"], obj["jitter"], obj["radius"]
        dx = abs(x - (128 + 256*(q % 2) + jx))
        dy = y - (128 + 256*(q // 2) + jy)
        regions.append({
            "circle": dx**2 + dy**2 <= r**2,
            "square": np.maximum(dx, abs(dy)) <= r,
            "diamond": dx + abs(dy) <= r,
            "triangle": (dy <= r) & (2*dx <= dy + r),
        }[obj["shape"]])
    assert not (regions[0] & regions[1]).any()
    palette = np.array([g[k]["rgb"] for k in ("color_a", "color_b")], np.float32) / 255
    rgb = np.broadcast_to(bg[None, :, :, None], (2, 512, 512, 3)).copy()
    for i, region in enumerate(regions):
        rgb[:, region] = palette[[i, 1-i], None]
    # Non-isoluminant source colors. Symmetrize luminance before the encoder.
    gray = rgb.mean(0) @ np.array([0.299, 0.587, 0.114], np.float32)
    return rgb.transpose(0, 3, 1, 2), gray, np.stack(regions), palette


def setup(sd):
    import lpips
    from diffusers import AutoencoderKL
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3" and torch.cuda.device_count() == 1
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    uuid = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip()
    assert str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix("GPU-")
    alex = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    assert digest(alex) == ALEX_SHA
    calibration = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    assert calibration.is_file()
    metric = lpips.LPIPS(net="alex", verbose=False).requires_grad_(False).eval().cuda()
    vae = AutoencoderKL.from_pretrained(sd / "vae", local_files_only=True,
                                        torch_dtype=torch.float16)
    vae.requires_grad_(False).eval().to("cuda", memory_format=torch.channels_last)
    return vae, metric, rx.Receiver(sd)


def encode(vae, rgb):
    x = (rgb * 2 - 1).to(dtype=torch.float16, memory_format=torch.channels_last)
    z = vae.encode(x).latent_dist.mode().float() * vae.config.scaling_factor
    assert z.shape[1:] == (4, 64, 64)
    return z


def decode(vae, z):
    x = (z / vae.config.scaling_factor).to(dtype=torch.float16, memory_format=torch.channels_last)
    return (vae.decode(x, return_dict=False)[0].float() / 2 + 0.5).clamp(0, 1)


def draws(groups, offset):
    return torch.stack([torch.randn((4, 64, 64), device="cuda",
                                    generator=torch.Generator(device="cuda").manual_seed(
                                        g["channel_seed"] + offset)) for g in groups])


def paired(values):
    return values.repeat_interleave(2, dim=0)


def binding(images, regions, palette):
    # Offline only. Score the two possible assignments by squared RGB cost.
    areas = regions.flatten(2)
    means = areas @ images.flatten(2).transpose(1, 2) / areas.sum(2, keepdim=True)
    costs = (means[:, :, None] - palette[:, None]).square().sum(-1)
    votes = costs[:, :, 1] - costs[:, :, 0]
    return torch.where(votes[:, 0] >= votes[:, 1], 1, -1), torch.where(votes >= 0, 1, -1)


def evaluate(groups, rgb, regions, palette, pre, outputs, metric):
    labels = torch.tensor([1, -1] * len(groups), device="cuda")
    masks, colors = paired(regions), paired(palette)
    assert torch.equal(binding(rgb, masks, colors)[0], labels)
    guesses = [binding(img, regions, palette)[0].tolist() for img in pre]
    rows = []
    for i, img in enumerate(outputs):
        pred, votes = binding(img, masks, colors)
        psnr = -10 * (img - rgb).square().mean((1, 2, 3)).log10()
        distance = metric(img, rgb, normalize=True).flatten()
        assert torch.isfinite(psnr).all() and torch.isfinite(distance).all()
        values = torch.stack((pred, psnr, distance, *votes.unbind(1)), dim=1).tolist()
        for j, (p, db, lp, v1, v2) in enumerate(values):
            k, parity = divmod(j, 2)
            g, sign = groups[k], 1 - 2 * parity
            first_strong = g["quad_snr_db"][g["obj1"]["quadrant"]] == 10
            rows.append(dict(scene_group_id=g["scene_group_id"], sign=sign, arm=rx.ARMS[i],
                             pred_binding=int(p), binding_correct=int(p == sign),
                             psnr=db, lpips=lp, nfe_pre=rx.PRE_COST[i], nfe_post=10 if i else 0,
                             B_pre_shallow=guesses[0][k], B_pre_deep=guesses[1][k],
                             reliable_color_correct=int((v1 if first_strong else -v2) == sign)))
    return rows


def batch(groups, vae, metric, receiver):
    rgb, gray, regions, palette = [
        torch.from_numpy(np.stack(arr)).float().cuda() for arr in zip(*map(render, groups))]
    rgb = rgb.flatten(0, 1)
    prompts = [g["prompt"] for g in groups]
    y0 = encode(vae, gray[:, None].expand(-1, 3, -1, -1)) + draws(groups, 0) * 10**(-8/20)
    shallow, deep = receiver.before(y0, prompts, draws(groups, 17))
    db = torch.tensor([g["quad_snr_db"] for g in groups], device="cuda")
    error = draws(groups, 1) * rx.expand_blocks(10 ** (-db / 20))
    y1 = encode(vae, rgb) + paired(error)
    ctx = receiver.context([p for p in prompts for _ in range(2)])
    y0, db, noise, shallow2, deep2 = map(paired, (y0, db, draws(groups, 18), shallow, deep))
    assert torch.equal(y0[::2], y0[1::2])
    outputs = []
    for arm in range(1, 10):
        visible = db.roll(1, 1) if arm == 9 else db
        prior_calls = receiver.calls
        latent = receiver.after(arm, y0, y1, visible, ctx, noise,
                                shallow2 if arm == 3 else None, deep2 if arm >= 4 else None)
        assert receiver.calls - prior_calls == (0 if arm == 1 else 10)
        outputs.append(decode(vae, latent))
    pre = [decode(vae, z) for z in (shallow, deep)]
    return evaluate(groups, rgb, regions, palette, pre, outputs, metric)


def summarize(rows, ids):
    by_key = {(r["scene_group_id"], r["sign"], r["arm"]): r for r in rows}
    assert len(by_key) == len(rows) == len(ids)*2*len(rx.ARMS)
    bootstrap = np.random.default_rng(BOOT_SEED).integers(len(ids), size=(RESAMPLES, len(ids)))

    def stats(x):
        lo, hi = np.percentile(x[bootstrap].mean(1), [2.5, 97.5])
        return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)]}

    clusters = {}
    for i, arm in enumerate(rx.ARMS):
        records = []
        for key in ids:
            p, m = [by_key[key, s, arm] for s in (1, -1)]
            for r in (p, m):
                assert r["pred_binding"] in (-1, 1)
                assert r["binding_correct"] == (r["pred_binding"] == r["sign"])
                assert (r["nfe_pre"], r["nfe_post"]) == (rx.PRE_COST[i], 10 if i else 0)
                for field in ("B_pre_shallow", "B_pre_deep"):
                    assert r[field] == by_key[key, 1, rx.ARMS[0]][field] in (-1, 1)
            records.append([p["pred_binding"] == m["pred_binding"],
                            1 - (p["binding_correct"] + m["binding_correct"])/2,
                            (p["lpips"] + m["lpips"])/2, (p["psnr"] + m["psnr"])/2,
                            (p["reliable_color_correct"] + m["reliable_color_correct"])/2])
        clusters[arm] = dict(zip(("D", "R_bind", "lpips", "psnr", "reliable_color_accuracy"),
                                 np.array(records).T))
    estimates = {arm: {k: stats(x) for k, x in metrics.items()}
                 for arm, metrics in clusters.items()}
    diffs = {}
    for a, b in [(4, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 9)]:
        diffs[f"Arm{a} - Arm{b}"] = {
            k: stats(clusters[rx.ARMS[a-1]][k] - clusters[rx.ARMS[b-1]][k])
            for k in ("D", "R_bind", "lpips", "psnr")}
    return dict(experiment="EXP-2", split="dev_explore", manifest_sha256=MANIFEST_SHA,
                n_groups=len(ids), n_scenes=2*len(ids), n_rows=len(rows),
                bootstrap=dict(resamples=RESAMPLES, seed=BOOT_SEED, cluster="scene_group_id",
                               method="paired percentile 95%"),
                arms=estimates, paired_differences=diffs)


def verify(log, summary, ids):
    replay = summarize([json.loads(line) for line in log.read_text().splitlines()], ids)
    # Exact JSON-roundtrip equality is stronger than the requested tolerance.
    if replay != json.loads(summary.read_text()):
        raise ValueError("Log replay differs from summary")
    print("Verified", log.name, "rows", replay["n_rows"], "max absolute error 0", flush=True)


def report(rows, ids, log, summary):
    result = summarize(rows, ids)
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verify(log, summary, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "sd15_dir", "out_dir", "summary_out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Only the first four groups")
    parser.add_argument("--verify", action="store_true", help="Replay existing logs without inference")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require standard Python without -O")
    groups = load_manifest(args.manifest)
    ids = [g["scene_group_id"] for g in groups]
    args.out_dir.mkdir(exist_ok=True, parents=True)
    log = args.out_dir / "dev_per_sample.jsonl"
    prelog = args.out_dir / "preflight_per_sample.jsonl"
    presummary = args.out_dir / "preflight_summary.json"
    global torch, rx
    import torch
    import receiver as rx
    audit_receiver()
    if args.verify:
        if args.preflight:
            return verify(prelog, presummary, ids[:4])
        return verify(log, args.summary_out, ids)
    with torch.inference_mode():
        models = setup(args.sd15_dir)
        print("Loaded", torch.cuda.get_device_name(), "seconds", perf_counter()-START)
        rows = []
        for begin in range(0, 4 if args.preflight else 80, 4):
            part = batch(groups[begin:begin+4], *models)
            rows.extend(part)
            lines = "".join(json.dumps(r, allow_nan=False)+"\n" for r in part)
            if begin == 0:
                prelog.write_text(lines)
                report(rows, ids[:4], prelog, presummary)
                checks = [r["reliable_color_correct"] for r in rows if r["arm"] == rx.ARMS[0]]
                print("Wiener +10 dB color correct", sum(checks), "/", len(checks))
                assert sum(checks) == len(checks) == 8
                if args.preflight:
                    print("Preflight complete", perf_counter()-START)
                    return
            with log.open("a" if begin else "w") as f:
                f.write(lines)
            print(begin + 4, "groups in", round(perf_counter()-START, 3), "seconds", flush=True)
        report(rows, ids, log, args.summary_out)
        elapsed = perf_counter()-START
        receipt = dict(seconds=elapsed, gpu=torch.cuda.get_device_name(), cuda_visible_devices="3",
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__,
                       log_sha256=digest(log), summary_sha256=digest(args.summary_out),
                       source_sha256={p.name: digest(p) for p in (Path(__file__), Path(rx.__file__))})
        (args.out_dir/"run_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        print(receipt)
        assert elapsed < 480, "Exceeded eight-minute budget"


if __name__ == "__main__":
    main()
