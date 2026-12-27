"""R003-EXP4. Offline fitting and paired, locked BSDS300 development evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

import topology_ops as op
import verify_exp4 as stats

MANIFEST = "34110699427fba2903953b27e332f944a2f875b92535534214a97ca925aa7986"
ALEX = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
STEPS = (50, 100, 200, 300, 400, 500, 600)
ETA = 0.70
SIGMAS = stats.SIGMAS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def manifest(path):
    if ("holdout_locked" in path.parts or path.parts[-2:] !=
            ("dev_only", "bsds300_dev_manifest.json") or digest(path) != MANIFEST):
        raise ValueError("Expected certified BSDS300 development manifest")
    return json.loads(path.read_text())


def crop(record):
    p = Path(record["image_path"])
    if (p.parts[-3:] != ("images", "train", record["image_id"] + ".jpg")
            or digest(p) != record["image_sha256"]):
        raise ValueError("Unexpected image or digest")
    with Image.open(p) as im:
        a, b = (im.width-256)//2, (im.height-256)//2
        if min(a, b) < 0:
            raise ValueError("Undersized image")
        return np.asarray(im.convert("RGB").crop((a, b, a+256, b+256)), np.float32)/255


def observe(x, ids, sigma):
    # Common noise field across operating points, keyed only by image.
    return np.stack([np.clip(img + float(sigma)*np.random.default_rng(
        [3004, int(i)]).standard_normal(img.shape, dtype=np.float32), 0, 1)
        for i, img in zip(ids, x, strict=True)])


def tensor(images):
    return torch.from_numpy(images).cuda().permute(0, 3, 1, 2)


def blend(y, prior, eta):
    return np.clip(y + (prior-y)*eta, 0, 1)


def mse(x, v):
    return ((x.astype(np.float64)-v)**2).mean(axis=(-3, -2, -1))


class Frozen:
    def __init__(self, sd):
        import lpips
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        if any(os.environ.get(k) != v for k, v in [
                ("CUDA_VISIBLE_DEVICES", "3"), ("HF_HUB_OFFLINE", "1"),
                ("TRANSFORMERS_OFFLINE", "1")]):
            raise RuntimeError("Require isolated GPU 3 and offline loading")
        uuid = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
        if (torch.cuda.device_count() != 1 or
                str(torch.cuda.get_device_properties(0).uuid) != uuid.removeprefix("GPU-")):
            raise RuntimeError("GPU identity mismatch")
        alex = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        if digest(alex) != ALEX:
            raise ValueError("AlexNet checksum failed")
        self.metric = lpips.LPIPS(net="alex", verbose=False).requires_grad_(False).eval().cuda()
        opts = dict(torch_dtype=torch.float16, local_files_only=True)
        self.vae = AutoencoderKL.from_pretrained(sd / "vae", **opts)
        self.unet = UNet2DConditionModel.from_pretrained(sd / "unet", **opts)
        for model in (self.vae, self.unet):
            model.requires_grad_(False).eval().to("cuda", memory_format=torch.channels_last)
        tokenizer = CLIPTokenizer.from_pretrained(sd / "tokenizer", local_files_only=True)
        encoder = CLIPTextModel.from_pretrained(sd / "text_encoder", **opts)
        encoder.requires_grad_(False).eval().cuda()
        tokens = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        self.context = encoder(tokens.input_ids.cuda())[0]
        scheduler = DDIMScheduler.from_pretrained(sd / "scheduler", local_files_only=True)
        if scheduler.config.prediction_type != "epsilon" or scheduler.config.clip_sample:
            raise ValueError("Unexpected DDIM configuration")
        self.alpha = scheduler.alphas_cumprod.tolist()
        self.nfe = 0

    def distance(self, x, v):
        values = self.metric(tensor(x), tensor(v), normalize=True).flatten().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite LPIPS")
        return values.astype(float)

    def predict(self, y, size, steps):
        obs = tensor(y)
        if size == 512:
            obs = interpolate(obs, scale_factor=2, mode="bilinear", align_corners=False)
        scale = self.vae.config.scaling_factor
        z = self.vae.encode((2*obs-1).half()).latent_dist.mode().float()*scale
        for t in steps:
            # Treat the encoded observation as z_clean + (s/a)*epsilon.
            # Match the DDIM noise level by calibration, without adding fresh noise.
            a, s = self.alpha[t]**0.5, (1-self.alpha[t])**0.5
            zt = a*z
            eps = self.unet(zt.half(), t, encoder_hidden_states=self.context.expand(
                len(y), -1, -1), return_dict=False)[0].float()
            self.nfe += len(y)
            latent = (zt-s*eps)/a
            decoded = self.vae.decode((latent/scale).half(), return_dict=False)[0]
            v = (decoded.float()*0.5+0.5).clamp(0, 1)
            if size == 512:
                v = interpolate(v, size=256, mode="bilinear", align_corners=False)
            yield t, v.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def batches(n):
    for start in range(0, n, 4):
        yield slice(start, min(start+4, n))


def search(model, x, y, size, steps=STEPS):
    gains = {t: [] for t in steps}
    predictions = {t: [] for t in steps}
    for b in batches(len(x)):
        baseline = model.distance(x[b], y[b])
        for t, p in model.predict(y[b], size, steps):
            v = blend(y[b], p, ETA)
            db = 10*np.log10(mse(x[b], y[b])/mse(x[b], v))
            dl = model.distance(x[b], v)-baseline
            gains[t].append(np.column_stack([db, dl]))
            predictions[t].append(p)
    grid = []
    for t, values in gains.items():
        db, dl = np.concatenate(values).mean(0).tolist()
        grid.append(dict(size=size, t=t, delta_PSNR=db, delta_LPIPS=dl, score=db-10*dl))
    best = max(grid, key=lambda r: r["score"])
    return grid, np.concatenate(predictions[best["t"]]), best


def preflight(model, records):
    x = np.stack([crop(r) for r in records[:4]])
    y = observe(x, [r["image_id"] for r in records[:4]], "0.20")
    grid = [r for size in (256, 512) for r in search(model, x, y, size)[0]]
    valid = [r for r in grid if r["delta_PSNR"] > 1.5 and r["delta_LPIPS"] < -0.05]
    if not valid:
        raise ValueError(f"Preflight missed quality guard: {grid}")
    chosen = max(valid, key=lambda r: r["score"])
    print("Preflight", chosen, flush=True)
    return dict(n=4, grid=grid, chosen=chosen)



def make_rows(records):
    ids = [r["image_id"] for r in records]
    x = np.stack([crop(r) for r in records])
    rows = [dict(image_id=i, anchors=op.anchors(v, i), conditions={})
            for v, i in zip(x, ids, strict=True)]
    masks = np.stack([op.background(x.shape[1:3], r["anchors"]["pairs"]) for r in rows])
    return x, ids, rows, masks


def background_mean(values, masks):
    return (values.sum(-1)*masks).sum((1, 2), dtype=float)/(3*masks.sum((1, 2)))


def filtered(y, family, spatial, color=None):
    if family == stats.GAUSS:
        return np.stack([cv2.GaussianBlur(v, (0, 0), spatial) for v in y])
    return np.stack([cv2.bilateralFilter(v, 0, color, spatial) for v in y])


def matched_alpha(linear, quadratic, target):
    # Improvement on a convex blend is linear*alpha - quadratic*alpha**2.
    peak = np.clip(linear/(2*quadratic), 0, 1)
    if peak*(linear-peak*quadratic) < target:
        return None
    return float(2*target/(linear+np.sqrt(max(0, linear*linear-4*quadratic*target))))


def tune(x, y, masks, rows, target, family):
    choices = []
    residual = x.astype(float)-y
    for spatial in (0.8, 1.2, 1.8, 2.5):
        for color in ([None] if family == stats.GAUSS else [0.35, 0.6, 1.0, 1.5]):
            delta = filtered(y, family, spatial, color).astype(float)-y
            linear = 2*background_mean(residual*delta, masks).mean()
            quadratic = background_mean(delta**2, masks).mean()
            alpha = matched_alpha(linear, quadratic, target)
            if alpha is None:
                continue
            restored = np.clip(y+alpha*delta, 0, 1).astype("f")
            wrong = total = 0
            for v, row in zip(restored, rows, strict=True):
                a = row["anchors"]
                pred = op.connectivity(op.response(v), a["pairs"])
                wrong += np.count_nonzero(np.array(pred) != a["truth"]["1.0"])
                total += len(pred)
            choices.append(dict(spatial=spatial, color=color, alpha=alpha,
                                L_top=float(wrong/total), PSNR=float((-10*np.log10(mse(x, restored))).mean())))
    if not choices:
        raise ValueError(f"Infeasible match for {family}")
    return min(choices, key=lambda v: (v["L_top"], -v["PSNR"]))


def restore(y, prior, cfg):
    """All online arms share y. Only fixed calibration scalars accompany the prior."""
    images = {stats.Y: y, stats.SD: blend(y, prior, ETA)}
    safe, steps = zip(*(op.safe_step(v, p, ETA) for v, p in zip(y, prior, strict=True)))
    images[stats.SAFE] = np.stack(safe)
    means = np.mean(steps, axis=(1, 2), dtype=float)
    shrink = cfg.get("eta_shrink", float(means.mean()))
    images[stats.SHRINK] = blend(y, prior, shrink)
    if "eta_psnr" in cfg:
        images[stats.PSNR_MATCH] = blend(y, prior, cfg["eta_psnr"])
    for family, params in cfg["filters"].items():
        v = filtered(y, family, params["spatial"], params["color"])
        images[family] = blend(y, v.astype(float), params["alpha"]).astype("f")
    return images, means, shrink


def measure_arms(model, x, masks, rows, sigma, outputs, means, shrink, eta_psnr):
    for row in rows:
        row["conditions"][sigma] = {}
    for arm, images in outputs.items():
        lp = np.concatenate([model.distance(x[b], images[b]) for b in batches(len(x))])
        bg = background_mean((x.astype(float)-images)**2, masks)
        distortion = mse(x, images)
        for i, row in enumerate(rows):
            r = op.response(images[i])
            conn = {f: op.connectivity(r, row["anchors"]["pairs"], float(f)) for f in op.FACTORS}
            result = dict(lpips=float(lp[i]), mse=float(distortion[i]), bg_mse=float(bg[i]), conn=conn)
            if arm == stats.PSNR_MATCH:
                result["eta"] = eta_psnr
            elif arm in (stats.SD, stats.SAFE, stats.SHRINK):
                result["eta"] = {stats.SD: ETA, stats.SAFE: float(means[i]), stats.SHRINK: shrink}[arm]
            row["conditions"][sigma][arm] = result


def psnr_step(x, y, prior, safe):
    """Match mean image PSNR on calibration only, using MSE's quadratic form."""
    target = (-10*np.log10(mse(x, safe))).mean()
    err, shift = y.astype(float)-x, prior.astype(float)-y
    c, b, a = [(v.mean((1, 2, 3))) for v in (err**2, 2*err*shift, shift**2)]
    lo, hi = 0., ETA
    for _ in range(54):
        mid = (lo+hi)/2
        if (-10*np.log10(c+mid*(b+mid*a))).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def calibrate(model, records, check):
    size = check["chosen"]["size"]
    x, ids, rows, masks = make_rows(records)
    settings = {}
    for sigma in SIGMAS:
        y = observe(x, ids, sigma)
        grid, prior, choice = search(model, x, y, size, steps=(10, 25)+STEPS)
        print("Calibration", sigma, choice, flush=True)
        learned = blend(y, prior, ETA)
        target = background_mean((x.astype(float)-y)**2-(x.astype(float)-learned)**2, masks).mean()
        filters = {a: tune(x, y, masks, rows, target, a) for a in (stats.GAUSS, stats.BILAT)}
        cfg = dict(filters=filters, t=choice["t"], grid=grid)
        outputs, means, shrink = restore(y, prior, cfg)
        cfg["eta_shrink"] = shrink
        cfg["eta_psnr"] = psnr_step(x, y, prior, outputs[stats.SAFE])
        outputs[stats.PSNR_MATCH] = blend(y, prior, cfg["eta_psnr"])
        measure_arms(model, x, masks, rows, sigma, outputs, means, shrink, cfg["eta_psnr"])
        cal = stats.calibration(rows, sigma)
        for a in filters:
            if abs(filters[a]["L_top"]-cal["L_top"][a]) > 1e-12:
                raise ValueError("Filter replay mismatch")
        cfg["calibration"] = cal
        settings[sigma] = cfg
        print("Match", cal["relative_gain_error"], "eta", shrink,
              "PSNR gap", cal["shrink_minus_safe_dB"], flush=True)
    stats.validate(rows, 50)
    lock = dict(n_cal=len(rows), preflight=check, size=size, rule=op.RULE,
                eta_0=ETA, manifest_sha256=MANIFEST, alexnet_sha256=ALEX,
                settings=settings, nfe_per_prediction=1,
                source_sha256={p.name: digest(p) for p in map(Path, [__file__, op.__file__, stats.__file__])})
    return lock, rows


def write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")


def experiment(args, model, data, check):
    out = args.out_dir
    frozen = out/"calibration_lock.json"
    lock, cal = calibrate(model, data["dev_cal"], check)
    write_rows(out/"cal_per_image.jsonl", cal)
    save(frozen, lock)
    locked_sha = digest(frozen)
    lock = json.loads(frozen.read_text())
    print("Frozen before evaluation", locked_sha, flush=True)
    records = data["dev_eval"]
    ids = data["dev_cal"]+records
    if any(len({r[key] for r in ids}) != 150 for key in ("image_id", "image_sha256")):
        raise ValueError("Duplicate source")
    x, ids, rows, masks = make_rows(records)
    rows[0]["lock"] = lock
    for sigma in SIGMAS:
        cfg = lock["settings"][sigma]
        y = observe(x, ids, sigma)
        before = model.nfe
        prior = np.concatenate([next(model.predict(y[b], lock["size"], [cfg["t"]]))[1]
                                for b in batches(len(x))])
        if model.nfe-before != 100:
            raise ValueError("Expected one NFE per image")
        measure_arms(model, x, masks, rows, sigma, *restore(y, prior, cfg), cfg["eta_psnr"])
        print("Scored", sigma, len(rows), flush=True)
    if digest(frozen) != locked_sha:
        raise ValueError("Calibration changed during evaluation")
    log = out/"dev_per_image.jsonl"
    write_rows(log, rows)
    summary = stats.summarize(rows)
    save(args.summary_out, summary)
    stats.verify(out, args.summary_out)
    return dict(lock_sha256=locked_sha, log_sha256=digest(log), summary_sha256=digest(args.summary_out))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for key in ("manifest", "sd15_dir", "out_dir", "summary_out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    cv2.setNumThreads(1)
    torch.manual_seed(3004)
    data = manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = Frozen(args.sd15_dir)
    check = preflight(model, data["dev_cal"])
    save(args.out_dir/"preflight.json", check)
    if not args.preflight:
        receipt = experiment(args, model, data, check)
        receipt.update(seconds=monotonic()-start, sample_nfe=model.nfe, gpu=3,
                       torch=str(torch.__version__), numpy=np.__version__, opencv=cv2.__version__,
                       code=json.loads((args.out_dir/"calibration_lock.json").read_text())["source_sha256"])
        save(args.out_dir/"run_receipt.json", receipt)
    print("Seconds", monotonic()-start, "sample NFEs", model.nfe, flush=True)


if __name__ == "__main__":
    main()
