"""R004-EXP3, offline SD1.5 development and separately guarded confirmation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REF = HERE.parents[1]/"R003"/"exp4_sd15_topological_catastrophe"
CERT = "3e5a9440611c5ea9621e39087840958b66fc4d7d37e59e3c740aae47638f05aa"


def arguments():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "sd15_dir", "out_dir", "alexnet", "summary_out",
                 "holdout_manifest", "frozen_lock"):
        parser.add_argument("--"+name, type=Path, required=name in ("sd15_dir", "out_dir"))
    for name in ("eval_holdout", "allow_holdout_confirm", "preflight"):
        parser.add_argument("--"+name, action="store_true")
    a = parser.parse_args()
    confirm = (a.eval_holdout, a.allow_holdout_confirm, a.holdout_manifest, a.frozen_lock)
    if any(confirm) and (not all(confirm) or a.manifest or a.preflight):
        parser.error("Stage 5 requires a separate confirmed call, holdout manifest and frozen lock")
    for key, p in vars(a).items():
        if isinstance(p, Path) and key != "holdout_manifest":
            reject_locked(p)
    if not a.eval_holdout and not a.manifest:
        parser.error("certified dev manifest required")
    if a.out_dir.is_symlink() or a.out_dir.resolve().is_relative_to(REPO_ROOT):
        parser.error("out_dir must reside outside the public git repository")
    a.summary_out = a.summary_out or HERE/("holdout_summary.json" if a.eval_holdout else "dev_summary.json")
    if a.summary_out.resolve().parent != HERE or a.summary_out.name != (
            "holdout_summary.json" if a.eval_holdout else "dev_summary.json"):
        parser.error("unexpected summary location")
    return a


def reject_locked(p):
    for path in (p,):
        if ("holdout" in str(path).lower() or "images/test" in str(path)):
            raise ValueError("locked data forbidden")
    if "holdout" in str(p.resolve()).lower() or "images/test" in str(p.resolve()):
        raise ValueError("locked data forbidden")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    args = arguments()
    if any(os.environ.get(k) != v for k, v in (
        ("CUDA_VISIBLE_DEVICES", "3"), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"))):
        raise RuntimeError("require isolated GPU 3 and offline environment")
    RAW.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = str(RAW)

assert digest(REF/"dev_summary.json") == CERT
REFERENCE = json.loads((REF/"dev_summary.json").read_text())
LOCK = REFERENCE["lock"]
for filename, sha in LOCK["source_sha256"].items():
    if digest(REF/filename) != sha:
        raise RuntimeError("R003 source mismatch")
sys.path.insert(0, str(REF))
import run_exp4 as old
import topology_ops as op
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

SIZE = LOCK["size"]
ETA = LOCK["eta_0"]
assert SIZE == 512 and ETA == .70
GAMMAS = {"gamma0": 0, "gamma25": .25, "gamma50": .5, "gamma1": 1}
BIL = old.stats.BILAT
POOL = ThreadPoolExecutor(12)


def load_data(a):
    if a.eval_holdout:
        if not a.allow_holdout_confirm or a.preflight or a.manifest or not a.frozen_lock:
            raise ValueError("Stage 5 only")
        if a.holdout_manifest.parts[-2:] != ("holdout_locked", "bsds300_holdout_manifest.json"):
            raise ValueError("confirmation manifest required")
        data = json.loads(a.holdout_manifest.read_text())
        records = next(data[k] for k in ("holdout_locked", "holdout", "test", "holdout_eval")
                       if isinstance(data.get(k), list))
        splits = {"holdout": records}
    else:
        reject_locked(a.manifest)
        data = old.manifest(a.manifest)
        splits = {key: data[key] for key in ("dev_cal", "dev_eval")}
        if [len(v) for v in splits.values()] != [50, 100]:
            raise ValueError("incorrect split")
        if a.preflight:
            splits = {"dev_cal": splits["dev_cal"][:4]}
    records = sum(splits.values(), [])
    if any(len({v[k] for v in records}) != len(records) for k in ("image_id", "image_sha256")):
        raise ValueError("duplicate records")
    return splits


def prepare(records, confirmed=False):
    def prepare_one(r):
        p, i = Path(r["image_path"]), r["image_id"]
        if not confirmed:
            reject_locked(p)
        if p.resolve().parts[-3:] != ("images", "test" if confirmed else "train", i+".jpg"):
            raise ValueError("wrong source split")
        if digest(p) != r["image_sha256"]:
            raise ValueError("image digest")
        with Image.open(p) as im:
            a, b = (im.width-256)//2, (im.height-256)//2
            if min(a, b) < 7:
                raise ValueError("insufficient shift support")
            full = np.asarray(im.convert("RGB").crop((a, b, a+263, b+263)), np.float32)/255
        x = full[:256, :256].copy()
        anchors = op.anchors(x, i)
        mask = op.background((256, 256), anchors["pairs"])
        noise = np.random.default_rng([4004, int(i), 1]).standard_normal(full.shape, dtype="f")
        noise[:256, :256] = np.random.default_rng([3004, int(i)]).standard_normal(x.shape, dtype="f")
        row = dict(image_id=i, anchors=anchors, conditions={}, phases={})
        return full, noise, row, mask
    full, noise, rows, masks = zip(*POOL.map(prepare_one, records))
    return np.stack(full), np.stack(noise), list(rows), np.stack(masks)


def shuffle(r, ids):
    n, c, h, w = r.shape
    blocks = r.reshape(n, c, h//4, 4, w//4, 4).permute(0, 2, 4, 1, 3, 5).reshape(n, -1, c, 4, 4)
    orders = np.stack([np.random.default_rng([4004, int(i)]).permutation(blocks.size(1)) for i in ids])
    out = blocks[torch.arange(n, device=r.device)[:, None], torch.from_numpy(orders).to(r.device)]
    out = out.reshape(n, h//4, w//4, c, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape_as(r)
    # An exact permutation is already isometric. Canonical summation avoids order-dependent rounding.
    def norm(v):
        return torch.linalg.vector_norm(v.flatten(1).abs().sort().values.double(), dim=1)
    target, current = norm(r), norm(out)
    if not torch.equal(target, current) or not (current > 0).all():
        raise ValueError("residual norm")
    return out*(target/current).float()[:, None, None, None], target.tolist()


class Model(old.Frozen):
    def encode(self, y):
        obs = interpolate(old.tensor(y), scale_factor=2, mode="bilinear", align_corners=False)
        return self.vae.encode((2*obs-1).half()).latent_dist.mode().float()*self.vae.config.scaling_factor

    def step(self, z, t):
        a, s = self.alpha[t]**.5, (1-self.alpha[t])**.5
        zt = a*z
        eps = self.unet(zt.half(), t, encoder_hidden_states=self.context.expand(
            len(z), -1, -1), return_dict=False)[0].float()
        self.nfe += len(z)
        return (zt-s*eps)/a

    def decode(self, z):
        v = self.vae.decode((z/self.vae.config.scaling_factor).half(), return_dict=False)[0]
        v = interpolate((v.float()*.5+.5).clamp(0, 1), size=256, mode="bilinear", align_corners=False)
        return v.permute(0, 2, 3, 1).contiguous().cpu().numpy()

    def family(self, y, ids, z, latent, raw):
        r = latent-z
        perm, norms = shuffle(r, ids)
        # Use the original endpoint to avoid a float32 subtract/add round trip.
        out = {"vae_raw": raw, "gamma0": old.blend(y, raw, ETA)}
        for key, value in [("gamma25", z+.25*r), ("gamma50", z+.5*r),
                           ("gamma1", latent), ("perm_residual", z+perm)]:
            out[key] = old.blend(y, self.decode(value), ETA)
        return out, norms


def bilateral(y, cfg):
    v = old.filtered(y, BIL, cfg["spatial"], cfg["color"])
    return old.blend(y, v.astype(float), cfg["alpha"]).astype("f")


def preflight(model, data):
    full, noise, rows, masks = prepare(data["dev_cal"])
    x = full[:, :256, :256].copy()
    ids = [r["image_id"] for r in rows]
    assert np.array_equal(x, np.stack([old.crop(r) for r in data["dev_cal"]]))
    y = old.observe(x, ids, "0.20")
    assert np.array_equal(y, np.clip(x+.2*noise[:, :256, :256], 0, 1))
    cfg = LOCK["settings"]["0.20"]
    z = model.encode(y)
    out, norms = model.family(y, ids, z, model.step(z, cfg["t"]), model.decode(z))
    assert model.nfe == 4
    ref = next(model.predict(y, SIZE, [cfg["t"]]))[1]
    assert np.array_equal(out["gamma1"], old.blend(y, ref, ETA))
    out["bilateral"] = bilateral(y, cfg["filters"][BIL])
    assert np.array_equal(out["bilateral"], old.restore(y, ref, cfg)[0][BIL])
    scores = {k: float(model.distance(x, v).mean()) for k, v in out.items()}
    assert scores["gamma1"] < model.distance(x, y).mean()
    result = dict(n_cal=4, sigma="0.20", size=SIZE, t=cfg["t"], exact_R003=True,
                  lpips=scores, norms=norms, nfe=4, reference_nfe=4, manifest=old.MANIFEST)
    old.save(RAW/"preflight.json", result)
    print(result, flush=True)


@torch.inference_mode()
def main(a):
    start = monotonic()
    cv2.setNumThreads(1)
    torch.manual_seed(3004)
    if a.alexnet:
        if a.alexnet.name != "alexnet-owt-7be5be79.pth" or old.digest(a.alexnet) != old.ALEX:
            raise ValueError("AlexNet checksum")
        torch.hub.set_dir(str(a.alexnet.parent.parent))
    data = load_data(a)
    model = Model(a.sd15_dir)
    if a.preflight:
        preflight(model, data)
    else:
        from protocol import experiment
        experiment(sys.modules[__name__], a, model, data)
    print("Elapsed", monotonic()-start, "NFE", model.nfe, flush=True)


if __name__ == "__main__":
    main(args)
