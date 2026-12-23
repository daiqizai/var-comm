"""Reproducible Route B revision. Run from the project root with the frozen interpreter, -B and GPU 0.

The train and evaluation phases are restartable. No older digital checkpoint is
eligible for reuse. Only the final verified report is marked COMPLETE.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn.functional as F

import run_routeB_clean_overhaul as clean
from swin_nq_routeB import formal_common as fc, trackB_models as tb

DEV = torch.device("cuda:0")
OUT = fc.FORMAL_ROOT / "trackB_tccn_rev" / "ckpts"
REPORT = clean.RESULTS_REPO_DIR / "results_routeB_tccn_revision.json"
SEED = 20261230
STEPS = 6600
TARGET = 0.95
KODAK, CLEAN, COCO = "Kodak24", "ImageNet-Clean300", "MS-COCO-200"
SNR = (-2, 1, 4, 7, 10, 13, 18)
SHORT = (-2, 4, 10, 18)
RATES = (16, 32, 64, 96)
ORDERS = (2, 4, 6, 8)
MILESTONES = (1100, 2200, 4400, 6600)
# Use both matched parameter tiers. The optional extra DeepJSCC-Q+UCLR
# experiment is unnecessary for the two-tier design.
M1, M2, VQ, D16, D64, S16, S64, NO, ISO, FLOOR, HARD, SC = (
    "Ours_UCLR_N1", "Ours_UCLR_N2", "Swin_VQ_16QAM_UCLR_N1",
    "Swin_DeepJSCC_Q_16QAM", "Swin_DeepJSCC_Q_64QAM",
    "SwinJSCC_16QAM_Perc", "SwinJSCC_64QAM_Perc", "Ours_NoUCLR_33M",
    "Ours_IsoDecoder_36M_NoSigma", "Ours_UCLR_wo_BinFloor",
    "Ours_UCLR_HardML", "Ours_UCLR_N1_SCPBA",
)
FILES = {
    M1: "ours_uclr_n1", VQ: "vq_16qam_uclr_n1", D16: "deepjscc_q_16qam",
    D64: "deepjscc_q_64qam", S16: "swinjscc_16qam_perc", S64: "swinjscc_64qam_perc",
    NO: "ours_nouclr_33m", M2: "ours_uclr_n2", ISO: "ours_isodec_36m_nosigma",
    FLOOR: "ours_uclr_n1_wobinfloor", HARD: "ours_uclr_n1_hardml",
    SC: "ours_uclr_n1_scpba",
}
FIXED = {VQ: 4, D16: 4, D64: 6, S16: 4, S64: 6}


def setup():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or not sys.dont_write_bytecode:
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES=0 and python -B")
    for name, expected in (("HOME", "home"), ("CODEX_HOME", "codex"), ("TMPDIR", "tmp")):
        if os.environ[name] != "/root/.liulu-isolated/" + expected:
            raise RuntimeError(name)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)


def gpu_setup():
    assert torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(0.46, 0)
    print("GPU 0", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True)


def lock(name):
    handle = (OUT / (name + ".lock")).open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def data_audit():
    train, val = fc.load_imagenet_train_val()
    images, labels, ids, meta = clean.load_imagenet_clean300()
    original, targets, names = fc.load_imagenet_ext200(400)
    idx = meta["selected_orig400_indices"]
    assert len(set(ids)) == len(set(idx)) == len(images) == 300
    assert np.array_equal(images, original[idx]) and np.array_equal(labels, targets[idx])
    assert ids == [names[i] for i in idx]
    cal = np.load(fc.AUDIT_DIR / "inputs/calibration48.npz")
    pixels = cal["pixels"]
    if pixels.dtype != np.uint8:
        pixels = (pixels * 255).round().clip(0, 255).astype(np.uint8)
    if pixels.shape[-1] == 3:
        pixels = pixels.transpose(0, 3, 1, 2)
    assert train.shape == (15500, 3, 256, 256)
    assert len(val) == 500 and pixels.shape == (48, 3, 256, 256)
    digest = [clean._sha256_arr(x) for x in images]
    assert len(set(digest)) == 300
    cohort = {"ids": ids, "labels": labels.tolist(), "sha256": digest, "overlap": {}}
    for name, array in (("train", train), ("val", val), ("calibration", pixels)):
        hashes = [clean._sha256_arr(x) for x in array]
        overlap = len(set(hashes).intersection(digest))
        assert overlap == 0, (name, overlap)
        cohort["overlap"][name] = dict(count=len(array), sha256_overlap=overlap,
            ordered_hashes_sha256=hashlib.sha256("".join(hashes).encode()).hexdigest())
    if "ids" in cal:
        assert not set(map(str, cal["ids"])).intersection(ids)
    kn, ku, _ = fc.load_kodak24_fullres()
    cu, caps, cn = fc.load_coco256_val200()
    assert len(kn) == 24 and len(cu) == len(caps) == len(cn) == 200
    out = {CLEAN: cohort, KODAK: dict(zip(kn, map(clean._sha256_arr, ku))),
           COCO: dict(zip(cn, map(clean._sha256_arr, cu))),
           "captions_sha256": hashlib.sha256(json.dumps(caps).encode()).hexdigest()}
    save(out, OUT / "datasets.json")
    print("Verified original images, labels and SHA-256 disjointness", cohort["overlap"], flush=True)
    return out


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def path_for(name):
    return OUT / ("tccn_" + FILES[name] + ".pt")


def passes(name):
    return 2 if name == M2 else (0 if name in (NO, D16, D64, S16, S64) else 1)


def ste(hard, proxy):
    return hard.detach() + (proxy - proxy.detach())


def power_reg(dual, power):
    ex = power - TARGET
    with torch.no_grad():
        dual.add_(0.08 * ex.detach()).clamp_(0, 12)
    return 0.04 * (dual.detach().clone() * ex.relu() + 2.5 * ex.square()).mean()


class Nested(clean.SwinNQFlowClean):
    def _power_and_unif_reg(self, v, k4):
        # All nonconstant-power slices share the same dual penalty. No NQ KL.
        powers = []
        for j in (2, 3, 4):
            length = 1 << j
            qam = self.pam_pad[j - 1, k4 >> (4 - j)]
            soft = (2 * v - 1) * (length / math.sqrt(2 * (length**2 - 1) / 3))
            powers.append(ste(qam, soft).square().sum(-1).mean())
        return power_reg(self.dual_lambda, torch.stack(powers))


def make_model(name):
    clean.seed_everything(SEED)
    if name in FIXED:
        kind = "vq_16qam_flow" if name == VQ else f"fixed_{1 << FIXED[name]}qam"
        model = clean.CleanFixedOrVQCodec(kind, target_power=TARGET, device=DEV)
        if name == VQ:
            with torch.no_grad():
                model.vq_codebook.copy_(0.85 * model.gray_16qam)
        if name in (D16, D64):
            pts = torch.view_as_real(torch.from_numpy(fc.qam_constellation_3gpp(FIXED[name])[0]))
            model.register_buffer("constellation", pts.to(DEV))
    else:
        model = Nested(refiner_mode="none" if name == NO else "res_nofm",
                       demap_mode="hard_ml" if name == HARD else "soft",
                       enable_scpba=name == SC, target_power=TARGET, device=DEV)
    model.tag = name
    for k in RATES:
        model.register_buffer(f"ids{k}", torch.tensor(clean.CLEAN_TEMPLATES[k], device=DEV),
                              persistent=False)
    return model


def pack(u):
    """Strided spatial blocks as in the truth gate, including six frames on Kodak."""
    b, k, h, w = u.shape
    v = u.reshape(b, k//2, 2, h//4, 4, w//4, 4).permute(0, 3, 5, 1, 4, 6, 2)
    return v.reshape(b, 16, -1, 8*k, 2).transpose(1, 2).reshape(-1, 16, 8*k, 2)


def unpack(t, shape):
    b, k, h, w = shape
    v = t.reshape(b, -1, 16, 8*k, 2).transpose(1, 2)
    return v.reshape(b, h//4, w//4, k//2, 4, 4, 2).permute(0, 3, 6, 1, 4, 2, 5).reshape(shape)


def interleave(t):
    return t.reshape(len(t), -1, 16, 2).transpose(1, 2).contiguous()


def deinterleave(t):
    return t.transpose(1, 2).reshape(t.shape)


def encode(m, x, snr, k):
    z = fc.swin_encode_320(m.encoder, m.decoder, x, snr, max(k, 32))
    sel = z.index_select(1, getattr(m, f"ids{k}"))
    u = m.pre_res(sel) / clean.CLEAN_RATE_RMS[k]
    u = u * m.pre_scale[:, :k] + m.pre_bias[:, :k]
    return z, sel, u.float()


@torch.autocast("cuda", enabled=False)
def quantize(m, u, order, tau):
    """u is [frames,16,symbols per subband,2], order is bits per real coordinate."""
    name = m.tag
    aux = u.new_zeros(())
    if name in (D16, D64, VQ):
        z = u / 0.72
        if name == VQ:
            code, points = m.vq_codebook, m.gray_16qam
        else:
            z = z / z.square().sum(-1).mean((1, 2), keepdim=True).clamp_min(1e-8).sqrt()[..., None]
            code = points = m.constellation
        dist = (z.unsqueeze(-2) - code).square().sum(-1)
        idx = dist.argmin(-1)
        tx = points[idx]
        if m.training:
            w = torch.softmax(-(2.5 if name == VQ else tau) * dist, -1)
            tx = ste(tx, w @ points)
            if name == VQ:
                q = code[idx]
                aux = 0.10 * (F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach()))
            else:
                avg = w.mean((0, 1, 2)).clamp_min(1e-12)
                aux = 0.02 * (avg * (avg * len(points)).log()).sum()
    else:
        v = ((u.tanh() + 1) * 0.5).clamp(0, 1 - 1e-6)
        k4 = (16 * v).long()
        bits = order[..., None, None]
        index = k4 >> (4 - bits)
        is_fixed = name in FIXED
        tx = m.c_pam[index] if is_fixed else m.pam_pad[bits - 1, index]
        if m.training:
            length = 2.0 ** bits.float()
            tx = ste(tx, (2*v - 1) * length / (2 * (length.square()-1) / 3).sqrt())
            if not is_fixed:
                with torch.no_grad():
                    counts = v.new_zeros(16).scatter_add_(0, k4.flatten(), torch.ones_like(v).flatten())
                    for j in range(1, 5):
                        freq = counts.view(1 << j, -1).sum(1) + 1
                        m.ema_priors[j - 1, :1 << j].lerp_(freq / freq.sum(), 0.02)
                aux = m._power_and_unif_reg(v, k4)
    if m.training and name in FIXED:
        aux = aux + power_reg(m.dual_lambda, tx.square().sum(-1).mean())
    return tx, aux


@torch.autocast("cuda", enabled=False)
def demap(m, y, sig, order, ctrl=0):
    """RX only. No access to clean latents, TX permutations or TX orders."""
    s2 = sig[:, :, None, None]
    if m.tag in (D16, D64):
        return y, None, None
    if m.tag in (S16, S64):
        length = 1 << m.b_ord
        factor = math.sqrt(2 * (length**2 - 1) / 3) / length
        return torch.atanh((y * factor / (1 + s2)).clamp(-0.975, 0.975)) / 0.72, None, None
    if m.tag == VQ:
        dist = (y.unsqueeze(-2) - m.gray_16qam).square().sum(-1)
        p = torch.softmax(-dist / s2, -1)
        mu = p @ m.vq_codebook
        var = (p[..., None] * (m.vq_codebook - mu.unsqueeze(-2)).square()).sum(-2)
        return mu, (var + 1/48).sqrt(), None
    j = order - 1
    grid = m.pam_pad[j][:, :, None, None]
    centers = m.cube_pad[j][:, :, None, None]
    mask = m.valid_mask[j][:, :, None, None]
    prior = m.ema_priors[j].clamp_min(1e-5).log()[:, :, None, None]
    diff = (y[..., None] - grid).square()

    def posterior(noise):
        return torch.softmax((prior - diff / noise[..., None]).masked_fill(~mask, -1e9), -1)

    if m.demap_mode == "hard_ml":
        idx = diff.masked_fill(~mask, torch.inf).argmin(-1, keepdim=True)
        mu = centers.expand_as(diff).gather(-1, idx).squeeze(-1)
        var = entropy = torch.zeros_like(mu)
    else:
        p = posterior(s2)
        mu = (p * centers).sum(-1)
        var = (p * (centers - mu[..., None]).square()).sum(-1)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(-1) / (order[..., None, None] * math.log(2))
    if m.training:
        floor = 0.45 * m.delta_a[j].square()[:, :, None, None]
        mu = ste(mu, (posterior(torch.maximum(s2, floor)) * centers).sum(-1))
    if ctrl:
        mask_c = (torch.arange(y.shape[2], device=DEV) >= y.shape[2]-ctrl)[None, None, :, None]
        mu = mu.masked_fill(mask_c, 0)
        var = var.masked_fill(mask_c, 1/3)
        entropy = entropy.masked_fill(mask_c, 1)
    quant = 0 if m.tag == FLOOR else 1 / (3 * 4.0 ** order.float()[..., None, None])
    std = (var + quant + 1e-6).sqrt()
    if m.tag == ISO:
        std = torch.zeros_like(std)
        entropy = torch.zeros_like(entropy)
    inv = torch.atanh(mu.clamp(-0.975, 0.975)) / 0.72
    emb = m.order_emb(j)[:, :, None, None].expand(*mu.shape, 2)
    cf = torch.cat((torch.stack((mu, inv, std, entropy), -1), emb), -1)
    return m.coord_fuse(cf).squeeze(-1), std, mu


def restore(m, recovered, sigma, snr, spread, bps, dtype, audit):
    b, k, h, w = recovered.shape
    ids = getattr(m, f"ids{k}")
    mu = m.post_res(recovered.to(dtype) * clean.CLEAN_RATE_RMS[k])
    z = mu.new_zeros(b, 320, h, w).index_copy(1, ids, mu)
    if audit is not None:
        audit["mu_sel"] = mu.detach().float()
    if passes(m.tag):
        sigmap = torch.ones_like(z).index_copy(1, ids, sigma.to(z.dtype))
        if m.tag == ISO:
            sigmap = torch.zeros_like(z)
        active = torch.zeros_like(z).index_fill_(1, ids, 1)
        fading = float(spread is not None)
        cond = torch.stack((snr/15, sigma.mean((1, 2, 3)), snr.new_full((b,), k/96),
                            bps/8, snr.new_full((b,), fading),
                            torch.zeros_like(snr) if spread is None else spread), -1)
        if audit is not None:
            audit["flow_input"] = (z, sigmap, active, cond)
        z = m.flow.integrate_2step(z, sigmap, active, cond, steps=passes(m.tag))
    return fc.swin_decode_320(m.encoder, m.decoder, z, snr)


def noise_power(power, requested, matched):
    nominal = 10.0 ** (-requested / 10)
    return nominal * power.detach() if matched else nominal


def physical(tx, n0, g, true=None, estimate=None, eta=0.0):
    noise = torch.randn(tx.shape, device=DEV, generator=g) * (n0 * 0.5).sqrt()[:, None, None, None]
    if true is None:
        return tx + noise, n0[:, None].expand(-1, 16)
    h = estimate[:, :, None]
    p = estimate.abs().square().clamp_min(1e-5)
    rx = torch.view_as_complex(tx.contiguous()) * true[:, :, None] + torch.view_as_complex(noise)
    eq = rx * h.conj() / p[:, :, None]
    return torch.view_as_real(eq), (n0[:, None] + eta) / p


def order_mix(sb_snr, g):
    prob = sb_snr.new_tensor([0.15, 0.25, 0.28, 0.32])
    b = len(sb_snr)
    draw = torch.multinomial(prob, b * 17, replacement=True, generator=g).view(b, 17) + 1
    r = torch.rand(b, 1, device=DEV, generator=g)
    return torch.where(r < .45, draw[:, :1],
                       torch.where(r < .72, tb.choose_adaptive_qam_order(sb_snr) // 2, draw[:, 1:]))


def codec(m, x, snr, k, bits, g, *, h=None, layout="block", matched=True, tau=10, audit=None):
    """AWGN is one frame per image. The fading training crops each have 16 blocks."""
    b = len(x)
    db = x.new_full((b,), float(snr)) if not torch.is_tensor(snr) else snr
    sb = db[:, None].expand(b, 16)
    if h is not None:
        sb = sb + 10 * h.abs().square().clamp_min(1e-5).log10()
    mod = sb.mean(1)
    z, sel, u = encode(m, x, mod, k)
    frames = pack(u)
    # Kodak AWGN keeps one power and N0 per image, independent of orientation.
    iq = frames.reshape(b, 16, -1, 2)
    if layout == "sym":
        iq = interleave(iq)
    if m.tag in FIXED:
        bits = FIXED[m.tag]
    if bits == "mix":
        order = order_mix(sb, g)
    elif bits == "adaptive":
        order = tb.choose_adaptive_qam_order(sb) // 2
    else:
        order = torch.full((b, 16), bits//2, dtype=torch.long, device=DEV)
    tx, aux = quantize(m, iq, order, tau)
    p = tx.square().sum(-1).mean((1, 2))
    n0 = noise_power(p, db, matched)
    y, sig = physical(tx, n0, g, h, h)
    rec, std, mu = demap(m, y, sig, order)
    if m.training and m.tag == VQ:
        rec = ste(rec, .8 * rec + .2 * iq / .72)

    def inverse(t):
        if layout == "sym":
            t = deinterleave(t)
        return unpack(t.reshape_as(frames), u.shape)

    if audit is not None:
        audit.update(tx=tx, order=order, power=p, n0=n0, sel=sel.float(),
                     mu=mu, std=std, cube=iq.tanh(), layout=layout)
    spread = (sb.std(1)/10).clamp(0, 2) if h is not None else None
    img = restore(m, inverse(rec), None if std is None else inverse(std), mod, spread,
                  order.float().mean(1) * 2, z.dtype, audit)
    return img, aux, p.detach()


@torch.no_grad()
def convergence(model, kodak, lpips):
    model.eval()
    rows = {}
    for db in (4, 10):
        scores = []
        for seed in clean.KODAK_SEEDS_3:
            values = []
            for i, t in enumerate(kodak):
                x = t.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y, _, power = codec(model, x, db, 32, 4, gen(seed*100+i))
                y = y.float().clamp(0, 1)
                lp = lpips(2*y-1, 2*x-1).mean()
                values.append(torch.stack([fc.batch_psnr(y, x).mean(), lp, power.mean()]))
            scores.append(torch.stack(values))
        vals = torch.stack(scores).cpu().numpy()
        rows[str(db)] = {key: float(v) for key, v in zip(("psnr", "lpips", "power"), vals.mean((0, 1), dtype=np.float64))}
        rows[str(db)]["per_seed_per_image_psnr_lpips_power"] = vals.tolist()
    model.train()
    return rows


def training_id():
    # Evaluation code can evolve without invalidating completed training.
    prefix = Path(__file__).read_bytes().split(b"\n# END OF TRAINING CODE")[0]
    return dict(source=hashlib.sha256(prefix).hexdigest(), torch=str(torch.__version__),
                datasets=sha(OUT / "datasets.json"),
                **{Path(mod.__file__).name: sha(Path(mod.__file__)) for mod in (clean, fc, tb)})


def checked(name):
    file = path_for(name)
    info = json.loads(file.with_suffix(".json").read_text())
    assert info["name"] == name and info["identity"] == training_id()
    assert info["steps"] == (1500 if name == SC else STEPS)
    assert info["sha256"] == sha(file)
    if name == SC:
        assert info["warm_start_sha256"] == sha(path_for(M1))
    return info


def load_model(name):
    checked(name)
    m = make_model(name)
    m.load_state_dict(torch.load(path_for(name), map_location=DEV, weights_only=True), strict=True)
    return m.eval()


def schedule(n, stage2):
    rng = np.random.default_rng(SEED + int(stage2))
    # Stratified sampling without replacement gives exactly the requested split.
    ks = rng.permutation(np.repeat(RATES, [1188, 3432, 990, 990])) if not stage2 else np.full(n, 32)
    layouts = rng.permutation(np.repeat(["awgn", "sym", "block"], [3630, 1650, 1320])) if not stage2 else (
        rng.permutation(np.repeat(["awgn", "block"], [750, 750])))
    return ks, layouts, rng.integers(0, 15500, size=(n, 16)), rng.choice([3., 4., 4., 5., 6., 8.], n)


def train_one(name, images, kodak, lpips):
    final = path_for(name)
    if final.with_suffix(".json").exists():
        print("Reusing", name, checked(name)["sha256"], flush=True)
        return
    stage2 = name == SC
    model = make_model(name)
    n = 1500 if stage2 else STEPS
    info = dict(name=name, file=final.name, identity=training_id(), seed=SEED+int(stage2),
                parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                steps=n, batch=16, flow_steps=passes(name), convergence={}, trace=[])
    if stage2:
        info["warm_start_sha256"] = checked(M1)["sha256"]
        missing, extra = model.load_state_dict(torch.load(path_for(M1), map_location=DEV, weights_only=True), strict=False)
        assert not extra and all(k.startswith("sem_head.") or k in ("snr_table_grid", "d_post_table") for k in missing)
    groups = [[], [], []]
    for key, param in model.named_parameters():
        if param.requires_grad:
            groups[0 if key.startswith(("encoder.", "decoder.")) else 2 if key.startswith("sem_head.") else 1].append(param)
    lr = [1.8e-5, 1.2e-4, 6e-4] if stage2 else [3e-5, 2.2e-4]
    opt = torch.optim.AdamW([dict(params=params, lr=rate) for params, rate in zip(groups, lr)],
                            weight_decay=1e-4, fused=True)
    ks, layouts, ids, budgets = schedule(n, stage2)
    info["k_counts"] = dict(Counter(map(str, ks)))
    info["channel_counts"] = dict(Counter(map(str, layouts)))
    info["batch_indices_sha256"] = hashlib.sha256(ids.tobytes()).hexdigest()
    ids = torch.from_numpy(ids).to(DEV)
    state = final.with_suffix(".resume")
    start = 0
    clean.seed_everything(info["seed"])
    if state.exists():
        cache = torch.load(state, weights_only=True, map_location="cpu")
        assert cache["info"]["identity"] == training_id() and cache["info"]["name"] == name
        assert cache["info"].get("warm_start_sha256") == info.get("warm_start_sha256")
        model.load_state_dict(cache["weights"])
        opt.load_state_dict(cache["optim"])
        torch.set_rng_state(cache["cpu"])
        torch.cuda.set_rng_state(cache["gpu"])
        start, info = cache["step"], cache["info"]
        del cache
    model.train()
    print("Training", name, info["parameters"], start, "->", n, flush=True)
    tick = time.monotonic()
    stats = []
    params = [p for p in model.parameters() if p.requires_grad]
    for i in range(start, n):
        step = i + 1
        for group, initial in zip(opt.param_groups, lr):
            group["lr"] = 2e-6 + (initial - 2e-6) * (1 + math.cos(math.pi * i / (n-1))) / 2
        x = images.index_select(0, ids[i]).float().div_(255)
        g = gen(info["seed"] * 10000 + step)
        snr = torch.empty(16, device=DEV).uniform_(-3, 19, generator=g)
        layout = layouts[i]
        h = None if layout == "awgn" else tb.sample_16subband_multipath_h(16, DEV, g)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if stage2:
                budget = float(budgets[i])
                policy = "fixed_checkerboard" if budget == 8 else (
                    "joint_scpba_noisy_ctrl" if h is not None else "joint_scpba_noroute_noisy_ctrl")
                y, audit = model.forward_scpba_clean(x, snr, policy=policy, avg_bits_budget=budget,
                    subband_h_true=h, flow_steps=1, return_audit=True, generator=g)
                aux = audit["aux_loss"]
                power = x.new_tensor(audit["frame_powers"])
            else:
                y, aux, power = codec(model, x, snr, int(ks[i]), "mix", g, h=h,
                                      layout=layout, tau=2 + 8*i/(n-1))
            mse = F.mse_loss(y, x)
            lp = lpips(2*y.float()-1, 2*x-1).mean()
            loss = mse + .08 * lp + aux
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        stats.append(torch.stack([mse.detach(), lp.detach(), aux.detach(), power.mean(), norm.detach()]))
        if step in (1, 20) or step % 100 == 0 or step == n:
            means = torch.stack(stats).mean(0).cpu().tolist()
            if not np.isfinite(means).all():
                raise FloatingPointError((name, step, means))
            row = dict(zip(("mse", "lpips", "aux", "power", "grad_norm"), means))
            row.update(step=step, count=len(stats), lr=[q["lr"] for q in opt.param_groups])
            info["trace"].append(row)
            stats.clear()
            print(name, step, "/", n, row, f"{time.monotonic()-tick:.1f}s", flush=True)
        if step == n:
            save(model.state_dict(), final)
            info["sha256"] = sha(final)
        if name in (M1, VQ) and step in MILESTONES:
            info["convergence"][str(step)] = convergence(model, kodak, lpips)
            print("Kodak24", name, step, {db: row["psnr"] for db, row in info["convergence"][str(step)].items()}, flush=True)
        if step % 500 == 0 or (name in (M1, VQ) and step in MILESTONES):
            if step < n:
                save(dict(info=info, step=step, weights=model.state_dict(), optim=opt.state_dict(),
                          cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), state)
    save(info, final.with_suffix(".json"))
    checked(name)
    state.unlink(missing_ok=True)
    print("Saved and verified", final, info["sha256"], flush=True)


def run_training():
    with lock("training"):
        data_audit()
        if all(path_for(key).with_suffix(".json").exists() for key in FILES):
            for name in FILES:
                checked(name)
            return
        gpu_setup()
        training, _ = fc.load_imagenet_train_val()
        images = torch.from_numpy(np.array(training)).to(DEV)
        kodak = fc.load_kodak24_fullres()[2]
        lpips = fc.build_offline_lpips_loss(DEV)
        for name in FILES:
            train_one(name, images, kodak, lpips)
            torch.cuda.empty_cache()
        print("Training complete", flush=True)


# END OF TRAINING CODE

FULL = "Full-Res BPG + 5G NR LDPC"
ADAPT = "Adaptive-Scale BPG + 5G NR LDPC"
ANALOG, ADJ = "Official Analog SwinJSCC", "ADJSCC"
BPG = fc.MB_RUNTIME / "bpg-tools"
BENV = dict(os.environ, LD_LIBRARY_PATH=str(BPG / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
QPS = tuple(range(51, -1, -1))
SCALES = (1, 2, 4)
SEEDS = {KODAK: clean.KODAK_SEEDS_3, CLEAN: (8101,), COCO: (8101,)}
NIMG = {KODAK: 24, CLEAN: 300, COCO: 200}


def get_images(ds):
    if ds == KODAK:
        return fc.load_kodak24_fullres()[1]
    if ds == COCO:
        return fc.load_coco256_val200()[0]
    return clean.load_imagenet_clean300()[0]


def bpg_call(command, args):
    subprocess.run([str(BPG / "bin" / command), *map(str, args)], check=True,
                   env=BENV, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def compress(src, q):
    dst = src.with_suffix(f".q{q}.bpg")
    bpg_call("bpgenc", ["-q", q, "-m", 1, "-f", "420", "-e", "jctvc", "-o", dst, src])
    blob = dst.read_bytes()
    dst.unlink()
    assert blob[:4] == b"BPG\xfb"
    return blob


def encode_ladder(arr, scale, pool=None):
    with tempfile.TemporaryDirectory(prefix="routeb_bpg_") as tmp:
        src = Path(tmp) / "source.png"
        im = Image.fromarray(arr.transpose(1, 2, 0))
        if scale != 1:
            im = im.resize((im.width//scale, im.height//scale), Image.Resampling.BICUBIC)
        im.save(src)
        if pool is None:
            return {q: compress(src, q) for q in QPS}
        return dict(zip(QPS, pool.map(lambda q: compress(src, q), QPS)))


def ladder_path(arr, scale):
    return OUT / "bpg" / f"{clean._sha256_arr(arr)}_d{scale}.pt"


def get_ladder(arr, scale):
    path = ladder_path(arr, scale)
    if not path.exists():
        save(encode_ladder(arr, scale), path)
    result = torch.load(path, map_location="cpu", weights_only=True)
    assert set(result) == set(QPS) and all(v.startswith(b"BPG\xfb") for v in result.values())
    return result


def prepare_bpg():
    with lock("bpg"):
        for ds in (CLEAN, KODAK, COCO):
            imgs = get_images(ds)
            with ThreadPoolExecutor(12) as pool:
                def build(row):
                    i, scale = row
                    lad = get_ladder(imgs[i], scale)
                    return dict(image=i, downsample=scale, sizes_bytes=[len(lad[q]) for q in QPS],
                                sha256=sha(ladder_path(imgs[i], scale)))
                tasks = [(i, scale) for i in range(len(imgs)) for scale in SCALES]
                manifest = []
                for index, result in enumerate(pool.map(build, tasks), 1):
                    manifest.append(result)
                    if index % 30 == 0 or index == len(tasks):
                        print("BPG", ds, index, "/", len(tasks), flush=True)
                save(manifest, OUT / "bpg" / f"{ds}.json")


def choose_stream(ladders, cap, adaptive):
    # Preserve full resolution whenever QP 51 fits. Otherwise maximize actual
    # stream size over feasible scales, breaking ties towards higher resolution.
    candidates = SCALES if adaptive and 8*len(ladders[1][51]) > cap else (1,)
    feasible = [(len(blob)*8, -div, -q, blob) for div in candidates
                for q, blob in ladders[div].items() if len(blob)*8 <= cap]
    if not feasible:
        return None
    bits, neg_div, neg_q, blob = max(feasible)
    return -neg_div, -neg_q, blob


def decode_received(blob, shape):
    with tempfile.TemporaryDirectory(prefix="routeb_rx_") as tmp:
        path = Path(tmp) / "received.bpg"
        path.write_bytes(blob)
        dst = path.with_suffix(".png")
        bpg_call("bpgdec", ["-o", dst, path])
        with Image.open(dst) as raw:
            im = raw.convert("RGB")
        if im.size != (shape[2], shape[1]):
            im = im.resize((shape[2], shape[1]), Image.Resampling.BICUBIC)
        return np.array(im).transpose(2, 0, 1).copy()


def bpg_channel(word, ntb, choice, shape, db, seed, matched=True):
    # Use actual decoder bits. The BPG header carries dimensions. Decode the
    # entire allocated TB frame (including random fill), with no oracle length.
    if choice is None:
        return None, dict(source_outage=True, crc_fail=False, n_bad=0, ntb=0)
    div, q, blob = choice
    bits = np.unpackbits(np.frombuffer(blob, np.uint8))
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, size=(ntb, word.A), dtype=np.uint8)
    data.reshape(-1)[:len(bits)] = bits
    tx = word.encode_and_modulate(data).T.reshape(-1)
    p = float(np.mean(np.abs(tx.astype(np.complex128))**2))
    n0 = (p if matched else 1.0) * 10**(-db/10)
    noise = (rng.normal(size=tx.shape) + 1j*rng.normal(size=tx.shape)) * math.sqrt(n0/2)
    y = (tx + noise).astype(np.complex64).reshape(1024, ntb).T
    decoded, good = word.demap_and_decode(y, np.full(y.shape, n0, np.float32))
    row = dict(source_outage=False, crc_fail=good < ntb, n_bad=ntb-good, ntb=ntb, qp=q,
               scale=1/div, source_bits=len(bits), power=p, n0=n0,
               max_grid_dist=float(np.max(np.min(np.abs(tx[:, None] - word.const), axis=1))))
    if good != ntb:
        return None, row
    received = np.packbits(decoded).tobytes()
    rec = decode_received(received, shape)
    # Measurement only, the RX has already decoded the received bytes.
    row["undetected_payload_error"] = not np.array_equal(decoded, data)
    return rec, row


def timing(values):
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                n=len(values), samples_ms=values)


def bpg_latency(engine):
    """BPG runs on CPU including source rate search, encoding, channel and decoding."""
    arr = get_images(CLEAN)[0]
    db = 10
    times = []
    with ThreadPoolExecutor(12) as pool:
        for i in range(55):
            start = time.perf_counter()
            word = engine.codecs[engine.select_mcs_miesm(10**(db/10))]
            cap = 4 * word.A
            ladders = {1: encode_ladder(arr, 1, pool)}
            if 8*len(ladders[1][51]) > cap:
                for div in (2, 4):
                    ladders[div] = encode_ladder(arr, div, pool)
            choice = choose_stream(ladders, cap, True)
            rec, _ = bpg_channel(word, 4, choice, arr.shape, db, 84000+i)
            elapsed = (time.perf_counter()-start) * 1000
            if i >= 5:
                times.append(elapsed)
    out = dict(**timing(times), warmup=5, device="CPU", rate_search="12 threads, exhaustive QP, no cache",
               snr_db=db, source="Clean300[0]", k=32)
    save(out, OUT / "bpg_latency.json")
    return out


def channel_cases(ds):
    for db in (SHORT if ds == COCO else SNR):
        for matched in ([True, False] if db in SHORT and ds != COCO else [True]):
            yield 32, db, matched
    if ds != COCO:
        for k in (16, 64, 96):
            for db in (4, 10):
                yield k, db, True


def nr_file(ds, idx):
    return OUT / "ldpc" / ds / f"{idx:03d}.pt"


def channel_key(seed, k, db, matched, name):
    return f"{seed}_{k}_{db}_{int(matched)}_{name}"


def bpg_image(ds, idx, arr, engine):
    file = nr_file(ds, idx)
    if file.exists():
        return
    ladders = {div: get_ladder(arr, div) for div in SCALES}
    results = {}
    for k, db, matched in channel_cases(ds):
        word = engine.codecs[engine.select_mcs_miesm(10**(db/10))]
        ntb = arr.shape[-1]*arr.shape[-2]*k // (512*1024)
        cap = word.A * ntb
        for seed in SEEDS[ds]:
            previous = {}
            for name in ((FULL, ADAPT) if k == 32 else (ADAPT,)):
                choice = choose_stream(ladders, cap, name == ADAPT)
                if choice not in previous:
                    rec, row = bpg_channel(word, ntb, choice, arr.shape, db, seed*1000+idx, matched)
                    row.update(cap_bits=cap, mcs=int(word.mcs), full_qp51_bits=8*len(ladders[1][51]),
                               quarter_min_bits=8*min(map(len, ladders[4].values())))
                    previous[choice] = (None if rec is None else torch.from_numpy(rec), row)
                results[channel_key(seed, k, db, matched, name)] = previous[choice]
    save(dict(source=clean._sha256_arr(arr), rows=results), file)


def prepare_channels():
    with lock("ldpc"):
        engine = fc.Authentic5GNRLDPCEngine()
        if not (OUT / "bpg_latency.json").exists():
            print("CPU BPG + LDPC latency", bpg_latency(engine)["median_ms"], flush=True)
        for ds in NIMG:
            imgs = get_images(ds)
            for idx, arr in enumerate(imgs):
                bpg_image(ds, idx, arr, engine)
                if (idx+1) % 10 == 0 or idx+1 == len(imgs):
                    print("LDPC", ds, idx+1, "/", len(imgs), flush=True)


BLOCK, SYM, HLP = "A_BlockUnif_16Q", "A_SymInterleave_16Q", "A_ChanHLP_16Q"
AMC, B0 = "B_ChanAMC_NoisyRM14", "B_ChanAMC_0PunctDiag"
EP, IDEAL = "Ep_SpatialVar45b_NoisyRM14", "Ep_SpatialVar45b_IdealCtrl"
DP, MIXED, PREFIX = "Dp_LearnedSemHead45b_NoisyRM14", "E_SpatialVar80b_Mixed_NoisyRM14", "F_PrefixOnly_NoRoute"
REF64, REF256 = "Ref_SymInterleave_64Q", "Ref_SymInterleave_256Q"
VQB, VQS, DSYM = VQ+"_Block", VQ+"_SymInterleave", D16+"_SymInterleave"
POLICIES = (VQB, VQS, DSYM, BLOCK, SYM, HLP, AMC, B0, EP, IDEAL, DP, MIXED, PREFIX, REF64, REF256)
SLOTS = {AMC: 4, PREFIX: 4, EP: 5, IDEAL: 5, DP: 5, MIXED: 8}
CSI_DB = ("Perfect", -25, -20, -15, -10)
PROFILES = ("4-Tap", "TDL-C", "TDL-A")
# 3GPP TR 38.901 V19.3.0, Tables 7.7.2-1 and 7.7.2-3. Use fractional
# delay steering (300 ns RMS, 16 subband centers, 1 MHz spacing).
STANDARD = "https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.03.00_60/tr_138901v190300p.pdf#page=92"
TDL = {
    "TDL-A": (
        [0, .3819, .4025, .5868, .4610, .5375, .6708, .5750, .7618, 1.5375, 1.8978, 2.2242,
         2.1718, 2.4942, 2.5119, 3.0582, 4.0810, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586],
        [-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7, -12.4, -15.2,
         -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7]),
    "TDL-C": (
        [0, .2099, .2219, .2329, .2176, .6366, .6448, .6560, .6584, .7935, .8213, .9336, 1.2285,
         1.3083, 2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523],
        [-4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9, -7.4, -7.1, -10.7, -11.1, -5.1, -6.8,
         -8.7, -13.2, -13.9, -13.9, -15.8, -17.1, -16, -15.7, -21.6, -22.8]),
}


def fading(n, profile, g):
    if profile == "4-Tap":
        power = torch.tensor([.52, .26, .14, .08], device=DEV)
        delay = torch.arange(4, device=DEV) / 16
    else:
        tau, db = TDL[profile]
        power = torch.softmax(torch.tensor(db, device=DEV) * (math.log(10)/10), 0)
        delay = torch.tensor(tau, device=DEV) * 300e-9 * 1e6
    phase = (-2*math.pi) * torch.arange(16, device=DEV)[:, None] * delay
    response = torch.polar(torch.ones_like(phase), phase) * power.sqrt()
    taps = torch.randn((n, len(power)), dtype=torch.complex64, generator=g, device=DEV)
    return taps @ response.T


def csi(n, profile, seed, nmse, fdd):
    # A unitary rotation keeps the same true channel across every NMSE.
    # h_hat=(1-eta)h+sqrt(eta(1-eta))z and h-h_hat are independent Gaussian.
    g = gen(seed + 10000000)
    h = fading(n, profile, g)
    eta = 0.0 if nmse == "Perfect" else 10**(nmse/10)
    rx = (1-eta)*h + math.sqrt(eta*(1-eta))*fading(n, profile, g)
    tx = rx
    if fdd:
        tx = rx + 10**(-15/20) * torch.randn(rx.shape, dtype=rx.dtype, generator=g, device=DEV)
    return h, rx, tx, eta


def gather_slots(t, perm):
    return t.gather(1, perm[:, :, None, None].expand_as(t))


def channel_pair(t):
    return t.reshape(-1, 16, 16, 16, 2).transpose(1, 2).reshape_as(t)


def spatial_weights(m, z, u, policy):
    b, _, h, w = u.shape
    if policy in (DP, PREFIX):
        wgt = m.sem_head(z)
    else:
        blocks = u.reshape(b, 32, h//4, 4, w//4, 4)
        wgt = (blocks - blocks.mean((3, 5), keepdim=True)).square().mean((1, 3, 5)).clamp_min(1e-5)
        wgt = (wgt / wgt.mean((1, 2), keepdim=True)).clamp(.1, 8)
    return wgt.reshape(b, 16, -1).transpose(1, 2).reshape(-1, 16)


def bits_for_policy(policy):
    return {REF64: 6, REF256: 8}.get(policy, 4)


def bps_for_policy(policy):
    return bits_for_policy(policy) - SLOTS.get(policy, 0)/128


def mp_codec(m, x, db, profile, policy, seed, nmse="Perfect", fdd=False, audit=None):
    b = len(x)
    nf = b*x.shape[-2]*x.shape[-1]//65536
    true, rx, tx, eta = csi(nf, profile, seed, nmse, fdd)
    nominal = 10**(-db/10)
    tx_sb = 10 * (tx.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()
    rx_sb = 10 * (rx.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()
    tx_db = tx_sb.reshape(b, -1).mean(1)
    rx_db = rx_sb.reshape(b, -1).mean(1)
    spread = (rx_sb.reshape(b, -1).std(1)/10).clamp(0, 2)
    z, _, u = encode(m, x, tx_db, 32)
    iq = pack(u)
    ctrl = SLOTS.get(policy, 0)
    ndata = 256 - ctrl
    perm = torch.arange(16, device=DEV).expand(nf, -1)
    weights = torch.ones_like(tx_sb)
    interleaved = policy in (SYM, VQS, DSYM, REF64, REF256)
    if interleaved:
        iq = interleave(iq)
    elif policy == HLP:
        iq = channel_pair(iq)
        perm = tx_sb.argsort(descending=True).argsort()
    elif policy in (EP, IDEAL, DP, MIXED, PREFIX):
        weights = spatial_weights(m, z, u, policy)
        if policy != PREFIX:
            perm = torch.zeros_like(perm).scatter_(1, tx_sb.argsort(descending=True),
                                                  weights.argsort(descending=True))
    if policy in (AMC, B0, MIXED, PREFIX):
        order = m._allocate_convex_topk(tx_sb, weights.gather(1, perm), 4., ctrl)[0]
    else:
        order = torch.full_like(perm, bits_for_policy(policy)//2)
    tx_iq, _ = quantize(m, gather_slots(iq, perm), order, 10)
    data = tx_iq[:, :, :ndata]
    power = (data.square().sum((1, 2, 3)) + 16*ctrl)/4096
    n0 = power * nominal
    # Generate all 4096 noise draws to keep the same noise on common slots.
    # Punctured data positions are erased below. Control has a separate RNG.
    y, sig = physical(tx_iq, n0, gen(seed), true, rx, eta)
    errors = 0
    if ctrl and policy != IDEAL:
        with torch.autocast("cuda", enabled=False):
            rx_perm, rx_order, errors, total = clean.transmit_control_header_rm14(
                perm, order, true, rx, n0[:, None], send_perm=policy in (EP, DP, MIXED),
                perm_only=policy in (EP, DP), generator=gen(seed + 20000000))
        assert total == nf
    elif policy == IDEAL:
        rx_perm, rx_order = perm, torch.full_like(perm, 2)
    else:
        rx_perm = torch.arange(16, device=DEV).expand(nf, -1)
        if policy == HLP:
            rx_perm = rx_sb.argsort(descending=True).argsort()
        if policy == B0:
            rx_order = m._allocate_convex_topk(rx_sb, torch.ones_like(rx_sb), 4., 0)[0]
        else:
            rx_order = torch.full_like(rx_perm, bits_for_policy(policy)//2)
    recovered, sigma, _ = demap(m, y, sig, rx_order, ctrl)

    def inverse(t):
        field = gather_slots(t, rx_perm.argsort())
        if interleaved:
            field = deinterleave(field)
        elif policy == HLP:
            field = channel_pair(field)
        return unpack(field, u.shape)

    bps = (2*ndata*rx_order.sum(1) + 32*ctrl).float().reshape(b, -1).mean(1)/4096
    if audit is not None:
        audit.update(tx=data, order=order, power=power, n0=n0, errors=errors,
                     ctrl=ctrl, frames=nf, weights=weights, perm=perm, gains=true.abs().square(),
                     billed=(2*ndata*order.sum(1) + 32*ctrl).float()/4096)
    return restore(m, inverse(recovered), None if sigma is None else inverse(sigma),
                   rx_db, spread, bps, z.dtype, None)


@torch.no_grad()
def csi_audit():
    table = {}
    for profile in PROFILES:
        for nmse in CSI_DB:
            h, rx, tx, eta = csi(32768, profile, 7403, nmse, True)
            err = h - rx
            power = h.abs().square().mean().item()
            observed = err.abs().square().mean().item() / power
            orth = (rx.conj()*err).mean().abs().item()
            feedback = (tx-rx).abs().square().mean().item()
            assert abs(power-1) < .025 and abs(observed-eta) < .0025 and orth < .005
            assert abs(feedback-10**(-1.5)) < .001
            table.setdefault(profile, {})[str(nmse)] = dict(n=32768, E_h2=power,
                nmse=observed, abs_cross_moment=orth, feedback_power=feedback)
    return table


def grid_distance(tx, order):
    # Reconstruct each standard PAM lattice independently from its order.
    grid = torch.full((4, 16), torch.inf, device=tx.device)
    for j in range(1, 5):
        length = 1 << j
        values = (2*np.arange(length)+1-length)/math.sqrt(2*(length**2-1)/3)
        grid[j-1, :length] = torch.as_tensor(values, device=tx.device, dtype=torch.float32)
    return (tx[..., None] - grid[order-1][:, :, None, None]).abs().amin(-1).amax()


def power_summary(power, n0, distance, db, matched):
    if not len(power):
        return dict(frames=0)
    p = np.asarray(power, dtype=np.float64)
    assert p.min() > 0 and distance == 0.0
    delta = np.abs(10*np.log10(p/np.asarray(n0, dtype=np.float64)) - db)
    if matched:
        assert delta.max() < 5e-5, delta.max()
    return dict(frames=len(p), mean=float(p.mean()), p95=float(np.percentile(p, 95)),
                p99=float(np.percentile(p, 99)), max=float(p.max()), max_grid_dist=distance,
                max_abs_esn0_error_db=float(delta.max()), fraction_above_one=float((p>1).mean()))


def control_summary(errors, count, policy):
    from scipy.stats import beta
    upper = 1. if errors == count else float(beta.ppf(.95, errors+1, count-errors))
    return dict(errors=errors, frames=count, fer=errors/count, cp95_upper_one_sided=upper,
                cp95_upper_two_sided=1. if errors == count else float(beta.ppf(.975, errors+1, count-errors)),
                ideal_by_construction=policy == IDEAL, reserved_slots=16*SLOTS[policy],
                header_symbols={5: 72, 4: 64, 8: 128}[SLOTS[policy]])


def bpg_summary(rows, name):
    n = len(rows)
    num_src = sum(row["source_outage"] for row in rows)
    num_crc = sum(row["crc_fail"] for row in rows)
    assert all(not row.get("undetected_payload_error") for row in rows)
    assert all(row.get("source_bits", 0) <= row["cap_bits"] for row in rows)
    out = dict(frames=n, src_over_budget_pct=100*num_src/n, ldpc_crc_fail_pct=100*num_crc/n,
               outage_pct=100*(num_src+num_crc)/n, mcs=rows[0]["mcs"], capacity_bits=rows[0]["cap_bits"],
               tb_bler=sum(row["n_bad"] for row in rows)/max(1, sum(row["ntb"] for row in rows)),
               scale_counts=dict(Counter(str(row.get("scale", "outage")) for row in rows)))
    if name == ADAPT:
        out["min_quarter_res_over_budget_pct"] = 100*sum(row["quarter_min_bits"] > row["cap_bits"] for row in rows)/n
        out["full_qp51_over_budget_pct"] = 100*sum(row["full_qp51_bits"] > row["cap_bits"] for row in rows)/n
        assert all(not r["source_outage"] or r["quarter_min_bits"] > r["cap_bits"] for r in rows)
    return out


def model_for_policy(p):
    return VQ if p in (VQB, VQS) else D16 if p == DSYM else SC


def nr_frames(ds, images):
    raw = []
    for i, arr in enumerate(images):
        data = torch.load(nr_file(ds, i), map_location="cpu", weights_only=True)
        assert data["source"] == clean._sha256_arr(arr)
        raw.append(data["rows"])
    return raw


def readable_id(key):
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


class Bench:
    def __init__(self):
        self.models = {}
        self.datasets = {}
        self.bpg = {}
        self.records = {}
        self.lineage = {}
        self.evaluator = fc.FormalMetricEvaluator(DEV)
        self.protocol = hashlib.sha256(Path(__file__).read_bytes().split(b"\n# TABLE ASSEMBLY")[0]).hexdigest()
        self.dataset_id = sha(OUT / "datasets.json")

    def model(self, name):
        if name not in self.models:
            if name == ANALOG:
                self.models[name] = fc.build_official_swinjscc(device=DEV).eval()
            elif name == ADJ:
                checkpoint = fc.FORMAL_ROOT / "trackB_formal/ckpts/adjscc_256.pt"
                adj = tb.ADJSCCModel().to(DEV)
                adj.load_state_dict(torch.load(checkpoint, map_location=DEV, weights_only=True))
                self.models[name] = adj.eval()
            else:
                self.models[name] = load_model(name)
        return self.models[name]

    @torch.no_grad()
    def dataset(self, ds):
        if ds not in self.datasets:
            arr = get_images(ds)
            labels = clean.load_imagenet_clean300()[1] if ds == CLEAN else None
            captions = fc.load_coco256_val200()[1] if ds == COCO else None
            refs = self.evaluator.precompute_references(arr, gt_labels=labels, captions=captions)
            if ds == KODAK:
                targets = [torch.from_numpy(a).unsqueeze(0).float()/255 for a in arr]
            else:
                targets = torch.from_numpy(arr).float()/255
            # Unlabelled sets get prediction consistency with the source.
            # These metrics are never reported as true ImageNet accuracies.
            if labels is None:
                batches = targets if ds == KODAK else targets.split(25)
                logits = [self.evaluator.extract_foundation(x.to(DEV))[2] for x in batches]
                refs["gt_labels"] = torch.cat(logits).argmax(1)
            self.datasets[ds] = arr, targets, refs
        return self.datasets[ds]

    def lineage_id(self, name):
        if name not in self.lineage:
            if name in FILES:
                value = checked(name)["sha256"]
            elif name == ANALOG:
                local = fc.ASSET_LOCAL / fc.SWIN_CKPT.name
                value = sha(local if local.exists() else fc.SWIN_CKPT)
            elif name == ADJ:
                value = sha(fc.FORMAL_ROOT / "trackB_formal/ckpts/adjscc_256.pt")
            else:
                value = sha(BPG / "bin/bpgenc") + sha(fc.Authentic5GNRLDPCEngine._ensure_nr_decode_so())
            self.lineage[name] = value
        return self.lineage[name]

    @torch.no_grad()
    def run(self, ds, name, db, k=32, bits=4, matched=True, profile=None, policy=None,
            nmse="Perfect", fdd=False):
        bits = FIXED.get(name, bits)
        key = dict(dataset=ds, model=name, k=k, snr_db=db, matched=matched, profile=profile,
                   policy=policy, bits_per_symbol=bps_for_policy(policy) if policy else (
                       None if name in (ADAPT, FULL, ANALOG, ADJ) else bits),
                   csi_nmse_db=nmse, fdd=fdd, lineage=self.lineage_id(name),
                   protocol=self.protocol, inputs=self.dataset_id)
        rid = readable_id(key)
        if rid in self.records:
            return self.records[rid]
        cache = OUT / "cells" / f"{rid}.json"
        if cache.exists():
            record = json.loads(cache.read_text())
            assert record["key"] == key
            self.records[rid] = record
            return record
        t0 = time.monotonic()
        arr, targets, refs = self.dataset(ds)
        is_nr = name in (FULL, ADAPT)
        if is_nr:
            if ds not in self.bpg:
                self.bpg[ds] = nr_frames(ds, arr)
        else:
            m = self.model(name)
        n = len(arr)
        powers, n0s, distances, nr_rows, errors, seed_rows, roi = [], [], [], [], 0, [], []
        for seed in SEEDS[ds]:
            results = []
            batches = targets if ds == KODAK else targets.split(25)
            offset = 0
            for xb in batches:
                x = xb.to(DEV)
                seed_i = seed*100 + offset if ds == KODAK else seed+offset
                g = gen(seed_i)
                if is_nr:
                    recs = []
                    for i in range(offset, offset+len(x)):
                        img, nr = self.bpg[ds][i][channel_key(seed, k, db, matched, name)]
                        nr_rows.append(nr)
                        recs.append(torch.full_like(xb[0], .5) if img is None else img.float()/255)
                    y = torch.stack(recs)
                elif name in (ANALOG, ADJ):
                    fn = fc.eval_official_swinjscc_analog if name == ANALOG else tb.ADJSCCModel.forward_channel
                    y = fn(m, x, db, rate_k=k, generator=g)
                else:
                    a = {}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if policy:
                            y = mp_codec(m, x, db, profile, policy, seed_i, nmse, fdd, a)
                        else:
                            y, _, _ = codec(m, x, db, k, bits, g, matched=matched, audit=a)
                    powers.append(a["power"])
                    n0s.append(a["n0"])
                    distances.append(grid_distance(a["tx"], a["order"]))
                    if policy:
                        assert bool((a["billed"] == bps_for_policy(policy)).all())
                        errors += a["errors"]
                        if ds == KODAK and offset == 22 and profile == "TDL-C" and db == 8 and (
                                policy in (BLOCK, SYM, AMC, EP)) and nmse == "Perfect" and not fdd:
                            yr = y.float().clamp(0, 1)[:, :, 188:324, 120:324]
                            xr = x[:, :, 188:324, 120:324]
                            roi.append(dict(seed=seed_i, psnr=float(fc.batch_psnr(yr, xr).item()),
                                lpips=float(self.evaluator.lpips_net(2*yr-1, 2*xr-1).mean().item()),
                                full_psnr=float(fc.batch_psnr(y.float().clamp(0, 1), x).item()),
                                order_bits=(2*a["order"]).tolist(), slot_to_block=a["perm"].tolist(),
                                power=a["power"].tolist(), gain=a["gains"].tolist(),
                                weights=a["weights"].tolist(), header_errors=a["errors"]))
                    del a
                results.append(y.float().clamp(0, 1).cpu())
                offset += len(x)
            assert offset == n
            ev = self.evaluator.evaluate_dataset(results if ds == KODAK else torch.cat(results), targets, refs)
            vals = ev["per_sample"]
            if ds != CLEAN:
                vals["top1_agreement"] = vals.pop("top1")
                vals["top5_source_top1_inclusion"] = vals.pop("top5")
            seed_rows.append(vals)
        per = {metric: np.mean([row[metric] for row in seed_rows], axis=0).tolist() for metric in seed_rows[0]}
        record = dict(key=key, id=rid, means={met: float(np.mean(v)) for met, v in per.items()},
                      per_sample=per, per_seed=seed_rows, seeds=SEEDS[ds])
        if roi:
            record["kodim23"] = roi
        if is_nr:
            record["nr"] = bpg_summary(nr_rows, name)
            record["transport_frames"] = nr_rows
            p = [r["power"] for r in nr_rows if "power" in r]
            n0 = [r["n0"] for r in nr_rows if "power" in r]
            dist = max(r.get("max_grid_dist", 0.) for r in nr_rows)
            record["power"] = power_summary(p, n0, dist, db, matched)
        elif powers:
            p, n0 = torch.cat(powers).tolist(), torch.cat(n0s).tolist()
            record["power"] = power_summary(p, n0, float(torch.stack(distances).max()), db, matched)
            record["frame_power"], record["n0"] = p, n0
            if policy in SLOTS:
                record["control"] = control_summary(errors, len(p), policy)
        elif name in (ANALOG, ADJ):
            record["power"] = {"normalization": "continuous per-image unit complex energy in official helper"}
        save(record, cache)
        self.records[rid] = record
        print("Cell", len(self.records), ds, policy or name, k, bits, db, profile, nmse, fdd,
              f"PSNR={record['means']['psnr']:.4f}", f"{time.monotonic()-t0:.1f}s", flush=True)
        return record


@torch.no_grad()
def rank_audit(bench):
    from scipy.stats import linregress, spearmanr
    model = bench.model(M1)
    _, xs, _ = bench.dataset(CLEAN)
    points = []
    for i, x in enumerate(xs.split(25)):
        a = {}
        g = gen(20261288 + 25*i)
        h = fading(len(x), "4-Tap", g)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            codec(model, x.to(DEV), 8, 32, "adaptive", g, h=h, audit=a)
        sq = (a["cube"] - a["mu"]).square()
        err_z = pack(a["sel"] - a["mu_sel"]).square()
        points.append(torch.stack([a["std"].square(), sq, err_z], -1).mean((2, 3)))
    data = torch.cat(points).cpu().double().numpy()
    assert data.shape == (300, 16, 3)
    out = dict(n_images=len(data), condition="4-Tap, 8 dB, k32, shared CSI adaptive order, pre-UCLR",
               regression="empirical RMSE = slope * RMS(sigma_tot) + intercept",
               raw_swin_units_per_normalized_unit=clean.CLEAN_RATE_RMS[32])
    for scale, array in (("image_subband", data.reshape(-1, 3)), ("image", data.mean(1))):
        pred, cube, swin = np.sqrt(array).T
        out[scale] = {}
        for name, obs in (("quantizer", cube), ("swin_32ch", swin),
                          ("swin_32ch_normalized", swin/clean.CLEAN_RATE_RMS[32])):
            fit = linregress(pred, obs)
            bins = [dict(n=len(ix), rms_sigma=float(np.sqrt(np.mean(pred[ix]**2))),
                         rmse=float(np.sqrt(np.mean(obs[ix]**2))))
                    for ix in np.array_split(np.argsort(pred), 8)]
            out[scale][name] = dict(pearson=float(fit.rvalue), spearman=float(spearmanr(pred, obs).statistic),
                slope=float(fit.slope), intercept=float(fit.intercept), n=len(pred), bins=bins)
    save(torch.from_numpy(data), OUT / "rank_audit_squared_errors.pt")
    return out


@torch.no_grad()
def latencies(bench):
    x = bench.dataset(CLEAN)[1][:1].to(DEV)
    out = {}
    for name in (NO, M1, M2, SC, VQ, D16):
        m = bench.model(name)
        g = gen(63000)

        def e2e():
            if name == SC:
                return mp_codec(m, x, 8, "TDL-C", EP, int(torch.randint(1, 10000000, ()).item()))
            return codec(m, x, 10, 32, 4, g)[0]

        def measure(fn):
            samples = []
            for i in range(60):
                torch.cuda.synchronize(DEV)
                start = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fn()
                torch.cuda.synchronize(DEV)
                if i >= 10:
                    samples.append(1000*(time.perf_counter()-start))
            return dict(**timing(samples), warmup=10, device=torch.cuda.get_device_name(0),
                        channel="TDL-C 8 dB" if name == SC else "AWGN 10 dB", k=32)
        out[EP if name == SC else name] = measure(e2e)
        if name == M1:
            audit = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                codec(m, x, 10, 32, 4, g, audit=audit)
            out["UCLR_N1_module"] = measure(lambda: m.flow.integrate_2step(*audit["flow_input"], steps=1))
    out[ADAPT] = json.loads((OUT / "bpg_latency.json").read_text())
    return out


# TABLE ASSEMBLY
MOD = {2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}
ISO_BITS = {16384: [(64, 2), (32, 4), (16, 8)], 24576: [(96, 2), (32, 6)],
            32768: [(64, 4), (32, 8)]}
ABLATIONS = (M1, M2, ISO, FLOOR, NO, HARD)
MAIN = [(M1, b) for b in ORDERS] + list(FIXED.items()) + [(NO, b) for b in (4, 6, 8)] + [
        (FULL, 4), (ADAPT, 4), (ANALOG, 4), (ADJ, 4)]
MULTI = [(M1, 4), (M1, 8), (VQ, 4), (D16, 4), (S64, 6), (ADAPT, 4)]
PAIRS = [(4, VQ), (4, D16), (4, S16), (6, D64), (6, S64)]


def row_name(name, bits):
    return name + "_" + MOD[bits] if name in (M1, NO) else name


def comparisons(a, b):
    assert list(a["seeds"]) == list(b["seeds"])
    assert a["key"]["dataset"] == b["key"]["dataset"]
    assert a["key"]["snr_db"] == b["key"]["snr_db"]
    out = {}
    for metric in ("psnr", "lpips", "dists", "dino",
                   "top1" if a["key"]["dataset"] == CLEAN else "top1_agreement"):
        diff = np.array(a["per_sample"][metric]) - b["per_sample"][metric]
        ci = fc.paired_bootstrap_ci(diff, num_boot=5000, seed=20261218)
        assert abs(ci["mean"] - (a["means"][metric]-b["means"][metric])) < 1e-8
        out[metric] = ci
    return out


def summarize(row):
    return dict(**row["means"], **{k: row[k] for k in ("id", "power", "control", "nr") if k in row})


def table(rows, pairs=()):
    return dict(rows={name: summarize(v) for name, v in rows.items()},
                paired_ci95={a+" minus "+b: comparisons(rows[a], rows[b]) for a, b in pairs})


def main_grid(bench, matched=True):
    out = {}
    for ds in (NIMG if matched else (KODAK, CLEAN)):
        out[ds] = {}
        for db in (SNR if matched and ds != COCO else SHORT):
            rows = {row_name(name, bits): bench.run(ds, name, db, bits=bits, matched=matched)
                    for name, bits in MAIN if matched or name not in (ANALOG, ADJ)}
            pairs = [(row_name(M1, bits), other) for bits, other in PAIRS]
            pairs += [(row_name(NO, bits), other) for bits, other in PAIRS if other != VQ]
            out[ds][str(db)] = table(rows, pairs)
    return out


def isobit(bench):
    from itertools import combinations
    result = {}
    for budget, items in ISO_BITS.items():
        assert all(128*k*bits == budget for k, bits in items)
        group = dict(bits_at_256=budget, bits_per_rgb_sample=budget/(3*65536),
                     bits_per_pixel=budget/65536)
        for ds in (KODAK, CLEAN):
            group[ds] = {}
            for db in SNR:
                rows = {f"{MOD[bits]}_k{k}": bench.run(ds, M1, db, k, bits) for k, bits in items}
                group[ds][str(db)] = table(rows, combinations(rows, 2))
        result[str(budget)] = group
    return result


def multicbr(bench):
    out = {}
    for ds in (KODAK, CLEAN):
        out[ds] = {}
        for k in RATES:
            out[ds][str(k)] = {}
            for db in (4, 10):
                rows = {row_name(n, bits): bench.run(ds, n, db, k, bits) for n, bits in MULTI}
                pairs = [(row_name(M1, 4), n) for n in (VQ, D16, S64, ADAPT)]
                out[ds][str(k)][str(db)] = table(rows, pairs)
    return out


def ablations(bench):
    out = {}
    for ds in (KODAK, CLEAN):
        out[ds] = {}
        for k in (16, 32):
            group = out[ds][str(k)] = {}
            for bits in ORDERS:
                group[MOD[bits]] = {}
                for db in SHORT:
                    rows = {n: bench.run(ds, n, db, k, bits) for n in ABLATIONS}
                    group[MOD[bits]][str(db)] = table(rows, [(M1, n) for n in ABLATIONS[1:]])
    return out


def power_audit(bench):
    out = {}
    for ds in (KODAK, CLEAN):
        out[ds] = {}
        for n in FILES:
            out[ds][n] = {}
            for bits in ((FIXED[n],) if n in FIXED else ORDERS):
                row = bench.run(ds, n, 10, 32, bits)
                count = NIMG[ds]
                assert len(row["frame_power"]) == count * len(SEEDS[ds])
                p = np.array(row["frame_power"]).reshape(-1, count)
                assert np.max(np.ptp(p, axis=0)) < 1e-5
                metrics = power_summary(p[0], row["n0"][:count], row["power"]["max_grid_dist"], 10, True)
                out[ds][n][MOD[bits]] = dict(**metrics, mean_le_1=metrics["mean"] <= 1+1e-6,
                                           reference_id=row["id"])
    return out


def multipath(bench, sweep=False):
    out = {}
    for ds in (KODAK, CLEAN):
        out[ds] = {}
        for profile in (PROFILES[:2] if sweep else PROFILES):
            result = out[ds][profile] = {}
            settings = [(8, nmse, fdd) for fdd in (False, True) for nmse in CSI_DB] if sweep else [
                (db, "Perfect", False) for db in ((4, 8, 12, 16) if ds == KODAK else (8, 12))]
            for db, nmse, fdd in settings:
                rows = {pol: bench.run(ds, model_for_policy(pol), db, profile=profile, policy=pol,
                                      nmse=nmse, fdd=fdd) for pol in POLICIES}
                entry = table(rows, [(EP, pol) for pol in (SYM, BLOCK, AMC, VQS)])
                if sweep:
                    result.setdefault("FDD" if fdd else "TDD", {})[str(nmse)] = entry
                else:
                    result[str(db)] = entry
    return out


def kodim23(bench):
    out = dict(profile="TDL-C", snr_db=8, box_xyxy_exclusive=[120, 188, 324, 324], rows={})
    for pol in (BLOCK, SYM, AMC, EP):
        record = bench.run(KODAK, SC, 8, profile="TDL-C", policy=pol)
        roi = record["kodim23"]
        assert len(roi) == 3
        out["rows"][pol] = dict(per_seed=roi, means={
            metric: float(np.mean([r[metric] for r in roi])) for metric in ("psnr", "lpips", "full_psnr")})
    return out


def training_report():
    result = {}
    curves = {}
    for name in FILES:
        info = checked(name)
        rows = info["trace"]
        assert sum(r["count"] for r in rows) == info["steps"] == rows[-1]["step"]
        assert info["flow_steps"] == passes(name)
        assert all(v == 2e-6 for v in rows[-1]["lr"])
        if name != SC:
            assert info["k_counts"] == dict(zip(map(str, RATES), [1188, 3432, 990, 990]))
            assert info["channel_counts"] == dict(awgn=3630, sym=1650, block=1320)
        curve = info.pop("convergence")
        if name in (M1, VQ):
            assert sorted(map(int, curve)) == list(MILESTONES)
            for row in curve.values():
                for db in ("4", "10"):
                    scores = np.array(row[db].pop("per_seed_per_image_psnr_lpips_power"))
                    assert scores.shape == (3, 24, 3)
                    np.testing.assert_allclose(scores.mean((0, 1)), [row[db][k] for k in ("psnr", "lpips", "power")])
            curves[name] = curve
        result[name] = info
    assert len({result[n]["batch_indices_sha256"] for n in FILES if n != SC}) == 1
    assert len({result[n]["parameters"] for n in (M1, M2, ISO, FLOOR, HARD)}) == 1
    return result, curves


def protocol():
    return dict(
        device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        training=dict(steps=6600, batch=16, image_draws=105600, epoch_equivalent=105600/15500,
                      sampling="with replacement, same image indices across Stage 1, stratified k and channel step counts",
                      snr_db_uniform=[-3, 19], optimizer="fused AdamW", weight_decay=.0001,
                      lr="cosine from 3e-5 backbone / 2.2e-4 heads to 2e-6", autocast="bf16",
                      target_power=TARGET, loss="MSE + 0.08 LPIPS + dual penalty, no FM",
                      regularizers={"VQ": "0.10 (codebook MSE + 0.25 commitment MSE), initial code = 0.85 Gray QAM",
                                    "DeepJSCC-Q": "0.02 KL(mean assignments || uniform), tau 2 to 10, complex unit RMS",
                                    "NQ": "dual penalty averaged over 16/64/256-QAM, QPSK constant modulus"},
                      model_tiers="33.15M and 36.65M. Exact counts provided per checkpoint. No optional M4b.",
                      stage2="M1 warm start, 1500 steps, original SC-PBA train policy mix, nominal N0, ideal training headers, N=1"),
        evaluation=dict(seeds=SEEDS, kodak_seed="100*seed+image index", other_seed="seed+batch offset, batch 25",
                        convergence="Kodak24 full resolution, all seeds, matched 16-QAM k32, no stopping or checkpoint selection",
                        calibration="4-Tap 8 dB mixed-order diagnostic, all 300 images, no parameter fitting for deployment",
                        metrics="FormalMetricEvaluator. DINOv2-L/14 and CLIP image cosine. LPIPS and DISTS lower is better.",
                        classification="Clean300 top1/top5 are percent correct. Kodak and COCO have no ImageNet labels. Agreement compares to the source ConvNeXt prediction in percentage points.",
                        paired_ci="A minus B, 5000 percentile bootstrap resamples of paired images after averaging noise seeds, seed 20261218. Pointwise 95% intervals.",
                        rate="CBR=k/1536 complex uses per RGB scalar. Requested 0.0833/0.1250/0.1667 are bits per scalar. Bits per pixel = 3 times that rate.",
                        matched="Unscaled digital data. N0 = frame energy per slot times 10^(-SNR_dB/10), including unit-energy control and padding. AWGN frame = image, multipath frame = 4096 slots. Receiver assumes calibrated N0. Fading gain is additional.",
                        analog="Official helpers use their continuous per-image normalization and gain restoration, float32 inference. No discrete grid.",
                        power_audit="Unscaled, k32 at 10 dB, one draw per unique source for each digital checkpoint and slice. Cell audits include all seeds.",
                        bpg="BPG JCTVC 4:2:0 m1, QP 0..51. Preserve full when QP51 fits. Otherwise highest feasible size over all scales. Bicubic down and up. All allocated 1024-symbol TBs CRC checked. Gray 0.5 for any outage.",
                        bpg_amc="Authentic5GNRLDPCEngine, margin 0.65 dB, 20 min-sum iterations, received bitstream decoding",
                        latency="Synchronized no_grad host wall time, 256x256 B1, 50 iterations after warmup. CPU BPG includes rate search. Neural paths include channel simulation except isolated UCLR."),
        multipath=dict(profiles=PROFILES, tdl_tables=STANDARD, tdl_delay_power_db=TDL,
                       delay_spread_ns=300, subband_spacing_hz=1000000, subbands=16,
                       four_tap_pdp=[.52, .26, .14, .08],
                       channel="Independent complex Gaussian taps per frame, unit ensemble power. Frequency-domain OFDM, no CP or pilot costs modeled.",
                       csi="h=h_hat+e, independent CN components with the same PDP. CSIR=h_hat. TDD CSIT=h_hat. FDD CSIT=h_hat+CN(0,10^(-1.5)). sig2_eff=(N0+eta)/max(|h_hat|^2,1e-5).",
                       control="RM(1,4) QPSK. 45-bit permutation uses 72 control symbols plus 8 unit-energy fill slots. Error count means any decoded word wrong. Ideal control is deterministic. CIs assume independent Bernoulli frames.",
                       bps={p:bps_for_policy(p) for p in POLICIES},
                       channel_only="HLP and zero-puncture diagnostic infer their inverse mapping or orders from local receiver CSI. FDD mismatch is retained.",
                       models={p:model_for_policy(p) for p in POLICIES}),
        checkpoints_cache=str(OUT.relative_to(fc.REPO_ROOT)), source_sha256=sha(Path(__file__)),
        datasets=json.loads((OUT / "datasets.json").read_text()))


def validate_cell(row):
    key = row["key"]
    n = NIMG[key["dataset"]]
    assert row["id"] == readable_id(key)
    assert list(row["seeds"]) == list(SEEDS[key["dataset"]])
    assert len(row["per_seed"]) == len(row["seeds"])
    assert set(row["means"]) == set(row["per_sample"])
    for metric, avg in row["means"].items():
        values = np.asarray([s[metric] for s in row["per_seed"]])
        assert values.shape == (len(row["seeds"]), n)
        assert np.isfinite(values).all()
        np.testing.assert_allclose(row["per_sample"][metric], values.mean(0), atol=1e-10)
        assert abs(float(values.mean())-avg) < 1e-9
    if "frame_power" in row:
        count = n * len(row["seeds"]) * (6 if key["dataset"] == KODAK and key["policy"] else 1)
        assert len(row["frame_power"]) == count
        assert row["power"] == power_summary(row["frame_power"], row["n0"], 0.0, key["snr_db"], key["matched"])
        if key["policy"] in SLOTS:
            ctrl = row["control"]
            assert 0 <= ctrl["errors"] <= count
            assert ctrl == control_summary(ctrl["errors"], count, key["policy"])
    if "transport_frames" in row:
        nr = row["transport_frames"]
        assert len(nr) == n * len(row["seeds"])
        assert row["nr"] == bpg_summary(nr, key["model"])
        tx = [q for q in nr if q["ntb"]]
        assert row["power"] == power_summary([q["power"] for q in tx], [q["n0"] for q in tx],
                                              0., key["snr_db"], key["matched"])


def validate_report(doc):
    assert doc["training"] == training_report()[0]
    assert doc["convergence_audit"] == training_report()[1]
    for info in doc["latency"].values():
        assert info["n"] == len(info["samples_ms"]) == 50
        assert info["median_ms"] == float(np.median(info["samples_ms"]))
    assert len(doc["latency"]) == 8
    for ds in NIMG:
        grid = doc["exp1_awgn_main"][ds]
        assert set(map(int, grid)) == set(SHORT if ds == COCO else SNR)
        assert all(len(cell["rows"]) == 16 and len(cell["paired_ci95"]) == 9 for cell in grid.values())
    for ds in (KODAK, CLEAN):
        assert len(doc["power_audit"][ds]) == len(FILES)
        assert len(doc["nominal_unit_n0_sensitivity"][ds]) == 4
        assert all(len(g[ds]) == 7 for g in doc["exp2_iso_bit"].values())
        assert len(doc["exp3_multi_cbr"][ds]) == 4
        for group in doc["exp4_ablations"][ds].values():
            assert len(group) == 4 and all(len(x) == 4 for x in group.values())
        for profile in PROFILES:
            assert len(doc["multipath"][ds][profile]) == (4 if ds == KODAK else 2)
            if profile != "TDL-A":
                for mode in ("TDD", "FDD"):
                    assert len(doc["imperfect_csi"][ds][profile][mode]) == 5
    assert len(doc["kodim23"]["rows"]) == 4
    assert doc["rank_correlation"]["image_subband"]["swin_32ch"]["n"] == 4800
    verified = {}
    intervals, tables = 0, 0
    # Recompute all point estimates from the seed records and percentile
    # bounds from the independently replayed paired resampling indices.
    indices = {n: np.random.default_rng(20261218).integers(0, n, size=(5000, n)) for n in NIMG.values()}

    def check(tree):
        nonlocal intervals, tables
        if not isinstance(tree, dict):
            return
        if "paired_ci95" not in tree:
            for v in tree.values():
                check(v)
            return
        tables += 1
        cells = {}
        for label, entry in tree["rows"].items():
            rid = entry["id"]
            if rid not in verified:
                row = json.loads((OUT / "cells" / (rid+".json")).read_text())
                validate_cell(row)
                verified[rid] = row
            cells[label] = verified[rid]
            assert summarize(cells[label]) == entry
        for pair, metrics in tree["paired_ci95"].items():
            a, b = pair.split(" minus ")
            assert len(metrics) == 5
            for metric, info in metrics.items():
                diff = np.subtract(cells[a]["per_sample"][metric], cells[b]["per_sample"][metric])
                # Reuse one set of resampled multiplicities for each cohort.
                n = len(diff)
                draws = diff[indices[n]].mean(axis=1)
                lo, hi = np.quantile(draws, [.025, .975])
                assert abs(info["ci95_low"]-lo) < 1e-9 and abs(info["ci95_high"]-hi) < 1e-9
                assert abs(info["mean"]-diff.mean()) < 1e-9
                intervals += 1
    check(doc)
    for ds, audit in doc["power_audit"].items():
        for name, slices in audit.items():
            for met in slices.values():
                rid = met["reference_id"]
                if rid not in verified:
                    record = json.loads((OUT / "cells" / (rid+".json")).read_text())
                    validate_cell(record)
                    verified[rid] = record
                row = verified[rid]
                assert row["key"]["model"] == name and row["key"]["dataset"] == ds
                assert abs(met["mean"]-row["power"]["mean"]) < 1e-6
    for name in (M1, VQ):
        for db in ("4", "10"):
            main = doc["exp1_awgn_main"][KODAK][db]["rows"][row_name(name, 4)]
            last = doc["convergence_audit"][name]["6600"][db]
            assert abs(main["psnr"]-last["psnr"]) < 1e-4
            assert abs(main["lpips"]-last["lpips"]) < 1e-5
    assert tables == 18+8+42+16+64+18+40
    assert intervals == 5*(26*9 + 14*5 + 16*4 + 64*5 + 58*4)
    return dict(cells=len(verified), tables=tables, paired_intervals=intervals,
                max_abs_matched_esn0_error_db=max(r["power"].get("max_abs_esn0_error_db", 0.)
                    for r in verified.values() if r["key"]["matched"]),
                raw_cell_sha256={rid: sha(OUT / "cells" / (rid+".json")) for rid in verified})


def markdown(doc):
    lines = ["| Clean300 Es/N0 | N1 16Q PSNR | VQ 16Q | DeepJSCC-Q 16Q | N1 − VQ (95% CI) | Adaptive BPG outage |",
             "|---:|---:|---:|---:|---:|---:|"]
    for db, table_ in doc["exp1_awgn_main"][CLEAN].items():
        rows = table_["rows"]
        name = row_name(M1, 4)
        ci = table_["paired_ci95"][name+" minus "+VQ]["psnr"]
        lines.append(f"| {db} | {rows[name]['psnr']:.3f} | {rows[VQ]['psnr']:.3f} | {rows[D16]['psnr']:.3f} | "
                     f"{ci['mean']:+.3f} [{ci['ci95_low']:+.3f}, {ci['ci95_high']:+.3f}] | "
                     f"{rows[ADAPT]['nr']['outage_pct']:.2f}% |")
    lines += ["", "| Clean300 8 dB | Block | Interleaved | 45b | 45b − interleaved (PSNR, 95% CI) | Noisy header errors |",
              "|---|---:|---:|---:|---:|---:|"]
    for profile, group in doc["multipath"][CLEAN].items():
        rows = group["8"]["rows"]
        ci = group["8"]["paired_ci95"][EP+" minus "+SYM]["psnr"]
        ctrl = rows[EP]["control"]
        lines.append(f"| {profile} | {rows[BLOCK]['psnr']:.3f} | {rows[SYM]['psnr']:.3f} | "
                     f"{rows[EP]['psnr']:.3f} | {ci['mean']:+.3f} [{ci['ci95_low']:+.3f}, {ci['ci95_high']:+.3f}] | "
                     f"{ctrl['errors']}/{ctrl['frames']} |")
    return "\n".join(lines)


def verify(path):
    def invalid(value):
        raise ValueError(value)
    doc = json.loads(path.read_text(), parse_constant=invalid)
    assert doc["status"] == "COMPLETE"
    assert doc["verification"] == validate_report(doc)
    print(markdown(doc), flush=True)
    print("Verified", path, sha(path), flush=True)


def run_eval():
    with lock("evaluation"):
        gpu_setup()
        train, curves = training_report()
        doc = dict(status="RUNNING", protocol=protocol(), training=train, convergence_audit=curves)
        bench = Bench()
        phases = [
            ("latency", latencies), ("csi_sampler_audit", lambda _: csi_audit()),
            ("rank_correlation", rank_audit), ("exp1_awgn_main", main_grid),
            ("nominal_unit_n0_sensitivity", lambda b: main_grid(b, False)),
            ("exp2_iso_bit", isobit), ("exp3_multi_cbr", multicbr), ("exp4_ablations", ablations),
            ("power_audit", power_audit), ("multipath", multipath),
            ("kodim23", kodim23), ("imperfect_csi", lambda b: multipath(b, True))]
        for name, fn in phases:
            print("Starting", name, flush=True)
            doc[name] = fn(bench)
            save(doc, OUT / "evaluation_progress.json")
            print("Completed", name, len(bench.records), "unique cells", flush=True)
        doc["verification"] = validate_report(doc)
        doc["status"] = "COMPLETE"
        candidate = OUT / "verified_candidate.json"
        save(doc, candidate)
        verify(candidate)
        save(doc, REPORT)
        assert sha(candidate) == sha(REPORT)
        print("Final report", REPORT, sha(REPORT), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "audit", "train", "bpg", "channels", "eval", "verify"],
                        default="all")
    phase = parser.parse_args().phase
    setup()
    if phase == "verify":
        verify(REPORT)
        return
    if phase == "audit":
        data_audit()
        return
    if phase in ("all", "train"):
        run_training()
    if phase in ("all", "bpg"):
        prepare_bpg()
    if phase in ("all", "channels"):
        prepare_channels()
    if phase in ("all", "eval"):
        run_eval()


if __name__ == "__main__":
    main()
