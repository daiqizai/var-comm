"""V3.1. Frozen pilots, exact QPSK rotations and a direct WL-DA receiver.

For U=|X|² exponential with mean 1, E[X*Y]/E[U] = integral u g(sqrt(u)) exp(-u) du.
Unit-power deterministic LS replaces this integral by the mean of u_i g(sqrt(u_i)).
For four pilots sum(conj(P)^2)=0 requires u4 <= sum(u1..u3) by the triangle
inequality. Conversely a=u1+u2, u3 and u4 form a triangle when u4<=2:
u4<=a+u3, u3<=a+u4, a<=u3+u4 by ordering. Its directed sides close
in doubled phase. For a=0 the remaining sides are equal and opposite.
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import formal_common as fc
import oma_v2_models as om

FAST = "v3_step1_frozenco4ring_wlda_fast"
HUA = "v3_step1_frozenco4ring_huaicl"
ZFAST = "v3_step1_1ringzc_wlda_fast"
ZHUA = "v3_step1_1ringzc_huaicl"
CTX, BLIND = "v3_step1_direct_ctx", "v3_step1_direct_noctx"
MODELS = (FAST, HUA, ZFAST, ZHUA, CTX, BLIND)
ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
DEVICE = torch.device("cuda:0")


def gpu_check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Export CUDA_VISIBLE_DEVICES=1 before launch")
    uuid, used, util = subprocess.check_output([
        "nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uuid[4:]:
        raise RuntimeError("CUDA ordinal 0 is not physical GPU 1")
    return dict(uuid=uuid, used_MiB=int(used), utilization_pct=int(util))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_powers():
    u = -np.log1p(-(np.arange(4) + .5) / 4)
    # Proportional projection on the capped simplex preserves the first three ratios.
    return np.r_[u[:3] * (4 - 1.96) / u[:3].sum(), 1.96]


def co_phases(u):
    u = np.asarray(u, dtype=float)
    if (u.shape != (4,) or not np.isclose(u.sum(), 4, rtol=0, atol=1e-12)
            or not np.all(np.diff(u) >= 0) or u[0] < 0 or u[3] > 2):
        raise ValueError("Expected sorted feasible squared radii of total power 4")
    a, b, c = u[0] + u[1], u[2], u[3]
    if a == 0:
        return np.array([0., math.pi, 0., math.pi/2])
    alpha = math.acos(np.clip((a*a+b*b-c*c)/(2*a*b), -1, 1))
    beta = math.acos(np.clip((a*a+c*c-b*b)/(2*a*c), -1, 1))
    return np.array([0., math.pi, (math.pi-alpha)/2, (math.pi+beta)/2])


@functools.lru_cache(None)
def pilots(zc, r, device, ramp=False):
    if zc:
        return om.make_zadoff_chu_pilots_var(device, r)
    if r not in (1, 2, 4, 8):
        raise ValueError(r)
    u = quantile_powers()
    v = np.sqrt(u) * np.exp(1j * co_phases(u))
    # Lower budgets use unit-modulus probes, R=8 repeats the orthogonal bank.
    v = {1: [1], 2: [1, 1j], 4: v, 8: np.r_[v, v*np.exp(.25j*math.pi)]}[r]
    b = np.arange(16)[:, None]
    c_chu = np.exp(-1j * math.pi * b**2 / 16)
    bank = (np.exp(.39j*b) if ramp else c_chu) * v
    return torch.as_tensor(bank, dtype=torch.complex64, device=device)


@functools.lru_cache(None)
def phase(n, device):
    # Balanced deterministic QPSK. Rotations use only sign flips and I/Q swaps.
    idx = np.random.default_rng(20261221).permutation(16*n).reshape(16, n) % 4
    return torch.as_tensor(np.array([1, 1j, -1, -1j])[idx], device=device, dtype=torch.complex64)


def rotate(s, inverse=False):
    q = phase(s.shape[-1], s.device)
    return s * (q.conj() if inverse else q)


def pack(z, k, r, training=False):
    s, amp, grid = om.pack_kch_to_frames(z, k, r, training)
    return rotate(s), amp, grid


def unpack(s, sigma, amp, grid):
    return om.unpack_frames_to_kch(rotate(s, True), sigma, amp, grid)


def smoothstep(x):
    t = x.clamp(0, 1)
    return t.square() * (3 - 2*t)


def saleh_gain(power, ibo):
    """Unit small-signal gain. Power is relative to the saturation input."""
    t = power / 10**(ibo/10)
    exp = torch.exp if torch.is_tensor(t) else np.exp
    return exp(1j*(4.0033/1.1517)*t/(1+(9.1040/1.1517)*t))/(1+t)


def wl_anchor(p, yp, yd, low, high, legacy: bool = False):
    """Only receiver observations and the registered public probes enter this estimator."""
    r = p.shape[-1]
    g = p.abs().square().sum(-1).clamp_min(1e-6)
    q = p.conj().square().sum(-1)
    z = (p.conj()*yp).sum(-1)
    ls = z/g
    res1 = (yp-ls[..., None]*p).abs().square().sum(-1)
    if r == 1:
        d2 = ls[:, 2:] - 2*ls[:, 1:-1] + ls[:, :-2]
        n1 = d2.abs().square().mean(-1, True)/6
    else:
        n1 = (res1/(r-1)).mean(-1, True)
    det = g.square()-q.abs().square()
    valid = det > .15*g.square()
    h2 = torch.where(valid, (g*(p*yp).sum(-1)-q.conj()*z)/det.clamp_min(1e-6), 0.)
    hp = ls - q*h2/g
    if r >= 3:
        res = yp - hp[..., None]*p - h2[..., None]*p.conj()
        rss = res.abs().square().sum(-1)
        n2 = torch.where(valid, rss/max(float(r-2), 1.), res1/(r-1)).mean(-1, True)
    else:
        n2 = n1
    n0 = n2.clamp(1e-4, 6.)
    noise = n1.clamp(1e-4, 6.)
    rho = (ls[:, :-1]*ls[:, 1:].conj()).mean(-1, True).abs()/ls.abs().square().mean(-1, True).clamp_min(1e-6)
    mag = yd.abs()
    clip = yd * (3.2*torch.tanh(mag/3.2)/mag.clamp_min(1e-6))
    c = .5*clip.square().mean(-1)
    unit = hp/hp.abs().clamp_min(1e-6)
    aligned = unit.conj().square()*c
    eta = aligned.mean(-1, True)
    gate = ((eta.abs()-low)/(high-low)).clamp(0, 1)
    blend = (1-gate)*smoothstep((rho-.35)/.30)
    if legacy:
        rough = (ls[:, 2:]-2*ls[:, 1:-1]+ls[:, :-2]).abs().square().mean(-1, True)
        blend = smoothstep((rho-.5)/.35) * (1-smoothstep((rough-6*noise/r-.15)/.4))
    pad = torch.cat([ls[:, :1], ls, ls[:, -1:]], -1)
    h = ls + .15*blend*(pad[:, :-2]+pad[:, 2:]-2*ls)
    power = h.abs().square()
    lin = (h.conj()/(power+noise))[..., None]*yd
    err = noise/(power+noise)
    angle = .425*gate*torch.angle(aligned*eta.conj()+1e-12)
    unit = unit * torch.polar(torch.ones_like(angle), angle)
    ea = (unit.conj().square()*c).mean(-1, True)
    signal = (clip.abs().square().mean(-1)-n0).clamp_min(1e-4)
    disc = (signal.square()-4*(gate*ea.abs()).square()).clamp_min(1e-8).sqrt()
    amp = torch.lerp(hp.abs(), (.5*(signal+disc)).sqrt(), .85*gate).clamp_min(1e-5)
    a = unit*amp
    coh = (ea.abs()/c.abs().mean(-1, True).clamp_min(1e-6)).clamp(0, 1)
    b = gate*(coh*ea*unit+(1-coh)*.5*c*unit.conj())/amp
    aa, bb = a.abs().square(), b.abs().square()
    determinant = ((aa+bb+n0).square()-4*aa*bb).clamp_min(1e-5)
    w1 = a.conj()*(aa-bb+n0)/determinant
    w2 = -b*(aa-bb-n0)/determinant
    err_wl = ((aa+bb+n0)*n0/determinant).clamp(1e-4, 1.5)
    err_eff = torch.lerp(err, err_wl, gate)
    if legacy:
        err_eff = err
        ratio = (power.mean(-1, True)/noise).clamp_min(1e-6)
    else:
        ratio = ((1-err_eff).clamp_min(1e-4)/err_eff.clamp_min(1e-4)).mean(-1, True)
    snr = (10*torch.log10(ratio)).flatten().clamp(-2, 18)
    ds = gate[..., None]*(w1[..., None]*yd+w2[..., None]*yd.conj()-lin)
    return dict(s_anchor=lin+ds, s_lmmse_adaptive=lin, ds_wl_raw=ds, h=h, err=err_eff,
                n0_wl=n2, eta=eta.abs(), gate=gate, snr=snr, mag=mag, rho=rho, blend=blend)


def zero_linear(width, out):
    layer = nn.Linear(width, out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class FastWLDABussgangFrontendV3(nn.Module):
    def __init__(self, tau_low=.018, tau_high=.036, legacy=False):
        super().__init__()
        if not 0 < tau_low < tau_high:
            raise ValueError("Invalid gate thresholds")
        self.register_buffer("tau", torch.tensor([tau_low, tau_high]))
        self.legacy = legacy
        self.in_proj = nn.Linear(10 if legacy else 11, 128)
        self.position = nn.Parameter(.02*torch.randn(1, 16, 8, 128))
        layer = nn.TransformerEncoderLayer(128, 4, 384, dropout=0., activation="gelu",
                                           batch_first=True, norm_first=True)
        self.op_tr = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.summary = nn.Linear(128, 192)
        self.poly = zero_linear(128, 6)
        self.reduce = nn.Linear(128, 24)
        self.residual = nn.Sequential(nn.Linear(34, 40), nn.GELU(), zero_linear(40, 3))
        self.unc = nn.Sequential(nn.Linear(10, 24), nn.GELU(), zero_linear(24, 1))

    def forward(self, p_sb, yp_sb, yd_sb):
        p, y, d = p_sb, yp_sb, yd_sb
        f, _, r = p.shape
        a = wl_anchor(p, y, d, self.tau[0], self.tau[1], self.legacy)
        h, err, mag = a["h"], a["err"], a["mag"]
        m2 = mag.square()
        m2_sb = m2.mean(-1)
        tail = (m2/(1+m2/9)).square().mean(-1)/(m2_sb.square()+1e-5)
        def expand(x):
            return x.unsqueeze(-1).expand_as(p.real)
        tokens = torch.stack([p.real, p.imag, y.real, y.imag, p.abs(), expand(h.real),
                              expand(h.imag), expand(err), expand(a["gate"]), expand(tail)], -1)
        if not self.legacy:
            tokens = torch.cat([tokens, expand(m2_sb).unsqueeze(-1)], -1)
        emb = self.in_proj(tokens) + self.position[:, :, :r]
        sb = self.op_tr(emb.flatten(1, 2)).reshape(f, 16, r, 128).mean(2)
        glob = sb.mean(1)
        op = self.summary(sb.reshape(f, 8, 2, 128).mean(2))
        context = sb + glob[:, None]
        coef = self.poly(context).float()
        c1, c3, c5 = torch.complex(coef[..., ::2], coef[..., 1::2]).split(1, -1)
        s = a["s_anchor"]
        radius = s.abs()
        poly = (c1 + radius*(c3+radius*c5))*s
        ds = a["ds_wl_raw"]
        feat = torch.stack([s.real, s.imag, radius, d.real, d.imag, mag, ds.real, ds.imag,
                            err[..., None].expand_as(mag), tail[..., None].expand_as(mag)], -1)
        extra = self.reduce(context).unsqueeze(2).expand(-1, -1, d.shape[-1], -1)
        re, im, logit = self.residual(torch.cat([feat, extra], -1)).float().unbind(-1)
        delta = poly + logit.sigmoid()*torch.complex(re.tanh(), im.tanh())
        unc = self.unc(feat.detach()).squeeze(-1).float()
        sigma = (err.detach().sqrt()[..., None]*F.softplus(unc+.55)).clamp(.02, 1.5)
        return dict(s_hat=s+delta, s_anchor=s, sigma_sym=sigma, sigma_ch=sigma.square().mean((1, 2)).sqrt(),
                    c_sb=sb, c_global=glob, c_op=op, est_snr_db=a["snr"], eta_da_abs=a["eta"].flatten(),
                    g_wl=a["gate"].flatten(), smoothing=a["blend"].flatten())


@torch.no_grad()
def calibrate(val, device=DEVICE):
    model = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=device).eval()
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=device)
    values = []
    for batch in np.array_split(val, 20):
        x = torch.from_numpy(batch).to(device).float()/255
        z = fc.swin_encode_320(model.encoder, model.decoder, x, x.new_full((len(x),), 10.), 32)
        s, _, _ = pack(z.index_select(1, ids), 32, 4)
        p = pilots(False, 4, device).expand(len(s), -1, -1)
        values.append(wl_anchor(p, p, s, 0., 1.)["eta"])
    eta = torch.cat(values).flatten()
    low = float(torch.quantile(eta, .995))
    return dict(source="val_500, pretrained encoder, k32 R4, identity, 10 dB conditioning",
                n=len(eta), quantile=.995, mean=float(eta.mean()), tau_low=low, tau_high=2*low)


def build(name, calibration, device=DEVICE):
    if name not in MODELS:
        raise ValueError(name)
    head = name in (CTX, BLIND)
    hua = name in (HUA, ZHUA)
    zc = name in (ZFAST, ZHUA)
    model = om.build_seeded_codec(20261241 if head else 20261234,
                                  "hua_icl_zc" if hua else "subband_lmmse",
                                  use_flow=head, flow_guidance="full" if name == CTX else "direct_refiner",
                                  fixed_zc_probes=zc, device=device)
    model.variant = FAST if head else name
    if not hua:
        model.oma = FastWLDABussgangFrontendV3(calibration["tau_low"], calibration["tau_high"], legacy=True).to(device)
    if head:
        load(model, FAST, device)
        model.freeze_base_for_flow_stage()
    return model


def load(model, name, device=DEVICE):
    head = name in (CTX, BLIND)
    meta = om.load_verified_ckpt(model, CKPT/f"{name}.pt", device, expected_head_only=head)
    if (meta["name"] != name or meta["steps"] != (1600 if head else 2200)
            or meta["seed"] != (20261241 if head else 20261234)
            or (head and meta["base_sha256"] != sha(CKPT/f"{FAST}.pt"))):
        raise ValueError(f"Invalid training provenance for {name}")
    return meta


def forward(model, x, channel, nominal, k=32, r=4, alpha=1.):
    b = len(x)
    nom = nominal if torch.is_tensor(nominal) else x.new_full((b,), float(nominal))
    z = fc.swin_encode_320(model.encoder, model.decoder, x, nom, k)
    ids = torch.tensor(fc.SWIN_NESTED_96[:k], device=x.device)
    raw = getattr(model, "unscrambled", False)
    pack_fn = om.pack_kch_to_frames if raw else pack
    s, amp, grid = pack_fn(z.index_select(1, ids), k, r, model.training)
    if getattr(model, "gaussian", False):
        p = om.make_gaussian_pilots_batch(len(s), x.device, r, training=model.training)
    else:
        ramp = model.variant in MODELS or getattr(model, "ramp", False)
        p = pilots(model.fixed_zc_probes, r, x.device, ramp).expand(len(s), -1, -1)
    y = channel(torch.cat([p, s], -1))
    args = p, y[..., :r], y[..., r:]
    if hasattr(model, "icl_eq"):
        sh, sigma, snr = model.icl_eq(*args)
        out = dict(s_hat=sh, sigma_sym=sigma, est_snr_db=snr, sigma_ch=sigma.mean((1, 2)))
    else:
        out = model.oma(*args)
        sh, sigma = out["s_hat"], out["sigma_sym"]
    if model.training:
        out["sym_loss"] = (sh-s.detach()).abs().square().mean()
        err = (sh.detach()-s.detach()).abs().clamp_max(2.5)
        out["unc_loss"] = F.l1_loss(sigma, err)
        if hasattr(model, "oma"):
            out["unc_loss"] += F.l1_loss(out["sigma_ch"], err.square().mean((1, 2)).sqrt())
    zk, sig = (om.unpack_frames_to_kch if raw else unpack)(sh, sigma, amp, grid)
    snr = out["est_snr_db"].reshape(b, -1).mean(1)
    z0 = torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype))
    dec = z0
    if model.use_flow:
        mask = torch.zeros_like(z0).index_fill(1, ids, 1.)
        if model.flow_guidance == "full":
            op = model.op_flow_proj(out["c_op"].detach().reshape(b, -1, 8, 192).mean(1).float())
            sigma_map = torch.ones_like(z0).index_copy(1, ids, sig.to(z.dtype))
            sc = out["sigma_ch"].reshape(b, -1).mean(1)
            sm = sig.mean((1, 2, 3))
        else:
            op = model.dummy_op_tokens.expand(b, -1, -1)
            sigma_map = torch.ones_like(z0).index_fill(1, ids, .25)
            sc = sm = torch.full_like(snr, .25)
        cond = torch.stack([snr/15, sc, sm, torch.full_like(snr, k/96)], -1)
        refined = z0 + model.flow.velocity(z0, torch.zeros_like(snr), z0, sigma_map,
                                           mask, cond, op_tokens=op.to(z.dtype))
        out["fm_loss"] = z.new_zeros(())
        out["lat_l1_loss"] = F.l1_loss(refined.float(), z.detach().float())
        dec = (1-alpha)*z0 + alpha*model.perc_adapter.refine_latent(refined, cond)
        om.set_decoder_lora_alpha(model.decoder, alpha)
    try:
        return fc.swin_decode_320(model.encoder, model.decoder, dec, snr), out
    finally:
        if model.use_flow:
            om.set_decoder_lora_alpha(model.decoder, 0.)


def train_one(name, train, cal, lpips=None, device=DEVICE):
    """Replicate phase12 schedules and sampling, reseeding after construction for each arm."""
    path = CKPT/f"{name}.pt"
    head = name in (CTX, BLIND)
    seed, steps = (20261241, 1600) if head else (20261234, 2200)
    m = build(name, cal, device)
    if path.exists():
        meta = load(m, name, device)
        if meta["calibration"] != cal or meta["code_sha256"] != sha(__file__):
            raise RuntimeError(f"Refusing to reuse {path} with changed code or calibration")
        return meta
    return fit(m, name, path, seed, steps, train, cal, lpips, device, head, CKPT/f"{FAST}.pt")


def fit(m, name, path, seed, steps, train, cal, lpips, device, head, base_path, extra=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    trainable = [p for p in m.parameters() if p.requires_grad]
    if head:
        m.eval()
        m.flow.train()
        m.op_flow_proj.train()
        m.perc_adapter.train()
        opt = torch.optim.AdamW(trainable, lr=2.6e-4, weight_decay=1e-4)
    else:
        m.train()
        groups = [[], []]
        for key, param in m.named_parameters():
            if param.requires_grad:
                groups[int(not key.startswith(("encoder.", "decoder.")))].append(param)
        opt = torch.optim.AdamW([dict(params=groups[0], lr=2.8e-5),
                                 dict(params=groups[1], lr=3.e-4)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-6 if head else 3e-6)
    start = time.monotonic()
    history = []
    print("Training", name, seed, steps, flush=True)
    for step in range(1, steps+1):
        idx = rng.integers(0, len(train), size=16)
        x = torch.from_numpy(np.array(train[idx])).to(device, dtype=torch.float32).div_(255.)
        k = int(rng.choice([32, 64, 96], p=[.55, .23, .22] if head else [.52, .24, .24]))
        r = 4 if head else int(rng.choice([1, 2, 4, 8], p=[.08, .12, .68, .12]))
        alpha = 1. if not head or rng.random() < .78 else float(rng.uniform(.25, .95))
        true = torch.empty(16, device=device).uniform_(.2, 18.5)
        nom = torch.where(torch.rand(16, device=device) < .25,
                          torch.empty(16, device=device).uniform_(4., 15.), true)
        snr = true.repeat_interleave(k//32)

        def channel(tx):
            return om.apply_meta_training_random_operator_v2(tx, snr)[0]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, audit = forward(m, x, channel, nom, k, r, alpha)
            mse = F.mse_loss(rec, x)
            if head:
                lp = lpips(rec.float()*2-1, x*2-1).mean()
                loss = mse + .024*alpha*lp + .1*audit["lat_l1_loss"]
            else:
                w = .12*max(0., 1-step/704)
                loss = mse + w*audit["sym_loss"] + .06*audit["unc_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, 10) or step % 100 == 0:
            row = dict(step=step, k=k, r=r, mse=mse.item(), loss=loss.item(),
                       elapsed_s=round(time.monotonic()-start, 2))
            history.append(row)
            print(name, row, flush=True)
    meta = dict(name=name, seed=seed, steps=steps, batch_size=16, calibration=cal, history=history,
                code_sha256=sha(__file__), pilot_floats=0, train_size=len(train))
    if head:
        meta.update(base_sha256=sha(base_path), fm_loss=0, flow_steps=1, context=m.flow_guidance == "full")
    else:
        meta.update(warmup_sym_steps=704)
    meta.update(extra or {})
    om.save_verified_ckpt(m, path, head_only=head, use_fp16=False, meta=meta)
    om.load_verified_ckpt(m, path, device, expected_head_only=head)
    return meta


def train_all():
    print(gpu_check(), flush=True)
    train, val = fc.load_imagenet_train_val()
    cal = calibrate(val)
    print(cal, flush=True)
    lp = None
    for name in MODELS:
        if name == CTX:
            lp = fc.build_offline_lpips_loss(DEVICE)
        train_one(name, train, cal, lp)
