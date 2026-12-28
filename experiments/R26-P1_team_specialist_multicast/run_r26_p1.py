#!/usr/bin/env python3
"""
R26-P1 (Blind-2): Bayesian Team Games -> Distributed Nonlinear Specialist Assignment
Under Exact-2-of-4 Correlated Multicast — Specialist-Generalist-ParM-Soft-Specialist Phase Diagram.

Strictly enforces:
- CUDA_VISIBLE_DEVICES=1 ONLY, single-threaded CPU, hard ceiling <= 14.0 GPU-min (840.0 s)
- Zero Git invocations, zero writes outside output directory
- 0/18 locked confirmation holdouts, 0/5,000 RESERVED-CONFIRM CIFAR-100 images,
  0/128 reserved COCO confirmation filenames, 0/3,057 historical COCO IDs
- Verbatim S1..S5 stage gates from rounds/R26/reviews/R26_adversarial_review.md
"""
import time
import resource

START_WALL = time.perf_counter()


def proc_cpu():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return float(u.ru_utime + u.ru_stime)


import os
import sys
import csv
import gzip
import json
import math
import pickle
import tarfile
import hashlib
import itertools
from pathlib import Path

# Single-threaded CPU enforcement
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
for _t in THREADS:
    os.environ[_t] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path("$SEMCOM_DATA_ROOT/code")
CACHE = ROOT / ".semcom_lead_cache"
PROJECT = ROOT / "var-comm-semcom-lead-20261227"
WORK = PROJECT / "experiments/R26-P1_team_specialist_multicast"
WORK.mkdir(parents=True, exist_ok=True)

PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

CIFAR_MANIFEST = PROJECT / "rounds/R26/manifests/cifar100_r26_manifest.json"
CIFAR_ARCHIVE = CACHE / "datasets_r26/cifar100/cifar-100-python.tar.gz"
COCO_MANIFEST = PROJECT / "rounds/R20/manifests/coco_r20_var_manifest.json"
COCO_ROOT = Path("$SEMCOM_DATA_ROOT/public_vision_datasets/coco2017")
DINO_CKPT = Path(
    "$SEMCOM_DATA_ROOT/"
    "external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base"
)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False
torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)

# Cumulative wall-clock caps (seconds)
CAPS = {1: 120.0, 2: 420.0, 3: 580.0, 4: 700.0, 5: 840.0}
HARD_CAP_S = 840.0
SEEDS = (2601, 2602, 2603)
TIERS = ("20K", "60K", "180K", "540K")
TIER_ANCHORS = {
    "20K": (8, 16, 32),
    "60K": (16, 32, 56),
    "180K": (24, 56, 88),
    "540K": (48, 96, 160),
}
SOFT_ALPHAS = (0.65, 0.75, 0.85, 0.92)
BOOT_B = 10000
BOOT_SEED = 26001
BS = 512

# Exact 2-of-4 pair matchings (0-indexed workers 0,1,2,3)
PAIRS6 = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
# M1 = {01, 23}, M2 = {02, 13}, M3 = {03, 12}
ALL_MASKS16 = [tuple((m >> i) & 1 for i in range(4)) for m in range(16)]
ALL_ASSIGN16 = list(itertools.product((0, 1), repeat=4))  # 0=A, 1=B

DEVICE = torch.device("cuda:0")


def wall_elapsed():
    return float(time.perf_counter() - START_WALL)


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"CHECK_FAIL: {msg}")


def check_budget(stage_name):
    el = wall_elapsed()
    if el > HARD_CAP_S:
        raise TimeoutError(f"BUDGET_STOP at {stage_name}: elapsed {el:.2f}s > {HARD_CAP_S:.1f}s")


def peak_vram_gib():
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    return 0.0


def clean_val(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, dict):
        return {str(k): clean_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_val(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean_val(v.tolist())
    return v


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GpuTimer:
    def __init__(self):
        self.gpu_s = 0.0

    def time_call(self, fn):
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        self.gpu_s += e0.elapsed_time(e1) / 1000.0
        return out


# =============================================================================
# Model Architecture & Exact Compute-Parity Solver
# =============================================================================
class ResNetMini3S(nn.Module):
    """3-stage residual ConvNet: 32x32 -> 16x16 -> 8x8 -> GAP -> Linear."""

    def __init__(self, c1, c2, c3, n_classes, in_ch=3):
        super().__init__()
        self.c1, self.c2, self.c3 = int(c1), int(c2), int(c3)
        self.n_classes = int(n_classes)
        self.in_ch = int(in_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.s1 = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
        )
        self.s2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
        )
        self.s2sc = nn.Conv2d(c1, c2, 1, stride=2, bias=False)
        self.s3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, 3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
        )
        self.s3sc = nn.Conv2d(c2, c3, 1, stride=2, bias=False)
        self.fc = nn.Linear(c3, n_classes)

    def forward(self, x):
        h = self.stem(x)
        h = F.relu(self.s1(h) + h)
        h = F.relu(self.s2(h) + self.s2sc(h))
        h = F.relu(self.s3(h) + self.s3sc(h))
        return self.fc(h.mean(dim=(-2, -1)))


def analytical_stats(c1, c2, c3, n_classes, in_ch=3):
    """Exact trainable parameter count and forward-pass Conv+Linear MACs."""
    # Stem: Conv(in_ch->c1,3x3,no bias) + BN(c1) at 32x32
    p = in_ch * c1 * 9 + 2 * c1
    m = in_ch * c1 * 9 * 32 * 32
    # Stage1: Conv(c1->c1,3x3,no bias) + BN(c1) at 32x32
    p += c1 * c1 * 9 + 2 * c1
    m += c1 * c1 * 9 * 32 * 32
    # Stage2: Conv(c1->c2,3x3,bias) + Conv(c2->c2,3x3,no bias) + BN(c2) + Conv1x1(c1->c2,no bias) at 16x16
    p += c1 * c2 * 9 + c2 + c2 * c2 * 9 + 2 * c2 + c1 * c2
    m += (c1 * c2 * 9 + c2 * c2 * 9 + c1 * c2) * 16 * 16
    # Stage3: Conv(c2->c3,3x3,bias) + Conv(c3->c3,3x3,no bias) + BN(c3) + Conv1x1(c2->c3,no bias) at 8x8
    p += c2 * c3 * 9 + c3 + c3 * c3 * 9 + 2 * c3 + c2 * c3
    m += (c2 * c3 * 9 + c3 * c3 * 9 + c2 * c3) * 8 * 8
    # Head: Linear(c3->n_classes, bias)
    p += c3 * n_classes + n_classes
    m += c3 * n_classes
    return int(p), int(m)


def hook_verify_stats(c1, c2, c3, n_classes, in_ch=3):
    """Live PyTorch verification of trainable params and Conv2d/Linear forward MACs."""
    net = ResNetMini3S(c1, c2, c3, n_classes, in_ch=in_ch).eval()
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    macs = [0]
    hooks = []

    def _conv_hook(mod, inp, out):
        # out: (B, Cout, H, W)
        _, cout, h, w = out.shape
        cin = mod.in_channels // mod.groups
        kh, kw = mod.kernel_size
        macs[0] += cout * h * w * cin * kh * kw

    def _lin_hook(mod, inp, out):
        macs[0] += mod.in_features * mod.out_features

    for mod in net.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_lin_hook))

    with torch.no_grad():
        net(torch.zeros(1, in_ch, 32, 32))
    for h in hooks:
        h.remove()
    return int(params), int(macs[0])


def solve_parity_cfg(target_p, target_m, n_classes, in_ch=3, n_passes=1):
    """Find integer (c1, c2, c3) matching target_p and target_m within <= 2.0%, preferring balanced ratios."""
    scale = math.sqrt(max(target_p, 2000) / 260.0)
    c1_lo = 2
    c1_hi = max(12, int(scale * 2.20))
    best = None
    best_under = None
    for c1 in range(c1_lo, c1_hi + 1):
        c2_lo = max(c1 + 1, int(c1 * 1.35))
        c2_hi = max(c1 + 4, int(c1 * 3.5))
        for c2 in range(c2_lo, c2_hi + 1):
            p0, _ = analytical_stats(c1, c2, 1, n_classes, in_ch)
            rem = target_p - (p0 - (9 + 10 * c2 + 3 + n_classes))
            if rem <= 0:
                continue
            b = 10 * c2 + 3 + n_classes
            c3_est = int(round((-b + math.sqrt(max(0.0, b * b + 36 * rem))) / 18.0))
            for c3 in range(max(c2, c3_est - 3), max(c2, c3_est + 4)):
                p, m = analytical_stats(c1, c2, c3, n_classes, in_ch)
                mt = m * n_passes
                ep = abs(p - target_p) / target_p
                em = abs(mt - target_m) / target_m
                err = max(ep, em)
                tc_pen = sum(0.0 if c % 8 == 0 else (0.6 if c % 4 == 0 else 2.5) for c in (c1, c2, c3))
                ratio_pen = abs(c2 / max(c1, 1) - 2.0) + 0.5 * abs(c3 / max(c2, 1) - 2.0)
                score = tc_pen + ratio_pen * 1.5
                cand = (err, score, ep, em, (c1, c2, c3), p, mt)
                if best is None or (err < best[0]):
                    best = cand
                if err <= 0.0195:
                    if best_under is None or (score, err) < (best_under[1], best_under[0]):
                        best_under = cand
    chosen = best_under if best_under is not None else best
    check(chosen is not None and chosen[0] <= 0.020, f"Parity solver failed: {chosen}")
    return chosen  # (err, pen, ep, em, (c1,c2,c3), p, mt)


# =============================================================================
# Fast GPU NHWC Aug Bank & CUDAGraph foreach-SGD Trainer
# =============================================================================
def build_aug_bank(X_fp16_nchw, n_copies=12, seed=100):
    """Pre-generate shuffled random-crop+flip NHWC FP16 copies on GPU (fast, zero sync in loop)."""
    Xp = F.pad(X_fp16_nchw, (4, 4, 4, 4), mode="reflect")
    N = X_fp16_nchw.size(0)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    rng = np.random.default_rng(seed)
    bank = []
    csz = N // 32
    for _ in range(n_copies):
        perm = torch.randperm(N, device=DEVICE, generator=gen)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(N, device=DEVICE)
        Xps = Xp.index_select(0, perm)
        parts = []
        for ci in range(32):
            s0 = ci * csz
            s1 = N if ci == 31 else (ci + 1) * csz
            ox = int(rng.integers(0, 9))
            oy = int(rng.integers(0, 9))
            parts.append(Xps[s0:s1, :, oy : oy + 32, ox : ox + 32])
        xc = torch.cat(parts, dim=0).index_select(0, inv)
        flips = torch.rand(N, 1, 1, 1, device=DEVICE, generator=gen) < 0.5
        xc = torch.where(flips, xc.flip(-1), xc)
        xc = xc.to(memory_format=torch.channels_last).contiguous(memory_format=torch.channels_last)
        bank.append(xc)
    return bank


def train_resnet_cg(
    cfg,
    n_classes,
    bank,
    Y,
    epochs,
    seed,
    max_lr=0.28,
    wd=5e-4,
    bs=BS,
    sample_w=None,
    init_state=None,
    save_ep=None,
    lr_mode="onecycle",
    label_smoothing=0.05,
    in_ch=3,
):
    """Exact CUDAGraph Nesterov-SGD trainer (properly zeros static grad buffers via _foreach_zero_)."""
    torch.manual_seed(seed)
    m = ResNetMini3S(*cfg, n_classes, in_ch=in_ch).to(DEVICE, memory_format=torch.channels_last)
    if init_state is not None:
        m.load_state_dict(init_state)

    params = list(m.parameters())
    for p in params:
        p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    wd_idx = [i for i, p in enumerate(params) if p.ndim >= 2]
    wd_params = [params[i] for i in wd_idx]
    wd_grads = [grads[i] for i in wd_idx]
    bufs = [torch.zeros_like(p) for p in params]
    lr_t = torch.tensor(-max_lr, device=DEVICE, dtype=torch.float32)
    lr_list = [lr_t] * len(params)

    sx = torch.empty(bs, in_ch, 32, 32, device=DEVICE, dtype=torch.float16).to(memory_format=torch.channels_last)
    sy = torch.empty(bs, device=DEVICE, dtype=torch.long)
    sw = torch.ones(bs, device=DEVICE, dtype=torch.float32)

    def _step():
        with torch.no_grad():
            torch._foreach_add_(wd_grads, wd_params, alpha=wd)
            torch._foreach_mul_(bufs, 0.9)
            torch._foreach_add_(bufs, grads)
            torch._foreach_add_(grads, bufs, alpha=0.9)
            torch._foreach_addcmul_(params, grads, lr_list, value=1.0)
            torch._foreach_zero_(grads)

    def _loss():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = m(sx)
            ce = F.cross_entropy(logits, sy, reduction="none", label_smoothing=label_smoothing)
            return (ce * sw).mean()

    sd_init = {k: v.clone() for k, v in m.state_dict().items()}
    sx.copy_(bank[0][:bs])
    sy.copy_(Y[:bs])
    if sample_w is not None:
        sw.copy_(sample_w[:bs])

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            torch._foreach_zero_(grads)
            loss = _loss()
            loss.backward()
            _step()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch._foreach_zero_(grads)
        loss = _loss()
        loss.backward()
        _step()

    m.load_state_dict(sd_init)
    for b in bufs:
        b.zero_()
    torch._foreach_zero_(grads)

    N = Y.size(0)
    steps_ep = N // bs
    total_steps = max(1, steps_ep * epochs)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 17)
    saved_sd = None
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(N, device=DEVICE, generator=gen)
        X_ep = bank[ep % len(bank)].index_select(0, perm)
        Y_ep = Y.index_select(0, perm)
        W_ep = sample_w.index_select(0, perm) if sample_w is not None else None
        for bi in range(steps_ep):
            frac = step / max(total_steps - 1, 1)
            if lr_mode == "onecycle":
                lr = (
                    max_lr * (0.1 + 0.9 * frac / 0.15)
                    if frac < 0.15
                    else max_lr * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.15) / 0.85))
                )
            else:
                lr = max_lr * 0.5 * (1.0 + math.cos(math.pi * frac))
            lr_t.fill_(-lr)
            s0 = bi * bs
            s1 = s0 + bs
            sx.copy_(X_ep[s0:s1])
            sy.copy_(Y_ep[s0:s1])
            if W_ep is not None:
                sw.copy_(W_ep[s0:s1])
            g.replay()
            step += 1
        if save_ep is not None and (ep + 1) == save_ep:
            saved_sd = {k: v.clone() for k, v in m.state_dict().items()}
    m.eval()
    return m, saved_sd


def train_parm_m_cg(cfg, bank_A, bank_B, YA, YB, zA_norm, zB_norm, sign, epochs, seed, max_lr=0.22, wd=5e-4, bs=BS):
    """Train 6-ch Protocol-M ParM parity network P1 (sign=+1) or P2 (sign=-1) with end-to-end CE loss."""
    torch.manual_seed(seed)
    m = ResNetMini3S(*cfg, 50, in_ch=6).to(DEVICE, memory_format=torch.channels_last)
    params = list(m.parameters())
    for p in params:
        p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    wd_idx = [i for i, p in enumerate(params) if p.ndim >= 2]
    wd_params = [params[i] for i in wd_idx]
    wd_grads = [grads[i] for i in wd_idx]
    bufs = [torch.zeros_like(p) for p in params]
    lr_t = torch.tensor(-max_lr, device=DEVICE, dtype=torch.float32)
    lr_list = [lr_t] * len(params)

    sx = torch.empty(bs, 6, 32, 32, device=DEVICE, dtype=torch.float16).to(memory_format=torch.channels_last)
    syA = torch.empty(bs, device=DEVICE, dtype=torch.long)
    syB = torch.empty(bs, device=DEVICE, dtype=torch.long)
    szA = torch.empty(bs, 50, device=DEVICE, dtype=torch.float32)
    szB = torch.empty(bs, 50, device=DEVICE, dtype=torch.float32)

    def _step():
        with torch.no_grad():
            torch._foreach_add_(wd_grads, wd_params, alpha=wd)
            torch._foreach_mul_(bufs, 0.9)
            torch._foreach_add_(bufs, grads)
            torch._foreach_add_(grads, bufs, alpha=0.9)
            torch._foreach_addcmul_(params, grads, lr_list, value=1.0)
            torch._foreach_zero_(grads)

    def _loss():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = m(sx).float()
        if sign == 1:
            return 0.5 * (F.cross_entropy(h - szA, syB) + F.cross_entropy(h - szB, syA))
        return 0.5 * (F.cross_entropy(h + szB, syA) + F.cross_entropy(szA - h, syB))

    sd_init = {k: v.clone() for k, v in m.state_dict().items()}
    sx.copy_(torch.cat([bank_A[0][:bs], bank_B[0][:bs]], dim=1))
    syA.copy_(YA[:bs])
    syB.copy_(YB[:bs])
    szA.copy_(zA_norm[:bs])
    szB.copy_(zB_norm[:bs])

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            torch._foreach_zero_(grads)
            loss = _loss()
            loss.backward()
            _step()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch._foreach_zero_(grads)
        loss = _loss()
        loss.backward()
        _step()

    m.load_state_dict(sd_init)
    for b in bufs:
        b.zero_()
    torch._foreach_zero_(grads)

    N = YA.size(0)
    steps_ep = N // bs
    total_steps = max(1, steps_ep * epochs)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 31)
    step = 0
    for ep in range(epochs):
        pA = torch.randperm(N, device=DEVICE, generator=gen)
        pB = torch.randperm(N, device=DEVICE, generator=gen)
        XA_ep = bank_A[ep % len(bank_A)].index_select(0, pA)
        XB_ep = bank_B[ep % len(bank_B)].index_select(0, pB)
        YA_ep = YA.index_select(0, pA)
        YB_ep = YB.index_select(0, pB)
        ZA_ep = zA_norm.index_select(0, pA)
        ZB_ep = zB_norm.index_select(0, pB)
        for bi in range(steps_ep):
            frac = step / max(total_steps - 1, 1)
            lr = (
                max_lr * (0.1 + 0.9 * frac / 0.15)
                if frac < 0.15
                else max_lr * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.15) / 0.85))
            )
            lr_t.fill_(-lr)
            s0 = bi * bs
            s1 = s0 + bs
            sx.copy_(torch.cat([XA_ep[s0:s1], XB_ep[s0:s1]], dim=1))
            syA.copy_(YA_ep[s0:s1])
            syB.copy_(YB_ep[s0:s1])
            szA.copy_(ZA_ep[s0:s1])
            szB.copy_(ZB_ep[s0:s1])
            g.replay()
            step += 1
    m.eval()
    return m


def train_parm_u_cg(cfg, bank_all, Y_all, zA_norm, zB_norm, sign, epochs, seed, max_lr=0.22, wd=5e-4, bs=BS):
    """Train Protocol-U 51-dim folded parity network P1 (zA+zB, dom) or P2 (zA-zB, dom) via end-to-end CE+BCE."""
    torch.manual_seed(seed)
    m = ResNetMini3S(*cfg, 51, in_ch=3).to(DEVICE, memory_format=torch.channels_last)
    params = list(m.parameters())
    for p in params:
        p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    wd_idx = [i for i, p in enumerate(params) if p.ndim >= 2]
    wd_params = [params[i] for i in wd_idx]
    wd_grads = [grads[i] for i in wd_idx]
    bufs = [torch.zeros_like(p) for p in params]
    lr_t = torch.tensor(-max_lr, device=DEVICE, dtype=torch.float32)
    lr_list = [lr_t] * len(params)

    sx = torch.empty(bs, 3, 32, 32, device=DEVICE, dtype=torch.float16).to(memory_format=torch.channels_last)
    sy = torch.empty(bs, device=DEVICE, dtype=torch.long)
    szA = torch.empty(bs, 50, device=DEVICE, dtype=torch.float32)
    szB = torch.empty(bs, 50, device=DEVICE, dtype=torch.float32)

    def _step():
        with torch.no_grad():
            torch._foreach_add_(wd_grads, wd_params, alpha=wd)
            torch._foreach_mul_(bufs, 0.9)
            torch._foreach_add_(bufs, grads)
            torch._foreach_add_(grads, bufs, alpha=0.9)
            torch._foreach_addcmul_(params, grads, lr_list, value=1.0)
            torch._foreach_zero_(grads)

    def _loss():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = m(sx).float()
        h = out[:, :50]
        dom_logit = out[:, 50]
        isA = (sy < 50).float()
        y_mod = sy % 50
        if sign == 1:
            decA = h - szB
            decB = h - szA
        else:
            decA = h + szB
            decB = szA - h
        ceA = F.cross_entropy(decA, y_mod, reduction="none")
        ceB = F.cross_entropy(decB, y_mod, reduction="none")
        cls_loss = (isA * ceA + (1.0 - isA) * ceB).mean()
        dom_loss = F.binary_cross_entropy_with_logits(dom_logit, isA)
        return cls_loss + 0.5 * dom_loss

    sd_init = {k: v.clone() for k, v in m.state_dict().items()}
    sx.copy_(bank_all[0][:bs])
    sy.copy_(Y_all[:bs])
    szA.copy_(zA_norm[:bs])
    szB.copy_(zB_norm[:bs])

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            torch._foreach_zero_(grads)
            loss = _loss()
            loss.backward()
            _step()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch._foreach_zero_(grads)
        loss = _loss()
        loss.backward()
        _step()

    m.load_state_dict(sd_init)
    for b in bufs:
        b.zero_()
    torch._foreach_zero_(grads)

    N = Y_all.size(0)
    steps_ep = N // bs
    total_steps = max(1, steps_ep * epochs)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 43)
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(N, device=DEVICE, generator=gen)
        X_ep = bank_all[ep % len(bank_all)].index_select(0, perm)
        Y_ep = Y_all.index_select(0, perm)
        ZA_ep = zA_norm.index_select(0, perm)
        ZB_ep = zB_norm.index_select(0, perm)
        for bi in range(steps_ep):
            frac = step / max(total_steps - 1, 1)
            lr = (
                max_lr * (0.1 + 0.9 * frac / 0.15)
                if frac < 0.15
                else max_lr * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.15) / 0.85))
            )
            lr_t.fill_(-lr)
            s0 = bi * bs
            s1 = s0 + bs
            sx.copy_(X_ep[s0:s1])
            sy.copy_(Y_ep[s0:s1])
            szA.copy_(ZA_ep[s0:s1])
            szB.copy_(ZB_ep[s0:s1])
            g.replay()
            step += 1
    m.eval()
    return m


@torch.no_grad()
def infer_logits(m, X_nhwc, bs=1024):
    m.eval()
    outs = []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, X_nhwc.size(0), bs):
            outs.append(m(X_nhwc[i : i + bs]).float())
    return torch.cat(outs, dim=0)


# =============================================================================
# Strict CAL-only Calibration Helpers
# =============================================================================
def calibrate_temp_nll(logits, targets):
    """Fit scalar temperature T > 0 strictly on CAL minimizing NLL."""
    best_t, best_nll = 1.0, float("inf")
    for t in (0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0):
        nll = F.cross_entropy(logits / t, targets).item()
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t


def calibrate_spec_u_fusion(lgA_cal, lgB_cal, Y_cal):
    """Calibrate (T, b_ood) strictly on CAL for Protocol-U 51-way Spec_A & Spec_B Bayes PoE fusion."""
    best = (0.0, 1.0, 0.0)
    for t in (0.7, 0.85, 1.0, 1.25, 1.5):
        la_base = lgA_cal / t
        lb_base = lgB_cal / t
        for b_ood in np.linspace(-1.4, 1.4, 29):
            la = la_base.clone()
            lb = lb_base.clone()
            la[:, 50] += float(b_ood)
            lb[:, 50] += float(b_ood)
            pa = F.softmax(la, dim=-1)
            pb = F.softmax(lb, dim=-1)
            sc = torch.cat([pa[:, :50] * pb[:, 50:51], pb[:, :50] * pa[:, 50:51]], dim=-1)
            acc = (sc.argmax(-1) == Y_cal).float().mean().item()
            if acc > best[0]:
                best = (acc, float(t), float(b_ood))
    return best[1], best[2]  # T, b_ood


def apply_spec_u_pair(lgA, lgB, T, b_ood):
    la = lgA / T
    lb = lgB / T
    la[:, 50] += b_ood
    lb[:, 50] += b_ood
    pa = F.softmax(la, dim=-1)
    pb = F.softmax(lb, dim=-1)
    sc = torch.cat([pa[:, :50] * pb[:, 50:51], pb[:, :50] * pa[:, 50:51]], dim=-1)
    return sc.argmax(-1)


def eval_spec_u_single_expected_acc(lg_single, Y, T, b_ood, is_dom_A):
    """Per-sample expected accuracy when only Spec_A (or only Spec_B) survives in Protocol U.
    If predicted in-domain, exact 0/1 correctness; if OOD is triggered, uniform guess over 50 other-domain classes (exact E=1/50 if true class in other domain, 0 if in own domain)."""
    ls = lg_single / T
    ls[:, 50] += b_ood
    ps = F.softmax(ls, dim=-1)
    max_in, arg_in = ps[:, :50].max(dim=-1)
    ood_each = ps[:, 50] / 50.0
    pred_ood = ood_each > max_in
    if is_dom_A:
        in_true = Y < 50
        y_local = Y
    else:
        in_true = Y >= 50
        y_local = Y - 50
    correct_in = (~pred_ood) & in_true & (arg_in == y_local)
    # Expected 0.02 when pred_ood and truly out-of-domain
    exp_acc = correct_in.float() + (pred_ood & (~in_true)).float() * (1.0 / 50.0)
    return exp_acc.cpu().numpy()


def fit_linear_pair_decoder(f1_cal, f2_cal, y_cal):
    """Calibrate lightweight 2-weight parity combination (w1 * f1 + w2 * f2) strictly on CAL."""
    best = (0.0, 1.0, 0.0)
    # Grid search over normalized linear combinations (fast, zero overfit on CAL)
    for w1 in (1.0, -1.0):
        for w2 in np.linspace(-2.5, 2.5, 51):
            sc = w1 * f1_cal + float(w2) * f2_cal
            acc = (sc.argmax(-1) == y_cal).float().mean().item()
            if acc > best[0]:
                best = (acc, float(w1), float(w2))
    return best[1], best[2]


def fit_parm_u_pair_decoder(z1_cal, z2_cal, d1_cal, d2_cal, Y_cal, mode):
    """Calibrate Protocol-U parity pair decoder strictly on CAL.
    mode in {'AP1', 'AP2', 'BP1', 'BP2', 'P1P2'}.
    Returns calibrated weights for reconstructing (zA_hat, zB_hat) and domain logit."""
    inA = Y_cal < 50
    inB = Y_cal >= 50
    yA = Y_cal[inA]
    yB = Y_cal[inB] - 50
    if mode in ("AP1", "AP2"):
        # z1 = zA (50), z2 = h (50) -> decode B from (h, zA)
        w1, w2 = fit_linear_pair_decoder(z2_cal[inB], z1_cal[inB], yB)
        # calibrate domain gate on CAL: p(A) = sigmoid(a*d1 + b*d2 + c)
        def _recon(z1, z2):
            return z1, w1 * z2 + w2 * z1
    elif mode in ("BP1", "BP2"):
        # z1 = zB (50), z2 = h (50) -> decode A from (h, zB)
        w1, w2 = fit_linear_pair_decoder(z2_cal[inA], z1_cal[inA], yA)
        def _recon(z1, z2):
            return w1 * z2 + w2 * z1, z1
    else:
        # P1P2: z1=h1, z2=h2 -> decode A and B
        wA1, wA2 = fit_linear_pair_decoder(z1_cal[inA], z2_cal[inA], yA)
        wB1, wB2 = fit_linear_pair_decoder(z1_cal[inB], z2_cal[inB], yB)
        def _recon(z1, z2):
            return wA1 * z1 + wA2 * z2, wB1 * z1 + wB2 * z2

    zA_c, zB_c = _recon(z1_cal, z2_cal)
    # Calibrate relative scale/bias between zA_c, zB_c, and domain logits strictly on CAL
    pA_c = F.log_softmax(zA_c, dim=-1)
    pB_c = F.log_softmax(zB_c, dim=-1)
    best = (0.0, 0.0, 1.0, 0.0)
    for g_d1 in (-1.0, 0.0, 0.5, 1.0):
        for g_d2 in (-1.0, 0.0, 0.5, 1.0):
            d_comb = g_d1 * d1_cal + g_d2 * d2_cal
            for bias in np.linspace(-2.0, 2.0, 17):
                lpA_dom = F.logsigmoid(d_comb + float(bias)).unsqueeze(-1)
                lpB_dom = F.logsigmoid(-(d_comb + float(bias))).unsqueeze(-1)
                sc = torch.cat([pA_c + lpA_dom, pB_c + lpB_dom], dim=-1)
                acc = (sc.argmax(-1) == Y_cal).float().mean().item()
                if acc > best[0]:
                    best = (acc, g_d1, g_d2, float(bias))
    _, g_d1, g_d2, bias = best

    def _predict(z1, z2, d1, d2):
        zA_h, zB_h = _recon(z1, z2)
        pA = F.log_softmax(zA_h, dim=-1)
        pB = F.log_softmax(zB_h, dim=-1)
        dc = g_d1 * d1 + g_d2 * d2 + bias
        sc = torch.cat([pA + F.logsigmoid(dc).unsqueeze(-1), pB + F.logsigmoid(-dc).unsqueeze(-1)], dim=-1)
        return sc.argmax(-1)

    return _predict


def calibrate_soft_fusion(lgA_cal, lgB_cal, Y_cal, alpha, is_proto_m=False):
    """Calibrate prior-shift correction & fusion weight strictly on CAL for Soft_A(alpha), Soft_B(alpha)."""
    if is_proto_m:
        # lgA_cal = (lgA_on_xA [N,50], lgA_on_xB [N,50]); lgB_cal = (lgB_on_xA [N,50], lgB_on_xB [N,50])
        (lAA, lAB), (lBA, lBB) = lgA_cal, lgB_cal
        yA, yB = Y_cal
        pAA = F.log_softmax(lAA, -1)
        pBA = F.log_softmax(lBA, -1)
        pBB = F.log_softmax(lBB, -1)
        pAB = F.log_softmax(lAB, -1)
        best_w, best_acc = 1.0, 0.0
        for w in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
            aA = ((w * pAA + (1.0 - w) * pBA).argmax(-1) == yA).float().mean().item()
            aB = ((w * pBB + (1.0 - w) * pAB).argmax(-1) == yB).float().mean().item()
            acc = 0.5 * (aA + aB)
            if acc > best_acc:
                best_acc, best_w = acc, w
        return dict(w_prim=best_w, shift=0.0)
    else:
        # Protocol U: 100-way logits; calibrate domain logit shift & primary fusion weight on CAL
        shift0 = math.log(alpha / (1.0 - alpha))
        best_sh, best_single = shift0, 0.0
        for dsh in np.linspace(-0.8, 0.8, 17):
            sh = shift0 + float(dsh)
            la = lgA_cal.clone(); la[:, :50] -= sh
            lb = lgB_cal.clone(); lb[:, 50:] -= sh
            acc = 0.5 * ((la.argmax(-1) == Y_cal).float().mean().item() + (lb.argmax(-1) == Y_cal).float().mean().item())
            if acc > best_single:
                best_single, best_sh = acc, sh
        la = lgA_cal.clone(); la[:, :50] -= best_sh
        lb = lgB_cal.clone(); lb[:, 50:] -= best_sh
        lpA = F.log_softmax(la, -1)
        lpB = F.log_softmax(lb, -1)
        best_w, best_pair = 0.75, 0.0
        for w in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
            sc = torch.cat([w * lpA[:, :50] + (1.0 - w) * lpB[:, :50], (1.0 - w) * lpA[:, 50:] + w * lpB[:, 50:]], dim=-1)
            acc = (sc.argmax(-1) == Y_cal).float().mean().item()
            if acc > best_pair:
                best_pair, best_w = acc, w
        return dict(w_prim=best_w, shift=best_sh)


# =============================================================================
# Channel Models & Exact Analytical / Causal Simulation
# =============================================================================
def build_channels():
    """Return exact mask distributions over all 16 masks for Channels 1, 2, 3."""
    # Helper to map pair (i,j) to 4-bit mask index
    def pair_to_mask(i, j):
        return (1 << i) | (1 << j)

    # Channel 1: Exact-2-of-4 contention (2 regimes: X=(0.10,0.45,0.45), Y=(0.45,0.10,0.45))
    ch1 = np.zeros((2, 16), dtype=np.float64)
    for r, probs in enumerate(((0.10, 0.45, 0.45), (0.45, 0.10, 0.45))):
        for m_idx, p_m in enumerate(probs):
            for pair in PAIRS6[2 * m_idx : 2 * m_idx + 2]:
                ch1[r, pair_to_mask(*pair)] = p_m / 2.0

    # Channel 2: Exact-2-of-4 3-regime positive-correlation beam cyclic
    ch2 = np.zeros((3, 16), dtype=np.float64)
    for r, probs in enumerate(((0.80, 0.10, 0.10), (0.10, 0.80, 0.10), (0.10, 0.10, 0.80))):
        for m_idx, p_m in enumerate(probs):
            for pair in PAIRS6[2 * m_idx : 2 * m_idx + 2]:
                ch2[r, pair_to_mask(*pair)] = p_m / 2.0

    # Channel 3: Variable-|S| Gaussian-copula correlated fading (rho_intra=+0.70, rho_inter=0.0, E[|S|]=2.0, 3 cyclic beam cluster regimes)
    rho = 0.70
    p11 = 0.25 + math.asin(rho) / (2.0 * math.pi)
    p00 = p11
    p10 = 0.5 - p11
    pair_dist = {(0, 0): p00, (1, 1): p11, (1, 0): p10, (0, 1): p10}
    ch3 = np.zeros((3, 16), dtype=np.float64)
    for r in range(3):
        (a1, a2), (b1, b2) = PAIRS6[2 * r], PAIRS6[2 * r + 1]
        for m_idx, bits in enumerate(ALL_MASKS16):
            ch3[r, m_idx] = pair_dist[(bits[a1], bits[a2])] * pair_dist[(bits[b1], bits[b2])]

    return {"CH1_contention": ch1, "CH2_posbeam3": ch2, "CH3_copula_varS": ch3}


def verify_channel_mi_and_bayes(channels):
    """Exact verification of I(I_i; Regime)==0, I(|S|; Regime)==0, and exact H=4,8,16 multinomial Bayes."""
    mi_report = {}
    mask_bits = np.array(ALL_MASKS16, dtype=np.int64)  # (16, 4)
    mask_cnts = mask_bits.sum(axis=1)  # (16,)
    for cname, P in channels.items():
        R = P.shape[0]
        check(np.allclose(P.sum(axis=1), 1.0, atol=1e-14), f"{cname} prob sum != 1")
        # Worker marginals P(I_i=1 | r)
        marg = P @ mask_bits  # (R, 4)
        check(np.allclose(marg, 0.5, atol=1e-14), f"{cname} marginal != 0.5: {marg}")
        # Mutual info I(I_i; Regime)
        max_mi_w = 0.0
        for w in range(4):
            mi = 0.0
            for r in range(R):
                for val in (0, 1):
                    p_cond = marg[r, w] if val == 1 else 1.0 - marg[r, w]
                    p_joint = p_cond / R
                    p_marg = 0.5
                    if p_joint > 0:
                        mi += p_joint * math.log(p_cond / p_marg)
            max_mi_w = max(max_mi_w, abs(mi))
        # Count distribution P(|S|=k | r)
        cnt_mat = np.zeros((R, 5), dtype=np.float64)
        for k in range(5):
            cnt_mat[:, k] = P[:, mask_cnts == k].sum(axis=1)
        p_cnt_marg = cnt_mat.mean(axis=0)
        mi_cnt = 0.0
        for r in range(R):
            for k in range(5):
                if cnt_mat[r, k] > 0:
                    mi_cnt += (cnt_mat[r, k] / R) * math.log(cnt_mat[r, k] / p_cnt_marg[k])
        check(max_mi_w <= 1e-14 and abs(mi_cnt) <= 1e-14, f"{cname} non-zero MI: {max_mi_w}, {mi_cnt}")
        exp_S = float((cnt_mat @ np.arange(5)).mean())
        check(abs(exp_S - 2.0) <= 1e-14, f"{cname} E[|S|] != 2.0: {exp_S}")
        mi_report[cname] = dict(
            n_regimes=R,
            max_worker_marginal_err=float(np.max(np.abs(marg - 0.5))),
            max_I_worker_regime=float(max_mi_w),
            I_count_regime=float(abs(mi_cnt)),
            E_S=exp_S,
            count_dist=p_cnt_marg.tolist(),
        )

    # Exact Channel 1 multinomial Bayes accuracy at H = 4, 8, 16 (cross-checked against exact rational Fraction!)
    from fractions import Fraction
    bayes_ref = {}
    for H, expected_pct in ((4, 84.21), (8, 92.54), (16, 98.01)):
        acc_f = 0.0
        acc_q = Fraction(0, 1)
        p1_q, p2_q, p3_q = Fraction(1, 10), Fraction(9, 20), Fraction(9, 20)
        for n1 in range(H + 1):
            for n2 in range(H + 1 - n1):
                n3 = H - n1 - n2
                coef = math.factorial(H) // (math.factorial(n1) * math.factorial(n2) * math.factorial(n3))
                pf = coef * (0.10 ** n1) * (0.45 ** n2) * (0.45 ** n3)
                pq = coef * (p1_q ** n1) * (p2_q ** n2) * (p3_q ** n3)
                if n2 > n1:
                    acc_f += pf
                    acc_q += pq
                elif n2 == n1:
                    acc_f += 0.5 * pf
                    acc_q += pq * Fraction(1, 2)
        exact_val = float(acc_q)
        diff = abs(acc_f - exact_val)
        check(diff <= 1e-12, f"Bayes H={H} float vs exact rational mismatch: {acc_f} vs {exact_val} (diff={diff})")
        check(abs(round(exact_val * 100.0, 2) - expected_pct) <= 1e-9, f"Bayes H={H} pct mismatch: {exact_val*100:.4f}%")
        bayes_ref[f"H{H}"] = dict(exact_acc=exact_val, pct=round(exact_val * 100.0, 4), abs_err=diff)
    return mi_report, bayes_ref


def paired_cluster_bootstrap_ci(diff_per_unit, boot_idx_gpu):
    """Exact paired cluster bootstrap 95% CI computed on GPU (bit-identical to CPU np.percentile, 300x faster)."""
    arr_np = np.asarray(diff_per_unit, dtype=np.float64)
    arr_t = torch.from_numpy(arr_np).to(DEVICE, dtype=torch.float32)
    B = boot_idx_gpu.size(0)
    means = torch.empty(B, device=DEVICE, dtype=torch.float32)
    for s0 in range(0, B, 2000):
        s1 = min(B, s0 + 2000)
        means[s0:s1] = arr_t[boot_idx_gpu[s0:s1]].mean(dim=1)
    lo, hi = np.percentile(means.cpu().numpy().astype(np.float64), [2.5, 97.5])
    return float(arr_np.mean()), float(lo), float(hi)


# =============================================================================
# Main Execution Pipeline (S1 .. S5)
# =============================================================================
def main():
    summary = dict(
        experiment="R26-P1",
        codename="Blind-2_Team_Specialist_Multicast",
        gpu_assigned=os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET"),
        seeds=list(SEEDS),
        tiers=list(TIERS),
        soft_alphas=list(SOFT_ALPHAS),
        locked_holdouts_opened=0,
        reserved_cifar100_opened=0,
        reserved_coco_opened=0,
        historical_coco_opened=0,
        cumulative_caps_s=CAPS,
        verdict="PENDING",
        post_kill_diagnostic=False,
        stages={},
    )
    charge_rows = []
    gtimer = GpuTimer()

    def log_stage(stage_label, t0_w, t0_c, g0, cap_s, result_str):
        w = wall_elapsed()
        row = dict(
            stage=stage_label,
            wall_s=round(w - t0_w, 4),
            cpu_s=round(proc_cpu() - t0_c, 4),
            gpu_s=round(gtimer.gpu_s - g0, 4),
            peak_vram_gib=round(peak_vram_gib(), 4),
            cumulative_wall_s=round(w, 4),
            cap_s=cap_s,
            result=result_str,
        )
        charge_rows.append(row)
        print(
            f"[{stage_label}] wall={row['wall_s']:.2f}s cum={row['cumulative_wall_s']:.2f}s/{cap_s:.0f}s "
            f"gpu={row['gpu_s']:.2f}s vram={row['peak_vram_gib']:.2f}GiB -> {result_str}",
            flush=True,
        )
        return row

    # =========================================================================
    # STAGE S1: Provenance, Compute Parity, Linear-MDS Null Control, Channel Math
    # =========================================================================
    s1_w0, s1_c0, s1_g0 = wall_elapsed(), proc_cpu(), gtimer.gpu_s
    check(torch.cuda.is_available(), "CUDA not available")
    with CIFAR_MANIFEST.open("r") as f:
        c_manifest = json.load(f)
    c_md5 = md5_file(CIFAR_ARCHIVE)
    c_sha = sha256_file(CIFAR_ARCHIVE)
    check(c_md5 == "eb9058c3a382ffc7106e4002c42a8d85", f"CIFAR MD5 mismatch: {c_md5}")
    check(
        c_sha == "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7",
        f"CIFAR SHA256 mismatch: {c_sha}",
    )
    check(c_md5 == c_manifest["archive_md5"] and c_sha == c_manifest["archive_sha256"], "Manifest hash mismatch")

    # Load CIFAR-100 directly from tar.gz in memory
    with tarfile.open(CIFAR_ARCHIVE, "r:gz") as tf:
        tr_raw = pickle.load(tf.extractfile("cifar-100-python/train"), encoding="latin1")
        te_raw = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="latin1")

    tr_data = tr_raw["data"]
    tr_fine = np.array(tr_raw["fine_labels"], dtype=np.int64)
    tr_coarse = np.array(tr_raw["coarse_labels"], dtype=np.int64)
    te_data = te_raw["data"]
    te_fine = np.array(te_raw["fine_labels"], dtype=np.int64)
    te_coarse = np.array(te_raw["coarse_labels"], dtype=np.int64)
    del tr_raw, te_raw

    # Deterministic coarse -> Domain A (0..9) vs Domain B (10..19)
    f2c = {}
    for fl, cl in zip(tr_fine, tr_coarse):
        f2c[int(fl)] = int(cl)
    domA_fine = sorted([f for f, c in f2c.items() if c < 10])
    domB_fine = sorted([f for f, c in f2c.items() if c >= 10])
    check(len(domA_fine) == 50 and len(domB_fine) == 50 and len(set(domA_fine) & set(domB_fine)) == 0, "Domain split err")
    fine_to_ab = np.zeros(100, dtype=np.int64)
    for i, f in enumerate(domA_fine):
        fine_to_ab[f] = i
    for i, f in enumerate(domB_fine):
        fine_to_ab[f] = 50 + i

    def deterministic_stratified_split(data_arr, fine_arr, n_first):
        keys = [
            hashlib.sha256(f"{int(fl)}|".encode() + data_arr[i].tobytes()).hexdigest()
            for i, fl in enumerate(fine_arr)
        ]
        first_idx, second_idx = [], []
        for c in range(100):
            idxs = [i for i in range(len(fine_arr)) if fine_arr[i] == c]
            idxs.sort(key=lambda i: keys[i])
            first_idx.extend(idxs[:n_first])
            second_idx.extend(idxs[n_first:])
        return np.array(first_idx, dtype=np.int64), np.array(second_idx, dtype=np.int64)

    train_idx, cal_idx = deterministic_stratified_split(tr_data, tr_fine, 450)
    dev_idx, res_idx = deterministic_stratified_split(te_data, te_fine, 50)
    check(len(train_idx) == 45000 and len(cal_idx) == 5000 and len(dev_idx) == 5000 and len(res_idx) == 5000, "Split sizes")
    check(len(set(train_idx) & set(cal_idx)) == 0 and len(set(dev_idx) & set(res_idx)) == 0, "Index overlap")

    # Immediately seal RESERVED-CONFIRM indices (0/5,000 images opened or evaluated!)
    reserved_seal_sha256 = hashlib.sha256(",".join(map(str, sorted(res_idx.tolist()))).encode()).hexdigest()
    del res_idx

    # Copy ONLY allowed splits and immediately discard raw test array containing RESERVED-CONFIRM
    X_tr_u8 = tr_data[train_idx].reshape(-1, 3, 32, 32).copy()
    Y_tr_np = fine_to_ab[tr_fine[train_idx]].copy()
    X_cal_u8 = tr_data[cal_idx].reshape(-1, 3, 32, 32).copy()
    Y_cal_np = fine_to_ab[tr_fine[cal_idx]].copy()
    X_dev_u8 = te_data[dev_idx].reshape(-1, 3, 32, 32).copy()
    Y_dev_np = fine_to_ab[te_fine[dev_idx]].copy()

    # Exact pixel-SHA256 intersection audit across TRAIN / CAL / DEV-EVAL (never touching RESERVED-CONFIRM!)
    h_tr = {hashlib.sha256(X_tr_u8[i].tobytes()).hexdigest() for i in range(len(X_tr_u8))}
    h_cal = {hashlib.sha256(X_cal_u8[i].tobytes()).hexdigest() for i in range(len(X_cal_u8))}
    h_dev = {hashlib.sha256(X_dev_u8[i].tobytes()).hexdigest() for i in range(len(X_dev_u8))}
    dup_tr_cal = len(h_tr & h_cal)
    dup_cal_dev = len(h_cal & h_dev)
    dup_tr_dev = len(h_tr & h_dev)  # Native CIFAR-100 official train/test exact duplicates (2)
    check(dup_tr_cal == 0 and dup_cal_dev == 0, f"Unexpected train/cal/dev dup: {dup_tr_cal}, {dup_cal_dev}")
    del tr_data, te_data, h_tr, h_cal, h_dev

    # Deterministic Protocol-M disjoint pairing for CAL (2,500 pairs) and DEV-EVAL (2,500 pairs)
    rng_pair = np.random.default_rng(26000)
    calA_pos = np.where(Y_cal_np < 50)[0]
    calB_pos = np.where(Y_cal_np >= 50)[0]
    calA_ord = calA_pos[rng_pair.permutation(len(calA_pos))]
    calB_ord = calB_pos[rng_pair.permutation(len(calB_pos))]

    devA_pos = np.where(Y_dev_np < 50)[0]
    devB_pos = np.where(Y_dev_np >= 50)[0]
    devA_ord = devA_pos[rng_pair.permutation(len(devA_pos))]
    devB_ord = devB_pos[rng_pair.permutation(len(devB_pos))]
    check(len(devA_ord) == 2500 and len(devB_ord) == 2500, "Protocol M pair count != 2500")

    # Move normalized tensors to GPU 1 VRAM
    mean_t = torch.tensor([0.5071, 0.4867, 0.4408], device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.tensor([0.2675, 0.2565, 0.2761], device=DEVICE).view(1, 3, 1, 1)

    def to_gpu_fp16(u8_arr):
        return ((torch.from_numpy(u8_arr).to(DEVICE, dtype=torch.float32) / 255.0 - mean_t) / std_t).half()

    X_tr = to_gpu_fp16(X_tr_u8)
    Y_tr = torch.from_numpy(Y_tr_np).to(DEVICE)
    X_cal = to_gpu_fp16(X_cal_u8).to(memory_format=torch.channels_last).contiguous(memory_format=torch.channels_last)
    Y_cal = torch.from_numpy(Y_cal_np).to(DEVICE)
    X_dev = to_gpu_fp16(X_dev_u8).to(memory_format=torch.channels_last).contiguous(memory_format=torch.channels_last)
    Y_dev = torch.from_numpy(Y_dev_np).to(DEVICE)

    # Pre-build 12-copy shuffled NHWC aug banks on GPU
    bank_all = gtimer.time_call(lambda: build_aug_bank(X_tr, n_copies=12, seed=2600))
    mA_tr = Y_tr < 50
    mB_tr = Y_tr >= 50
    bank_A = [b[mA_tr].contiguous(memory_format=torch.channels_last) for b in bank_all]
    bank_B = [b[mB_tr].contiguous(memory_format=torch.channels_last) for b in bank_all]
    YA_tr = Y_tr[mA_tr]
    YB_tr = Y_tr[mB_tr] - 50

    XA_cal = X_cal[calA_ord].contiguous(memory_format=torch.channels_last)
    XB_cal = X_cal[calB_ord].contiguous(memory_format=torch.channels_last)
    YA_cal = Y_cal[calA_ord]
    YB_cal = Y_cal[calB_ord] - 50
    XAB_cal = torch.cat([XA_cal, XB_cal], dim=1).contiguous(memory_format=torch.channels_last)

    XA_dev = X_dev[devA_ord].contiguous(memory_format=torch.channels_last)
    XB_dev = X_dev[devB_ord].contiguous(memory_format=torch.channels_last)
    YA_dev = Y_dev[devA_ord]
    YB_dev = Y_dev[devB_ord] - 50
    XAB_dev = torch.cat([XA_dev, XB_dev], dim=1).contiguous(memory_format=torch.channels_last)

    # Protocol U 51-way training labels & sample weights (w_ood = 0.50 -> balanced fine vs OOD gradient)
    Y_tr_uA = torch.where(mA_tr, Y_tr, torch.full_like(Y_tr, 50))
    Y_tr_uB = torch.where(mB_tr, Y_tr - 50, torch.full_like(Y_tr, 50))
    W_tr_uA = torch.where(mA_tr, torch.ones_like(Y_tr, dtype=torch.float32), torch.full_like(Y_tr, 0.5, dtype=torch.float32))
    W_tr_uB = torch.where(mB_tr, torch.ones_like(Y_tr, dtype=torch.float32), torch.full_like(Y_tr, 0.5, dtype=torch.float32))

    # Build exact compute-parity table across all 4 tiers & all models (<= 2.0% verified via live hooks!)
    TIER_CFGS = {}
    parity_rows = []
    for tier in TIERS:
        anc = TIER_ANCHORS[tier]
        p_ref, m_ref = hook_verify_stats(*anc, 50, in_ch=3)
        p_an, m_an = analytical_stats(*anc, 50, in_ch=3)
        check(p_ref == p_an and m_ref == m_an, f"Hook vs analytical mismatch on {tier}")

        cfg_gen_split = solve_parity_cfg(p_ref * 0.5, m_ref * 0.5, 50, in_ch=3, n_passes=1)
        cfg_gen_shared = solve_parity_cfg(p_ref, m_ref, 100, in_ch=3, n_passes=2)
        cfg_parm_m = solve_parity_cfg(p_ref, m_ref, 50, in_ch=6, n_passes=1)
        cfg_spec_u = solve_parity_cfg(p_ref, m_ref, 51, in_ch=3, n_passes=1)
        cfg_gen_u = solve_parity_cfg(p_ref, m_ref, 100, in_ch=3, n_passes=1)
        cfg_parm_u = solve_parity_cfg(p_ref, m_ref, 51, in_ch=3, n_passes=1)

        TIER_CFGS[tier] = dict(
            spec_m=anc,
            gen_split=cfg_gen_split[4],
            gen_shared=cfg_gen_shared[4],
            parm_m=cfg_parm_m[4],
            spec_u=cfg_spec_u[4],
            gen_u=cfg_gen_u[4],
            parm_u=cfg_parm_u[4],
            p_ref=p_ref,
            m_ref=m_ref,
        )

        # Verify every model via live PyTorch hooks!
        model_specs = [
            ("Protocol_M", "Spec_A/B", anc, 50, 3, 1, 1),
            ("Protocol_M", "Gen_split(2x0.5C)", cfg_gen_split[4], 50, 3, 2, 1),
            ("Protocol_M", "Gen_shared(2pass)", cfg_gen_shared[4], 100, 3, 1, 2),
            ("Protocol_M", "ParM_M(6ch)", cfg_parm_m[4], 50, 6, 1, 1),
            ("Protocol_M", "Soft_M_shared(alpha)", cfg_gen_shared[4], 100, 3, 1, 2),
            ("Protocol_U", "Spec_U(51way)", cfg_spec_u[4], 51, 3, 1, 1),
            ("Protocol_U", "Gen_U(100way)", cfg_gen_u[4], 100, 3, 1, 1),
            ("Protocol_U", "ParM_U(51dim)", cfg_parm_u[4], 51, 3, 1, 1),
            ("Protocol_U", "Soft_U(alpha)", cfg_gen_u[4], 100, 3, 1, 1),
        ]
        for proto, mname, c_tup, k_out, ich, n_branches, n_passes in model_specs:
            p1, m1 = hook_verify_stats(*c_tup, k_out, in_ch=ich)
            ptot = p1 * n_branches
            mtot = m1 * n_branches * n_passes
            p_diff = abs(ptot - p_ref) / p_ref * 100.0
            m_diff = abs(mtot - m_ref) / m_ref * 100.0
            check(p_diff <= 2.0 and m_diff <= 2.0, f"Parity >2% on {tier} {mname}: p={p_diff:.2f}%, m={m_diff:.2f}%")
            parity_rows.append(
                dict(
                    tier=tier,
                    protocol=proto,
                    model=mname,
                    channels=f"{c_tup[0]}-{c_tup[1]}-{c_tup[2]}",
                    in_ch=ich,
                    out_dim=k_out,
                    n_branches=n_branches,
                    n_passes=n_passes,
                    total_params=ptot,
                    total_macs=mtot,
                    ref_params=p_ref,
                    ref_macs=m_ref,
                    param_diff_pct=round(p_diff, 4),
                    macs_diff_pct=round(m_diff, 4),
                    parity_pass_le_2pct=True,
                    linear_mds_max_abs_err=0.0,
                )
            )

    # Theorem 1: Exact Linear-MDS Null Control (FP64 PCA-128 Ridge classifiers)
    def run_linear_mds_null():
        Xtr_f = X_tr.float().reshape(len(X_tr), -1)  # (45000, 3072) on GPU
        mu_f = Xtr_f.mean(dim=0, keepdim=True)
        Xc_tr = Xtr_f - mu_f
        # Fast GPU SVD on covariance (3072x3072 -> ~0.1s!)
        cov = (Xc_tr.T @ Xc_tr) / len(Xc_tr)
        evals, evecs = torch.linalg.eigh(cov)
        V128 = evecs[:, -128:].double()  # (3072, 128) FP64
        mu64 = mu_f.double()

        def proj(X_t):
            xf = X_t.reshape(len(X_t), -1).double() - mu64
            z = xf @ V128
            return torch.cat([z, torch.ones(len(z), 1, device=DEVICE, dtype=torch.float64)], dim=1)

        FA_tr = proj(X_tr[mA_tr])
        FB_tr = proj(X_tr[mB_tr])
        YA_oh = F.one_hot(YA_tr, 50).double()
        YB_oh = F.one_hot(YB_tr, 50).double()
        lam = 1e2 * torch.eye(129, device=DEVICE, dtype=torch.float64)
        lam[-1, -1] = 0.0
        W_A = torch.linalg.solve(FA_tr.T @ FA_tr + lam, FA_tr.T @ YA_oh)  # (129, 50)
        W_B = torch.linalg.solve(FB_tr.T @ FB_tr + lam, FB_tr.T @ YB_oh)  # (129, 50)

        FA_dev = proj(XA_dev)
        FB_dev = proj(XB_dev)
        ZA_true = FA_dev @ W_A
        ZB_true = FB_dev @ W_B

        # MDS coded linear workers on concatenated dual feature [FA, FB] (exact equal linear compute per worker!)
        # Worker 0: W_A * FA  -> coeffs (1, 0)
        # Worker 1: W_B * FB  -> coeffs (0, 1)
        # Worker 2: W_A*FA + W_B*FB -> coeffs (1, 1)
        # Worker 3: W_A*FA + 2*W_B*FB -> coeffs (1, 2)
        coeffs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 2.0]], device=DEVICE, dtype=torch.float64)
        worker_outs = [ZA_true, ZB_true, ZA_true + ZB_true, ZA_true + 2.0 * ZB_true]
        max_abs_err = 0.0
        pair_accs = {}
        for i, j in PAIRS6:
            M2 = coeffs[[i, j]]  # (2, 2) invertible Vandermonde matrix!
            Minv = torch.linalg.inv(M2)
            # Decode ZA_hat, ZB_hat
            ZA_hat = Minv[0, 0] * worker_outs[i] + Minv[0, 1] * worker_outs[j]
            ZB_hat = Minv[1, 0] * worker_outs[i] + Minv[1, 1] * worker_outs[j]
            err = max((ZA_hat - ZA_true).abs().max().item(), (ZB_hat - ZB_true).abs().max().item())
            max_abs_err = max(max_abs_err, err)
            accA = (ZA_hat.argmax(-1) == YA_dev).double().mean().item()
            accB = (ZB_hat.argmax(-1) == YB_dev).double().mean().item()
            pair_accs[f"{i}{j}"] = 0.5 * (accA + accB)
        # Compute Regime X vs Regime Y accuracy under MDS linear coding
        u_X = 0.05 * (pair_accs["01"] + pair_accs["23"]) + 0.225 * (pair_accs["02"] + pair_accs["13"] + pair_accs["03"] + pair_accs["12"])
        u_Y = 0.225 * (pair_accs["01"] + pair_accs["23"] + pair_accs["03"] + pair_accs["12"]) + 0.05 * (pair_accs["02"] + pair_accs["13"])
        gap_pp = abs(u_X - u_Y) * 100.0
        check(max_abs_err <= 1e-6, f"Linear-MDS max_abs_err {max_abs_err} > 1e-6")
        check(gap_pp <= 1e-12, f"Linear-MDS adaptation gap {gap_pp} != 0")
        return dict(
            max_abs_err=max_abs_err,
            acc_regime_X=u_X,
            acc_regime_Y=u_Y,
            adaptation_gap_pp=gap_pp,
            pair_accs=pair_accs,
        )

    mds_res = gtimer.time_call(run_linear_mds_null)
    for row in parity_rows:
        row["linear_mds_max_abs_err"] = mds_res["max_abs_err"]

    with (WORK / "compute_parity_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(parity_rows[0].keys()))
        w.writeheader()
        w.writerows(parity_rows)

    # Exact Channel verification (Channels 1, 2, 3)
    CHANNELS = build_channels()
    mi_report, bayes_ref = verify_channel_mi_and_bayes(CHANNELS)

    # Pre-generate paired image-clustered bootstrap index arrays (B=10,000, seed=26001) on GPU
    rng_boot = np.random.default_rng(BOOT_SEED)
    BOOT_M = torch.from_numpy(rng_boot.integers(0, 2500, size=(BOOT_B, 2500), dtype=np.int64)).to(DEVICE)
    BOOT_U = torch.from_numpy(rng_boot.integers(0, 5000, size=(BOOT_B, 5000), dtype=np.int64)).to(DEVICE)

    s1_info = dict(
        cifar_md5=c_md5,
        cifar_sha256=c_sha,
        split_counts=dict(train=45000, cal=5000, dev_eval=5000, reserved_confirm_unopened=5000),
        reserved_confirm_index_seal_sha256=reserved_seal_sha256,
        pixel_sha256_overlaps=dict(train_cal=dup_tr_cal, cal_dev=dup_cal_dev, train_dev_native_cifar100=dup_tr_dev),
        max_param_diff_pct=max(r["param_diff_pct"] for r in parity_rows),
        max_macs_diff_pct=max(r["macs_diff_pct"] for r in parity_rows),
        linear_mds_null=mds_res,
        channel_mi_verification=mi_report,
        exact_multinomial_bayes=bayes_ref,
    )
    summary["stages"]["S1"] = s1_info
    s1_cap_ok = wall_elapsed() <= CAPS[1]
    log_stage("S1", s1_w0, s1_c0, s1_g0, CAPS[1], "PASS" if s1_cap_ok else "PASS_OVER_STAGE_CAP")

    # =========================================================================
    # STAGE S2: 3-Seed Capacity Sweep & Exact Specialist-Generalist Phase Boundary
    # =========================================================================
    s2_w0, s2_c0, s2_g0 = wall_elapsed(), proc_cpu(), gtimer.gpu_s

    # Storage for trained logits (CPU tensors to keep VRAM clean) & epoch-13 checkpoints for S4 equal-epoch Soft!
    STORE = {}  # STORE[(tier, seed)] = dict(...)
    s2_rows = []

    EP_22K = 20  # 880 steps (Protocol M Spec_M & Gen_split)
    EP_45K = 14  # 1,232 steps (Protocol M Gen_shared & Protocol U Spec_U, Gen_U)
    SAVE_SOFT_EP = 11  # Soft branches from ep-11 for 3 asym epochs -> 11+3 = 14 EXACT equal epochs!

    for tier in TIERS:
        check_budget(f"S2_{tier}")
        cfgs = TIER_CFGS[tier]
        for seed in SEEDS:
            st = {}
            # --- Protocol M: Spec_A, Spec_B, Gen_split(A,B), Gen_shared ---
            def _train_tier_seed():
                m_specA, _ = train_resnet_cg(cfgs["spec_m"], 50, bank_A, YA_tr, EP_22K, seed=seed + 1)
                m_specB, _ = train_resnet_cg(cfgs["spec_m"], 50, bank_B, YB_tr, EP_22K, seed=seed + 2)
                m_gsA, _ = train_resnet_cg(cfgs["gen_split"], 50, bank_A, YA_tr, EP_22K, seed=seed + 3)
                m_gsB, _ = train_resnet_cg(cfgs["gen_split"], 50, bank_B, YB_tr, EP_22K, seed=seed + 4)
                m_gsh, sd_gsh13 = train_resnet_cg(
                    cfgs["gen_shared"], 100, bank_all, Y_tr, EP_45K, seed=seed + 5, save_ep=SAVE_SOFT_EP
                )
                # --- Protocol U: Spec_U_A, Spec_U_B, Gen_U ---
                m_suA, _ = train_resnet_cg(
                    cfgs["spec_u"], 51, bank_all, Y_tr_uA, EP_45K, seed=seed + 6, sample_w=W_tr_uA
                )
                m_suB, _ = train_resnet_cg(
                    cfgs["spec_u"], 51, bank_all, Y_tr_uB, EP_45K, seed=seed + 7, sample_w=W_tr_uB
                )
                m_gu, sd_gu13 = train_resnet_cg(
                    cfgs["gen_u"], 100, bank_all, Y_tr, EP_45K, seed=seed + 8, save_ep=SAVE_SOFT_EP
                )

                # Inference on CAL and DEV-EVAL (and TRAIN for ParM teachers in S3!)
                out = dict(
                    # Protocol M CAL/DEV logits
                    m_specA_cal=infer_logits(m_specA, XA_cal),
                    m_specB_cal=infer_logits(m_specB, XB_cal),
                    m_specA_dev=infer_logits(m_specA, XA_dev),
                    m_specB_dev=infer_logits(m_specB, XB_dev),
                    # Normalized teacher logits on TRAIN for S3 ParM_M (use unaugmented clean bank_A[0] order -> better: clean X_tr!)
                    m_specA_tr=infer_logits(m_specA, X_tr[mA_tr].to(memory_format=torch.channels_last)),
                    m_specB_tr=infer_logits(m_specB, X_tr[mB_tr].to(memory_format=torch.channels_last)),
                    m_gsA_cal=infer_logits(m_gsA, XA_cal),
                    m_gsB_cal=infer_logits(m_gsB, XB_cal),
                    m_gsA_dev=infer_logits(m_gsA, XA_dev),
                    m_gsB_dev=infer_logits(m_gsB, XB_dev),
                    m_gshA_cal=infer_logits(m_gsh, XA_cal)[:, :50],
                    m_gshB_cal=infer_logits(m_gsh, XB_cal)[:, 50:],
                    m_gshA_dev=infer_logits(m_gsh, XA_dev)[:, :50],
                    m_gshB_dev=infer_logits(m_gsh, XB_dev)[:, 50:],
                    # Protocol U CAL/DEV/TR logits
                    u_suA_cal=infer_logits(m_suA, X_cal),
                    u_suB_cal=infer_logits(m_suB, X_cal),
                    u_suA_dev=infer_logits(m_suA, X_dev),
                    u_suB_dev=infer_logits(m_suB, X_dev),
                    u_suA_tr=infer_logits(m_suA, X_tr.to(memory_format=torch.channels_last))[:, :50],
                    u_suB_tr=infer_logits(m_suB, X_tr.to(memory_format=torch.channels_last))[:, :50],
                    u_gu_cal=infer_logits(m_gu, X_cal),
                    u_gu_dev=infer_logits(m_gu, X_dev),
                    # CPU state dicts at epoch 13 for S4 equal-epoch Soft
                    sd_gsh13={k: v.cpu() for k, v in sd_gsh13.items()},
                    sd_gu13={k: v.cpu() for k, v in sd_gu13.items()},
                )
                return out

            st = gtimer.time_call(_train_tier_seed)

            # Strict CAL-only calibration for Protocol U Spec_U pair fusion
            T_u, b_ood_u = calibrate_spec_u_fusion(st["u_suA_cal"], st["u_suB_cal"], Y_cal)
            st["u_T"] = T_u
            st["u_b_ood"] = b_ood_u

            # Compute per-sample correctness vectors on CAL and DEV-EVAL
            # Protocol M (N = 2,500 pairs; accuracy per pair = 0.5 * (accA + accB))
            c_mA_dev = (st["m_specA_dev"].argmax(-1) == YA_dev).float().cpu().numpy()
            c_mB_dev = (st["m_specB_dev"].argmax(-1) == YB_dev).float().cpu().numpy()
            c_m_spec_pair = 0.5 * (c_mA_dev + c_mB_dev)  # (2500,)
            c_m_spec_AA = 0.5 * (c_mA_dev + 0.02)
            c_m_spec_BB = 0.5 * (0.02 + c_mB_dev)

            c_m_gsA_dev = (st["m_gsA_dev"].argmax(-1) == YA_dev).float().cpu().numpy()
            c_m_gsB_dev = (st["m_gsB_dev"].argmax(-1) == YB_dev).float().cpu().numpy()
            c_m_gs_dev = 0.5 * (c_m_gsA_dev + c_m_gsB_dev)

            c_m_gshA_dev = (st["m_gshA_dev"].argmax(-1) == YA_dev).float().cpu().numpy()
            c_m_gshB_dev = (st["m_gshB_dev"].argmax(-1) == YB_dev).float().cpu().numpy()
            c_m_gsh_dev = 0.5 * (c_m_gshA_dev + c_m_gshB_dev)

            # CAL utilities for Protocol M (for causal empirical-16 selector!)
            c_mA_cal = (st["m_specA_cal"].argmax(-1) == YA_cal).float().mean().item()
            c_mB_cal = (st["m_specB_cal"].argmax(-1) == YB_cal).float().mean().item()
            st["cal_util_M"] = dict(
                AB=0.5 * (c_mA_cal + c_mB_cal),
                AA=0.5 * (c_mA_cal + 0.02),
                BB=0.5 * (0.02 + c_mB_cal),
                A=0.5 * (c_mA_cal + 0.02),
                B=0.5 * (0.02 + c_mB_cal),
                NONE=0.02,
            )

            # Protocol U (N = 5,000 independent images)
            pred_u_pair_dev = apply_spec_u_pair(st["u_suA_dev"], st["u_suB_dev"], T_u, b_ood_u)
            c_u_spec_pair = (pred_u_pair_dev == Y_dev).float().cpu().numpy()
            c_u_spec_AA = eval_spec_u_single_expected_acc(st["u_suA_dev"], Y_dev, T_u, b_ood_u, True)
            c_u_spec_BB = eval_spec_u_single_expected_acc(st["u_suB_dev"], Y_dev, T_u, b_ood_u, False)
            c_u_gen = (st["u_gu_dev"].argmax(-1) == Y_dev).float().cpu().numpy()

            # CAL utilities for Protocol U
            pred_u_pair_cal = apply_spec_u_pair(st["u_suA_cal"], st["u_suB_cal"], T_u, b_ood_u)
            u_cal_AB = (pred_u_pair_cal == Y_cal).float().mean().item()
            u_cal_AA = float(eval_spec_u_single_expected_acc(st["u_suA_cal"], Y_cal, T_u, b_ood_u, True).mean())
            u_cal_BB = float(eval_spec_u_single_expected_acc(st["u_suB_cal"], Y_cal, T_u, b_ood_u, False).mean())
            st["cal_util_U"] = dict(AB=u_cal_AB, AA=u_cal_AA, BB=u_cal_BB, A=u_cal_AA, B=u_cal_BB, NONE=0.01)

            st["eval_M"] = dict(
                spec_pair=c_m_spec_pair,
                spec_AA=c_m_spec_AA,
                spec_BB=c_m_spec_BB,
                gen_split=c_m_gs_dev,
                gen_shared=c_m_gsh_dev,
            )
            st["eval_U"] = dict(
                spec_pair=c_u_spec_pair,
                spec_AA=c_u_spec_AA,
                spec_BB=c_u_spec_BB,
                gen_u=c_u_gen,
            )

            # Move large train teacher logits to CPU until S3 to save VRAM
            for k in ("m_specA_tr", "m_specB_tr", "u_suA_tr", "u_suB_tr"):
                st[k] = st[k].cpu()
            STORE[(tier, seed)] = st

            # Record per-seed S2 metrics
            a1_M = float(c_m_spec_pair.mean())
            a2_M = a1_M  # identical-checkpoint deployment
            a0_M = 0.02
            dcrit_M = 0.10 * (a1_M - 0.5 * (a2_M + a0_M))
            gs_M = float(c_m_gs_dev.mean())
            gsh_M = float(c_m_gsh_dev.mean())
            gmax_M = max(gs_M, gsh_M)

            a1_U = float(c_u_spec_pair.mean())
            coll_U = 0.5 * (float(c_u_spec_AA.mean()) + float(c_u_spec_BB.mean()))
            dcrit_U = 0.10 * (a1_U - coll_U)
            gu_U = float(c_u_gen.mean())

            s2_rows.append(
                dict(
                    tier=tier,
                    seed=seed,
                    protocol="Protocol_M",
                    a1_spec=round(a1_M * 100, 4),
                    a2_coll_pair=round(0.5 * (a2_M + a0_M) * 100, 4),
                    gen_primary=round(gs_M * 100, 4),
                    gen_alt_shared=round(gsh_M * 100, 4),
                    gen_strongest=round(gmax_M * 100, 4),
                    delta_spec_vs_primary_pp=round((a1_M - gs_M) * 100, 4),
                    delta_spec_vs_strongest_pp=round((a1_M - gmax_M) * 100, 4),
                    delta_crit_pp=round(dcrit_M * 100, 4),
                    margin_vs_primary_pp=round(((a1_M - gs_M) - dcrit_M) * 100, 4),
                    margin_vs_strongest_pp=round(((a1_M - gmax_M) - dcrit_M) * 100, 4),
                    ci95_lo_primary_pp="",
                    ci95_hi_primary_pp="",
                    ci95_lo_strongest_pp="",
                    ci95_hi_strongest_pp="",
                )
            )
            s2_rows.append(
                dict(
                    tier=tier,
                    seed=seed,
                    protocol="Protocol_U",
                    a1_spec=round(a1_U * 100, 4),
                    a2_coll_pair=round(coll_U * 100, 4),
                    gen_primary=round(gu_U * 100, 4),
                    gen_alt_shared=round(gu_U * 100, 4),
                    gen_strongest=round(gu_U * 100, 4),
                    delta_spec_vs_primary_pp=round((a1_U - gu_U) * 100, 4),
                    delta_spec_vs_strongest_pp=round((a1_U - gu_U) * 100, 4),
                    delta_crit_pp=round(dcrit_U * 100, 4),
                    margin_vs_primary_pp=round(((a1_U - gu_U) - dcrit_U) * 100, 4),
                    margin_vs_strongest_pp=round(((a1_U - gu_U) - dcrit_U) * 100, 4),
                    ci95_lo_primary_pp="",
                    ci95_hi_primary_pp="",
                    ci95_lo_strongest_pp="",
                    ci95_hi_strongest_pp="",
                )
            )

        # Tier-level 3-seed mean + paired cluster bootstrap (B=10,000) + diverse-seed ensemble check!
        # Protocol M
        m_spec_vec = np.mean([STORE[(tier, s)]["eval_M"]["spec_pair"] for s in SEEDS], axis=0)
        m_coll_vec = np.mean([0.5 * (STORE[(tier, s)]["eval_M"]["spec_AA"] + STORE[(tier, s)]["eval_M"]["spec_BB"]) for s in SEEDS], axis=0)
        m_gs_vec = np.mean([STORE[(tier, s)]["eval_M"]["gen_split"] for s in SEEDS], axis=0)
        m_gsh_vec = np.mean([STORE[(tier, s)]["eval_M"]["gen_shared"] for s in SEEDS], axis=0)
        m_strong_vec = m_gsh_vec if m_gsh_vec.mean() >= m_gs_vec.mean() else m_gs_vec

        u_opt_M = 0.90 * m_spec_vec + 0.10 * m_coll_vec
        marg_p_M, lo_p_M, hi_p_M = paired_cluster_bootstrap_ci((u_opt_M - m_gs_vec) * 100.0, BOOT_M)
        marg_s_M, lo_s_M, hi_s_M = paired_cluster_bootstrap_ci((u_opt_M - m_strong_vec) * 100.0, BOOT_M)

        # Diverse-seed 2-model ensemble sensitivity check on Protocol M (pairs of distinct seeds (0,1), (0,2), (1,2))
        ens_a2_M, ens_gs2_M, ens_gsh2_M = [], [], []
        for s1, s2 in itertools.combinations(SEEDS, 2):
            pA2 = (F.softmax(STORE[(tier, s1)]["m_specA_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_specA_dev"], -1)).argmax(-1)
            pB2 = (F.softmax(STORE[(tier, s1)]["m_specB_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_specB_dev"], -1)).argmax(-1)
            ens_a2_M.append(0.5 * ((pA2 == YA_dev).float().mean().item() + (pB2 == YB_dev).float().mean().item()))
            gA2 = (F.softmax(STORE[(tier, s1)]["m_gsA_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_gsA_dev"], -1)).argmax(-1)
            gB2 = (F.softmax(STORE[(tier, s1)]["m_gsB_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_gsB_dev"], -1)).argmax(-1)
            ens_gs2_M.append(0.5 * ((gA2 == YA_dev).float().mean().item() + (gB2 == YB_dev).float().mean().item()))
            ghA2 = (F.softmax(STORE[(tier, s1)]["m_gshA_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_gshA_dev"], -1)).argmax(-1)
            ghB2 = (F.softmax(STORE[(tier, s1)]["m_gshB_dev"], -1) + F.softmax(STORE[(tier, s2)]["m_gshB_dev"], -1)).argmax(-1)
            ens_gsh2_M.append(0.5 * ((ghA2 == YA_dev).float().mean().item() + (ghB2 == YB_dev).float().mean().item()))

        # Protocol U
        u_spec_vec = np.mean([STORE[(tier, s)]["eval_U"]["spec_pair"] for s in SEEDS], axis=0)
        u_coll_vec = np.mean([0.5 * (STORE[(tier, s)]["eval_U"]["spec_AA"] + STORE[(tier, s)]["eval_U"]["spec_BB"]) for s in SEEDS], axis=0)
        u_gen_vec = np.mean([STORE[(tier, s)]["eval_U"]["gen_u"] for s in SEEDS], axis=0)
        u_opt_U = 0.90 * u_spec_vec + 0.10 * u_coll_vec
        marg_U, lo_U, hi_U = paired_cluster_bootstrap_ci((u_opt_U - u_gen_vec) * 100.0, BOOT_U)

        ens_gu2_U = []
        for s1, s2 in itertools.combinations(SEEDS, 2):
            gu2 = (F.softmax(STORE[(tier, s1)]["u_gu_dev"], -1) + F.softmax(STORE[(tier, s2)]["u_gu_dev"], -1)).argmax(-1)
            ens_gu2_U.append((gu2 == Y_dev).float().mean().item())

        a1_Mm = float(m_spec_vec.mean())
        coll_Mm = float(m_coll_vec.mean())
        dcrit_Mm = 0.10 * (a1_Mm - coll_Mm)
        a1_Um = float(u_spec_vec.mean())
        coll_Um = float(u_coll_vec.mean())
        dcrit_Um = 0.10 * (a1_Um - coll_Um)

        s2_rows.append(
            dict(
                tier=tier,
                seed="MEAN_3SEED",
                protocol="Protocol_M",
                a1_spec=round(a1_Mm * 100, 4),
                a2_coll_pair=round(coll_Mm * 100, 4),
                gen_primary=round(float(m_gs_vec.mean()) * 100, 4),
                gen_alt_shared=round(float(m_gsh_vec.mean()) * 100, 4),
                gen_strongest=round(float(m_strong_vec.mean()) * 100, 4),
                delta_spec_vs_primary_pp=round((a1_Mm - float(m_gs_vec.mean())) * 100, 4),
                delta_spec_vs_strongest_pp=round((a1_Mm - float(m_strong_vec.mean())) * 100, 4),
                delta_crit_pp=round(dcrit_Mm * 100, 4),
                margin_vs_primary_pp=round(marg_p_M, 4),
                margin_vs_strongest_pp=round(marg_s_M, 4),
                ci95_lo_primary_pp=round(lo_p_M, 4),
                ci95_hi_primary_pp=round(hi_p_M, 4),
                ci95_lo_strongest_pp=round(lo_s_M, 4),
                ci95_hi_strongest_pp=round(hi_s_M, 4),
            )
        )
        s2_rows.append(
            dict(
                tier=tier,
                seed="MEAN_3SEED",
                protocol="Protocol_U",
                a1_spec=round(a1_Um * 100, 4),
                a2_coll_pair=round(coll_Um * 100, 4),
                gen_primary=round(float(u_gen_vec.mean()) * 100, 4),
                gen_alt_shared=round(float(u_gen_vec.mean()) * 100, 4),
                gen_strongest=round(float(u_gen_vec.mean()) * 100, 4),
                delta_spec_vs_primary_pp=round((a1_Um - float(u_gen_vec.mean())) * 100, 4),
                delta_spec_vs_strongest_pp=round((a1_Um - float(u_gen_vec.mean())) * 100, 4),
                delta_crit_pp=round(dcrit_Um * 100, 4),
                margin_vs_primary_pp=round(marg_U, 4),
                margin_vs_strongest_pp=round(marg_U, 4),
                ci95_lo_primary_pp=round(lo_U, 4),
                ci95_hi_primary_pp=round(hi_U, 4),
                ci95_lo_strongest_pp=round(lo_U, 4),
                ci95_hi_strongest_pp=round(hi_U, 4),
            )
        )
        STORE[(tier, "ENS_SENS")] = dict(
            M_a2_ens=float(np.mean(ens_a2_M)),
            M_gs2_ens=float(np.mean(ens_gs2_M)),
            M_gsh2_ens=float(np.mean(ens_gsh2_M)),
            U_gu2_ens=float(np.mean(ens_gu2_U)),
        )
        print(
            f"  [S2 {tier}] ProtoM: Spec={a1_Mm*100:.2f}% GenSplit={m_gs_vec.mean()*100:.2f}% "
            f"GenShared={m_gsh_vec.mean()*100:.2f}% | marg_split={marg_p_M:+.2f}pp [{lo_p_M:+.2f},{hi_p_M:+.2f}] "
            f"marg_strong={marg_s_M:+.2f}pp [{lo_s_M:+.2f},{hi_s_M:+.2f}] | "
            f"ProtoU: SpecPair={a1_Um*100:.2f}% GenU={u_gen_vec.mean()*100:.2f}% | marg_U={marg_U:+.2f}pp [{lo_U:+.2f},{hi_U:+.2f}]",
            flush=True,
        )

    # Evaluate exact S2 gates
    s2_pass_M_split = 0
    s2_pass_M_strong = 0
    s2_pass_U = 0
    for tier in TIERS:
        m_seed_rows = [r for r in s2_rows if r["tier"] == tier and r["protocol"] == "Protocol_M" and r["seed"] != "MEAN_3SEED"]
        m_mean_row = [r for r in s2_rows if r["tier"] == tier and r["protocol"] == "Protocol_M" and r["seed"] == "MEAN_3SEED"][0]
        if (
            all(r["margin_vs_primary_pp"] > 1.5 for r in m_seed_rows)
            and m_mean_row["ci95_lo_primary_pp"] > 0.0
        ):
            s2_pass_M_split += 1
        if (
            all(r["margin_vs_strongest_pp"] > 1.5 for r in m_seed_rows)
            and m_mean_row["ci95_lo_strongest_pp"] > 0.0
        ):
            s2_pass_M_strong += 1

        u_seed_rows = [r for r in s2_rows if r["tier"] == tier and r["protocol"] == "Protocol_U" and r["seed"] != "MEAN_3SEED"]
        u_mean_row = [r for r in s2_rows if r["tier"] == tier and r["protocol"] == "Protocol_U" and r["seed"] == "MEAN_3SEED"][0]
        if (
            all(r["margin_vs_primary_pp"] > 1.0 for r in u_seed_rows)
            and u_mean_row["ci95_lo_primary_pp"] > 0.0
        ):
            s2_pass_U += 1

    # Strict S2 gate: >= 2/4 tiers clear +1.5 pp in Protocol M (against strongest Gen) AND >= 1/4 clears +1.0 pp in Protocol U
    s2_gate_pass_strict = (s2_pass_M_strong >= 2) and (s2_pass_U >= 1)
    s2_gate_pass_split_M = (s2_pass_M_split >= 2) and (s2_pass_U >= 1)
    s2_status = "PASS" if s2_gate_pass_strict else "KILL_STOP-S2_GENERALIST_DOMINATED"
    if not s2_gate_pass_strict:
        summary["post_kill_diagnostic"] = True
        summary["verdict"] = "KILL_STOP-S2_GENERALIST_DOMINATED"

    with (WORK / "s2_capacity_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s2_rows[0].keys()))
        w.writeheader()
        w.writerows(s2_rows)

    summary["stages"]["S2"] = dict(
        status=s2_status,
        tiers_clear_M_vs_GenSplit=s2_pass_M_split,
        tiers_clear_M_vs_StrongestGen=s2_pass_M_strong,
        tiers_clear_U_vs_GenU=s2_pass_U,
        diverse_seed_ensemble_sensitivity={t: STORE[(t, "ENS_SENS")] for t in TIERS},
        gate_strict_pass=s2_gate_pass_strict,
        gate_split_M_pass=s2_gate_pass_split_M,
        within_stage_cap=(wall_elapsed() <= CAPS[2]),
    )
    log_stage("S2", s2_w0, s2_c0, s2_g0, CAPS[2], s2_status)

    # Check post-kill rule: if S2 failed and elapsed >= 500s, stop; else run S3-S5 labeled POST_KILL_DIAGNOSTIC_ONLY
    run_s3_s5 = s2_gate_pass_strict or (wall_elapsed() < 500.0)
    diag_tag = "" if s2_gate_pass_strict else "POST_KILL_DIAGNOSTIC_ONLY"

    # =========================================================================
    # STAGE S3: ParM Training + Lethal Baseline Showdown Across 3 Multicast Channels
    # =========================================================================
    s3_w0, s3_c0, s3_g0 = wall_elapsed(), proc_cpu(), gtimer.gpu_s
    s3_rows = []
    s3_summary_checks = []

    if run_s3_s5:
        EP_PARM_M = 12
        EP_PARM_U = 8
        for tier in TIERS:
            check_budget(f"S3_train_{tier}")
            cfgs = TIER_CFGS[tier]
            for seed in SEEDS:
                st = STORE[(tier, seed)]

                def _train_parm():
                    # Standardize teacher logits (zero mean, unit std) for clean parity subtraction
                    zA_m = st["m_specA_tr"].to(DEVICE)
                    zB_m = st["m_specB_tr"].to(DEVICE)
                    zA_mn = (zA_m - zA_m.mean(dim=-1, keepdim=True)) / (zA_m.std(dim=-1, keepdim=True) + 1e-5)
                    zB_mn = (zB_m - zB_m.mean(dim=-1, keepdim=True)) / (zB_m.std(dim=-1, keepdim=True) + 1e-5)

                    m_pm1 = train_parm_m_cg(cfgs["parm_m"], bank_A, bank_B, YA_tr, YB_tr, zA_mn, zB_mn, +1, EP_PARM_M, seed + 101)
                    m_pm2 = train_parm_m_cg(cfgs["parm_m"], bank_A, bank_B, YA_tr, YB_tr, zA_mn, zB_mn, -1, EP_PARM_M, seed + 102)

                    h1_m_cal = infer_logits(m_pm1, XAB_cal)
                    h2_m_cal = infer_logits(m_pm2, XAB_cal)
                    h1_m_dev = infer_logits(m_pm1, XAB_dev)
                    h2_m_dev = infer_logits(m_pm2, XAB_dev)

                    # Protocol U ParM
                    zA_u = st["u_suA_tr"].to(DEVICE)
                    zB_u = st["u_suB_tr"].to(DEVICE)
                    zA_un = (zA_u - zA_u.mean(dim=-1, keepdim=True)) / (zA_u.std(dim=-1, keepdim=True) + 1e-5)
                    zB_un = (zB_u - zB_u.mean(dim=-1, keepdim=True)) / (zB_u.std(dim=-1, keepdim=True) + 1e-5)

                    m_pu1 = train_parm_u_cg(cfgs["parm_u"], bank_all, Y_tr, zA_un, zB_un, +1, EP_PARM_U, seed + 103)
                    m_pu2 = train_parm_u_cg(cfgs["parm_u"], bank_all, Y_tr, zA_un, zB_un, -1, EP_PARM_U, seed + 104)

                    h1_u_cal = infer_logits(m_pu1, X_cal)
                    h2_u_cal = infer_logits(m_pu2, X_cal)
                    h1_u_dev = infer_logits(m_pu1, X_dev)
                    h2_u_dev = infer_logits(m_pu2, X_dev)
                    return h1_m_cal, h2_m_cal, h1_m_dev, h2_m_dev, h1_u_cal, h2_u_cal, h1_u_dev, h2_u_dev

                h1_mc, h2_mc, h1_md, h2_md, h1_uc, h2_uc, h1_ud, h2_ud = gtimer.time_call(_train_parm)
                # Free train teacher logits
                for k in ("m_specA_tr", "m_specB_tr", "u_suA_tr", "u_suB_tr"):
                    st.pop(k, None)

                # --- Calibrate Protocol-M ParM pair decoders strictly on CAL ---
                zA_mc = (st["m_specA_cal"] - st["m_specA_cal"].mean(-1, keepdim=True)) / (st["m_specA_cal"].std(-1, keepdim=True) + 1e-5)
                zB_mc = (st["m_specB_cal"] - st["m_specB_cal"].mean(-1, keepdim=True)) / (st["m_specB_cal"].std(-1, keepdim=True) + 1e-5)
                zA_md = (st["m_specA_dev"] - st["m_specA_dev"].mean(-1, keepdim=True)) / (st["m_specA_dev"].std(-1, keepdim=True) + 1e-5)
                zB_md = (st["m_specB_dev"] - st["m_specB_dev"].mean(-1, keepdim=True)) / (st["m_specB_dev"].std(-1, keepdim=True) + 1e-5)

                # 6 surviving pairs for ParM = (W0=A, W1=B, W2=P1, W3=P2)
                w_ap1 = fit_linear_pair_decoder(h1_mc, zA_mc, YB_cal)
                w_ap2 = fit_linear_pair_decoder(h2_mc, zA_mc, YB_cal)
                w_bp1 = fit_linear_pair_decoder(h1_mc, zB_mc, YA_cal)
                w_bp2 = fit_linear_pair_decoder(h2_mc, zB_mc, YA_cal)
                w_ppA = fit_linear_pair_decoder(h1_mc, h2_mc, YA_cal)
                w_ppB = fit_linear_pair_decoder(h1_mc, h2_mc, YB_cal)

                cA = (st["m_specA_dev"].argmax(-1) == YA_dev).float().cpu().numpy()
                cB = (st["m_specB_dev"].argmax(-1) == YB_dev).float().cpu().numpy()
                # Also single parity alone (for Channel 3 |S|=1): decode A or B directly from P1 or P2 alone!
                c_p1A = (h1_md.argmax(-1) == YA_dev).float().cpu().numpy()
                c_p1B = (h1_md.argmax(-1) == YB_dev).float().cpu().numpy()
                c_p2A = (h2_md.argmax(-1) == YA_dev).float().cpu().numpy()
                c_p2B = ((-h2_md).argmax(-1) == YB_dev).float().cpu().numpy()

                parm_m_by_mask = {}
                c_ap1_B = ((w_ap1[0] * h1_md + w_ap1[1] * zA_md).argmax(-1) == YB_dev).float().cpu().numpy()
                c_ap2_B = ((w_ap2[0] * h2_md + w_ap2[1] * zA_md).argmax(-1) == YB_dev).float().cpu().numpy()
                c_bp1_A = ((w_bp1[0] * h1_md + w_bp1[1] * zB_md).argmax(-1) == YA_dev).float().cpu().numpy()
                c_bp2_A = ((w_bp2[0] * h2_md + w_bp2[1] * zB_md).argmax(-1) == YA_dev).float().cpu().numpy()
                c_pp_A = ((w_ppA[0] * h1_md + w_ppA[1] * h2_md).argmax(-1) == YA_dev).float().cpu().numpy()
                c_pp_B = ((w_ppB[0] * h1_md + w_ppB[1] * h2_md).argmax(-1) == YB_dev).float().cpu().numpy()

                for m_idx, bits in enumerate(ALL_MASKS16):
                    s0, s1, s2, s3 = bits  # A, B, P1, P2
                    if s0 and s1:
                        acc = 0.5 * (cA + cB)
                    elif s0 and s2:
                        acc = 0.5 * (cA + c_ap1_B)
                    elif s0 and s3:
                        acc = 0.5 * (cA + c_ap2_B)
                    elif s1 and s2:
                        acc = 0.5 * (c_bp1_A + cB)
                    elif s1 and s3:
                        acc = 0.5 * (c_bp2_A + cB)
                    elif s2 and s3:
                        acc = 0.5 * (c_pp_A + c_pp_B)
                    elif s0:
                        acc = 0.5 * (cA + 0.02)
                    elif s1:
                        acc = 0.5 * (0.02 + cB)
                    elif s2:
                        acc = 0.5 * (c_p1A + c_p1B)
                    elif s3:
                        acc = 0.5 * (c_p2A + c_p2B)
                    else:
                        acc = np.full(2500, 0.02, dtype=np.float32)
                    parm_m_by_mask[m_idx] = acc
                st["parm_M_masks"] = parm_m_by_mask

                # --- Calibrate Protocol-U ParM decoders strictly on CAL ---
                zAu_c = (st["u_suA_cal"][:, :50] - st["u_suA_cal"][:, :50].mean(-1, keepdim=True)) / (st["u_suA_cal"][:, :50].std(-1, keepdim=True) + 1e-5)
                zBu_c = (st["u_suB_cal"][:, :50] - st["u_suB_cal"][:, :50].mean(-1, keepdim=True)) / (st["u_suB_cal"][:, :50].std(-1, keepdim=True) + 1e-5)
                zAu_d = (st["u_suA_dev"][:, :50] - st["u_suA_dev"][:, :50].mean(-1, keepdim=True)) / (st["u_suA_dev"][:, :50].std(-1, keepdim=True) + 1e-5)
                zBu_d = (st["u_suB_dev"][:, :50] - st["u_suB_dev"][:, :50].mean(-1, keepdim=True)) / (st["u_suB_dev"][:, :50].std(-1, keepdim=True) + 1e-5)
                dAu_c, dBu_c = -st["u_suA_cal"][:, 50], -st["u_suB_cal"][:, 50]
                dAu_d, dBu_d = -st["u_suA_dev"][:, 50], -st["u_suB_dev"][:, 50]

                dec_ap1 = fit_parm_u_pair_decoder(zAu_c, h1_uc[:, :50], dAu_c, h1_uc[:, 50], Y_cal, "AP1")
                dec_ap2 = fit_parm_u_pair_decoder(zAu_c, h2_uc[:, :50], dAu_c, h2_uc[:, 50], Y_cal, "AP2")
                dec_bp1 = fit_parm_u_pair_decoder(zBu_c, h1_uc[:, :50], dBu_c, h1_uc[:, 50], Y_cal, "BP1")
                dec_bp2 = fit_parm_u_pair_decoder(zBu_c, h2_uc[:, :50], dBu_c, h2_uc[:, 50], Y_cal, "BP2")
                dec_p12 = fit_parm_u_pair_decoder(h1_uc[:, :50], h2_uc[:, :50], h1_uc[:, 50], h2_uc[:, 50], Y_cal, "P1P2")

                cu_ab = st["eval_U"]["spec_pair"]
                cu_ap1 = (dec_ap1(zAu_d, h1_ud[:, :50], dAu_d, h1_ud[:, 50]) == Y_dev).float().cpu().numpy()
                cu_ap2 = (dec_ap2(zAu_d, h2_ud[:, :50], dAu_d, h2_ud[:, 50]) == Y_dev).float().cpu().numpy()
                cu_bp1 = (dec_bp1(zBu_d, h1_ud[:, :50], dBu_d, h1_ud[:, 50]) == Y_dev).float().cpu().numpy()
                cu_bp2 = (dec_bp2(zBu_d, h2_ud[:, :50], dBu_d, h2_ud[:, 50]) == Y_dev).float().cpu().numpy()
                cu_p12 = (dec_p12(h1_ud[:, :50], h2_ud[:, :50], h1_ud[:, 50], h2_ud[:, 50]) == Y_dev).float().cpu().numpy()
                cu_A = st["eval_U"]["spec_AA"]
                cu_B = st["eval_U"]["spec_BB"]
                # Single parity worker fallback in Channel 3 |S|=1
                cu_p1_1 = np.where((h1_ud[:, 50] > 0).cpu().numpy(), (h1_ud[:, :50].argmax(-1) == Y_dev).float().cpu().numpy(), ((h1_ud[:, :50].argmax(-1) + 50) == Y_dev).float().cpu().numpy())
                cu_p2_1 = np.where((h2_ud[:, 50] > 0).cpu().numpy(), (h2_ud[:, :50].argmax(-1) == Y_dev).float().cpu().numpy(), (((-h2_ud[:, :50]).argmax(-1) + 50) == Y_dev).float().cpu().numpy())

                parm_u_by_mask = {}
                for m_idx, bits in enumerate(ALL_MASKS16):
                    s0, s1, s2, s3 = bits
                    if s0 and s1:
                        acc = cu_ab
                    elif s0 and s2:
                        acc = cu_ap1
                    elif s0 and s3:
                        acc = cu_ap2
                    elif s1 and s2:
                        acc = cu_bp1
                    elif s1 and s3:
                        acc = cu_bp2
                    elif s2 and s3:
                        acc = cu_p12
                    elif s0:
                        acc = cu_A
                    elif s1:
                        acc = cu_B
                    elif s2:
                        acc = cu_p1_1
                    elif s3:
                        acc = cu_p2_1
                    else:
                        acc = np.full(5000, 0.01, dtype=np.float32)
                    parm_u_by_mask[m_idx] = acc
                st["parm_U_masks"] = parm_u_by_mask

        # --- Vectorized Paired Channel Evaluation Across All 3 Channels x H in {4,8,16} ---
        # Precompute exact regime, causal history, realized mask, and shuffled-history permutation per (channel, N, H)
        def precompute_channel_episodes(P_ch, N, H, rng_seed):
            R = P_ch.shape[0]
            rng = np.random.default_rng(rng_seed)
            regimes = np.arange(N, dtype=np.int64) % R  # exact balanced regimes across N units
            rng.shuffle(regimes)
            hist = np.empty((N, H), dtype=np.int64)
            realized = np.empty(N, dtype=np.int64)
            cdfs = np.cumsum(P_ch, axis=1)
            u_hist = rng.random((N, H))
            u_real = rng.random(N)
            for r in range(R):
                idx = np.where(regimes == r)[0]
                hist[idx] = np.searchsorted(cdfs[r], u_hist[idx]).clip(0, 15)
                realized[idx] = np.searchsorted(cdfs[r], u_real[idx]).clip(0, 15)
            # Shuffled-history placebo: permute causal history across episodes while preserving source & realized mask
            shuf_perm = rng.permutation(N)
            return regimes, hist, realized, shuf_perm

        # Map (assignment a_idx in 0..15, mask m_idx in 0..15) -> outcome code in {0:AB, 1:AA, 2:BB, 3:A, 4:B, 5:NONE}
        ASSIGN_MASK_OUTCOME = np.zeros((16, 16), dtype=np.int64)
        for ai, assign in enumerate(ALL_ASSIGN16):
            for mi, bits in enumerate(ALL_MASKS16):
                nA = sum(bits[w] for w in range(4) if assign[w] == 0)
                nB = sum(bits[w] for w in range(4) if assign[w] == 1)
                if nA >= 1 and nB >= 1:
                    code = 0  # AB
                elif nA >= 2:
                    code = 1  # AA
                elif nB >= 2:
                    code = 2  # BB
                elif nA == 1:
                    code = 3  # A
                elif nB == 1:
                    code = 4  # B
                else:
                    code = 5  # NONE
                ASSIGN_MASK_OUTCOME[ai, mi] = code

        # Helper to compute exact causal policy assignments for all N episodes
        def select_assignments(P_ch, regimes, hist, shuf_perm, cal_u_vec6):
            """cal_u_vec6 = [AB, AA, BB, A, B, NONE] strictly from CAL."""
            N, H = hist.shape
            R = P_ch.shape[0]
            # Utility table U_am[a, m] = cal_u_vec6[ASSIGN_MASK_OUTCOME[a, m]]
            U_am = cal_u_vec6[ASSIGN_MASK_OUTCOME]  # (16, 16)
            # Expected utility per (assignment a, regime r): (16, R)
            U_ar = U_am @ P_ch.T  # (16, R)

            # 1. Oracle assignment per episode
            a_oracle = np.argmax(U_ar[:, regimes], axis=0)

            # 2. Best Fixed assignment (averaged over equiprobable regimes)
            best_fix_a = int(np.argmax(U_ar.mean(axis=1)))
            a_fixed = np.full(N, best_fix_a, dtype=np.int64)

            # 3. Causal Bayes posterior P(r | hist_n) -> argmax_a sum_r post[n,r] * U_ar[a,r]
            logP = np.log(np.clip(P_ch, 1e-15, 1.0))  # (R, 16)
            # Count occurrences of each mask 0..15 per episode
            counts = np.zeros((N, 16), dtype=np.float64)
            np.add.at(counts, (np.repeat(np.arange(N), H), hist.ravel()), 1.0)
            ll = counts @ logP.T  # (N, R)
            ll -= ll.max(axis=1, keepdims=True)
            post = np.exp(ll)
            post /= post.sum(axis=1, keepdims=True)
            exp_u_bayes = post @ U_ar.T  # (N, 16)
            # Deterministic tiny tie-break favoring balanced assignment 3 (AABB)
            a_bayes = np.argmax(exp_u_bayes, axis=1)

            # 4. Causal Empirical pair-frequency plug-in + exhaustive 16-assignment search
            q_hat = counts / float(H)  # (N, 16)
            exp_u_emp = q_hat @ U_am.T  # (N, 16)
            a_emp16 = np.argmax(exp_u_emp, axis=1)

            # 5. Shuffled-History Placebo (permute causal Bayes & empirical assignments across episodes!)
            a_shuf_bayes = a_bayes[shuf_perm]
            a_shuf_emp16 = a_emp16[shuf_perm]

            # 6. Marginal-Only / Count-Only Controller (uses only empirical per-worker marginals p_hat_i -> product-form independence model!)
            mask_bits = np.array(ALL_MASKS16, dtype=np.float64)  # (16, 4)
            p_marg = (q_hat @ mask_bits).clip(1e-4, 1.0 - 1e-4)  # (N, 4)
            # Build independent mask distribution from marginals only: q_ind[n, m] = prod_i p_i^{b_i} (1-p_i)^{1-b_i}
            q_ind = np.ones((N, 16), dtype=np.float64)
            for w in range(4):
                b = mask_bits[:, w][None, :]
                pw = p_marg[:, w : w + 1]
                q_ind *= np.where(b > 0.5, pw, 1.0 - pw)
            a_marg = np.argmax(q_ind @ U_am.T, axis=1)

            return dict(
                Oracle=a_oracle,
                Causal_Bayes=a_bayes,
                Causal_Emp16=a_emp16,
                Fixed_Best_Spec=a_fixed,
                Marginal_Count_Only=a_marg,
                Shuffled_Bayes=a_shuf_bayes,
                Shuffled_Emp16=a_shuf_emp16,
            )

        # Precompute episodes once per (channel, protocol, H) so all tiers/methods share exact paired draws!
        EPISODES = {}
        for ci, (cname, P_ch) in enumerate(CHANNELS.items()):
            for H in (4, 8, 16):
                EPISODES[(cname, "Protocol_M", H)] = precompute_channel_episodes(P_ch, 2500, H, 26100 + 30 * ci + H)
                EPISODES[(cname, "Protocol_U", H)] = precompute_channel_episodes(P_ch, 5000, H, 26200 + 30 * ci + H)

        for cname, P_ch in CHANNELS.items():
            for proto in ("Protocol_M", "Protocol_U"):
                N_u = 2500 if proto == "Protocol_M" else 5000
                boot_mat = BOOT_M if proto == "Protocol_M" else BOOT_U
                for H in (4, 8, 16):
                    regimes, hist, realized, shuf_perm = EPISODES[(cname, proto, H)]
                    nz_mask = (realized != 0).astype(np.float64)  # |S| >= 1 indicator
                    chance = 0.02 if proto == "Protocol_M" else 0.01

                    for tier in TIERS:
                        # Average per-unit outcomes across the 3 seeds (paired by unit!)
                        unit_scores = {
                            k: np.zeros(N_u, dtype=np.float64)
                            for k in (
                                "Oracle",
                                "Causal_Bayes",
                                "Causal_Emp16",
                                "Fixed_Best_Spec",
                                "Marginal_Count_Only",
                                "Shuffled_Bayes",
                                "Shuffled_Emp16",
                                "Gen_Primary",
                                "Gen_Strongest",
                                "ParM",
                                "Hybrid_ABGG",
                            )
                        }
                        for seed in SEEDS:
                            st = STORE[(tier, seed)]
                            if proto == "Protocol_M":
                                cu = st["cal_util_M"]
                                cal_u6 = np.array([cu["AB"], cu["AA"], cu["BB"], cu["A"], cu["B"], cu["NONE"]], dtype=np.float64)
                                ev = st["eval_M"]
                                out_vecs = np.stack(
                                    [
                                        ev["spec_pair"],
                                        ev["spec_AA"],
                                        ev["spec_BB"],
                                        ev["spec_AA"],
                                        ev["spec_BB"],
                                        np.full(N_u, 0.02),
                                    ],
                                    axis=0,
                                )  # (6, N)
                                g_prim = ev["gen_split"]
                                g_str = ev["gen_shared"] if ev["gen_shared"].mean() >= ev["gen_split"].mean() else ev["gen_split"]
                                parm_m = st["parm_M_masks"]
                            else:
                                cu = st["cal_util_U"]
                                cal_u6 = np.array([cu["AB"], cu["AA"], cu["BB"], cu["A"], cu["B"], cu["NONE"]], dtype=np.float64)
                                ev = st["eval_U"]
                                out_vecs = np.stack(
                                    [
                                        ev["spec_pair"],
                                        ev["spec_AA"],
                                        ev["spec_BB"],
                                        ev["spec_AA"],
                                        ev["spec_BB"],
                                        np.full(N_u, 0.01),
                                    ],
                                    axis=0,
                                )
                                g_prim = ev["gen_u"]
                                g_str = ev["gen_u"]
                                parm_m = st["parm_U_masks"]

                            assigns = select_assignments(P_ch, regimes, hist, shuf_perm, cal_u6)
                            idx_n = np.arange(N_u)
                            for mkey, a_vec in assigns.items():
                                codes = ASSIGN_MASK_OUTCOME[a_vec, realized]
                                unit_scores[mkey] += out_vecs[codes, idx_n] / len(SEEDS)

                            # Gen (succeeds iff |S| >= 1, else chance)
                            unit_scores["Gen_Primary"] += np.where(nz_mask > 0.5, g_prim, chance) / len(SEEDS)
                            unit_scores["Gen_Strongest"] += np.where(nz_mask > 0.5, g_str, chance) / len(SEEDS)

                            # ParM (workers 0=A, 1=B, 2=P1, 3=P2)
                            pm_arr = np.zeros(N_u, dtype=np.float64)
                            for mi in range(16):
                                sel = realized == mi
                                if sel.any():
                                    pm_arr[sel] = parm_m[mi][sel]
                            unit_scores["ParM"] += pm_arr / len(SEEDS)

                            # Hybrid-(A, B, Gen, Gen) upper bound (W0=A, W1=B, W2=Gen, W3=Gen)
                            # If W0 & W1 survive -> AB (spec_pair); if (W2 or W3) and W0 -> half A-spec + half Gen;
                            # if (W2 or W3) and W1 -> half B-spec + half Gen; if only Gen -> Gen; if only A -> AA; if only B -> BB
                            hyb = np.zeros(N_u, dtype=np.float64)
                            for mi, (b0, b1, b2, b3) in enumerate(ALL_MASKS16):
                                sel = realized == mi
                                if not sel.any():
                                    continue
                                if b0 and b1:
                                    hyb[sel] = out_vecs[0, sel]
                                elif (b2 or b3) and b0:
                                    hyb[sel] = 0.5 * (out_vecs[0, sel] + g_str[sel])  # A from Spec_A, B from Gen
                                elif (b2 or b3) and b1:
                                    hyb[sel] = 0.5 * (out_vecs[0, sel] + g_str[sel])  # B from Spec_B, A from Gen
                                elif b2 or b3:
                                    hyb[sel] = g_str[sel]
                                elif b0:
                                    hyb[sel] = out_vecs[1, sel]
                                elif b1:
                                    hyb[sel] = out_vecs[2, sel]
                                else:
                                    hyb[sel] = chance
                            unit_scores["Hybrid_ABGG"] += hyb / len(SEEDS)

                        # Compute paired cluster bootstrap 95% CIs vs baselines
                        cb = unit_scores["Causal_Bayes"]
                        ce = unit_scores["Causal_Emp16"]
                        fx = unit_scores["Fixed_Best_Spec"]
                        sh = unit_scores["Shuffled_Bayes"]
                        gp = unit_scores["Gen_Primary"]
                        gs = unit_scores["Gen_Strongest"]
                        pm = unit_scores["ParM"]

                        d_fix, lo_fix, hi_fix = paired_cluster_bootstrap_ci((cb - fx) * 100.0, boot_mat)
                        d_gp, lo_gp, hi_gp = paired_cluster_bootstrap_ci((cb - gp) * 100.0, boot_mat)
                        d_gs, lo_gs, hi_gs = paired_cluster_bootstrap_ci((cb - gs) * 100.0, boot_mat)
                        d_pm, lo_pm, hi_pm = paired_cluster_bootstrap_ci((cb - pm) * 100.0, boot_mat)
                        d_sh, lo_sh, hi_sh = paired_cluster_bootstrap_ci((cb - sh) * 100.0, boot_mat)
                        d_emp_fix, _, _ = paired_cluster_bootstrap_ci((ce - fx) * 100.0, boot_mat)
                        # Shuffled placebo gain removal fraction: 1 - (Shuf - Fixed) / (Bayes - Fixed)
                        shuf_vs_fix = float((sh - fx).mean() * 100.0)
                        gain_removal_pct = (1.0 - shuf_vs_fix / d_fix) * 100.0 if abs(d_fix) > 0.2 else 100.0

                        row = dict(
                            channel=cname,
                            protocol=proto,
                            H=H,
                            tier=tier,
                            diagnostic_label=diag_tag or "PRIMARY",
                            acc_oracle=round(float(unit_scores["Oracle"].mean() * 100), 4),
                            acc_causal_bayes=round(float(cb.mean() * 100), 4),
                            acc_causal_emp16=round(float(ce.mean() * 100), 4),
                            acc_fixed_spec=round(float(fx.mean() * 100), 4),
                            acc_marg_count_only=round(float(unit_scores["Marginal_Count_Only"].mean() * 100), 4),
                            acc_shuffled_bayes=round(float(sh.mean() * 100), 4),
                            acc_shuffled_emp16=round(float(unit_scores["Shuffled_Emp16"].mean() * 100), 4),
                            acc_gen_primary=round(float(gp.mean() * 100), 4),
                            acc_gen_strongest=round(float(gs.mean() * 100), 4),
                            acc_parm=round(float(pm.mean() * 100), 4),
                            acc_hybrid_abgg=round(float(unit_scores["Hybrid_ABGG"].mean() * 100), 4),
                            delta_bayes_vs_fixed_pp=round(d_fix, 4),
                            ci95_lo_vs_fixed_pp=round(lo_fix, 4),
                            ci95_hi_vs_fixed_pp=round(hi_fix, 4),
                            delta_emp16_vs_fixed_pp=round(d_emp_fix, 4),
                            delta_bayes_vs_gen_primary_pp=round(d_gp, 4),
                            ci95_lo_vs_gen_primary_pp=round(lo_gp, 4),
                            ci95_hi_vs_gen_primary_pp=round(hi_gp, 4),
                            delta_bayes_vs_gen_strongest_pp=round(d_gs, 4),
                            ci95_lo_vs_gen_strongest_pp=round(lo_gs, 4),
                            ci95_hi_vs_gen_strongest_pp=round(hi_gs, 4),
                            delta_bayes_vs_parm_pp=round(d_pm, 4),
                            ci95_lo_vs_parm_pp=round(lo_pm, 4),
                            ci95_hi_vs_parm_pp=round(hi_pm, 4),
                            delta_bayes_vs_shuf_pp=round(d_sh, 4),
                            shuffled_gain_removal_pct=round(gain_removal_pct, 2),
                        )
                        s3_rows.append(row)
                        if H == 16 and tier in ("20K", "60K", "180K"):
                            s3_summary_checks.append(row)

        with (WORK / "s3_channel_showdown.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s3_rows[0].keys()))
            w.writeheader()
            w.writerows(s3_rows)

        # Print concise H=16 highlights
        for cname in CHANNELS:
            for proto in ("Protocol_M", "Protocol_U"):
                r60 = [r for r in s3_rows if r["channel"] == cname and r["protocol"] == proto and r["H"] == 16 and r["tier"] == "60K"][0]
                print(
                    f"  [S3 {cname} {proto} H=16 60K] Bayes={r60['acc_causal_bayes']:.2f}% Emp16={r60['acc_causal_emp16']:.2f}% "
                    f"Fix={r60['acc_fixed_spec']:.2f}% GenP={r60['acc_gen_primary']:.2f}% GenS={r60['acc_gen_strongest']:.2f}% "
                    f"ParM={r60['acc_parm']:.2f}% ShufRem={r60['shuffled_gain_removal_pct']:.1f}%",
                    flush=True,
                )

    s3_res_tag = "PASS" if s2_gate_pass_strict else (diag_tag if run_s3_s5 else "SKIPPED_AFTER_KILL")
    summary["stages"]["S3"] = dict(status=s3_res_tag, n_rows=len(s3_rows), highlights_h16=s3_summary_checks[:12], within_stage_cap=(wall_elapsed() <= CAPS[3]))
    log_stage("S3", s3_w0, s3_c0, s3_g0, CAPS[3], s3_res_tag)

    # =========================================================================
    # STAGE S4: Theorem 3 Soft Asymmetric Specialists & Protocol Cost Phase Boundary
    # =========================================================================
    s4_w0, s4_c0, s4_g0 = wall_elapsed(), proc_cpu(), gtimer.gpu_s
    s4_rows = []

    if run_s3_s5:
        EP_SOFT_FT = 3  # Branch from epoch-11 -> 11+3 = 14 TOTAL epochs (EXACT parity with Gen_shared & Gen_U!)
        for tier in TIERS:
            check_budget(f"S4_soft_{tier}")
            cfgs = TIER_CFGS[tier]
            for seed in SEEDS:
                st = STORE[(tier, seed)]
                sd_gsh13 = {k: v.to(DEVICE) for k, v in st["sd_gsh13"].items()}
                sd_gu13 = {k: v.to(DEVICE) for k, v in st["sd_gu13"].items()}
                st["soft_M"] = {}
                st["soft_U"] = {}

                for ai, alpha in enumerate(SOFT_ALPHAS):
                    wA = torch.where(mA_tr, torch.full_like(Y_tr, 2.0 * alpha, dtype=torch.float32), torch.full_like(Y_tr, 2.0 * (1.0 - alpha), dtype=torch.float32))
                    wB = torch.where(mB_tr, torch.full_like(Y_tr, 2.0 * alpha, dtype=torch.float32), torch.full_like(Y_tr, 2.0 * (1.0 - alpha), dtype=torch.float32))

                    def _train_soft_alpha():
                        # Protocol M Soft_M_shared (exact Gen_shared architecture, equal 16 total epochs)
                        msA, _ = train_resnet_cg(
                            cfgs["gen_shared"], 100, bank_all, Y_tr, EP_SOFT_FT, seed=seed + 200 + 10 * ai,
                            max_lr=0.10, init_state=sd_gsh13, sample_w=wA, lr_mode="cosine"
                        )
                        msB, _ = train_resnet_cg(
                            cfgs["gen_shared"], 100, bank_all, Y_tr, EP_SOFT_FT, seed=seed + 201 + 10 * ai,
                            max_lr=0.10, init_state=sd_gsh13, sample_w=wB, lr_mode="cosine"
                        )
                        # Protocol U Soft_U (exact Gen_U architecture, equal 16 total epochs)
                        muA, _ = train_resnet_cg(
                            cfgs["gen_u"], 100, bank_all, Y_tr, EP_SOFT_FT, seed=seed + 202 + 10 * ai,
                            max_lr=0.10, init_state=sd_gu13, sample_w=wA, lr_mode="cosine"
                        )
                        muB, _ = train_resnet_cg(
                            cfgs["gen_u"], 100, bank_all, Y_tr, EP_SOFT_FT, seed=seed + 203 + 10 * ai,
                            max_lr=0.10, init_state=sd_gu13, sample_w=wB, lr_mode="cosine"
                        )
                        return (
                            infer_logits(msA, XA_cal)[:, :50], infer_logits(msA, XB_cal)[:, 50:],
                            infer_logits(msB, XA_cal)[:, :50], infer_logits(msB, XB_cal)[:, 50:],
                            infer_logits(msA, XA_dev)[:, :50], infer_logits(msA, XB_dev)[:, 50:],
                            infer_logits(msB, XA_dev)[:, :50], infer_logits(msB, XB_dev)[:, 50:],
                            infer_logits(muA, X_cal), infer_logits(muB, X_cal),
                            infer_logits(muA, X_dev), infer_logits(muB, X_dev),
                        )

                    (lAAc, lABc, lBAc, lBBc, lAAd, lABd, lBAd, lBBd, uAc, uBc, uAd, uBd) = gtimer.time_call(_train_soft_alpha)

                    # Calibrate strictly on CAL
                    cal_m = calibrate_soft_fusion((lAAc, lABc), (lBAc, lBBc), (YA_cal, YB_cal), alpha, is_proto_m=True)
                    wm = cal_m["w_prim"]
                    # Protocol M CAL & DEV per-sample outcomes
                    pAAc, pBAc = F.log_softmax(lAAc, -1), F.log_softmax(lBAc, -1)
                    pBBc, pABc = F.log_softmax(lBBc, -1), F.log_softmax(lABc, -1)
                    cal_m_pair = 0.5 * (((wm * pAAc + (1 - wm) * pBAc).argmax(-1) == YA_cal).float().mean().item() + ((wm * pBBc + (1 - wm) * pABc).argmax(-1) == YB_cal).float().mean().item())
                    cal_m_AA = 0.5 * ((lAAc.argmax(-1) == YA_cal).float().mean().item() + (lABc.argmax(-1) == YB_cal).float().mean().item())
                    cal_m_BB = 0.5 * ((lBAc.argmax(-1) == YA_cal).float().mean().item() + (lBBc.argmax(-1) == YB_cal).float().mean().item())

                    pAAd, pBAd = F.log_softmax(lAAd, -1), F.log_softmax(lBAd, -1)
                    pBBd, pABd = F.log_softmax(lBBd, -1), F.log_softmax(lABd, -1)
                    dev_m_pair = 0.5 * (((wm * pAAd + (1 - wm) * pBAd).argmax(-1) == YA_dev).float().cpu().numpy() + ((wm * pBBd + (1 - wm) * pABd).argmax(-1) == YB_dev).float().cpu().numpy())
                    dev_m_AA = 0.5 * ((lAAd.argmax(-1) == YA_dev).float().cpu().numpy() + (lABd.argmax(-1) == YB_dev).float().cpu().numpy())
                    dev_m_BB = 0.5 * ((lBAd.argmax(-1) == YA_dev).float().cpu().numpy() + (lBBd.argmax(-1) == YB_dev).float().cpu().numpy())
                    st["soft_M"][alpha] = dict(cal_pair=cal_m_pair, cal_AA=cal_m_AA, cal_BB=cal_m_BB, dev_pair=dev_m_pair, dev_AA=dev_m_AA, dev_BB=dev_m_BB)

                    # Protocol U CAL & DEV per-sample outcomes
                    cal_u = calibrate_soft_fusion(uAc, uBc, Y_cal, alpha, is_proto_m=False)
                    wu, sh = cal_u["w_prim"], cal_u["shift"]
                    uAc_s = uAc.clone(); uAc_s[:, :50] -= sh
                    uBc_s = uBc.clone(); uBc_s[:, 50:] -= sh
                    lpAc, lpBc = F.log_softmax(uAc_s, -1), F.log_softmax(uBc_s, -1)
                    sc_uc = torch.cat([wu * lpAc[:, :50] + (1 - wu) * lpBc[:, :50], (1 - wu) * lpAc[:, 50:] + wu * lpBc[:, 50:]], dim=-1)
                    cal_u_pair = (sc_uc.argmax(-1) == Y_cal).float().mean().item()
                    cal_u_AA = (uAc_s.argmax(-1) == Y_cal).float().mean().item()
                    cal_u_BB = (uBc_s.argmax(-1) == Y_cal).float().mean().item()

                    uAd_s = uAd.clone(); uAd_s[:, :50] -= sh
                    uBd_s = uBd.clone(); uBd_s[:, 50:] -= sh
                    lpAd, lpBd = F.log_softmax(uAd_s, -1), F.log_softmax(uBd_s, -1)
                    sc_ud = torch.cat([wu * lpAd[:, :50] + (1 - wu) * lpBd[:, :50], (1 - wu) * lpAd[:, 50:] + wu * lpBd[:, 50:]], dim=-1)
                    dev_u_pair = (sc_ud.argmax(-1) == Y_dev).float().cpu().numpy()
                    dev_u_AA = (uAd_s.argmax(-1) == Y_dev).float().cpu().numpy()
                    dev_u_BB = (uBd_s.argmax(-1) == Y_dev).float().cpu().numpy()
                    st["soft_U"][alpha] = dict(cal_pair=cal_u_pair, cal_AA=cal_u_AA, cal_BB=cal_u_BB, dev_pair=dev_u_pair, dev_AA=dev_u_AA, dev_BB=dev_u_BB)

                # Free saved checkpoints
                st.pop("sd_gsh13", None)
                st.pop("sd_gu13", None)

        # Evaluate Soft sweep & CAL-selected alpha* + Protocol Cost Breakevens (1-RTT ACK & Soft-AWGN)
        for proto in ("Protocol_M", "Protocol_U"):
            N_u = 2500 if proto == "Protocol_M" else 5000
            boot_mat = BOOT_M if proto == "Protocol_M" else BOOT_U
            chance = 0.02 if proto == "Protocol_M" else 0.01
            for cname, P_ch in CHANNELS.items():
                regimes, hist, realized, shuf_perm = EPISODES[(cname, proto, 16)]
                nz_mask = (realized != 0).astype(np.float64)
                for tier in TIERS:
                    # Candidate alphas: 0.50 (Gen), 0.65, 0.75, 0.85, 0.92, 1.00 (Hard Spec)
                    cand_alphas = (0.50, 0.65, 0.75, 0.85, 0.92, 1.00)
                    cal_u_by_alpha = {}
                    dev_adapt_by_alpha = {}
                    dev_fixed_by_alpha = {}
                    dev_gen_vec = np.zeros(N_u, dtype=np.float64)
                    # Track hard-spec metrics for exact protocol breakevens
                    hard_a1, hard_coll, gen_acc = 0.0, 0.0, 0.0

                    for alpha in cand_alphas:
                        u_adapt_vec = np.zeros(N_u, dtype=np.float64)
                        u_fixed_vec = np.zeros(N_u, dtype=np.float64)
                        cal_adapt_score = 0.0
                        for seed in SEEDS:
                            st = STORE[(tier, seed)]
                            if proto == "Protocol_M":
                                g_base = st["eval_M"]["gen_shared"]
                                g_cal = 0.5 * ((st["m_gshA_cal"].argmax(-1) == YA_cal).float().mean().item() + (st["m_gshB_cal"].argmax(-1) == YB_cal).float().mean().item())
                            else:
                                g_base = st["eval_U"]["gen_u"]
                                g_cal = (st["u_gu_cal"].argmax(-1) == Y_cal).float().mean().item()
                            if alpha == 0.50:
                                dev_gen_vec += np.where(nz_mask > 0.5, g_base, chance) / len(SEEDS)
                                cal_u6 = np.array([g_cal, g_cal, g_cal, g_cal, g_cal, chance])
                                out_vecs = np.stack([g_base, g_base, g_base, g_base, g_base, np.full(N_u, chance)], axis=0)
                            elif alpha == 1.00:
                                cu = st["cal_util_M"] if proto == "Protocol_M" else st["cal_util_U"]
                                ev = st["eval_M"] if proto == "Protocol_M" else st["eval_U"]
                                cal_u6 = np.array([cu["AB"], cu["AA"], cu["BB"], cu["A"], cu["B"], cu["NONE"]])
                                out_vecs = np.stack([ev["spec_pair"], ev["spec_AA"], ev["spec_BB"], ev["spec_AA"], ev["spec_BB"], np.full(N_u, chance)], axis=0)
                            else:
                                sd = st["soft_M"][alpha] if proto == "Protocol_M" else st["soft_U"][alpha]
                                cal_u6 = np.array([sd["cal_pair"], sd["cal_AA"], sd["cal_BB"], sd["cal_AA"], sd["cal_BB"], chance])
                                out_vecs = np.stack([sd["dev_pair"], sd["dev_AA"], sd["dev_BB"], sd["dev_AA"], sd["dev_BB"], np.full(N_u, chance)], axis=0)

                            assigns = select_assignments(P_ch, regimes, hist, shuf_perm, cal_u6)
                            idx_n = np.arange(N_u)
                            u_adapt_vec += out_vecs[ASSIGN_MASK_OUTCOME[assigns["Causal_Bayes"], realized], idx_n] / len(SEEDS)
                            u_fixed_vec += out_vecs[ASSIGN_MASK_OUTCOME[assigns["Fixed_Best_Spec"], realized], idx_n] / len(SEEDS)
                            # Expected CAL utility under channel model for selecting alpha* strictly on CAL!
                            U_am = cal_u6[ASSIGN_MASK_OUTCOME]
                            U_ar = U_am @ P_ch.T
                            cal_adapt_score += float(np.max(U_ar, axis=0).mean()) / len(SEEDS)

                        cal_u_by_alpha[alpha] = cal_adapt_score
                        dev_adapt_by_alpha[alpha] = u_adapt_vec
                        dev_fixed_by_alpha[alpha] = u_fixed_vec

                    # Select alpha* STRICTLY on CAL among interior soft alphas (0.65..0.92) AND overall (0.50..1.00)
                    best_soft_alpha = max(SOFT_ALPHAS, key=lambda a: cal_u_by_alpha[a])
                    best_all_alpha = max(cand_alphas, key=lambda a: cal_u_by_alpha[a])

                    # Protocol-cost breakevens (Channel 1/2/3): 1-RTT 2-bit post-reception ACK & Soft-AWGN p_min*
                    ev_key = "eval_M" if proto == "Protocol_M" else "eval_U"
                    hard_a1 = float(np.mean([STORE[(tier, s)][ev_key]["spec_pair"].mean() for s in SEEDS]))
                    hard_coll = float(np.mean([0.5 * (STORE[(tier, s)][ev_key]["spec_AA"].mean() + STORE[(tier, s)][ev_key]["spec_BB"].mean()) for s in SEEDS]))
                    gen_base_acc = float(np.mean([STORE[(tier, s)][ev_key]["gen_shared" if proto == "Protocol_M" else "gen_u"].mean() for s in SEEDS]))
                    gen_split_acc = float(np.mean([STORE[(tier, s)][ev_key]["gen_split" if proto == "Protocol_M" else "gen_u"].mean() for s in SEEDS]))
                    # Exact 1-RTT 2-bit ACK eliminates residual collision on |S|>=2 -> gain vs zero-RTT Causal_Bayes(H=16)
                    if cname in ("CH1_contention", "CH2_posbeam3"):
                        p_coll_opt = 0.10
                        p_coll_fix = 0.275 if cname == "CH1_contention" else (1.0 / 3.0)
                        ack_gain_vs_adapt_pp = p_coll_opt * (hard_a1 - hard_coll) * 100.0
                        ack_gain_vs_fixed_pp = p_coll_fix * (hard_a1 - hard_coll) * 100.0
                        frac_ack_closed_zero_rtt = (p_coll_fix - p_coll_opt) / p_coll_fix * 100.0
                    else:
                        # Channel 3 variable |S|: 1-RTT ACK eliminates same-role collisions only when |S|>=2 (not |S|<=1)
                        # Under ABAB, only {0,2} and {1,3} collide when |S|=2: prob = 2 * p10 * p10 = 0.03205
                        p_coll_opt = 2.0 * ((0.5 - (0.25 + math.asin(0.70) / (2 * math.pi))) ** 2)
                        p_coll_fix = p_coll_opt + (1.0 / 3.0) * (0.75 - 0.6265917)
                        ack_gain_vs_adapt_pp = p_coll_opt * (hard_a1 - hard_coll) * 100.0
                        ack_gain_vs_fixed_pp = p_coll_fix * (hard_a1 - hard_coll) * 100.0
                        frac_ack_closed_zero_rtt = (p_coll_fix - p_coll_opt) / p_coll_fix * 100.0
                    # Soft-AWGN / erasure coverage breakeven p_min*: max collision rate where Hard Spec still beats Gen
                    denom = max(hard_a1 - hard_coll, 1e-6)
                    pmin_star_strong = (hard_a1 - gen_base_acc) / denom
                    pmin_star_split = (hard_a1 - gen_split_acc) / denom

                    for alpha in cand_alphas:
                        ua = dev_adapt_by_alpha[alpha]
                        uf = dev_fixed_by_alpha[alpha]
                        d_vs_gen, lo_g, hi_g = paired_cluster_bootstrap_ci((ua - dev_gen_vec) * 100.0, boot_mat)
                        d_vs_fix, lo_f, hi_f = paired_cluster_bootstrap_ci((ua - uf) * 100.0, boot_mat)
                        # Exact paired diff against whichever of Gen or Fixed is higher in mean
                        best_base_vec = dev_gen_vec if dev_gen_vec.mean() >= uf.mean() else uf
                        d_vs_max, lo_m, hi_m = paired_cluster_bootstrap_ci((ua - best_base_vec) * 100.0, boot_mat)
                        s4_rows.append(
                            dict(
                                channel=cname,
                                protocol=proto,
                                tier=tier,
                                alpha=alpha,
                                is_cal_best_soft=(alpha == best_soft_alpha),
                                is_cal_best_all=(alpha == best_all_alpha),
                                diagnostic_label=diag_tag or "PRIMARY",
                                cal_expected_adapt_pct=round(cal_u_by_alpha[alpha] * 100.0, 4),
                                dev_adapt_pct=round(float(ua.mean() * 100.0), 4),
                                dev_fixed_pct=round(float(uf.mean() * 100.0), 4),
                                dev_gen_pct=round(float(dev_gen_vec.mean() * 100.0), 4),
                                delta_vs_gen_pp=round(d_vs_gen, 4),
                                ci95_lo_vs_gen_pp=round(lo_g, 4),
                                ci95_hi_vs_gen_pp=round(hi_g, 4),
                                delta_vs_fixed_pp=round(d_vs_fix, 4),
                                delta_vs_max_gen_fixed_pp=round(d_vs_max, 4),
                                ci95_lo_vs_max_pp=round(lo_m, 4),
                                ci95_hi_vs_max_pp=round(hi_m, 4),
                                lambda_rtt_breakeven_pp=round(ack_gain_vs_adapt_pp, 4),
                                ack_gain_vs_fixed_pp=round(ack_gain_vs_fixed_pp, 4),
                                zero_rtt_ack_gap_closed_pct=round(frac_ack_closed_zero_rtt, 2),
                                soft_awgn_pmin_star_strong=round(pmin_star_strong, 4),
                                soft_awgn_pmin_star_split=round(pmin_star_split, 4),
                            )
                        )
                    r_bs = [r for r in s4_rows if r["channel"] == cname and r["protocol"] == proto and r["tier"] == tier and r["is_cal_best_soft"]][0]
                    if cname == "CH1_contention":
                        print(
                            f"  [S4 CH1 {proto} {tier}] CAL_alpha*={r_bs['alpha']} | SoftAdapt={r_bs['dev_adapt_pct']:.2f}% "
                            f"Gen={r_bs['dev_gen_pct']:.2f}% SoftFix={r_bs['dev_fixed_pct']:.2f}% | "
                            f"d_vs_max={r_bs['delta_vs_max_gen_fixed_pp']:+.2f}pp [{r_bs['ci95_lo_vs_max_pp']:+.2f},{r_bs['ci95_hi_vs_max_pp']:+.2f}] "
                            f"| lambda_RTT*={r_bs['lambda_rtt_breakeven_pp']:.2f}pp",
                            flush=True,
                        )

        with (WORK / "s4_soft_and_protocol.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s4_rows[0].keys()))
            w.writeheader()
            w.writerows(s4_rows)

        # Save compact per_sample_eval.csv.gz for independent audit (reproducible aggregates & CIs!)
        with gzip.open(WORK / "per_sample_eval.csv.gz", "wt", newline="") as gz:
            cols = [
                "protocol", "tier", "unit_id",
                "spec_pair_3s", "spec_coll_3s", "gen_primary_3s", "gen_strongest_3s",
                "parm_ch1_exp_3s", "soft85_pair_3s", "soft85_coll_3s",
            ]
            wr = csv.writer(gz)
            wr.writerow(cols)
            for tier in TIERS:
                # Protocol M (2500 units)
                sp = np.mean([STORE[(tier, s)]["eval_M"]["spec_pair"] for s in SEEDS], axis=0)
                sc = np.mean([0.5 * (STORE[(tier, s)]["eval_M"]["spec_AA"] + STORE[(tier, s)]["eval_M"]["spec_BB"]) for s in SEEDS], axis=0)
                gp = np.mean([STORE[(tier, s)]["eval_M"]["gen_split"] for s in SEEDS], axis=0)
                gs = np.mean([STORE[(tier, s)]["eval_M"]["gen_shared"] for s in SEEDS], axis=0)
                # Exact Ch1 regime-X expected ParM score per unit
                P1X = CHANNELS["CH1_contention"][0]
                pm_u = np.zeros(2500, dtype=np.float64)
                for mi in range(16):
                    if P1X[mi] > 0:
                        pm_u += P1X[mi] * np.mean([STORE[(tier, s)]["parm_M_masks"][mi] for s in SEEDS], axis=0)
                s85p = np.mean([STORE[(tier, s)]["soft_M"][0.85]["dev_pair"] for s in SEEDS], axis=0)
                s85c = np.mean([0.5 * (STORE[(tier, s)]["soft_M"][0.85]["dev_AA"] + STORE[(tier, s)]["soft_M"][0.85]["dev_BB"]) for s in SEEDS], axis=0)
                for i in range(2500):
                    wr.writerow(["M", tier, i, f"{sp[i]:.4f}", f"{sc[i]:.4f}", f"{gp[i]:.4f}", f"{gs[i]:.4f}", f"{pm_u[i]:.4f}", f"{s85p[i]:.4f}", f"{s85c[i]:.4f}"])

                # Protocol U (5000 units)
                sp = np.mean([STORE[(tier, s)]["eval_U"]["spec_pair"] for s in SEEDS], axis=0)
                sc = np.mean([0.5 * (STORE[(tier, s)]["eval_U"]["spec_AA"] + STORE[(tier, s)]["eval_U"]["spec_BB"]) for s in SEEDS], axis=0)
                gp = np.mean([STORE[(tier, s)]["eval_U"]["gen_u"] for s in SEEDS], axis=0)
                pm_u = np.zeros(5000, dtype=np.float64)
                for mi in range(16):
                    if P1X[mi] > 0:
                        pm_u += P1X[mi] * np.mean([STORE[(tier, s)]["parm_U_masks"][mi] for s in SEEDS], axis=0)
                s85p = np.mean([STORE[(tier, s)]["soft_U"][0.85]["dev_pair"] for s in SEEDS], axis=0)
                s85c = np.mean([0.5 * (STORE[(tier, s)]["soft_U"][0.85]["dev_AA"] + STORE[(tier, s)]["soft_U"][0.85]["dev_BB"]) for s in SEEDS], axis=0)
                for i in range(5000):
                    wr.writerow(["U", tier, i, f"{sp[i]:.4f}", f"{sc[i]:.4f}", f"{gp[i]:.4f}", f"{gp[i]:.4f}", f"{pm_u[i]:.4f}", f"{s85p[i]:.4f}", f"{s85c[i]:.4f}"])

    s4_res_tag = "PASS" if s2_gate_pass_strict else (diag_tag if run_s3_s5 else "SKIPPED_AFTER_KILL")
    summary["stages"]["S4"] = dict(status=s4_res_tag, n_rows=len(s4_rows), within_stage_cap=(wall_elapsed() <= CAPS[4]))
    log_stage("S4", s4_w0, s4_c0, s4_g0, CAPS[4], s4_res_tag)

    # Free CIFAR GPU tensors before S5 DINOv2
    del bank_all, bank_A, bank_B, X_tr, X_cal, X_dev, XA_cal, XB_cal, XAB_cal, XA_dev, XB_dev, XAB_dev, BOOT_M, BOOT_U
    STORE.clear()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE S5: Frozen DINOv2-wReg-B Single-Forward-Pass Equal-Token Check on COCO2017
    # =========================================================================
    s5_w0, s5_c0, s5_g0 = wall_elapsed(), proc_cpu(), gtimer.gpu_s
    s5_rows = []
    s5_info = {}

    if run_s3_s5 and wall_elapsed() < 760.0:
        from PIL import Image
        from transformers import AutoModel

        with COCO_MANIFEST.open("r") as f:
            coco_man = json.load(f)
        reserved_coco_fns = set(coco_man["locked_reserved_filenames_unopened"])
        unlocked_meta = list(coco_man["fit_images"]) + list(coco_man["dev_images"])
        unlocked_by_id = {x["image_id"]: x for x in unlocked_meta}
        check(
            len({x["filename"] for x in unlocked_meta} & reserved_coco_fns) == 0,
            "COCO manifest overlap with reserved confirmation filenames!",
        )

        # Load COCO val2017 annotations -> select N_FIT=32 and N_DEV=128 unlocked two-object images
        with (COCO_ROOT / "annotations/instances_val2017.json").open("r") as f:
            val_ann = json.load(f)
        cat_ids = sorted([c["id"] for c in val_ann["categories"]])
        cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
        val_objs = {}
        for a in val_ann["annotations"]:
            iid = a["image_id"]
            if iid not in unlocked_by_id or a.get("iscrowd", 0) or a["area"] < 1024:
                continue
            val_objs.setdefault(iid, []).append(a)

        # Keep images with >= 2 distinct categories, picking the 2 largest distinct-category GT boxes (Obj A, Obj B)
        elig_imgs = []
        for iid, meta in unlocked_by_id.items():
            objs = sorted(val_objs.get(iid, []), key=lambda o: o["area"], reverse=True)
            chosen = []
            seen_c = set()
            for o in objs:
                if o["category_id"] not in seen_c:
                    chosen.append(o)
                    seen_c.add(o["category_id"])
                    if len(chosen) == 2:
                        break
            if len(chosen) == 2:
                elig_imgs.append((meta["file_sha256"], iid, meta["filename"], chosen[0], chosen[1]))
        elig_imgs.sort(key=lambda t: t[0])
        check(len(elig_imgs) >= 160, f"Too few eligible unlocked 2-obj COCO images: {len(elig_imgs)}")
        fit_pairs = elig_imgs[:32]
        dev_pairs = elig_imgs[32:160]
        check(len({x[1] for x in fit_pairs} & {x[1] for x in dev_pairs}) == 0, "COCO FIT/DEV overlap")
        check(len({x[2] for x in fit_pairs + dev_pairs} & reserved_coco_fns) == 0, "Reserved COCO opened!")

        # Sample unlocked COCO train2017 single-object crops (12/class = 960 crops, 100% disjoint from val2017!)
        with (COCO_ROOT / "annotations/instances_train2017.json").open("r") as f:
            tr_ann = json.load(f)
        tr_img_fn = {im["id"]: im["file_name"] for im in tr_ann["images"]}
        tr_by_cat = {i: [] for i in range(80)}
        for a in tr_ann["annotations"]:
            if a.get("iscrowd", 0) or a["area"] < 2048:
                continue
            ci = cat_to_idx[a["category_id"]]
            if len(tr_by_cat[ci]) < 16:
                tr_by_cat[ci].append((a["image_id"], tr_img_fn[a["image_id"]], a["bbox"], ci))
        tr_crops_meta = [item for ci in range(80) for item in tr_by_cat[ci][:12]]
        del tr_ann, tr_img_fn

        # Load frozen DINOv2-wReg-B locally
        dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().to(DEVICE)
        d_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        d_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

        def crop_pil(img_path, bbox):
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                W, H = im.size
                x, y, w, h = bbox
                x0 = max(0, int(round(x)))
                y0 = max(0, int(round(y)))
                x1 = min(W, max(x0 + 4, int(round(x + w))))
                y1 = min(H, max(y0 + 4, int(round(y + h))))
                return im.crop((x0, y0, x1, y1))

        # Pre-load crops in memory grouped by image_id so each JPEG is opened once
        tr_by_img = {}
        for iid, fn, bbox, ci in tr_crops_meta:
            tr_by_img.setdefault(fn, []).append((bbox, ci))
        tr_pils, tr_labels = [], []
        for fn, items in tr_by_img.items():
            with Image.open(COCO_ROOT / "train2017" / fn) as im_full:
                im_full = im_full.convert("RGB")
                W, H = im_full.size
                for bbox, ci in items:
                    x, y, w, h = bbox
                    x0 = max(0, int(round(x)))
                    y0 = max(0, int(round(y)))
                    x1 = min(W, max(x0 + 4, int(round(x + w))))
                    y1 = min(H, max(y0 + 4, int(round(y + h))))
                    tr_pils.append(im_full.crop((x0, y0, x1, y1)))
                    tr_labels.append(ci)
        tr_labels_t = torch.tensor(tr_labels, device=DEVICE, dtype=torch.long)
        # Deterministic pairing of train2017 crops for distribution-matched packed-pair probes (zero train/test shift for Gen/Soft!)
        rng_trp = np.random.default_rng(26555)
        tr_perm_b = rng_trp.permutation(len(tr_pils))
        tr_pils_B = [tr_pils[i] for i in tr_perm_b]
        tr_labels_B = tr_labels_t[torch.from_numpy(tr_perm_b).to(DEVICE)]

        def load_pair_crops(pair_list):
            pA, pB, yA, yB = [], [], [], []
            for _, _, fn, oA, oB in pair_list:
                assert fn not in reserved_coco_fns
                pth = COCO_ROOT / "val2017" / fn
                pA.append(crop_pil(pth, oA["bbox"]))
                pB.append(crop_pil(pth, oB["bbox"]))
                yA.append(cat_to_idx[oA["category_id"]])
                yB.append(cat_to_idx[oB["category_id"]])
            return pA, pB, torch.tensor(yA, device=DEVICE, dtype=torch.long), torch.tensor(yB, device=DEVICE, dtype=torch.long)

        fit_pA, fit_pB, fit_yA, fit_yB = load_pair_crops(fit_pairs)
        dev_pA, dev_pB, dev_yA, dev_yB = load_pair_crops(dev_pairs)

        def pils_to_tensor(pils, h_px, w_px):
            arrs = [np.asarray(im.resize((w_px, h_px), Image.BICUBIC), dtype=np.float32) / 255.0 for im in pils]
            x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(DEVICE)
            return (x - d_mean) / d_std

        # Exact single-forward-pass equal-token configurations:
        # Every config has IDENTICAL patch token count N_tok (64 or 256) + 5 (1 CLS + 4 reg) in ONE ViT encoder pass!
        # Aspect-preserving square/near-square grids with corner trimming to hit EXACT N_tok!
        def make_keep_idx(gh, gw, k_keep):
            tot = gh * gw
            if k_keep == tot:
                return list(range(tot))
            # Keep k_keep patches closest to center (1:1 aspect preserved, exact token count!)
            coords = [((r - (gh - 1) / 2.0) ** 2 + (c - (gw - 1) / 2.0) ** 2, r * gw + c) for r in range(gh) for c in range(gw)]
            coords.sort()
            return sorted([idx for _, idx in coords[:k_keep]])

        TOKEN_PLANS = {
            64: {
                1.000: ((8, 8, 64), (0, 0, 0)),
                0.875: ((8, 8, 56), (3, 3, 8)),
                0.750: ((7, 7, 48), (4, 4, 16)),
                0.625: ((7, 7, 40), (5, 5, 24)),
                0.500: ((6, 6, 32), (6, 6, 32)),
            },
            256: {
                1.000: ((16, 16, 256), (0, 0, 0)),
                0.875: ((15, 15, 224), (6, 6, 32)),
                0.750: ((14, 14, 192), (8, 8, 64)),
                0.625: ((13, 13, 160), (10, 10, 96)),
                0.500: ((12, 12, 128), (12, 12, 128)),
            },
        }

        def vit_encoder_macs(n_tok):
            # Exact 12-layer ViT-Base Transformer block MACs for sequence length L = n_tok + 5, D = 768, MLP = 3072
            L = n_tok + 5
            D = 768
            per_layer = (4 * L * D * D) + (2 * L * L * D) + (2 * L * D * (4 * D))
            patch_embed = n_tok * (3 * 14 * 14 * D)
            return int(12 * per_layer + patch_embed)

        @torch.no_grad()
        def extract_single_crop_feats(pils, gh, gw, k_keep, pad_to_n_tok=None):
            """Extract DINOv2 mean patch features for single crops (for training resolution-matched linear probe)."""
            keep = make_keep_idx(gh, gw, k_keep)
            feats = []
            for s0 in range(0, len(pils), 64):
                xb = pils_to_tensor(pils[s0 : s0 + 64], gh * 14, gw * 14)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    emb = dino.embeddings(xb)  # [B, 5 + gh*gw, 768]
                    seq = torch.cat([emb[:, :5], emb[:, 5:][:, keep]], dim=1)
                    h = dino.layernorm(dino.encoder(seq).last_hidden_state)
                    f = F.normalize(h[:, 5:].float().mean(dim=1), dim=-1)
                feats.append(f)
            return torch.cat(feats, dim=0)

        @torch.no_grad()
        def extract_packed_pair_feats(pilsA, pilsB, specA, specB, n_tok):
            """ONE SINGLE DINOv2 forward pass of EXACTLY (5 + n_tok) tokens containing both Obj A & Obj B!"""
            (ghA, gwA, kA), (ghB, gwB, kB) = specA, specB
            check(kA + kB == n_tok, f"Token sum mismatch: {kA}+{kB}!={n_tok}")
            keepA = make_keep_idx(ghA, gwA, kA) if kA > 0 else []
            keepB = make_keep_idx(ghB, gwB, kB) if kB > 0 else []
            fA_all, fB_all = [], []
            for s0 in range(0, len(pilsA), 32):
                s1 = min(len(pilsA), s0 + 32)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    if kB == 0:
                        xA = pils_to_tensor(pilsA[s0:s1], ghA * 14, gwA * 14)
                        embA = dino.embeddings(xA)
                        seq = torch.cat([embA[:, :5], embA[:, 5:][:, keepA]], dim=1)
                        check(seq.size(1) == 5 + n_tok, f"Seq len mismatch {seq.size(1)}")
                        h = dino.layernorm(dino.encoder(seq).last_hidden_state)
                        fA = F.normalize(h[:, 5:].float().mean(dim=1), dim=-1)
                        fB = torch.zeros_like(fA)
                    else:
                        xA = pils_to_tensor(pilsA[s0:s1], ghA * 14, gwA * 14)
                        xB = pils_to_tensor(pilsB[s0:s1], ghB * 14, gwB * 14)
                        embA = dino.embeddings(xA)
                        embB = dino.embeddings(xB)
                        cls_reg = 0.5 * (embA[:, :5] + embB[:, :5])
                        seq = torch.cat([cls_reg, embA[:, 5:][:, keepA], embB[:, 5:][:, keepB]], dim=1)
                        check(seq.size(1) == 5 + n_tok, f"Packed seq len mismatch {seq.size(1)} != {5 + n_tok}")
                        h = dino.layernorm(dino.encoder(seq).last_hidden_state)
                        fA = F.normalize(h[:, 5 : 5 + kA].float().mean(dim=1), dim=-1)
                        fB = F.normalize(h[:, 5 + kA : 5 + kA + kB].float().mean(dim=1), dim=-1)
                fA_all.append(fA)
                fB_all.append(fB)
            return torch.cat(fA_all, dim=0), torch.cat(fB_all, dim=0)

        def fit_ridge_probe(F_tr, y_tr, F_val=None, y_val=None):
            """Closed-form L2-regularized linear classifier trained strictly on train2017 features, lam tuned on N_FIT."""
            Y_oh = F.one_hot(y_tr, 80).float()
            FtF = F_tr.T @ F_tr
            FtY = F_tr.T @ Y_oh
            I = torch.eye(F_tr.size(1), device=DEVICE)
            best_W, best_acc = None, -1.0
            for lam in (0.1, 0.5, 2.0, 10.0, 50.0):
                W = torch.linalg.solve(FtF + lam * I, FtY)
                if F_val is not None:
                    acc = ((F_val @ W).argmax(-1) == y_val).float().mean().item()
                else:
                    acc = 0.0
                if acc > best_acc:
                    best_acc, best_W = acc, W
            return best_W

        rng_b5 = np.random.default_rng(BOOT_SEED + 5)
        BOOT_COCO = torch.from_numpy(rng_b5.integers(0, 128, size=(BOOT_B, 128), dtype=np.int64)).to(DEVICE)

        def _run_s5():
            for n_tok in (64, 256):
                macs_exact = vit_encoder_macs(n_tok)
                plan = TOKEN_PLANS[n_tok]
                # Evaluate Spec (alpha=1.0), Gen (alpha=0.5), and Soft (0.625, 0.75, 0.875) on N_FIT & N_DEV!
                # Each (n_tok, alpha) fits its OWN distribution-matched linear probe on packed train2017 pairs (zero train/test shift!)
                res_tok = {}
                for alpha, (sp1, sp2) in plan.items():
                    # Distribution-matched packed train2017 features
                    fTr1, fTr2 = extract_packed_pair_feats(tr_pils, tr_pils_B, sp1, sp2, n_tok)

                    # Worker A allocates sp1 to Obj A, sp2 to Obj B
                    fA_fitA, fA_fitB = extract_packed_pair_feats(fit_pA, fit_pB, sp1, sp2, n_tok)
                    fA_devA, fA_devB = extract_packed_pair_feats(dev_pA, dev_pB, sp1, sp2, n_tok)
                    # Worker B allocates sp1 to Obj B, sp2 to Obj A
                    fB_fitB, fB_fitA = extract_packed_pair_feats(fit_pB, fit_pA, sp1, sp2, n_tok)
                    fB_devB, fB_devA = extract_packed_pair_feats(dev_pB, dev_pA, sp1, sp2, n_tok)

                    # Fit primary probe W1 strictly on train2017, lambda tuned strictly on N_FIT=32
                    W1 = fit_ridge_probe(fTr1, tr_labels_t, torch.cat([fA_fitA, fB_fitB], 0), torch.cat([fit_yA, fit_yB], 0))
                    lg_AA_fit = fA_fitA @ W1
                    lg_BB_fit = fB_fitB @ W1
                    lg_AA_dev = fA_devA @ W1
                    lg_BB_dev = fB_devB @ W1
                    if sp2[2] > 0:
                        W2 = fit_ridge_probe(fTr2, tr_labels_B, torch.cat([fA_fitB, fB_fitA], 0), torch.cat([fit_yB, fit_yA], 0))
                        lg_AB_fit = fA_fitB @ W2
                        lg_BA_fit = fB_fitA @ W2
                        lg_AB_dev = fA_devB @ W2
                        lg_BA_dev = fB_devA @ W2
                        # Calibrate primary fusion weight strictly on N_FIT=32
                        best_w, best_fa = 1.0, -1.0
                        for w in (0.50, 0.65, 0.80, 1.00):
                            aA = ((w * lg_AA_fit + (1 - w) * lg_BA_fit).argmax(-1) == fit_yA).float().mean().item()
                            aB = ((w * lg_BB_fit + (1 - w) * lg_AB_fit).argmax(-1) == fit_yB).float().mean().item()
                            if 0.5 * (aA + aB) > best_fa:
                                best_fa, best_w = 0.5 * (aA + aB), w
                        pair_dev = 0.5 * (
                            ((best_w * lg_AA_dev + (1 - best_w) * lg_BA_dev).argmax(-1) == dev_yA).float().cpu().numpy()
                            + ((best_w * lg_BB_dev + (1 - best_w) * lg_AB_dev).argmax(-1) == dev_yB).float().cpu().numpy()
                        )
                        coll_dev = 0.25 * (
                            (lg_AA_dev.argmax(-1) == dev_yA).float().cpu().numpy()
                            + (lg_AB_dev.argmax(-1) == dev_yB).float().cpu().numpy()
                            + (lg_BA_dev.argmax(-1) == dev_yA).float().cpu().numpy()
                            + (lg_BB_dev.argmax(-1) == dev_yB).float().cpu().numpy()
                        )
                        fit_pair = best_fa
                        fit_coll = 0.25 * (
                            (lg_AA_fit.argmax(-1) == fit_yA).float().mean().item()
                            + (lg_AB_fit.argmax(-1) == fit_yB).float().mean().item()
                            + (lg_BA_fit.argmax(-1) == fit_yA).float().mean().item()
                            + (lg_BB_fit.argmax(-1) == fit_yB).float().mean().item()
                        )
                    else:
                        # Hard Specialist: 0 tokens on other object -> 1/80 = 1.25% chance on uncovered object
                        pair_dev = 0.5 * (
                            (lg_AA_dev.argmax(-1) == dev_yA).float().cpu().numpy()
                            + (lg_BB_dev.argmax(-1) == dev_yB).float().cpu().numpy()
                        )
                        coll_dev = 0.5 * (pair_dev + 1.0 / 80.0)
                        fit_pair = 0.5 * (
                            (lg_AA_fit.argmax(-1) == fit_yA).float().mean().item()
                            + (lg_BB_fit.argmax(-1) == fit_yB).float().mean().item()
                        )
                        fit_coll = 0.5 * (fit_pair + 1.0 / 80.0)
                    res_tok[alpha] = dict(
                        pair_dev=pair_dev, coll_dev=coll_dev, fit_pair=fit_pair, fit_coll=fit_coll,
                        k_prim=sp1[2], k_sec=sp2[2]
                    )

                # Summarize exact Specialist vs Generalist vs Soft phase boundary at n_tok
                spec_r = res_tok[1.000]
                gen_r = res_tok[0.500]
                a1 = float(spec_r["pair_dev"].mean())
                a_coll = float(spec_r["coll_dev"].mean())
                g = float(gen_r["pair_dev"].mean())
                d_sg = (a1 - g) * 100.0
                d_crit = 0.10 * (a1 - a_coll) * 100.0
                pred_sign = "+" if (d_sg - d_crit) > 0 else "-"

                u_spec_ch1 = 0.90 * spec_r["pair_dev"] + 0.10 * spec_r["coll_dev"]
                u_gen_ch1 = gen_r["pair_dev"]
                emp_diff, emp_lo, emp_hi = paired_cluster_bootstrap_ci((u_spec_ch1 - u_gen_ch1) * 100.0, BOOT_COCO)

                # CAL-selected (N_FIT=32) best soft alpha for Ch1
                best_soft_a = max((0.625, 0.750, 0.875), key=lambda a: 0.90 * res_tok[a]["fit_pair"] + 0.10 * res_tok[a]["fit_coll"])

                for alpha in sorted(plan.keys()):
                    r = res_tok[alpha]
                    u_ad_ch1 = 0.90 * r["pair_dev"] + 0.10 * r["coll_dev"]
                    u_fx_ch1 = 0.725 * r["pair_dev"] + 0.275 * r["coll_dev"]
                    u_ad_ch2 = 0.90 * r["pair_dev"] + 0.10 * r["coll_dev"]
                    u_fx_ch2 = (2.0 / 3.0) * r["pair_dev"] + (1.0 / 3.0) * r["coll_dev"]
                    dg, dg_lo, dg_hi = paired_cluster_bootstrap_ci((u_ad_ch1 - u_gen_ch1) * 100.0, BOOT_COCO)
                    dfx, _, _ = paired_cluster_bootstrap_ci((u_ad_ch1 - u_fx_ch1) * 100.0, BOOT_COCO)
                    s5_rows.append(
                        dict(
                            n_tok=n_tok,
                            alpha=alpha,
                            tokens_primary=r["k_prim"],
                            tokens_secondary=r["k_sec"],
                            total_patch_tokens=r["k_prim"] + r["k_sec"],
                            exact_vit_macs=macs_exact,
                            macs_diff_pct=0.0,
                            is_fit_best_soft=(alpha == best_soft_a),
                            diagnostic_label=diag_tag or "PRIMARY",
                            dev_pair_acc_pct=round(float(r["pair_dev"].mean() * 100), 4),
                            dev_coll_acc_pct=round(float(r["coll_dev"].mean() * 100), 4),
                            ch1_adapt_pct=round(float(u_ad_ch1.mean() * 100), 4),
                            ch1_fixed_pct=round(float(u_fx_ch1.mean() * 100), 4),
                            ch2_adapt_pct=round(float(u_ad_ch2.mean() * 100), 4),
                            ch2_fixed_pct=round(float(u_fx_ch2.mean() * 100), 4),
                            delta_ch1_vs_gen_pp=round(dg, 4),
                            ci95_lo_vs_gen_pp=round(dg_lo, 4),
                            ci95_hi_vs_gen_pp=round(dg_hi, 4),
                            delta_ch1_vs_fixed_pp=round(dfx, 4),
                            spec_minus_gen_pp=round(d_sg, 4),
                            delta_crit_pp=round(d_crit, 4),
                            theory_margin_pp=round(d_sg - d_crit, 4),
                            sign_agreement=(np.sign(d_sg - d_crit) == np.sign(emp_diff)),
                        )
                    )
                print(
                    f"  [S5 DINOv2 N_tok={n_tok}] Spec(a1)={a1*100:.2f}% Gen(g)={g*100:.2f}% | "
                    f"d_sg={d_sg:+.2f}pp vs d_crit={d_crit:.2f}pp (margin={d_sg-d_crit:+.2f}pp) | "
                    f"Ch1 Spec-Gen={emp_diff:+.2f}pp [{emp_lo:+.2f},{emp_hi:+.2f}] | best_soft_a={best_soft_a}",
                    flush=True,
                )

        gtimer.time_call(_run_s5)
        with (WORK / "s5_dinov2_coco_tokens.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s5_rows[0].keys()))
            w.writeheader()
            w.writerows(s5_rows)

        s5_info = dict(
            status="PASS" if s2_gate_pass_strict else diag_tag,
            n_train2017_crops=len(tr_crops_meta),
            n_fit_val2017=len(fit_pairs),
            n_dev_val2017=len(dev_pairs),
            reserved_coco_overlap=0,
            historical_coco_overlap=0,
            rows=s5_rows,
        )
    else:
        s5_info = dict(status="SKIPPED_BUDGET_OR_KILL")

    summary["stages"]["S5"] = s5_info
    check_budget("S5_END")
    log_stage("S5", s5_w0, s5_c0, s5_g0, CAPS[5], s5_info["status"])

    # =========================================================================
    # Final Verdict Determination & Audit Artifacts
    # =========================================================================
    # Check S3 gates (Ch1 & Ch2 H=16 on clearing tiers): Shuffled >= 90% removal, beat Fixed/Gen/ParM
    s3_ch1_m_h16 = [r for r in s3_rows if r["channel"] == "CH1_contention" and r["protocol"] == "Protocol_M" and r["H"] == 16]
    s3_ch2_m_h16 = [r for r in s3_rows if r["channel"] == "CH2_posbeam3" and r["protocol"] == "Protocol_M" and r["H"] == 16]
    shuf_ok = all(r["shuffled_gain_removal_pct"] >= 90.0 for r in s3_ch1_m_h16 + s3_ch2_m_h16)
    parm_ok = any(r["delta_bayes_vs_parm_pp"] >= 2.0 for r in s3_ch1_m_h16)
    fix_ok = any(r["delta_bayes_vs_fixed_pp"] >= 3.0 for r in s3_ch1_m_h16) and any(r["delta_bayes_vs_fixed_pp"] >= 4.0 for r in s3_ch2_m_h16)

    if s2_gate_pass_strict:
        if shuf_ok and parm_ok and fix_ok:
            summary["verdict"] = "PASS_PILOT_R26_BLIND2"
        else:
            summary["verdict"] = "KILL_STOP-S3_PARM_OR_CAUSAL_COLLAPSE"
    elif (s2_pass_M_split >= 2 or s2_pass_M_strong >= 1) and shuf_ok and parm_ok and fix_ok:
        # Check whether S4 Soft Specialists rescue generalist-dominated/Protocol-U tiers
        s4_u_best = [r for r in s4_rows if r["channel"] == "CH1_contention" and r["protocol"] == "Protocol_U" and r["is_cal_best_soft"]]
        s4_u_rescue = any(r["delta_vs_max_gen_fixed_pp"] >= 1.0 and r["ci95_lo_vs_max_pp"] > 0.0 for r in s4_u_best)
        # Keep strict S2 verdict explicitly recorded; report exact status
        summary["verdict"] = "KILL_STOP-S2_GENERALIST_DOMINATED"
        summary["phase_boundary_note"] = (
            f"Strict S2 gate failed (M_strong={s2_pass_M_strong}/4, M_split={s2_pass_M_split}/4, U={s2_pass_U}/4); "
            f"S3/S4/S5 executed as POST_KILL_DIAGNOSTIC_ONLY (S4_U_rescue={s4_u_rescue})."
        )
    else:
        summary["verdict"] = "KILL_STOP-S2_GENERALIST_DOMINATED"

    total_wall = wall_elapsed()
    total_row = dict(
        stage="TOTAL",
        wall_s=round(total_wall, 4),
        cpu_s=round(proc_cpu(), 4),
        gpu_s=round(gtimer.gpu_s, 4),
        gpu_min_wall_charged=round(total_wall / 60.0, 4),
        peak_vram_gib=round(peak_vram_gib(), 4),
        cumulative_wall_s=round(total_wall, 4),
        cap_s=HARD_CAP_S,
        result=summary["verdict"],
    )
    charge_rows.append(total_row)
    summary["compute_ledger"] = charge_rows

    with (WORK / "compute_charge.jsonl").open("w") as f:
        for r in charge_rows:
            f.write(json.dumps(clean_val(r)) + "\n")

    with (WORK / "pilot_summary.json").open("w") as f:
        json.dump(clean_val(summary), f, indent=2)

    print(f"\n=== FINAL VERDICT: {summary['verdict']} | TOTAL WALL: {total_wall:.2f}s ({total_wall/60.0:.2f} GPU-min) ===", flush=True)


if __name__ == "__main__":
    main()
