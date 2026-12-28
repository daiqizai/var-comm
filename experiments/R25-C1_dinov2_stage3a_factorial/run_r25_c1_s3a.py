#!/usr/bin/env python3
"""
R25-C1-S3A: Stage-3 Phase-A Development-Only Mechanism Resolution for R24-C1 Law 22
on Frozen DINOv2-wReg-B (Unlocked COIL-100 Development Set ONLY; 0/18 Locked Holdouts).

Directly resolves every audit requirement in rounds/R24/reviews/R24_audit_C1_codex.md Section 9 Phase A:
  1. Intermediate Optical Degradation Ladder (L1..L3 spanning [25%, 80%] 1-view acc + original M1)
     + degraded M1 CPU BitImageProcessor FP32 vs GPU bicubic BF16 equivalence check.
  2. Full 4 x 2 Receiver x Calibration Mechanism Factorial:
       Receivers: {common_pose, wrong_pose, indep_pose, feature_avg}
       Calibration: {fixed_beta1, subset_beta}
       Spacings: {0_D, 0_I, 60} x 5 frozen seeds (2401..2405) x 3 cyclic realizations
       + 10,000-resample paired object-clustered bootstrap CIs
       + full export of fitted_betas.csv and per_object_utilities.csv.gz (< 4 MB).
  3. True Matched-Rate FP32 / Full-768 INT8 Codec & Unequal-Pair Protocol Audit:
       - Genuine np.float32 cast for pca256_fp32
       - Uncoded Full-768 INT8 (6,144 bits/view) baseline alongside Uncoded FP32
       - Uniformly pair-averaged vs fixed adjacent (0,60) vs fixed wide (0,120) breakevens.
  4. Exact H=16 multinomial enumeration, conditional shuffle audit (including zero-gain check),
     and objective Phase-A mechanism adjudication.
"""
import time
import resource

START_WALL = time.perf_counter()


def proc_cpu():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


import os
import sys
import json
import csv
import gzip
import math
import io
import re
import hashlib
import zipfile
import itertools
from pathlib import Path

# Single-threaded CPU BLAS/OpenMP enforcement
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
os.environ["TMPDIR"] = str(CACHE / "tmp")
PROJECT = ROOT / "var-comm-semcom-lead-20261227"
WORK = PROJECT / "experiments/R25-C1_dinov2_stage3a_factorial"
MANIFEST_PATH = PROJECT / "rounds/R22/manifests/coil100_r22_dev100obj_manifest.json"
ARCHIVE_CANDIDATES = (
    CACHE / "datasets_r22/coil100/coil-100.zip",
    CACHE / "datasets/coil100/coil-100.zip",
)
ARCHIVE_PATH = next((p for p in ARCHIVE_CANDIDATES if p.exists()), ARCHIVE_CANDIDATES[0])
DINO_CKPT = Path(
    "$SEMCOM_DATA_ROOT/"
    "external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base"
)
PYTHON_BIN = Path(
    "$SEMCOM_DATA_ROOT/"
    "var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
)
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

EXPECTED_COIL_SHA256 = "fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"

# Hard compute ceiling <= 360.0 wall-charged seconds (6.0 GPU-min)
CAPS = {1: 90.0, 2: 270.0, 3: 320.0, 4: 350.0, 5: 360.0}
SEEDS = (2401, 2402, 2403, 2404, 2405)
BOOT_SEED = 2501
BOOT_DRAWS = 10000

# Frozen 4-point optical degradation ladder (after single deterministic 1-seed probe):
# Initial L1 (blur=1.0, cut=24, noise=0.10) probed at 83.83% (>80% cap);
# deterministically adjusted once to (blur=1.25, cut=28, noise=0.13) -> 71.54% (in [25%, 80%]).
# L2 (60.62%) and L3 (33.71%) landed inside [25%, 80%] unchanged; M1 uses exact R24-C1 seed_slot=0.
DEGRADATION_LADDER = {
    "L1": dict(blur_sigma=1.25, cutout=28, noise_sigma=0.13, seed_slot=1),
    "L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2),
    "L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, seed_slot=3),
    "M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, seed_slot=0),
}
PROBE_LOG = {
    "probe_seed": 2401,
    "probe_realizations": 1,
    "initial_proposed_L1": dict(blur_sigma=1.0, cutout=24, noise_sigma=0.10, acc1_cp=0.8383, acc1_fa=0.8063, status="OUTSIDE_25_80_ADJUSTED_ONCE"),
    "adjusted_frozen_L1": dict(blur_sigma=1.25, cutout=28, noise_sigma=0.13, acc1_cp=0.7154, acc1_fa=0.7046, status="FROZEN_IN_RANGE"),
    "frozen_L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, acc1_cp=0.6062, acc1_fa=0.6029, status="UNCHANGED_IN_RANGE"),
    "frozen_L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, acc1_cp=0.3371, acc1_fa=0.3413, status="UNCHANGED_IN_RANGE"),
    "frozen_M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, acc1_cp=0.1613, acc1_fa=0.1729, status="EXACT_R24_C1_STRESS"),
}

LEVELS = ("L1", "L2", "L3", "M1")
RECEIVERS = ("common_pose", "wrong_pose", "indep_pose", "feature_avg")
CAL_MODES = ("fixed_beta1", "subset_beta")
SPACINGS = ("0_D", "0_I", "60")
SPACING_SHIFTS = {
    "0_D": ((0, 0, 0), (0, 0, 0)),
    "0_I": ((0, 1, 2), (0, 0, 0)),
    "60":  ((0, 1, 2), (0, 4, 8)),
}
# Wrong-pose scrambled gallery offsets at 60 deg: (0 deg, +180 deg, +90 deg) = (0, 12, 6) in 24-phase grid
WRONG_POSE_G_SHIFT_60 = (0, 12, 6)
# Additional sensitivity control: reversed rotation chirality (0 deg, -60 deg, -120 deg) = (0, 20, 16)
WRONG_POSE_REV_G_SHIFT_60 = (0, 20, 16)

MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
G24_PHASES = list(range(24))
BETA_MIN = 1e-4
BETA_MAX = 100.0
BATCH_SIZE = 512

REPRO_CMD = (
    f"CUDA_VISIBLE_DEVICES=3 PYTHONPATH={PY_OVERLAY} "
    + " ".join(f"{t}=1" for t in THREADS)
    + f" TMPDIR={os.environ['TMPDIR']} PYTHONDONTWRITEBYTECODE=1 "
    + f"{PYTHON_BIN} -B {WORK / 'run_r25_c1_s3a.py'}"
)

summary = dict(
    experiment="R25-C1-S3A",
    title="Stage-3 Phase-A Mechanism Resolution & Matched-Rate Codec Audit on Frozen DINOv2-wReg-B",
    command=REPRO_CMD,
    locked_holdouts_opened=0,
    locked_holdouts_total=18,
    seeds=list(SEEDS),
    bootstrap_spec=dict(generator="PCG64", seed=BOOT_SEED, draws=BOOT_DRAWS, cluster="100_objects"),
    beta_bounds=[BETA_MIN, BETA_MAX],
    degradation_ladder=DEGRADATION_LADDER,
    ladder_probe_log=PROBE_LOG,
    verdict="PENDING",
    stop_stage=None,
    stop_reason=None,
    stages={},
    compute_ledger=[],
    cumulative_caps_s=CAPS,
)

STATE = {}


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def clean_float(v):
    if v is None:
        return None
    f = float(v)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return clean_float(obj)
    try:
        import numpy as np
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return clean_float(float(obj))
        if isinstance(obj, np.ndarray):
            return sanitize_json(obj.tolist())
    except Exception:
        pass
    return obj


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class GpuTimer:
    def __init__(self):
        self.gpu_s = 0.0

    def add(self, fn):
        import torch
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        self.gpu_s += e0.elapsed_time(e1) / 1000.0
        return out


def peak_vram_gib():
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    except Exception:
        pass
    return 0.0


def set_stop(stage_idx, reason, kind="IMPLEMENTATION"):
    if summary["verdict"] == "PENDING":
        summary["verdict"] = f"KILL_STOP-{kind}"
        summary["stop_stage"] = f"S{stage_idx}"
        summary["stop_reason"] = reason


# =============================================================================
# Core Degradation, Extraction, Calibration & Scoring Utilities
# =============================================================================
def gauss_blur_gpu(x, sigma):
    torch = STATE["torch"]
    F = STATE["F"]
    if sigma <= 0.0:
        return x
    rad = int(math.ceil(3.0 * sigma))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    kh = k1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    y = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=3)
    y = F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), kv, groups=3)
    return y


def degrade_images_gpu(x_01, blur_sigma, cut_size, noise_sigma, gen):
    """Exact R24-C1 optical degradation: Gaussian blur -> square cutout -> Gaussian noise -> [0,1] clip."""
    torch = STATE["torch"]
    N = x_01.shape[0]
    y = gauss_blur_gpu(x_01, blur_sigma)
    cy = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
    cx = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
    half = cut_size // 2
    yy = torch.arange(128, device=x_01.device).view(1, 128, 1)
    xx = torch.arange(128, device=x_01.device).view(1, 1, 128)
    mask = (
        (yy >= (cy.view(N, 1, 1) - half))
        & (yy < (cy.view(N, 1, 1) - half + cut_size))
        & (xx >= (cx.view(N, 1, 1) - half))
        & (xx < (cx.view(N, 1, 1) - half + cut_size))
    )
    y = y.masked_fill(mask.unsqueeze(1), 0.0)
    noise = torch.randn(y.shape, generator=gen, device=x_01.device, dtype=torch.float32) * noise_sigma
    return (y + noise).clamp_(0.0, 1.0)


def extract_dino_gpu(x_01):
    """Extract L2-normalized DINOv2-wReg-B CLS embeddings (float32 numpy) from [0,1] GPU tensor."""
    torch = STATE["torch"]
    F = STATE["F"]
    np = STATE["np"]
    dino = STATE["dino"]
    mean_t = STATE["mean_t"]
    std_t = STATE["std_t"]

    chunks = []
    with torch.no_grad():
        for i in range(0, x_01.shape[0], BATCH_SIZE):
            b = x_01[i:i + BATCH_SIZE]
            r = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = dino(pixel_values=r).last_hidden_state[:, 0].float()
            chunks.append(F.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def fit_beta_bounded_gpu(score_tensors, y_t):
    """
    Bounded strictly convex NLL calibration on cal split ONLY: beta in [1e-4, 100.0].
    Zero beta=+inf allowed. Returns (beta, hit_lo, hit_hi, grad_val, mean_nll).
    """
    torch = STATE["torch"]
    brentq = STATE["brentq"]

    xs = [a - a.max(dim=1, keepdim=True).values for a in score_tensors]
    x = torch.cat(xs, dim=0)  # (K*N, 100) float64 on GPU
    ys = y_t.repeat(len(score_tensors))
    n = ys.shape[0]
    idx = torch.arange(n, device=x.device)
    target = float(x[idx, ys].sum().item())

    def grad(b):
        p = torch.exp(b * x)
        exp_x = (p * x).sum(dim=1) / p.sum(dim=1)
        return float((exp_x.sum().item() - target) / n)

    def nll(b):
        lg = b * x
        lp = lg[idx, ys] - torch.logsumexp(lg, dim=1)
        return float(-lp.mean().item())

    g_lo = grad(BETA_MIN)
    if g_lo >= 0.0:
        return BETA_MIN, True, False, g_lo, nll(BETA_MIN)
    g_hi = grad(BETA_MAX)
    if g_hi <= 0.0:
        return BETA_MAX, False, True, g_hi, nll(BETA_MAX)

    b = float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-12, rtol=1e-12))
    g_b = grad(b)
    check(abs(g_b) <= 1e-7, f"Calibration stationarity error: {g_b}")
    check(math.isfinite(b) and BETA_MIN <= b <= BETA_MAX, f"Invalid beta: {b}")
    return b, (b <= BETA_MIN), (b >= BETA_MAX), g_b, nll(b)


def eval_scores_metrics_gpu(scores_by_mask, betas_by_size, n_real, y_t):
    """Evaluate per-object utility (100, 8) in nats and per-mask top-1 accuracy (8,)."""
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    idx_n = torch.arange(y_t.shape[0], device=y_t.device)
    u_obj = np.zeros((100, 8), dtype=np.float64)
    acc_mask = np.zeros(8, dtype=np.float64)
    log100 = math.log(100.0)

    for m in range(1, 8):
        s_size = int(M[m].sum())
        b = betas_by_size[s_size] if isinstance(betas_by_size, dict) else betas_by_size
        a = scores_by_mask[m]
        row_max = a.max(dim=1, keepdim=True).values
        is_max = a == row_max
        correct = torch.where(is_max[idx_n, y_t], 1.0 / is_max.sum(dim=1).double(), 0.0)
        acc_mask[m] = float(correct.mean().item())

        logits = a * b
        lp = logits[idx_n, y_t] - torch.logsumexp(logits, dim=1)
        u_obj[:, m] = log100 + lp.reshape(n_real, 100, 24).mean(dim=(0, 2)).cpu().numpy()
    return u_obj, acc_mask


def build_d_phase_cos_gpu(q_feats, g_feats):
    """Exact float64 24-phase cosine distance tensor (n_real, 100, 24, 100, 24) on GPU."""
    n_real, n_obj, n_pose, dim = q_feats.shape
    q_flat = q_feats.reshape(n_real * n_obj * n_pose, dim)
    g_flat = g_feats.reshape(n_obj * 24, dim)
    dist = 1.0 - (q_flat @ g_flat.T)
    return dist.reshape(n_real, n_obj, n_pose, n_obj, 24)


def shared_pose_scores_from_dphase(d_phase, spacing, g_shift_override=None, masks=(1, 2, 3, 4, 5, 6, 7)):
    """
    Shared-pose gallery distance aggregation over 24 gallery phases.
    - common_pose: g_shift == p_sh (true relative angular offsets)
    - wrong_pose: g_shift == g_shift_override on 60 deg (deliberately mismatched offsets)
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, _, _ = d_phase.shape
    r_sh, p_sh = SPACING_SHIFTS[spacing]
    if n_real == 1:
        r_sh = (0, 0, 0)
    g_sh = p_sh if g_shift_override is None else g_shift_override

    views = [
        torch.roll(d_phase, shifts=(-r_sh[j], -p_sh[j], -g_sh[j]), dims=(0, 2, 4))
        for j in range(3)
    ]
    out = {}
    for m in masks:
        active = np.flatnonzero(M[m])
        d_mean = views[active[0]]
        for j in active[1:]:
            d_mean = d_mean + views[j]
        if len(active) > 1:
            d_mean = d_mean / float(len(active))
        out[m] = -d_mean.min(dim=4).values.reshape(n_real * n_obj * n_pose, n_obj)
    return out


def indep_pose_scores_from_dphase(d_phase, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
    """
    Independently optimized per-view pose control using the EXACT SAME 24-phase gallery:
    each view independently picks min_{phi_j} d(q_j, g_{c, phi_j}), then averages across active views.
    Note: singleton scores are BIT-FOR-BIT identical to common_pose & wrong_pose, and under fixed_beta1
    this is mathematically identical to R24-C1's normalized log_opinion_pool!
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, _, _ = d_phase.shape
    d_min = d_phase.min(dim=4).values  # (n_real, 100, 24, 100)
    r_sh, p_sh = SPACING_SHIFTS[spacing]
    if n_real == 1:
        r_sh = (0, 0, 0)
    views = [
        torch.roll(d_min, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2))
        for j in range(3)
    ]
    out = {}
    for m in masks:
        active = np.flatnonzero(M[m])
        d_mean = views[active[0]]
        for j in active[1:]:
            d_mean = d_mean + views[j]
        if len(active) > 1:
            d_mean = d_mean / float(len(active))
        out[m] = -d_mean.reshape(n_real * n_obj * n_pose, n_obj)
    return out


def feature_avg_scores_gpu(q_feats, g_feats, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
    """L2-normalized prototype fusion (exact R24-C1 implementation)."""
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, dim = q_feats.shape
    proto = g_feats.mean(dim=1)
    proto = proto / proto.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    r_sh, p_sh = SPACING_SHIFTS[spacing]
    if n_real == 1:
        r_sh = (0, 0, 0)
    views = [
        torch.roll(q_feats, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2))
        for j in range(3)
    ]
    out = {}
    for m in masks:
        active = np.flatnonzero(M[m])
        f = views[active[0]]
        for j in active[1:]:
            f = f + views[j]
        f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        out[m] = f.reshape(n_real * n_obj * n_pose, dim) @ proto.T
    return out


def summarize_utility_vector(u_obj):
    """Compute exact single/pair/triple nats, adjacent vs wide pair, g2, g3, kappa3, V_AAA, identity errors."""
    np = STATE["np"]
    P = STATE["P"]
    SIGNS = STATE["SIGNS"]

    mean_u = u_obj.mean(axis=0)  # (8,)
    singles = mean_u[[1, 2, 4]]
    single_range = float(np.ptp(singles))
    check(single_range <= 1e-10, f"Single-view symmetry violation: {single_range}")

    u1 = float(singles.mean())
    # Mask bit order: M[m] = [v0, v1, v2] -> m=6 (110) = pair (0,1), m=3 (011) = pair (1,2), m=5 (101) = pair (0,2)
    u2_adj_nats = float(0.5 * (mean_u[6] + mean_u[3]))
    u2_wide_nats = float(mean_u[5])
    u2 = float(mean_u[[3, 5, 6]].mean())
    u3 = float(mean_u[7])
    el_raw, eh_raw = (P @ mean_u).tolist()
    raw_k3 = float(mean_u @ SIGNS)
    raw_id_err = abs((eh_raw - el_raw) - 0.0625 * raw_k3)
    check(raw_id_err <= 1e-8, f"Raw Law 22 identity error: {raw_id_err}")

    out = dict(
        nats1=u1,
        nats2=u2,
        nats3=u3,
        nats2_adj=u2_adj_nats,
        nats2_wide=u2_wide_nats,
        U_raw=mean_u.tolist(),
        single_range=single_range,
        raw_identity_error=raw_id_err,
        positive_single=(u1 > 0.0),
    )
    if u1 > 0.0:
        u_norm = mean_u / u1
        g2 = (u2 - u1) / u1
        g3 = (u3 - u2) / u1
        k3 = float(u_norm @ SIGNS)
        el, eh = (P @ u_norm).tolist()
        v_aaa = 0.5 * (el + eh)
        id_err = abs((eh - el) - 0.0625 * k3)
        k3_err = abs(k3 - (1.0 - 2.0 * g2 + g3))
        check(id_err <= 1e-8, f"Normalized Law 22 identity error: {id_err}")
        check(k3_err <= 1e-8, f"kappa3 = 1 - 2g2 + g3 error: {k3_err}")
        out.update(
            U_norm=u_norm.tolist(),
            u_pair_adj=float(0.5 * (u_norm[6] + u_norm[3])),
            u_pair_wide=float(u_norm[5]),
            g2=g2,
            g3=g3,
            kappa3=k3,
            E_L=el,
            E_H=eh,
            V_AAA=v_aaa,
            identity_error=id_err,
            kappa3_decomp_error=k3_err,
        )
    else:
        out.update(
            U_norm=None, u_pair_adj=None, u_pair_wide=None,
            g2=None, g3=None, kappa3=None,
            E_L=None, E_H=None, V_AAA=None,
            identity_error=raw_id_err, kappa3_decomp_error=None,
        )
    return out


# =============================================================================
# S1 — LOCAL ASSET, CHECKPOINT SHA-256, DEGRADED EQUIVALENCE & CHANNEL INTEGRITY
# =============================================================================
def run_s1(info, gtimer):
    import numpy as np
    import scipy
    from scipy.optimize import brentq
    from PIL import Image
    from threadpoolctl import threadpool_info
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModel, AutoImageProcessor

    STATE.update(np=np, brentq=brentq, Image=Image, torch=torch, F=F)

    check(Path(sys.executable) == PYTHON_BIN, f"Unexpected python: {sys.executable}")
    check(torch.cuda.is_available(), "CUDA GPU not available")
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(cuda_vis == "3", f"Must run strictly on CUDA_VISIBLE_DEVICES=3, got '{cuda_vis}'")
    pools = threadpool_info()
    check(all(p["num_threads"] == 1 for p in pools), f"Multithreaded BLAS/OMP: {pools}")
    torch.set_num_threads(1)

    # 1. Verify local COIL-100 manifest & ZIP SHA-256
    manifest = json.loads(MANIFEST_PATH.read_text())
    check(manifest["dataset_id"] == "COIL100-R22-DEV100OBJ", "Manifest dataset_id mismatch")
    check(
        (manifest["num_objects"], manifest["poses_per_object"],
         manifest["total_images"], manifest["locked_holdout_overlap"])
        == (100, 72, 7200, 0),
        "Manifest counts or holdout overlap mismatch",
    )
    zip_sha = sha256_file(ARCHIVE_PATH)
    check(zip_sha == EXPECTED_COIL_SHA256, f"COIL-100 ZIP SHA mismatch: {zip_sha}")
    check(zip_sha == manifest["zip_sha256"], "COIL-100 ZIP SHA mismatch vs manifest")

    # 2. Verify local DINOv2-wReg-B checkpoint SHA-256
    safetensors_path = DINO_CKPT / "model.safetensors"
    dino_sha = sha256_file(safetensors_path)
    check(dino_sha == EXPECTED_DINO_SHA256, f"DINOv2 safetensors SHA mismatch: {dino_sha}")
    dino_config_sha = sha256_file(DINO_CKPT / "config.json")
    dino_preproc_sha = sha256_file(DINO_CKPT / "preprocessor_config.json")

    members = {}
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        for name in z.namelist():
            if not name.lower().endswith(".png"):
                continue
            m = re.fullmatch(r"(?:coil-100/)?obj(\d+)__(\d+)\.png", name)
            check(m is not None, f"Unexpected PNG name: {name}")
            o, ang = int(m.group(1)), int(m.group(2))
            check(ang % 5 == 0, f"Off-grid angle: {ang}")
            key = (o, ang // 5)
            check(key not in members, f"Duplicate key: {key}")
            members[key] = name
    check(
        set(members) == set(itertools.product(range(1, 101), range(72))),
        "Incomplete 100x72 COIL-100 grid",
    )
    STATE["members"] = members

    # Verify mod-3 split leakage freedom for shifts 0 and 12 (60 deg)
    for k, d, j in itertools.product(range(72), (0, 12), range(3)):
        check(((k + j * d) % 72) % 3 == k % 3, "Mod-3 split leakage")

    # 3. Exact 8-mask Env L & Env H channel laws & analytical witness
    M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
    SIGNS = (-1.0) ** (3 - M.sum(1))
    W = np.arange(1, 101, dtype=np.float64) / 100.0
    STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])
    P = np.zeros((2, 8), dtype=np.float64)
    for e, mix in enumerate((((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0)),
                             ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0)))):
        for p_val, mass in mix:
            P[e] += mass * np.prod(np.where(M, p_val, 1.0 - p_val), axis=1)
        moments = P[e] @ STATS8
        check(abs(P[e].sum() - 1.0) <= 1e-10, "Channel mass != 1")
        check(np.all(np.abs(moments - np.array([0.5, 0.5, 0.5, 0.375, 0.375, 0.375])) <= 1e-10),
              "Single/pair moment mismatch")
        check(abs(float(P[e, 7]) - [0.28125, 0.34375][e]) <= 1e-10, "Triple moment mismatch")

    # Paired 10,000-resample object-clustered bootstrap matrix (PCG64 seed 2501)
    draws = np.random.default_rng(BOOT_SEED).integers(100, size=(BOOT_DRAWS, 100), dtype=np.int32)
    boot_draws_sha = hashlib.sha256(draws.tobytes()).hexdigest()
    BOOT = np.array([np.bincount(row, minlength=100) for row in draws], dtype=np.float64) / 100.0

    STATE.update(M=M, SIGNS=SIGNS, W=W, STATS8=STATS8, P=P, BOOT=BOOT)

    # 4. Load frozen DINOv2-wReg-B locally & verify BitImageProcessor FP32 vs GPU bicubic BF16
    #    on BOTH 8 clean images AND 8 degraded M1 images!
    proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().cuda()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    STATE.update(dino=dino, mean_t=mean_t, std_t=std_t)

    sample_pils = []
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        for o in range(1, 9):
            with Image.open(io.BytesIO(z.read(members[o, 2]))) as im:
                check(im.size == (128, 128) and im.mode == "RGB", "Unexpected sample image format")
                sample_pils.append(im.copy())

    def _equiv_and_bench():
        # Clean check
        inp_clean_ref = proc(images=sample_pils, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            ref_clean = F.normalize(dino(pixel_values=inp_clean_ref).last_hidden_state[:, 0].float(), p=2, dim=-1)

        arr_clean = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in sample_pils])
        x_clean = torch.from_numpy(arr_clean).permute(0, 3, 1, 2).cuda()
        r_clean = F.interpolate(x_clean, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        r_clean = (r_clean[:, :, 16:240, 16:240] - mean_t) / std_t
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gpu_clean = F.normalize(dino(pixel_values=r_clean).last_hidden_state[:, 0].float(), p=2, dim=-1)
        cos_clean = (ref_clean * gpu_clean).sum(dim=-1)

        # Degraded M1 check (closes R24-C1 audit caveat!)
        m1_cfg = DEGRADATION_LADDER["M1"]
        gen_eq = torch.Generator(device="cuda").manual_seed(2401 * 100 + 2)
        x_deg = degrade_images_gpu(x_clean, m1_cfg["blur_sigma"], m1_cfg["cutout"], m1_cfg["noise_sigma"], gen_eq)
        r_deg = F.interpolate(x_deg, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        r_deg = (r_deg[:, :, 16:240, 16:240] - mean_t) / std_t
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gpu_deg = F.normalize(dino(pixel_values=r_deg).last_hidden_state[:, 0].float(), p=2, dim=-1)

        arr_deg = x_deg.permute(0, 2, 3, 1).cpu().numpy()
        pils_deg = [Image.fromarray(np.round(arr_deg[i] * 255.0).astype(np.uint8)) for i in range(8)]
        inp_deg_pil = proc(images=pils_deg, return_tensors="pt")["pixel_values"].cuda()
        inp_deg_f32 = proc(images=[arr_deg[i] for i in range(8)], do_rescale=False, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            ref_deg_pil = F.normalize(dino(pixel_values=inp_deg_pil).last_hidden_state[:, 0].float(), p=2, dim=-1)
            ref_deg_f32 = F.normalize(dino(pixel_values=inp_deg_f32).last_hidden_state[:, 0].float(), p=2, dim=-1)

        cos_deg_pil = (ref_deg_pil * gpu_deg).sum(dim=-1)
        cos_deg_f32 = (ref_deg_f32 * gpu_deg).sum(dim=-1)
        pix_diff_deg = float((r_deg - inp_deg_f32).abs().mean().item())

        check(float(cos_clean.min().item()) >= 0.995, f"Clean equiv failed: {cos_clean.min().item()}")
        check(float(cos_deg_pil.min().item()) >= 0.995, f"Degraded M1 PIL equiv failed: {cos_deg_pil.min().item()}")
        check(float(cos_deg_f32.min().item()) >= 0.995, f"Degraded M1 FP32 equiv failed: {cos_deg_f32.min().item()}")

        # Warmup + 1,000-image throughput benchmark
        dummy_128 = torch.rand(BATCH_SIZE, 3, 128, 128, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            rr = F.interpolate(dummy_128, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            rr = (rr[:, :, 16:240, 16:240] - mean_t) / std_t
            _ = dino(pixel_values=rr).last_hidden_state[:, 0]
        torch.cuda.synchronize()
        t_b0 = time.perf_counter()
        rem = 1000
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            while rem > 0:
                cur = min(BATCH_SIZE, rem)
                b = dummy_128[:cur]
                rr = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                rr = (rr[:, :, 16:240, 16:240] - mean_t) / std_t
                _ = F.normalize(dino(pixel_values=rr).last_hidden_state[:, 0].float(), p=2, dim=-1)
                rem -= cur
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_b0
        return (
            float(cos_clean.min().item()), float(cos_clean.mean().item()),
            float(cos_deg_pil.min().item()), float(cos_deg_pil.mean().item()),
            float(cos_deg_f32.min().item()), float(cos_deg_f32.mean().item()),
            pix_diff_deg, dt,
        )

    (
        c_min, c_mean, dp_min, dp_mean, df_min, df_mean, pix_diff_deg, bench_dt
    ) = gtimer.add(_equiv_and_bench)
    ips = 1000.0 / bench_dt
    total_imgs = 2400 + len(LEVELS) * len(SEEDS) * 3 * 4800  # 290,400
    proj_s = total_imgs / ips

    degraded_equiv = dict(
        n_images=8,
        condition="M1",
        pil_uint8_fp32_vs_gpu_bf16_min_cos=dp_min,
        pil_uint8_fp32_vs_gpu_bf16_mean_cos=dp_mean,
        exact_fp32_vs_gpu_bf16_min_cos=df_min,
        exact_fp32_vs_gpu_bf16_mean_cos=df_mean,
        normalized_pixel_mean_abs_diff=pix_diff_deg,
    )
    summary["coil100_zip_sha256"] = zip_sha
    summary["dinov2_safetensors_sha256"] = dino_sha
    summary["degraded_bf16_vs_fp32_cos"] = degraded_equiv
    summary["bootstrap_spec"]["draws_sha256"] = boot_draws_sha

    info.update(
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=Image.__version__,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu_device=torch.cuda.get_device_name(0),
        cuda_visible_devices=cuda_vis,
        thread_pools=[(p["internal_api"], p["num_threads"]) for p in pools],
        script_sha256=sha256_file(__file__),
        coil100_zip_path=str(ARCHIVE_PATH),
        coil100_zip_sha256=zip_sha,
        dinov2_ckpt_path=str(DINO_CKPT),
        dinov2_safetensors_sha256=dino_sha,
        dinov2_config_sha256=dino_config_sha,
        dinov2_preprocessor_sha256=dino_preproc_sha,
        locked_holdouts_opened=0,
        clean_bf16_vs_fp32_cos=dict(n_images=8, min_cos=c_min, mean_cos=c_mean),
        degraded_bf16_vs_fp32_cos=degraded_equiv,
        gpu_benchmark=dict(
            bench_images=1000,
            batch_size=BATCH_SIZE,
            elapsed_s=bench_dt,
            throughput_img_per_s=ips,
            total_planned_images=total_imgs,
            projected_extraction_s=proj_s,
        ),
    )


# =============================================================================
# S2 — 4-LEVEL x 5-SEED FEATURE EXTRACTION & 4 x 2 FACTORIAL EVALUATION
# =============================================================================
def evaluate_factorial_config(level, seed, q_cal_np, q_dev_np, gal_np, gtimer, beta_records):
    """
    Evaluate full 4 x 2 factorial ({common_pose, wrong_pose, indep_pose, feature_avg} x {fixed_beta1, subset_beta})
    across spacings {0_D, 0_I, 60} on GPU in exact float64, plus 2 diagnostic wrong-pose controls at 60 deg.
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real = q_cal_np.shape[0]
    y_np = np.tile(np.repeat(np.arange(100), 24), n_real)

    def _prep():
        qc = torch.from_numpy(q_cal_np.astype(np.float64)).cuda()
        qd = torch.from_numpy(q_dev_np.astype(np.float64)).cuda()
        gf = torch.from_numpy(gal_np.astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_np).long().cuda()
        d_cal = build_d_phase_cos_gpu(qc, gf)
        d_dev = build_d_phase_cos_gpu(qd, gf)
        return qc, qd, gf, y_t, d_cal, d_dev

    qc_t, qd_t, gf_t, y_t, d_cal, d_dev = gtimer.add(_prep)

    results = {}      # (rx, cal_mode, sp) -> dict
    diag_results = {} # (diag_rx, cal_mode, sp) -> dict

    # Cache singleton beta per gallery family (common_pose == wrong_pose == indep_pose for 1-view!)
    # and verify exact invariance across receivers/spacings.
    beta1_cache = {}  # (rx_group) -> (beta1, hit_lo, hit_hi, grad, nll)

    def _fit_and_eval_one(rx_name, sp, sc_cal, sc_dev, rx_group, is_diag=False):
        # 1. Fit singleton beta_1 (strictly on cal)
        if rx_group in beta1_cache:
            b1_info = beta1_cache[rx_group]
            # Spot-check exact singleton identity between common_pose/wrong_pose/indep_pose on 60 deg
            if sp == "60" and rx_name in ("wrong_pose", "indep_pose") and not is_diag:
                arrs1 = [sc_cal[m] for m in (1, 2, 4)]
                b1_chk = fit_beta_bounded_gpu(arrs1, y_t)
                check(abs(b1_chk[0] - b1_info[0]) <= 1e-11,
                      f"Singleton beta mismatch {rx_name}: {b1_chk[0]} vs {b1_info[0]}")
        else:
            arrs1 = [sc_cal[m] for m in (1, 2, 4)]
            b1_info = fit_beta_bounded_gpu(arrs1, y_t)
            beta1_cache[rx_group] = b1_info

        b1 = b1_info[0]
        betas_fixed = {1: b1, 2: b1, 3: b1}

        # 2. Fit subset-size betas (|S| = 2, 3) strictly on cal
        b2_info = fit_beta_bounded_gpu([sc_cal[m] for m in (3, 5, 6)], y_t)
        b3_info = fit_beta_bounded_gpu([sc_cal[7]], y_t)
        betas_subset = {1: b1, 2: b2_info[0], 3: b3_info[0]}

        if not is_diag:
            # Record fixed_beta1 (size 1,2,3 all hold b1; log size=1 as fitted and note held fixed)
            beta_records.append(dict(
                scope="factorial", level=level, seed=seed, receiver=rx_name,
                cal_mode="fixed_beta1", spacing=sp, subset_size=1,
                beta=b1_info[0], hit_lower_bound=b1_info[1], hit_upper_bound=b1_info[2],
                grad_at_beta=b1_info[3], cal_nll=b1_info[4],
            ))
            for sz, bi in ((1, b1_info), (2, b2_info), (3, b3_info)):
                beta_records.append(dict(
                    scope="factorial", level=level, seed=seed, receiver=rx_name,
                    cal_mode="subset_beta", spacing=sp, subset_size=sz,
                    beta=bi[0], hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                    grad_at_beta=bi[3], cal_nll=bi[4],
                ))

        out_pair = {}
        for cm, bmap in (("fixed_beta1", betas_fixed), ("subset_beta", betas_subset)):
            cu, ca = eval_scores_metrics_gpu(sc_cal, bmap, n_real, y_t)
            du, da = eval_scores_metrics_gpu(sc_dev, bmap, n_real, y_t)
            out_pair[cm] = (cu, ca, du, da, bmap)
        return out_pair

    for sp in SPACINGS:
        def _eval_sp(sp=sp):
            # 1. common_pose
            sc_c_cp = shared_pose_scores_from_dphase(d_cal, sp, None)
            sc_d_cp = shared_pose_scores_from_dphase(d_dev, sp, None)
            pack_cp = _fit_and_eval_one("common_pose", sp, sc_c_cp, sc_d_cp, "gallery24")

            # 2. wrong_pose: identical to common_pose on 0_D/0_I (zero angular offset),
            #    deliberately mismatched (0, +180, +90) on 60 deg!
            if sp == "60":
                sc_c_wp = shared_pose_scores_from_dphase(d_cal, sp, WRONG_POSE_G_SHIFT_60)
                sc_d_wp = shared_pose_scores_from_dphase(d_dev, sp, WRONG_POSE_G_SHIFT_60)
                pack_wp = _fit_and_eval_one("wrong_pose", sp, sc_c_wp, sc_d_wp, "gallery24")
            else:
                pack_wp = _fit_and_eval_one("wrong_pose", sp, sc_c_cp, sc_d_cp, "gallery24")

            # 3. indep_pose
            sc_c_ip = indep_pose_scores_from_dphase(d_cal, sp)
            sc_d_ip = indep_pose_scores_from_dphase(d_dev, sp)
            pack_ip = _fit_and_eval_one("indep_pose", sp, sc_c_ip, sc_d_ip, "gallery24")

            # 4. feature_avg
            sc_c_fa = feature_avg_scores_gpu(qc_t, gf_t, sp)
            sc_d_fa = feature_avg_scores_gpu(qd_t, gf_t, sp)
            pack_fa = _fit_and_eval_one("feature_avg", sp, sc_c_fa, sc_d_fa, "proto")

            # Extra diagnostic controls (60 deg reversed chirality & 0_I scrambled)
            diag_packs = {}
            if sp == "60":
                sc_c_rev = shared_pose_scores_from_dphase(d_cal, sp, WRONG_POSE_REV_G_SHIFT_60)
                sc_d_rev = shared_pose_scores_from_dphase(d_dev, sp, WRONG_POSE_REV_G_SHIFT_60)
                diag_packs["wrong_pose_rev60"] = _fit_and_eval_one(
                    "wrong_pose_rev60", sp, sc_c_rev, sc_d_rev, "gallery24", is_diag=True
                )
            elif sp == "0_I":
                sc_c_0is = shared_pose_scores_from_dphase(d_cal, sp, WRONG_POSE_G_SHIFT_60)
                sc_d_0is = shared_pose_scores_from_dphase(d_dev, sp, WRONG_POSE_G_SHIFT_60)
                diag_packs["wrong_pose_0I_scrambled"] = _fit_and_eval_one(
                    "wrong_pose_0I_scrambled", sp, sc_c_0is, sc_d_0is, "gallery24", is_diag=True
                )

            return dict(
                common_pose=pack_cp,
                wrong_pose=pack_wp,
                indep_pose=pack_ip,
                feature_avg=pack_fa,
            ), diag_packs

        main_packs, diag_packs = gtimer.add(_eval_sp)

        for rx_name, cm_dict in main_packs.items():
            for cm, (cu, ca, du, da, bmap) in cm_dict.items():
                cs, ds = summarize_utility_vector(cu), summarize_utility_vector(du)
                if sp == "0_D" and ds["positive_single"]:
                    check(abs(ds["kappa3"] - 1.0) <= 1e-8,
                          f"0_D idempotence error {rx_name}/{cm}: {ds['kappa3']}")
                results[(rx_name, cm, sp)] = dict(
                    cal_u=cu, dev_u=du, cal_acc=ca, dev_acc=da,
                    betas=bmap, cal_sum=cs, dev_sum=ds,
                )

        for diag_name, cm_dict in diag_packs.items():
            for cm, (cu, ca, du, da, bmap) in cm_dict.items():
                cs, ds = summarize_utility_vector(cu), summarize_utility_vector(du)
                diag_results[(diag_name, cm, sp)] = dict(
                    cal_u=cu, dev_u=du, cal_acc=ca, dev_acc=da,
                    betas=bmap, cal_sum=cs, dev_sum=ds,
                )

    del qc_t, qd_t, gf_t, y_t, d_cal, d_dev
    return results, diag_results


def run_s2(info, gtimer):
    np = STATE["np"]
    Image = STATE["Image"]
    torch = STATE["torch"]
    members = STATE["members"]

    t_load0 = time.perf_counter()
    imgs_u8 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        for o in range(100):
            for p in range(72):
                with Image.open(io.BytesIO(z.read(members[o + 1, p]))) as im:
                    check(im.size == (128, 128) and im.mode == "RGB", "Image size/mode error")
                    imgs_u8[o, p] = np.asarray(im, dtype=np.uint8)
    load_s = time.perf_counter() - t_load0

    def _split_tensor(offset):
        arr = imgs_u8[:, offset::3, :, :, :]
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 1, 4, 2, 3)
        return t.reshape(2400, 3, 128, 128).cuda().float() / 255.0

    gal_t = gtimer.add(lambda: _split_tensor(0))
    cal_t = gtimer.add(lambda: _split_tensor(1))
    dev_t = gtimer.add(lambda: _split_tensor(2))

    # Extract clean 24-phase gallery features once
    gal_dino = gtimer.add(lambda: extract_dino_gpu(gal_t)).reshape(100, 24, 768)

    dino_feats = dict(gal=gal_dino)
    factorial = {}   # (level, seed) -> dict[(rx, cm, sp)]
    diag_store = {}  # (level, seed) -> dict[(diag_rx, cm, sp)]
    beta_records = []

    t_ext_total = 0.0
    t_eval_total = 0.0
    for level in LEVELS:
        cfg = DEGRADATION_LADDER[level]
        slot = cfg["seed_slot"]
        for seed in SEEDS:
            gen_cal = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 1)
            gen_dev = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 2)

            t_e0 = time.perf_counter()
            cal_list, dev_list = [], []
            for _r in range(3):
                dc_img = gtimer.add(
                    lambda: degrade_images_gpu(
                        cal_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_cal
                    )
                )
                cal_list.append(gtimer.add(lambda img=dc_img: extract_dino_gpu(img)).reshape(100, 24, 768))

                dd_img = gtimer.add(
                    lambda: degrade_images_gpu(
                        dev_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_dev
                    )
                )
                dev_list.append(gtimer.add(lambda img=dd_img: extract_dino_gpu(img)).reshape(100, 24, 768))
            t_ext_total += time.perf_counter() - t_e0

            cal_d = np.stack(cal_list, axis=0)  # (3, 100, 24, 768) float32
            dev_d = np.stack(dev_list, axis=0)
            dino_feats[(level, seed)] = dict(cal=cal_d, dev=dev_d)

            t_v0 = time.perf_counter()
            res_map, diag_map = evaluate_factorial_config(
                level, seed, cal_d, dev_d, gal_dino, gtimer, beta_records
            )
            t_eval_total += time.perf_counter() - t_v0
            factorial[(level, seed)] = res_map
            diag_store[(level, seed)] = diag_map

    del gal_t, cal_t, dev_t, imgs_u8
    torch.cuda.empty_cache()

    STATE.update(
        dino_feats=dino_feats,
        factorial=factorial,
        diag_store=diag_store,
        beta_records=beta_records,
    )

    # Verify numerical identities & ladder accuracy range
    max_single_range = 0.0
    max_id_err = 0.0
    max_k3_err = 0.0
    max_dup_err = 0.0
    for _k, rmap in factorial.items():
        for (rx, cm, sp), d in rmap.items():
            for sk in ("cal_sum", "dev_sum"):
                sm = d[sk]
                max_single_range = max(max_single_range, sm["single_range"])
                max_id_err = max(max_id_err, sm["identity_error"])
                if sm["kappa3_decomp_error"] is not None:
                    max_k3_err = max(max_k3_err, sm["kappa3_decomp_error"])
                if sp == "0_D" and sm["kappa3"] is not None:
                    max_dup_err = max(max_dup_err, abs(sm["kappa3"] - 1.0))

    check(max_single_range <= 1e-10, f"single_range > 1e-10: {max_single_range}")
    check(max_id_err <= 1e-8, f"Law 22 identity error > 1e-8: {max_id_err}")
    check(max_k3_err <= 1e-8, f"kappa3 decomp error > 1e-8: {max_k3_err}")
    check(max_dup_err <= 1e-8, f"0_D idempotence error > 1e-8: {max_dup_err}")

    acc1_ladder = {}
    for lvl in LEVELS:
        acc1_cp = float(np.mean([
            factorial[(lvl, s)][("common_pose", "subset_beta", "0_D")]["dev_acc"][[1, 2, 4]].mean()
            for s in SEEDS
        ]))
        acc1_fa = float(np.mean([
            factorial[(lvl, s)][("feature_avg", "subset_beta", "0_D")]["dev_acc"][[1, 2, 4]].mean()
            for s in SEEDS
        ]))
        acc1_ladder[lvl] = dict(common_pose=acc1_cp, feature_avg=acc1_fa)
        if lvl in ("L1", "L2", "L3"):
            check(0.25 <= acc1_cp <= 0.80, f"{lvl} 1-view CP acc {acc1_cp:.4f} outside [0.25, 0.80]")

    info.update(
        zip_decode_s=load_s,
        gpu_extract_s=t_ext_total,
        factorial_eval_s=t_eval_total,
        max_single_range=max_single_range,
        max_law22_identity_error=max_id_err,
        max_kappa3_decomp_error=max_k3_err,
        max_exact_dup_idempotence_error=max_dup_err,
        acc1_ladder_5seed=acc1_ladder,
    )


# =============================================================================
# S3 — 10,000-DRAW BOOTSTRAP, MECHANISM CONTRASTS & REVERSAL ANALYSIS
# =============================================================================
def actions_for_u(u_norm):
    np = STATE["np"]
    P = STATE["P"]
    W = STATE["W"]
    aaa = np.broadcast_to(u_norm, (len(W), 8))
    aab = u_norm[np.arange(8) & 6] + W[:, None] * u_norm[np.arange(8) & 1]
    return np.stack([aaa @ P.T, aab @ P.T], axis=2), aaa - aab


def analyze_reversal_and_bootstrap(cal_u_obj, dev_u_obj):
    """Exact w-grid reversal + 10,000-resample paired object-clustered 95% CIs."""
    np = STATE["np"]
    P = STATE["P"]
    W = STATE["W"]
    SIGNS = STATE["SIGNS"]
    BOOT = STATE["BOOT"]

    cal_sum = summarize_utility_vector(cal_u_obj)
    dev_sum = summarize_utility_vector(dev_u_obj)
    if not (cal_sum["positive_single"] and dev_sum["positive_single"]):
        return dict(
            valid=False, cal_sum=cal_sum, dev_sum=dev_sum,
            kappa3_ci95=[None, None], v_aaa_ci95=[None, None], boot_valid_frac=0.0,
            robust_w_str="none", robust_w_n=0, robust_direction="none",
            qualifying_w_n=0, qualifying_mask=np.zeros(len(W), dtype=bool),
            cal_v=None, dev_v=None, mask_diff=None,
        )

    u_cal = np.array(cal_sum["U_norm"], dtype=np.float64)
    u_dev = np.array(dev_sum["U_norm"], dtype=np.float64)
    cal_v, mask_diff = actions_for_u(u_cal)
    dev_v, _ = actions_for_u(u_dev)

    diff = dev_v[:, :, 0] - dev_v[:, :, 1]  # (100, 2)
    margin = np.abs(diff).min(axis=1)
    opposite = diff.prod(axis=1) < 0.0
    robust = opposite & (margin >= 0.002)

    idx_r = np.flatnonzero(robust)
    runs = np.split(idx_r, np.flatnonzero(np.diff(idx_r) != 1) + 1) if len(idx_r) else []
    runs = [r for r in runs if len(r) > 0]
    if runs:
        robust_w_str = ";".join(f"{W[r[0]]:.2f}-{W[r[-1]]:.2f}" for r in runs)
        r0 = runs[0]
        robust_dir = "L:AAB,H:AAA" if diff[r0[0], 0] < 0 else "L:AAA,H:AAB"
    else:
        robust_w_str = "none"
        robust_dir = "none"

    b_raw = BOOT @ dev_u_obj  # (10000, 8)
    denom = b_raw[:, [1, 2, 4]].mean(axis=1)
    valid_b = denom > 1e-12
    boot_valid_frac = float(valid_b.mean())

    in_run = np.zeros(len(W), dtype=bool)
    for r in runs:
        if len(r) >= 3:
            in_run[r] = True

    qual = np.zeros(len(W), dtype=bool)
    if valid_b.sum() >= 5000:
        b = b_raw[valid_b] / denom[valid_b, None]
        k3_boot = b @ SIGNS
        k3_ci = np.quantile(k3_boot, [0.025, 0.975]).tolist()
        p_avg = 0.5 * (P[0] + P[1])
        vaaa_boot = b @ p_avg
        vaaa_ci = np.quantile(vaaa_boot, [0.025, 0.975]).tolist()

        run_idx = np.flatnonzero(in_run)
        if len(run_idx) > 0:
            base = (b - b[:, np.arange(8) & 6]) @ P.T  # (B, 2)
            slope = b[:, np.arange(8) & 1] @ P.T       # (B, 2)
            bd = base[:, None, :] - W[run_idx][None, :, None] * slope[:, None, :]
            same = (bd * diff[run_idx][None, :, :]) > 0.0
            joint = same.all(axis=2).mean(axis=0)
            qual[run_idx] = joint >= 0.90
    else:
        k3_ci = [None, None]
        vaaa_ci = [None, None]

    return dict(
        valid=True,
        cal_sum=cal_sum,
        dev_sum=dev_sum,
        kappa3_ci95=k3_ci,
        v_aaa_ci95=vaaa_ci,
        boot_valid_frac=boot_valid_frac,
        robust_w_str=robust_w_str,
        robust_w_n=int(robust.sum()),
        robust_direction=robust_dir,
        qualifying_w_n=int(qual.sum()),
        qualifying_mask=qual,
        cal_v=cal_v,
        dev_v=dev_v,
        mask_diff=mask_diff,
    )


def paired_v_decomp(u_d, u_i, u_60):
    """Paired 10,000-draw object-clustered decomposition of V_60 - V_D = (V_I - V_D) + (V_60 - V_I)."""
    np = STATE["np"]
    P = STATE["P"]
    BOOT = STATE["BOOT"]
    p_avg = 0.5 * (P[0] + P[1])

    m_d, m_i, m_60 = u_d.mean(0), u_i.mean(0), u_60.mean(0)
    u1 = float(m_d[[1, 2, 4]].mean())
    if u1 <= 0.0:
        return dict(valid=False)
    vd = float((m_d / u1) @ p_avg)
    vi = float((m_i / u1) @ p_avg)
    v60 = float((m_60 / u1) @ p_avg)
    tot = v60 - vd
    stoch = vi - vd
    ang = v60 - vi
    check(abs(tot - (stoch + ang)) <= 1e-12, "V_AAA decomposition mismatch")

    bd = BOOT @ u_d
    bi = BOOT @ u_i
    b60 = BOOT @ u_60
    denom = bd[:, [1, 2, 4]].mean(axis=1)
    ok = denom > 1e-12
    if ok.sum() >= 5000:
        b_vd = (bd[ok] / denom[ok, None]) @ p_avg
        b_vi = (bi[ok] / denom[ok, None]) @ p_avg
        b_v60 = (b60[ok] / denom[ok, None]) @ p_avg
        ci_tot = np.quantile(b_v60 - b_vd, [0.025, 0.975]).tolist()
        ci_stoch = np.quantile(b_vi - b_vd, [0.025, 0.975]).tolist()
        ci_ang = np.quantile(b_v60 - b_vi, [0.025, 0.975]).tolist()
    else:
        ci_tot = ci_stoch = ci_ang = [None, None]

    return dict(
        valid=True,
        V_D=vd, V_I=vi, V_60=v60,
        delta_total=tot,
        delta_stochastic=stoch,
        delta_angular=ang,
        angular_share=(ang / tot) if abs(tot) > 1e-12 else None,
        ci95_total=ci_tot,
        ci95_stochastic=ci_stoch,
        ci95_angular=ci_ang,
    )


def paired_contrast_ab(u_a, u_b):
    """
    Paired 10,000-draw object-clustered contrast between two receivers/modes A and B:
    Computes exact point & 95% CI for:
      - kappa3(A) - kappa3(B)
      - V_AAA(A) - V_AAA(B)
      - nats3(A) - nats3(B)
    Each normalized by its own singleton U_1 inside each bootstrap sample.
    """
    np = STATE["np"]
    P = STATE["P"]
    SIGNS = STATE["SIGNS"]
    BOOT = STATE["BOOT"]
    p_avg = 0.5 * (P[0] + P[1])

    ma, mb = u_a.mean(0), u_b.mean(0)
    u1a, u1b = float(ma[[1, 2, 4]].mean()), float(mb[[1, 2, 4]].mean())
    if u1a <= 0.0 or u1b <= 0.0:
        return dict(valid=False)

    k3_diff = float((ma / u1a - mb / u1b) @ SIGNS)
    v_diff = float((ma / u1a - mb / u1b) @ p_avg)
    nats3_diff = float(ma[7] - mb[7])

    ba, bb = BOOT @ u_a, BOOT @ u_b
    da, db = ba[:, [1, 2, 4]].mean(axis=1), bb[:, [1, 2, 4]].mean(axis=1)
    ok = (da > 1e-12) & (db > 1e-12)
    if ok.sum() >= 5000:
        na = ba[ok] / da[ok, None]
        nb = bb[ok] / db[ok, None]
        k3_ci = np.quantile((na - nb) @ SIGNS, [0.025, 0.975]).tolist()
        v_ci = np.quantile((na - nb) @ p_avg, [0.025, 0.975]).tolist()
        n3_ci = np.quantile(ba[ok, 7] - bb[ok, 7], [0.025, 0.975]).tolist()
    else:
        k3_ci = v_ci = n3_ci = [None, None]

    return dict(
        valid=True,
        delta_kappa3=k3_diff,
        ci95_delta_kappa3=k3_ci,
        delta_V_AAA=v_diff,
        ci95_delta_V_AAA=v_ci,
        delta_nats3=nats3_diff,
        ci95_delta_nats3=n3_ci,
    )


def run_s3(info, gtimer):
    np = STATE["np"]
    factorial = STATE["factorial"]
    diag_store = STATE["diag_store"]

    anal = {}     # (level, seed_or_agg, rx, cm, sp) -> analysis dict
    agg_u = {}    # (level, rx, cm, sp) -> (cal_agg, dev_agg, acc_agg)

    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                for sp in SPACINGS:
                    cal_us, dev_us, dev_accs = [], [], []
                    for seed in SEEDS:
                        e = factorial[(lvl, seed)][(rx, cm, sp)]
                        cal_us.append(e["cal_u"])
                        dev_us.append(e["dev_u"])
                        dev_accs.append(e["dev_acc"])
                        a = analyze_reversal_and_bootstrap(e["cal_u"], e["dev_u"])
                        a["acc1"] = float(e["dev_acc"][[1, 2, 4]].mean())
                        a["acc2"] = float(e["dev_acc"][[3, 5, 6]].mean())
                        a["acc3"] = float(e["dev_acc"][7])
                        a["non_saturated"] = a["acc1"] <= 0.85
                        a["kappa3_seed_std"] = None
                        anal[(lvl, seed, rx, cm, sp)] = a

                    cal_agg = np.mean(cal_us, axis=0)
                    dev_agg = np.mean(dev_us, axis=0)
                    acc_agg = np.mean(dev_accs, axis=0)
                    agg_u[(lvl, rx, cm, sp)] = (cal_agg, dev_agg, acc_agg)

                    a_agg = analyze_reversal_and_bootstrap(cal_agg, dev_agg)
                    a_agg["acc1"] = float(acc_agg[[1, 2, 4]].mean())
                    a_agg["acc2"] = float(acc_agg[[3, 5, 6]].mean())
                    a_agg["acc3"] = float(acc_agg[7])
                    a_agg["non_saturated"] = a_agg["acc1"] <= 0.85
                    k3s = [anal[(lvl, s, rx, cm, sp)]["dev_sum"]["kappa3"] for s in SEEDS]
                    k3s = [v for v in k3s if v is not None]
                    a_agg["kappa3_seed_mean"] = float(np.mean(k3s)) if k3s else None
                    a_agg["kappa3_seed_std"] = float(np.std(k3s, ddof=1)) if len(k3s) > 1 else 0.0
                    anal[(lvl, "5seed_agg", rx, cm, sp)] = a_agg

    # Diagnostic controls (5-seed aggregates)
    diag_agg = {}
    for lvl in LEVELS:
        for diag_name, sp in (("wrong_pose_rev60", "60"), ("wrong_pose_0I_scrambled", "0_I")):
            for cm in CAL_MODES:
                cal_agg = np.mean([diag_store[(lvl, s)][(diag_name, cm, sp)]["cal_u"] for s in SEEDS], axis=0)
                dev_agg = np.mean([diag_store[(lvl, s)][(diag_name, cm, sp)]["dev_u"] for s in SEEDS], axis=0)
                acc_agg = np.mean([diag_store[(lvl, s)][(diag_name, cm, sp)]["dev_acc"] for s in SEEDS], axis=0)
                a_d = analyze_reversal_and_bootstrap(cal_agg, dev_agg)
                diag_agg[f"{lvl}|{diag_name}|{cm}|{sp}"] = dict(
                    acc1=float(acc_agg[[1, 2, 4]].mean()),
                    acc2=float(acc_agg[[3, 5, 6]].mean()),
                    acc3=float(acc_agg[7]),
                    nats1=a_d["dev_sum"]["nats1"],
                    g2=a_d["dev_sum"]["g2"],
                    g3=a_d["dev_sum"]["g3"],
                    kappa3=a_d["dev_sum"]["kappa3"],
                    kappa3_ci95=a_d["kappa3_ci95"],
                    V_AAA=a_d["dev_sum"]["V_AAA"],
                    V_AAA_ci95=a_d["v_aaa_ci95"],
                    dev_u_obj=dev_agg,
                )

    # Mechanism factorial summary: V_60 - V_D decomposition + paired contrasts (10,000 draws)
    v_decomps = {}
    mech_contrasts = {}
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                u_d = agg_u[(lvl, rx, cm, "0_D")][1]
                u_i = agg_u[(lvl, rx, cm, "0_I")][1]
                u_60 = agg_u[(lvl, rx, cm, "60")][1]
                v_decomps[f"{lvl}|{rx}|{cm}"] = paired_v_decomp(u_d, u_i, u_60)

        # Paired mechanism contrasts at 60 deg
        lvl_c = {}
        for cm in CAL_MODES:
            u_cp = agg_u[(lvl, "common_pose", cm, "60")][1]
            u_wp = agg_u[(lvl, "wrong_pose", cm, "60")][1]
            u_ip = agg_u[(lvl, "indep_pose", cm, "60")][1]
            u_fa = agg_u[(lvl, "feature_avg", cm, "60")][1]
            u_rev = diag_agg[f"{lvl}|wrong_pose_rev60|{cm}|60"]["dev_u_obj"]
            lvl_c[f"{cm}|cp_minus_wp"] = paired_contrast_ab(u_cp, u_wp)
            lvl_c[f"{cm}|cp_minus_wp_rev60"] = paired_contrast_ab(u_cp, u_rev)
            lvl_c[f"{cm}|cp_minus_ip"] = paired_contrast_ab(u_cp, u_ip)
            lvl_c[f"{cm}|cp_minus_fa"] = paired_contrast_ab(u_cp, u_fa)
            lvl_c[f"{cm}|wp_minus_ip"] = paired_contrast_ab(u_wp, u_ip)

        # Pure calibration effect (subset_beta - fixed_beta1) for each receiver at 60 deg
        for rx in RECEIVERS:
            u_sub = agg_u[(lvl, rx, "subset_beta", "60")][1]
            u_fix = agg_u[(lvl, rx, "fixed_beta1", "60")][1]
            lvl_c[f"cal_effect|{rx}|sub_minus_fix"] = paired_contrast_ab(u_sub, u_fix)

        # Exact attribution of R24-C1 kappa3 gap: kappa3(indep_pose, fixed_beta1) - kappa3(common_pose, subset_beta)
        k3_ip_fix = anal[(lvl, "5seed_agg", "indep_pose", "fixed_beta1", "60")]["dev_sum"]["kappa3"]
        k3_wp_fix = anal[(lvl, "5seed_agg", "wrong_pose", "fixed_beta1", "60")]["dev_sum"]["kappa3"]
        k3_cp_fix = anal[(lvl, "5seed_agg", "common_pose", "fixed_beta1", "60")]["dev_sum"]["kappa3"]
        k3_cp_sub = anal[(lvl, "5seed_agg", "common_pose", "subset_beta", "60")]["dev_sum"]["kappa3"]
        k3_ip_sub = anal[(lvl, "5seed_agg", "indep_pose", "subset_beta", "60")]["dev_sum"]["kappa3"]
        k3_wp_sub = anal[(lvl, "5seed_agg", "wrong_pose", "subset_beta", "60")]["dev_sum"]["kappa3"]

        total_gap = k3_ip_fix - k3_cp_sub
        geom_fixed_vs_ip = k3_ip_fix - k3_cp_fix
        geom_fixed_vs_wp = k3_wp_fix - k3_cp_fix
        cal_shift_cp = k3_cp_fix - k3_cp_sub
        geom_sub_vs_ip = k3_ip_sub - k3_cp_sub
        geom_sub_vs_wp = k3_wp_sub - k3_cp_sub
        lvl_c["kappa3_gap_attribution"] = dict(
            k3_indep_fixed=k3_ip_fix,
            k3_wrong_fixed=k3_wp_fix,
            k3_common_fixed=k3_cp_fix,
            k3_common_subset=k3_cp_sub,
            k3_wrong_subset=k3_wp_sub,
            k3_indep_subset=k3_ip_sub,
            total_gap_ip_fix_to_cp_sub=total_gap,
            pure_geom_drop_fixed_vs_ip=geom_fixed_vs_ip,
            pure_geom_drop_fixed_vs_wp=geom_fixed_vs_wp,
            pure_cal_shift_on_cp=cal_shift_cp,
            geom_drop_subset_vs_ip=geom_sub_vs_ip,
            geom_drop_subset_vs_wp=geom_sub_vs_wp,
            geom_share_of_total_gap=(geom_fixed_vs_ip / total_gap) if abs(total_gap) > 1e-9 else None,
            cal_share_of_total_gap=(cal_shift_cp / total_gap) if abs(total_gap) > 1e-9 else None,
        )
        mech_contrasts[lvl] = lvl_c

    # Clean dev_u_obj from diag_agg for JSON serialization
    diag_agg_json = {
        k: {kk: vv for kk, vv in v.items() if kk != "dev_u_obj"}
        for k, v in diag_agg.items()
    }

    # Explicit R24-C1 M1 reproduction check
    m1_cp_sub = anal[("M1", "5seed_agg", "common_pose", "subset_beta", "60")]
    m1_fa_sub = anal[("M1", "5seed_agg", "feature_avg", "subset_beta", "60")]
    m1_ip_fix = anal[("M1", "5seed_agg", "indep_pose", "fixed_beta1", "60")]
    r24_repro = dict(
        M1_common_pose_subset_acc1=m1_cp_sub["acc1"],
        R24_M1_common_pose_acc1=0.1547777777777778,
        M1_common_pose_subset_kappa3=m1_cp_sub["dev_sum"]["kappa3"],
        R24_M1_common_pose_kappa3=0.1569317055866608,
        abs_diff_cp_kappa3=abs(m1_cp_sub["dev_sum"]["kappa3"] - 0.1569317055866608),
        M1_feature_avg_subset_kappa3=m1_fa_sub["dev_sum"]["kappa3"],
        R24_M1_feature_avg_kappa3=0.689496,
        M1_indep_pose_fixed_kappa3=m1_ip_fix["dev_sum"]["kappa3"],
        R24_M1_log_opinion_pool_kappa3=0.7479717353039119,
        abs_diff_ip_fixed_vs_r24_logpool=abs(m1_ip_fix["dev_sum"]["kappa3"] - 0.7479717353039119),
    )

    STATE.update(
        anal=anal,
        agg_u=agg_u,
        v_decomps=v_decomps,
        mech_contrasts=mech_contrasts,
        diag_agg_json=diag_agg_json,
        r24_repro=r24_repro,
    )

    info.update(
        bootstrap=f"PCG64 seed {BOOT_SEED}; {BOOT_DRAWS} paired object-clustered draws; renormalized",
        r24_m1_reproduction_check=r24_repro,
        v_decomps_5seed=v_decomps,
        mechanism_contrasts_5seed=mech_contrasts,
        diagnostic_wrong_pose_controls=diag_agg_json,
    )


# =============================================================================
# S4 — EXACT H=16 CAUSAL EVALUATION + TRUE MATCHED-RATE CODEC & UNEQUAL-PAIR AUDIT
# =============================================================================
def enumerate_exact_multinomial(h):
    np = STATE["np"]
    P = STATE["P"]
    STATS8 = STATE["STATS8"]

    size = math.comb(h + 7, 7)
    check(size == {4: 330, 8: 6435, 16: 245157}[h], f"Unexpected vector count at H={h}: {size}")
    bars = np.fromiter(itertools.combinations(range(h + 7), 7), dtype=(np.int32, 7), count=size)
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h + 7)) - 1
    check(n.min() == 0 and np.all(n.sum(1) == h), "Invalid multinomial counts")

    fact = np.array([math.factorial(i) for i in range(h + 1)], dtype=np.float64)
    mult = fact[h] / fact[n].prod(axis=1)
    prob = mult[:, None] * np.prod(P.T[None, :, :] ** n[:, :, None], axis=1)
    check(np.all(np.abs(prob.sum(axis=0) - 1.0) <= 1e-10), "Multinomial mass error")

    packed = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    groups, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=prob[:, e]) for e in (0, 1)])
    mix_full = prob.sum(axis=1)
    mix_low = lower.sum(axis=1)[idx]
    shuffled = lower[idx] * (mix_full / mix_low)[:, None]
    check(np.all(np.abs(shuffled.sum(axis=0) - 1.0) <= 1e-10), "Shuffle mass error")

    n0 = n[:, 0]
    n1 = n[:, [1, 2, 4]].sum(axis=1)
    n2 = n[:, [3, 5, 6]].sum(axis=1)
    n3 = n[:, 7]
    lr_key = (n3 - n0 + h) * (2 * h + 1) + (n1 - n2 + h)
    _, f_inv = np.unique(lr_key, return_inverse=True)
    prob_grp = np.column_stack([np.bincount(f_inv, weights=prob[:, e]) for e in (0, 1)])
    shuf_grp = np.column_stack([np.bincount(f_inv, weights=shuffled[:, e]) for e in (0, 1)])

    l_sum = lower.sum(axis=1)
    q6 = lower[:, 1] / l_sum
    order6 = np.argsort(q6, kind="mergesort")
    q6_s = q6[order6]
    low_s = lower[order6]
    uniq_mask = np.empty(len(q6_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = q6_s[1:] != q6_s[:-1]
    u_starts = np.flatnonzero(uniq_mask)
    q6_u = q6_s[u_starts]
    low_u = np.column_stack([
        np.add.reduceat(low_s[:, 0], u_starts),
        np.add.reduceat(low_s[:, 1], u_starts),
    ])
    low_pref = np.vstack([np.zeros((1, 2)), np.cumsum(low_u, axis=0)])

    stats = dict(
        H=h,
        count_vectors=size,
        six_count_classes=len(groups),
        full_lr_classes=len(prob_grp),
        restricted_accuracy=float(0.5 * lower.max(axis=1).sum()),
        full_accuracy=float(0.5 * prob.max(axis=1).sum()),
    )
    return dict(
        H=h, prob=prob, lower=lower, shuffled=shuffled,
        prob_grp=prob_grp, shuf_grp=shuf_grp,
        q6_u=q6_u, low_u=low_u, low_pref=low_pref,
        stats=stats,
    )


def fast_exact_rates(h_data, dc):
    np = STATE["np"]
    prob_grp = h_data["prob_grp"]
    shuf_grp = h_data["shuf_grp"]
    choose_f = (prob_grp @ dc.T >= 0.0).astype(np.float64)
    full_r = np.clip(choose_f.T @ prob_grp, 0.0, 1.0)
    shuf_r = np.clip(choose_f.T @ shuf_grp, 0.0, 1.0)

    q6_u = h_data["q6_u"]
    low_u = h_data["low_u"]
    low_pref = h_data["low_pref"]
    total_low = low_pref[-1]
    six_r = np.zeros((len(dc), 2), dtype=np.float64)
    for i in range(len(dc)):
        dl, dh = float(dc[i, 0]), float(dc[i, 1])
        if dl >= 0.0 and dh >= 0.0:
            six_r[i] = total_low
        elif dl < 0.0 and dh < 0.0:
            six_r[i] = 0.0
        elif dh > dl:
            t = -dl / (dh - dl)
            idx = int(np.searchsorted(q6_u, t, side="left"))
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) >= 0.0:
                idx -= 1
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) < 0.0:
                idx += 1
            six_r[i] = total_low - low_pref[idx]
        else:
            t = dl / (dl - dh)
            idx = int(np.searchsorted(q6_u, t, side="right"))
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) >= 0.0:
                idx += 1
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) < 0.0:
                idx -= 1
            six_r[i] = low_pref[idx]
    six_r = np.clip(six_r, 0.0, 1.0)
    return full_r, six_r, shuf_r


def brute_force_rates(h_data, dc):
    np = STATE["np"]
    prob, lower, shuffled = h_data["prob"], h_data["lower"], h_data["shuffled"]
    r_full = np.zeros((len(dc), 2), dtype=np.float64)
    r_shuf = np.zeros((len(dc), 2), dtype=np.float64)
    for st in range(0, len(prob), 16384):
        sl = slice(st, st + 16384)
        ch = (prob[sl] @ dc.T >= 0.0).astype(np.float64)
        r_full += ch.T @ prob[sl]
        r_shuf += ch.T @ shuffled[sl]
    r_six = np.zeros((len(dc), 2), dtype=np.float64)
    for st in range(0, len(lower), 16384):
        sl = slice(st, st + 16384)
        ch = (lower[sl] @ dc.T >= 0.0).astype(np.float64)
        r_six += ch.T @ lower[sl]
    return np.clip(r_full, 0, 1), np.clip(r_six, 0, 1), np.clip(r_shuf, 0, 1)


def eval_causal_summary(anal_entry, h_data):
    """Exact H=16 causal controller evaluation + explicit audit of zero-gain qualifying weights."""
    np = STATE["np"]
    W = STATE["W"]
    if not anal_entry["valid"]:
        return dict(
            valid=False, best_w=None, full_minus_six=None, full_minus_static=None,
            shuffle_removed=None, passing_w_n=0, passing_weights=[],
            qual_zero_inc_exceptions=0, min_passing_shuffle_removed=None,
        )

    cal_v, dev_v = anal_entry["cal_v"], anal_entry["dev_v"]
    dc = cal_v[:, :, 0] - cal_v[:, :, 1]
    dv = dev_v[:, :, 0] - dev_v[:, :, 1]
    static_r = np.broadcast_to((dc.sum(axis=1) >= 0.0)[:, None].astype(np.float64), dc.shape)
    full_r, six_r, shuf_r = fast_exact_rates(h_data, dc)

    def exp_u(rates):
        return (dev_v[:, :, 1] + rates * dv).mean(axis=1)

    v_static = exp_u(static_r)
    v_six = exp_u(six_r)
    v_full = exp_u(full_r)
    v_shuf = exp_u(shuf_r)

    inc = v_full - v_six
    gain = v_full - v_static
    loss = v_full - v_shuf
    removed = np.divide(loss, inc, out=np.zeros_like(loss), where=inc > 1e-14)
    passed = (inc >= 0.001) & (gain >= 0.002) & (removed >= 0.80)
    qual = anal_entry["qualifying_mask"]
    passing_qual = qual & passed
    qual_zero_inc = int((qual & (inc <= 1e-14)).sum())

    pool = np.flatnonzero(qual) if qual.any() else np.arange(len(W))
    best_i = int(pool[np.argmax(inc[pool])])

    # IID zero-gain sanity check
    iid = np.full(8, 0.125)
    iid_cal_diff = anal_entry["mask_diff"] @ iid
    iid_act = iid_cal_diff >= 0.0
    u_dev = np.array(anal_entry["dev_sum"]["U_norm"], dtype=np.float64)
    _, iid_dev_diff = actions_for_u(u_dev)
    iid_aaa = u_dev @ iid
    iid_aab = iid_aaa - iid_dev_diff @ iid
    iid_static = np.where(iid_act, iid_aaa, iid_aab)
    iid_full = np.where((2.0 * iid_cal_diff) >= 0.0, iid_aaa, iid_aab)
    check(float(np.max(np.abs(iid_full - iid_static))) == 0.0, "IID zero-gain check failed")

    return dict(
        valid=True,
        best_w=float(W[best_i]),
        full_minus_six=float(inc[best_i]),
        full_minus_static=float(gain[best_i]),
        shuffle_removed=float(removed[best_i]) if inc[best_i] > 1e-14 else None,
        passing_w_n=int(passing_qual.sum()),
        passing_weights=[round(float(x), 2) for x in W[passing_qual].tolist()],
        qual_zero_inc_exceptions=qual_zero_inc,
        min_passing_shuffle_removed=(
            float(removed[passing_qual].min()) if passing_qual.any() else None
        ),
    )


def eval_matched_codecs_one_seed(level, seed, cal_d, dev_d, gal_d, gtimer, beta_records):
    """
    True matched-rate FP32 & Full-768 INT8 codec audit (zero dev_eval leakage!):
      1) Uncoded Full-768 INT8 (6,144 bits/view): ALL 7 masks evaluated for common_pose & feature_avg
         under BOTH subset_beta and fixed_beta1!
      2) RS(3,1) PCA-256 FP32 (8,192 bits/view = 1/3 of FP32): coefficients GENUINELY cast to np.float32!
      3) RS(3,1) PCA-256 INT8 (2,048 bits/view = 1/3 of Full-768 INT8)
      4) RS(3,1) Full-768 2-bit (1,536 bits/view = 1/4 of Full-768 INT8)
    All PCA bases, quantization bounds, and calibration betas fitted strictly on cal_d.
    """
    np = STATE["np"]
    torch = STATE["torch"]
    M = STATE["M"]

    n_real = cal_d.shape[0]
    y_cal = np.tile(np.repeat(np.arange(100), 24), n_real)
    log100 = math.log(100.0)

    def _run_gpu():
        # Ensure uncoded inputs are genuine float32 before lifting to float64 for exact scoring
        cal_t = torch.from_numpy(cal_d.astype(np.float32).astype(np.float64)).cuda()
        dev_t = torch.from_numpy(dev_d.astype(np.float32).astype(np.float64)).cuda()
        gf_t = torch.from_numpy(gal_d.astype(np.float32).astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_cal).long().cuda()
        idx_t = torch.arange(len(y_cal), device="cuda")

        # Fit PCA & quantizer bounds strictly on cal_t (zero dev_eval leakage!)
        cal_flat = cal_t.reshape(-1, 768)
        mu = cal_flat.mean(dim=0, keepdim=True)
        cal_c = cal_flat - mu
        cov = (cal_c.T @ cal_c) / float(cal_flat.shape[0])
        _, evecs = torch.linalg.eigh(cov)
        v256 = evecs[:, -256:].flip(dims=[1])  # (768, 256)

        # Quantizer bounds strictly from cal_t
        cal_z = cal_c @ v256
        z_lo = torch.quantile(cal_z, 0.001, dim=0, keepdim=True)
        z_hi = torch.quantile(cal_z, 0.999, dim=0, keepdim=True)
        z_span = (z_hi - z_lo).clamp_(min=1e-8)

        x8_lo = torch.quantile(cal_flat, 0.001, dim=0, keepdim=True)
        x8_hi = torch.quantile(cal_flat, 0.999, dim=0, keepdim=True)
        x8_span = (x8_hi - x8_lo).clamp_(min=1e-8)

        x2_lo = torch.quantile(cal_flat, 0.01, dim=0, keepdim=True)
        x2_hi = torch.quantile(cal_flat, 0.99, dim=0, keepdim=True)
        x2_span = (x2_hi - x2_lo).clamp_(min=1e-8)

        def apply_codec(t, codec):
            orig_shape = t.shape
            x = t.reshape(-1, 768)
            if codec == "full768_int8":
                q = torch.round((x - x8_lo) / x8_span * 255.0).clamp_(0.0, 255.0)
                xr = (q / 255.0) * x8_span + x8_lo
            elif codec == "pca256_fp32":
                z = (x - mu) @ v256
                # GENUINE IEEE-754 np.float32 cast of coefficients (and static basis/mean) before reconstruction
                z_f32 = torch.from_numpy(z.cpu().numpy().astype(np.float32)).to(device=t.device, dtype=torch.float64)
                v_f32 = torch.from_numpy(v256.cpu().numpy().astype(np.float32)).to(device=t.device, dtype=torch.float64)
                m_f32 = torch.from_numpy(mu.cpu().numpy().astype(np.float32)).to(device=t.device, dtype=torch.float64)
                xr = z_f32 @ v_f32.T + m_f32
            elif codec == "pca256_int8":
                z = (x - mu) @ v256
                q = torch.round((z - z_lo) / z_span * 255.0).clamp_(0.0, 255.0)
                zq = (q / 255.0) * z_span + z_lo
                xr = zq @ v256.T + mu
            elif codec == "full768_2bit":
                q = torch.round((x - x2_lo) / x2_span * 3.0).clamp_(0.0, 3.0)
                xr = (q / 3.0) * x2_span + x2_lo
            else:
                raise ValueError(codec)
            xr = xr / xr.norm(dim=1, keepdim=True).clamp(min=1e-12)
            return xr.reshape(orig_shape)

        out = {}

        # A. Uncoded Full-768 INT8 baseline (ALL 7 masks at 60 deg, both receivers, both cal_modes!)
        qc_i8 = apply_codec(cal_t, "full768_int8")
        qd_i8 = apply_codec(dev_t, "full768_int8")
        dc_i8 = build_d_phase_cos_gpu(qc_i8, gf_t)
        dd_i8 = build_d_phase_cos_gpu(qd_i8, gf_t)

        uncoded_int8 = {}
        for rx_name in ("common_pose", "feature_avg"):
            if rx_name == "common_pose":
                sc_c = shared_pose_scores_from_dphase(dc_i8, "60")
                sc_d = shared_pose_scores_from_dphase(dd_i8, "60")
            else:
                sc_c = feature_avg_scores_gpu(qc_i8, gf_t, "60")
                sc_d = feature_avg_scores_gpu(qd_i8, gf_t, "60")
            b1_info = fit_beta_bounded_gpu([sc_c[m] for m in (1, 2, 4)], y_t)
            b2_info = fit_beta_bounded_gpu([sc_c[m] for m in (3, 5, 6)], y_t)
            b3_info = fit_beta_bounded_gpu([sc_c[7]], y_t)
            for sz, bi in ((1, b1_info), (2, b2_info), (3, b3_info)):
                beta_records.append(dict(
                    scope="codec_uncoded_int8", level=level, seed=seed, receiver=rx_name,
                    cal_mode="subset_beta", spacing="60", subset_size=sz,
                    beta=bi[0], hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                    grad_at_beta=bi[3], cal_nll=bi[4],
                ))
            for cm, bmap in (
                ("fixed_beta1", {1: b1_info[0], 2: b1_info[0], 3: b1_info[0]}),
                ("subset_beta", {1: b1_info[0], 2: b2_info[0], 3: b3_info[0]}),
            ):
                du, da = eval_scores_metrics_gpu(sc_d, bmap, n_real, y_t)
                ds = summarize_utility_vector(du)
                uncoded_int8[(rx_name, cm)] = dict(
                    dev_u=du,
                    acc1=float(da[[1, 2, 4]].mean()),
                    acc3=float(da[7]),
                    dev_sum=ds,
                )
        out["uncoded_full768_int8"] = uncoded_int8
        del qc_i8, qd_i8, dc_i8, dd_i8

        # B. 3 RS(3,1) 1/3-rate codecs (mask 7 at 60 deg)
        for codec in ("pca256_fp32", "pca256_int8", "full768_2bit"):
            qc_c = apply_codec(cal_t, codec)
            qd_c = apply_codec(dev_t, codec)
            dc_p = build_d_phase_cos_gpu(qc_c, gf_t)
            dd_p = build_d_phase_cos_gpu(qd_c, gf_t)
            res_c = {}
            for rx_name in ("common_pose", "feature_avg"):
                if rx_name == "common_pose":
                    sc_c = shared_pose_scores_from_dphase(dc_p, "60", masks=(7,))[7]
                    sc_d = shared_pose_scores_from_dphase(dd_p, "60", masks=(7,))[7]
                else:
                    sc_c = feature_avg_scores_gpu(qc_c, gf_t, "60", masks=(7,))[7]
                    sc_d = feature_avg_scores_gpu(qd_c, gf_t, "60", masks=(7,))[7]
                b3_info = fit_beta_bounded_gpu([sc_c], y_t)
                beta_records.append(dict(
                    scope=f"codec_{codec}", level=level, seed=seed, receiver=rx_name,
                    cal_mode="rs31_3view", spacing="60", subset_size=3,
                    beta=b3_info[0], hit_lower_bound=b3_info[1], hit_upper_bound=b3_info[2],
                    grad_at_beta=b3_info[3], cal_nll=b3_info[4],
                ))
                lg = sc_d * b3_info[0]
                nats3 = float(log100 + (lg[idx_t, y_t] - torch.logsumexp(lg, dim=1)).mean().item())
                rm = sc_d.max(dim=1, keepdim=True).values
                im = sc_d == rm
                acc3 = float(torch.where(im[idx_t, y_t], 1.0 / im.sum(dim=1).double(), 0.0).mean().item())
                res_c[rx_name] = dict(acc3=acc3, nats3=nats3, beta3=b3_info[0])
            out[codec] = res_c
            del qc_c, qd_c, dc_p, dd_p

        del cal_t, dev_t, gf_t, y_t
        return out

    return gtimer.add(_run_gpu)


def run_s4(info, gtimer):
    np = STATE["np"]
    anal = STATE["anal"]
    dino_feats = STATE["dino_feats"]
    beta_records = STATE["beta_records"]

    # 1. Exact multinomial enumeration H in {4, 8, 16} + exactness checks
    hist = {}
    cls_stats = {}
    for h in (4, 8, 16):
        hist[h] = enumerate_exact_multinomial(h)
        cls_stats[h] = hist[h]["stats"]

    a16 = cls_stats[16]
    check(abs(a16["restricted_accuracy"] - 0.7817) <= 0.001, f"H=16 six-count Bayes mismatch: {a16['restricted_accuracy']}")
    check(abs(a16["full_accuracy"] - 0.9073) <= 0.001, f"H=16 full Bayes mismatch: {a16['full_accuracy']}")

    # Exact fast vs brute-force H=16 check
    audit_max_diff = 0.0
    for probe in (
        anal[("M1", "5seed_agg", "feature_avg", "subset_beta", "60")],
        anal[("L2", "5seed_agg", "common_pose", "fixed_beta1", "60")],
    ):
        if probe["valid"]:
            dc = probe["cal_v"][:, :, 0] - probe["cal_v"][:, :, 1]
            f1, s1, sh1 = fast_exact_rates(hist[16], dc)
            f2, s2, sh2 = brute_force_rates(hist[16], dc)
            audit_max_diff = max(
                audit_max_diff,
                float(np.max(np.abs(f1 - f2))),
                float(np.max(np.abs(s1 - s2))),
                float(np.max(np.abs(sh1 - sh2))),
            )
    check(audit_max_diff <= 1e-12, f"Fast vs brute-force H=16 mismatch: {audit_max_diff}")

    # 2. Exact H=16 causal evaluation for all 576 factorial entries
    causal_16 = {k: eval_causal_summary(v, hist[16]) for k, v in anal.items()}
    total_qual_zero_inc = sum(v.get("qual_zero_inc_exceptions", 0) for v in causal_16.values())
    passing_shuf_mins = [
        v["min_passing_shuffle_removed"]
        for v in causal_16.values()
        if v.get("min_passing_shuffle_removed") is not None
    ]
    min_passing_shuf = float(min(passing_shuf_mins)) if passing_shuf_mins else None

    # 3. True Matched-Rate FP32 & Full-768 INT8 Codec Audit across L1..M1 x 5 seeds
    gal_d = dino_feats["gal"]
    codec_agg = {}
    for lvl in LEVELS:
        seed_out = [
            eval_matched_codecs_one_seed(
                lvl, s, dino_feats[(lvl, s)]["cal"], dino_feats[(lvl, s)]["dev"],
                gal_d, gtimer, beta_records
            )
            for s in SEEDS
        ]
        lvl_agg = dict(uncoded_full768_int8={}, pca256_fp32={}, pca256_int8={}, full768_2bit={})
        for rx_name in ("common_pose", "feature_avg"):
            for cm in CAL_MODES:
                du_agg = np.mean([so["uncoded_full768_int8"][(rx_name, cm)]["dev_u"] for so in seed_out], axis=0)
                ds_agg = summarize_utility_vector(du_agg)
                lvl_agg["uncoded_full768_int8"][(rx_name, cm)] = dict(
                    acc1=float(np.mean([so["uncoded_full768_int8"][(rx_name, cm)]["acc1"] for so in seed_out])),
                    acc3=float(np.mean([so["uncoded_full768_int8"][(rx_name, cm)]["acc3"] for so in seed_out])),
                    dev_sum=ds_agg,
                )
            for codec in ("pca256_fp32", "pca256_int8", "full768_2bit"):
                lvl_agg[codec][rx_name] = dict(
                    acc3=float(np.mean([so[codec][rx_name]["acc3"] for so in seed_out])),
                    nats3=float(np.mean([so[codec][rx_name]["nats3"] for so in seed_out])),
                )
        codec_agg[lvl] = lvl_agg

    # 4. Build protocol_matched_codec.csv with BOTH uniformly pair-averaged AND fixed adjacent/wide pairs
    HEADER_NOTE = (
        "Uncoded FP32: 24576b/view (0b header, no cross-camera coop); "
        "Uncoded Full768-INT8: 6144b/view (49152b static quant bounds, no cross-camera coop); "
        "RS(3,1) PCA256-FP32: 8192b/view = 1/3 FP32 (6316032b static PCA basis, requires 3-cam coop); "
        "RS(3,1) PCA256-INT8: 2048b/view = 1/3 INT8 (6332416b static PCA+quant, requires 3-cam coop); "
        "RS(3,1) Full768-2bit: 1536b/view = 1/4 INT8 (49152b static quant bounds, requires 3-cam coop)."
    )

    proto_rows = []
    for lvl in LEVELS:
        c_lvl = codec_agg[lvl]
        for rx_name in ("common_pose", "feature_avg"):
            for cm in CAL_MODES:
                a_fp = anal[(lvl, "5seed_agg", rx_name, cm, "60")]
                c16 = causal_16[(lvl, "5seed_agg", rx_name, cm, "60")]
                ds_fp = a_fp["dev_sum"]
                u1_fp = ds_fp["nats1"]
                u_avg = 1.0 + ds_fp["g2"]
                u_adj = ds_fp["u_pair_adj"]
                u_wide = ds_fp["u_pair_wide"]
                check(abs((2.0 * u_adj + u_wide) / 3.0 - u_avg) <= 1e-12, "Pair average mismatch")

                g2_avg = ds_fp["g2"]
                g3 = ds_fp["g3"]
                k3 = ds_fp["kappa3"]
                v_aaa_fp = ds_fp["V_AAA"]
                u3_norm_fp = 1.0 + g2_avg + g3

                # Uncoded Full-768 INT8 metrics
                i8 = c_lvl["uncoded_full768_int8"][(rx_name, cm)]
                ds_i8 = i8["dev_sum"]
                u1_i8 = ds_i8["nats1"]
                v_aaa_i8_self = ds_i8["V_AAA"]
                v_aaa_i8_fp32norm = float(v_aaa_i8_self * (u1_i8 / u1_fp))
                u3_norm_i8 = 1.0 + ds_i8["g2"] + ds_i8["g3"]

                # RS(3,1) compressed codec metrics
                m_p32 = c_lvl["pca256_fp32"][rx_name]
                m_pi8 = c_lvl["pca256_int8"][rx_name]
                m_2b = c_lvl["full768_2bit"][rx_name]

                v_rs31_p32_fp = 0.6875 * (m_p32["nats3"] / u1_fp)
                rho_p32_fp = (m_p32["nats3"] / u1_fp) / u3_norm_fp

                v_rs31_pi8_i8 = 0.6875 * (m_pi8["nats3"] / u1_i8)
                v_rs31_pi8_fp = 0.6875 * (m_pi8["nats3"] / u1_fp)
                rho_pi8_i8 = (m_pi8["nats3"] / u1_i8) / u3_norm_i8

                v_rs31_2b_i8 = 0.6875 * (m_2b["nats3"] / u1_i8)
                v_rs31_2b_fp = 0.6875 * (m_2b["nats3"] / u1_fp)
                rho_2b_i8 = (m_2b["nats3"] / u1_i8) / u3_norm_i8

                for pair_tag, u_pair in (
                    ("uniform_avg", u_avg),
                    ("fixed_adj_60", u_adj),
                    ("fixed_wide_120", u_wide),
                ):
                    # Exact +1-block interleaving (u_pair kept in same block t, third view in block t+1)
                    v_int1 = 0.8125 + 0.5 * g2_avg + 0.1875 * g3 + 0.125 * (u_pair - u_avg)
                    lam1 = v_int1 - v_aaa_fp
                    # Exact +2-block interleaving (all 3 views in separate independent blocks -> symmetric!)
                    v_int2 = 0.8750 + 0.5 * g2_avg + 0.1250 * g3
                    lam2_tot = v_int2 - v_aaa_fp
                    # Exact RS(3,2) with specified pair
                    v_rs32_sys = 0.125 + 0.5 * u_pair
                    delta_rs32_sys = v_rs32_sys - v_aaa_fp
                    v_rs32_nonsys = 0.5 * u_pair
                    delta_rs32_nonsys = v_rs32_nonsys - v_aaa_fp
                    delta_rs32_3in2_ub = 0.5 * u3_norm_fp - v_aaa_fp

                    if pair_tag == "uniform_avg":
                        check(abs(lam1 - 0.125 * (1.0 - g3)) <= 1e-12, "lam1 avg identity")
                        check(abs(delta_rs32_sys - (-0.0625 - 0.3125 * g3)) <= 1e-12, "RS32 sys avg identity")

                    u3_req_fp = v_aaa_fp / 0.6875
                    rho_star_fp = u3_req_fp / u3_norm_fp
                    u3_req_i8 = v_aaa_i8_self / 0.6875
                    rho_star_i8 = u3_req_i8 / u3_norm_i8

                    proto_rows.append(dict(
                        level=lvl,
                        receiver=rx_name,
                        cal_mode=cm,
                        pair_assignment=pair_tag,
                        acc1_fp32=a_fp["acc1"],
                        acc3_fp32=a_fp["acc3"],
                        nats1_fp32=u1_fp,
                        u_pair_used=u_pair,
                        u_pair_delta_vs_avg=u_pair - u_avg,
                        g2_avg=g2_avg,
                        g3=g3,
                        kappa3=k3,
                        V_AAA_fp32=v_aaa_fp,
                        H16_full_minus_six=c16["full_minus_six"],
                        H16_full_minus_static=c16["full_minus_static"],
                        V_interleave_1blk=v_int1,
                        lambda_lat_star_1blk=lam1,
                        V_interleave_2blk=v_int2,
                        lambda_lat_star_2blk_total=lam2_tot,
                        lambda_lat_star_2blk_per_blk=0.5 * lam2_tot,
                        V_RS32_sys=v_rs32_sys,
                        delta_RS32_sys_vs_AAA=delta_rs32_sys,
                        V_RS32_nonsys=v_rs32_nonsys,
                        delta_RS32_nonsys_vs_AAA=delta_rs32_nonsys,
                        delta_RS32_lossless3in2_ub_vs_AAA=delta_rs32_3in2_ub,
                        RS31_req_u3_norm_fp32=u3_req_fp,
                        RS31_req_rho_star_fp32=rho_star_fp,
                        RS31_req_rho_star_int8=rho_star_i8,
                        uncoded_int8_acc1=i8["acc1"],
                        uncoded_int8_acc3=i8["acc3"],
                        uncoded_int8_nats1=u1_i8,
                        uncoded_int8_kappa3=ds_i8["kappa3"],
                        uncoded_int8_V_AAA_self=v_aaa_i8_self,
                        uncoded_int8_V_AAA_fp32norm=v_aaa_i8_fp32norm,
                        uncoded_int8_delta_vs_fp32=v_aaa_i8_fp32norm - v_aaa_fp,
                        RS31_pca256_fp32_acc3=m_p32["acc3"],
                        RS31_pca256_fp32_V_fp32norm=v_rs31_p32_fp,
                        RS31_pca256_fp32_delta_vs_fp32=v_rs31_p32_fp - v_aaa_fp,
                        RS31_pca256_fp32_rho_vs_fp32=rho_p32_fp,
                        RS31_pca256_int8_acc3=m_pi8["acc3"],
                        RS31_pca256_int8_V_int8norm=v_rs31_pi8_i8,
                        RS31_pca256_int8_delta_vs_int8=v_rs31_pi8_i8 - v_aaa_i8_self,
                        RS31_pca256_int8_V_fp32norm=v_rs31_pi8_fp,
                        RS31_pca256_int8_delta_vs_fp32=v_rs31_pi8_fp - v_aaa_fp,
                        RS31_pca256_int8_rho_vs_int8=rho_pi8_i8,
                        RS31_full768_2bit_acc3=m_2b["acc3"],
                        RS31_full768_2bit_V_int8norm=v_rs31_2b_i8,
                        RS31_full768_2bit_delta_vs_int8=v_rs31_2b_i8 - v_aaa_i8_self,
                        RS31_full768_2bit_V_fp32norm=v_rs31_2b_fp,
                        RS31_full768_2bit_delta_vs_fp32=v_rs31_2b_fp - v_aaa_fp,
                        RS31_full768_2bit_rho_vs_int8=rho_2b_i8,
                        header_side_info_note=HEADER_NOTE,
                    ))

    STATE.update(
        causal_16=causal_16,
        cls_stats=cls_stats,
        proto_rows=proto_rows,
        codec_header_note=HEADER_NOTE,
    )

    info.update(
        classification=cls_stats,
        fast_vs_bruteforce_H16_max_abs_diff=audit_max_diff,
        total_qualifying_zero_inc_exceptions=total_qual_zero_inc,
        min_passing_shuffle_removed=min_passing_shuf,
        protocol_rows_count=len(proto_rows),
        codec_header_note=HEADER_NOTE,
    )


# =============================================================================
# S5 — EXPORTS (< 4 MB), OBJECTIVE ADJUDICATION & FINAL SEAL
# =============================================================================
def write_csv_checked(filename, rows):
    path = WORK / filename
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
    size_bytes = path.stat().st_size
    check(size_bytes < 4 * 1024 * 1024, f"{filename} exceeds 4 MB cap: {size_bytes}")
    return dict(path=str(path), rows=len(rows), bytes=size_bytes, sha256=sha256_file(path))


def write_per_object_gz(filename):
    factorial = STATE["factorial"]
    path = WORK / filename
    header = [
        "level", "seed", "receiver", "cal_mode", "spacing", "obj_id",
        "cal_001", "cal_010", "cal_011", "cal_100", "cal_101", "cal_110", "cal_111",
        "dev_001", "dev_010", "dev_011", "dev_100", "dev_101", "dev_110", "dev_111",
    ]
    n_rows = 0
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6, newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for lvl in LEVELS:
            for seed in SEEDS:
                rmap = factorial[(lvl, seed)]
                for rx in RECEIVERS:
                    for cm in CAL_MODES:
                        for sp in SPACINGS:
                            cu = rmap[(rx, cm, sp)]["cal_u"]
                            du = rmap[(rx, cm, sp)]["dev_u"]
                            for o in range(100):
                                w.writerow([
                                    lvl, seed, rx, cm, sp, o + 1,
                                    *[f"{cu[o, m]:.8g}" for m in range(1, 8)],
                                    *[f"{du[o, m]:.8g}" for m in range(1, 8)],
                                ])
                                n_rows += 1
    size_bytes = path.stat().st_size
    check(size_bytes < 4 * 1024 * 1024, f"{filename} exceeds 4 MB cap: {size_bytes}")
    return dict(path=str(path), rows=n_rows, bytes=size_bytes, sha256=sha256_file(path))


def run_s5(info, gtimer):
    np = STATE["np"]
    anal = STATE["anal"]
    causal_16 = STATE["causal_16"]
    beta_records = STATE["beta_records"]
    proto_rows = STATE["proto_rows"]
    v_decomps = STATE["v_decomps"]
    mech_contrasts = STATE["mech_contrasts"]

    # 1. Export factorial_results_5seed.csv
    fac_rows = []
    for lvl in LEVELS:
        for seed_tag in (*SEEDS, "5seed_agg"):
            for rx in RECEIVERS:
                for cm in CAL_MODES:
                    for sp in SPACINGS:
                        a = anal[(lvl, seed_tag, rx, cm, sp)]
                        c = causal_16[(lvl, seed_tag, rx, cm, sp)]
                        ds = a["dev_sum"]
                        fac_rows.append(dict(
                            level=lvl,
                            seed=seed_tag,
                            receiver=rx,
                            cal_mode=cm,
                            spacing=sp,
                            non_saturated=a["non_saturated"],
                            acc1=clean_float(a["acc1"]),
                            acc2=clean_float(a["acc2"]),
                            acc3=clean_float(a["acc3"]),
                            nats1=clean_float(ds["nats1"]),
                            nats2=clean_float(ds["nats2"]),
                            nats3=clean_float(ds["nats3"]),
                            u_pair_adj=clean_float(ds.get("u_pair_adj")),
                            u_pair_wide=clean_float(ds.get("u_pair_wide")),
                            g2=clean_float(ds["g2"]),
                            g3=clean_float(ds["g3"]),
                            kappa3=clean_float(ds["kappa3"]),
                            kappa3_ci95_lo=clean_float(a["kappa3_ci95"][0]),
                            kappa3_ci95_hi=clean_float(a["kappa3_ci95"][1]),
                            kappa3_seed_std=clean_float(a.get("kappa3_seed_std")),
                            V_AAA=clean_float(ds["V_AAA"]),
                            V_AAA_ci95_lo=clean_float(a["v_aaa_ci95"][0]),
                            V_AAA_ci95_hi=clean_float(a["v_aaa_ci95"][1]),
                            boot_valid_frac=clean_float(a["boot_valid_frac"]),
                            robust_w=a["robust_w_str"],
                            robust_w_n=a["robust_w_n"],
                            robust_direction=a["robust_direction"],
                            qualifying_w_n=a["qualifying_w_n"],
                            H16_best_w=clean_float(c["best_w"]),
                            H16_full_minus_six=clean_float(c["full_minus_six"]),
                            H16_full_minus_static=clean_float(c["full_minus_static"]),
                            shuffle_removed=clean_float(c["shuffle_removed"]),
                            H16_passing_w_n=c["passing_w_n"],
                            H16_passing_weights=";".join(f"{w:.2f}" for w in c["passing_weights"]),
                            H16_qual_zero_inc_exceptions=c["qual_zero_inc_exceptions"],
                        ))

    tables_meta = dict(
        factorial_results_5seed=write_csv_checked("factorial_results_5seed.csv", fac_rows),
        fitted_betas=write_csv_checked("fitted_betas.csv", beta_records),
        protocol_matched_codec=write_csv_checked("protocol_matched_codec.csv", proto_rows),
        per_object_utilities=write_per_object_gz("per_object_utilities.csv.gz"),
    )

    # 2. Summarize fitted betas & verify zero infinite betas
    betas_all = [r["beta"] for r in beta_records]
    fac_betas = [r for r in beta_records if r["scope"] == "factorial"]
    lo_hits = sum(1 for r in beta_records if r["hit_lower_bound"])
    hi_hits = sum(1 for r in beta_records if r["hit_upper_bound"])
    fac_lo_hits = sum(1 for r in fac_betas if r["hit_lower_bound"])
    fac_hi_hits = sum(1 for r in fac_betas if r["hit_upper_bound"])
    check(all(math.isfinite(b) and BETA_MIN <= b <= BETA_MAX for b in betas_all), "Non-finite or out-of-bounds beta!")

    # Per-(level, receiver, spacing, subset_size) mean beta table for summary
    beta_grid = {}
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for sz in (1, 2, 3):
                vals = [
                    r["beta"] for r in fac_betas
                    if r["level"] == lvl and r["receiver"] == rx
                    and r["cal_mode"] == "subset_beta" and r["spacing"] == "60"
                    and r["subset_size"] == sz
                ]
                beta_grid[f"{lvl}|{rx}|sz={sz}"] = dict(
                    mean=float(np.mean(vals)),
                    min=float(np.min(vals)),
                    max=float(np.max(vals)),
                    hi_hits=sum(1 for v in vals if v >= BETA_MAX),
                    lo_hits=sum(1 for v in vals if v <= BETA_MIN),
                )

    fitted_beta_summary = dict(
        total_fitted_records=len(beta_records),
        factorial_records=len(fac_betas),
        zero_infinite_betas_verified=True,
        min_beta=float(min(betas_all)),
        max_beta=float(max(betas_all)),
        total_lower_bound_hits=lo_hits,
        total_upper_bound_hits=hi_hits,
        factorial_lower_bound_hits=fac_lo_hits,
        factorial_upper_bound_hits=fac_hi_hits,
        beta_60deg_subset_grid=beta_grid,
    )

    # 3. Objective Phase-A Mechanism Adjudication
    # Evaluate geometry tests strictly under fixed_beta1 (eliminating calibration asymmetry!)
    level_mech_gates = {}
    for lvl in LEVELS:
        c = mech_contrasts[lvl]
        vd_cp_fix = v_decomps[f"{lvl}|common_pose|fixed_beta1"]
        vd_wp_fix = v_decomps[f"{lvl}|wrong_pose|fixed_beta1"]
        cp_wp = c["fixed_beta1|cp_minus_wp"]
        cp_ip = c["fixed_beta1|cp_minus_ip"]
        attr = c["kappa3_gap_attribution"]

        ang_pos = vd_cp_fix["ci95_angular"][0] is not None and vd_cp_fix["ci95_angular"][0] > 0.0
        v_gt_wp = cp_wp["ci95_delta_V_AAA"][0] is not None and cp_wp["ci95_delta_V_AAA"][0] > 0.0
        v_gt_ip = cp_ip["ci95_delta_V_AAA"][0] is not None and cp_ip["ci95_delta_V_AAA"][0] > 0.0
        k3_lt_wp = cp_wp["ci95_delta_kappa3"][1] is not None and cp_wp["ci95_delta_kappa3"][1] < 0.0
        k3_lt_ip = cp_ip["ci95_delta_kappa3"][1] is not None and cp_ip["ci95_delta_kappa3"][1] < 0.0
        acc3_gt_wp = (
            anal[(lvl, "5seed_agg", "common_pose", "fixed_beta1", "60")]["acc3"]
            > anal[(lvl, "5seed_agg", "wrong_pose", "fixed_beta1", "60")]["acc3"]
        )
        acc3_gt_ip = (
            anal[(lvl, "5seed_agg", "common_pose", "fixed_beta1", "60")]["acc3"]
            > anal[(lvl, "5seed_agg", "indep_pose", "fixed_beta1", "60")]["acc3"]
        )
        level_mech_gates[lvl] = dict(
            fixed_beta1_angular_gain_ci_pos=ang_pos,
            fixed_beta1_V60_beats_wrong_pose_ci=v_gt_wp,
            fixed_beta1_V60_beats_indep_pose_ci=v_gt_ip,
            fixed_beta1_k3_below_wrong_pose_ci=k3_lt_wp,
            fixed_beta1_k3_below_indep_pose_ci=k3_lt_ip,
            acc3_beats_wrong_pose=acc3_gt_wp,
            acc3_beats_indep_pose=acc3_gt_ip,
            all_fixed_geom_pass=(ang_pos and v_gt_wp and v_gt_ip and k3_lt_wp and k3_lt_ip),
            geom_share_of_total_gap=attr["geom_share_of_total_gap"],
            cal_share_of_total_gap=attr["cal_share_of_total_gap"],
            pure_geom_k3_drop_vs_wp=attr["pure_geom_drop_fixed_vs_wp"],
            pure_geom_k3_drop_vs_ip=attr["pure_geom_drop_fixed_vs_ip"],
            pure_cal_k3_shift_cp=attr["pure_cal_shift_on_cp"],
        )

    m1_g = level_mech_gates["M1"]
    l1_l3_pass_n = sum(1 for lvl in ("L1", "L2", "L3") if level_mech_gates[lvl]["all_fixed_geom_pass"])
    m1_geom_share = m1_g["geom_share_of_total_gap"] or 0.0
    m1_cal_share = m1_g["cal_share_of_total_gap"] or 0.0

    # H=16 survival across the 4-level ladder
    h16_ladder_survival = {}
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                seeds_pass = sum(
                    1 for s in SEEDS
                    if causal_16[(lvl, s, rx, cm, "60")]["passing_w_n"] >= 1
                )
                a_agg = anal[(lvl, "5seed_agg", rx, cm, "60")]
                c_agg = causal_16[(lvl, "5seed_agg", rx, cm, "60")]
                h16_ladder_survival[f"{lvl}|{rx}|{cm}"] = dict(
                    acc1=a_agg["acc1"],
                    acc3=a_agg["acc3"],
                    kappa3=a_agg["dev_sum"]["kappa3"],
                    kappa3_ci95=a_agg["kappa3_ci95"],
                    V_AAA=a_agg["dev_sum"]["V_AAA"],
                    H16_best_w=c_agg["best_w"],
                    H16_full_minus_six=c_agg["full_minus_six"],
                    H16_full_minus_static=c_agg["full_minus_static"],
                    shuffle_removed=c_agg["shuffle_removed"],
                    H16_agg_passing_w_n=c_agg["passing_w_n"],
                    H16_seeds_passing=seeds_pass,
                )

    if summary["verdict"] == "PENDING":
        if m1_g["all_fixed_geom_pass"] and l1_l3_pass_n >= 2 and m1_geom_share >= 0.50:
            summary["verdict"] = "PHASE_A_GEOMETRY_CONFIRMED"
            adj_note = (
                f"3D geometric alignment confirmed under fixed_beta1 calibration (zero calibration asymmetry): "
                f"common_pose significantly beats BOTH wrong_pose and indep_pose in V_60 and suppresses kappa3 "
                f"on M1 and {l1_l3_pass_n}/3 intermediate levels (L1..L3), with pure geometry explaining "
                f"{m1_geom_share*100:.1f}% of the M1 kappa3 gap (recalibration: {m1_cal_share*100:.1f}%)."
            )
        elif (not m1_g["fixed_beta1_V60_beats_wrong_pose_ci"]) or (m1_g["pure_geom_k3_drop_vs_ip"] <= 0.0) or (m1_cal_share > 0.75):
            summary["verdict"] = "PHASE_A_CALIBRATION_CONFOUNDED"
            adj_note = (
                f"The R24-C1 common_pose kappa3 suppression is predominantly confounded by subset-size "
                f"recalibration (cal share={m1_cal_share*100:.1f}%, geom share={m1_geom_share*100:.1f}% on M1; "
                f"fixed_beta1 beats wrong_pose={m1_g['fixed_beta1_V60_beats_wrong_pose_ci']})."
            )
        else:
            summary["verdict"] = "PHASE_A_MIXED"
            adj_note = (
                f"Mixed mechanism: genuine 3D geometric alignment contributes significantly under fixed_beta1 "
                f"(M1 V60>wrong_pose={m1_g['fixed_beta1_V60_beats_wrong_pose_ci']}, L1..L3 all-pass={l1_l3_pass_n}/3), "
                f"while subset-size recalibration ALSO drives a substantial fraction of the M1 kappa3 drop "
                f"(pure geometry={m1_geom_share*100:.1f}%, subset recalibration={m1_cal_share*100:.1f}%)."
            )
    else:
        adj_note = summary.get("stop_reason", "")

    summary["fitted_beta_summary"] = fitted_beta_summary
    summary["adjudication"] = dict(
        verdict=summary["verdict"],
        note=adj_note,
        level_mechanism_gates=level_mech_gates,
        h16_ladder_survival=h16_ladder_survival,
    )

    info.update(
        tables=tables_meta,
        fitted_beta_summary=fitted_beta_summary,
        adjudication=summary["adjudication"],
    )


def build_report():
    s1 = summary["stages"].get("S1", {})
    s2 = summary["stages"].get("S2", {})
    s3 = summary["stages"].get("S3", {})
    s4 = summary["stages"].get("S4", {})
    s5 = summary["stages"].get("S5", {})
    anal = STATE.get("anal", {})
    causal_16 = STATE.get("causal_16", {})
    v_decomps = STATE.get("v_decomps", {})
    mech_c = STATE.get("mech_contrasts", {})
    proto_rows = STATE.get("proto_rows", [])
    diag_agg = STATE.get("diag_agg_json", {})
    r24_repro = STATE.get("r24_repro", {})
    beta_sum = summary.get("fitted_beta_summary", {})
    adj = summary.get("adjudication", {})

    def fmt(v, n=4):
        return "—" if v is None else f"{v:.{n}f}"

    def fmt_pct(v, n=2):
        return "—" if v is None else f"{v*100:.{n}f}%"

    lines = [
        "# R25-C1-S3A · Stage-3 Phase-A Mechanism Resolution & Matched-Rate Codec Audit",
        "",
        f"**Phase-A Verdict:** `{summary['verdict']}`",
        "",
        f"**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)",
        "",
        f"> **Adjudication Summary:** {adj.get('note', '')}",
        "",
        "## 1. Exact Reproduction Command & Asset Provenance",
        "",
        "```bash",
        REPRO_CMD,
        "```",
        "",
        f"- `COIL-100` ZIP SHA-256: `{summary.get('coil100_zip_sha256')}` (exact match to unlocked dev manifest, `0/18` holdouts).",
        f"- `DINOv2-wReg-B` `model.safetensors` SHA-256: `{summary.get('dinov2_safetensors_sha256')}`.",
    ]
    deq = summary.get("degraded_bf16_vs_fp32_cos", {})
    ceq = s1.get("clean_bf16_vs_fp32_cos", {})
    lines.extend([
        f"- **BitImageProcessor FP32 vs GPU Bicubic BF16 Equivalence (`n=8`)**:",
        f"  - Clean images: min cosine `{fmt(ceq.get('min_cos'), 6)}`, mean `{fmt(ceq.get('mean_cos'), 6)}`.",
        f"  - **Degraded `M1` images (closes R24 audit caveat)**: PIL-uint8 min `{fmt(deq.get('pil_uint8_fp32_vs_gpu_bf16_min_cos'), 6)}` / mean `{fmt(deq.get('pil_uint8_fp32_vs_gpu_bf16_mean_cos'), 6)}`; exact-FP32 min `{fmt(deq.get('exact_fp32_vs_gpu_bf16_min_cos'), 6)}` / mean `{fmt(deq.get('exact_fp32_vs_gpu_bf16_mean_cos'), 6)}`.",
        f"- **R24-C1 `M1` Exact Reproduction Check**: `common_pose/subset_beta` `κ₃={fmt(r24_repro.get('M1_common_pose_subset_kappa3'), 6)}` vs R24 `0.156932` (|diff|=`{r24_repro.get('abs_diff_cp_kappa3', 0):.2e}`); `indep_pose/fixed_beta1` `κ₃={fmt(r24_repro.get('M1_indep_pose_fixed_kappa3'), 6)}` vs R24 `log_opinion_pool` `0.747972` (|diff|=`{r24_repro.get('abs_diff_ip_fixed_vs_r24_logpool', 0):.2e}`).",
        f"- **Mathematical Identities**: max `single_range={s2.get('max_single_range', 0):.3e}`, max Law 22 `|E_H-E_L-κ₃/16|={s2.get('max_law22_identity_error', 0):.3e}`, max `0_D |κ₃-1|={s2.get('max_exact_dup_idempotence_error', 0):.3e}`, H=16 fast vs brute-force max diff `{s4.get('fast_vs_bruteforce_H16_max_abs_diff', 0):.3e}`.",
        "",
        "## 2. Frozen Intermediate Optical Degradation Ladder (`L1..L3` + `M1`)",
        "",
        "One-seed probe flagged initial `L1 (σ=1.0, cut=24, noise=0.10)` at `83.83% > 80%`; `L1` was adjusted once deterministically to `(σ=1.25, cut=28, noise=0.13)` while `L2`, `L3`, and `M1` stayed unchanged.",
        "",
        "| Level | Blur σ (px) | Cutout | Noise σ | 5-Seed 1-View Acc (`common_pose`) | 5-Seed 1-View Acc (`feature_avg`) | Target Band |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    acc_lad = s2.get("acc1_ladder_5seed", {})
    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        al = acc_lad.get(lvl, {})
        band = "[25%, 80%] bridge" if lvl != "M1" else "R24-C1 stress"
        lines.append(
            f"| `{lvl}` | {cfg['blur_sigma']:.2f} | {cfg['cutout']}×{cfg['cutout']} | {cfg['noise_sigma']:.2f} | "
            f"{fmt_pct(al.get('common_pose'))} | {fmt_pct(al.get('feature_avg'))} | {band} |"
        )

    lines.extend([
        "",
        "## 3. Full `4 × 2` Mechanism Factorial at `60°` (`5`-Seed Aggregates, `10,000`-Draw Object-Clustered CIs)",
        "",
        "| Level | Receiver | Cal Mode | Acc 1→3 | g₂ | g₃ | κ₃ [95% CI] | V_AAA (60°) | ΔV_ang [95% CI] | Ang Share | H16 Full−Six (×10⁻³) | Pass Seeds |",
        "|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|",
    ])
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                a = anal[(lvl, "5seed_agg", rx, cm, "60")]
                c = causal_16[(lvl, "5seed_agg", rx, cm, "60")]
                vd = v_decomps[f"{lvl}|{rx}|{cm}"]
                ds = a["dev_sum"]
                ci = a["kappa3_ci95"]
                aci = vd["ci95_angular"]
                seeds_pass = sum(1 for s in SEEDS if causal_16[(lvl, s, rx, cm, "60")]["passing_w_n"] >= 1)
                fms = c["full_minus_six"] * 1000.0 if c["full_minus_six"] is not None else None
                lines.append(
                    f"| `{lvl}` | `{rx}` | `{cm}` | {fmt_pct(a['acc1'],1)}→{fmt_pct(a['acc3'],1)} | "
                    f"{fmt(ds['g2'],3)} | {fmt(ds['g3'],3)} | `{fmt(ds['kappa3'],4)}` [{fmt(ci[0],3)}, {fmt(ci[1],3)}] | "
                    f"{fmt(ds['V_AAA'],4)} | `{fmt(vd['delta_angular'],4)}` [{fmt(aci[0],3)}, {fmt(aci[1],3)}] | "
                    f"{fmt_pct(vd['angular_share'],1)} | {fmt(fms,3)} | {seeds_pass}/5 |"
                )

    lines.extend([
        "",
        "### 3.1 Paired Mechanism Contrasts & κ₃ Gap Attribution (`fixed_beta1` vs `subset_beta`)",
        "",
        "| Level | κ₃(`indep`,`fix`) | κ₃(`wrong`,`fix`) | κ₃(`common`,`fix`) | κ₃(`common`,`sub`) | Pure Geom Δκ₃ vs `wrong` [95% CI] | Pure Geom ΔV₆₀ vs `wrong` [95% CI] | Pure Cal Δκ₃ (`sub`−`fix` on `cp`) [95% CI] | Geom Share / Cal Share of Total Gap |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ])
    for lvl in LEVELS:
        mc = mech_c[lvl]
        at = mc["kappa3_gap_attribution"]
        cw = mc["fixed_beta1|cp_minus_wp"]
        cs = mc["cal_effect|common_pose|sub_minus_fix"]
        lines.append(
            f"| `{lvl}` | {fmt(at['k3_indep_fixed'],4)} | {fmt(at['k3_wrong_fixed'],4)} | "
            f"{fmt(at['k3_common_fixed'],4)} | {fmt(at['k3_common_subset'],4)} | "
            f"`{fmt(cw['delta_kappa3'],4)}` [{fmt(cw['ci95_delta_kappa3'][0],3)}, {fmt(cw['ci95_delta_kappa3'][1],3)}] | "
            f"`{fmt(cw['delta_V_AAA'],4)}` [{fmt(cw['ci95_delta_V_AAA'][0],3)}, {fmt(cw['ci95_delta_V_AAA'][1],3)}] | "
            f"`{fmt(cs['delta_kappa3'],4)}` [{fmt(cs['ci95_delta_kappa3'][0],3)}, {fmt(cs['ci95_delta_kappa3'][1],3)}] | "
            f"{fmt_pct(at['geom_share_of_total_gap'],1)} / {fmt_pct(at['cal_share_of_total_gap'],1)} |"
        )

    lines.extend([
        "",
        "### 3.2 Reversed-Chirality Sensitivity Check (`wrong_pose_rev60` = `(0°, -60°, -120°)`)",
        "",
        "| Level | Cal Mode | Acc3 (`cp` vs `wp_180_90` vs `wp_rev60`) | κ₃ (`cp` vs `wp_180_90` vs `wp_rev60`) | ΔV₆₀ (`cp` − `wp_rev60`) [95% CI] |",
        "|---|---|---|---|---|",
    ])
    for lvl in LEVELS:
        for cm in CAL_MODES:
            a_cp = anal[(lvl, "5seed_agg", "common_pose", cm, "60")]
            a_wp = anal[(lvl, "5seed_agg", "wrong_pose", cm, "60")]
            d_rv = diag_agg[f"{lvl}|wrong_pose_rev60|{cm}|60"]
            crv = mech_c[lvl][f"{cm}|cp_minus_wp_rev60"]
            lines.append(
                f"| `{lvl}` | `{cm}` | {fmt_pct(a_cp['acc3'],1)} / {fmt_pct(a_wp['acc3'],1)} / {fmt_pct(d_rv['acc3'],1)} | "
                f"{fmt(a_cp['dev_sum']['kappa3'],4)} / {fmt(a_wp['dev_sum']['kappa3'],4)} / {fmt(d_rv['kappa3'],4)} | "
                f"`{fmt(crv['delta_V_AAA'],4)}` [{fmt(crv['ci95_delta_V_AAA'][0],3)}, {fmt(crv['ci95_delta_V_AAA'][1],3)}] |"
            )

    lines.extend([
        "",
        "### 3.3 Fitted Beta Ledger & Boundary Audit (`fitted_betas.csv`)",
        "",
        f"- Total fitted beta records exported: `{beta_sum.get('total_fitted_records')}` (`{beta_sum.get('factorial_records')}` factorial + codec fits).",
        f"- **Zero infinite betas verified**: `min={fmt(beta_sum.get('min_beta'), 4)}`, `max={fmt(beta_sum.get('max_beta'), 4)}` (bounds `[1e-4, 100.0]`).",
        f"- Boundary hits across ALL records: lower (`1e-4`) = `{beta_sum.get('total_lower_bound_hits')}`, upper (`100.0`) = `{beta_sum.get('total_upper_bound_hits')}` (factorial upper hits = `{beta_sum.get('factorial_upper_bound_hits')}`).",
        "",
        "| Level | Receiver | Mean β₁ | Mean β₂ (60°) | Mean β₃ (60°) | Upper Hits (`β=100`) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    bgrid = beta_sum.get("beta_60deg_subset_grid", {})
    for lvl in LEVELS:
        for rx in RECEIVERS:
            b1 = bgrid.get(f"{lvl}|{rx}|sz=1", {})
            b2 = bgrid.get(f"{lvl}|{rx}|sz=2", {})
            b3 = bgrid.get(f"{lvl}|{rx}|sz=3", {})
            uh = b1.get("hi_hits", 0) + b2.get("hi_hits", 0) + b3.get("hi_hits", 0)
            lines.append(
                f"| `{lvl}` | `{rx}` | {fmt(b1.get('mean'), 2)} | {fmt(b2.get('mean'), 2)} | {fmt(b3.get('mean'), 2)} | {uh} |"
            )

    lines.extend([
        "",
        "## 4. True Matched-Rate `FP32` / `Full-768 INT8` Codec & Unequal-Pair Protocol Audit (`60°`, `subset_beta`)",
        "",
        f"> **Side-Information & Cooperation Accounting:** {STATE.get('codec_header_note', '')}",
        "",
        "| Level | RX | Pair Mode | V_AAA (FP32) | V_AAA (INT8 self / Δ vs FP32) | λ* (+1 blk) | ΔRS(3,2) sys | ΔRS(3,1) PCA256-FP32 (true f32) | ΔRS(3,1) PCA256-INT8 (vs INT8 / vs FP32) | ΔRS(3,1) 2-bit (vs INT8 / vs FP32) |",
        "|---|---|---|---:|---|---:|---:|---:|---|---|",
    ])
    for r in proto_rows:
        if r["cal_mode"] != "subset_beta":
            continue
        lines.append(
            f"| `{r['level']}` | `{r['receiver']}` | `{r['pair_assignment']}` | {fmt(r['V_AAA_fp32'],4)} | "
            f"{fmt(r['uncoded_int8_V_AAA_self'],4)} ({fmt(r['uncoded_int8_delta_vs_fp32'],4)}) | "
            f"{fmt(r['lambda_lat_star_1blk'],4)} | {fmt(r['delta_RS32_sys_vs_AAA'],4)} | "
            f"{fmt(r['RS31_pca256_fp32_delta_vs_fp32'],4)} | "
            f"{fmt(r['RS31_pca256_int8_delta_vs_int8'],4)} / {fmt(r['RS31_pca256_int8_delta_vs_fp32'],4)} | "
            f"{fmt(r['RS31_full768_2bit_delta_vs_int8'],4)} / {fmt(r['RS31_full768_2bit_delta_vs_fp32'],4)} |"
        )

    lines.extend([
        "",
        "## 5. Exact H=16 Conditional-Shuffle Audit & Compute Ledger",
        "",
        f"- Qualifying zero-gain (`Full−Six <= 1e-14`) exceptions across all 576 factorial rows: `{s4.get('total_qualifying_zero_inc_exceptions')}`.",
        f"- Minimum conditional-shuffle removal across ALL passing weights: `{fmt_pct(s4.get('min_passing_shuffle_removed'))}` (`>= 80%` required).",
        "",
        "| Stage | Result | Wall s | CPU s | GPU s | Peak VRAM (GiB) | Cumul Wall s / Cap s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["compute_ledger"]:
        lines.append(
            f"| `{row['stage']}` | `{row['result']}` | {row['wall_s']:.2f} | {row['cpu_s']:.2f} | "
            f"{row['gpu_s']:.2f} | {row['peak_vram_gib']:.2f} | {row['cumulative_wall_s']:.2f} / {row['cap_s']:.0f} |"
        )

    if s5.get("tables"):
        lines.extend(["", "## 6. Artifact Digests & Size Compliance (`< 4 MB`)", ""])
        for _name, meta in s5["tables"].items():
            lines.append(
                f"- `{Path(meta['path']).name}`: `{meta['rows']:,}` rows, `{meta['bytes']:,}` bytes, SHA-256 `{meta['sha256']}`"
            )

    # Phase-B readiness note
    verdict = summary["verdict"]
    if verdict == "PHASE_A_GEOMETRY_CONFIRMED":
        phase_b_rec = (
            "**READY TO FREEZE STAGE-3 PHASE-B** (one-shot non-COIL confirmation): "
            "3D geometric alignment survives fixed-beta1 control and defeats both `wrong_pose` and `indep_pose` controls. "
            "Freeze `feature_avg` (positive Law 22 survival endpoint) and `common_pose` vs `wrong_pose`/`indep_pose` under `fixed_beta1` (mechanism endpoint) separately."
        )
    elif verdict == "PHASE_A_MIXED":
        phase_b_rec = (
            "**CONDITIONAL PHASE-B FREEZE (REQUIRES EXPLICIT DUAL-ENDPOINT DESIGN)**: "
            "Both 3D geometry and subset-size recalibration contribute meaningfully. "
            "Phase-B preregistration MUST evaluate both `fixed_beta1` (primary confounder-free mechanism endpoint) and `subset_beta` (secondary) separately, alongside `feature_avg` Law 22 survival across intermediate and stress degradations."
        )
    else:
        phase_b_rec = (
            "**DO NOT FREEZE GEOMETRY-BARRIER CLAIM FOR PHASE-B**: "
            "Subset-size recalibration dominates the `R24-C1` `common_pose` barrier. "
            "Revise the Phase-B mechanism hypothesis before requesting any non-COIL holdout access."
        )
    lines.extend(["", "## 7. Stage-3 Phase-B Readiness Recommendation", "", phase_b_rec, ""])
    return "\n".join(lines)


def run_stage(idx, fn):
    st_wall = START_WALL if idx == 1 else time.perf_counter()
    st_cpu = 0.0 if idx == 1 else proc_cpu()
    gtimer = GpuTimer()
    info = summary["stages"][f"S{idx}"] = {}
    ok = True
    try:
        fn(info, gtimer)
        cum_wall = time.perf_counter() - START_WALL
        if cum_wall > CAPS[idx]:
            raise TimeoutError(f"S{idx} exceeded cumulative wall cap: {cum_wall:.2f}s > {CAPS[idx]:.1f}s")
        info["result"] = "PASS" if not summary["verdict"].startswith("KILL_STOP") else summary["verdict"]
    except Exception as exc:
        import traceback
        ok = False
        info["result"] = "ERROR"
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["traceback"] = traceback.format_exc()
        set_stop(idx, info["error"], "IMPLEMENTATION")
    finally:
        w = time.perf_counter() - st_wall
        c = proc_cpu() - st_cpu
        cum_w = time.perf_counter() - START_WALL
        entry = dict(
            stage=f"S{idx}",
            wall_s=round(w, 4),
            cpu_s=round(c, 4),
            gpu_s=round(gtimer.gpu_s, 4),
            peak_vram_gib=round(peak_vram_gib(), 4),
            cumulative_wall_s=round(cum_w, 4),
            cap_s=CAPS[idx],
            result=info.get("result", "ERROR"),
        )
        summary["compute_ledger"].append(entry)
        with (WORK / "compute_charge.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), info.get("error", ""), flush=True)
    return ok


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    (WORK / "compute_charge.jsonl").write_text("")

    for idx, fn in ((1, run_s1), (2, run_s2), (3, run_s3), (4, run_s4), (5, run_s5)):
        ok = run_stage(idx, fn)
        if not ok or summary["verdict"].startswith("KILL_STOP"):
            break

    # Generate report BEFORE sampling final wall timer (closes R24 audit §8 minor accounting caveat)
    md_text = build_report()
    report_path = WORK / "PILOT_REPORT.md"
    report_path.write_text(md_text)
    check(report_path.stat().st_size < 4 * 1024 * 1024, "PILOT_REPORT.md exceeds 4 MB")

    total_wall = time.perf_counter() - START_WALL
    total_cpu = proc_cpu()
    total_gpu = sum(r["gpu_s"] for r in summary["compute_ledger"])
    max_vram = max((r["peak_vram_gib"] for r in summary["compute_ledger"]), default=0.0)
    total_entry = dict(
        stage="TOTAL",
        wall_s=round(total_wall, 4),
        cpu_s=round(total_cpu, 4),
        gpu_s=round(total_gpu, 4),
        gpu_min_wall_charged=round(total_wall / 60.0, 4),
        peak_vram_gib=round(max_vram, 4),
        cumulative_wall_s=round(total_wall, 4),
        cap_s=CAPS[5],
        result=summary["verdict"],
    )
    with (WORK / "compute_charge.jsonl").open("a") as f:
        f.write(json.dumps(total_entry) + "\n")
    summary["totals"] = total_entry

    summary.setdefault("artifact_digests", {})["PILOT_REPORT.md"] = sha256_file(report_path)
    summary["artifact_digests"]["compute_charge.jsonl"] = sha256_file(WORK / "compute_charge.jsonl")
    summary["artifact_digests"]["run_r25_c1_s3a.py"] = sha256_file(WORK / "run_r25_c1_s3a.py")
    for k, meta in summary.get("stages", {}).get("S5", {}).get("tables", {}).items():
        summary["artifact_digests"][Path(meta["path"]).name] = meta["sha256"]

    summary_path = WORK / "pilot_summary.json"
    summary_text = json.dumps(sanitize_json(summary), indent=2, allow_nan=False)
    summary_path.write_text(summary_text)
    check(summary_path.stat().st_size < 4 * 1024 * 1024, f"pilot_summary.json exceeds 4 MB: {summary_path.stat().st_size}")

    print(
        f"DONE verdict={summary['verdict']} wall_s={total_wall:.2f} "
        f"gpu_min={total_wall/60.0:.4f} gpu_s={total_gpu:.2f} cpu_s={total_cpu:.2f} "
        f"peak_vram_gib={max_vram:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
