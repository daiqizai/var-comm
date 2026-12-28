#!/usr/bin/env python3
"""
R28-C1: Flagship Stage-3 Phase-B Out-of-Dataset Validation
(Frozen DINOv2-wReg-B Law 22 / Law 24A Transfer on Official ALOI-VIEW).

Strictly enforces:
  - R28_adversarial_review.md (Sections 2, 5 S1..S5, 6, 7)
  - R28_S2_amendment_codex.md (Binding S2/S3 eligibility amendment)
  - Physical firewall & staged custody (ALOI-CALIB only in S1/S2; ALOI-CONFIRM only after S2 PASS)
  - Single GPU (CUDA_VISIBLE_DEVICES=1), single-thread CPU, offline-only HF/Transformers
  - BOTH peak_allocated_gib <= 16.000 AND peak_reserved_gib <= 16.000 (monotonic lifetime maxima; no peak resets)
  - Cumulative external monotonic wall caps: S1<=60s, S2<=180s, S3<=435s, S4<=650s, S5<=720s
  - Lossless IEEE-754 float64 exports + fresh <=1e-12 disk self-replay + external non-self-embedding SHA-256 ledger
"""
import os
import sys
import time
import resource

# External monotonic clock started BEFORE heavy imports or model loading
EXTERNAL_START_MONO = float(os.environ.get("R28_START_MONOTONIC", repr(time.monotonic())))


def elapsed_mono():
    return time.monotonic() - EXTERNAL_START_MONO


def proc_cpu():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


# Single-threaded CPU BLAS/OpenMP & offline enforcement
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
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import io
import csv
import gzip
import json
import math
import zlib
import struct
import hashlib
import itertools
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("<USER_ROOT>/code")
CACHE = ROOT / ".semcom_lead_cache"
os.environ["TMPDIR"] = str(CACHE / "tmp")
PROJECT = ROOT / "var-comm-semcom-lead-20261227"
WORK = PROJECT / "experiments/R28-C1_aloi_phaseb_dinov2"

ALOI_EXTRACTED = CACHE / "datasets_r28/extracted"
CALIB_MANIFEST_PATH = PROJECT / "rounds/R28/manifests/aloi_calib_manifest.json"
CONFIRM_MANIFEST_PATH = PROJECT / "rounds/R28/manifests/aloi_confirm_manifest.json"

DINO_CKPT = Path(
    "<USER_ROOT>/"
    "external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base"
)
PYTHON_BIN = Path(
    "<USER_ROOT>/"
    "var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
)
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

# Frozen cryptographic digests
EXPECTED_CALIB_MANIFEST_SHA256 = "ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331"
EXPECTED_CONFIRM_MANIFEST_SHA256 = "a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_ARCHIVE_BYTES = 1913379328

# Strict Resource Caps (Section 6)
CAPS = {
    "S1": 60.000,
    "S2": 180.000,
    "S3": 435.000,
    "S4": 650.000,
    "S5": 720.000,
}
TEARDOWN_MARGIN_S = 15.0
MAX_VRAM_GIB = 16.000
MEMORY_FRACTION_CAP = 0.185  # ~14.8 GiB hard allocator ceiling on 80 GiB A800

# Binding R28_S2_amendment_codex.md parameters
A_REF_NUM = 6007
A_REF_DEN = 36000
A_REF = A_REF_NUM / A_REF_DEN            # 0.1668611111111111
A_ELIG_LO = 3307 / 36000                 # 0.09186111111111111
A_ELIG_HI = 8707 / 36000                 # 0.2418611111111111
A_SHIFT_MAX = 0.10
TIE_PRIORITY = {"M1": 0, "L3": 1, "L2": 2}

# Immutable 3-level degradation ladder & inherited R26 parameters
SEEDS = (2401, 2402, 2403, 2404, 2405)
N_REAL = 3
LEVELS = ("L2", "L3", "M1")
DEGRADATION_LADDER = {
    "L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2),
    "L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, seed_slot=3),
    "M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, seed_slot=0),
}
RECEIVERS = (
    "feature_avg",
    "common_pose",
    "wrong_pose",
    "indep_pose",
    "log_opinion_pool",
    "late_probability",
)
CAL_MODES = ("fixed_beta1", "subset_beta")
SPACINGS = ("60", "0_D", "0_I")
SPACING_SHIFTS = {
    "0_D": ((0, 0, 0), (0, 0, 0)),
    "0_I": ((0, 1, 2), (0, 0, 0)),
    "60":  ((0, 1, 2), (0, 4, 8)),
}
WRONG_POSE_G_SHIFT_60 = (0, 12, 6)  # relative offsets (180 deg, 90 deg) vs true (60 deg, 120 deg)

MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
BETA_MIN = 1e-4
BETA_MAX = 100.0
BATCH_SIZE = 128

FROZEN_W = 0.23
FROZEN_H = 16
BOOT_SEED = 20261229
BOOT_DRAWS = 20000
TRACE_SEED = 280401
TRACE_EPISODES_PER_REGIME = 8   # 8 E + 8 O = 16 episodes of L=24 slots per (seed, real, obj) = 576,000 paired slots
TRACE_BURST_LEN = 24

# INT8 explicit packet wire format (16-byte header + 768-byte payload = 784 bytes = 6,272 bits/view)
PKT_MAGIC = b"R28I"
PKT_VERSION = 1
PKT_CODEC_INT8 = 1
PKT_HEADER_FMT = "<4sBBHII"  # 4+1+1+2+4+4 = 16 bytes
PKT_HEADER_BYTES = struct.calcsize(PKT_HEADER_FMT)
assert PKT_HEADER_BYTES == 16

R26_ADMIN_CLOSURES = dict(
    P1_2=dict(
        condition="P1-2 — Cooperation overhead",
        status="CLOSED_BY_RESTRICTED_CLAIM",
        binding_restriction=(
            "Cooperative RS(3,1) remains strictly an analytical upper bound excluding inter-camera "
            "payload exchange, synchronization, and associated latency. No deployable matched-total-resource "
            "claim is permitted."
        ),
    ),
    P2_2=dict(
        condition="P2-2 — Missing historical probe",
        status="CLOSED_BY_DISCLOSURE",
        binding_disclosure=(
            "R25's 83.83% L1 probe receipt remains unavailable. R26's 84.54% is a separately charged "
            "replacement measurement (discrepancy 0.71 percentage points). PHASE_A_MIXED retained."
        ),
    ),
)

RS31_ANALYTICAL_DISCLAIMER = (
    "ANALYTICAL UPPER BOUND ONLY (P1-2 binding restriction): excludes inter-camera payload exchange, "
    "synchronization, and cooperation latency; not a deployable matched-total-resource scheme; charges "
    "actual compressed source dimension across three transmitted coded blocks and never recovers three "
    "independent full-size camera payloads from one coded block."
)

# Lifetime monotonic resource & custody state
STATE = dict(
    current_stage="INIT",
    confirm_unlocked=False,
    locked_primary_level=None,
    peak_alloc_gib=0.0,
    peak_res_gib=0.0,
)

FORBIDDEN_SUBSTRINGS = (
    "aloi_red4_view.tar",
    "aloi_reserved_lock_only",
    "holdout",
    "datasets_r22",
)


class ResourceBreachError(RuntimeError):
    pass


class FirewallViolationError(PermissionError):
    pass


class OperatingPointUnresolvedError(RuntimeError):
    pass


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def log_access(event, path_str, status="ALLOWED", extra=None):
    rec = dict(
        utc_ts=utc_now_iso(),
        mono_elapsed_s=round(elapsed_mono(), 6),
        stage=STATE["current_stage"],
        event=event,
        path=str(path_str),
        status=status,
    )
    if extra:
        rec.update(extra)
    with (WORK / "access_receipts.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")


def guard_path(path_obj, event="read"):
    p_str = str(path_obj)
    low = p_str.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            log_access(event, p_str, status="DENIED_FORBIDDEN_RESOURCE", extra=dict(matched=bad))
            raise FirewallViolationError(f"Firewall blocked forbidden path: {p_str}")
    if ("aloi_confirm" in low) and (not STATE["confirm_unlocked"]):
        log_access(event, p_str, status="DENIED_PRE_S2_CONFIRM_SEALED")
        raise FirewallViolationError(f"Firewall blocked pre-S2 CONFIRM access: {p_str}")
    return Path(path_obj)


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


def f64_str(v):
    """Exact IEEE-754 binary64 shortest lossless round-trip string representation."""
    if v is None:
        return ""
    f = float(v)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"Non-finite float in lossless export: {f}")
    return repr(f)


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
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_and_assert_vram(tag=""):
    """Preserve true lifetime monotonic maxima of BOTH allocated and reserved VRAM (NO peak resets!)."""
    torch = STATE.get("torch")
    if torch is not None and torch.cuda.is_available():
        alloc_gib = float(torch.cuda.max_memory_allocated(0) / (1024 ** 3))
        res_gib = float(torch.cuda.max_memory_reserved(0) / (1024 ** 3))
        STATE["peak_alloc_gib"] = max(STATE["peak_alloc_gib"], alloc_gib)
        STATE["peak_res_gib"] = max(STATE["peak_res_gib"], res_gib)
        if STATE["peak_alloc_gib"] > MAX_VRAM_GIB or STATE["peak_res_gib"] > MAX_VRAM_GIB:
            raise ResourceBreachError(
                f"VRAM cap breached at {tag}: alloc={STATE['peak_alloc_gib']:.4f} GiB, "
                f"reserved={STATE['peak_res_gib']:.4f} GiB > {MAX_VRAM_GIB:.3f} GiB"
            )
    return STATE["peak_alloc_gib"], STATE["peak_res_gib"]


def assert_time_budget(stage_name, est_unit_s=0.0, tag=""):
    now_e = elapsed_mono()
    cap = CAPS[stage_name]
    eff_cap = min(cap, CAPS["S5"] - TEARDOWN_MARGIN_S) if stage_name != "S5" else cap
    if now_e > cap:
        raise ResourceBreachError(
            f"Cumulative wall cap breached in {stage_name} ({tag}): {now_e:.3f}s > {cap:.3f}s"
        )
    if est_unit_s > 0.0 and (now_e + est_unit_s > eff_cap):
        raise ResourceBreachError(
            f"Refusing work unit '{tag}' in {stage_name}: elapsed {now_e:.3f}s + est {est_unit_s:.3f}s > {eff_cap:.3f}s"
        )


class GpuTimer:
    def __init__(self):
        self.gpu_s = 0.0

    def add(self, fn, tag="gpu_unit"):
        torch = STATE["torch"]
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        self.gpu_s += e0.elapsed_time(e1) / 1000.0
        sample_and_assert_vram(tag)
        return out


summary = dict(
    experiment="R28-C1",
    title="Flagship Stage-3 Phase-B Out-of-Dataset Validation (DINOv2-wReg-B Law 22/24A on Official ALOI-VIEW)",
    status="PENDING_INDEPENDENT_AUDIT",
    tentative_outcome="PENDING",
    verdict="PENDING",
    stop_stage=None,
    stop_reason=None,
    locked_holdouts_opened=0,
    locked_holdouts_total=18,
    seeds=list(SEEDS),
    n_real=N_REAL,
    levels=list(LEVELS),
    receivers=list(RECEIVERS),
    cal_modes=list(CAL_MODES),
    spacings=list(SPACINGS),
    degradation_ladder=DEGRADATION_LADDER,
    beta_bounds=[BETA_MIN, BETA_MAX],
    operating_point_spec=dict(
        amendment_source="rounds/R28/reviews/R28_S2_amendment_codex.md",
        a_ref_exact=f"{A_REF_NUM}/{A_REF_DEN}",
        a_ref=A_REF,
        eligibility_lo=A_ELIG_LO,
        eligibility_hi=A_ELIG_HI,
        confirm_max_shift_from_calib=A_SHIFT_MAX,
        tie_priority=["M1", "L3", "L2"],
    ),
    frozen_gate_spec=dict(
        H=FROZEN_H,
        w=FROZEN_W,
        primary_receiver="feature_avg",
        primary_cal_mode="subset_beta",
        primary_spacing="60",
    ),
    bootstrap_spec=dict(
        generator="PCG64",
        seed=BOOT_SEED,
        draws=BOOT_DRAWS,
        cluster="100_confirm_objects",
        quantile_method="linear",
        ci_levels=[0.025, 0.975],
        call_signature="np.random.Generator(np.random.PCG64(20261229)).integers(100, size=(20000, 100), dtype=np.int32)",
    ),
    resource_limits=dict(
        cumulative_caps_s=CAPS,
        teardown_margin_s=TEARDOWN_MARGIN_S,
        peak_allocated_gib_cap=MAX_VRAM_GIB,
        peak_reserved_gib_cap=MAX_VRAM_GIB,
        memory_fraction_cap=MEMORY_FRACTION_CAP,
        batch_size=BATCH_SIZE,
    ),
    r26_administrative_closures=R26_ADMIN_CLOSURES,
    stages={},
    compute_ledger=[],
)


def set_stop(stage_name, reason, verdict_override=None):
    if summary["verdict"] == "PENDING":
        summary["verdict"] = verdict_override or "KILL_STOP_IMPLEMENTATION"
        summary["tentative_outcome"] = summary["verdict"]
        summary["stop_stage"] = stage_name
        summary["stop_reason"] = reason


# =============================================================================
# Core Optical Degradation, DINOv2 Extraction, Calibration & Scoring (Exact R26/R24 Parity)
# =============================================================================
def gauss_blur_gpu(x, sigma):
    torch = STATE["torch"]
    F = STATE["F"]
    if sigma <= 0.0:
        return x.clone()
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
    """Exact inherited R24/R26 optical operator on canonical 128x128 grid."""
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
    """Extract L2-normalized DINOv2-wReg-B CLS embeddings (float32 numpy) with bounded BATCH_SIZE=128."""
    torch = STATE["torch"]
    F = STATE["F"]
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
            chunks.append(F.normalize(feat, p=2, dim=-1).cpu())
    return torch.cat(chunks, dim=0).numpy()


def fit_beta_bounded_gpu(score_tensors, y_t):
    """Strictly convex bounded NLL calibration on cal split ONLY: beta in [1e-4, 100.0], exact float64."""
    torch = STATE["torch"]
    brentq = STATE["brentq"]

    xs = [a - a.max(dim=1, keepdim=True).values for a in score_tensors]
    x = torch.cat(xs, dim=0)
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
        out = (BETA_MIN, True, False, g_lo, nll(BETA_MIN), "BOUND_LOWER")
        del xs, x, ys, idx
        return out
    g_hi = grad(BETA_MAX)
    if g_hi <= 0.0:
        out = (BETA_MAX, False, True, g_hi, nll(BETA_MAX), "BOUND_UPPER")
        del xs, x, ys, idx
        return out

    b = float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-13, rtol=1e-13))
    g_b = grad(b)
    nll_b = nll(b)
    del xs, x, ys, idx
    check(abs(g_b) <= 1e-8, f"Calibration stationarity error: {g_b}")
    check(math.isfinite(b) and BETA_MIN <= b <= BETA_MAX, f"Invalid beta: {b}")
    return (b, False, False, g_b, nll_b, "INTERIOR_CONVERGED")


def eval_scores_metrics_gpu(scores_by_mask, betas_by_size, n_real, y_t, return_frame_u=False):
    """Evaluate per-object utility (100, 8) in nats and per-mask top-1 accuracy (8,) in exact float64."""
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    idx_n = torch.arange(y_t.shape[0], device=y_t.device)
    u_obj = np.zeros((100, 8), dtype=np.float64)
    acc_mask = np.zeros(8, dtype=np.float64)
    u_frame = np.zeros((n_real, 100, 24, 8), dtype=np.float64) if return_frame_u else None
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
        frame_vals = (log100 + lp.reshape(n_real, 100, 24)).cpu().numpy()
        if return_frame_u:
            u_frame[:, :, :, m] = frame_vals
        u_obj[:, m] = frame_vals.mean(axis=(0, 2))
    if return_frame_u:
        return u_obj, acc_mask, u_frame
    return u_obj, acc_mask


def build_d_phase_cos_gpu(q_feats, g_feats):
    """Exact float64 24-phase cosine distance tensor (n_real, 100, 24, 100, 24) on GPU."""
    n_real, n_obj, n_pose, dim = q_feats.shape
    q_flat = q_feats.reshape(n_real * n_obj * n_pose, dim)
    g_flat = g_feats.reshape(n_obj * 24, dim)
    dist = 1.0 - (q_flat @ g_flat.T)
    return dist.reshape(n_real, n_obj, n_pose, n_obj, 24)


def shared_pose_scores_from_dphase(d_phase, spacing, g_shift_override=None, masks=(1, 2, 3, 4, 5, 6, 7)):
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
    del views
    return out


def indep_pose_scores_from_dphase(d_phase, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, _, _ = d_phase.shape
    d_min = d_phase.min(dim=4).values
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
    del views, d_min
    return out


def alt_pool_scores_from_single_cp(sc_cp, beta1, masks=(1, 2, 3, 4, 5, 6, 7)):
    """
    Build log_opinion_pool and late_probability raw subset log-scores from calibrated
    single-view gallery24 scores sc_cp[4, 2, 1] * beta1 (exact R24 definitions).
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    single_logp = []
    for m_s in (4, 2, 1):
        lg = sc_cp[m_s] * beta1
        single_logp.append(lg - torch.logsumexp(lg, dim=1, keepdim=True))

    sc_logpool = {}
    sc_late = {}
    for m in masks:
        active = np.flatnonzero(M[m])
        k = len(active)
        if k == 1:
            sc_logpool[m] = single_logp[active[0]]
            sc_late[m] = single_logp[active[0]]
        else:
            lp_sum = single_logp[active[0]]
            for j in active[1:]:
                lp_sum = lp_sum + single_logp[j]
            sc_logpool[m] = lp_sum / float(k)
            sc_late[m] = torch.logsumexp(
                torch.stack([single_logp[j] for j in active], dim=0), dim=0
            ) - math.log(float(k))
    del single_logp
    return sc_logpool, sc_late


def feature_avg_scores_gpu(q_feats, g_feats, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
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
    del views
    return out


def summarize_utility_vector(u_obj):
    np = STATE["np"]
    P = STATE["P"]
    SIGNS = STATE["SIGNS"]

    mean_u = u_obj.mean(axis=0)
    singles = mean_u[[1, 2, 4]]
    single_range = float(np.ptp(singles))
    check(single_range <= 1e-10, f"Single-view symmetry violation: {single_range}")

    u1 = float(singles.mean())
    u2_adj_nats = float(0.5 * (mean_u[6] + mean_u[3]))
    u2_wide_nats = float(mean_u[5])
    u2 = float(mean_u[[3, 5, 6]].mean())
    u3 = float(mean_u[7])
    el_raw, eh_raw = (P @ mean_u).tolist()
    raw_k3 = float(mean_u @ SIGNS)
    raw_id_err = abs((eh_raw - el_raw) - 0.0625 * raw_k3)
    check(raw_id_err <= 1e-10, f"Raw Law 22 identity error: {raw_id_err}")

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
        check(id_err <= 1e-10, f"Normalized Law 22 identity error: {id_err}")
        check(k3_err <= 1e-10, f"kappa3 = 1 - 2g2 + g3 error: {k3_err}")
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
# Frozen ALOI Image Loading & Preprocessing (+24/+24 black pad -> 128x128 bicubic)
# =============================================================================
def verify_aloi_rank_split(manifest_obj_ids, rank_start, rank_end):
    """Independently verify deterministic S1 SHA-256('R28-ALOI-v1/<4-digit-id>') split assignment."""
    ranked = sorted(
        (hashlib.sha256(f"R28-ALOI-v1/{i:04d}".encode("ascii")).hexdigest(), i)
        for i in range(1, 1001)
    )
    expected_ids = [i for _, i in ranked[rank_start:rank_end]]
    check(list(manifest_obj_ids) == expected_ids, f"Split rank [{rank_start}:{rank_end}] mismatch vs SHA-256 rule")


def load_and_verify_aloi_split(manifest_path, expected_manifest_sha, expected_split_name, expected_prefix, rank_start, rank_end):
    """
    Strictly guarded loader:
      - Verifies manifest SHA-256 and deterministic rank assignment
      - Reads every single one of the 7,200 PNGs ONCE, verifying no symlinks/traversal,
        exact byte length, and exact file SHA-256
      - Applies frozen preprocessing: 192x144 -> +24px top/bottom black pad -> 192x192 ->
        antialias bicubic resize to canonical 128x128 COIL grid
    """
    np = STATE["np"]
    Image = STATE["Image"]

    m_path = guard_path(manifest_path, event=f"open_manifest_{expected_split_name}")
    m_sha = sha256_file(m_path)
    log_access(f"verify_manifest_{expected_split_name}", m_path, extra=dict(sha256=m_sha))
    check(m_sha == expected_manifest_sha, f"{expected_split_name} manifest SHA mismatch: {m_sha}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    check(manifest["split_name"] == expected_split_name, f"Unexpected split_name: {manifest['split_name']}")
    check(
        (manifest["n_objects"], manifest["n_views_per_object"], manifest["n_images"]) == (100, 72, 7200),
        f"Unexpected split counts in {expected_split_name}",
    )
    prov = manifest["provenance"]
    check(prov["expected_bytes"] == EXPECTED_ARCHIVE_BYTES, "Archive expected_bytes mismatch")
    check(prov["verified_bytes"] == EXPECTED_ARCHIVE_BYTES, "Archive verified_bytes mismatch")
    check(prov["locked_holdouts_touched"] == 0, "Locked holdouts touched != 0")
    check(prov["reserved_extracted_images"] == 0, "Reserved extracted images != 0")
    check(prov["reserved_objects_count"] == 800, "Reserved object count != 800")
    check(prov["coil100_overlap"] == 0, "COIL-100 overlap != 0")

    obj_ids = manifest["object_ids_ordered"]
    verify_aloi_rank_split(obj_ids, rank_start, rank_end)

    split_dir = guard_path(ALOI_EXTRACTED / expected_prefix, event=f"open_split_dir_{expected_split_name}")
    check(split_dir.is_dir() and not split_dir.is_symlink(), f"Invalid split dir: {split_dir}")
    log_access(f"scan_split_images_{expected_split_name}", split_dir, extra=dict(expected_images=7200))

    imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    raw_samples_144 = []
    seen_grid = set()
    t0 = time.perf_counter()

    for idx_e, entry in enumerate(manifest["images"]):
        rel = entry["rel_path"]
        check(
            rel.startswith(f"{expected_prefix}/") and ".." not in rel and not rel.startswith("/"),
            f"Invalid rel_path: {rel}",
        )
        fpath = ALOI_EXTRACTED / rel
        check(not fpath.is_symlink(), f"Symlink rejected: {fpath}")
        raw = fpath.read_bytes()
        check(len(raw) == entry["bytes"], f"Byte length mismatch for {rel}: {len(raw)} vs {entry['bytes']}")
        fsha = hashlib.sha256(raw).hexdigest()
        check(fsha == entry["file_sha256"], f"File SHA-256 mismatch for {rel}")

        c_idx = int(entry["class_idx"])
        v_idx = int(entry["view_idx"])
        check(0 <= c_idx < 100 and 0 <= v_idx < 72, f"Out-of-range class/view: {c_idx}, {v_idx}")
        check(int(entry["angle_deg"]) == v_idx * 5, f"Angle/view mismatch: {entry}")
        check(int(entry["object_id"]) == int(obj_ids[c_idx]), f"Object ID/class_idx mismatch: {entry}")
        key = (c_idx, v_idx)
        check(key not in seen_grid, f"Duplicate grid key: {key}")
        seen_grid.add(key)

        with Image.open(io.BytesIO(raw)) as im:
            check(im.size == (192, 144) and im.mode == "RGB", f"Unexpected image format for {rel}: {im.size}, {im.mode}")
            arr_144 = np.asarray(im, dtype=np.uint8)
        if len(raw_samples_144) < 8 and v_idx == 2:
            raw_samples_144.append(arr_144.copy())

        padded = np.zeros((192, 192, 3), dtype=np.uint8)
        padded[24:168, :, :] = arr_144
        im_128 = Image.fromarray(padded, mode="RGB").resize((128, 128), Image.Resampling.BICUBIC)
        imgs_128[c_idx, v_idx] = np.asarray(im_128, dtype=np.uint8)

    check(len(seen_grid) == 7200, f"Incomplete 100x72 grid: {len(seen_grid)}")
    dt = time.perf_counter() - t0
    log_access(
        f"verified_all_images_{expected_split_name}",
        split_dir,
        extra=dict(images_verified=7200, elapsed_s=round(dt, 4)),
    )
    return manifest, imgs_128, raw_samples_144, dt


# =============================================================================
# S1 — FREEZE, PHYSICAL SEPARATION, INTEGRITY & EQUIVALENCE (Cap: 60.000 s)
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
    check(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "1", f"Must run on CUDA_VISIBLE_DEVICES=1, got {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1", "Offline env vars missing")
    pools = threadpool_info()
    check(all(p["num_threads"] == 1 for p in pools), f"Multithreaded BLAS/OMP: {pools}")
    torch.set_num_threads(1)

    # Initialize CUDA & impose conservative per-process memory fraction (< 16.0 GiB) immediately
    check(torch.cuda.is_available(), "CUDA GPU not available")
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION_CAP, device=0)
    sample_and_assert_vram("S1_cuda_init")

    # Verify firewall blocks pre-S2 CONFIRM access without opening CONFIRM
    confirm_blocked = False
    try:
        guard_path(CONFIRM_MANIFEST_PATH, event="firewall_selftest_confirm")
    except FirewallViolationError:
        confirm_blocked = True
    check(confirm_blocked, "Pre-S2 CONFIRM firewall guard failed!")

    # Verify DINOv2-wReg-B checkpoint SHA-256
    safetensors_path = DINO_CKPT / "model.safetensors"
    dino_sha = sha256_file(safetensors_path)
    log_access("verify_dinov2_ckpt", safetensors_path, extra=dict(sha256=dino_sha))
    check(dino_sha == EXPECTED_DINO_SHA256, f"DINOv2 safetensors SHA mismatch: {dino_sha}")
    dino_config_sha = sha256_file(DINO_CKPT / "config.json")
    dino_preproc_sha = sha256_file(DINO_CKPT / "preprocessor_config.json")

    # Verify ALOI-CALIB manifest SHA-256, all 7,200 manifest entries, SHA-256 rank rule, and stratified 100-object sample SHA-256s
    m_path = guard_path(CALIB_MANIFEST_PATH, event="open_manifest_ALOI-CALIB")
    m_sha = sha256_file(m_path)
    log_access("verify_manifest_ALOI-CALIB", m_path, extra=dict(sha256=m_sha))
    check(m_sha == EXPECTED_CALIB_MANIFEST_SHA256, f"ALOI-CALIB manifest SHA mismatch: {m_sha}")
    calib_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    check(calib_manifest["split_name"] == "ALOI-CALIB", "Unexpected CALIB split_name")
    check((calib_manifest["n_objects"], calib_manifest["n_views_per_object"], calib_manifest["n_images"]) == (100, 72, 7200), "Unexpected CALIB counts")
    prov = calib_manifest["provenance"]
    check(prov["expected_bytes"] == EXPECTED_ARCHIVE_BYTES and prov["verified_bytes"] == EXPECTED_ARCHIVE_BYTES, "Archive byte provenance mismatch")
    check(prov["locked_holdouts_touched"] == 0 and prov["reserved_extracted_images"] == 0 and prov["reserved_objects_count"] == 800 and prov["coil100_overlap"] == 0, "Firewall provenance check failed")
    verify_aloi_rank_split(calib_manifest["object_ids_ordered"], 0, 100)

    calib_dir = guard_path(ALOI_EXTRACTED / "ALOI_CALIB", event="verify_dir_ALOI-CALIB")
    check(calib_dir.is_dir() and not calib_dir.is_symlink(), "Invalid ALOI_CALIB dir")
    check(len(calib_manifest["images"]) == 7200, "Manifest image list len != 7200")

    # Verify 100 stratified CALIB files (1 per object, view_idx=2) in S1; full 7,200 SHA-256 verification runs on load at S2 start
    calib_raw_samples = []
    s1_verified_n = 0
    for entry in calib_manifest["images"]:
        if int(entry["view_idx"]) != 2:
            continue
        rel = entry["rel_path"]
        check(rel.startswith("ALOI_CALIB/") and ".." not in rel and not rel.startswith("/"), f"Invalid rel_path: {rel}")
        fpath = ALOI_EXTRACTED / rel
        check(not fpath.is_symlink(), f"Symlink rejected: {fpath}")
        raw = fpath.read_bytes()
        check(len(raw) == entry["bytes"], f"Byte mismatch for {rel}")
        check(hashlib.sha256(raw).hexdigest() == entry["file_sha256"], f"SHA-256 mismatch for {rel}")
        s1_verified_n += 1
        if len(calib_raw_samples) < 8:
            with Image.open(io.BytesIO(raw)) as im:
                check(im.size == (192, 144) and im.mode == "RGB", f"Unexpected image format: {im.size}, {im.mode}")
                calib_raw_samples.append(np.asarray(im, dtype=np.uint8).copy())
    check(s1_verified_n == 100 and len(calib_raw_samples) == 8, f"Expected 100 stratified CALIB checks, got {s1_verified_n}")
    log_access("s1_stratified_calib_verify", calib_dir, extra=dict(sample_images_verified=s1_verified_n, manifest_images_total=7200))
    STATE["calib_manifest"] = calib_manifest

    # Verify mod-3 split leakage freedom for 60 deg (j, j+12, j+24 mod 72) and 0 deg
    for j, d, cam in itertools.product(range(72), (0, 12), range(3)):
        check(((j + cam * d) % 72) % 3 == j % 3, "Mod-3 split leakage!")

    # Verify exact E/O channel PMFs and moments
    M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
    SIGNS = (-1.0) ** (3 - M.sum(1))
    W = np.arange(1, 101, dtype=np.float64) / 100.0
    STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])
    P = np.zeros((2, 8), dtype=np.float64)
    channel_info = {}
    for e, (label, mix) in enumerate((
        ("E", ((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0))),
        ("O", ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0))),
    )):
        for p_val, mass in mix:
            P[e] += mass * np.prod(np.where(M, p_val, 1.0 - p_val), axis=1)
        moments = P[e] @ STATS8
        check(abs(P[e].sum() - 1.0) <= 1e-12, f"Channel {label} mass != 1")
        check(
            np.all(np.abs(moments - np.array([0.5, 0.5, 0.5, 0.375, 0.375, 0.375])) <= 1e-12),
            f"Channel {label} 1st/2nd moment mismatch: {moments}",
        )
        expected_m3 = 0.28125 if e == 0 else 0.34375
        check(abs(float(P[e, 7]) - expected_m3) <= 1e-12, f"Channel {label} 3rd moment mismatch")
        channel_info[label] = dict(
            pmf=P[e].tolist(),
            single_pair_moments=moments.tolist(),
            triple_moment=float(P[e, 7]),
        )
    STATE.update(M=M, SIGNS=SIGNS, W=W, STATS8=STATS8, P=P)

    # Load frozen DINOv2-wReg-B locally
    proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().cuda()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    STATE.update(dino=dino, mean_t=mean_t, std_t=std_t)
    sample_and_assert_vram("S1_model_load")

    # Exact preprocessing equivalence check (192x144 -> +24/+24 pad 192x192 -> antialias bicubic 128x128 -> optical op -> DINOv2 vs AutoImageProcessor)
    def _equiv_and_bench():
        pils_128 = []
        pad_192_list = []
        for arr_144 in calib_raw_samples:
            pad = np.zeros((192, 192, 3), dtype=np.uint8)
            pad[24:168, :, :] = arr_144
            pad_192_list.append(pad)
            pils_128.append(Image.fromarray(pad, mode="RGB").resize((128, 128), Image.Resampling.BICUBIC))

        # 1. Clean: PIL 128 -> AutoImageProcessor (FP32) vs PIL 128 -> GPU bicubic/crop (BF16) vs GPU 192->128 antialias -> GPU (BF16)
        inp_clean_ref = proc(images=pils_128, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            ref_clean = F.normalize(dino(pixel_values=inp_clean_ref).last_hidden_state[:, 0].float(), p=2, dim=-1)

        arr_clean_pil = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in pils_128])
        x_clean_pil = torch.from_numpy(arr_clean_pil).permute(0, 3, 1, 2).cuda()
        r_clean_pil = F.interpolate(x_clean_pil, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        r_clean_pil = (r_clean_pil[:, :, 16:240, 16:240] - mean_t) / std_t
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gpu_clean_pil = F.normalize(dino(pixel_values=r_clean_pil).last_hidden_state[:, 0].float(), p=2, dim=-1)

        arr_pad_192 = np.stack([p.astype(np.float32) / 255.0 for p in pad_192_list])
        x_192 = torch.from_numpy(arr_pad_192).permute(0, 3, 1, 2).cuda()
        x_clean_gpu128 = F.interpolate(x_192, size=(128, 128), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        grid128_mad = float((x_clean_pil - x_clean_gpu128).abs().mean().item())
        r_clean_gpu128 = F.interpolate(x_clean_gpu128, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        r_clean_gpu128 = (r_clean_gpu128[:, :, 16:240, 16:240] - mean_t) / std_t
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gpu_clean_gpu128 = F.normalize(dino(pixel_values=r_clean_gpu128).last_hidden_state[:, 0].float(), p=2, dim=-1)

        cos_clean_pil_vs_proc = (ref_clean * gpu_clean_pil).sum(dim=-1)
        cos_clean_gpu128_vs_proc = (ref_clean * gpu_clean_gpu128).sum(dim=-1)
        cos_clean_pil_vs_gpu128 = (gpu_clean_pil * gpu_clean_gpu128).sum(dim=-1)

        # 2. Degraded M1 check
        m1_cfg = DEGRADATION_LADDER["M1"]
        gen_eq = torch.Generator(device="cuda").manual_seed(2401 * 100 + 2)
        x_deg = degrade_images_gpu(x_clean_pil, m1_cfg["blur_sigma"], m1_cfg["cutout"], m1_cfg["noise_sigma"], gen_eq)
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

        check(float(cos_clean_pil_vs_proc.min().item()) >= 0.995, f"Clean equiv failed: {cos_clean_pil_vs_proc.min().item()}")
        check(float(cos_clean_gpu128_vs_proc.min().item()) >= 0.995, f"Clean GPU-128 equiv failed: {cos_clean_gpu128_vs_proc.min().item()}")
        check(float(cos_clean_pil_vs_gpu128.min().item()) >= 0.998, f"PIL vs GPU 128 grid equiv failed: {cos_clean_pil_vs_gpu128.min().item()}")
        check(float(cos_deg_pil.min().item()) >= 0.995, f"Degraded M1 PIL equiv failed: {cos_deg_pil.min().item()}")
        check(float(cos_deg_f32.min().item()) >= 0.995, f"Degraded M1 FP32 equiv failed: {cos_deg_f32.min().item()}")

        # Warmup + 1,000-image throughput benchmark at BATCH_SIZE=128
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

        res = dict(
            grid128_pil_vs_gpu_mad=grid128_mad,
            clean_pil_vs_autoprocessor_min_cos=float(cos_clean_pil_vs_proc.min().item()),
            clean_pil_vs_autoprocessor_mean_cos=float(cos_clean_pil_vs_proc.mean().item()),
            clean_gpu128_vs_autoprocessor_min_cos=float(cos_clean_gpu128_vs_proc.min().item()),
            clean_pil_vs_gpu128_min_cos=float(cos_clean_pil_vs_gpu128.min().item()),
            degraded_m1_pil_vs_gpu_min_cos=float(cos_deg_pil.min().item()),
            degraded_m1_pil_vs_gpu_mean_cos=float(cos_deg_pil.mean().item()),
            degraded_m1_f32_vs_gpu_min_cos=float(cos_deg_f32.min().item()),
            degraded_m1_f32_vs_gpu_mean_cos=float(cos_deg_f32.mean().item()),
            bench_dt=dt,
        )
        del dummy_128, inp_clean_ref, x_clean_pil, r_clean_pil, x_192, x_clean_gpu128, r_clean_gpu128
        del x_deg, r_deg, inp_deg_pil, inp_deg_f32
        return res

    eq_res = gtimer.add(_equiv_and_bench, tag="S1_equiv_bench")
    ips = 1000.0 / eq_res["bench_dt"]
    STATE["bench_ips"] = ips

    info.update(
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=Image.__version__,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu_device=torch.cuda.get_device_name(0),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        thread_pools=[(p["internal_api"], p["num_threads"]) for p in pools],
        script_sha256=sha256_file(__file__),
        calib_manifest_sha256=EXPECTED_CALIB_MANIFEST_SHA256,
        calib_manifest_image_count=7200,
        calib_s1_stratified_sha256_verified=s1_verified_n,
        calib_provenance=calib_manifest["provenance"],
        dinov2_safetensors_sha256=dino_sha,
        dinov2_config_sha256=dino_config_sha,
        dinov2_preprocessor_sha256=dino_preproc_sha,
        firewall_confirm_pre_s2_blocked=confirm_blocked,
        channel_verification=channel_info,
        preprocessing_equivalence=eq_res,
        gpu_benchmark=dict(
            bench_images=1000,
            batch_size=BATCH_SIZE,
            elapsed_s=eq_res["bench_dt"],
            throughput_img_per_s=ips,
        ),
        r26_administrative_closures=R26_ADMIN_CLOSURES,
    )


# =============================================================================
# S2 — ALOI-CALIB OPERATING-POINT LOCK (Cap: 180.000 s, CALIB ONLY!)
# =============================================================================
def run_s2(info, gtimer):
    np = STATE["np"]
    torch = STATE["torch"]

    # Load and verify 100% of all 7,200 ALOI-CALIB image SHA-256s + frozen +24/+24 black pad -> 128x128 bicubic
    _, calib_imgs_128, _, calib_load_s = load_and_verify_aloi_split(
        CALIB_MANIFEST_PATH,
        EXPECTED_CALIB_MANIFEST_SHA256,
        expected_split_name="ALOI-CALIB",
        expected_prefix="ALOI_CALIB",
        rank_start=0,
        rank_end=100,
    )

    def _split_tensor(offset):
        arr = calib_imgs_128[:, offset::3, :, :, :]
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 1, 4, 2, 3)
        return t.reshape(2400, 3, 128, 128).cuda().float() / 255.0

    gal_t = gtimer.add(lambda: _split_tensor(0), tag="S2_gal_to_gpu")
    gal_dino = gtimer.add(lambda: extract_dino_gpu(gal_t).reshape(100, 24, 768), tag="S2_gal_extract")
    del gal_t
    cal_t = gtimer.add(lambda: _split_tensor(1), tag="S2_cal_to_gpu")
    eval_t = gtimer.add(lambda: _split_tensor(2), tag="S2_eval_to_gpu")
    del calib_imgs_128

    gf_t = torch.from_numpy(gal_dino.astype(np.float64)).cuda()
    y_np = np.tile(np.repeat(np.arange(100), 24), N_REAL)
    y_t = torch.from_numpy(y_np).long().cuda()
    idx_n = torch.arange(y_t.shape[0], device="cuda")

    calib_level_records = {}
    t_s2_ext0 = time.perf_counter()

    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        slot = cfg["seed_slot"]
        seed_accs = []
        seed_betas1 = []
        for seed in SEEDS:
            est_seed_s = (N_REAL * 4800) / max(STATE["bench_ips"], 500.0) + 1.0
            assert_time_budget("S2", est_unit_s=est_seed_s, tag=f"S2_{lvl}_{seed}")

            gen_cal = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 1)
            gen_eval = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 2)

            cal_list, eval_list = [], []
            for _r in range(N_REAL):
                dc_img = gtimer.add(
                    lambda: degrade_images_gpu(cal_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_cal),
                    tag=f"S2_deg_cal_{lvl}_{seed}",
                )
                cal_list.append(gtimer.add(lambda img=dc_img: extract_dino_gpu(img).reshape(100, 24, 768), tag=f"S2_ext_cal_{lvl}_{seed}"))
                del dc_img

                de_img = gtimer.add(
                    lambda: degrade_images_gpu(eval_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_eval),
                    tag=f"S2_deg_eval_{lvl}_{seed}",
                )
                eval_list.append(gtimer.add(lambda img=de_img: extract_dino_gpu(img).reshape(100, 24, 768), tag=f"S2_ext_eval_{lvl}_{seed}"))
                del de_img

            cal_d = np.stack(cal_list, axis=0)
            eval_d = np.stack(eval_list, axis=0)

            def _eval_s2_acc1():
                qc_t = torch.from_numpy(cal_d.astype(np.float64)).cuda()
                qe_t = torch.from_numpy(eval_d.astype(np.float64)).cuda()
                # Strictly single-view feature_avg, subset_beta, 60 deg (NO fusion gains, NO kappa3, NO decomp!)
                sc_cal_1 = feature_avg_scores_gpu(qc_t, gf_t, "60", masks=(1, 2, 4))
                b1_info = fit_beta_bounded_gpu([sc_cal_1[m] for m in (1, 2, 4)], y_t)
                b1 = b1_info[0]
                sc_eval_1 = feature_avg_scores_gpu(qe_t, gf_t, "60", masks=(1, 2, 4))
                accs_raw = []
                accs_scaled = []
                for m in (1, 2, 4):
                    a = sc_eval_1[m]
                    rm = a.max(dim=1, keepdim=True).values
                    im = a == rm
                    accs_raw.append(float(torch.where(im[idx_n, y_t], 1.0 / im.sum(dim=1).double(), 0.0).mean().item()))
                    lg = a * b1
                    rm2 = lg.max(dim=1, keepdim=True).values
                    im2 = lg == rm2
                    accs_scaled.append(float(torch.where(im2[idx_n, y_t], 1.0 / im2.sum(dim=1).double(), 0.0).mean().item()))
                del qc_t, qe_t, sc_cal_1, sc_eval_1
                return accs_raw, accs_scaled, b1_info

            accs_raw, accs_scaled, b1_info = gtimer.add(_eval_s2_acc1, tag=f"S2_acc1_{lvl}_{seed}")
            check(max(abs(a - b) for a, b in zip(accs_raw, accs_scaled)) == 0.0, "Positive beta1 changed Acc1!")
            check(float(np.ptp(accs_raw)) <= 1e-12, f"Singleton mask Acc1 mismatch: {accs_raw}")
            seed_accs.append(float(np.mean(accs_raw)))
            seed_betas1.append(b1_info[0])

        a_lvl = float(np.mean(seed_accs))
        abs_diff = abs(a_lvl - A_REF)
        eligible = (A_ELIG_LO <= a_lvl <= A_ELIG_HI)
        calib_level_records[lvl] = dict(
            level=lvl,
            seed_acc1=seed_accs,
            seed_beta1=seed_betas1,
            acc1_5seed_mean=a_lvl,
            abs_diff_from_a_ref=abs_diff,
            eligible=eligible,
            tie_priority=TIE_PRIORITY[lvl],
        )

    s2_ext_s = time.perf_counter() - t_s2_ext0
    del cal_t, eval_t, gf_t, y_t, idx_n, gal_dino
    torch.cuda.empty_cache()
    sample_and_assert_vram("S2_cleanup")

    # Apply binding R28_S2_amendment_codex.md selection rule (unrounded, Acc1 ONLY!)
    eligible_levels = [lvl for lvl in LEVELS if calib_level_records[lvl]["eligible"]]
    if not eligible_levels:
        info.update(
            calib_levels=calib_level_records,
            eligible_levels=[],
            locked_primary_level=None,
            confirm_unlocked=False,
        )
        raise OperatingPointUnresolvedError(
            f"OPERATING_POINT_UNRESOLVED: No level in [3307/36000={A_ELIG_LO:.6f}, 8707/36000={A_ELIG_HI:.6f}]. "
            + ", ".join(f"{l}={calib_level_records[l]['acc1_5seed_mean']:.6f}" for l in LEVELS)
        )

    eligible_levels.sort(key=lambda l: (calib_level_records[l]["abs_diff_from_a_ref"], TIE_PRIORITY[l]))
    primary_level = eligible_levels[0]

    # Bounded runtime forecast for S3-S5 BEFORE unlocking CONFIRM
    now_e = elapsed_mono()
    forecast_s3_s = round(calib_load_s + s2_ext_s + 22.0, 2)
    forecast_s4_s = 28.0
    forecast_s5_s = 28.0
    forecast_cum_s3 = round(now_e + forecast_s3_s, 2)
    forecast_cum_s4 = round(forecast_cum_s3 + forecast_s4_s, 2)
    forecast_cum_s5 = round(forecast_cum_s4 + forecast_s5_s, 2)
    forecast_ok = (
        forecast_cum_s3 <= CAPS["S3"]
        and forecast_cum_s4 <= CAPS["S4"]
        and forecast_cum_s5 <= (CAPS["S5"] - TEARDOWN_MARGIN_S)
    )
    forecast = dict(
        elapsed_at_s2_end_s=round(now_e, 3),
        s2_extraction_and_acc1_s=round(s2_ext_s, 3),
        forecast_s3_duration_s=forecast_s3_s,
        forecast_s4_duration_s=forecast_s4_s,
        forecast_s5_duration_s=forecast_s5_s,
        forecast_cum_s3_s=forecast_cum_s3,
        forecast_cum_s4_s=forecast_cum_s4,
        forecast_cum_s5_s=forecast_cum_s5,
        cap_s3_s=CAPS["S3"],
        cap_s4_s=CAPS["S4"],
        cap_s5_excl_teardown_s=CAPS["S5"] - TEARDOWN_MARGIN_S,
        forecast_fits_all_caps=forecast_ok,
    )
    if not forecast_ok:
        info.update(calib_levels=calib_level_records, runtime_forecast=forecast, confirm_unlocked=False)
        raise OperatingPointUnresolvedError(f"OPERATING_POINT_UNRESOLVED: Remaining forecast exceeds caps: {forecast}")

    STATE["locked_primary_level"] = primary_level
    STATE["calib_level_records"] = calib_level_records
    STATE["s2_ext_s"] = s2_ext_s
    summary["locked_primary_level"] = primary_level
    summary["calib_primary_acc1"] = calib_level_records[primary_level]["acc1_5seed_mean"]

    info.update(
        a_ref=A_REF,
        eligibility_band=[A_ELIG_LO, A_ELIG_HI],
        calib_images_full_sha256_verified=7200,
        calib_load_and_preprocess_s=round(calib_load_s, 4),
        calib_levels=calib_level_records,
        eligible_levels=eligible_levels,
        locked_primary_level=primary_level,
        calib_primary_acc1=calib_level_records[primary_level]["acc1_5seed_mean"],
        runtime_forecast=forecast,
        confirm_unlocked_after_s2_pass=True,
    )


# =============================================================================
# S3 — FROZEN ALOI-CONFIRM FULL MATRIX EVALUATION (Cap: 435.000 s)
# =============================================================================
def evaluate_confirm_config(level, seed, q_cal_np, q_eval_np, gal_np, gtimer, beta_records, primary_raw_store):
    """
    Evaluate ALL 6 receivers x 2 beta rules x 3 spacings on ALOI-CONFIRM for one (level, seed).
    Verifies 0_D fixed-beta feature_avg prediction idempotence (max_diff == 0) and wrong_pose misalignment.
    Captures lossless float64 raw calibration & evaluation score tensors for the locked primary level.
    """
    torch = STATE["torch"]
    np = STATE["np"]
    is_primary = (level == STATE["locked_primary_level"])

    y_np = np.tile(np.repeat(np.arange(100), 24), N_REAL)

    def _prep():
        qc = torch.from_numpy(q_cal_np.astype(np.float64)).cuda()
        qe = torch.from_numpy(q_eval_np.astype(np.float64)).cuda()
        gf = torch.from_numpy(gal_np.astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_np).long().cuda()
        d_cal = build_d_phase_cos_gpu(qc, gf)
        d_eval = build_d_phase_cos_gpu(qe, gf)
        return qc, qe, gf, y_t, d_cal, d_eval

    qc_t, qe_t, gf_t, y_t, d_cal, d_eval = gtimer.add(_prep, tag=f"S3_prep_{level}_{seed}")

    results = {}
    beta1_cache = {}
    idempotence_check = {}
    wrong_pose_check = {}

    def _fit_and_eval_rx(rx_name, sp, sc_cal, sc_eval, rx_group, is_alt_pool=False, underlying_b1=None):
        if is_alt_pool:
            # Exact R24: fixed_beta1 uses outer gamma=1.0 on already-beta1-calibrated single-view log-probs
            # subset_beta fits outer gamma_{|S|} in [1e-4, 100.0] on cal split
            g1_info = fit_beta_bounded_gpu([sc_cal[m] for m in (1, 2, 4)], y_t)
            g2_info = fit_beta_bounded_gpu([sc_cal[m] for m in (3, 5, 6)], y_t)
            g3_info = fit_beta_bounded_gpu([sc_cal[7]], y_t)
            betas_fixed = {1: 1.0, 2: 1.0, 3: 1.0}
            betas_subset = {1: g1_info[0], 2: g2_info[0], 3: g3_info[0]}

            # Record fixed_beta1 (gamma=1.0, underlying singleton beta1) + subset_beta (gamma_1, gamma_2, gamma_3)
            # Compute exact cal NLL & grad at gamma=1.0 for fixed_beta1
            idx_n = torch.arange(y_t.shape[0], device=y_t.device)
            a1 = sc_cal[4]
            p1 = torch.softmax(a1, dim=1)
            g_at_1 = float(((p1 * a1).sum(dim=1) - a1[idx_n, y_t]).mean().item())
            nll_at_1 = float(-(a1[idx_n, y_t] - torch.logsumexp(a1, dim=1)).mean().item())
            beta_records.append(dict(
                scope="confirm_factorial", level=level, seed=seed, receiver=rx_name,
                cal_mode="fixed_beta1", spacing=sp, subset_size=1,
                beta=1.0, underlying_beta1=underlying_b1,
                hit_lower_bound=False, hit_upper_bound=False,
                grad_at_beta=g_at_1, cal_nll=nll_at_1, status="FIXED_OUTER_GAMMA_1",
            ))
            for sz, bi in ((1, g1_info), (2, g2_info), (3, g3_info)):
                beta_records.append(dict(
                    scope="confirm_factorial", level=level, seed=seed, receiver=rx_name,
                    cal_mode="subset_beta", spacing=sp, subset_size=sz,
                    beta=bi[0], underlying_beta1=underlying_b1,
                    hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                    grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                ))
        else:
            if rx_group in beta1_cache:
                b1_info = beta1_cache[rx_group]
                if sp == "60" and rx_name in ("wrong_pose", "indep_pose"):
                    b1_chk = fit_beta_bounded_gpu([sc_cal[m] for m in (1, 2, 4)], y_t)
                    check(abs(b1_chk[0] - b1_info[0]) <= 1e-11, f"Singleton beta mismatch {rx_name}")
            else:
                b1_info = fit_beta_bounded_gpu([sc_cal[m] for m in (1, 2, 4)], y_t)
                beta1_cache[rx_group] = b1_info

            b1 = b1_info[0]
            betas_fixed = {1: b1, 2: b1, 3: b1}
            b2_info = fit_beta_bounded_gpu([sc_cal[m] for m in (3, 5, 6)], y_t)
            b3_info = fit_beta_bounded_gpu([sc_cal[7]], y_t)
            betas_subset = {1: b1, 2: b2_info[0], 3: b3_info[0]}

            beta_records.append(dict(
                scope="confirm_factorial", level=level, seed=seed, receiver=rx_name,
                cal_mode="fixed_beta1", spacing=sp, subset_size=1,
                beta=b1_info[0], underlying_beta1=b1_info[0],
                hit_lower_bound=b1_info[1], hit_upper_bound=b1_info[2],
                grad_at_beta=b1_info[3], cal_nll=b1_info[4], status=b1_info[5],
            ))
            for sz, bi in ((1, b1_info), (2, b2_info), (3, b3_info)):
                beta_records.append(dict(
                    scope="confirm_factorial", level=level, seed=seed, receiver=rx_name,
                    cal_mode="subset_beta", spacing=sp, subset_size=sz,
                    beta=bi[0], underlying_beta1=b1_info[0],
                    hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                    grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                ))

        out_pair = {}
        for cm, bmap in (("fixed_beta1", betas_fixed), ("subset_beta", betas_subset)):
            cu, ca = eval_scores_metrics_gpu(sc_cal, bmap, N_REAL, y_t)
            du, da = eval_scores_metrics_gpu(sc_eval, bmap, N_REAL, y_t)
            out_pair[cm] = (cu, ca, du, da, bmap)
        return out_pair

    for sp in SPACINGS:
        def _eval_sp(sp=sp):
            # 1. feature_avg
            sc_c_fa = feature_avg_scores_gpu(qc_t, gf_t, sp)
            sc_e_fa = feature_avg_scores_gpu(qe_t, gf_t, sp)
            pack_fa = _fit_and_eval_rx("feature_avg", sp, sc_c_fa, sc_e_fa, "proto")

            # Verify 0_D fixed-beta feature_avg preserves singleton predictions across EVERY nonempty subset
            if sp == "0_D":
                b1_fa = pack_fa["fixed_beta1"][4][1]
                ref_pred = (sc_e_fa[4] * b1_fa).argmax(dim=1)
                max_pred_diff = 0
                max_score_diff = 0.0
                for m in range(1, 8):
                    p_m = (sc_e_fa[m] * b1_fa).argmax(dim=1)
                    max_pred_diff = max(max_pred_diff, int((p_m != ref_pred).sum().item()))
                    max_score_diff = max(max_score_diff, float((sc_e_fa[m] - sc_e_fa[4]).abs().max().item()))
                check(max_pred_diff == 0, f"0_D feature_avg prediction diff != 0: {max_pred_diff}")
                check(max_score_diff <= 1e-13, f"0_D feature_avg score diff too large: {max_score_diff}")
                idempotence_check["fa_0D_max_pred_diff"] = max_pred_diff
                idempotence_check["fa_0D_max_score_diff"] = max_score_diff

            # Capture lossless primary raw logits for feature_avg
            if is_primary and sp == "60":
                for mk in (4, 6, 5, 7):
                    primary_raw_store[f"fa_cal_m{mk}"].append(sc_c_fa[mk].cpu().numpy())
                    primary_raw_store[f"fa_eval_m{mk}"].append(sc_e_fa[mk].cpu().numpy())
            elif is_primary and sp == "0_I":
                for mk in (6, 7):
                    primary_raw_store[f"fa_0I_cal_m{mk}"].append(sc_c_fa[mk].cpu().numpy())
                    primary_raw_store[f"fa_0I_eval_m{mk}"].append(sc_e_fa[mk].cpu().numpy())
            del sc_c_fa, sc_e_fa

            # 2. common_pose
            sc_c_cp = shared_pose_scores_from_dphase(d_cal, sp, None)
            sc_e_cp = shared_pose_scores_from_dphase(d_eval, sp, None)
            pack_cp = _fit_and_eval_rx("common_pose", sp, sc_c_cp, sc_e_cp, "gallery24")
            b1_g24 = beta1_cache["gallery24"][0]

            if is_primary and sp == "60":
                for mk in (4, 6, 5, 7):
                    primary_raw_store[f"cp_cal_m{mk}"].append(sc_c_cp[mk].cpu().numpy())
                    primary_raw_store[f"cp_eval_m{mk}"].append(sc_e_cp[mk].cpu().numpy())
            elif is_primary and sp == "0_I":
                for mk in (6, 7):
                    primary_raw_store[f"cp_0I_cal_m{mk}"].append(sc_c_cp[mk].cpu().numpy())
                    primary_raw_store[f"cp_0I_eval_m{mk}"].append(sc_e_cp[mk].cpu().numpy())

            # 3. wrong_pose (genuine relative-angle misalignment (0,12,6) at 60 deg)
            if sp == "60":
                sc_c_wp = shared_pose_scores_from_dphase(d_cal, sp, WRONG_POSE_G_SHIFT_60)
                sc_e_wp = shared_pose_scores_from_dphase(d_eval, sp, WRONG_POSE_G_SHIFT_60)
                wp_cp_m7_diff = float((sc_e_wp[7] - sc_e_cp[7]).abs().max().item())
                wp_cp_m7_mean_diff = float((sc_e_wp[7] - sc_e_cp[7]).abs().mean().item())
                check(wp_cp_m7_diff > 1e-3, f"wrong_pose not genuinely misaligned vs common_pose: {wp_cp_m7_diff}")
                wrong_pose_check["wp_vs_cp_60_m7_max_abs_diff"] = wp_cp_m7_diff
                wrong_pose_check["wp_vs_cp_60_m7_mean_abs_diff"] = wp_cp_m7_mean_diff
                pack_wp = _fit_and_eval_rx("wrong_pose", sp, sc_c_wp, sc_e_wp, "gallery24")
                if is_primary:
                    for mk in (3, 5, 6, 7):
                        primary_raw_store[f"wp_cal_m{mk}"].append(sc_c_wp[mk].cpu().numpy())
                        primary_raw_store[f"wp_eval_m{mk}"].append(sc_e_wp[mk].cpu().numpy())
                del sc_c_wp, sc_e_wp
            else:
                pack_wp = _fit_and_eval_rx("wrong_pose", sp, sc_c_cp, sc_e_cp, "gallery24")

            # 4. log_opinion_pool & 5. late_probability (from calibrated gallery24 singletons)
            sc_c_logp, sc_c_late = alt_pool_scores_from_single_cp(sc_c_cp, b1_g24)
            sc_e_logp, sc_e_late = alt_pool_scores_from_single_cp(sc_e_cp, b1_g24)
            del sc_c_cp, sc_e_cp

            pack_logp = _fit_and_eval_rx("log_opinion_pool", sp, sc_c_logp, sc_e_logp, "alt_logp", is_alt_pool=True, underlying_b1=b1_g24)
            pack_late = _fit_and_eval_rx("late_probability", sp, sc_c_late, sc_e_late, "alt_late", is_alt_pool=True, underlying_b1=b1_g24)
            del sc_c_logp, sc_e_logp, sc_c_late, sc_e_late

            # 6. indep_pose
            sc_c_ip = indep_pose_scores_from_dphase(d_cal, sp)
            sc_e_ip = indep_pose_scores_from_dphase(d_eval, sp)
            pack_ip = _fit_and_eval_rx("indep_pose", sp, sc_c_ip, sc_e_ip, "gallery24")
            del sc_c_ip, sc_e_ip

            return dict(
                feature_avg=pack_fa,
                common_pose=pack_cp,
                wrong_pose=pack_wp,
                indep_pose=pack_ip,
                log_opinion_pool=pack_logp,
                late_probability=pack_late,
            )

        main_packs = gtimer.add(_eval_sp, tag=f"S3_eval_{level}_{seed}_{sp}")

        # Verify mathematical identity: log_opinion_pool(fixed_beta1) == indep_pose(fixed_beta1)
        du_ip_fix = main_packs["indep_pose"]["fixed_beta1"][2]
        du_lp_fix = main_packs["log_opinion_pool"]["fixed_beta1"][2]
        lp_ip_diff = float(np.max(np.abs(du_ip_fix - du_lp_fix)))
        check(lp_ip_diff <= 1e-11, f"log_opinion_pool vs indep_pose fixed_beta1 mismatch: {lp_ip_diff}")

        for rx_name, cm_dict in main_packs.items():
            for cm, (cu, ca, du, da, bmap) in cm_dict.items():
                cs, ds = summarize_utility_vector(cu), summarize_utility_vector(du)
                if sp == "0_D" and ds["positive_single"]:
                    check(abs(ds["kappa3"] - 1.0) <= 1e-10, f"0_D idempotence error {rx_name}/{cm}: {ds['kappa3']}")
                results[(rx_name, cm, sp)] = dict(
                    cal_u=cu, dev_u=du, cal_acc=ca, dev_acc=da,
                    betas=bmap, cal_sum=cs, dev_sum=ds,
                )

    del qc_t, qe_t, gf_t, y_t, d_cal, d_eval
    torch.cuda.empty_cache()
    sample_and_assert_vram(f"S3_end_{level}_{seed}")
    return results, idempotence_check, wrong_pose_check


def run_s3(info, gtimer):
    np = STATE["np"]
    torch = STATE["torch"]

    # Unlock CONFIRM strictly AFTER S2 PASS
    check(STATE["locked_primary_level"] is not None, "Cannot run S3 without locked primary level from S2!")
    STATE["confirm_unlocked"] = True
    log_access(
        "unlock_confirm_after_s2_pass",
        CONFIRM_MANIFEST_PATH,
        extra=dict(locked_primary_level=STATE["locked_primary_level"]),
    )

    confirm_manifest, confirm_imgs_128, _, confirm_load_s = load_and_verify_aloi_split(
        CONFIRM_MANIFEST_PATH,
        EXPECTED_CONFIRM_MANIFEST_SHA256,
        expected_split_name="ALOI-CONFIRM",
        expected_prefix="ALOI_CONFIRM",
        rank_start=100,
        rank_end=200,
    )
    calib_ids = set(STATE["calib_manifest"]["object_ids_ordered"])
    confirm_ids = set(confirm_manifest["object_ids_ordered"])
    overlap = calib_ids & confirm_ids
    check(len(overlap) == 0, f"CALIB/CONFIRM object overlap detected: {overlap}")
    STATE["confirm_manifest"] = confirm_manifest

    def _split_tensor(offset):
        arr = confirm_imgs_128[:, offset::3, :, :, :]
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 1, 4, 2, 3)
        return t.reshape(2400, 3, 128, 128).cuda().float() / 255.0

    gal_t = gtimer.add(lambda: _split_tensor(0), tag="S3_gal_to_gpu")
    gal_dino = gtimer.add(lambda: extract_dino_gpu(gal_t).reshape(100, 24, 768), tag="S3_gal_extract")
    del gal_t
    cal_t = gtimer.add(lambda: _split_tensor(1), tag="S3_cal_to_gpu")
    eval_t = gtimer.add(lambda: _split_tensor(2), tag="S3_eval_to_gpu")
    del confirm_imgs_128

    dino_feats = dict(gal=gal_dino)
    factorial = {}
    beta_records = []
    primary_raw_store = {
        k: [] for k in (
            "fa_cal_m4", "fa_cal_m6", "fa_cal_m5", "fa_cal_m7",
            "fa_eval_m4", "fa_eval_m6", "fa_eval_m5", "fa_eval_m7",
            "fa_0I_cal_m6", "fa_0I_cal_m7", "fa_0I_eval_m6", "fa_0I_eval_m7",
            "cp_cal_m4", "cp_cal_m6", "cp_cal_m5", "cp_cal_m7",
            "cp_eval_m4", "cp_eval_m6", "cp_eval_m5", "cp_eval_m7",
            "cp_0I_cal_m6", "cp_0I_cal_m7", "cp_0I_eval_m6", "cp_0I_eval_m7",
            "wp_cal_m3", "wp_cal_m5", "wp_cal_m6", "wp_cal_m7",
            "wp_eval_m3", "wp_eval_m5", "wp_eval_m6", "wp_eval_m7",
        )
    }

    idempotence_logs = {}
    wrong_pose_logs = {}
    t_ext_total = 0.0
    t_eval_total = 0.0

    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        slot = cfg["seed_slot"]
        for seed in SEEDS:
            est_unit_s = (N_REAL * 4800) / max(STATE["bench_ips"], 500.0) + 2.0
            assert_time_budget("S3", est_unit_s=est_unit_s, tag=f"S3_{lvl}_{seed}")

            gen_cal = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 1)
            gen_eval = torch.Generator(device="cuda").manual_seed(seed * 100 + slot * 10 + 2)

            t_e0 = time.perf_counter()
            cal_list, eval_list = [], []
            for _r in range(N_REAL):
                dc_img = gtimer.add(
                    lambda: degrade_images_gpu(cal_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_cal),
                    tag=f"S3_deg_cal_{lvl}_{seed}",
                )
                cal_list.append(gtimer.add(lambda img=dc_img: extract_dino_gpu(img).reshape(100, 24, 768), tag=f"S3_ext_cal_{lvl}_{seed}"))
                del dc_img

                de_img = gtimer.add(
                    lambda: degrade_images_gpu(eval_t, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_eval),
                    tag=f"S3_deg_eval_{lvl}_{seed}",
                )
                eval_list.append(gtimer.add(lambda img=de_img: extract_dino_gpu(img).reshape(100, 24, 768), tag=f"S3_ext_eval_{lvl}_{seed}"))
                del de_img
            t_ext_total += time.perf_counter() - t_e0

            cal_d = np.stack(cal_list, axis=0)
            eval_d = np.stack(eval_list, axis=0)
            dino_feats[(lvl, seed)] = dict(cal=cal_d, dev=eval_d)

            t_v0 = time.perf_counter()
            rmap, idem_chk, wp_chk = evaluate_confirm_config(
                lvl, seed, cal_d, eval_d, gal_dino, gtimer, beta_records, primary_raw_store
            )
            t_eval_total += time.perf_counter() - t_v0
            factorial[(lvl, seed)] = rmap
            idempotence_logs[f"{lvl}|{seed}"] = idem_chk
            wrong_pose_logs[f"{lvl}|{seed}"] = wp_chk

    del cal_t, eval_t
    torch.cuda.empty_cache()
    sample_and_assert_vram("S3_final_cleanup")

    # Verify mathematical identities & S3 eligibility on locked primary level
    max_single_range = 0.0
    max_id_err = 0.0
    max_k3_err = 0.0
    max_dup_err = 0.0
    for rmap in factorial.values():
        for (_rx, _cm, sp), d in rmap.items():
            for sk in ("cal_sum", "dev_sum"):
                sm = d[sk]
                max_single_range = max(max_single_range, sm["single_range"])
                max_id_err = max(max_id_err, sm["identity_error"])
                if sm["kappa3_decomp_error"] is not None:
                    max_k3_err = max(max_k3_err, sm["kappa3_decomp_error"])
                if sp == "0_D" and sm["kappa3"] is not None:
                    max_dup_err = max(max_dup_err, abs(sm["kappa3"] - 1.0))

    check(max_single_range <= 1e-10, f"S3 single_range > 1e-10: {max_single_range}")
    check(max_id_err <= 1e-10, f"S3 Law 22 identity error > 1e-10: {max_id_err}")
    check(max_k3_err <= 1e-10, f"S3 kappa3 decomp error > 1e-10: {max_k3_err}")
    check(max_dup_err <= 1e-10, f"S3 0_D idempotence error > 1e-10: {max_dup_err}")

    confirm_acc1_by_level = {}
    for lvl in LEVELS:
        acc1_fa = float(np.mean([
            factorial[(lvl, s)][("feature_avg", "subset_beta", "60")]["dev_acc"][[1, 2, 4]].mean()
            for s in SEEDS
        ]))
        acc1_cp = float(np.mean([
            factorial[(lvl, s)][("common_pose", "subset_beta", "60")]["dev_acc"][[1, 2, 4]].mean()
            for s in SEEDS
        ]))
        confirm_acc1_by_level[lvl] = dict(feature_avg=acc1_fa, common_pose=acc1_cp)

    p_lvl = STATE["locked_primary_level"]
    a_calib = STATE["calib_level_records"][p_lvl]["acc1_5seed_mean"]
    a_confirm = confirm_acc1_by_level[p_lvl]["feature_avg"]
    in_band = (A_ELIG_LO <= a_confirm <= A_ELIG_HI)
    shift_ok = (abs(a_confirm - a_calib) <= A_SHIFT_MAX)
    s3_eligible = bool(in_band and shift_ok)

    STATE.update(
        dino_feats=dino_feats,
        factorial=factorial,
        beta_records=beta_records,
        primary_raw_store=primary_raw_store,
        s3_eligible=s3_eligible,
        a_confirm_primary=a_confirm,
    )
    summary["confirm_primary_acc1"] = a_confirm
    summary["s3_eligibility_passed"] = s3_eligible

    info.update(
        confirm_manifest_sha256=EXPECTED_CONFIRM_MANIFEST_SHA256,
        confirm_images_verified=7200,
        calib_confirm_object_overlap=0,
        confirm_load_and_preprocess_s=round(confirm_load_s, 4),
        gpu_extract_s=round(t_ext_total, 4),
        factorial_eval_s=round(t_eval_total, 4),
        confirm_acc1_by_level=confirm_acc1_by_level,
        locked_primary_level=p_lvl,
        a_calib_primary=a_calib,
        a_confirm_primary=a_confirm,
        confirm_minus_calib_abs=abs(a_confirm - a_calib),
        confirm_in_eligibility_band=in_band,
        confirm_shift_within_0_10=shift_ok,
        s3_eligibility_passed=s3_eligible,
        out_of_regime_flag=(not s3_eligible),
        wrong_pose_misalignment_spec=dict(
            true_60_gallery_shift=[0, 4, 8],
            wrong_pose_gallery_shift=list(WRONG_POSE_G_SHIFT_60),
            is_global_phase_shift=False,
            min_m7_max_abs_diff_across_runs=min(v["wp_vs_cp_60_m7_max_abs_diff"] for v in wrong_pose_logs.values()),
        ),
        idempotence_0D_feature_avg_max_pred_diff=max(v["fa_0D_max_pred_diff"] for v in idempotence_logs.values()),
        idempotence_0D_feature_avg_max_score_diff=max(v["fa_0D_max_score_diff"] for v in idempotence_logs.values()),
        max_single_range=max_single_range,
        max_law22_identity_error=max_id_err,
        max_kappa3_decomp_error=max_k3_err,
        max_exact_dup_idempotence_error=max_dup_err,
    )


# =============================================================================
# S4 — EXACT BAYES, GATE A, GATE B, GATE C (SERIALIZED INT8, INTERLEAVER, RS31)
# =============================================================================
def enumerate_exact_multinomial(h):
    np = STATE["np"]
    P = STATE["P"]
    STATS8 = STATE["STATS8"]

    size = math.comb(h + 7, 7)
    check(size == {4: 330, 8: 6435, 16: 245157}[h], f"Unexpected count vectors at H={h}: {size}")
    bars = np.fromiter(itertools.combinations(range(h + 7), 7), dtype=(np.int32, 7), count=size)
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h + 7)) - 1
    check(n.min() == 0 and np.all(n.sum(1) == h), "Invalid multinomial counts")

    fact = np.array([math.factorial(i) for i in range(h + 1)], dtype=np.float64)
    mult = fact[h] / fact[n].prod(axis=1)
    prob = mult[:, None] * np.prod(P.T[None, :, :] ** n[:, :, None], axis=1)
    check(np.all(np.abs(prob.sum(axis=0) - 1.0) <= 1e-11), "Multinomial mass error")

    # Exact Six-Stat likelihood aggregation over ALL compatible histograms
    packed = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    groups, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=prob[:, e]) for e in (0, 1)])

    # Exact conditional-shuffle averaging over compatible histograms given S(N)
    mix_full = prob.sum(axis=1)
    mix_low = lower.sum(axis=1)[idx]
    shuffled = lower[idx] * (mix_full / mix_low)[:, None]
    check(np.all(np.abs(shuffled.sum(axis=0) - 1.0) <= 1e-11), "Shuffle mass error")

    # Exact LR-equivalence grouping for fast evaluation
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
        prob_mass_E=float(prob[:, 0].sum()),
        prob_mass_O=float(prob[:, 1].sum()),
        shuffled_mass_E=float(shuffled[:, 0].sum()),
        shuffled_mass_O=float(shuffled[:, 1].sum()),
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


def ci95_linear(arr):
    np = STATE["np"]
    return np.quantile(arr, [0.025, 0.975], method="linear").tolist()


def action_payoffs_single_w(u_norm, w_val):
    """Return (2, 2) payoff table V[regime in {E,O}, action in {AAA, AAB}] for a single w."""
    np = STATE["np"]
    P = STATE["P"]
    aaa = u_norm
    aab = u_norm[np.arange(8) & 6] + w_val * u_norm[np.arange(8) & 1]
    return np.stack([P @ aaa, P @ aab], axis=1)


def eval_policy_utility_boot(dev_u_obj, rates_2, w_val, norm_u_obj=None):
    """
    Evaluate held-out normalized accuracy-equivalent utility for a frozen policy (rates_2 = [r_E, r_O])
    both point-wise and across all 20,000 paired object-clustered bootstrap resamples.
    If norm_u_obj is provided, normalize by norm_u_obj's single-view utility (common FP32 scale).
    """
    np = STATE["np"]
    P = STATE["P"]
    BOOT = STATE["BOOT"]

    idx6 = np.arange(8) & 6
    idx1 = np.arange(8) & 1

    # Linear functional w_mask such that U(r) = u_norm @ w_mask
    # U(r) = 0.5 * sum_e [ r_e * (P[e] @ u) + (1 - r_e) * (P[e] @ (u[idx6] + w*u[idx1])) ]
    w_mask = np.zeros(8, dtype=np.float64)
    for e in (0, 1):
        r_e = float(rates_2[e])
        for m in range(8):
            pe = 0.5 * float(P[e, m])
            w_mask[m] += pe * r_e
            w_mask[idx6[m]] += pe * (1.0 - r_e)
            w_mask[idx1[m]] += pe * (1.0 - r_e) * w_val

    m_dev = dev_u_obj.mean(axis=0)
    m_norm = m_dev if norm_u_obj is None else norm_u_obj.mean(axis=0)
    u1_pt = float(m_norm[[1, 2, 4]].mean())
    pt = float((m_dev @ w_mask) / u1_pt)

    b_dev = BOOT @ dev_u_obj
    b_norm = b_dev if norm_u_obj is None else (BOOT @ norm_u_obj)
    u1_b = b_norm[:, [1, 2, 4]].mean(axis=1)
    check(bool(np.all(u1_b > 1e-12)), "Non-positive single-view utility in bootstrap resample!")
    boot_vals = (b_dev @ w_mask) / u1_b
    return pt, boot_vals, w_mask


def evaluate_gate_a_block(cal_u_agg, dev_u_agg, per_seed_pairs, h16_data, w_val=FROZEN_W):
    """
    Full Gate A evaluation at H=16, w=0.23 with frozen calibration policy and 20,000-draw paired CIs.
    """
    np = STATE["np"]
    cal_sum = summarize_utility_vector(cal_u_agg)
    u_cal = np.array(cal_sum["U_norm"], dtype=np.float64)
    cal_v = action_payoffs_single_w(u_cal, w_val)
    dc = (cal_v[:, 0] - cal_v[:, 1])[None, :]  # (1, 2)

    full_r, six_r, shuf_r = fast_exact_rates(h16_data, dc)
    full_r, six_r, shuf_r = full_r[0], six_r[0], shuf_r[0]
    best_static_is_aaa = bool(dc[0].sum() >= 0.0)
    static_r = np.array([1.0, 1.0] if best_static_is_aaa else [0.0, 0.0], dtype=np.float64)
    aaa_r = np.array([1.0, 1.0], dtype=np.float64)
    aab_r = np.array([0.0, 0.0], dtype=np.float64)

    F_pt, F_b, _ = eval_policy_utility_boot(dev_u_agg, full_r, w_val)
    S_pt, S_b, _ = eval_policy_utility_boot(dev_u_agg, six_r, w_val)
    Q_pt, Q_b, _ = eval_policy_utility_boot(dev_u_agg, shuf_r, w_val)
    St_pt, St_b, _ = eval_policy_utility_boot(dev_u_agg, static_r, w_val)
    AAA_pt, AAA_b, _ = eval_policy_utility_boot(dev_u_agg, aaa_r, w_val)
    AAB_pt, AAB_b, _ = eval_policy_utility_boot(dev_u_agg, aab_r, w_val)

    fs_pt, fs_ci = F_pt - S_pt, ci95_linear(F_b - S_b)
    fq_pt, fq_ci = F_pt - Q_pt, ci95_linear(F_b - Q_b)
    qs_pt, qs_ci = Q_pt - S_pt, ci95_linear(Q_b - S_b)
    fst_pt, fst_ci = F_pt - St_pt, ci95_linear(F_b - St_b)
    faaa_pt, faaa_ci = F_pt - AAA_pt, ci95_linear(F_b - AAA_b)
    faab_pt, faab_ci = F_pt - AAB_pt, ci95_linear(F_b - AAB_b)

    zero_gain = bool(abs(fs_pt) <= 1e-14)
    shuf_rem_uncapped = None if zero_gain else float(fq_pt / fs_pt)

    # Per-seed evaluation (cal-frozen policy per seed -> eval per seed)
    seed_details = {}
    seeds_fs_pos = 0
    for s, (cu_s, du_s) in per_seed_pairs.items():
        cs_s = summarize_utility_vector(cu_s)
        u_cal_s = np.array(cs_s["U_norm"], dtype=np.float64)
        cv_s = action_payoffs_single_w(u_cal_s, w_val)
        dc_s = (cv_s[:, 0] - cv_s[:, 1])[None, :]
        fr_s, sr_s, shr_s = fast_exact_rates(h16_data, dc_s)
        st_s = np.array([1.0, 1.0] if dc_s[0].sum() >= 0.0 else [0.0, 0.0], dtype=np.float64)
        f_s, _, _ = eval_policy_utility_boot(du_s, fr_s[0], w_val)
        s_s, _, _ = eval_policy_utility_boot(du_s, sr_s[0], w_val)
        q_s, _, _ = eval_policy_utility_boot(du_s, shr_s[0], w_val)
        st_u_s, _, _ = eval_policy_utility_boot(du_s, st_s, w_val)
        diff_s = f_s - s_s
        if diff_s > 0.0:
            seeds_fs_pos += 1
        seed_details[str(s)] = dict(
            F=f_s, S=s_s, Q=q_s, BestStatic=st_u_s,
            F_minus_S=diff_s, F_minus_Q=f_s - q_s, Q_minus_S=q_s - s_s,
            F_minus_BestStatic=f_s - st_u_s,
            shuffle_removal_uncapped=(None if abs(diff_s) <= 1e-14 else (f_s - q_s) / diff_s),
            cal_dc=dc_s[0].tolist(),
            full_rates=fr_s[0].tolist(),
            six_rates=sr_s[0].tolist(),
            shuf_rates=shr_s[0].tolist(),
        )

    c1 = bool(fs_pt >= 0.001)
    c2 = bool(fs_ci[0] > 0.0)
    c3 = bool(seeds_fs_pos == len(SEEDS))
    c4 = bool(fq_ci[0] > 0.0)
    c5 = bool(qs_pt <= 0.10 * fs_pt)
    c6 = bool(fst_ci[0] > 0.0)
    gate_a_pass = bool(c1 and c2 and c3 and c4 and c5 and c6)

    return dict(
        H=FROZEN_H,
        w=w_val,
        cal_payoff_table=cal_v.tolist(),
        cal_dc=dc[0].tolist(),
        best_static_action=("AAA" if best_static_is_aaa else "AAB"),
        policy_rates=dict(
            full=full_r.tolist(),
            six_stat=six_r.tolist(),
            cond_shuffle=shuf_r.tolist(),
            best_static=static_r.tolist(),
        ),
        F=F_pt, F_ci95=ci95_linear(F_b),
        S=S_pt, S_ci95=ci95_linear(S_b),
        Q=Q_pt, Q_ci95=ci95_linear(Q_b),
        BestStatic=St_pt, BestStatic_ci95=ci95_linear(St_b),
        Static_AAA=AAA_pt, Static_AAB=AAB_pt,
        F_minus_S=fs_pt, F_minus_S_ci95=fs_ci,
        F_minus_Q=fq_pt, F_minus_Q_ci95=fq_ci,
        Q_minus_S=qs_pt, Q_minus_S_ci95=qs_ci,
        F_minus_BestStatic=fst_pt, F_minus_BestStatic_ci95=fst_ci,
        F_minus_Static_AAA=faaa_pt, F_minus_Static_AAA_ci95=faaa_ci,
        F_minus_Static_AAB=faab_pt, F_minus_Static_AAB_ci95=faab_ci,
        zero_gain_case=zero_gain,
        shuffle_removal_uncapped=shuf_rem_uncapped,
        seeds_F_minus_S_gt_0=seeds_fs_pos,
        per_seed=seed_details,
        criteria=dict(
            F_minus_S_ge_0_001=c1,
            L_F_minus_S_gt_0=c2,
            all_5_seeds_F_minus_S_gt_0=c3,
            L_F_minus_Q_gt_0=c4,
            Q_minus_S_le_0_10_F_minus_S=c5,
            L_F_minus_BestStatic_gt_0=c6,
        ),
        gate_a_pass=gate_a_pass,
        _boot_F=F_b,
        _full_r=full_r,
    )


def evaluate_gate_b_block(agg_u_lvl):
    """
    Full Gate B evaluation: Law 24A suppression & ordered/reversed 3-way decomposition
    with 20,000-draw paired object-clustered CIs and <= 1e-12 telescoping verification.
    """
    np = STATE["np"]
    SIGNS = STATE["SIGNS"]
    BOOT = STATE["BOOT"]

    def _k3_pt_boot(u_obj):
        m = u_obj.mean(axis=0)
        k_pt = float((m / m[[1, 2, 4]].mean()) @ SIGNS)
        b = BOOT @ u_obj
        d = b[:, [1, 2, 4]].mean(axis=1)
        check(bool(np.all(d > 1e-12)), "Non-positive denominator in Gate B bootstrap")
        k_b = (b / d[:, None]) @ SIGNS
        return k_pt, k_b

    k_I0_pt, k_I0_b = _k3_pt_boot(agg_u_lvl[("indep_pose", "fixed_beta1", "60")][1])
    k_W0_pt, k_W0_b = _k3_pt_boot(agg_u_lvl[("wrong_pose", "fixed_beta1", "60")][1])
    k_C0_pt, k_C0_b = _k3_pt_boot(agg_u_lvl[("common_pose", "fixed_beta1", "60")][1])
    k_C1_pt, k_C1_b = _k3_pt_boot(agg_u_lvl[("common_pose", "subset_beta", "60")][1])
    k_W1_pt, k_W1_b = _k3_pt_boot(agg_u_lvl[("wrong_pose", "subset_beta", "60")][1])
    k_I1_pt, k_I1_b = _k3_pt_boot(agg_u_lvl[("indep_pose", "subset_beta", "60")][1])
    k_fa1_pt, k_fa1_b = _k3_pt_boot(agg_u_lvl[("feature_avg", "subset_beta", "60")][1])

    # Controls 0_D and 0_I
    k_I0_0D_pt, k_I0_0D_b = _k3_pt_boot(agg_u_lvl[("indep_pose", "fixed_beta1", "0_D")][1])
    k_C1_0D_pt, k_C1_0D_b = _k3_pt_boot(agg_u_lvl[("common_pose", "subset_beta", "0_D")][1])
    k_I0_0I_pt, k_I0_0I_b = _k3_pt_boot(agg_u_lvl[("indep_pose", "fixed_beta1", "0_I")][1])
    k_C1_0I_pt, k_C1_0I_b = _k3_pt_boot(agg_u_lvl[("common_pose", "subset_beta", "0_I")][1])

    # Ordered & reversed 3-way decomposition
    R_pt, R_b = k_I0_pt - k_W0_pt, k_I0_b - k_W0_b
    A_pt, A_b = k_W0_pt - k_C0_pt, k_W0_b - k_C0_b
    B_pt, B_b = k_C0_pt - k_C1_pt, k_C0_b - k_C1_b

    Rp_pt, Rp_b = k_I1_pt - k_W1_pt, k_I1_b - k_W1_b
    Ap_pt, Ap_b = k_W1_pt - k_C1_pt, k_W1_b - k_C1_b
    Bp_pt, Bp_b = k_I0_pt - k_I1_pt, k_I0_b - k_I1_b

    T_direct_pt, T_b = k_I0_pt - k_C1_pt, k_I0_b - k_C1_b
    T_ord_pt = R_pt + A_pt + B_pt
    T_rev_pt = Rp_pt + Ap_pt + Bp_pt
    J_pt, J_b = Bp_pt - B_pt, Bp_b - B_b

    err_ord = abs(T_ord_pt - T_direct_pt)
    err_rev = abs(T_rev_pt - T_direct_pt)
    err_J = abs(J_pt - ((R_pt + A_pt) - (Rp_pt + Ap_pt)))
    check(err_ord <= 1e-12, f"Ordered telescoping error: {err_ord}")
    check(err_rev <= 1e-12, f"Reversed telescoping error: {err_rev}")
    check(err_J <= 1e-12, f"Interaction J identity error: {err_J}")

    # Absolute & signed suppression vs feature_avg
    abs_sup_pt = abs(k_fa1_pt) - abs(k_C1_pt)
    abs_sup_b = np.abs(k_fa1_b) - np.abs(k_C1_b)
    signed_sup_pt = k_fa1_pt - k_C1_pt
    signed_sup_b = k_fa1_b - k_C1_b

    # Spacing controls for T
    T_0D_pt, T_0D_b = k_I0_0D_pt - k_C1_0D_pt, k_I0_0D_b - k_C1_0D_b
    T_0I_pt, T_0I_b = k_I0_0I_pt - k_C1_0I_pt, k_I0_0I_b - k_C1_0I_b
    T_60_m_0D_pt, T_60_m_0D_b = T_direct_pt - T_0D_pt, T_b - T_0D_b
    T_60_m_0I_pt, T_60_m_0I_b = T_direct_pt - T_0I_pt, T_b - T_0I_b

    T_ci = ci95_linear(T_b)
    R_ci = ci95_linear(R_b)
    A_ci = ci95_linear(A_b)
    B_ci = ci95_linear(B_b)
    Rp_ci = ci95_linear(Rp_b)
    Ap_ci = ci95_linear(Ap_b)
    Bp_ci = ci95_linear(Bp_b)
    J_ci = ci95_linear(J_b)
    abs_sup_ci = ci95_linear(abs_sup_b)
    signed_sup_ci = ci95_linear(signed_sup_b)
    T_0D_ci = ci95_linear(T_0D_b)
    T_0I_ci = ci95_linear(T_0I_b)
    T_60_m_0D_ci = ci95_linear(T_60_m_0D_b)
    T_60_m_0I_ci = ci95_linear(T_60_m_0I_b)

    c_T = bool(T_direct_pt >= 0.10 and T_ci[0] > 0.0)
    c_R = bool(R_ci[0] > 0.0)
    c_A = bool(A_ci[0] > 0.0)
    c_B = bool(B_ci[0] > 0.0)
    c_J = bool(J_ci[1] < 0.0)
    c_abs_sup = bool(abs_sup_ci[0] > 0.0 and abs_sup_pt >= 0.05)
    c_0D = bool(T_60_m_0D_ci[0] > 0.0)
    c_0I = bool(T_60_m_0I_ci[0] > 0.0)
    c_tel = bool(err_ord <= 1e-12 and err_rev <= 1e-12)

    suppression_survives = bool(c_T and c_abs_sup and c_0D and c_0I and c_tel)
    mechanism_components_pass = bool(c_R and c_A and c_B and c_J)
    gate_b_pass = bool(suppression_survives and mechanism_components_pass)

    if gate_b_pass:
        mech_class = "GATE_B_FULL_MECHANISM_PASS"
    elif suppression_survives:
        mech_class = "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED"
    else:
        mech_class = "GATE_B_FAILED"

    return dict(
        K=dict(
            K_I0=k_I0_pt, K_I0_ci95=ci95_linear(k_I0_b),
            K_W0=k_W0_pt, K_W0_ci95=ci95_linear(k_W0_b),
            K_C0=k_C0_pt, K_C0_ci95=ci95_linear(k_C0_b),
            K_C1=k_C1_pt, K_C1_ci95=ci95_linear(k_C1_b),
            K_W1=k_W1_pt, K_W1_ci95=ci95_linear(k_W1_b),
            K_I1=k_I1_pt, K_I1_ci95=ci95_linear(k_I1_b),
            K_fa1=k_fa1_pt, K_fa1_ci95=ci95_linear(k_fa1_b),
        ),
        ordered=dict(
            R=R_pt, R_ci95=R_ci, R_share=(R_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            A=A_pt, A_ci95=A_ci, A_share=(A_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            B=B_pt, B_ci95=B_ci, B_share=(B_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            T_ordered=T_ord_pt,
        ),
        reversed=dict(
            R_prime=Rp_pt, R_prime_ci95=Rp_ci, R_prime_share=(Rp_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            A_prime=Ap_pt, A_prime_ci95=Ap_ci, A_prime_share=(Ap_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            B_prime=Bp_pt, B_prime_ci95=Bp_ci, B_prime_share=(Bp_pt / T_direct_pt if abs(T_direct_pt) > 1e-12 else None),
            T_reversed=T_rev_pt,
        ),
        T=T_direct_pt, T_ci95=T_ci,
        J=J_pt, J_ci95=J_ci,
        telescoping_error_ordered=err_ord,
        telescoping_error_reversed=err_rev,
        interaction_identity_error=err_J,
        abs_suppression_fa_minus_C=abs_sup_pt,
        abs_suppression_fa_minus_C_ci95=abs_sup_ci,
        signed_suppression_fa_minus_C=signed_sup_pt,
        signed_suppression_fa_minus_C_ci95=signed_sup_ci,
        T_0D=T_0D_pt, T_0D_ci95=T_0D_ci,
        T_0I=T_0I_pt, T_0I_ci95=T_0I_ci,
        T_60_minus_T_0D=T_60_m_0D_pt, T_60_minus_T_0D_ci95=T_60_m_0D_ci,
        T_60_minus_T_0I=T_60_m_0I_pt, T_60_minus_T_0I_ci95=T_60_m_0I_ci,
        criteria=dict(
            T_ge_0_10_and_L_T_gt_0=c_T,
            L_R_gt_0=c_R,
            L_A_gt_0=c_A,
            L_B_gt_0=c_B,
            U_J_lt_0=c_J,
            abs_suppression_ge_0_05_and_L_gt_0=c_abs_sup,
            L_T60_minus_T0D_gt_0=c_0D,
            L_T60_minus_T0I_gt_0=c_0I,
            telescoping_le_1e_12=c_tel,
        ),
        suppression_survives=suppression_survives,
        mechanism_classification=mech_class,
        gate_b_pass=gate_b_pass,
    )


# =============================================================================
# Real Serialized INT8 Framing, Reversible +1-Block Interleaver & Analytical RS(3,1)
# =============================================================================
def serialize_int8_view_packets(q_u8):
    """
    Serialize (n_vec, 768) uint8 quantized embeddings into framed wire packets:
      [16 B header: magic='R28I', ver=1, codec=1, payload_len=768, seq_idx, crc32] + [768 B payload] = 784 B.
    Decode exclusively from the raw bytes stream and verify exact CRC32 + payload equality.
    """
    np = STATE["np"]
    n_vec, dim = q_u8.shape
    check(dim == 768, f"Expected 768 dim, got {dim}")
    pkt_bytes = PKT_HEADER_BYTES + 768
    buf = bytearray(n_vec * pkt_bytes)
    for i in range(n_vec):
        pay = q_u8[i].tobytes()
        crc = zlib.crc32(pay) & 0xFFFFFFFF
        hdr = struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, PKT_CODEC_INT8, 768, i, crc)
        off = i * pkt_bytes
        buf[off:off + PKT_HEADER_BYTES] = hdr
        buf[off + PKT_HEADER_BYTES:off + pkt_bytes] = pay
    wire_bytes = bytes(buf)
    check(len(wire_bytes) == n_vec * pkt_bytes, "Serialized INT8 wire byte length mismatch")

    # Decode EXCLUSIVELY from wire_bytes
    dec = np.empty((n_vec, 768), dtype=np.uint8)
    for i in range(n_vec):
        off = i * pkt_bytes
        magic, ver, cid, plen, seq_i, crc_hdr = struct.unpack(PKT_HEADER_FMT, wire_bytes[off:off + PKT_HEADER_BYTES])
        check(
            magic == PKT_MAGIC and ver == PKT_VERSION and cid == PKT_CODEC_INT8 and plen == 768 and seq_i == i,
            f"Packet header corrupted at seq {i}",
        )
        pay_slice = wire_bytes[off + PKT_HEADER_BYTES:off + pkt_bytes]
        check((zlib.crc32(pay_slice) & 0xFFFFFFFF) == crc_hdr, f"CRC32 mismatch at seq {i}")
        dec[i] = np.frombuffer(pay_slice, dtype=np.uint8)

    max_err = 0.0 if np.array_equal(dec, q_u8) else float(np.max(np.abs(dec.astype(np.int16) - q_u8.astype(np.int16))))
    check(max_err == 0.0, f"INT8 framed packet round-trip error: {max_err}")
    return dec, wire_bytes, pkt_bytes, max_err


def verify_reversible_1blk_interleaver_bytes(q_u8_4d, x8_lo_u, x8_span_u, gal_proto_f64, beta_sub_fa, traces_slice, frame_u_ref):
    """
    Construct ACTUAL equal-wire-rate 24-slot bursts (72 packets x 784 B = 56,448 B = 451,584 bits each):
      - Uncoded: 24 complete frames (72 data packets, 0 flush packets)
      - Causal +1-block interleaved: 23 complete frames (69 data packets + 3 explicit zero-flush packets)
    1. Verify 100% lossless clean-wire reversibility (max_abs_diff == 0.0) & zero flush payloads.
    2. Apply paired channel erasure masks (traces_slice) directly to raw packet bytes, de-interleave
       from surviving bytes ONLY, reconstruct embeddings from surviving bytes ONLY, score with frozen
       prototype & betas, and assert max_abs_diff <= 1e-12 vs indexed frame_u_ref lookup!
    """
    np = STATE["np"]
    r_sh, p_sh = SPACING_SHIFTS["60"]
    pkt_bytes = PKT_HEADER_BYTES + 768
    flush_payload = bytes(768)
    flush_crc = zlib.crc32(flush_payload) & 0xFFFFFFFF

    # Build 3 camera views at 60 deg spacing: (3, 100, 24, 768) uint8
    cams = [
        np.roll(q_u8_4d, shift=(-r_sh[c], -p_sh[c]), axis=(0, 2))
        for c in range(3)
    ]

    def _pack_one(arr_768, seq_tag):
        pay = arr_768.tobytes()
        crc = zlib.crc32(pay) & 0xFFFFFFFF
        return struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, PKT_CODEC_INT8, 768, seq_tag, crc) + pay

    def _unpack_one(raw_pkt):
        magic, ver, cid, plen, _seq, crc_h = struct.unpack(PKT_HEADER_FMT, raw_pkt[:PKT_HEADER_BYTES])
        check(magic == PKT_MAGIC and ver == PKT_VERSION and plen == 768, "Corrupt wire packet")
        pay = raw_pkt[PKT_HEADER_BYTES:]
        check((zlib.crc32(pay) & 0xFFFFFFFF) == crc_h, "Wire CRC mismatch")
        return cid, np.frombuffer(pay, dtype=np.uint8)

    flush_pkt = struct.pack(PKT_HEADER_FMT, PKT_MAGIC, PKT_VERSION, 0, 768, 0, flush_crc) + flush_payload
    check(len(flush_pkt) == pkt_bytes, "Flush packet wire size mismatch")

    lo_f32 = x8_lo_u.reshape(768)
    sp_f32 = x8_span_u.reshape(768)
    log100 = math.log(100.0)

    def _score_from_surviving_pkts(pkts_3, obj_idx):
        vecs = []
        mask_val = 0
        for c, raw_p in enumerate(pkts_3):
            if raw_p is not None:
                cid, u8v = _unpack_one(raw_p)
                check(cid == PKT_CODEC_INT8, "Unexpected flush packet decoded as data")
                xf64 = (u8v.astype(np.float64) / 255.0) * sp_f32.astype(np.float64) + lo_f32.astype(np.float64)
                xf64 /= max(float(np.linalg.norm(xf64)), 1e-12)
                vecs.append(xf64)
                mask_val |= (1 << (2 - c))
        if not vecs:
            return 0.0, 0
        f = np.sum(vecs, axis=0)
        f /= max(float(np.linalg.norm(f)), 1e-12)
        sc = f @ gal_proto_f64.T
        lg = sc * beta_sub_fa[len(vecs)]
        m_lg = float(np.max(lg))
        lp = float(lg[obj_idx] - (m_lg + math.log(float(np.sum(np.exp(lg - m_lg))))))
        return log100 + lp, mask_val

    # Verify clean-wire reversibility + byte-level erased decoding on first 10 objects x 3 realizations x 2 episodes (1,440 full byte-level bursts -> 34,560 frames!)
    max_clean_err = 0.0
    max_erased_u_err = 0.0
    n_bursts_verified = 0
    for r in range(N_REAL):
        for o in range(10):
            # 1. Construct equal-wire-rate 24-slot bursts (72 packets = 56,448 B each)
            unc_slots = [
                [_pack_one(cams[c][r, o, t], t * 3 + c) for c in range(3)]
                for t in range(TRACE_BURST_LEN)
            ]
            int_slots = []
            for t in range(TRACE_BURST_LEN):
                if t == 0:
                    int_slots.append([_pack_one(cams[0][r, o, 0], 0), _pack_one(cams[1][r, o, 0], 1), flush_pkt])
                elif t < TRACE_BURST_LEN - 1:
                    int_slots.append([
                        _pack_one(cams[0][r, o, t], t * 3 + 0),
                        _pack_one(cams[1][r, o, t], t * 3 + 1),
                        _pack_one(cams[2][r, o, t - 1], (t - 1) * 3 + 2),
                    ])
                else:
                    int_slots.append([flush_pkt, flush_pkt, _pack_one(cams[2][r, o, t - 1], (t - 1) * 3 + 2)])

            unc_wire = b"".join(p for sl in unc_slots for p in sl)
            int_wire = b"".join(p for sl in int_slots for p in sl)
            check(len(unc_wire) == len(int_wire) == 72 * pkt_bytes, "Wire bit equality violated!")

            # 2. Clean-wire reversibility check (all 23 interleaved frames & 3 zero flush packets)
            check(_unpack_one(int_slots[0][2])[1].max() == 0, "Non-zero flush packet at slot 0")
            check(_unpack_one(int_slots[23][0])[1].max() == 0 and _unpack_one(int_slots[23][1])[1].max() == 0, "Non-zero flush at slot 23")
            for t in range(TRACE_BURST_LEN - 1):
                for c, pkt_c in ((0, int_slots[t][0]), (1, int_slots[t][1]), (2, int_slots[t + 1][2])):
                    _, dec_v = _unpack_one(pkt_c)
                    if not np.array_equal(dec_v, cams[c][r, o, t]):
                        max_clean_err = max(max_clean_err, float(np.max(np.abs(dec_v.astype(np.int16) - cams[c][r, o, t].astype(np.int16)))))
            check(max_clean_err == 0.0, f"Clean-wire interleaver reversibility error: {max_clean_err}")

            # 3. Apply actual paired erasure masks (1 E + 1 O episode) to raw bytes & verify exact parity vs frame_u_ref
            for ep in (0, TRACE_EPISODES_PER_REGIME):
                m_seq = traces_slice[r, o, ep]  # (24,) uint8 in 0..7
                # Erase packets on wire according to identical channel sequence m_seq
                rx_unc = [
                    [unc_slots[t][c] if ((int(m_seq[t]) >> (2 - c)) & 1) else None for c in range(3)]
                    for t in range(TRACE_BURST_LEN)
                ]
                rx_int = [
                    [int_slots[t][c] if ((int(m_seq[t]) >> (2 - c)) & 1) else None for c in range(3)]
                    for t in range(TRACE_BURST_LEN)
                ]
                for t in range(TRACE_BURST_LEN):
                    u_unc_b, mv_u = _score_from_surviving_pkts(rx_unc[t], o)
                    check(mv_u == int(m_seq[t]), "Uncoded mask mismatch")
                    max_erased_u_err = max(max_erased_u_err, abs(u_unc_b - float(frame_u_ref[r, o, t, mv_u])))
                for t in range(TRACE_BURST_LEN - 1):
                    deint_pkts = [rx_int[t][0], rx_int[t][1], rx_int[t + 1][2]]
                    u_int_b, mv_i = _score_from_surviving_pkts(deint_pkts, o)
                    exp_mv = (int(m_seq[t]) & 6) | (int(m_seq[t + 1]) & 1)
                    check(mv_i == exp_mv, "Interleaved mask mismatch")
                    max_erased_u_err = max(max_erased_u_err, abs(u_int_b - float(frame_u_ref[r, o, t, exp_mv])))
                n_bursts_verified += 1

    check(max_erased_u_err <= 1e-12, f"Byte-level erased decode mismatch vs frame_u_ref: {max_erased_u_err}")
    return dict(
        bursts_byte_verified=n_bursts_verified,
        wire_bytes_per_24slot_burst=72 * pkt_bytes,
        wire_bits_per_24slot_burst=72 * pkt_bytes * 8,
        max_clean_reversibility_abs_diff=max_clean_err,
        max_erased_decode_abs_diff=max_erased_u_err,
    )


def pack_unpack_rs31_packets_60deg(view_byte_tensor, bytes_per_view, pad_bytes, expected_pkt_bytes):
    """Exact inherited R26 RS(3,1) analytical serialization round-trip (reconciling 1,536-bit zero padding)."""
    np = STATE["np"]
    n_real, n_obj, n_pose, bv = view_byte_tensor.shape
    check(bv == bytes_per_view and 3 * bytes_per_view + pad_bytes == expected_pkt_bytes, "RS(3,1) packet geometry mismatch")

    r_sh, p_sh = SPACING_SHIFTS["60"]
    v0 = np.roll(view_byte_tensor, shift=(-r_sh[0], -p_sh[0]), axis=(0, 2)).reshape(-1, bv)
    v1 = np.roll(view_byte_tensor, shift=(-r_sh[1], -p_sh[1]), axis=(0, 2)).reshape(-1, bv)
    v2 = np.roll(view_byte_tensor, shift=(-r_sh[2], -p_sh[2]), axis=(0, 2)).reshape(-1, bv)
    n_pkts = v0.shape[0]
    parts = [v0, v1, v2]
    if pad_bytes > 0:
        parts.append(np.zeros((n_pkts, pad_bytes), dtype=np.uint8))
    pkts = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.uint8)
    raw_stream = pkts.tobytes()
    check(len(raw_stream) == n_pkts * expected_pkt_bytes, "Serialized RS(3,1) byte length mismatch")

    unp = np.frombuffer(raw_stream, dtype=np.uint8).reshape(n_pkts, expected_pkt_bytes)
    pad_all_zero = True
    if pad_bytes > 0:
        pad_all_zero = bool(np.all(unp[:, 3 * bv:] == 0))
        check(pad_all_zero, "Non-zero padding byte in RS(3,1) packet!")

    u0 = np.ascontiguousarray(unp[:, 0:bv].reshape(n_real, n_obj, n_pose, bv))
    u1 = np.roll(unp[:, bv:2 * bv].reshape(n_real, n_obj, n_pose, bv), shift=(r_sh[1], p_sh[1]), axis=(0, 2))
    u2 = np.roll(unp[:, 2 * bv:3 * bv].reshape(n_real, n_obj, n_pose, bv), shift=(r_sh[2], p_sh[2]), axis=(0, 2))
    check(
        np.array_equal(u0, view_byte_tensor) and np.array_equal(u1, view_byte_tensor) and np.array_equal(u2, view_byte_tensor),
        "RS(3,1) round-trip mismatch!",
    )
    return u0, n_pkts, pad_all_zero


def eval_codecs_one_seed(level, seed, seed_idx, cal_d, dev_d, gal_d, gtimer, beta_records, rt_stats, primary_raw_store, traces_all):
    """
    Evaluate real framed INT8 packets + byte-level reversible +1-block interleaver verification
    + analytical-only RS(3,1) codecs (with 1,536-bit padding reconciliation) on GPU in exact precision.
    """
    np = STATE["np"]
    torch = STATE["torch"]
    is_primary = (level == STATE["locked_primary_level"])

    orig_shape = cal_d.shape  # (3, 100, 24, 768)
    n_vec = int(np.prod(orig_shape[:-1]))
    y_cal = np.tile(np.repeat(np.arange(100), 24), N_REAL)
    log100 = math.log(100.0)

    def _roundtrip_f32_meta(*arrs):
        shapes = [a.shape for a in arrs]
        raw = b"".join(np.ascontiguousarray(a, dtype=np.float32).tobytes() for a in arrs)
        out_m = []
        off = 0
        max_err = 0.0
        for a, sh in zip(arrs, shapes):
            nbytes = int(np.prod(sh)) * 4
            u = np.frombuffer(raw[off:off + nbytes], dtype=np.float32).reshape(sh).copy()
            off += nbytes
            if not np.array_equal(u, a):
                max_err = max(max_err, float(np.max(np.abs(u - a))))
            out_m.append(u)
        check(off == len(raw) and max_err == 0.0, f"FP32 meta round-trip error: {max_err}")
        return out_m, len(raw), max_err

    def _rec_stat(name, meta_b, meta_err, pay_err, recon_err, n_pkts, pad_ok):
        st = rt_stats[name]
        st["runs"] += 1
        st["total_packets_checked"] += n_pkts
        st["static_metadata_bytes_verified"] = meta_b
        st["max_meta_roundtrip_abs_diff"] = max(st["max_meta_roundtrip_abs_diff"], meta_err)
        st["max_payload_roundtrip_abs_diff"] = max(st["max_payload_roundtrip_abs_diff"], pay_err)
        st["max_recon_roundtrip_abs_diff"] = max(st["max_recon_roundtrip_abs_diff"], recon_err)
        st["all_pad_bytes_zero"] = st["all_pad_bytes_zero"] and pad_ok

    def _l2_norm_f64_gpu(x_f32_t):
        x64 = x_f32_t.double()
        x64 = x64 / x64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return x64.reshape(orig_shape)

    def _run_gpu():
        torch.backends.cuda.matmul.allow_tf32 = False
        cal_flat_f32 = np.ascontiguousarray(cal_d.reshape(n_vec, 768), dtype=np.float32)
        dev_flat_f32 = np.ascontiguousarray(dev_d.reshape(n_vec, 768), dtype=np.float32)

        # 1. Uncoded FP32 clean round-trip verification
        for arr in (cal_flat_f32, dev_flat_f32):
            buf = arr.tobytes()
            check(len(buf) == n_vec * 3072, "FP32 stream size mismatch")
            unp = np.frombuffer(buf, dtype=np.float32).reshape(n_vec, 768)
            err = 0.0 if np.array_equal(unp, arr) else float(np.max(np.abs(unp - arr)))
            check(err == 0.0, f"FP32 round-trip error: {err}")
            _rec_stat("uncoded_fp32", 0, 0.0, err, err, n_vec, True)

        cal_f32_t = torch.from_numpy(cal_flat_f32).cuda()
        dev_f32_t = torch.from_numpy(dev_flat_f32).cuda()
        gf_t = torch.from_numpy(gal_d.astype(np.float32).astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_cal).long().cuda()
        idx_t = torch.arange(len(y_cal), device="cuda")

        # Fit PCA & quant bounds strictly on CONFIRM cal split (cast to np.float32)
        cal_f64_t = cal_f32_t.double()
        mu_f64_t = cal_f64_t.mean(dim=0, keepdim=True)
        cal_c = cal_f64_t - mu_f64_t
        cov = (cal_c.T @ cal_c) / float(n_vec)
        _, evecs = torch.linalg.eigh(cov)
        v256_f32 = np.ascontiguousarray(evecs[:, -256:].flip(dims=[1]).float().cpu().numpy(), dtype=np.float32)
        mu_f32 = np.ascontiguousarray(mu_f64_t.float().cpu().numpy(), dtype=np.float32)

        x8_lo_f32 = torch.quantile(cal_f64_t, 0.001, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
        x8_hi_f32 = torch.quantile(cal_f64_t, 0.999, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
        x2_lo_f32 = torch.quantile(cal_f64_t, 0.01, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
        x2_hi_f32 = torch.quantile(cal_f64_t, 0.99, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)

        mu_gpu0 = torch.from_numpy(mu_f32).cuda()
        v256_gpu0 = torch.from_numpy(v256_f32).cuda()
        cal_z_f64_t = ((cal_f32_t - mu_gpu0) @ v256_gpu0).double()
        z_lo_f32 = torch.quantile(cal_z_f64_t, 0.001, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
        z_hi_f32 = torch.quantile(cal_z_f64_t, 0.999, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
        del cal_f64_t, cal_c, cov, evecs, cal_z_f64_t, mu_gpu0, v256_gpu0

        out = {}

        # 2. Real Framed Uncoded Full-768 INT8 (16 B header + 768 B payload = 784 B/pkt; 6,144 B FP32 scale/zero-point metadata)
        (x8_lo_u, x8_hi_u), meta_b, meta_err = _roundtrip_f32_meta(x8_lo_f32, x8_hi_f32)
        check(meta_b == 6144, f"INT8 static meta bytes mismatch: {meta_b}")
        x8_span_u = np.maximum(x8_hi_u - x8_lo_u, np.float32(1e-8))
        x8_lo_t = torch.from_numpy(x8_lo_u).cuda()
        x8_span_t = torch.from_numpy(x8_span_u).cuda()

        i8_gpu = {}
        dev_q_u8_4d = None
        for split_name, arr_t in (("cal", cal_f32_t), ("dev", dev_f32_t)):
            q_t = torch.round((arr_t - x8_lo_t) / x8_span_t * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            xr_direct_t = (q_t.double() / 255.0) * x8_span_t.double() + x8_lo_t.double()
            q_np = np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.uint8)
            # Actual framed byte serialization & decode EXCLUSIVELY from wire bytes
            q_dec, _wire, _pkt_b, pay_err = serialize_int8_view_packets(q_np)
            if split_name == "dev":
                dev_q_u8_4d = q_dec.reshape(orig_shape)
            xr_unp_t = (torch.from_numpy(q_dec).cuda().double() / 255.0) * x8_span_t.double() + x8_lo_t.double()
            rec_err = float((xr_unp_t - xr_direct_t).abs().max().item())
            check(pay_err == 0.0 and rec_err == 0.0, f"Framed INT8 round-trip failed: {pay_err}, {rec_err}")
            _rec_stat("uncoded_full768_int8", meta_b, meta_err, pay_err, rec_err, n_vec, True)
            i8_gpu[split_name] = _l2_norm_f64_gpu(xr_unp_t)

        qc_i8, qd_i8 = i8_gpu["cal"], i8_gpu["dev"]
        dc_i8 = build_d_phase_cos_gpu(qc_i8, gf_t)
        dd_i8 = build_d_phase_cos_gpu(qd_i8, gf_t)

        uncoded_int8 = {}
        fa_sub_frame_u = None
        fa_sub_betas = None
        for rx_name in ("feature_avg", "common_pose"):
            if rx_name == "common_pose":
                sc_c = shared_pose_scores_from_dphase(dc_i8, "60")
                sc_d = shared_pose_scores_from_dphase(dd_i8, "60")
            else:
                sc_c = feature_avg_scores_gpu(qc_i8, gf_t, "60")
                sc_d = feature_avg_scores_gpu(qd_i8, gf_t, "60")
                if is_primary:
                    for mk in (4, 6, 5, 7):
                        primary_raw_store[f"int8_fa_cal_m{mk}"].append(sc_c[mk].cpu().numpy())
                        primary_raw_store[f"int8_fa_eval_m{mk}"].append(sc_d[mk].cpu().numpy())

            b1_info = fit_beta_bounded_gpu([sc_c[m] for m in (1, 2, 4)], y_t)
            b2_info = fit_beta_bounded_gpu([sc_c[m] for m in (3, 5, 6)], y_t)
            b3_info = fit_beta_bounded_gpu([sc_c[7]], y_t)
            for sz, bi in ((1, b1_info), (2, b2_info), (3, b3_info)):
                beta_records.append(dict(
                    scope="codec_uncoded_int8", level=level, seed=seed, receiver=rx_name,
                    cal_mode="subset_beta", spacing="60", subset_size=sz,
                    beta=bi[0], underlying_beta1=b1_info[0],
                    hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                    grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                ))
            for cm, bmap in (
                ("fixed_beta1", {1: b1_info[0], 2: b1_info[0], 3: b1_info[0]}),
                ("subset_beta", {1: b1_info[0], 2: b2_info[0], 3: b3_info[0]}),
            ):
                cu, _ = eval_scores_metrics_gpu(sc_c, bmap, N_REAL, y_t)
                if rx_name == "feature_avg" and cm == "subset_beta":
                    du, da, fu = eval_scores_metrics_gpu(sc_d, bmap, N_REAL, y_t, return_frame_u=True)
                    fa_sub_frame_u = fu
                    fa_sub_betas = bmap
                else:
                    du, da = eval_scores_metrics_gpu(sc_d, bmap, N_REAL, y_t)
                ds = summarize_utility_vector(du)
                uncoded_int8[(rx_name, cm)] = dict(
                    cal_u=cu, dev_u=du,
                    acc1=float(da[[1, 2, 4]].mean()), acc3=float(da[7]), dev_sum=ds,
                )
            del sc_c, sc_d
        out["uncoded_full768_int8"] = uncoded_int8
        out["int8_fa_sub_frame_u"] = fa_sub_frame_u
        out["int8_meta_stats"] = dict(
            scale_min=float((x8_span_u / 255.0).min()),
            scale_max=float((x8_span_u / 255.0).max()),
            zero_point_min=float(x8_lo_u.min()),
            zero_point_max=float(x8_lo_u.max()),
        )

        # Verify byte-level reversible +1-block interleaver & erased decode on primary level seed 0
        if is_primary and seed_idx == 0:
            proto_np = gal_d.astype(np.float32).astype(np.float64).mean(axis=1)
            proto_np = proto_np / np.maximum(np.linalg.norm(proto_np, axis=-1, keepdims=True), 1e-12)
            out["byte_interleaver_verify"] = verify_reversible_1blk_interleaver_bytes(
                dev_q_u8_4d, x8_lo_u, x8_span_u, proto_np, fa_sub_betas, traces_all[seed_idx], fa_sub_frame_u
            )

        del qc_i8, qd_i8, dc_i8, dd_i8, i8_gpu

        # Analytical-only RS(3,1) codecs (explicitly excluding inter-camera cooperation bandwidth)
        def _eval_rs31_pair(qc_c, qd_c, beta_scope):
            dc_p = build_d_phase_cos_gpu(qc_c, gf_t)
            dd_p = build_d_phase_cos_gpu(qd_c, gf_t)
            res_c = {}
            for rx_name in ("feature_avg", "common_pose"):
                if rx_name == "common_pose":
                    sc_c = shared_pose_scores_from_dphase(dc_p, "60", masks=(7,))[7]
                    sc_d = shared_pose_scores_from_dphase(dd_p, "60", masks=(7,))[7]
                else:
                    sc_c = feature_avg_scores_gpu(qc_c, gf_t, "60", masks=(7,))[7]
                    sc_d = feature_avg_scores_gpu(qd_c, gf_t, "60", masks=(7,))[7]
                b3_info = fit_beta_bounded_gpu([sc_c], y_t)
                beta_records.append(dict(
                    scope=beta_scope, level=level, seed=seed, receiver=rx_name,
                    cal_mode="rs31_3view_analytical", spacing="60", subset_size=3,
                    beta=b3_info[0], underlying_beta1=b3_info[0],
                    hit_lower_bound=b3_info[1], hit_upper_bound=b3_info[2],
                    grad_at_beta=b3_info[3], cal_nll=b3_info[4], status=b3_info[5],
                ))
                lg_c = sc_c * b3_info[0]
                lp_c = lg_c[idx_t, y_t] - torch.logsumexp(lg_c, dim=1)
                cal_u111 = log100 + lp_c.reshape(N_REAL, 100, 24).mean(dim=(0, 2)).cpu().numpy()

                lg_d = sc_d * b3_info[0]
                lp_d = lg_d[idx_t, y_t] - torch.logsumexp(lg_d, dim=1)
                dev_u111 = log100 + lp_d.reshape(N_REAL, 100, 24).mean(dim=(0, 2)).cpu().numpy()

                rm = sc_d.max(dim=1, keepdim=True).values
                im = sc_d == rm
                acc3 = float(torch.where(im[idx_t, y_t], 1.0 / im.sum(dim=1).double(), 0.0).mean().item())
                res_c[rx_name] = dict(
                    acc3=acc3, nats3=float(dev_u111.mean()), beta3=b3_info[0],
                    cal_u111=cal_u111, dev_u111=dev_u111,
                )
            del dc_p, dd_p
            return res_c

        # 3. Analytical RS(3,1) PCA-256 FP32
        (mu_u, v256_u), meta_b, meta_err = _roundtrip_f32_meta(mu_f32, v256_f32)
        mu_t = torch.from_numpy(mu_u).cuda()
        v256_t = torch.from_numpy(v256_u).cuda()
        p32_gpu = {}
        for split_name, arr_t in (("cal", cal_f32_t), ("dev", dev_f32_t)):
            z_t = (arr_t - mu_t) @ v256_t
            xr_direct_t = z_t @ v256_t.T + mu_t
            z_np = np.ascontiguousarray(z_t.cpu().numpy(), dtype=np.float32)
            z_view_bytes = z_np.view(np.uint8).reshape(orig_shape[:-1] + (1024,))
            u0_bytes, n_pkts, pad_ok = pack_unpack_rs31_packets_60deg(z_view_bytes, 1024, 0, 3072)
            z_unp = np.frombuffer(u0_bytes.tobytes(), dtype=np.float32).reshape(n_vec, 256).copy()
            pay_err = 0.0 if np.array_equal(z_unp, z_np) else float(np.max(np.abs(z_unp - z_np)))
            xr_unp_t = torch.from_numpy(z_unp).cuda() @ v256_t.T + mu_t
            rec_err = float((xr_unp_t - xr_direct_t).abs().max().item())
            check(pay_err == 0.0 and rec_err == 0.0, "RS31 PCA256-FP32 round-trip error")
            _rec_stat("rs31_pca256_fp32_analytical", meta_b, meta_err, pay_err, rec_err, n_pkts, pad_ok)
            p32_gpu[split_name] = _l2_norm_f64_gpu(xr_unp_t)
        out["rs31_pca256_fp32_analytical"] = _eval_rs31_pair(p32_gpu["cal"], p32_gpu["dev"], "codec_rs31_pca256_fp32_analytical")
        del p32_gpu

        # 4. Analytical RS(3,1) PCA-256 INT8
        (mu_u2, v256_u2, z_lo_u, z_hi_u), meta_b, meta_err = _roundtrip_f32_meta(mu_f32, v256_f32, z_lo_f32, z_hi_f32)
        mu_t2 = torch.from_numpy(mu_u2).cuda()
        v256_t2 = torch.from_numpy(v256_u2).cuda()
        z_lo_t = torch.from_numpy(z_lo_u).cuda()
        z_span_t = (torch.from_numpy(z_hi_u).cuda() - z_lo_t).clamp_(min=1e-8)
        pi8_gpu = {}
        for split_name, arr_t in (("cal", cal_f32_t), ("dev", dev_f32_t)):
            z_t = (arr_t - mu_t2) @ v256_t2
            q_t = torch.round((z_t - z_lo_t) / z_span_t * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            xr_direct_t = ((q_t.float() / 255.0) * z_span_t + z_lo_t) @ v256_t2.T + mu_t2
            q_np = np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.uint8)
            q_view_bytes = q_np.reshape(orig_shape[:-1] + (256,))
            u0_bytes, n_pkts, pad_ok = pack_unpack_rs31_packets_60deg(q_view_bytes, 256, 0, 768)
            q_unp = np.frombuffer(u0_bytes.tobytes(), dtype=np.uint8).reshape(n_vec, 256).copy()
            pay_err = 0.0 if np.array_equal(q_unp, q_np) else float(np.max(np.abs(q_unp.astype(np.int16) - q_np.astype(np.int16))))
            xr_unp_t = ((torch.from_numpy(q_unp).cuda().float() / 255.0) * z_span_t + z_lo_t) @ v256_t2.T + mu_t2
            rec_err = float((xr_unp_t - xr_direct_t).abs().max().item())
            check(pay_err == 0.0 and rec_err == 0.0, "RS31 PCA256-INT8 round-trip error")
            _rec_stat("rs31_pca256_int8_analytical", meta_b, meta_err, pay_err, rec_err, n_pkts, pad_ok)
            pi8_gpu[split_name] = _l2_norm_f64_gpu(xr_unp_t)
        out["rs31_pca256_int8_analytical"] = _eval_rs31_pair(pi8_gpu["cal"], pi8_gpu["dev"], "codec_rs31_pca256_int8_analytical")
        del pi8_gpu

        # 5. Analytical RS(3,1) Full-768 2-bit (EXPLICIT 192 B = 1,536 zero-padding bits reconciled!)
        (x2_lo_u, x2_hi_u), meta_b, meta_err = _roundtrip_f32_meta(x2_lo_f32, x2_hi_f32)
        x2_lo_t = torch.from_numpy(x2_lo_u).cuda()
        x2_span_t = (torch.from_numpy(x2_hi_u).cuda() - x2_lo_t).clamp_(min=1e-8)
        b2_gpu = {}
        for split_name, arr_t in (("cal", cal_f32_t), ("dev", dev_f32_t)):
            q_t = torch.round((arr_t - x2_lo_t) / x2_span_t * 3.0).clamp_(0.0, 3.0).to(torch.uint8)
            xr_direct_t = (q_t.float() / 3.0) * x2_span_t + x2_lo_t
            q_np = np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.uint8)
            q4 = q_np.reshape(n_vec, 192, 4)
            packed_u8 = (q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)).astype(np.uint8)
            view_bytes = np.ascontiguousarray(packed_u8, dtype=np.uint8).reshape(orig_shape[:-1] + (192,))
            u0_bytes, n_pkts, pad_ok = pack_unpack_rs31_packets_60deg(view_bytes, 192, 192, 768)
            p_unp = np.frombuffer(u0_bytes.tobytes(), dtype=np.uint8).reshape(n_vec, 192)
            q_unp = np.stack([p_unp & 0x03, (p_unp >> 2) & 0x03, (p_unp >> 4) & 0x03, (p_unp >> 6) & 0x03], axis=2).reshape(n_vec, 768).astype(np.uint8)
            pay_err = 0.0 if np.array_equal(q_unp, q_np) else float(np.max(np.abs(q_unp.astype(np.int16) - q_np.astype(np.int16))))
            xr_unp_t = (torch.from_numpy(q_unp).cuda().float() / 3.0) * x2_span_t + x2_lo_t
            rec_err = float((xr_unp_t - xr_direct_t).abs().max().item())
            check(pay_err == 0.0 and rec_err == 0.0 and pad_ok, "RS31 Full768-2bit round-trip error")
            _rec_stat("rs31_full768_2bit_analytical", meta_b, meta_err, pay_err, rec_err, n_pkts, pad_ok)
            b2_gpu[split_name] = _l2_norm_f64_gpu(xr_unp_t)
        out["rs31_full768_2bit_analytical"] = _eval_rs31_pair(b2_gpu["cal"], b2_gpu["dev"], "codec_rs31_full768_2bit_analytical")

        del b2_gpu, cal_f32_t, dev_f32_t, gf_t, y_t, idx_t
        torch.cuda.empty_cache()
        return out

    return gtimer.add(_run_gpu, tag=f"S4_codecs_{level}_{seed}")


def evaluate_paired_interleaver_traces(frame_u_5seed, traces_all, int8_dev_u_agg, fp32_dev_u_agg):
    """
    Evaluate equal-wire-rate uncoded INT8 vs fixed reversible +1-block interleaved INT8
    on IDENTICAL paired 24-slot channel sequences (576,000 paired slots = 5 seeds x 3 real x 100 obj x 16 ep x 24 slots),
    explicitly charging the 1-slot (3-packet) flush/boundary cost.
    """
    np = STATE["np"]
    BOOT = STATE["BOOT"]
    # frame_u_5seed: (5, 3, 100, 24, 8) float64
    # traces_all:    (5, 3, 100, 16, 24) uint8 in 0..7
    n_s, n_r, n_o, n_ep, L = traces_all.shape
    check((n_s, n_r, n_o, L) == (5, 3, 100, TRACE_BURST_LEN), "Trace shape mismatch")

    # Vectorized exact gather across all 576,000 paired slots
    s_idx = np.arange(n_s)[:, None, None, None, None]
    r_idx = np.arange(n_r)[None, :, None, None, None]
    o_idx = np.arange(n_o)[None, None, :, None, None]
    t_all = np.arange(L)[None, None, None, None, :]
    t_int = np.arange(L - 1)[None, None, None, None, :]

    # Uncoded: 24 complete frames in 24 slots
    u_unc_slots = frame_u_5seed[s_idx, r_idx, o_idx, t_all, traces_all]  # (5, 3, 100, 16, 24)
    u_unc_obj = u_unc_slots.mean(axis=(0, 1, 3, 4))  # (100,) raw nats per channel slot

    # Causal +1-block interleaved: 23 complete frames in 24 slots (slot 23 is flush completion, 0 new frame -> divide sum by 24!)
    m_int = (traces_all[:, :, :, :, :-1] & 6) | (traces_all[:, :, :, :, 1:] & 1)  # (5, 3, 100, 16, 23)
    u_int_frames = frame_u_5seed[s_idx, r_idx, o_idx, t_int, m_int]  # (5, 3, 100, 16, 23)
    u_int_obj = u_int_frames.sum(axis=4).mean(axis=(0, 1, 3)) / float(L)  # (100,) raw nats per channel slot (explicit 1/24 flush charge!)

    # Normalize by paired INT8 single-view utility (primary) AND FP32 single-view utility (secondary check)
    u1_i8_obj = int8_dev_u_agg[:, [1, 2, 4]].mean(axis=1)
    u1_fp_obj = fp32_dev_u_agg[:, [1, 2, 4]].mean(axis=1)

    U_unc_pt = float(u_unc_obj.mean() / u1_i8_obj.mean())
    U_int_pt = float(u_int_obj.mean() / u1_i8_obj.mean())
    lam_pt = U_int_pt - U_unc_pt

    b_u1_i8 = BOOT @ u1_i8_obj
    b_unc = (BOOT @ u_unc_obj) / b_u1_i8
    b_int = (BOOT @ u_int_obj) / b_u1_i8
    b_lam = b_int - b_unc
    lam_ci = ci95_linear(b_lam)

    # Also FP32-normalized
    U_unc_fp = float(u_unc_obj.mean() / u1_fp_obj.mean())
    U_int_fp = float(u_int_obj.mean() / u1_fp_obj.mean())
    lam_fp_pt = U_int_fp - U_unc_fp
    b_u1_fp = BOOT @ u1_fp_obj
    lam_fp_ci = ci95_linear(((BOOT @ u_int_obj) - (BOOT @ u_unc_obj)) / b_u1_fp)

    # Analytical exact expectations for L=24 flushed and steady-state L->inf (diagnostic sanity check)
    ds_i8 = summarize_utility_vector(int8_dev_u_agg)
    g2_i8, g3_i8 = ds_i8["g2"], ds_i8["g3"]
    u_adj_i8 = ds_i8["u_pair_adj"]
    u_avg_i8 = 1.0 + g2_i8
    v_aaa_i8 = ds_i8["V_AAA"]
    v_int1_steady = 0.8125 + 0.5 * g2_i8 + 0.1875 * g3_i8 + 0.125 * (u_adj_i8 - u_avg_i8)
    v_int1_flushed_24 = (23.0 / 24.0) * v_int1_steady
    lam_analytical_flushed_24 = v_int1_flushed_24 - v_aaa_i8
    lam_analytical_steady = v_int1_steady - v_aaa_i8

    if lam_pt >= 0.001 and lam_ci[0] > 0.0:
        inter_verdict = "INTERLEAVING_SUPPORTED"
    elif lam_ci[1] < 0.0:
        inter_verdict = "INTERLEAVING_HARMFUL"
    else:
        inter_verdict = "INTERLEAVING_UNRESOLVED"

    return dict(
        burst_length_slots=L,
        episodes_per_run=n_ep,
        total_paired_slots=int(n_s * n_r * n_o * n_ep * L),
        uncoded_complete_frames_per_burst=L,
        interleaved_complete_frames_per_burst=L - 1,
        flush_packets_per_burst=3,
        wire_packets_per_burst_both=3 * L,
        wire_bits_per_burst_both=3 * L * (PKT_HEADER_BYTES + 768) * 8,
        fresh_channel_realizations_exclusive_to_interleaver=0,
        U_uncoded_int8=U_unc_pt,
        U_uncoded_int8_ci95=ci95_linear(b_unc),
        U_interleaved_int8=U_int_pt,
        U_interleaved_int8_ci95=ci95_linear(b_int),
        lambda_lat_star=lam_pt,
        lambda_lat_star_ci95=lam_ci,
        lambda_lat_star_fp32norm=lam_fp_pt,
        lambda_lat_star_fp32norm_ci95=lam_fp_ci,
        analytical_flushed_L24_lambda_lat_star=lam_analytical_flushed_24,
        analytical_steady_state_lambda_lat_star=lam_analytical_steady,
        interleaving_verdict=inter_verdict,
        _u_unc_obj=u_unc_obj,
        _u_int_obj=u_int_obj,
    )


def run_s4(info, gtimer):
    np = STATE["np"]
    P = STATE["P"]
    factorial = STATE["factorial"]
    dino_feats = STATE["dino_feats"]
    beta_records = STATE["beta_records"]
    primary_raw_store = STATE["primary_raw_store"]
    p_lvl = STATE["locked_primary_level"]

    # Add primary INT8 raw logit buckets
    for mk in (4, 6, 5, 7):
        primary_raw_store[f"int8_fa_cal_m{mk}"] = []
        primary_raw_store[f"int8_fa_eval_m{mk}"] = []

    # 1. Exact multinomial enumeration H in {4, 8, 16} + fast vs brute-force verification
    hist = {}
    cls_stats = {}
    for h in (4, 8, 16):
        hist[h] = enumerate_exact_multinomial(h)
        cls_stats[h] = hist[h]["stats"]

    # 2. Paired object-clustered 20,000-draw bootstrap matrix (PCG64 seed=20261229)
    rng_boot = np.random.Generator(np.random.PCG64(BOOT_SEED))
    draws_i32 = rng_boot.integers(100, size=(BOOT_DRAWS, 100), dtype=np.int32)
    draws_u8 = draws_i32.astype(np.uint8)
    boot_sha_i32 = hashlib.sha256(draws_i32.tobytes()).hexdigest()
    boot_sha_u8 = hashlib.sha256(draws_u8.tobytes()).hexdigest()
    BOOT = np.array([np.bincount(row, minlength=100) for row in draws_i32], dtype=np.float64) / 100.0
    STATE.update(BOOT=BOOT, draws_u8=draws_u8, boot_sha_i32=boot_sha_i32, boot_sha_u8=boot_sha_u8)
    summary["bootstrap_spec"]["draws_int32_sha256"] = boot_sha_i32
    summary["bootstrap_spec"]["draws_uint8_sha256"] = boot_sha_u8

    # 3. Aggregate 5-seed utilities & compute per-row summary stats across all 3 levels x 6 receivers x 2 betas x 3 spacings
    agg_u = {}
    row_stats = {}
    for lvl in LEVELS:
        for rx in RECEIVERS:
            for cm in CAL_MODES:
                for sp in SPACINGS:
                    cal_us = [factorial[(lvl, s)][(rx, cm, sp)]["cal_u"] for s in SEEDS]
                    dev_us = [factorial[(lvl, s)][(rx, cm, sp)]["dev_u"] for s in SEEDS]
                    dev_accs = [factorial[(lvl, s)][(rx, cm, sp)]["dev_acc"] for s in SEEDS]
                    cal_agg = np.mean(cal_us, axis=0)
                    dev_agg = np.mean(dev_us, axis=0)
                    acc_agg = np.mean(dev_accs, axis=0)
                    agg_u[(lvl, rx, cm, sp)] = (cal_agg, dev_agg, acc_agg)

                    for s_tag, cu, du, da in [
                        *((s, factorial[(lvl, s)][(rx, cm, sp)]["cal_u"],
                           factorial[(lvl, s)][(rx, cm, sp)]["dev_u"],
                           factorial[(lvl, s)][(rx, cm, sp)]["dev_acc"]) for s in SEEDS),
                        ("5seed_agg", cal_agg, dev_agg, acc_agg),
                    ]:
                        ds = summarize_utility_vector(du)
                        b_raw = BOOT @ du
                        denom = b_raw[:, [1, 2, 4]].mean(axis=1)
                        ok = denom > 1e-12
                        if ok.all():
                            bn = b_raw / denom[:, None]
                            k3_ci = ci95_linear(bn @ STATE["SIGNS"])
                            vaaa_ci = ci95_linear(bn @ (0.5 * (P[0] + P[1])))
                        else:
                            k3_ci = [None, None]
                            vaaa_ci = [None, None]
                        row_stats[(lvl, s_tag, rx, cm, sp)] = dict(
                            acc1=float(da[[1, 2, 4]].mean()),
                            acc2=float(da[[3, 5, 6]].mean()),
                            acc3=float(da[7]),
                            dev_sum=ds,
                            kappa3_ci95=k3_ci,
                            V_AAA_ci95=vaaa_ci,
                        )

    # Verify fast_exact_rates vs brute_force_rates on primary level & M1
    audit_max_diff = 0.0
    for lvl in LEVELS:
        cs_fa = summarize_utility_vector(agg_u[(lvl, "feature_avg", "subset_beta", "60")][0])
        u_cal = np.array(cs_fa["U_norm"], dtype=np.float64)
        cal_v = action_payoffs_single_w(u_cal, FROZEN_W)
        dc = (cal_v[:, 0] - cal_v[:, 1])[None, :]
        f1, s1, sh1 = fast_exact_rates(hist[16], dc)
        f2, s2, sh2 = brute_force_rates(hist[16], dc)
        audit_max_diff = max(
            audit_max_diff,
            float(np.max(np.abs(f1 - f2))),
            float(np.max(np.abs(s1 - s2))),
            float(np.max(np.abs(sh1 - sh2))),
        )
    check(audit_max_diff <= 1e-12, f"Fast vs brute-force H=16 mismatch: {audit_max_diff}")

    # 4. Evaluate Gate A & Gate B across ALL 3 levels (locked primary is confirmatory; M1 is zero-tuning transfer if != primary)
    gate_a_by_level = {}
    gate_b_by_level = {}
    for lvl in LEVELS:
        per_seed_fa = {
            s: (
                factorial[(lvl, s)][("feature_avg", "subset_beta", "60")]["cal_u"],
                factorial[(lvl, s)][("feature_avg", "subset_beta", "60")]["dev_u"],
            )
            for s in SEEDS
        }
        gate_a_by_level[lvl] = evaluate_gate_a_block(
            agg_u[(lvl, "feature_avg", "subset_beta", "60")][0],
            agg_u[(lvl, "feature_avg", "subset_beta", "60")][1],
            per_seed_fa,
            hist[16],
            w_val=FROZEN_W,
        )
        agg_u_lvl = {
            (rx, cm, sp): agg_u[(lvl, rx, cm, sp)]
            for rx in RECEIVERS for cm in CAL_MODES for sp in SPACINGS
        }
        gate_b_by_level[lvl] = evaluate_gate_b_block(agg_u_lvl)

    # 5. Deterministic paired channel sequences for +1-block interleaver (576,000 paired slots)
    rng_tr = np.random.Generator(np.random.PCG64(TRACE_SEED))
    traces_E = rng_tr.choice(8, size=(5, 3, 100, TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), p=P[0]).astype(np.uint8)
    traces_O = rng_tr.choice(8, size=(5, 3, 100, TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), p=P[1]).astype(np.uint8)
    traces_all = np.concatenate([traces_E, traces_O], axis=3)  # (5, 3, 100, 16, 24)
    traces_sha = hashlib.sha256(traces_all.tobytes()).hexdigest()

    # 6. Gate C: Real Serialized INT8 + Reversible +1-Block Interleaver + Analytical RS(3,1)
    CODEC_SPECS = {
        "uncoded_fp32": dict(
            classification="BASELINE_UNCOMPRESSED",
            header_bytes_per_packet=0, payload_bytes_per_view=3072, payload_bits_per_view=24576,
            views_per_packet=1, payload_bits_per_packet=24576,
            explicit_zero_pad_bytes_per_packet=0, explicit_zero_pad_bits_per_packet=0,
            total_wire_bytes_per_packet=3072, total_wire_bits_per_packet=24576,
            static_metadata_bytes=0, static_metadata_dtype="none",
            requires_3cam_cooperation=False,
        ),
        "uncoded_full768_int8": dict(
            classification="REAL_SERIALIZED_DEPLOYABLE",
            header_bytes_per_packet=PKT_HEADER_BYTES, header_format=PKT_HEADER_FMT,
            payload_bytes_per_view=768, payload_bits_per_view=6144,
            views_per_packet=1, payload_bits_per_packet=6144,
            explicit_zero_pad_bytes_per_packet=0, explicit_zero_pad_bits_per_packet=0,
            total_wire_bytes_per_packet=PKT_HEADER_BYTES + 768,
            total_wire_bits_per_packet=(PKT_HEADER_BYTES + 768) * 8,
            static_metadata_bytes=6144, static_metadata_fields="768xFP32 lo (zero_point) + 768xFP32 hi (scale=(hi-lo)/255)",
            static_metadata_dtype="float32",
            requires_3cam_cooperation=False,
        ),
        "rs31_pca256_fp32_analytical": dict(
            classification="ANALYTICAL_UPPER_BOUND_ONLY",
            disclaimer=RS31_ANALYTICAL_DISCLAIMER,
            header_bytes_per_packet=0, payload_bytes_per_view=1024, payload_bits_per_view=8192,
            views_per_packet=3, payload_bits_per_packet=24576,
            explicit_zero_pad_bytes_per_packet=0, explicit_zero_pad_bits_per_packet=0,
            total_wire_bytes_per_packet=3072, total_wire_bits_per_packet=24576,
            static_metadata_bytes=789504, static_metadata_dtype="float32",
            requires_3cam_cooperation=True,
            inter_camera_cooperation_bandwidth_excluded=True,
        ),
        "rs31_pca256_int8_analytical": dict(
            classification="ANALYTICAL_UPPER_BOUND_ONLY",
            disclaimer=RS31_ANALYTICAL_DISCLAIMER,
            header_bytes_per_packet=0, payload_bytes_per_view=256, payload_bits_per_view=2048,
            views_per_packet=3, payload_bits_per_packet=6144,
            explicit_zero_pad_bytes_per_packet=0, explicit_zero_pad_bits_per_packet=0,
            total_wire_bytes_per_packet=768, total_wire_bits_per_packet=6144,
            static_metadata_bytes=791552, static_metadata_dtype="float32",
            requires_3cam_cooperation=True,
            inter_camera_cooperation_bandwidth_excluded=True,
        ),
        "rs31_full768_2bit_analytical": dict(
            classification="ANALYTICAL_UPPER_BOUND_ONLY",
            disclaimer=RS31_ANALYTICAL_DISCLAIMER,
            header_bytes_per_packet=0, payload_bytes_per_view=192, payload_bits_per_view=1536,
            views_per_packet=3, payload_bits_per_packet=4608,
            explicit_zero_pad_bytes_per_packet=192, explicit_zero_pad_bits_per_packet=1536,
            total_wire_bytes_per_packet=768, total_wire_bits_per_packet=6144,
            static_metadata_bytes=6144, static_metadata_dtype="float32",
            requires_3cam_cooperation=True,
            inter_camera_cooperation_bandwidth_excluded=True,
            inherited_1536_padding_bits_reconciled=True,
        ),
    }
    rt_stats = {
        cname: dict(
            **spec,
            runs=0,
            total_packets_checked=0,
            static_metadata_bytes_verified=0,
            max_meta_roundtrip_abs_diff=0.0,
            max_payload_roundtrip_abs_diff=0.0,
            max_recon_roundtrip_abs_diff=0.0,
            all_pad_bytes_zero=True,
        )
        for cname, spec in CODEC_SPECS.items()
    }

    gal_d = dino_feats["gal"]
    codec_seed_store = {}
    gate_c_by_level = {}
    primary_int8_frame_u_5seed = None
    primary_interleaver_traces_res = None
    byte_interleaver_verify = None

    for lvl in LEVELS:
        seed_outs = []
        for s_idx, s in enumerate(SEEDS):
            assert_time_budget("S4", est_unit_s=2.0, tag=f"S4_codecs_{lvl}_{s}")
            so = eval_codecs_one_seed(
                lvl, s, s_idx,
                dino_feats[(lvl, s)]["cal"], dino_feats[(lvl, s)]["dev"], gal_d,
                gtimer, beta_records, rt_stats, primary_raw_store, traces_all,
            )
            codec_seed_store[(lvl, s)] = so
            seed_outs.append(so)
            if lvl == p_lvl and s_idx == 0:
                byte_interleaver_verify = so.get("byte_interleaver_verify")

        # Aggregate INT8 utilities for primary receiver (feature_avg, subset_beta, 60 deg)
        i8_cal_agg = np.mean([so["uncoded_full768_int8"][("feature_avg", "subset_beta")]["cal_u"] for so in seed_outs], axis=0)
        i8_dev_agg = np.mean([so["uncoded_full768_int8"][("feature_avg", "subset_beta")]["dev_u"] for so in seed_outs], axis=0)
        fp_cal_agg, fp_dev_agg, _ = agg_u[(lvl, "feature_avg", "subset_beta", "60")]

        # Evaluate INT8 Gate A (Full vs Six-Stat) & INT8 vs FP32 fidelity
        per_seed_i8 = {
            s: (
                codec_seed_store[(lvl, s)]["uncoded_full768_int8"][("feature_avg", "subset_beta")]["cal_u"],
                codec_seed_store[(lvl, s)]["uncoded_full768_int8"][("feature_avg", "subset_beta")]["dev_u"],
            )
            for s in SEEDS
        }
        i8_gate_a = evaluate_gate_a_block(i8_cal_agg, i8_dev_agg, per_seed_i8, hist[16], w_val=FROZEN_W)

        # Matched uncoded primary policy fidelity: U_INT8 - U_FP32 (both FP32-normalized common scale AND self-normalized, for Full policy & static AAA)
        fp_boot_F = gate_a_by_level[lvl]["_boot_F"]
        fp_pt_F = gate_a_by_level[lvl]["F"]
        i8_full_r = i8_gate_a["_full_r"]
        i8_F_fpnorm_pt, i8_F_fpnorm_b, _ = eval_policy_utility_boot(i8_dev_agg, i8_full_r, FROZEN_W, norm_u_obj=fp_dev_agg)
        i8_F_self_pt = i8_gate_a["F"]
        i8_F_self_b = i8_gate_a["_boot_F"]

        d_F_fpnorm_pt = i8_F_fpnorm_pt - fp_pt_F
        d_F_fpnorm_ci = ci95_linear(i8_F_fpnorm_b - fp_boot_F)
        d_F_self_pt = i8_F_self_pt - fp_pt_F
        d_F_self_ci = ci95_linear(i8_F_self_b - fp_boot_F)

        # Also static V_AAA INT8 vs FP32
        aaa_r = np.array([1.0, 1.0], dtype=np.float64)
        fp_vaaa_pt, fp_vaaa_b, _ = eval_policy_utility_boot(fp_dev_agg, aaa_r, FROZEN_W)
        i8_vaaa_fpnorm_pt, i8_vaaa_fpnorm_b, _ = eval_policy_utility_boot(i8_dev_agg, aaa_r, FROZEN_W, norm_u_obj=fp_dev_agg)
        d_vaaa_fpnorm_pt = i8_vaaa_fpnorm_pt - fp_vaaa_pt
        d_vaaa_fpnorm_ci = ci95_linear(i8_vaaa_fpnorm_b - fp_vaaa_b)

        # Paired reversible +1-block interleaver on 576,000 paired slots
        frame_u_5seed = np.stack([so["int8_fa_sub_frame_u"] for so in seed_outs], axis=0)  # (5, 3, 100, 24, 8)
        inter_res = evaluate_paired_interleaver_traces(frame_u_5seed, traces_all, i8_dev_agg, fp_dev_agg)
        if lvl == p_lvl:
            primary_int8_frame_u_5seed = frame_u_5seed
            primary_interleaver_traces_res = inter_res

        # Analytical-only RS(3,1) summaries (explicitly excluding inter-camera cooperation bandwidth)
        rs31_analytical = {}
        u1_fp_pt = float(fp_dev_agg.mean(0)[[1, 2, 4]].mean())
        u1_i8_pt = float(i8_dev_agg.mean(0)[[1, 2, 4]].mean())
        b_u1_fp = (BOOT @ fp_dev_agg)[:, [1, 2, 4]].mean(axis=1)
        b_u1_i8 = (BOOT @ i8_dev_agg)[:, [1, 2, 4]].mean(axis=1)
        i8_vaaa_self_pt, i8_vaaa_self_b, _ = eval_policy_utility_boot(i8_dev_agg, aaa_r, FROZEN_W)

        for ckey in ("rs31_pca256_fp32_analytical", "rs31_pca256_int8_analytical", "rs31_full768_2bit_analytical"):
            u111_agg = np.mean([so[ckey]["feature_avg"]["dev_u111"] for so in seed_outs], axis=0)
            acc3_m = float(np.mean([so[ckey]["feature_avg"]["acc3"] for so in seed_outs]))
            v_fpnorm = 0.6875 * (float(u111_agg.mean()) / u1_fp_pt)
            v_i8norm = 0.6875 * (float(u111_agg.mean()) / u1_i8_pt)
            b_u111 = BOOT @ u111_agg
            rs31_analytical[ckey] = dict(
                classification="ANALYTICAL_UPPER_BOUND_ONLY",
                disclaimer=RS31_ANALYTICAL_DISCLAIMER,
                inter_camera_cooperation_bandwidth_excluded=True,
                acc3=acc3_m,
                nats3=float(u111_agg.mean()),
                V_rs31_fp32norm=v_fpnorm,
                delta_vs_fp32_V_AAA=v_fpnorm - fp_vaaa_pt,
                delta_vs_fp32_V_AAA_ci95=ci95_linear(0.6875 * (b_u111 / b_u1_fp) - fp_vaaa_b),
                V_rs31_int8norm=v_i8norm,
                delta_vs_int8_V_AAA=v_i8norm - i8_vaaa_self_pt,
                delta_vs_int8_V_AAA_ci95=ci95_linear(0.6875 * (b_u111 / b_u1_i8) - i8_vaaa_self_b),
            )

        c_fidelity = bool(d_F_fpnorm_ci[0] > -0.005)
        c_int8_fs = bool(i8_gate_a["F_minus_S_ci95"][0] > 0.0)
        c_rt = all(
            rt_stats[k]["max_meta_roundtrip_abs_diff"] == 0.0
            and rt_stats[k]["max_payload_roundtrip_abs_diff"] == 0.0
            and rt_stats[k]["max_recon_roundtrip_abs_diff"] == 0.0
            and rt_stats[k]["all_pad_bytes_zero"]
            for k in rt_stats
        )
        gate_c_codec_pass = bool(c_fidelity and c_int8_fs and c_rt)

        # Strip private numpy boot arrays before storing in JSON-ready dict
        i8_gate_a_clean = {k: v for k, v in i8_gate_a.items() if not k.startswith("_")}
        inter_res_clean = {k: v for k, v in inter_res.items() if not k.startswith("_")}

        gate_c_by_level[lvl] = dict(
            codec_fidelity=dict(
                U_FP32_Full=fp_pt_F,
                U_INT8_Full_fp32norm=i8_F_fpnorm_pt,
                delta_U_INT8_minus_FP32_fp32norm=d_F_fpnorm_pt,
                delta_U_INT8_minus_FP32_fp32norm_ci95=d_F_fpnorm_ci,
                U_INT8_Full_selfnorm=i8_F_self_pt,
                delta_U_INT8_minus_FP32_selfnorm=d_F_self_pt,
                delta_U_INT8_minus_FP32_selfnorm_ci95=d_F_self_ci,
                delta_V_AAA_INT8_minus_FP32_fp32norm=d_vaaa_fpnorm_pt,
                delta_V_AAA_INT8_minus_FP32_fp32norm_ci95=d_vaaa_fpnorm_ci,
                int8_acc1=float(np.mean([so["uncoded_full768_int8"][("feature_avg", "subset_beta")]["acc1"] for so in seed_outs])),
                int8_acc3=float(np.mean([so["uncoded_full768_int8"][("feature_avg", "subset_beta")]["acc3"] for so in seed_outs])),
                int8_kappa3=summarize_utility_vector(i8_dev_agg)["kappa3"],
                int8_meta_stats_seed2401=seed_outs[0]["int8_meta_stats"],
            ),
            int8_law22_full_vs_six=i8_gate_a_clean,
            interleaver_1blk_paired_traces=inter_res_clean,
            rs31_analytical_upper_bounds=rs31_analytical,
            criteria=dict(
                L_U_INT8_minus_U_FP32_gt_neg0_005=c_fidelity,
                L_INT8_F_minus_S_gt_0=c_int8_fs,
                clean_roundtrip_exact_zero_err=c_rt,
            ),
            gate_c_codec_fidelity_pass=gate_c_codec_pass,
            interleaving_verdict=inter_res_clean["interleaving_verdict"],
            _u_unc_obj=inter_res["_u_unc_obj"],
            _u_int_obj=inter_res["_u_int_obj"],
        )

    # Verify zero round-trip error across all 5 codecs
    for cname, st in rt_stats.items():
        check(st["max_meta_roundtrip_abs_diff"] == 0.0, f"Meta round-trip error {cname}")
        check(st["max_payload_roundtrip_abs_diff"] == 0.0, f"Payload round-trip error {cname}")
        check(st["max_recon_roundtrip_abs_diff"] == 0.0, f"Recon round-trip error {cname}")
        check(st["all_pad_bytes_zero"], f"Padding zero check failed {cname}")

    # Clean private numpy arrays from gate_a_by_level
    gate_a_clean = {
        lvl: {k: v for k, v in d.items() if not k.startswith("_")}
        for lvl, d in gate_a_by_level.items()
    }
    gate_c_clean = {
        lvl: {k: v for k, v in d.items() if not k.startswith("_")}
        for lvl, d in gate_c_by_level.items()
    }

    # Section 7 Tentative Outcome (Provisional status ALWAYS PENDING_INDEPENDENT_AUDIT!)
    p_ga = gate_a_clean[p_lvl]["gate_a_pass"]
    p_gb = gate_b_by_level[p_lvl]["gate_b_pass"]
    p_gc = gate_c_clean[p_lvl]["gate_c_codec_fidelity_pass"]
    p_inter = gate_c_clean[p_lvl]["interleaving_verdict"]

    if not STATE["s3_eligible"]:
        tentative = "OUT_OF_REGIME_INCONCLUSIVE"
    elif p_ga and p_gb and p_gc:
        tentative = "TENTATIVE_PASS_PHASE_B_EXTERNAL_TRANSFER_PENDING_AUDIT"
    elif p_ga and (not p_gb):
        tentative = "TENTATIVE_A_PASS_B_FAIL_MECHANISM_UNCONFIRMED_PENDING_AUDIT"
    elif p_gb and (not p_ga):
        tentative = "TENTATIVE_B_PASS_A_FAIL_ADAPTIVE_UTILITY_UNCONFIRMED_PENDING_AUDIT"
    else:
        tentative = "TENTATIVE_FAIL_PHASE_B_TRANSFER_PENDING_AUDIT"

    summary["tentative_outcome"] = tentative
    summary["verdict"] = "PENDING_INDEPENDENT_AUDIT"
    summary["status"] = "PENDING_INDEPENDENT_AUDIT"

    gate_summary = dict(
        experiment="R28-C1",
        status="PENDING_INDEPENDENT_AUDIT",
        tentative_outcome=tentative,
        locked_primary_level=p_lvl,
        s3_eligibility_passed=STATE["s3_eligible"],
        calib_primary_acc1=STATE["calib_level_records"][p_lvl]["acc1_5seed_mean"],
        confirm_primary_acc1=STATE["a_confirm_primary"],
        zero_tuning_exact_M1_is_distinct=(p_lvl != "M1"),
        primary_gate_verdicts=dict(
            gate_a_pass=p_ga,
            gate_b_pass=p_gb,
            gate_b_classification=gate_b_by_level[p_lvl]["mechanism_classification"],
            gate_c_codec_fidelity_pass=p_gc,
            gate_c_interleaving_verdict=p_inter,
        ),
        primary=dict(
            level=p_lvl,
            gate_a=gate_a_clean[p_lvl],
            gate_b=gate_b_by_level[p_lvl],
            gate_c=gate_c_clean[p_lvl],
        ),
        exact_M1_zero_tuning_transfer=dict(
            level="M1",
            gate_a=gate_a_clean["M1"],
            gate_b=gate_b_by_level["M1"],
            gate_c=gate_c_clean["M1"],
        ),
        all_levels=dict(
            gate_a=gate_a_clean,
            gate_b=gate_b_by_level,
            gate_c=gate_c_clean,
        ),
        framing_and_roundtrip_ledger=rt_stats,
        byte_level_interleaver_verification=byte_interleaver_verify,
        paired_channel_trace_spec=dict(
            generator="PCG64",
            seed=TRACE_SEED,
            shape=list(traces_all.shape),
            dtype="uint8",
            episodes_E=TRACE_EPISODES_PER_REGIME,
            episodes_O=TRACE_EPISODES_PER_REGIME,
            burst_len=TRACE_BURST_LEN,
            total_paired_slots=int(traces_all.size),
            traces_sha256=traces_sha,
        ),
        r26_administrative_closures=R26_ADMIN_CLOSURES,
    )

    STATE.update(
        agg_u=agg_u,
        row_stats=row_stats,
        cls_stats=cls_stats,
        audit_max_diff=audit_max_diff,
        gate_summary=gate_summary,
        codec_seed_store=codec_seed_store,
        gate_c_raw=gate_c_by_level,
        traces_all=traces_all,
        traces_sha=traces_sha,
        primary_int8_frame_u_5seed=primary_int8_frame_u_5seed,
        rt_stats=rt_stats,
    )

    info.update(
        exact_multinomial_stats=cls_stats,
        fast_vs_bruteforce_H16_max_abs_diff=audit_max_diff,
        bootstrap_draws_int32_sha256=boot_sha_i32,
        bootstrap_draws_uint8_sha256=boot_sha_u8,
        locked_primary_level=p_lvl,
        primary_gate_verdicts=gate_summary["primary_gate_verdicts"],
        tentative_outcome=tentative,
        byte_level_interleaver_verification=byte_interleaver_verify,
    )


# =============================================================================
# S5 — LOSSLESS EXPORTS, FRESH <=1e-12 SELF-REPLAY & EXTERNAL SHA-256 LEDGER
# =============================================================================
def write_csv_lossless(filename, rows):
    path = WORK / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            out_r = {}
            for k, v in r.items():
                if v is None:
                    out_r[k] = ""
                elif isinstance(v, float):
                    out_r[k] = f64_str(v)
                else:
                    out_r[k] = v
            w.writerow(out_r)
    return dict(path=str(path), rows=len(rows), bytes=path.stat().st_size, sha256=sha256_file(path))


def write_csv_gz_lossless(filename, header, row_iter):
    path = WORK / filename
    n_rows = 0
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6, newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in row_iter:
            w.writerow(row)
            n_rows += 1
    return dict(path=str(path), rows=n_rows, bytes=path.stat().st_size, sha256=sha256_file(path))


def build_report(replay_res):
    gs = STATE["gate_summary"]
    p_lvl = gs["locked_primary_level"]
    pg = gs["primary"]
    ga, gb, gc = pg["gate_a"], pg["gate_b"], pg["gate_c"]
    s1 = summary["stages"].get("S1", {})
    s2 = summary["stages"].get("S2", {})
    s3 = summary["stages"].get("S3", {})

    def fmt(v, n=6):
        return "—" if v is None else f"{v:.{n}f}"

    def fmt_ci(ci, n=6):
        if not ci or ci[0] is None:
            return "—"
        return f"[{ci[0]:.{n}f}, {ci[1]:.{n}f}]"

    lines = [
        "# R28-C1 · Stage-3 Phase-B Out-of-Dataset Validation (`DINOv2-wReg-B` on Official `ALOI-VIEW`)",
        "",
        f"**Provisional Status:** `{summary['status']}`  ",
        f"**Tentative Section 7 Outcome:** `{summary['tentative_outcome']}`  ",
        f"**Locked Primary Optical Level (from `ALOI-CALIB` S2):** `{p_lvl}` (`a_calib = {fmt(gs['calib_primary_acc1'], 6)}`, `a_confirm = {fmt(gs['confirm_primary_acc1'], 6)}`, `S3 Eligible = {gs['s3_eligibility_passed']}`)  ",
        f"**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)",
        "",
        "## 1. R26 Administrative Closures (Bound into Registration)",
        "",
        f"- **P1-2 (`CLOSED_BY_RESTRICTED_CLAIM`)**: {R26_ADMIN_CLOSURES['P1_2']['binding_restriction']}",
        f"- **P2-2 (`CLOSED_BY_DISCLOSURE`)**: {R26_ADMIN_CLOSURES['P2_2']['binding_disclosure']}",
        "",
        "## 2. S1 Integrity, Staged Custody & S2 Operating-Point Lock (`R28_S2_amendment_codex.md`)",
        "",
        f"- `ALOI-CALIB` manifest SHA-256: `{EXPECTED_CALIB_MANIFEST_SHA256}` (`7,200` images verified, `0` symlinks, `192×144 -> +24/+24 black pad -> 128×128 bicubic`).",
        f"- `ALOI-CONFIRM` manifest SHA-256: `{EXPECTED_CONFIRM_MANIFEST_SHA256}` (`7,200` images verified, `0` object overlap with `ALOI-CALIB`, unlocked strictly AFTER S2 PASS).",
        f"- `DINOv2-wReg-B` `model.safetensors` SHA-256: `{EXPECTED_DINO_SHA256}`.",
        f"- Reference operating point: `a_ref = 6007/36000 = {A_REF:.6f}`, eligible band `[3307/36000, 8707/36000] = [{A_ELIG_LO:.6f}, {A_ELIG_HI:.6f}]`.",
        "",
        "| Level | Blur σ | Cutout | Noise σ | `ALOI-CALIB` 5-Seed `fa` Acc1 | `|Acc1 - a_ref|` | S2 Eligible | `ALOI-CONFIRM` 5-Seed `fa` Acc1 | Selected |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    c_lvls = s2.get("calib_levels", {})
    cf_lvls = s3.get("confirm_acc1_by_level", {})
    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        cl = c_lvls.get(lvl, {})
        cfl = cf_lvls.get(lvl, {})
        lines.append(
            f"| `{lvl}` | {cfg['blur_sigma']:.2f} | {cfg['cutout']}×{cfg['cutout']} | {cfg['noise_sigma']:.2f} | "
            f"{fmt(cl.get('acc1_5seed_mean'), 6)} | {fmt(cl.get('abs_diff_from_a_ref'), 6)} | "
            f"`{cl.get('eligible')}` | {fmt(cfl.get('feature_avg'), 6)} | "
            f"{'**PRIMARY**' if lvl == p_lvl else '—'} |"
        )

    lines.extend([
        "",
        f"## 3. Gate A — Law 22 Transfer (`{p_lvl}`, `feature_avg`, `subset_beta`, `60°`, `H=16`, `w=0.23`)",
        "",
        f"**Gate A Verdict:** `{'PASS' if ga['gate_a_pass'] else 'FAIL'}`",
        "",
        "| Metric | Point Estimate | 95% Paired CI (`20,000` draws, `PCG64(20261229)`) | Criterion | Pass |",
        "|---|---:|---|---|---|",
        f"| `F` (Full) | {fmt(ga['F'])} | {fmt_ci(ga['F_ci95'])} | — | — |",
        f"| `S` (Exact Six-Stat) | {fmt(ga['S'])} | {fmt_ci(ga['S_ci95'])} | — | — |",
        f"| `Q` (Cond. Shuffle) | {fmt(ga['Q'])} | {fmt_ci(ga['Q_ci95'])} | — | — |",
        f"| `BestStatic` (`{ga['best_static_action']}`) | {fmt(ga['BestStatic'])} | {fmt_ci(ga['BestStatic_ci95'])} | — | — |",
        f"| `F - S` | {fmt(ga['F_minus_S'])} | {fmt_ci(ga['F_minus_S_ci95'])} | `>= 0.001` & `L > 0` | `{ga['criteria']['F_minus_S_ge_0_001'] and ga['criteria']['L_F_minus_S_gt_0']}` |",
        f"| Seeds with `F - S > 0` | `{ga['seeds_F_minus_S_gt_0']}/5` | — | `5/5` | `{ga['criteria']['all_5_seeds_F_minus_S_gt_0']}` |",
        f"| `F - Q` | {fmt(ga['F_minus_Q'])} | {fmt_ci(ga['F_minus_Q_ci95'])} | `L > 0` | `{ga['criteria']['L_F_minus_Q_gt_0']}` |",
        f"| `Q - S` (uncapped removal `{fmt(ga['shuffle_removal_uncapped'], 4)}`) | {fmt(ga['Q_minus_S'])} | {fmt_ci(ga['Q_minus_S_ci95'])} | `<= 0.10(F - S)` | `{ga['criteria']['Q_minus_S_le_0_10_F_minus_S']}` |",
        f"| `F - BestStatic` | {fmt(ga['F_minus_BestStatic'])} | {fmt_ci(ga['F_minus_BestStatic_ci95'])} | `L > 0` | `{ga['criteria']['L_F_minus_BestStatic_gt_0']}` |",
        "",
    ])

    if p_lvl != "M1":
        m1_ga = gs["exact_M1_zero_tuning_transfer"]["gate_a"]
        lines.extend([
            f"### Zero-Tuning Exact-`M1` Transfer (Separate from Operating-Point-Matched `{p_lvl}`)",
            f"- `M1` `F - S = {fmt(m1_ga['F_minus_S'])}` {fmt_ci(m1_ga['F_minus_S_ci95'])} (`{m1_ga['seeds_F_minus_S_gt_0']}/5` seeds), `F - Q = {fmt(m1_ga['F_minus_Q'])}` {fmt_ci(m1_ga['F_minus_Q_ci95'])}, `F - BestStatic = {fmt(m1_ga['F_minus_BestStatic'])}` {fmt_ci(m1_ga['F_minus_BestStatic_ci95'])}, Gate A pass = `{m1_ga['gate_a_pass']}`.",
            "",
        ])

    lines.extend([
        f"## 4. Gate B — Law 24A Suppression & Ordered/Reversed 3-Way Decomposition (`{p_lvl}`, `60°`)",
        "",
        f"**Gate B Verdict:** `{'PASS' if gb['gate_b_pass'] else 'FAIL'}` (`{gb['mechanism_classification']}`)",
        "",
        "| Term | Point Estimate | 95% Paired CI | Share of `T` | Criterion | Pass |",
        "|---|---:|---|---:|---|---|",
        f"| `T = K_{{I,0}} - K_{{C,1}}` | {fmt(gb['T'])} | {fmt_ci(gb['T_ci95'])} | 100.00% | `>= 0.10` & `L > 0` | `{gb['criteria']['T_ge_0_10_and_L_T_gt_0']}` |",
        f"| Ordered `R = K_{{I,0}} - K_{{W,0}}` | {fmt(gb['ordered']['R'])} | {fmt_ci(gb['ordered']['R_ci95'])} | {fmt(gb['ordered']['R_share']*100, 2) + '%' if gb['ordered']['R_share'] is not None else '—'} | `L > 0` | `{gb['criteria']['L_R_gt_0']}` |",
        f"| Ordered `A = K_{{W,0}} - K_{{C,0}}` | {fmt(gb['ordered']['A'])} | {fmt_ci(gb['ordered']['A_ci95'])} | {fmt(gb['ordered']['A_share']*100, 2) + '%' if gb['ordered']['A_share'] is not None else '—'} | `L > 0` | `{gb['criteria']['L_A_gt_0']}` |",
        f"| Ordered `B = K_{{C,0}} - K_{{C,1}}` | {fmt(gb['ordered']['B'])} | {fmt_ci(gb['ordered']['B_ci95'])} | {fmt(gb['ordered']['B_share']*100, 2) + '%' if gb['ordered']['B_share'] is not None else '—'} | `L > 0` | `{gb['criteria']['L_B_gt_0']}` |",
        f"| Reversed `R' = K_{{I,1}} - K_{{W,1}}` | {fmt(gb['reversed']['R_prime'])} | {fmt_ci(gb['reversed']['R_prime_ci95'])} | {fmt(gb['reversed']['R_prime_share']*100, 2) + '%' if gb['reversed']['R_prime_share'] is not None else '—'} | Reported | — |",
        f"| Reversed `A' = K_{{W,1}} - K_{{C,1}}` | {fmt(gb['reversed']['A_prime'])} | {fmt_ci(gb['reversed']['A_prime_ci95'])} | {fmt(gb['reversed']['A_prime_share']*100, 2) + '%' if gb['reversed']['A_prime_share'] is not None else '—'} | Reported | — |",
        f"| Reversed `B' = K_{{I,0}} - K_{{I,1}}` | {fmt(gb['reversed']['B_prime'])} | {fmt_ci(gb['reversed']['B_prime_ci95'])} | {fmt(gb['reversed']['B_prime_share']*100, 2) + '%' if gb['reversed']['B_prime_share'] is not None else '—'} | Reported | — |",
        f"| Interaction `J = B' - B` | {fmt(gb['J'])} | {fmt_ci(gb['J_ci95'])} | — | `U < 0` | `{gb['criteria']['U_J_lt_0']}` |",
        f"| `|K_{{fa,1}}| - |K_{{C,1}}|` | {fmt(gb['abs_suppression_fa_minus_C'])} | {fmt_ci(gb['abs_suppression_fa_minus_C_ci95'])} | — | `>= 0.05` & `L > 0` | `{gb['criteria']['abs_suppression_ge_0_05_and_L_gt_0']}` |",
        f"| `T_{{60}} - T_{{0D}}` (`T_{{0D}} = {fmt(gb['T_0D'])}`) | {fmt(gb['T_60_minus_T_0D'])} | {fmt_ci(gb['T_60_minus_T_0D_ci95'])} | — | `L > 0` | `{gb['criteria']['L_T60_minus_T0D_gt_0']}` |",
        f"| `T_{{60}} - T_{{0I}}` (`T_{{0I}} = {fmt(gb['T_0I'])}`) | {fmt(gb['T_60_minus_T_0I'])} | {fmt_ci(gb['T_60_minus_T_0I_ci95'])} | — | `L > 0` | `{gb['criteria']['L_T60_minus_T0I_gt_0']}` |",
        f"| Telescoping errors (ord / rev) | `{gb['telescoping_error_ordered']:.2e}` / `{gb['telescoping_error_reversed']:.2e}` | — | — | `<= 1e-12` | `{gb['criteria']['telescoping_le_1e_12']}` |",
        "",
        f"## 5. Gate C — Real Serialized INT8 Codec, Reversible `+1`-Block Interleaver & Analytical `RS(3,1)` (`{p_lvl}`)",
        "",
        f"**Gate C Codec Fidelity Verdict:** `{'PASS' if gc['gate_c_codec_fidelity_pass'] else 'FAIL'}`  ",
        f"**Gate C Interleaving Verdict (Separate Engineering Finding):** `{gc['interleaving_verdict']}`",
        "",
        f"- **INT8 vs FP32 Matched Primary Policy Fidelity**: `ΔU = {fmt(gc['codec_fidelity']['delta_U_INT8_minus_FP32_fp32norm'])}` {fmt_ci(gc['codec_fidelity']['delta_U_INT8_minus_FP32_fp32norm_ci95'])} (criterion `L > -0.005`: `{gc['criteria']['L_U_INT8_minus_U_FP32_gt_neg0_005']}`).",
        f"- **Serialized INT8 Law 22 `F - S`**: `{fmt(gc['int8_law22_full_vs_six']['F_minus_S'])}` {fmt_ci(gc['int8_law22_full_vs_six']['F_minus_S_ci95'])} (criterion `L > 0`: `{gc['criteria']['L_INT8_F_minus_S_gt_0']}`).",
        f"- **Reversible `+1`-Block Interleaver (`576,000` paired slots, `L=24` bursts, `3` flush packets/burst, equal `451,584` wire bits/burst, `0` exclusive realizations)**:",
        f"  - `U_uncoded = {fmt(gc['interleaver_1blk_paired_traces']['U_uncoded_int8'])}`, `U_interleaved = {fmt(gc['interleaver_1blk_paired_traces']['U_interleaved_int8'])}`, `λ*_lat = {fmt(gc['interleaver_1blk_paired_traces']['lambda_lat_star'])}` {fmt_ci(gc['interleaver_1blk_paired_traces']['lambda_lat_star_ci95'])}.",
        f"  - Analytical check: flushed `L=24` `λ* = {fmt(gc['interleaver_1blk_paired_traces']['analytical_flushed_L24_lambda_lat_star'])}`, steady-state `L->inf` `λ* = {fmt(gc['interleaver_1blk_paired_traces']['analytical_steady_state_lambda_lat_star'])}`. ",
        f"- **Analytical-Only `RS(3,1)` Upper Bounds** (*{RS31_ANALYTICAL_DISCLAIMER}*):",
    ])
    for ckey, rv in gc["rs31_analytical_upper_bounds"].items():
        lines.append(
            f"  - `{ckey}` (`excludes inter-camera cooperation bandwidth`): `Acc3 = {fmt(rv['acc3'], 4)}`, `V_fp32norm = {fmt(rv['V_rs31_fp32norm'])}`, `Δ vs FP32 V_AAA = {fmt(rv['delta_vs_fp32_V_AAA'])}` {fmt_ci(rv['delta_vs_fp32_V_AAA_ci95'])}."
        )

    lines.extend([
        "",
        "## 6. S5 Fresh Self-Replay Verification & Resource Ledger",
        "",
        f"- **Fresh Disk Self-Replay (`replay_r28_c1_from_disk.py`)**: `max_abs_diff = {replay_res['max_abs_diff']:.3e}` (`<= 1e-12`: `{replay_res['pass_1e_12']}`), including direct beta refit from `primary_raw_logits.npz` (`max_beta_refit_diff = {replay_res['max_beta_refit_diff']:.3e}`) and 576,000-slot paired trace replay (`max_trace_diff = {replay_res['max_trace_diff']:.3e}`).",
        "",
        "| Stage | Result | Wall s | CPU s | GPU s | Peak Alloc GiB | Peak Res GiB | Cumul Mono s / Cap s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["compute_ledger"]:
        lines.append(
            f"| `{row['stage']}` | `{row['result']}` | {row['wall_s']:.2f} | {row['cpu_s']:.2f} | "
            f"{row['gpu_s']:.2f} | {row['peak_allocated_gib']:.3f} | {row['peak_reserved_gib']:.3f} | "
            f"{row['cumulative_wall_s']:.2f} / {row['cap_s']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_s5(info, gtimer):
    np = STATE["np"]
    factorial = STATE["factorial"]
    row_stats = STATE["row_stats"]
    beta_records = STATE["beta_records"]
    gate_summary = STATE["gate_summary"]
    codec_seed_store = STATE["codec_seed_store"]
    gate_c_raw = STATE["gate_c_raw"]
    primary_raw_store = STATE["primary_raw_store"]
    p_lvl = STATE["locked_primary_level"]

    # 1. per_object_utilities.csv.gz (lossless repr() float64)
    per_obj_header = [
        "level", "seed", "receiver", "cal_mode", "spacing", "obj_id",
        "cal_001", "cal_010", "cal_011", "cal_100", "cal_101", "cal_110", "cal_111",
        "eval_001", "eval_010", "eval_011", "eval_100", "eval_101", "eval_110", "eval_111",
    ]

    def _gen_per_obj():
        for lvl in LEVELS:
            for seed in SEEDS:
                rmap = factorial[(lvl, seed)]
                for rx in RECEIVERS:
                    for cm in CAL_MODES:
                        for sp in SPACINGS:
                            cu = rmap[(rx, cm, sp)]["cal_u"]
                            du = rmap[(rx, cm, sp)]["dev_u"]
                            for o in range(100):
                                yield [
                                    lvl, seed, rx, cm, sp, o + 1,
                                    *[f64_str(cu[o, m]) for m in range(1, 8)],
                                    *[f64_str(du[o, m]) for m in range(1, 8)],
                                ]

    # 2. codec_per_object_utilities.csv.gz (lossless repr() float64)
    codec_obj_header = [
        "codec", "level", "seed", "receiver", "cal_mode", "spacing", "obj_id",
        "cal_001", "cal_010", "cal_011", "cal_100", "cal_101", "cal_110", "cal_111",
        "eval_001", "eval_010", "eval_011", "eval_100", "eval_101", "eval_110", "eval_111",
    ]

    def _gen_codec_obj():
        for lvl in LEVELS:
            for seed in SEEDS:
                fmap = factorial[(lvl, seed)]
                cs = codec_seed_store[(lvl, seed)]
                for rx in ("feature_avg", "common_pose"):
                    for cm in CAL_MODES:
                        cu = fmap[(rx, cm, "60")]["cal_u"]
                        du = fmap[(rx, cm, "60")]["dev_u"]
                        for o in range(100):
                            yield [
                                "uncoded_fp32", lvl, seed, rx, cm, "60", o + 1,
                                *[f64_str(cu[o, m]) for m in range(1, 8)],
                                *[f64_str(du[o, m]) for m in range(1, 8)],
                            ]
                    for cm in CAL_MODES:
                        cu = cs["uncoded_full768_int8"][(rx, cm)]["cal_u"]
                        du = cs["uncoded_full768_int8"][(rx, cm)]["dev_u"]
                        for o in range(100):
                            yield [
                                "uncoded_full768_int8", lvl, seed, rx, cm, "60", o + 1,
                                *[f64_str(cu[o, m]) for m in range(1, 8)],
                                *[f64_str(du[o, m]) for m in range(1, 8)],
                            ]
                    for ckey in ("rs31_pca256_fp32_analytical", "rs31_pca256_int8_analytical", "rs31_full768_2bit_analytical"):
                        cu111 = cs[ckey][rx]["cal_u111"]
                        du111 = cs[ckey][rx]["dev_u111"]
                        for o in range(100):
                            yield [
                                ckey, lvl, seed, rx, "rs31_3view_analytical", "60", o + 1,
                                "", "", "", "", "", "", f64_str(cu111[o]),
                                "", "", "", "", "", "", f64_str(du111[o]),
                            ]
            # Paired-trace per-object slot utilities (5-seed aggregate, raw nats/slot in eval_111 col)
            u_unc = gate_c_raw[lvl]["_u_unc_obj"]
            u_int = gate_c_raw[lvl]["_u_int_obj"]
            for cname, arr in (("paired_trace_uncoded_int8", u_unc), ("paired_trace_interleaved_1blk_int8", u_int)):
                for o in range(100):
                    yield [
                        cname, lvl, "5seed_agg", "feature_avg", "subset_beta", "60", o + 1,
                        "", "", "", "", "", "", "",
                        "", "", "", "", "", "", f64_str(arr[o]),
                    ]

    # 3. factorial_results_5seed.csv (lossless repr() float64)
    fac_rows = []
    for lvl in LEVELS:
        for s_tag in (*SEEDS, "5seed_agg"):
            for rx in RECEIVERS:
                for cm in CAL_MODES:
                    for sp in SPACINGS:
                        rs = row_stats[(lvl, s_tag, rx, cm, sp)]
                        ds = rs["dev_sum"]
                        fac_rows.append(dict(
                            level=lvl, seed=s_tag, receiver=rx, cal_mode=cm, spacing=sp,
                            acc1=rs["acc1"], acc2=rs["acc2"], acc3=rs["acc3"],
                            nats1=ds["nats1"], nats2=ds["nats2"], nats3=ds["nats3"],
                            u_pair_adj=ds.get("u_pair_adj"), u_pair_wide=ds.get("u_pair_wide"),
                            g2=ds["g2"], g3=ds["g3"], kappa3=ds["kappa3"],
                            kappa3_ci95_lo=rs["kappa3_ci95"][0], kappa3_ci95_hi=rs["kappa3_ci95"][1],
                            V_AAA=ds["V_AAA"],
                            V_AAA_ci95_lo=rs["V_AAA_ci95"][0], V_AAA_ci95_hi=rs["V_AAA_ci95"][1],
                            E_L=ds["E_L"], E_H=ds["E_H"],
                        ))

    tables_meta = dict(
        per_object_utilities=write_csv_gz_lossless("per_object_utilities.csv.gz", per_obj_header, _gen_per_obj()),
        codec_per_object_utilities=write_csv_gz_lossless("codec_per_object_utilities.csv.gz", codec_obj_header, _gen_codec_obj()),
        fitted_betas=write_csv_lossless("fitted_betas.csv", beta_records),
        factorial_results_5seed=write_csv_lossless("factorial_results_5seed.csv", fac_rows),
    )

    # 4. gate_results_summary.json, h16_exact_tables.json, boot_indices_digest.json, boot_indices_u8.npy
    (WORK / "gate_results_summary.json").write_text(json.dumps(sanitize_json(gate_summary), indent=2, allow_nan=False))

    h16_tables = dict(
        channel_pmfs=dict(E=STATE["P"][0].tolist(), O=STATE["P"][1].tolist()),
        exact_multinomial_enumeration=STATE["cls_stats"],
        fast_vs_bruteforce_H16_max_abs_diff=STATE["audit_max_diff"],
        locked_primary_level=p_lvl,
        primary_gate_a_tables=gate_summary["primary"]["gate_a"],
        all_levels_gate_a_tables=gate_summary["all_levels"]["gate_a"],
    )
    (WORK / "h16_exact_tables.json").write_text(json.dumps(sanitize_json(h16_tables), indent=2, allow_nan=False))

    np.save(WORK / "boot_indices_u8.npy", STATE["draws_u8"])
    boot_digest = dict(
        generator="PCG64",
        seed=BOOT_SEED,
        draws=BOOT_DRAWS,
        n_objects=100,
        quantile_method="linear",
        ci_levels=[0.025, 0.975],
        call_signature="np.random.Generator(np.random.PCG64(20261229)).integers(100, size=(20000, 100), dtype=np.int32)",
        draws_int32_sha256=STATE["boot_sha_i32"],
        draws_uint8_sha256=STATE["boot_sha_u8"],
        boot_indices_u8_npy_sha256=sha256_file(WORK / "boot_indices_u8.npy"),
        first_5_rows=STATE["draws_u8"][:5].tolist(),
    )
    (WORK / "boot_indices_digest.json").write_text(json.dumps(boot_digest, indent=2, allow_nan=False))

    # 5. paired_channel_traces.npz, int8_frame_utilities.npz, primary_raw_logits.npz (uncompressed for speed!)
    np.savez_compressed(
        WORK / "paired_channel_traces.npz",
        traces=STATE["traces_all"],
        regime_is_O=np.array([0] * TRACE_EPISODES_PER_REGIME + [1] * TRACE_EPISODES_PER_REGIME, dtype=np.uint8),
        seeds=np.array(SEEDS, dtype=np.int64),
    )
    np.savez(
        WORK / "int8_frame_utilities.npz",
        frame_u=STATE["primary_int8_frame_u_5seed"],
        seeds=np.array(SEEDS, dtype=np.int64),
        primary_level=np.array(p_lvl),
    )

    raw_npz_dict = dict(
        y=np.tile(np.repeat(np.arange(100, dtype=np.int64), 24), N_REAL),
        seeds=np.array(SEEDS, dtype=np.int64),
        primary_level=np.array(p_lvl),
    )
    for k, arr_list in primary_raw_store.items():
        check(len(arr_list) == len(SEEDS), f"Missing seeds in primary_raw_store[{k}]: {len(arr_list)}")
        raw_npz_dict[k] = np.stack(arr_list, axis=0)  # (5, 7200, 100) float64
    np.savez(WORK / "primary_raw_logits.npz", **raw_npz_dict)
    del raw_npz_dict

    log_access("export_sealed_artifacts", WORK, extra=dict(primary_level=p_lvl))

    # 6. Fresh CPU-only self-replay directly from sealed disk exports (asserting <= 1e-12!)
    assert_time_budget("S5", est_unit_s=25.0, tag="S5_self_replay")
    replay_script = WORK / "replay_r28_c1_from_disk.py"
    check(replay_script.exists(), f"Missing self-replay script: {replay_script}")
    env_replay = dict(os.environ)
    env_replay["CUDA_VISIBLE_DEVICES"] = ""
    proc_r = subprocess.run(
        [str(PYTHON_BIN), "-B", str(replay_script)],
        cwd=str(WORK),
        env=env_replay,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_r.returncode != 0:
        raise RuntimeError(f"Fresh disk self-replay FAILED (rc={proc_r.returncode}):\nSTDOUT:\n{proc_r.stdout}\nSTDERR:\n{proc_r.stderr}")
    replay_res = json.loads((WORK / "self_replay_receipt.json").read_text(encoding="utf-8"))
    check(replay_res["pass_1e_12"] and replay_res["max_abs_diff"] <= 1e-12, f"Self-replay tolerance failed: {replay_res}")

    STATE["replay_res"] = replay_res
    info.update(
        tables=tables_meta,
        primary_raw_logits_bytes=(WORK / "primary_raw_logits.npz").stat().st_size,
        self_replay=replay_res,
    )


def run_stage(stage_name, fn):
    STATE["current_stage"] = stage_name
    st_mono = EXTERNAL_START_MONO if stage_name == "S1" else time.monotonic()
    st_cpu = 0.0 if stage_name == "S1" else proc_cpu()
    gtimer = GpuTimer()
    info = summary["stages"][stage_name] = {}
    ok = True
    try:
        assert_time_budget(stage_name, est_unit_s=0.0, tag=f"{stage_name}_start")
        fn(info, gtimer)
        sample_and_assert_vram(f"{stage_name}_end")
        cum_w = elapsed_mono()
        if cum_w > CAPS[stage_name]:
            raise ResourceBreachError(f"{stage_name} exceeded cumulative wall cap: {cum_w:.3f}s > {CAPS[stage_name]:.3f}s")
        info["result"] = "PASS"
    except ResourceBreachError as exc:
        ok = False
        info["result"] = "KILL_STOP_RESOURCE_BREACH"
        info["error"] = f"{type(exc).__name__}: {exc}"
        set_stop(stage_name, info["error"], verdict_override="KILL_STOP_RESOURCE_BREACH")
    except FirewallViolationError as exc:
        ok = False
        info["result"] = "INVALID_OR_KILL_STOP"
        info["error"] = f"{type(exc).__name__}: {exc}"
        set_stop(stage_name, info["error"], verdict_override="INVALID_OR_KILL_STOP")
    except OperatingPointUnresolvedError as exc:
        ok = False
        info["result"] = "OPERATING_POINT_UNRESOLVED"
        info["error"] = str(exc)
        set_stop(stage_name, str(exc), verdict_override="OPERATING_POINT_UNRESOLVED")
    except Exception as exc:
        ok = False
        info["result"] = "ERROR"
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["traceback"] = traceback.format_exc()
        set_stop(stage_name, info["error"], verdict_override="KILL_STOP_IMPLEMENTATION")
    finally:
        w = time.monotonic() - st_mono
        c = proc_cpu() - st_cpu
        cum_w = elapsed_mono()
        p_alloc, p_res = STATE["peak_alloc_gib"], STATE["peak_res_gib"]
        entry = dict(
            stage=stage_name,
            wall_s=round(w, 4),
            cpu_s=round(c, 4),
            gpu_s=round(gtimer.gpu_s, 4),
            peak_allocated_gib=round(p_alloc, 4),
            peak_reserved_gib=round(p_res, 4),
            cumulative_wall_s=round(cum_w, 4),
            cap_s=CAPS[stage_name],
            result=info.get("result", "ERROR"),
        )
        summary["compute_ledger"].append(entry)
        with (WORK / "compute_charge.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, allow_nan=False) + "\n")
        print(json.dumps(entry), info.get("error", ""), flush=True)
    return ok


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    (WORK / "compute_charge.jsonl").write_text("", encoding="utf-8")
    (WORK / "access_receipts.jsonl").write_text("", encoding="utf-8")
    log_access("pilot_start", WORK, extra=dict(external_start_mono=EXTERNAL_START_MONO))

    stage_plan = (
        ("S1", run_s1),
        ("S2", run_s2),
        ("S3", run_s3),
        ("S4", run_s4),
        ("S5", run_s5),
    )
    for stage_name, fn in stage_plan:
        ok = run_stage(stage_name, fn)
        if not ok:
            break

    # Write PILOT_REPORT.md if S5 succeeded (or minimal stop report if stopped early)
    if STATE.get("gate_summary") and STATE.get("replay_res"):
        (WORK / "PILOT_REPORT.md").write_text(build_report(STATE["replay_res"]), encoding="utf-8")
    else:
        stop_md = (
            f"# R28-C1 Stopped at {summary.get('stop_stage')}\n\n"
            f"- **Verdict**: `{summary['verdict']}`\n"
            f"- **Reason**: `{summary.get('stop_reason')}`\n"
            f"- **ALOI-CONFIRM Unlocked**: `{STATE['confirm_unlocked']}`\n"
            f"- **Peak Allocated GiB**: `{STATE['peak_alloc_gib']:.4f}`\n"
            f"- **Peak Reserved GiB**: `{STATE['peak_res_gib']:.4f}`\n"
        )
        (WORK / "PILOT_REPORT.md").write_text(stop_md, encoding="utf-8")

    # Final resource check & totals BEFORE writing pilot_summary.json and external sha256_ledger.json
    total_wall = elapsed_mono()
    total_cpu = proc_cpu()
    total_gpu = sum(r["gpu_s"] for r in summary["compute_ledger"])
    p_alloc, p_res = STATE["peak_alloc_gib"], STATE["peak_res_gib"]
    if total_wall > CAPS["S5"] or p_alloc > MAX_VRAM_GIB or p_res > MAX_VRAM_GIB:
        summary["verdict"] = "KILL_STOP_RESOURCE_BREACH"
        summary["tentative_outcome"] = "KILL_STOP_RESOURCE_BREACH"
        summary["status"] = "KILL_STOP_RESOURCE_BREACH"

    total_entry = dict(
        stage="TOTAL",
        wall_s=round(total_wall, 4),
        cpu_s=round(total_cpu, 4),
        gpu_s=round(total_gpu, 4),
        gpu_hours_wall_charged=round(total_wall / 3600.0, 6),
        peak_allocated_gib=round(p_alloc, 4),
        peak_reserved_gib=round(p_res, 4),
        cumulative_wall_s=round(total_wall, 4),
        cap_s=CAPS["S5"],
        result=summary["verdict"],
    )
    with (WORK / "compute_charge.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(total_entry, allow_nan=False) + "\n")
    summary["totals"] = total_entry
    (WORK / "pilot_summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8")

    # External non-self-embedding SHA-256 ledger hashing EVERY finalized artifact (excluding itself!)
    ledger_files = {}
    for p in sorted(WORK.iterdir()):
        if p.is_file() and p.name != "sha256_ledger.json":
            ledger_files[p.name] = dict(bytes=p.stat().st_size, sha256=sha256_file(p))
    ledger = dict(
        experiment="R28-C1",
        status=summary["status"],
        tentative_outcome=summary["tentative_outcome"],
        verdict=summary["verdict"],
        locked_holdouts_opened=0,
        non_self_embedding=True,
        file_count=len(ledger_files),
        files=ledger_files,
    )
    (WORK / "sha256_ledger.json").write_text(json.dumps(ledger, indent=2, allow_nan=False), encoding="utf-8")

    # Final post-ledger wall check (must remain <= 720.000 s!)
    final_wall = elapsed_mono()
    print(
        f"DONE status={summary['status']} tentative={summary['tentative_outcome']} "
        f"primary={STATE['locked_primary_level']} wall_s={final_wall:.3f} "
        f"peak_alloc_gib={p_alloc:.4f} peak_res_gib={p_res:.4f}",
        flush=True,
    )
    if final_wall > CAPS["S5"] or summary["verdict"] == "KILL_STOP_RESOURCE_BREACH":
        sys.exit(2)


if __name__ == "__main__":
    main()
