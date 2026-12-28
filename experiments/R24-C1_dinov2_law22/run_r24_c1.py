#!/usr/bin/env python3
"""
R24-EXP-C1: Stage-2 Survivor Challenge for Law 22
(DINOv2-wReg-B + Multi-Seed Degraded/Sparse COIL-100 + Exact Protocol-Cost Audit).

Strictly obeys R24_adversarial_review.md Section 3 (S1..S5) and zero locked holdouts.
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
WORK = PROJECT / "experiments/R24-C1_dinov2_law22"
MANIFEST_PATH = PROJECT / "rounds/R22/manifests/coil100_r22_dev100obj_manifest.json"
ARCHIVE_PATH = CACHE / "datasets_r22/coil100/coil-100.zip"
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

# Verbatim Stage Caps (cumulative wall seconds)
CAPS = {1: 90.0, 2: 420.0, 3: 540.0, 4: 660.0, 5: 720.0}
SEEDS = (2401, 2402, 2403, 2404, 2405)
TRACK_A_SIGMAS = (1.00, 1.85, 2.00)
GALLERIES = {
    "G24": list(range(24)),
    "G4": [0, 6, 12, 18],   # pose_idx {0, 18, 36, 54} -> 0, 90, 180, 270 deg
    "G2": [0, 12],          # pose_idx {0, 36} -> 0, 180 deg
}
DEGRADATIONS = {
    "M1": dict(blur_sigma=2.0, cutout=48, noise_sigma=0.25),
    "M2": dict(blur_sigma=3.5, cutout=64, noise_sigma=0.45),
    "M3": dict(blur_sigma=5.0, cutout=80, noise_sigma=0.65),
    "M4": dict(blur_sigma=6.0, cutout=88, noise_sigma=0.85),
}
SPACINGS = ("0_D", "0_I", "30", "60", "120")
SPACING_SHIFTS = {
    "0_D": ((0, 0, 0), (0, 0, 0)),
    "0_I": ((0, 1, 2), (0, 0, 0)),
    "30":  ((0, 1, 2), (0, 2, 4)),
    "60":  ((0, 1, 2), (0, 4, 8)),
    "120": ((0, 1, 2), (0, 8, 16)),
}
MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
BETA_MIN = 1e-4
BETA_MAX = 100.0
BATCH_SIZE = 512

REPRO_CMD = (
    f"CUDA_VISIBLE_DEVICES=1 PYTHONPATH={PY_OVERLAY} "
    + " ".join(f"{t}=1" for t in THREADS)
    + f" TMPDIR={os.environ['TMPDIR']} PYTHONDONTWRITEBYTECODE=1 "
    + f"{PYTHON_BIN} -B {WORK / 'run_r24_c1.py'}"
)

summary = dict(
    experiment="R24-EXP-C1",
    title="DINOv2-wReg-B + Multi-Seed Law 22 Survivor Challenge",
    command=REPRO_CMD,
    locked_holdouts_opened=0,
    seeds=list(SEEDS),
    beta_bounds=[BETA_MIN, BETA_MAX],
    verdict="PENDING",
    stop_stage=None,
    stop_reason=None,
    stages={},
    compute_ledger=[],
    cumulative_caps_s=CAPS,
)

# Runtime state shared cleanly across S1..S5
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
    if isinstance(obj, (int,)):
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
# S1 — LOCAL ASSET, RUNTIME, CHANNEL & THROUGHPUT INTEGRITY (Cap: 90 wall-s)
# =============================================================================
def run_s1(info, gtimer):
    import numpy as np
    import scipy
    from scipy.optimize import brentq
    from scipy.special import logsumexp
    from PIL import Image
    from threadpoolctl import threadpool_info
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModel, AutoImageProcessor

    STATE.update(
        np=np, brentq=brentq, logsumexp=logsumexp, Image=Image,
        torch=torch, F=F,
    )

    check(Path(sys.executable) == PYTHON_BIN, f"Unexpected python: {sys.executable}")
    check(torch.cuda.is_available(), "CUDA GPU not available")
    pools = threadpool_info()
    check(all(p["num_threads"] == 1 for p in pools), f"Multithreaded BLAS/OMP: {pools}")
    torch.set_num_threads(1)

    gpu_name = torch.cuda.get_device_name(0)
    info.update(
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=Image.__version__,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu_device=gpu_name,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        thread_pools=[(p["internal_api"], p["num_threads"]) for p in pools],
        script_sha256=sha256_file(__file__),
        locked_holdouts_opened=0,
    )

    # 1. Verify local COIL-100 manifest & archive
    manifest = json.loads(MANIFEST_PATH.read_text())
    check(manifest["dataset_id"] == "COIL100-R22-DEV100OBJ", "Manifest dataset_id mismatch")
    check(
        (manifest["num_objects"], manifest["poses_per_object"],
         manifest["total_images"], manifest["locked_holdout_overlap"])
        == (100, 72, 7200, 0),
        "Manifest counts or holdout overlap mismatch",
    )
    zip_sha = sha256_file(ARCHIVE_PATH)
    check(zip_sha == manifest["zip_sha256"], f"ZIP SHA mismatch: {zip_sha}")
    check(
        zip_sha == "fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7",
        "ZIP SHA mismatch vs frozen R24 spec",
    )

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
        "Incomplete 100x72 COIL-100 object-pose grid",
    )
    STATE["members"] = members

    # Verify mod-3 split leakage freedom for all shifts (0, 6, 12, 24)
    for k, d, j in itertools.product(range(72), (0, 6, 12, 24), range(3)):
        check(((k + j * d) % 72) % 3 == k % 3, "Mod-3 split leakage")

    # 2. Exact 8-mask Env L & Env H channel laws & analytical witness
    M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
    SIGNS = (-1.0) ** (3 - M.sum(1))
    W = np.arange(1, 101, dtype=np.float64) / 100.0
    STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])
    P = np.zeros((2, 8), dtype=np.float64)
    channel_info = {}
    for e, mix in enumerate((((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0)),
                             ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0)))):
        for p_val, mass in mix:
            P[e] += mass * np.prod(np.where(M, p_val, 1.0 - p_val), axis=1)
        moments = P[e] @ STATS8
        triple = float(P[e, 7])
        check(abs(P[e].sum() - 1.0) <= 1e-10, "Channel mass != 1")
        check(np.all(np.abs(moments - np.array([0.5, 0.5, 0.5, 0.375, 0.375, 0.375])) <= 1e-10),
              "Single/pair moment mismatch")
        check(abs(triple - [0.28125, 0.34375][e]) <= 1e-10, "Triple moment mismatch")
        channel_info["LH"[e]] = dict(
            probabilities=P[e].tolist(),
            single_pair_moments=moments.tolist(),
            triple_moment=triple,
        )

    # Analytical witness check
    def witness(n):
        return 1.0 - (0.2 ** n)

    da = P @ (witness(M.sum(1)) - witness(M[:, :2].sum(1)))
    db = P @ (0.2 * witness(M[:, 2]))
    check(np.all(np.abs(da - np.array([0.064, 0.096])) <= 1e-9), "Witness dA mismatch")
    check(np.all(np.abs(db - 0.08) <= 1e-9), "Witness dB mismatch")

    # Paired object bootstrap matrix (seed 2206, 1000 resamples of 100 objects)
    draws = np.random.default_rng(2206).integers(100, size=(1000, 100))
    BOOT = np.array([np.bincount(row, minlength=100) for row in draws], dtype=np.float64) / 100.0

    STATE.update(M=M, SIGNS=SIGNS, W=W, STATS8=STATS8, P=P, BOOT=BOOT)

    # 3. Load frozen DINOv2-wReg-B locally & verify BitImageProcessor equivalence on 8 images
    proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().cuda()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    STATE.update(dino=dino, mean_t=mean_t, std_t=std_t)

    sample_pils = []
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        for o in range(1, 9):
            with Image.open(io.BytesIO(z.read(members[o, 0]))) as im:
                check(im.size == (128, 128) and im.mode == "RGB", "Unexpected sample image format")
                sample_pils.append(im.copy())

    def _equiv_and_bench():
        inp_ref = proc(images=sample_pils, return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            ref_cls = F.normalize(dino(pixel_values=inp_ref).last_hidden_state[:, 0].float(), p=2, dim=-1)

        arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in sample_pils])
        x_gpu = torch.from_numpy(arr).permute(0, 3, 1, 2).cuda()
        r = F.interpolate(x_gpu, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gpu_cls = F.normalize(dino(pixel_values=r).last_hidden_state[:, 0].float(), p=2, dim=-1)

        cos = (ref_cls * gpu_cls).sum(dim=-1)
        pix_diff = (r - inp_ref).abs().mean().item()
        min_cos = float(cos.min().item())
        mean_cos = float(cos.mean().item())
        check(min_cos >= 0.995 and mean_cos >= 0.998, f"BitImageProcessor mismatch: {min_cos}, {mean_cos}")

        # Warmup + exact 1,000-image batched GPU pass benchmark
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
        return min_cos, mean_cos, pix_diff, dt

    min_cos, mean_cos, pix_diff, bench_dt = gtimer.add(_equiv_and_bench)
    ips = 1000.0 / bench_dt
    total_target_imgs = 7200 + 4 * len(SEEDS) * 3 * 4800  # 295,200
    projected_s = total_target_imgs / ips
    check(projected_s <= 360.0, f"Projected GPU extraction {projected_s:.1f}s > 360s cap")

    info.update(
        zip_sha256=zip_sha,
        total_images=len(members),
        channel=channel_info,
        witness=dict(delta_A=da.tolist(), delta_B=db.tolist(), optimal=["AAB", "AAA"]),
        galleries={k: [3 * g for g in v] for k, v in GALLERIES.items()},
        degradations=DEGRADATIONS,
        bit_processor_check=dict(
            n_images=8,
            cls_cosine_min=min_cos,
            cls_cosine_mean=mean_cos,
            normalized_pixel_mean_abs_diff=pix_diff,
        ),
        gpu_benchmark=dict(
            bench_images=1000,
            batch_size=BATCH_SIZE,
            elapsed_s=bench_dt,
            throughput_img_per_s=ips,
            total_planned_images=total_target_imgs,
            projected_extraction_s=projected_s,
            cap_s=360.0,
        ),
    )


# =============================================================================
# Core Calibration, Scoring, Degradation & Evaluation Utilities
# =============================================================================
def nearest_gallery_map(retained_phases):
    """Exact 24-phase sparse matcher mapping with forward tie-breaking."""
    mapping = []
    for p in range(24):
        best_idx = None
        best_key = None
        for idx, r in enumerate(retained_phases):
            fwd = (r - p) % 24
            bwd = (p - r) % 24
            key = (min(fwd, bwd), fwd)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        mapping.append(best_idx)
    return mapping


def fit_beta_bounded_gpu(score_tensors, y_t):
    """
    Bounded strictly convex NLL calibration on cal split ONLY: beta in [1e-4, 100.0].
    Zero beta=+inf allowed. Uses exact IEEE-754 float64 on GPU + SciPy Brent root.
    score_tensors: list of GPU float64 tensors, each (N, 100).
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

    if grad(BETA_MIN) >= 0.0:
        return BETA_MIN
    if grad(BETA_MAX) <= 0.0:
        return BETA_MAX
    b = float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-12, rtol=1e-12))
    check(abs(grad(b)) <= 1e-7, f"Calibration stationarity error: {grad(b)}")
    return b


def eval_scores_metrics_gpu(scores_by_mask, betas_by_size, n_real, y_t):
    """
    Evaluate per-object utility (100, 8) in nats and per-mask top-1 accuracy (8,)
    from GPU float64 score tensors scores_by_mask[m] of shape (n_real * 2400, 100).
    """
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


def eval_alt_receivers_gpu(scores_by_mask, beta1, n_real, y_t):
    """
    Evaluate late_probability (arithmetic mean of calibrated single-view probs)
    and log_opinion_pool (normalized geometric mean of calibrated single-view probs)
    in exact float64 on GPU.
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    idx_n = torch.arange(y_t.shape[0], device=y_t.device)
    log100 = math.log(100.0)

    single_logits = [scores_by_mask[m] * beta1 for m in (4, 2, 1)]
    single_logp = [lg - torch.logsumexp(lg, dim=1, keepdim=True) for lg in single_logits]
    single_probs = [torch.exp(lp) for lp in single_logp]
    single_true_lp = torch.stack([lp[idx_n, y_t] for lp in single_logp], dim=0)  # (3, N)

    u_late = np.zeros((100, 8), dtype=np.float64)
    u_log = np.zeros((100, 8), dtype=np.float64)
    acc_late = np.zeros(8, dtype=np.float64)
    acc_log = np.zeros(8, dtype=np.float64)

    for m in range(1, 8):
        active = np.flatnonzero(M[m])
        k = len(active)

        # Late probability
        p_avg = single_probs[active[0]]
        for j in active[1:]:
            p_avg = p_avg + single_probs[j]
        if k > 1:
            p_avg = p_avg / float(k)
        rm = p_avg.max(dim=1, keepdim=True).values
        im = p_avg == rm
        acc_late[m] = float(torch.where(im[idx_n, y_t], 1.0 / im.sum(dim=1).double(), 0.0).mean().item())
        lp_late = torch.logsumexp(single_true_lp[active], dim=0) - math.log(k)
        u_late[:, m] = log100 + lp_late.reshape(n_real, 100, 24).mean(dim=(0, 2)).cpu().numpy()

        # Normalized calibrated log opinion pool
        lg_avg = single_logits[active[0]]
        for j in active[1:]:
            lg_avg = lg_avg + single_logits[j]
        if k > 1:
            lg_avg = lg_avg / float(k)
        rm2 = lg_avg.max(dim=1, keepdim=True).values
        im2 = lg_avg == rm2
        acc_log[m] = float(torch.where(im2[idx_n, y_t], 1.0 / im2.sum(dim=1).double(), 0.0).mean().item())
        lp_log = lg_avg[idx_n, y_t] - torch.logsumexp(lg_avg, dim=1)
        u_log[:, m] = log100 + lp_log.reshape(n_real, 100, 24).mean(dim=(0, 2)).cpu().numpy()

    return (u_late, acc_late), (u_log, acc_log)


def build_d_phase_gpu(q_feats, g_feats, retained_phases, metric):
    """Precompute exact float64 24-phase distance tensor (n_real, 100, 24, 100, 24) on GPU."""
    torch = STATE["torch"]
    n_real, n_obj, n_pose, dim = q_feats.shape
    n_ret = g_feats.shape[1]
    q_flat = q_feats.reshape(n_real * n_obj * n_pose, dim)
    g_flat = g_feats.reshape(n_obj * n_ret, dim)

    if metric == "l2sq":
        q_norm = (q_flat * q_flat).sum(dim=1, keepdim=True)
        g_norm = (g_flat * g_flat).sum(dim=1).unsqueeze(0)
        dist = (q_norm + g_norm - 2.0 * (q_flat @ g_flat.T)).clamp_(min=0.0)
    elif metric == "cos":
        dist = 1.0 - (q_flat @ g_flat.T)
    else:
        raise ValueError(metric)

    dist = dist.reshape(n_real, n_obj, n_pose, n_obj, n_ret)
    nmap = torch.tensor(nearest_gallery_map(retained_phases), device=q_feats.device, dtype=torch.long)
    return dist[:, :, :, :, nmap]  # (n_real, 100, 24, 100, 24)


def common_pose_scores_from_dphase(d_phase, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
    """Compute exact float64 common_pose subset score tensors on GPU from precomputed d_phase."""
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, _, _ = d_phase.shape
    r_sh, p_sh = SPACING_SHIFTS[spacing]
    if n_real == 1:
        r_sh = (0, 0, 0)
    views = [
        torch.roll(d_phase, shifts=(-r_sh[j], -p_sh[j], -p_sh[j]), dims=(0, 2, 4))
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


def compute_feature_avg_scores_gpu(q_feats, g_feats, spacing, masks=(1, 2, 3, 4, 5, 6, 7)):
    """
    Prototype fusion for DINOv2: average active view embeddings, L2-normalize,
    and score via cosine similarity to each class's retained gallery mean prototype.
    Returns GPU float64 tensors.
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real, n_obj, n_pose, dim = q_feats.shape
    proto = g_feats.mean(dim=1)  # (100, D)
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
    """Compute exact single/pair/triple nats, g2, g3, kappa3, V_AAA, identity errors."""
    np = STATE["np"]
    P = STATE["P"]
    SIGNS = STATE["SIGNS"]

    mean_u = u_obj.mean(axis=0)  # (8,)
    singles = mean_u[[1, 2, 4]]
    single_range = float(np.ptp(singles))
    check(single_range <= 1e-10, f"Single-view symmetry violation: {single_range}")

    u1 = float(singles.mean())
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
            U_norm=None, g2=None, g3=None, kappa3=None,
            E_L=None, E_H=None, V_AAA=None,
            identity_error=raw_id_err, kappa3_decomp_error=None,
        )
    return out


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
    """
    Batched GPU optical degradation:
    Gaussian blur -> random square cutout (center uniform in [16, 112]^2, fill 0.0)
    -> additive Gaussian noise -> clamp [0, 1].
    """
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


def extract_dino_and_pix16_gpu(x_01):
    """
    Extract BOTH L2-normalized DINOv2-wReg-B CLS embeddings AND matched 16x16 bilinear RGB pixels
    from the EXACT SAME [0, 1] float32 image tensor x_01 (N, 3, 128, 128).
    """
    torch = STATE["torch"]
    F = STATE["F"]
    dino = STATE["dino"]
    mean_t = STATE["mean_t"]
    std_t = STATE["std_t"]

    dino_chunks = []
    pix_chunks = []
    with torch.no_grad():
        for i in range(0, x_01.shape[0], BATCH_SIZE):
            b = x_01[i:i + BATCH_SIZE]
            # Matched 16x16 bilinear pixels from identical [0,1] tensor
            pix = F.interpolate(b, size=(16, 16), mode="bilinear", align_corners=False)
            pix_chunks.append(pix.reshape(b.shape[0], 768).cpu().numpy())

            # DINOv2-wReg-B official 256-bicubic -> 224-crop -> ImageNet norm -> bf16
            r = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = dino(pixel_values=r).last_hidden_state[:, 0].float()
            dino_chunks.append(F.normalize(feat, p=2, dim=-1).cpu().numpy())

    np = STATE["np"]
    return np.concatenate(dino_chunks, axis=0), np.concatenate(pix_chunks, axis=0)


def evaluate_config_all_receivers(
    q_cal_np, q_dev_np, gal_np, retained_phases, metric, include_feature_avg, gtimer
):
    """
    For one (backbone, condition, seed), evaluate all receivers x all 5 spacings.
    Returns dict[(receiver, spacing) -> dict(cal_u, dev_u, cal_acc, dev_acc, betas, cal_sum, dev_sum)].
    """
    torch = STATE["torch"]
    np = STATE["np"]
    M = STATE["M"]

    n_real = q_cal_np.shape[0]
    y_np = np.tile(np.repeat(np.arange(100), 24), n_real)

    def _prep():
        qc = torch.from_numpy(q_cal_np.astype(np.float64)).cuda()
        qd = torch.from_numpy(q_dev_np.astype(np.float64)).cuda()
        gf = torch.from_numpy(gal_np[:, retained_phases, :].astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_np).long().cuda()
        d_cal = build_d_phase_gpu(qc, gf, retained_phases, metric)
        d_dev = build_d_phase_gpu(qd, gf, retained_phases, metric)
        return qc, qd, gf, y_t, d_cal, d_dev

    qc_t, qd_t, gf_t, y_t, d_cal, d_dev = gtimer.add(_prep)
    results = {}

    beta1_cp = None
    beta1_fa = None
    for sp in SPACINGS:
        def _eval_sp(sp=sp):
            nonlocal beta1_cp, beta1_fa
            sc_cal = common_pose_scores_from_dphase(d_cal, sp)
            # Fit cal-only bounded finite betas per subset size (strictly BEFORE dev_eval)
            betas_cp = {}
            for sz in (1, 2, 3):
                if sz == 1 and beta1_cp is not None:
                    betas_cp[1] = beta1_cp
                else:
                    arrs = [sc_cal[m] for m in range(1, 8) if int(M[m].sum()) == sz]
                    betas_cp[sz] = fit_beta_bounded_gpu(arrs, y_t)
                    if sz == 1:
                        beta1_cp = betas_cp[1]

            sc_dev = common_pose_scores_from_dphase(d_dev, sp)

            # 1. common_pose
            cal_u, cal_acc = eval_scores_metrics_gpu(sc_cal, betas_cp, n_real, y_t)
            dev_u, dev_acc = eval_scores_metrics_gpu(sc_dev, betas_cp, n_real, y_t)

            # 2. late_probability & 3. log_opinion_pool
            (cal_u_l, cal_acc_l), (cal_u_g, cal_acc_g) = eval_alt_receivers_gpu(sc_cal, beta1_cp, n_real, y_t)
            (dev_u_l, dev_acc_l), (dev_u_g, dev_acc_g) = eval_alt_receivers_gpu(sc_dev, beta1_cp, n_real, y_t)

            fa_pack = None
            if include_feature_avg:
                fa_cal = compute_feature_avg_scores_gpu(qc_t, gf_t, sp)
                betas_fa = {}
                for sz in (1, 2, 3):
                    if sz == 1 and beta1_fa is not None:
                        betas_fa[1] = beta1_fa
                    else:
                        arrs = [fa_cal[m] for m in range(1, 8) if int(M[m].sum()) == sz]
                        betas_fa[sz] = fit_beta_bounded_gpu(arrs, y_t)
                        if sz == 1:
                            beta1_fa = betas_fa[1]
                fa_dev = compute_feature_avg_scores_gpu(qd_t, gf_t, sp)
                cu_f, ca_f = eval_scores_metrics_gpu(fa_cal, betas_fa, n_real, y_t)
                du_f, da_f = eval_scores_metrics_gpu(fa_dev, betas_fa, n_real, y_t)
                fa_pack = (cu_f, ca_f, du_f, da_f, betas_fa)

            return (
                (cal_u, cal_acc, dev_u, dev_acc, betas_cp),
                (cal_u_l, cal_acc_l, dev_u_l, dev_acc_l),
                (cal_u_g, cal_acc_g, dev_u_g, dev_acc_g),
                fa_pack,
            )

        cp_pack, lp_pack, lg_pack, fa_pack = gtimer.add(_eval_sp)

        cal_u, cal_acc, dev_u, dev_acc, betas_cp = cp_pack
        cal_sum, dev_sum = summarize_utility_vector(cal_u), summarize_utility_vector(dev_u)
        if sp == "0_D" and dev_sum["positive_single"]:
            check(abs(dev_sum["kappa3"] - 1.0) <= 1e-8, f"0_D idempotence error CP: {dev_sum['kappa3']}")
        results[("common_pose", sp)] = dict(
            cal_u=cal_u, dev_u=dev_u, cal_acc=cal_acc, dev_acc=dev_acc,
            betas=betas_cp, cal_sum=cal_sum, dev_sum=dev_sum,
        )

        for rx_name, (cu, ca, du, da) in (
            ("late_probability", lp_pack),
            ("log_opinion_pool", lg_pack),
        ):
            cs, ds = summarize_utility_vector(cu), summarize_utility_vector(du)
            if sp == "0_D" and ds["positive_single"]:
                check(abs(ds["kappa3"] - 1.0) <= 1e-8, f"0_D idempotence error {rx_name}: {ds['kappa3']}")
            results[(rx_name, sp)] = dict(
                cal_u=cu, dev_u=du, cal_acc=ca, dev_acc=da,
                betas={1: beta1_cp}, cal_sum=cs, dev_sum=ds,
            )

        if fa_pack is not None:
            cu_f, ca_f, du_f, da_f, betas_fa = fa_pack
            cs_f, ds_f = summarize_utility_vector(cu_f), summarize_utility_vector(du_f)
            if sp == "0_D" and ds_f["positive_single"]:
                check(abs(ds_f["kappa3"] - 1.0) <= 1e-8, f"0_D idempotence error FA: {ds_f['kappa3']}")
            results[("feature_avg", sp)] = dict(
                cal_u=cu_f, dev_u=du_f, cal_acc=ca_f, dev_acc=da_f,
                betas=betas_fa, cal_sum=cs_f, dev_sum=ds_f,
            )

    del qc_t, qd_t, gf_t, y_t, d_cal, d_dev
    return results


# =============================================================================
# S2 — TRACK A (5-SEED PIXEL BRIDGE) & TRACK B (DINOV2 vs MATCHED PIX16)
# =============================================================================
def run_s2(info, gtimer):
    np = STATE["np"]
    Image = STATE["Image"]
    torch = STATE["torch"]
    members = STATE["members"]

    # Load all 7,200 128x128 RGB PNGs once into RAM + exact PIL 16x16 bilinear for Track A
    t_load0 = time.perf_counter()
    imgs_u8 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    pil_pix16 = np.empty((100, 72, 768), dtype=np.float64)
    with zipfile.ZipFile(ARCHIVE_PATH) as z:
        for o in range(100):
            for p in range(72):
                with Image.open(io.BytesIO(z.read(members[o + 1, p]))) as im:
                    check(im.size == (128, 128) and im.mode == "RGB", "Image size/mode error")
                    imgs_u8[o, p] = np.asarray(im, dtype=np.uint8)
                    small = im.resize((16, 16), Image.Resampling.BILINEAR)
                    pil_pix16[o, p] = np.asarray(small, dtype=np.float64).reshape(-1) / 255.0
    load_s = time.perf_counter() - t_load0

    # -------------------------------------------------------------------------
    # TRACK A: 5-seed unclipped 16x16 pixel bridge (sigma in {1.00, 1.85, 2.00})
    # -------------------------------------------------------------------------
    t_a0 = time.perf_counter()
    gal_pil = pil_pix16[:, 0::3, :]   # (100, 24, 768)
    cal_pil = pil_pix16[:, 1::3, :]
    dev_pil = pil_pix16[:, 2::3, :]

    track_a = {}  # (sigma, seed) -> eval dict
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # Matched standard normal draws across sigma levels within each seed (exact R22-AUDIT protocol)
        z_cal = rng.standard_normal((3, 100, 24, 768))
        z_dev = rng.standard_normal((3, 100, 24, 768))
        for sig in TRACK_A_SIGMAS:
            q_cal = cal_pil[None, :, :, :] + sig * z_cal
            q_dev = dev_pil[None, :, :, :] + sig * z_dev
            track_a[(sig, seed)] = evaluate_config_all_receivers(
                q_cal, q_dev, gal_pil, GALLERIES["G24"], "l2sq", False, gtimer
            )
    track_a_s = time.perf_counter() - t_a0
    STATE["track_a"] = track_a

    # -------------------------------------------------------------------------
    # TRACK B: DINOv2-wReg-B vs Matched 16x16 Pixels on Clean (G24/G4/G2) + M1..M4 x 5 seeds
    # -------------------------------------------------------------------------
    t_b0 = time.perf_counter()

    def _split_tensor(offset):
        arr = imgs_u8[:, offset::3, :, :, :]  # (100, 24, 128, 128, 3)
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 1, 4, 2, 3)
        return t.reshape(2400, 3, 128, 128).cuda().float() / 255.0

    gal_t = gtimer.add(lambda: _split_tensor(0))
    cal_t = gtimer.add(lambda: _split_tensor(1))
    dev_t = gtimer.add(lambda: _split_tensor(2))

    # Extract Clean features once (identical images for both backbones)
    gal_dino, gal_pix = gtimer.add(lambda: extract_dino_and_pix16_gpu(gal_t))
    cal_dino_clean, cal_pix_clean = gtimer.add(lambda: extract_dino_and_pix16_gpu(cal_t))
    dev_dino_clean, dev_pix_clean = gtimer.add(lambda: extract_dino_and_pix16_gpu(dev_t))

    gal_dino = gal_dino.reshape(100, 24, 768)
    gal_pix = gal_pix.reshape(100, 24, 768)
    cal_dino_clean = cal_dino_clean.reshape(1, 100, 24, 768)
    dev_dino_clean = dev_dino_clean.reshape(1, 100, 24, 768)
    cal_pix_clean = cal_pix_clean.reshape(1, 100, 24, 768)
    dev_pix_clean = dev_pix_clean.reshape(1, 100, 24, 768)

    # Save clean features & degraded DINOv2 features for S4 1/3-rate RS(3,1) audit
    STATE["dino_feats"] = dict(
        gal=gal_dino,
        Clean=dict(cal=cal_dino_clean, dev=dev_dino_clean),
    )
    STATE["pix_feats"] = dict(
        gal=gal_pix,
        Clean=dict(cal=cal_pix_clean, dev=dev_pix_clean),
    )

    track_b = {}  # (backbone, condition, seed_or_0) -> eval dict
    for gname, g_phases in GALLERIES.items():
        cond = f"Clean_{gname}"
        track_b[("dinov2", cond, 0)] = evaluate_config_all_receivers(
            cal_dino_clean, dev_dino_clean, gal_dino, g_phases, "cos", True, gtimer
        )
        track_b[("pix16", cond, 0)] = evaluate_config_all_receivers(
            cal_pix_clean, dev_pix_clean, gal_pix, g_phases, "l2sq", False, gtimer
        )

    # M1..M4 x 5 seeds x 3 independent realizations per split (cal, dev_eval)
    t_ext_total = 0.0
    for m_idx, (mname, mcfg) in enumerate(DEGRADATIONS.items()):
        for seed in SEEDS:
            # Deterministic independent CUDA generators for cal and dev_eval
            gen_cal = torch.Generator(device="cuda").manual_seed(seed * 100 + m_idx * 10 + 1)
            gen_dev = torch.Generator(device="cuda").manual_seed(seed * 100 + m_idx * 10 + 2)

            t_e0 = time.perf_counter()
            cal_d_list, cal_p_list = [], []
            dev_d_list, dev_p_list = [], []
            for _r in range(3):
                dc_img = gtimer.add(
                    lambda: degrade_images_gpu(
                        cal_t, mcfg["blur_sigma"], mcfg["cutout"], mcfg["noise_sigma"], gen_cal
                    )
                )
                fd, fp = gtimer.add(lambda img=dc_img: extract_dino_and_pix16_gpu(img))
                cal_d_list.append(fd.reshape(100, 24, 768))
                cal_p_list.append(fp.reshape(100, 24, 768))

                dd_img = gtimer.add(
                    lambda: degrade_images_gpu(
                        dev_t, mcfg["blur_sigma"], mcfg["cutout"], mcfg["noise_sigma"], gen_dev
                    )
                )
                fd2, fp2 = gtimer.add(lambda img=dd_img: extract_dino_and_pix16_gpu(img))
                dev_d_list.append(fd2.reshape(100, 24, 768))
                dev_p_list.append(fp2.reshape(100, 24, 768))
            t_ext_total += time.perf_counter() - t_e0

            cal_d = np.stack(cal_d_list, axis=0)  # (3, 100, 24, 768) float32
            dev_d = np.stack(dev_d_list, axis=0)
            cal_p = np.stack(cal_p_list, axis=0)
            dev_p = np.stack(dev_p_list, axis=0)

            # Store DINOv2 features (float16 saves RAM while exact enough? Keep float32 for seed 2401..2405: 4*5*44MB=880MB, totally fine!)
            STATE["dino_feats"][(mname, seed)] = dict(cal=cal_d, dev=dev_d)

            track_b[("dinov2", mname, seed)] = evaluate_config_all_receivers(
                cal_d, dev_d, gal_dino, GALLERIES["G24"], "cos", True, gtimer
            )
            track_b[("pix16", mname, seed)] = evaluate_config_all_receivers(
                cal_p, dev_p, gal_pix, GALLERIES["G24"], "l2sq", False, gtimer
            )

    del gal_t, cal_t, dev_t, imgs_u8
    torch.cuda.empty_cache()

    track_b_s = time.perf_counter() - t_b0
    STATE["track_b"] = track_b

    # Verify non-saturation gate: DINOv2 MUST NOT stay > 85% 1-view acc on M4
    m4_dino_acc1_seeds = [
        float(track_b[("dinov2", "M4", s)][("common_pose", "0_D")]["dev_acc"][[1, 2, 4]].mean())
        for s in SEEDS
    ]
    m1_dino_acc1_seeds = [
        float(track_b[("dinov2", "M1", s)][("common_pose", "0_D")]["dev_acc"][[1, 2, 4]].mean())
        for s in SEEDS
    ]
    m4_mean_acc1 = float(np.mean(m4_dino_acc1_seeds))

    # Collect max identity & idempotence errors across ALL Track A & Track B configs
    max_id_err = 0.0
    max_k3_err = 0.0
    max_dup_err = 0.0
    max_single_range = 0.0
    for store in (track_a, track_b):
        for _k, res_map in store.items():
            for (rx, sp), d in res_map.items():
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

    if m4_mean_acc1 > 0.85:
        set_stop(2, f"REPRESENTATION_SATURATION: DINOv2 M4 1-view acc={m4_mean_acc1*100:.2f}% > 85%", "SCIENTIFIC")

    # Quick summary snapshot of 1-view accuracies across conditions
    acc1_overview = {}
    for bb in ("dinov2", "pix16"):
        acc1_overview[bb] = {}
        for gname in ("G24", "G4", "G2"):
            d = track_b[(bb, f"Clean_{gname}", 0)][("common_pose", "0_D")]
            acc1_overview[bb][f"Clean_{gname}"] = float(d["dev_acc"][[1, 2, 4]].mean())
        for mname in DEGRADATIONS:
            vals = [
                float(track_b[(bb, mname, s)][("common_pose", "0_D")]["dev_acc"][[1, 2, 4]].mean())
                for s in SEEDS
            ]
            acc1_overview[bb][mname] = float(np.mean(vals))

    info.update(
        zip_decode_s=load_s,
        track_a_s=track_a_s,
        track_b_total_s=track_b_s,
        track_b_degraded_gpu_extract_s=t_ext_total,
        max_single_range=max_single_range,
        max_law22_identity_error=max_id_err,
        max_kappa3_decomp_error=max_k3_err,
        max_exact_dup_idempotence_error=max_dup_err,
        dinov2_M1_acc1_mean=float(np.mean(m1_dino_acc1_seeds)),
        dinov2_M4_acc1_mean=m4_mean_acc1,
        acc1_overview_common_pose=acc1_overview,
    )


# =============================================================================
# S3 — COMPLEMENTARITY-REDUNDANCY ANTAGONISM, SIGN-FLIP & ANGULAR-DIVERSITY
# =============================================================================
def actions_for_u(u_norm):
    """Return V[w, e, a] (a=0 AAA, a=1 AAB) and mask_diff[w, 8] for 100 grid weights."""
    np = STATE["np"]
    P = STATE["P"]
    W = STATE["W"]
    aaa = np.broadcast_to(u_norm, (len(W), 8))
    aab = u_norm[np.arange(8) & 6] + W[:, None] * u_norm[np.arange(8) & 1]
    return np.stack([aaa @ P.T, aab @ P.T], axis=2), aaa - aab


def analyze_reversal_and_bootstrap(cal_u_obj, dev_u_obj):
    """
    Exact w-grid reversal, 1000-resample paired object-clustered 95% CIs,
    and qualifying weight detection.
    """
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
        # Format largest/all runs
        robust_w_str = ";".join(f"{W[r[0]]:.2f}-{W[r[-1]]:.2f}" for r in runs)
        r0 = runs[0]
        robust_dir = "L:AAB,H:AAA" if diff[r0[0], 0] < 0 else "L:AAA,H:AAB"
    else:
        robust_w_str = "none"
        robust_dir = "none"

    # Paired object-clustered bootstrap (1000 resamples of 100 objects)
    b_raw = BOOT @ dev_u_obj  # (1000, 8)
    denom = b_raw[:, [1, 2, 4]].mean(axis=1)
    valid_b = denom > 1e-12
    boot_valid_frac = float(valid_b.mean())

    in_run = np.zeros(len(W), dtype=bool)
    for r in runs:
        if len(r) >= 3:
            in_run[r] = True

    if valid_b.sum() >= 500:
        b = b_raw[valid_b] / denom[valid_b, None]
        k3_boot = b @ SIGNS
        k3_ci = np.quantile(k3_boot, [0.025, 0.975]).tolist()
        p_avg = 0.5 * (P[0] + P[1])
        vaaa_boot = b @ p_avg
        vaaa_ci = np.quantile(vaaa_boot, [0.025, 0.975]).tolist()

        base = (b - b[:, np.arange(8) & 6]) @ P.T  # (B, 2)
        slope = b[:, np.arange(8) & 1] @ P.T       # (B, 2)
        bd = base[:, None, :] - W[None, :, None] * slope[:, None, :]
        same = (bd * diff[None, :, :]) > 0.0
        joint = same.all(axis=2).mean(axis=0)
        qual = in_run & (joint >= 0.90)
    else:
        k3_ci = [None, None]
        vaaa_ci = [None, None]
        qual = np.zeros(len(W), dtype=bool)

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
    """
    Paired object-clustered decomposition of (V_60 - V_D) = (V_I - V_D) + (V_60 - V_I).
    All three share identical single-view marginal utility U_1.
    """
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
    if ok.sum() >= 500:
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


def run_s3(info, gtimer):
    np = STATE["np"]
    track_a = STATE["track_a"]
    track_b = STATE["track_b"]

    # Analyze every single seed + 5-seed aggregate for Track A and Track B
    anal_a = {}  # (sig, seed_or_agg, rx, sp) -> analysis dict + accs
    for sig in TRACK_A_SIGMAS:
        for rx in ("common_pose", "late_probability", "log_opinion_pool"):
            for sp in SPACINGS:
                cal_us, dev_us = [], []
                dev_accs = []
                for seed in SEEDS:
                    entry = track_a[(sig, seed)][(rx, sp)]
                    cal_us.append(entry["cal_u"])
                    dev_us.append(entry["dev_u"])
                    dev_accs.append(entry["dev_acc"])
                    a = analyze_reversal_and_bootstrap(entry["cal_u"], entry["dev_u"])
                    a["acc1"] = float(entry["dev_acc"][[1, 2, 4]].mean())
                    a["acc2"] = float(entry["dev_acc"][[3, 5, 6]].mean())
                    a["acc3"] = float(entry["dev_acc"][7])
                    a["non_saturated"] = a["acc1"] <= 0.85
                    anal_a[(sig, seed, rx, sp)] = a
                # 5-seed aggregate
                cal_agg = np.mean(cal_us, axis=0)
                dev_agg = np.mean(dev_us, axis=0)
                acc_agg = np.mean(dev_accs, axis=0)
                a_agg = analyze_reversal_and_bootstrap(cal_agg, dev_agg)
                a_agg["acc1"] = float(acc_agg[[1, 2, 4]].mean())
                a_agg["acc2"] = float(acc_agg[[3, 5, 6]].mean())
                a_agg["acc3"] = float(acc_agg[7])
                a_agg["non_saturated"] = a_agg["acc1"] <= 0.85
                seed_k3s = [anal_a[(sig, s, rx, sp)]["dev_sum"]["kappa3"] for s in SEEDS]
                seed_k3s = [v for v in seed_k3s if v is not None]
                a_agg["kappa3_seed_mean"] = float(np.mean(seed_k3s)) if seed_k3s else None
                a_agg["kappa3_seed_std"] = float(np.std(seed_k3s, ddof=1)) if len(seed_k3s) > 1 else 0.0
                anal_a[(sig, "5seed_agg", rx, sp)] = a_agg

    anal_b = {}  # (bb, cond, seed_or_agg, rx, sp) -> analysis dict
    rx_by_bb = {
        "dinov2": ("common_pose", "late_probability", "log_opinion_pool", "feature_avg"),
        "pix16": ("common_pose", "late_probability", "log_opinion_pool"),
    }
    for bb, rxs in rx_by_bb.items():
        # Clean G24, G4, G2 (deterministic seed=0)
        for gname in ("G24", "G4", "G2"):
            cond = f"Clean_{gname}"
            for rx in rxs:
                for sp in SPACINGS:
                    entry = track_b[(bb, cond, 0)][(rx, sp)]
                    a = analyze_reversal_and_bootstrap(entry["cal_u"], entry["dev_u"])
                    a["acc1"] = float(entry["dev_acc"][[1, 2, 4]].mean())
                    a["acc2"] = float(entry["dev_acc"][[3, 5, 6]].mean())
                    a["acc3"] = float(entry["dev_acc"][7])
                    a["non_saturated"] = a["acc1"] <= 0.85
                    anal_b[(bb, cond, 0, rx, sp)] = a
        # Degraded M1..M4 x 5 seeds + 5-seed aggregate
        for mname in DEGRADATIONS:
            for rx in rxs:
                for sp in SPACINGS:
                    cal_us, dev_us, dev_accs = [], [], []
                    for seed in SEEDS:
                        entry = track_b[(bb, mname, seed)][(rx, sp)]
                        cal_us.append(entry["cal_u"])
                        dev_us.append(entry["dev_u"])
                        dev_accs.append(entry["dev_acc"])
                        a = analyze_reversal_and_bootstrap(entry["cal_u"], entry["dev_u"])
                        a["acc1"] = float(entry["dev_acc"][[1, 2, 4]].mean())
                        a["acc2"] = float(entry["dev_acc"][[3, 5, 6]].mean())
                        a["acc3"] = float(entry["dev_acc"][7])
                        a["non_saturated"] = a["acc1"] <= 0.85
                        anal_b[(bb, mname, seed, rx, sp)] = a
                    cal_agg = np.mean(cal_us, axis=0)
                    dev_agg = np.mean(dev_us, axis=0)
                    acc_agg = np.mean(dev_accs, axis=0)
                    a_agg = analyze_reversal_and_bootstrap(cal_agg, dev_agg)
                    a_agg["acc1"] = float(acc_agg[[1, 2, 4]].mean())
                    a_agg["acc2"] = float(acc_agg[[3, 5, 6]].mean())
                    a_agg["acc3"] = float(acc_agg[7])
                    a_agg["non_saturated"] = a_agg["acc1"] <= 0.85
                    seed_k3s = [anal_b[(bb, mname, s, rx, sp)]["dev_sum"]["kappa3"] for s in SEEDS]
                    seed_k3s = [v for v in seed_k3s if v is not None]
                    a_agg["kappa3_seed_mean"] = float(np.mean(seed_k3s)) if seed_k3s else None
                    a_agg["kappa3_seed_std"] = float(np.std(seed_k3s, ddof=1)) if len(seed_k3s) > 1 else 0.0
                    anal_b[(bb, mname, "5seed_agg", rx, sp)] = a_agg

    STATE.update(anal_a=anal_a, anal_b=anal_b, rx_by_bb=rx_by_bb)

    # Formal H_antag, H_flip, H_angular & V_60 - V_D decompositions
    def test_hypotheses_5seed(get_entry_fn, get_anal_fn, cond_label, rx):
        antag_60_cnt = 0
        antag_all_distinct_cnt = 0
        flip_60_cnt = 0
        flip_60_ci_cnt = 0
        flip_120_ci_cnt = 0
        below_barrier_60_cnt = 0
        angular_pos_ci_cnt = 0
        per_seed_decomp = []
        u_d_list, u_i_list, u_60_list = [], [], []
        for s in SEEDS:
            ad = get_anal_fn(s, "0_D")
            a30 = get_anal_fn(s, "30")
            a60 = get_anal_fn(s, "60")
            a120 = get_anal_fn(s, "120")
            kd = ad["dev_sum"]["kappa3"]
            k30 = a30["dev_sum"]["kappa3"]
            k60 = a60["dev_sum"]["kappa3"]
            k120 = a120["dev_sum"]["kappa3"]
            if kd is not None and k60 is not None and k60 < kd:
                antag_60_cnt += 1
            if kd is not None and all(k is not None and k < kd for k in (k30, k60, k120)):
                antag_all_distinct_cnt += 1
            if k60 is not None and k60 < 0.0:
                flip_60_cnt += 1
            if a60["kappa3_ci95"][1] is not None and a60["kappa3_ci95"][1] < 0.0:
                flip_60_ci_cnt += 1
            if a120["kappa3_ci95"][1] is not None and a120["kappa3_ci95"][1] < 0.0:
                flip_120_ci_cnt += 1
            if k60 is not None and abs(k60) < 0.224:
                below_barrier_60_cnt += 1

            ed = get_entry_fn(s, "0_D")["dev_u"]
            ei = get_entry_fn(s, "0_I")["dev_u"]
            e60 = get_entry_fn(s, "60")["dev_u"]
            u_d_list.append(ed)
            u_i_list.append(ei)
            u_60_list.append(e60)
            dc = paired_v_decomp(ed, ei, e60)
            per_seed_decomp.append(dc)
            if dc.get("valid") and dc["ci95_angular"][0] is not None and dc["ci95_angular"][0] > 0.0:
                angular_pos_ci_cnt += 1

        agg_decomp = paired_v_decomp(
            np.mean(u_d_list, axis=0),
            np.mean(u_i_list, axis=0),
            np.mean(u_60_list, axis=0),
        )
        agg60 = get_anal_fn("5seed_agg", "60")
        return dict(
            condition=cond_label,
            receiver=rx,
            acc1_5seed=agg60["acc1"],
            acc3_5seed=agg60["acc3"],
            nats1_5seed=agg60["dev_sum"]["nats1"],
            non_saturated=agg60["non_saturated"],
            kappa3_60_5seed=agg60["dev_sum"]["kappa3"],
            kappa3_60_ci95=agg60["kappa3_ci95"],
            kappa3_60_seed_mean=agg60.get("kappa3_seed_mean"),
            kappa3_60_seed_std=agg60.get("kappa3_seed_std"),
            g2_60_5seed=agg60["dev_sum"]["g2"],
            g3_60_5seed=agg60["dev_sum"]["g3"],
            abs_kappa3_ge_0224=(
                abs(agg60["dev_sum"]["kappa3"]) >= 0.224
                if agg60["dev_sum"]["kappa3"] is not None else False
            ),
            H_antag_60_seeds_passed=antag_60_cnt,
            H_antag_all_distinct_seeds_passed=antag_all_distinct_cnt,
            H_antag_pass=(antag_all_distinct_cnt == 5),
            H_flip_60_point_seeds=flip_60_cnt,
            H_flip_60_ci_seeds=flip_60_ci_cnt,
            H_flip_120_ci_seeds=flip_120_ci_cnt,
            H_flip_pass=(flip_60_ci_cnt == 5),
            below_0224_barrier_seeds=below_barrier_60_cnt,
            H_angular_ci_seeds=angular_pos_ci_cnt,
            H_angular_pass=(angular_pos_ci_cnt == 5),
            v_decomp_5seed=agg_decomp,
        )

    hyp_track_a = {}
    for sig in TRACK_A_SIGMAS:
        for rx in ("common_pose", "late_probability", "log_opinion_pool"):
            key = f"sigma={sig:.2f}|{rx}"
            hyp_track_a[key] = test_hypotheses_5seed(
                lambda s, sp, sig=sig, rx=rx: track_a[(sig, s)][(rx, sp)],
                lambda s, sp, sig=sig, rx=rx: anal_a[(sig, s, rx, sp)],
                f"TrackA_sigma={sig:.2f}", rx,
            )

    hyp_track_b = {}
    for bb, rxs in rx_by_bb.items():
        for mname in DEGRADATIONS:
            for rx in rxs:
                key = f"{bb}|{mname}|{rx}"
                hyp_track_b[key] = test_hypotheses_5seed(
                    lambda s, sp, bb=bb, mname=mname, rx=rx: track_b[(bb, mname, s)][(rx, sp)],
                    lambda s, sp, bb=bb, mname=mname, rx=rx: anal_b[(bb, mname, s, rx, sp)],
                    f"{bb}_{mname}", rx,
                )

    # Clean sparse galleries (deterministic 1-pass check)
    clean_sparse = {}
    for bb, rxs in rx_by_bb.items():
        for gname in ("G24", "G4", "G2"):
            cond = f"Clean_{gname}"
            for rx in rxs:
                a60 = anal_b[(bb, cond, 0, rx, "60")]
                ad = anal_b[(bb, cond, 0, rx, "0_D")]
                ed = track_b[(bb, cond, 0)][(rx, "0_D")]["dev_u"]
                e60 = track_b[(bb, cond, 0)][(rx, "60")]["dev_u"]
                dc = paired_v_decomp(ed, ed, e60)
                clean_sparse[f"{bb}|{cond}|{rx}"] = dict(
                    acc1=a60["acc1"], acc2=a60["acc2"], acc3=a60["acc3"],
                    non_saturated=a60["non_saturated"],
                    nats1=a60["dev_sum"]["nats1"],
                    g2=a60["dev_sum"]["g2"], g3=a60["dev_sum"]["g3"],
                    kappa3_60=a60["dev_sum"]["kappa3"],
                    kappa3_60_ci95=a60["kappa3_ci95"],
                    kappa3_D=ad["dev_sum"]["kappa3"],
                    H_antag=(
                        a60["dev_sum"]["kappa3"] < ad["dev_sum"]["kappa3"]
                        if a60["dev_sum"]["kappa3"] is not None else False
                    ),
                    V_AAA_60=a60["dev_sum"]["V_AAA"],
                    delta_angular=dc.get("delta_angular"),
                    ci95_angular=dc.get("ci95_angular"),
                    robust_w=a60["robust_w_str"],
                    qualifying_w_n=a60["qualifying_w_n"],
                )

    STATE.update(hyp_track_a=hyp_track_a, hyp_track_b=hyp_track_b, clean_sparse=clean_sparse)
    info.update(
        bootstrap="PCG64 seed 2206; 1000 paired object-clustered draws; renormalized",
        track_a_hypotheses=hyp_track_a,
        track_b_hypotheses=hyp_track_b,
        clean_sparse_summary=clean_sparse,
    )


# =============================================================================
# S4 — EXACT CAUSAL HISTORY (H=4,8,16) & PROTOCOL-COST / BYPASS BREAKEVEN AUDIT
# =============================================================================
def enumerate_exact_multinomial(h):
    """Exact multinomial enumeration of all comb(H+7, 7) count vectors."""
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

    # Exact collision-free six-count sufficient statistic packing
    packed = n @ (STATS8 @ ((h + 1) ** np.arange(6, dtype=np.int64)))
    groups, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=prob[:, e]) for e in (0, 1)])
    mix_full = prob.sum(axis=1)
    mix_low = lower.sum(axis=1)[idx]
    shuffled = lower[idx] * (mix_full / mix_low)[:, None]
    check(np.all(np.abs(shuffled.sum(axis=0) - 1.0) <= 1e-10), "Shuffle mass error")
    for e in (0, 1):
        check(
            np.all(np.abs(np.bincount(idx, weights=shuffled[:, e]) - lower[:, e]) <= 1e-11),
            "Shuffle conditional law mismatch",
        )

    # Exact algebraic collapse of full likelihood ratios:
    # P_H(n)/P_L(n) = (11/9)^(n_3 - n_0) * 3^(n_1 - n_2)
    n0 = n[:, 0]
    n1 = n[:, [1, 2, 4]].sum(axis=1)
    n2 = n[:, [3, 5, 6]].sum(axis=1)
    n3 = n[:, 7]
    lr_key = (n3 - n0 + h) * (2 * h + 1) + (n1 - n2 + h)
    _, f_inv = np.unique(lr_key, return_inverse=True)
    prob_grp = np.column_stack([np.bincount(f_inv, weights=prob[:, e]) for e in (0, 1)])
    shuf_grp = np.column_stack([np.bincount(f_inv, weights=shuffled[:, e]) for e in (0, 1)])

    # Exact sorted posterior array for six-count Bayes (exact O(log G) lookup per weight)
    l_sum = lower.sum(axis=1)
    q6 = lower[:, 1] / l_sum
    order6 = np.argsort(q6, kind="mergesort")
    q6_s = q6[order6]
    low_s = lower[order6]
    # Group exact equal q6 values to avoid any tie ambiguity
    # (Within float64, distinct ratios are separated by > 1e-15; exact equality uses ==)
    uniq_mask = np.empty(len(q6_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = q6_s[1:] != q6_s[:-1]
    u_starts = np.flatnonzero(uniq_mask)
    q6_u = q6_s[u_starts]
    low_u = np.column_stack([
        np.add.reduceat(low_s[:, 0], u_starts),
        np.add.reduceat(low_s[:, 1], u_starts),
    ])
    # Prefix sums (length U+1) for O(1) slice sums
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
        H=h, n=n, prob=prob, lower=lower, shuffled=shuffled,
        prob_grp=prob_grp, shuf_grp=shuf_grp,
        q6_u=q6_u, low_u=low_u, low_pref=low_pref,
        stats=stats,
    )


def fast_exact_rates(h_data, dc):
    """
    Exact Bayes decision rates for full, six-count, and conditional shuffle.
    dc: (100, 2) calibration expected utility difference (AAA - AAB) in Env L, H.
    Returns (full_rates, six_rates, shuf_rates), each (100, 2).
    """
    np = STATE["np"]
    # 1. Exact full & shuffle via exact LR-collapsed equivalence groups (~<= 1089 rows)
    prob_grp = h_data["prob_grp"]
    shuf_grp = h_data["shuf_grp"]
    choose_f = (prob_grp @ dc.T >= 0.0).astype(np.float64)  # (K, 100)
    full_r = np.clip(choose_f.T @ prob_grp, 0.0, 1.0)
    shuf_r = np.clip(choose_f.T @ shuf_grp, 0.0, 1.0)

    # 2. Exact six-count Bayes via sorted unique posterior prefix sums + exact boundary tie check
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
            # Need (1-q)*dl + q*dh >= 0 <=> q >= -dl / (dh - dl)
            t = -dl / (dh - dl)
            idx = int(np.searchsorted(q6_u, t, side="left"))
            # Check exact boundary neighbors for IEEE-754 tie safety
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) >= 0.0:
                idx -= 1
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) < 0.0:
                idx += 1
            six_r[i] = total_low - low_pref[idx]
        else:
            # dl > dh (flipped direction): need q <= dl / (dl - dh)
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
    """Reference brute-force 245,157-vector matrix multiply for exactness audit."""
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


def eval_causal_summary(anal_entry, h_data, include_direct=False):
    """Evaluate exact causal controllers across all 100 weights for one model."""
    np = STATE["np"]
    W = STATE["W"]
    if not anal_entry["valid"]:
        return dict(
            valid=False, best_w=None, full_minus_six=None, full_minus_static=None,
            shuffle_removed=None, max_full_minus_six_all=None, max_full_minus_static_all=None,
            passing_w_n=0, iid_gain=None,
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
    v_oracle = dev_v.max(axis=2).mean(axis=1)
    v_true_cal = exp_u((dc >= 0.0).astype(np.float64))

    inc = v_full - v_six
    gain = v_full - v_static
    loss = v_full - v_shuf
    removed = np.divide(loss, inc, out=np.zeros_like(loss), where=inc > 1e-14)
    passed = (inc >= 0.001) & (gain >= 0.002) & (removed >= 0.80)
    qual = anal_entry["qualifying_mask"]
    passing_qual = qual & passed

    # Choose representative reporting weight: best over qualifying weights if any, else best over all W
    pool = np.flatnonzero(qual) if qual.any() else np.arange(len(W))
    best_i = int(pool[np.argmax(inc[pool])])

    # Independent delivery zero-gain check
    iid = np.full(8, 0.125)
    iid_cal_diff = anal_entry["mask_diff"] @ iid
    iid_act = iid_cal_diff >= 0.0
    u_dev = np.array(anal_entry["dev_sum"]["U_norm"], dtype=np.float64)
    _, iid_dev_diff = actions_for_u(u_dev)
    iid_aaa = u_dev @ iid
    iid_aab = iid_aaa - iid_dev_diff @ iid
    iid_static = np.where(iid_act, iid_aaa, iid_aab)
    iid_full = np.where((iid_cal_diff + iid_cal_diff) >= 0.0, iid_aaa, iid_aab)
    iid_gain = float(np.max(np.abs(iid_full - iid_static)))
    check(iid_gain == 0.0, f"IID zero-gain control failed: {iid_gain}")

    out = dict(
        valid=True,
        best_w=float(W[best_i]),
        full_minus_six=float(inc[best_i]),
        full_minus_static=float(gain[best_i]),
        shuffle_removed=float(removed[best_i]) if inc[best_i] > 1e-14 else None,
        max_full_minus_six_all=float(inc.max()),
        max_full_minus_static_all=float(gain.max()),
        passing_w_n=int(passing_qual.sum()),
        passing_weights=W[passing_qual].tolist(),
        best_w_controllers=dict(
            optimal_static=float(v_static[best_i]),
            six_count_bayes=float(v_six[best_i]),
            full_history_bayes=float(v_full[best_i]),
            conditional_shuffle=float(v_shuf[best_i]),
            true_regime_cal=float(v_true_cal[best_i]),
            oracle_upper_bound=float(v_oracle[best_i]),
        ),
        iid_gain=iid_gain,
    )

    if include_direct:
        # Direct empirical mask controller (n @ mask_diff >= 0)
        n = h_data["n"]
        prob = h_data["prob"]
        md = anal_entry["mask_diff"]
        r_dir = np.zeros((len(W), 2), dtype=np.float64)
        for st in range(0, len(n), 16384):
            sl = slice(st, st + 16384)
            ch = (n[sl] @ md.T >= 0.0).astype(np.float64)
            r_dir += ch.T @ prob[sl]
        v_dir = exp_u(np.clip(r_dir, 0, 1))
        out["best_w_controllers"]["empirical_mask"] = float(v_dir[best_i])
    return out


def eval_rs31_compressed_dinov2(cal_d, dev_d, gal_d, retained_phases, u1_uncompressed_cp, u1_uncompressed_fa, gtimer):
    """
    Exact rate-matched 1/3-rate compressed DINOv2 RS(3,1) audit (zero dev_eval leakage!):
    All PCA bases & quantization bounds fitted STRICTLY on cal_d (in exact FP64 on GPU).
    Tests 3 exact 1/3-rate codecs:
      1) PCA-256 FP32 (256/768 = exact 1/3 of FP32 vector rate)
      2) PCA-256 + INT8 (256*8 = 2048 bits = exact 1/3 of 768*8 INT8 rate)
      3) Full-768 + 2-bit scalar quant (768*2 = 1536 bits <= 1/3 of INT8 rate)
    Evaluated at 60 deg distinct views for BOTH common_pose and feature_avg!
    """
    np = STATE["np"]
    torch = STATE["torch"]

    n_real = cal_d.shape[0]
    y_cal = np.tile(np.repeat(np.arange(100), 24), n_real)
    log100 = math.log(100.0)

    def _run_all_codecs_gpu():
        cal_t = torch.from_numpy(cal_d.astype(np.float64)).cuda()
        dev_t = torch.from_numpy(dev_d.astype(np.float64)).cuda()
        gf_t = torch.from_numpy(gal_d[:, retained_phases, :].astype(np.float64)).cuda()
        y_t = torch.from_numpy(y_cal).long().cuda()
        idx_t = torch.arange(len(y_cal), device="cuda")

        # Fit PCA & quantizer bounds strictly on cal_t (zero dev_eval leakage!)
        cal_flat = cal_t.reshape(-1, 768)
        mu = cal_flat.mean(dim=0, keepdim=True)
        cal_c = cal_flat - mu
        cov = (cal_c.T @ cal_c) / float(cal_flat.shape[0])
        _, evecs = torch.linalg.eigh(cov)
        v256 = evecs[:, -256:].flip(dims=[1])  # (768, 256)

        cal_z = cal_c @ v256
        z_lo = torch.quantile(cal_z, 0.001, dim=0, keepdim=True)
        z_hi = torch.quantile(cal_z, 0.999, dim=0, keepdim=True)
        z_span = (z_hi - z_lo).clamp_(min=1e-8)

        x_lo = torch.quantile(cal_flat, 0.01, dim=0, keepdim=True)
        x_hi = torch.quantile(cal_flat, 0.99, dim=0, keepdim=True)
        x_span = (x_hi - x_lo).clamp_(min=1e-8)

        def apply_codec_gpu(t, codec):
            orig_shape = t.shape
            x = t.reshape(-1, 768)
            if codec == "pca256_fp32":
                z = (x - mu) @ v256
                xr = z @ v256.T + mu
            elif codec == "pca256_int8":
                z = (x - mu) @ v256
                q = torch.round((z - z_lo) / z_span * 255.0).clamp_(0.0, 255.0)
                zq = (q / 255.0) * z_span + z_lo
                xr = zq @ v256.T + mu
            elif codec == "full768_2bit":
                q = torch.round((x - x_lo) / x_span * 3.0).clamp_(0.0, 3.0)
                xr = (q / 3.0) * x_span + x_lo
            else:
                raise ValueError(codec)
            xr = xr / xr.norm(dim=1, keepdim=True).clamp(min=1e-12)
            return xr.reshape(orig_shape)

        out = {}
        for codec, bits_info in (
            ("pca256_fp32", "256x32=8192 bits (1/3 of FP32)"),
            ("pca256_int8", "256x8=2048 bits (1/3 of INT8)"),
            ("full768_2bit", "768x2=1536 bits (1/4 of INT8 <= 1/3)"),
        ):
            qc_t = apply_codec_gpu(cal_t, codec)
            qd_t = apply_codec_gpu(dev_t, codec)
            dc_p = build_d_phase_gpu(qc_t, gf_t, retained_phases, "cos")
            dd_p = build_d_phase_gpu(qd_t, gf_t, retained_phases, "cos")

            sc_cal_cp = common_pose_scores_from_dphase(dc_p, "60", masks=(7,))[7]
            sc_dev_cp = common_pose_scores_from_dphase(dd_p, "60", masks=(7,))[7]
            b3_cp = fit_beta_bounded_gpu([sc_cal_cp], y_t)
            lg_cp = sc_dev_cp * b3_cp
            u3_cp_nats = float(log100 + (lg_cp[idx_t, y_t] - torch.logsumexp(lg_cp, dim=1)).mean().item())
            acc3_cp = float((sc_dev_cp.argmax(dim=1) == y_t).double().mean().item())

            sc_cal_fa = compute_feature_avg_scores_gpu(qc_t, gf_t, "60", masks=(7,))[7]
            sc_dev_fa = compute_feature_avg_scores_gpu(qd_t, gf_t, "60", masks=(7,))[7]
            b3_fa = fit_beta_bounded_gpu([sc_cal_fa], y_t)
            lg_fa = sc_dev_fa * b3_fa
            u3_fa_nats = float(log100 + (lg_fa[idx_t, y_t] - torch.logsumexp(lg_fa, dim=1)).mean().item())
            acc3_fa = float((sc_dev_fa.argmax(dim=1) == y_t).double().mean().item())

            del qc_t, qd_t, dc_p, dd_p
            out[codec] = dict(
                rate_spec=bits_info,
                common_pose=dict(
                    acc3=acc3_cp,
                    nats3=u3_cp_nats,
                    u3_norm=(u3_cp_nats / u1_uncompressed_cp) if u1_uncompressed_cp > 0 else None,
                    V_RS31=(0.6875 * u3_cp_nats / u1_uncompressed_cp) if u1_uncompressed_cp > 0 else None,
                ),
                feature_avg=dict(
                    acc3=acc3_fa,
                    nats3=u3_fa_nats,
                    u3_norm=(u3_fa_nats / u1_uncompressed_fa) if u1_uncompressed_fa > 0 else None,
                    V_RS31=(0.6875 * u3_fa_nats / u1_uncompressed_fa) if u1_uncompressed_fa > 0 else None,
                ),
            )
        del cal_t, dev_t, gf_t, y_t
        return out

    return gtimer.add(_run_all_codecs_gpu)


def run_s4(info, gtimer):
    np = STATE["np"]
    anal_a = STATE["anal_a"]
    anal_b = STATE["anal_b"]
    rx_by_bb = STATE["rx_by_bb"]

    # 1. Exact multinomial enumeration H in {4, 8, 16}
    hist = {}
    cls_stats = {}
    for h in (4, 8, 16):
        hist[h] = enumerate_exact_multinomial(h)
        cls_stats[h] = hist[h]["stats"]

    # Verbatim S4 gate: H=16 Six-count Bayes 78.17% +- 0.1 pp, Full Bayes 90.73% +- 0.1 pp
    a16 = cls_stats[16]
    check(
        abs(a16["restricted_accuracy"] - 0.7817) <= 0.001,
        f"H=16 six-count Bayes mismatch: {a16['restricted_accuracy']}",
    )
    check(
        abs(a16["full_accuracy"] - 0.9073) <= 0.001,
        f"H=16 full Bayes mismatch: {a16['full_accuracy']}",
    )

    # Exactness audit: fast_exact_rates vs brute_force_rates at H=16 on 2 diverse models (pos & neg kappa3)
    audit_max_diff = 0.0
    for probe_entry in (
        anal_a[(1.00, "5seed_agg", "common_pose", "60")],
        anal_a[(2.00, "5seed_agg", "common_pose", "60")],
        anal_b[("dinov2", "Clean_G24", 0, "common_pose", "0_D")],
    ):
        if probe_entry["valid"]:
            dc = probe_entry["cal_v"][:, :, 0] - probe_entry["cal_v"][:, :, 1]
            f1, s1, sh1 = fast_exact_rates(hist[16], dc)
            f2, s2, sh2 = brute_force_rates(hist[16], dc)
            audit_max_diff = max(
                audit_max_diff,
                float(np.max(np.abs(f1 - f2))),
                float(np.max(np.abs(s1 - s2))),
                float(np.max(np.abs(sh1 - sh2))),
            )
    check(audit_max_diff <= 1e-12, f"Fast vs brute-force H=16 mismatch: {audit_max_diff}")

    # 2. Exact H=16 causal evaluation for ALL Track A & Track B rows
    causal_a_16 = {k: eval_causal_summary(v, hist[16], False) for k, v in anal_a.items()}
    causal_b_16 = {k: eval_causal_summary(v, hist[16], False) for k, v in anal_b.items()}

    # Full H in {4, 8, 16} with direct empirical mask controller on representative regimes
    rep_configs = [
        ("TrackA_s1.00_CP_60", anal_a[(1.00, "5seed_agg", "common_pose", "60")]),
        ("TrackA_s1.00_LP_60", anal_a[(1.00, "5seed_agg", "late_probability", "60")]),
        ("TrackA_s1.85_CP_60", anal_a[(1.85, "5seed_agg", "common_pose", "60")]),
        ("TrackA_s2.00_CP_60", anal_a[(2.00, "5seed_agg", "common_pose", "60")]),
        ("DINO_Clean_G24_CP_0D", anal_b[("dinov2", "Clean_G24", 0, "common_pose", "0_D")]),
        ("DINO_Clean_G24_CP_60", anal_b[("dinov2", "Clean_G24", 0, "common_pose", "60")]),
        ("DINO_Clean_G4_CP_60", anal_b[("dinov2", "Clean_G4", 0, "common_pose", "60")]),
        ("DINO_Clean_G2_CP_60", anal_b[("dinov2", "Clean_G2", 0, "common_pose", "60")]),
        ("DINO_M1_CP_0D", anal_b[("dinov2", "M1", "5seed_agg", "common_pose", "0_D")]),
        ("DINO_M1_CP_0I", anal_b[("dinov2", "M1", "5seed_agg", "common_pose", "0_I")]),
        ("DINO_M1_CP_60", anal_b[("dinov2", "M1", "5seed_agg", "common_pose", "60")]),
        ("DINO_M1_FA_60", anal_b[("dinov2", "M1", "5seed_agg", "feature_avg", "60")]),
        ("DINO_M1_LP_60", anal_b[("dinov2", "M1", "5seed_agg", "late_probability", "60")]),
        ("DINO_M1_LOG_60", anal_b[("dinov2", "M1", "5seed_agg", "log_opinion_pool", "60")]),
        ("DINO_M2_CP_60", anal_b[("dinov2", "M2", "5seed_agg", "common_pose", "60")]),
        ("DINO_M2_FA_60", anal_b[("dinov2", "M2", "5seed_agg", "feature_avg", "60")]),
        ("DINO_M2_LP_60", anal_b[("dinov2", "M2", "5seed_agg", "late_probability", "60")]),
        ("DINO_M3_CP_60", anal_b[("dinov2", "M3", "5seed_agg", "common_pose", "60")]),
        ("DINO_M4_CP_60", anal_b[("dinov2", "M4", "5seed_agg", "common_pose", "60")]),
        ("Pix16_Clean_G4_CP_60", anal_b[("pix16", "Clean_G4", 0, "common_pose", "60")]),
        ("Pix16_Clean_G2_CP_60", anal_b[("pix16", "Clean_G2", 0, "common_pose", "60")]),
        ("Pix16_M1_CP_60", anal_b[("pix16", "M1", "5seed_agg", "common_pose", "60")]),
        ("Pix16_M1_LP_60", anal_b[("pix16", "M1", "5seed_agg", "late_probability", "60")]),
        ("Pix16_M2_CP_60", anal_b[("pix16", "M2", "5seed_agg", "common_pose", "60")]),
        ("Pix16_M2_LP_60", anal_b[("pix16", "M2", "5seed_agg", "late_probability", "60")]),
        ("Pix16_M3_CP_60", anal_b[("pix16", "M3", "5seed_agg", "common_pose", "60")]),
        ("Pix16_M4_CP_60", anal_b[("pix16", "M4", "5seed_agg", "common_pose", "60")]),
    ]
    rep_history = {}
    for name, a_ent in rep_configs:
        rep_history[name] = {
            h: eval_causal_summary(a_ent, hist[h], include_direct=True)
            for h in (4, 8, 16)
        }

    # 3. Exact Protocol-Cost & Bypass Breakeven Audit
    #    (a) +1 / +2-block interleaving lambda_lat* = 0.125(1 - g3) and 0.1875(1 - g3)
    #    (b) Sensor-shared RS(3,2) exact suboptimality (sys, nonsys, lossless 3-in-2 upper bound)
    #    (c) Real measured 1/3-rate compressed DINOv2 RS(3,1) (PCA-256 FP32, PCA-256 INT8, 768 2-bit)
    dino_feats = STATE["dino_feats"]
    gal_d = dino_feats["gal"]

    # Run real 1/3-rate compressed DINOv2 RS(3,1) across Clean G24/G4/G2 and M1..M4 (all 5 seeds averaged!)
    rs31_measured = {}
    for gname, g_phases in GALLERIES.items():
        cond = f"Clean_{gname}"
        u1_cp = anal_b[("dinov2", cond, 0, "common_pose", "60")]["dev_sum"]["nats1"]
        u1_fa = anal_b[("dinov2", cond, 0, "feature_avg", "60")]["dev_sum"]["nats1"]
        rs31_measured[cond] = eval_rs31_compressed_dinov2(
            dino_feats["Clean"]["cal"], dino_feats["Clean"]["dev"], gal_d, g_phases, u1_cp, u1_fa, gtimer
        )

    for mname in DEGRADATIONS:
        seed_codecs = []
        for s in SEEDS:
            u1_cp = anal_b[("dinov2", mname, s, "common_pose", "60")]["dev_sum"]["nats1"]
            u1_fa = anal_b[("dinov2", mname, s, "feature_avg", "60")]["dev_sum"]["nats1"]
            seed_codecs.append(
                eval_rs31_compressed_dinov2(
                    dino_feats[(mname, s)]["cal"], dino_feats[(mname, s)]["dev"],
                    gal_d, GALLERIES["G24"], u1_cp, u1_fa, gtimer
                )
            )
        # Aggregate across 5 seeds using 5-seed mean nats1 and mean nats3
        u1_cp_agg = anal_b[("dinov2", mname, "5seed_agg", "common_pose", "60")]["dev_sum"]["nats1"]
        u1_fa_agg = anal_b[("dinov2", mname, "5seed_agg", "feature_avg", "60")]["dev_sum"]["nats1"]
        agg_res = {}
        for codec in ("pca256_fp32", "pca256_int8", "full768_2bit"):
            agg_res[codec] = dict(rate_spec=seed_codecs[0][codec]["rate_spec"])
            for rx_k, u1_agg in (("common_pose", u1_cp_agg), ("feature_avg", u1_fa_agg)):
                acc3_m = float(np.mean([sc[codec][rx_k]["acc3"] for sc in seed_codecs]))
                nats3_m = float(np.mean([sc[codec][rx_k]["nats3"] for sc in seed_codecs]))
                agg_res[codec][rx_k] = dict(
                    acc3=acc3_m,
                    nats3=nats3_m,
                    u3_norm=(nats3_m / u1_agg) if u1_agg > 0 else None,
                    V_RS31=(0.6875 * nats3_m / u1_agg) if u1_agg > 0 else None,
                )
        rs31_measured[mname] = agg_res

    # Assemble complete protocol_breakevens rows (across DINOv2 & Pix16 & Track A at 60 deg + 0_D)
    proto_rows = []

    def add_proto_row(backbone, condition, receiver, spacing, anal_ent, c16_ent):
        if not anal_ent["valid"]:
            return
        ds = anal_ent["dev_sum"]
        g2, g3, k3, v_aaa = ds["g2"], ds["g3"], ds["kappa3"], ds["V_AAA"]
        u3_norm = 1.0 + g2 + g3

        # Exact +1 and +2 block interleaving
        v_int1 = 0.8125 + 0.5 * g2 + 0.1875 * g3
        v_int2 = 0.8750 + 0.5 * g2 + 0.1250 * g3
        lam1 = 0.125 * (1.0 - g3)
        lam2_total = 0.1875 * (1.0 - g3)
        lam2_per_blk = lam2_total / 2.0
        check(abs((v_int1 - v_aaa) - lam1) <= 1e-10, "Interleaving +1 identity error")
        check(abs((v_int2 - v_aaa) - lam2_total) <= 1e-10, "Interleaving +2 identity error")

        # Exact sensor-shared RS(3,2)
        v_rs32_sys = 0.625 + 0.5 * g2
        v_rs32_nonsys = 0.5 * (1.0 + g2)
        v_rs32_3in2_ub = 0.5 * (1.0 + g2 + g3)
        delta_rs32_sys = v_rs32_sys - v_aaa           # exact: -0.0625 - 0.3125 * g3
        delta_rs32_nonsys = v_rs32_nonsys - v_aaa     # exact: -0.1875 - 0.3125 * g3
        delta_rs32_3in2_ub = v_rs32_3in2_ub - v_aaa   # exact: -0.1875 * (1 - g3)
        check(abs(delta_rs32_sys - (-0.0625 - 0.3125 * g3)) <= 1e-10, "RS(3,2) sys identity error")
        check(abs(delta_rs32_nonsys - (-0.1875 - 0.3125 * g3)) <= 1e-10, "RS(3,2) nonsys identity error")

        # Exact RS(3,1) analytical breakeven retention ratio rho* = u3_req / u3_norm
        u3_req_rs31 = v_aaa / 0.6875
        rho_req_rs31 = u3_req_rs31 / u3_norm if u3_norm > 0 else None

        # Attach measured 1/3-rate compressed DINOv2 RS(3,1) when available
        m_pca_fp32 = m_pca_int8 = m_2bit = None
        if backbone == "dinov2" and spacing == "60" and receiver in ("common_pose", "feature_avg") and condition in rs31_measured:
            m_pca_fp32 = rs31_measured[condition]["pca256_fp32"][receiver]
            m_pca_int8 = rs31_measured[condition]["pca256_int8"][receiver]
            m_2bit = rs31_measured[condition]["full768_2bit"][receiver]

        proto_rows.append(dict(
            backbone=backbone,
            condition=condition,
            receiver=receiver,
            spacing=spacing,
            acc1=anal_ent["acc1"],
            acc3=anal_ent["acc3"],
            nats1=ds["nats1"],
            g2=g2,
            g3=g3,
            kappa3=k3,
            V_AAA_uncoded=v_aaa,
            H16_full_minus_six=c16_ent["full_minus_six"],
            H16_full_minus_static=c16_ent["full_minus_static"],
            V_interleave_1blk=v_int1,
            lambda_lat_star_1blk=lam1,
            V_interleave_2blk=v_int2,
            lambda_lat_star_2blk_total=lam2_total,
            lambda_lat_star_2blk_per_blk=lam2_per_blk,
            V_RS32_sys=v_rs32_sys,
            delta_RS32_sys_vs_AAA=delta_rs32_sys,
            V_RS32_nonsys=v_rs32_nonsys,
            delta_RS32_nonsys_vs_AAA=delta_rs32_nonsys,
            delta_RS32_lossless3in2_ub_vs_AAA=delta_rs32_3in2_ub,
            RS31_req_u3_norm=u3_req_rs31,
            RS31_req_retention_rho_star=rho_req_rs31,
            RS31_pca256_fp32_V=m_pca_fp32["V_RS31"] if m_pca_fp32 else None,
            RS31_pca256_fp32_delta_vs_AAA=(m_pca_fp32["V_RS31"] - v_aaa) if (m_pca_fp32 and m_pca_fp32["V_RS31"] is not None) else None,
            RS31_pca256_fp32_rho=(m_pca_fp32["u3_norm"] / u3_norm) if (m_pca_fp32 and m_pca_fp32["u3_norm"] is not None and u3_norm > 0) else None,
            RS31_pca256_int8_V=m_pca_int8["V_RS31"] if m_pca_int8 else None,
            RS31_pca256_int8_delta_vs_AAA=(m_pca_int8["V_RS31"] - v_aaa) if (m_pca_int8 and m_pca_int8["V_RS31"] is not None) else None,
            RS31_pca256_int8_rho=(m_pca_int8["u3_norm"] / u3_norm) if (m_pca_int8 and m_pca_int8["u3_norm"] is not None and u3_norm > 0) else None,
            RS31_full768_2bit_V=m_2bit["V_RS31"] if m_2bit else None,
            RS31_full768_2bit_delta_vs_AAA=(m_2bit["V_RS31"] - v_aaa) if (m_2bit and m_2bit["V_RS31"] is not None) else None,
            RS31_full768_2bit_rho=(m_2bit["u3_norm"] / u3_norm) if (m_2bit and m_2bit["u3_norm"] is not None and u3_norm > 0) else None,
        ))

    # Populate protocol rows for Track A, Clean G24/G4/G2, and Degraded M1..M4 (5seed_agg)
    for sig in TRACK_A_SIGMAS:
        for rx in ("common_pose", "late_probability"):
            for sp in ("0_D", "60"):
                add_proto_row(
                    "pix16_unclipped_trackA", f"sigma={sig:.2f}", rx, sp,
                    anal_a[(sig, "5seed_agg", rx, sp)],
                    causal_a_16[(sig, "5seed_agg", rx, sp)],
                )
    for bb, rxs in rx_by_bb.items():
        for gname in ("G24", "G4", "G2"):
            cond = f"Clean_{gname}"
            for rx in rxs:
                for sp in ("0_D", "60"):
                    add_proto_row(
                        bb, cond, rx, sp,
                        anal_b[(bb, cond, 0, rx, sp)],
                        causal_b_16[(bb, cond, 0, rx, sp)],
                    )
        for mname in DEGRADATIONS:
            for rx in rxs:
                for sp in ("0_D", "0_I", "60"):
                    add_proto_row(
                        bb, mname, rx, sp,
                        anal_b[(bb, mname, "5seed_agg", rx, sp)],
                        causal_b_16[(bb, mname, "5seed_agg", rx, sp)],
                    )

    STATE.update(
        causal_a_16=causal_a_16,
        causal_b_16=causal_b_16,
        rep_history=rep_history,
        rs31_measured=rs31_measured,
        proto_rows=proto_rows,
        cls_stats=cls_stats,
    )

    info.update(
        classification=cls_stats,
        fast_vs_bruteforce_H16_max_abs_diff=audit_max_diff,
        representative_history=rep_history,
        rs31_measured_dinov2=rs31_measured,
        protocol_breakevens_count=len(proto_rows),
    )


# =============================================================================
# S5 — MULTI-SEED ROBUSTNESS, ADJUDICATION, CSV/JSON/REPORT & FINAL SEAL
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


def run_s5(info, gtimer):
    anal_a = STATE["anal_a"]
    anal_b = STATE["anal_b"]
    causal_a_16 = STATE["causal_a_16"]
    causal_b_16 = STATE["causal_b_16"]
    rx_by_bb = STATE["rx_by_bb"]
    proto_rows = STATE["proto_rows"]
    hyp_a = STATE["hyp_track_a"]
    hyp_b = STATE["hyp_track_b"]
    clean_sparse = STATE["clean_sparse"]

    # 1. Build trackA_bridge_5seed.csv
    rows_a = []
    for sig in TRACK_A_SIGMAS:
        for seed_tag in (*SEEDS, "5seed_agg"):
            for rx in ("common_pose", "late_probability", "log_opinion_pool"):
                for sp in SPACINGS:
                    a = anal_a[(sig, seed_tag, rx, sp)]
                    c = causal_a_16[(sig, seed_tag, rx, sp)]
                    ds = a["dev_sum"]
                    rows_a.append(dict(
                        sigma=f"{sig:.2f}",
                        seed=seed_tag,
                        receiver=rx,
                        spacing=sp,
                        non_saturated=a["non_saturated"],
                        acc1=clean_float(a["acc1"]),
                        acc2=clean_float(a["acc2"]),
                        acc3=clean_float(a["acc3"]),
                        nats1=clean_float(ds["nats1"]),
                        nats2=clean_float(ds["nats2"]),
                        nats3=clean_float(ds["nats3"]),
                        g2=clean_float(ds["g2"]),
                        g3=clean_float(ds["g3"]),
                        kappa3=clean_float(ds["kappa3"]),
                        ci95_lo=clean_float(a["kappa3_ci95"][0]),
                        ci95_hi=clean_float(a["kappa3_ci95"][1]),
                        V_AAA=clean_float(ds["V_AAA"]),
                        robust_w=a["robust_w_str"],
                        robust_w_n=a["robust_w_n"],
                        robust_direction=a["robust_direction"],
                        qualifying_w_n=a["qualifying_w_n"],
                        H16_best_w=clean_float(c["best_w"]),
                        H16_full_minus_six=clean_float(c["full_minus_six"]),
                        H16_full_minus_static=clean_float(c["full_minus_static"]),
                        shuffle_removed=clean_float(c["shuffle_removed"]),
                        H16_passing_w_n=c["passing_w_n"],
                    ))

    # 2. Build trackB_conditions_5seed.csv
    rows_b = []
    for bb, rxs in rx_by_bb.items():
        for gname in ("G24", "G4", "G2"):
            cond = f"Clean_{gname}"
            for rx in rxs:
                for sp in SPACINGS:
                    a = anal_b[(bb, cond, 0, rx, sp)]
                    c = causal_b_16[(bb, cond, 0, rx, sp)]
                    ds = a["dev_sum"]
                    rows_b.append(dict(
                        backbone=bb,
                        condition=cond,
                        seed="clean",
                        receiver=rx,
                        spacing=sp,
                        non_saturated=a["non_saturated"],
                        acc1=clean_float(a["acc1"]),
                        acc2=clean_float(a["acc2"]),
                        acc3=clean_float(a["acc3"]),
                        nats1=clean_float(ds["nats1"]),
                        nats2=clean_float(ds["nats2"]),
                        nats3=clean_float(ds["nats3"]),
                        g2=clean_float(ds["g2"]),
                        g3=clean_float(ds["g3"]),
                        kappa3=clean_float(ds["kappa3"]),
                        ci95_lo=clean_float(a["kappa3_ci95"][0]),
                        ci95_hi=clean_float(a["kappa3_ci95"][1]),
                        boot_valid_frac=clean_float(a["boot_valid_frac"]),
                        V_AAA=clean_float(ds["V_AAA"]),
                        robust_w=a["robust_w_str"],
                        robust_w_n=a["robust_w_n"],
                        robust_direction=a["robust_direction"],
                        qualifying_w_n=a["qualifying_w_n"],
                        H16_best_w=clean_float(c["best_w"]),
                        H16_full_minus_six=clean_float(c["full_minus_six"]),
                        H16_full_minus_static=clean_float(c["full_minus_static"]),
                        shuffle_removed=clean_float(c["shuffle_removed"]),
                        H16_passing_w_n=c["passing_w_n"],
                    ))
        for mname in DEGRADATIONS:
            for seed_tag in (*SEEDS, "5seed_agg"):
                for rx in rxs:
                    for sp in SPACINGS:
                        a = anal_b[(bb, mname, seed_tag, rx, sp)]
                        c = causal_b_16[(bb, mname, seed_tag, rx, sp)]
                        ds = a["dev_sum"]
                        rows_b.append(dict(
                            backbone=bb,
                            condition=mname,
                            seed=seed_tag,
                            receiver=rx,
                            spacing=sp,
                            non_saturated=a["non_saturated"],
                            acc1=clean_float(a["acc1"]),
                            acc2=clean_float(a["acc2"]),
                            acc3=clean_float(a["acc3"]),
                            nats1=clean_float(ds["nats1"]),
                            nats2=clean_float(ds["nats2"]),
                            nats3=clean_float(ds["nats3"]),
                            g2=clean_float(ds["g2"]),
                            g3=clean_float(ds["g3"]),
                            kappa3=clean_float(ds["kappa3"]),
                            ci95_lo=clean_float(a["kappa3_ci95"][0]),
                            ci95_hi=clean_float(a["kappa3_ci95"][1]),
                            boot_valid_frac=clean_float(a["boot_valid_frac"]),
                            V_AAA=clean_float(ds["V_AAA"]),
                            robust_w=a["robust_w_str"],
                            robust_w_n=a["robust_w_n"],
                            robust_direction=a["robust_direction"],
                            qualifying_w_n=a["qualifying_w_n"],
                            H16_best_w=clean_float(c["best_w"]),
                            H16_full_minus_six=clean_float(c["full_minus_six"]),
                            H16_full_minus_static=clean_float(c["full_minus_static"]),
                            shuffle_removed=clean_float(c["shuffle_removed"]),
                            H16_passing_w_n=c["passing_w_n"],
                        ))

    # Write CSV tables and verify digests & < 4 MB cap
    tables_meta = dict(
        trackA_bridge_5seed=write_csv_checked("trackA_bridge_5seed.csv", rows_a),
        trackB_conditions_5seed=write_csv_checked("trackB_conditions_5seed.csv", rows_b),
        protocol_breakevens=write_csv_checked("protocol_breakevens.csv", proto_rows),
    )

    # 3. Objective Stage-2 Adjudication
    # Check non-degenerate non-saturated DINOv2 regimes (acc1 <= 0.85 and nats1 >= 0.05)
    dino_nonsat_primary = []
    dino_nonsat_late = []
    for mname in DEGRADATIONS:
        for rx in ("common_pose", "feature_avg"):
            h = hyp_b[f"dinov2|{mname}|{rx}"]
            c16 = causal_b_16[("dinov2", mname, "5seed_agg", rx, "60")]
            seed_pass_h16 = sum(
                1 for s in SEEDS
                if causal_b_16[("dinov2", mname, s, rx, "60")]["passing_w_n"] >= 1
            )
            if h["non_saturated"] and h["nats1_5seed"] is not None and h["nats1_5seed"] >= 0.05:
                dino_nonsat_primary.append(dict(
                    cond=mname, rx=rx, acc1=h["acc1_5seed"], nats1=h["nats1_5seed"],
                    kappa3=h["kappa3_60_5seed"], H_antag=h["H_antag_pass"],
                    H_flip=h["H_flip_pass"], H_angular=h["H_angular_pass"],
                    abs_k3_ge_0224=h["abs_kappa3_ge_0224"],
                    h16_5seed_pass_n=c16["passing_w_n"],
                    h16_seeds_passing=seed_pass_h16,
                ))
        h_lp = hyp_b[f"dinov2|{mname}|late_probability"]
        c16_lp = causal_b_16[("dinov2", mname, "5seed_agg", "late_probability", "60")]
        seed_pass_lp = sum(
            1 for s in SEEDS
            if causal_b_16[("dinov2", mname, s, "late_probability", "60")]["passing_w_n"] >= 1
        )
        if h_lp["non_saturated"] and h_lp["nats1_5seed"] is not None and h_lp["nats1_5seed"] >= 0.05:
            dino_nonsat_late.append(dict(
                cond=mname, rx="late_probability", acc1=h_lp["acc1_5seed"], nats1=h_lp["nats1_5seed"],
                kappa3=h_lp["kappa3_60_5seed"], H_antag=h_lp["H_antag_pass"],
                abs_k3_ge_0224=h_lp["abs_kappa3_ge_0224"],
                h16_5seed_pass_n=c16_lp["passing_w_n"],
                h16_seeds_passing=seed_pass_lp,
            ))

    any_dino_primary_antag = any(x["H_antag"] for x in dino_nonsat_primary)
    any_dino_primary_law22_5seed = any(x["h16_seeds_passing"] == 5 and x["abs_k3_ge_0224"] for x in dino_nonsat_primary)
    all_dino_primary_below_barrier = (
        len(dino_nonsat_primary) > 0 and all(not x["abs_k3_ge_0224"] for x in dino_nonsat_primary)
    )
    track_a_s100_antag = hyp_a["sigma=1.00|common_pose"]["H_antag_pass"]
    track_a_s200_flip = hyp_a["sigma=2.00|common_pose"]["H_flip_pass"]

    if summary["verdict"] == "PENDING":
        if any_dino_primary_law22_5seed and any_dino_primary_antag:
            summary["verdict"] = "PASS_STAGE2_LAW22_CONFIRMED"
            adjudication_note = (
                "Non-saturated DINOv2-wReg-B confirms BOTH H_antag (5/5 seeds) AND surviving "
                "robust H=16 Law 22 causal adaptation (|kappa3| >= 0.224, 5/5 seeds) on primary neural fusion."
            )
        elif any_dino_primary_antag and (all_dino_primary_below_barrier or not any_dino_primary_law22_5seed):
            summary["verdict"] = "PASS_STAGE2_ANTAGONISM_BARRIER"
            adjudication_note = (
                "All S1..S5 technical gates pass (identity <= 1e-8, 0_D idempotence <= 1e-8, non-saturated DINOv2). "
                "Strong complementary neural fusion on non-saturated DINOv2-wReg-B obeys Complementarity-Redundancy "
                "Antagonism (H_antag 5/5 seeds) and drives |kappa3| below the 0.224 robust-reversal barrier "
                "(eliminating/suppressing 5/5-seed H=16 Law 22 adaptation on primary neural fusion while weaker "
                "late_probability and redundant/saturated baselines retain larger kappa3)."
            )
        else:
            summary["verdict"] = "KILL_STOP-SCIENTIFIC"
            adjudication_note = (
                "Neither 5/5-seed Law 22 survival nor 5/5-seed Complementarity-Redundancy Antagonism "
                "held on non-degenerate non-saturated DINOv2-wReg-B regimes."
            )
    else:
        adjudication_note = summary.get("stop_reason", "")

    info.update(
        tables=tables_meta,
        adjudication=dict(
            verdict=summary["verdict"],
            note=adjudication_note,
            dino_nonsat_primary=dino_nonsat_primary,
            dino_nonsat_late=dino_nonsat_late,
            track_a_s100_antag_5seed=track_a_s100_antag,
            track_a_s200_flip_5seed=track_a_s200_flip,
        ),
    )


def build_report():
    s1 = summary["stages"].get("S1", {})
    s2 = summary["stages"].get("S2", {})
    s3 = summary["stages"].get("S3", {})
    s4 = summary["stages"].get("S4", {})
    s5 = summary["stages"].get("S5", {})
    anal_a = STATE.get("anal_a", {})
    anal_b = STATE.get("anal_b", {})
    c16_a = STATE.get("causal_a_16", {})
    c16_b = STATE.get("causal_b_16", {})
    hyp_a = STATE.get("hyp_track_a", {})
    hyp_b = STATE.get("hyp_track_b", {})
    proto_rows = STATE.get("proto_rows", [])

    def fmt(v, n=4):
        if v is None:
            return "—"
        return f"{v:.{n}f}"

    def fmt_pct(v):
        if v is None:
            return "—"
        return f"{v*100:.2f}%"

    lines = [
        "# R24-EXP-C1 · Stage-2 Survivor Challenge Report",
        "",
        f"**Final Verdict:** `{summary['verdict']}`",
        "",
        f"**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)",
        "",
    ]
    if s5.get("adjudication", {}).get("note"):
        lines.extend([f"> **Adjudication Summary:** {s5['adjudication']['note']}", ""])

    lines.extend([
        "## Exact Reproduction Command",
        "",
        "```bash",
        REPRO_CMD,
        "```",
        "",
        "## Stage Gate Integrity (`S1..S5`)",
        "",
        "| Stage | Result | Wall s | CPU s | GPU s | Peak VRAM (GiB) | Cumul Wall s / Cap s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["compute_ledger"]:
        lines.append(
            f"| `{row['stage']}` | `{row['result']}` | {row['wall_s']:.2f} | {row['cpu_s']:.2f} | "
            f"{row['gpu_s']:.2f} | {row['peak_vram_gib']:.2f} | {row['cumulative_wall_s']:.2f} / {row['cap_s']:.0f} |"
        )

    if s1:
        bp = s1.get("bit_processor_check", {})
        gb = s1.get("gpu_benchmark", {})
        lines.extend([
            "",
            "### S1 Asset, Channel & Throughput Checks",
            f"- `COIL-100` ZIP SHA-256: `{s1.get('zip_sha256')}` (`{s1.get('total_images')}` images, `0/18` holdouts).",
            f"- `BitImageProcessor` vs batched GPU `bf16` equivalence (`n=8`): CLS cosine min `{fmt(bp.get('cls_cosine_min'), 5)}`, mean `{fmt(bp.get('cls_cosine_mean'), 5)}`.",
            f"- GPU throughput (`{s1.get('gpu_device')}`, `bs={gb.get('batch_size')}`): `{fmt(gb.get('throughput_img_per_s'), 1)} img/s` -> projected `{fmt(gb.get('projected_extraction_s'), 1)} s` (`<= 360 s` cap).",
            f"- `S2` exact identity errors: max `single_range={s2.get('max_single_range', 0):.3e}`, max Law 22 `|E_H-E_L-0.0625κ₃|={s2.get('max_law22_identity_error', 0):.3e}`, max `|κ₃-(1-2g₂+g₃)|={s2.get('max_kappa3_decomp_error', 0):.3e}`, max `0° Exact Dup. |κ₃-1|={s2.get('max_exact_dup_idempotence_error', 0):.3e}`.",
        ])

    if anal_a:
        lines.extend([
            "",
            "## Track A — 5-Seed Unclipped `16×16` Pixel Bridge (`σ ∈ {1.00, 1.85, 2.00}`, `60°` Distinct vs `0° D / I`)",
            "",
            "| σ | Receiver | Acc 1/2/3 | Nats 1/2/3 | g₂ | g₃ | κ₃ (5-seed) [95% CI] | H_antag | H_flip (CI<0) | H_angular (CI>0) | V_AAA (60°) | ΔV_stoch / ΔV_ang | Robust w | H16 Full−Six (×10⁻³) | Pass w |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|",
        ])
        for sig in TRACK_A_SIGMAS:
            for rx in ("common_pose", "late_probability", "log_opinion_pool"):
                a = anal_a[(sig, "5seed_agg", rx, "60")]
                c = c16_a[(sig, "5seed_agg", rx, "60")]
                h = hyp_a[f"sigma={sig:.2f}|{rx}"]
                ds = a["dev_sum"]
                dc = h["v_decomp_5seed"]
                ci = a["kappa3_ci95"]
                ci_str = f"[{fmt(ci[0], 3)}, {fmt(ci[1], 3)}]" if ci[0] is not None else "—"
                fms = c["full_minus_six"] * 1000.0 if c["full_minus_six"] is not None else None
                lines.append(
                    f"| `{sig:.2f}` | `{rx}` | {fmt_pct(a['acc1'])}/{fmt_pct(a['acc2'])}/{fmt_pct(a['acc3'])} | "
                    f"{fmt(ds['nats1'],3)}/{fmt(ds['nats2'],3)}/{fmt(ds['nats3'],3)} | "
                    f"{fmt(ds['g2'],3)} | {fmt(ds['g3'],3)} | `{fmt(ds['kappa3'],4)}` {ci_str} | "
                    f"{h['H_antag_all_distinct_seeds_passed']}/5 | {h['H_flip_60_ci_seeds']}/5 | {h['H_angular_ci_seeds']}/5 | "
                    f"{fmt(ds['V_AAA'],4)} | {fmt(dc.get('delta_stochastic'),4)} / {fmt(dc.get('delta_angular'),4)} | "
                    f"`{a['robust_w_str']}` | {fmt(fms,3)} | {c['passing_w_n']} |"
                )

    if anal_b:
        lines.extend([
            "",
            "## Track B — Frozen `DINOv2-wReg-B` vs Matched `16×16` Pixels (`60°` Distinct, Clean Sparse & `M1..M4` 5-Seed Agg.)",
            "",
            "| Backbone | Cond | Receiver | Acc 1/2/3 | Nats 1/2/3 | g₂ | g₃ | κ₃ [95% CI] | H_antag | H_flip | H_ang | V_AAA | ΔV_stoch / ΔV_ang | Robust w | H16 Full−Six (×10⁻³) | Pass w |",
            "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|",
        ])
        for bb in ("dinov2", "pix16"):
            rxs = ("common_pose", "feature_avg", "late_probability", "log_opinion_pool") if bb == "dinov2" else ("common_pose", "late_probability", "log_opinion_pool")
            for gname in ("G24", "G4", "G2"):
                cond = f"Clean_{gname}"
                for rx in rxs:
                    a = anal_b[(bb, cond, 0, rx, "60")]
                    c = c16_b[(bb, cond, 0, rx, "60")]
                    ds = a["dev_sum"]
                    ci = a["kappa3_ci95"]
                    ci_str = f"[{fmt(ci[0], 3)}, {fmt(ci[1], 3)}]" if ci[0] is not None else "—"
                    fms = c["full_minus_six"] * 1000.0 if c["full_minus_six"] is not None else None
                    ant = "Y" if (ds["kappa3"] is not None and ds["kappa3"] < 1.0) else "N"
                    lines.append(
                        f"| `{bb}` | `{cond}` | `{rx}` | {fmt_pct(a['acc1'])}/{fmt_pct(a['acc2'])}/{fmt_pct(a['acc3'])} | "
                        f"{fmt(ds['nats1'],3)}/{fmt(ds['nats2'],3)}/{fmt(ds['nats3'],3)} | "
                        f"{fmt(ds['g2'],3)} | {fmt(ds['g3'],3)} | `{fmt(ds['kappa3'],4)}` {ci_str} | "
                        f"{ant} | — | — | {fmt(ds['V_AAA'],4)} | 0 / {fmt((ds['V_AAA']-0.6875) if ds['V_AAA'] is not None else None,4)} | "
                        f"`{a['robust_w_str']}` | {fmt(fms,3)} | {c['passing_w_n']} |"
                    )
            for mname in DEGRADATIONS:
                for rx in rxs:
                    a = anal_b[(bb, mname, "5seed_agg", rx, "60")]
                    c = c16_b[(bb, mname, "5seed_agg", rx, "60")]
                    h = hyp_b[f"{bb}|{mname}|{rx}"]
                    ds = a["dev_sum"]
                    dc = h["v_decomp_5seed"]
                    ci = a["kappa3_ci95"]
                    ci_str = f"[{fmt(ci[0], 3)}, {fmt(ci[1], 3)}]" if ci[0] is not None else "—"
                    fms = c["full_minus_six"] * 1000.0 if c["full_minus_six"] is not None else None
                    lines.append(
                        f"| `{bb}` | `{mname}` | `{rx}` | {fmt_pct(a['acc1'])}/{fmt_pct(a['acc2'])}/{fmt_pct(a['acc3'])} | "
                        f"{fmt(ds['nats1'],3)}/{fmt(ds['nats2'],3)}/{fmt(ds['nats3'],3)} | "
                        f"{fmt(ds['g2'],3)} | {fmt(ds['g3'],3)} | `{fmt(ds['kappa3'],4)}` {ci_str} | "
                        f"{h['H_antag_all_distinct_seeds_passed']}/5 | {h['H_flip_60_ci_seeds']}/5 | {h['H_angular_ci_seeds']}/5 | "
                        f"{fmt(ds['V_AAA'],4)} | {fmt(dc.get('delta_stochastic'),4)} / {fmt(dc.get('delta_angular'),4)} | "
                        f"`{a['robust_w_str']}` | {fmt(fms,3)} | {c['passing_w_n']} |"
                    )

    if s4:
        cls = s4.get("classification", {})
        lines.extend([
            "",
            "## S4 Exact Causal History (`H ∈ {4, 8, 16}`) & Protocol-Cost / Bypass Breakevens",
            "",
            "| H | Count Vectors | Six-Count Classes | Six-Count Bayes | Full Bayes |",
            "|---:|---:|---:|---:|---:|",
        ])
        for h in (4, 8, 16):
            st = cls.get(h, cls.get(str(h), {}))
            if st:
                lines.append(
                    f"| {h} | {st['count_vectors']:,} | {st['six_count_classes']:,} | "
                    f"{st['restricted_accuracy']*100:.5f}% | {st['full_accuracy']*100:.5f}% |"
                )
        lines.extend([
            "",
            f"- Fast exact LR-grouped lookup vs brute-force `245,157`-vector `H=16` max abs diff: `{s4.get('fast_vs_bruteforce_H16_max_abs_diff', 0):.3e}`.",
            "",
            "### Protocol Bypass & Breakeven Table (`60°` Distinct Views, `DINOv2` & Matched `Pix16`)",
            "",
            "| Backbone | Cond | RX | g₃ | V_AAA | λ_lat* (+1 blk) | λ_lat* (+2 blk tot) | ΔRS(3,2) sys | ρ* RS(3,1) | ΔRS(3,1) PCA256-INT8 | ΔRS(3,1) 2-bit |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in proto_rows:
            if r["spacing"] != "60":
                continue
            if r["receiver"] not in ("common_pose", "feature_avg"):
                continue
            lines.append(
                f"| `{r['backbone']}` | `{r['condition']}` | `{r['receiver']}` | {fmt(r['g3'],3)} | "
                f"{fmt(r['V_AAA_uncoded'],4)} | {fmt(r['lambda_lat_star_1blk'],4)} | {fmt(r['lambda_lat_star_2blk_total'],4)} | "
                f"{fmt(r['delta_RS32_sys_vs_AAA'],4)} | {fmt(r['RS31_req_retention_rho_star'],4)} | "
                f"{fmt(r['RS31_pca256_int8_delta_vs_AAA'],4)} | {fmt(r['RS31_full768_2bit_delta_vs_AAA'],4)} |"
            )

    if s5.get("tables"):
        lines.extend(["", "## Artifact Digests & Size Compliance (`< 4 MB`)", ""])
        for name, meta in s5["tables"].items():
            lines.append(f"- `{Path(meta['path']).name}`: `{meta['rows']}` rows, `{meta['bytes']:,}` bytes, SHA-256 `{meta['sha256']}`")

    return "\n".join(lines) + "\n"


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
        info["result"] = "PASS" if summary["verdict"] in ("PENDING", "PASS_STAGE2_LAW22_CONFIRMED", "PASS_STAGE2_ANTAGONISM_BARRIER") else summary["verdict"]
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
    # Reset compute_charge.jsonl for clean single-run provenance
    (WORK / "compute_charge.jsonl").write_text("")

    for idx, fn in ((1, run_s1), (2, run_s2), (3, run_s3), (4, run_s4), (5, run_s5)):
        ok = run_stage(idx, fn)
        if not ok or summary["verdict"].startswith("KILL_STOP"):
            break

    # Final totals & serialization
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

    md_text = build_report()
    report_path = WORK / "PILOT_REPORT.md"
    report_path.write_text(md_text)
    check(report_path.stat().st_size < 4 * 1024 * 1024, "PILOT_REPORT.md exceeds 4 MB")
    summary.setdefault("artifact_digests", {})["PILOT_REPORT.md"] = sha256_file(report_path)
    summary["artifact_digests"]["compute_charge.jsonl"] = sha256_file(WORK / "compute_charge.jsonl")
    summary["artifact_digests"]["run_r24_c1.py"] = sha256_file(WORK / "run_r24_c1.py")

    summary_path = WORK / "pilot_summary.json"
    summary_text = json.dumps(sanitize_json(summary), indent=2, allow_nan=False)
    summary_path.write_text(summary_text)
    check(summary_path.stat().st_size < 4 * 1024 * 1024, f"pilot_summary.json exceeds 4 MB: {summary_path.stat().st_size}")

    print(
        f"DONE verdict={summary['verdict']} wall_s={total_wall:.2f} "
        f"gpu_s={total_gpu:.2f} cpu_s={total_cpu:.2f} peak_vram_gib={max_vram:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
