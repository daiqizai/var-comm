#!/usr/bin/env python3
"""
R46-C1: ALOI-CALIB Remediation & Complete Pre-Unseal Verification (ZERO ALOI-CONFIRM Access).

Fixes EVERY P0 & P1 defect identified in R45-AUDIT (`rounds/R45/reviews/R45_audit_codex.md`):
  1. P0 FIX: `fixed_beta1` uses fitted singleton inverse temperature `{1: b1, 2: b1, 3: b1}` for all
     4 base receivers (`feature_avg`, `common_pose`, `wrong_pose`, `indep_pose`) and R28 outer
     `gamma=1.0` on calibrated gallery24 singletons for `log_opinion_pool` & `late_probability`.
     Enforces hard runtime invariants on EVERY (level, seed, spacing, receiver):
       - max|u_fixed[:, [1,2,4]] - u_subset[:, [1,2,4]]| <= 1e-12 (cal & eval)
       - max|acc_fixed - acc_subset| == 0.0 (cal & eval)
       - |grad_at_beta| <= 1e-8 for every interior beta fit
       - Exports full beta optimization diagnostics (NLL, grad, bounds, status) to `r46_betas.csv`
       - Saves L2 60 deg raw calibration scores to `.semcom_lead_cache/r46_c1_raw_scores/` (with
         SHA-256 recorded) so an independent auditor can re-run `brentq` from raw scores!
  2. COMPLETE R28 PROTOCOL PARITY ON ALOI-CALIB:
     - All 3 levels (L2, L3, M1) x 5 seeds (2401..2405) x N_REAL=3 x ALL 3 spacings (60, 0_D, 0_I)
       x ALL 6 R28 receivers (`feature_avg`, `common_pose`, `wrong_pose`, `indep_pose`,
       `log_opinion_pool`, `late_probability`).
     - Verifies `0_D` fixed-beta feature_avg prediction idempotence (max_pred_diff==0,
       max_score_diff<=1e-13, |kappa3-1.0|<=1e-10) and `60` wrong_pose misalignment (>1e-3).
     - Complete R28 Gate A (normalized utility, H=16, w=0.23 + w=0.20, F/S/Q/BestStatic + 6 criteria),
       Gate B (corrected 3-way decomposition T,R,A,B,B',R',A',J + |K_FA1|-|K_C1| + 0_D/0_I controls,
       <=1e-12 telescoping), and Gate C on L2 (real serialized INT8 framed packets + byte-level
       reversible +1-block interleaver + 576,000-slot paired traces).
     - Exact 20,000-draw NumPy PCG64(20261229) paired object-cluster bootstrap with linear quantiles.
  3. COMPLETE TWO-AXIS & 1D PROTOCOL REMEDIATION:
     - Exports ALL THREE view pairs (`110`, `101`, `011`) explicitly (270 distinct rows; ZERO omitted
       `101` rows!), with `is_cal_opt_pair` flag.
     - Reports BOTH raw nat AND normalized accuracy-equivalent utilities, uncapped `D_over_Full`,
       linear paired non-inferiority margin `(U_D - U_Static) - 0.95*(U_Full - U_Static)` + 95% CI,
       and deterministic `interleave_rho_star_status` in {INTERIOR, ENDPOINT_TIE_1.0, NO_CROSSING, DEGENERATE_MULTI}.
     - Exports clean object-disjoint 50/50 split sensitivity (`r46_aloi_calib_50_50_sensitivity.csv`)
       across all 4 partitions (first50/last50, even50/odd50) for refit-route & fixed-route FFCFFCC.
  4. HARDENED CUSTODY, PARITY, AND SELF-REPLAY:
     - Two-phase +768 MiB spike & release host-PID handshake with `supervisor_r46_c1.py`.
     - Single-read PNG verification (`read_bytes()` -> SHA-256 -> `io.BytesIO`, exact 7,200 opens).
     - Hard `pass_0995` abort gate on 64-image degraded parity vs BOTH HF-PIL-uint8 AND HF-Continuous-FP32
       across L2, L3, M1 + R32 exact seed 240102.
     - Explicit in-process VRAM assert (<=16.0 GiB allocated & reserved) after every (level, seed).
     - Built-in fresh disk self-replay asserting max|replay - reported| <= 1e-12!
"""
import csv
import hashlib
import io
import itertools
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

T0 = float(os.environ.get("R46_C1_START_MONO", repr(time.monotonic())))
WT = Path("<WORKTREE>")
CACHE = Path("<LOCAL_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

OUT_DIR = WT / "experiments/R46-C1_aloi_calib_remediation_lock"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_SCORES_DIR = CACHE / "r46_c1_raw_scores"
RAW_SCORES_DIR.mkdir(parents=True, exist_ok=True)

ALOI_CALIB_DIR = CACHE / "datasets_r28/extracted"
CALIB_MANIFEST = WT / "rounds/R28/manifests/aloi_calib_manifest.json"
R32_CLEAN_CLS = CACHE / "r32_c1_outputs/s3_calib_hf_fp32_cls.npy"
DINO_CKPT = Path("<LOCAL_CKPT_ROOT>/checkpoints/dinov2_wreg_base")

HS_SPIKE_READY = OUT_DIR / ".handshake_spike_ready"
HS_SPIKE_ACK = OUT_DIR / ".handshake_spike_ack"
HS_FREE_READY = OUT_DIR / ".handshake_free_ready"
HS_FREE_ACK = OUT_DIR / ".handshake_free_ack"

EXPECTED_CALIB_MANIFEST_SHA256 = "ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_R32_CLS_SHA256 = "4c2b8219146c7f0073b80314c5eeef6af607fca46c5fca0575146ee743803633"

SEEDS = (2401, 2402, 2403, 2404, 2405)
N_REAL = 3
LEVELS = ("L2", "L3", "M1")
SPACINGS = ("60", "0_D", "0_I")
SPACING_SHIFTS = {
    "60": ((0, 1, 2), (0, 4, 8)),
    "0_D": ((0, 0, 0), (0, 0, 0)),
    "0_I": ((0, 1, 2), (0, 0, 0)),
}
WRONG_POSE_G_SHIFT_60 = (0, 12, 6)
DEGRADATION_LADDER = {
    "L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2),
    "L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, seed_slot=3),
    "M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, seed_slot=0),
}

BASE_RX = ("feature_avg", "common_pose", "wrong_pose", "indep_pose")
ALT_RX = ("log_opinion_pool", "late_probability")
ALL_RX = BASE_RX + ALT_RX

A_REF = 6007.0 / 36000.0
A_ELIG_LO = 3307.0 / 36000.0
A_ELIG_HI = 8707.0 / 36000.0
BETA_MIN, BETA_MAX = 1e-4, 100.0
TIE_TOL = 1e-12
BATCH_SIZE = 128
LOG100 = math.log(100.0)
BOOT_SEED = 20261229
BOOT_DRAWS = 20000
TRACE_SEED = 280401
TRACE_EPISODES_PER_REGIME = 8
TRACE_BURST_LEN = 24
W_EVAL_LIST = (0.15, 0.16, 0.20, 0.23, 0.25)

PKT_MAGIC = b"R28I"
PKT_VERSION = 1
PKT_CODEC_INT8 = 1
PKT_HEADER_FMT = "<4sBBHII"
PKT_HEADER_BYTES = struct.calcsize(PKT_HEADER_FMT)
assert PKT_HEADER_BYTES == 16

MASKS = list(itertools.product((0, 1), repeat=3))
PAIR_DEFS = {"110": (6, 1), "101": (5, 2), "011": (3, 4)}
HARD_VRAM_GIB = 16.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    import numpy as np
    from PIL import Image
    from scipy.optimize import brentq
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoImageProcessor

    P = np.array([
        [11, 1, 1, 3, 1, 3, 3, 9],
        [9, 3, 3, 1, 3, 1, 1, 11],
    ], dtype=np.float64) / 32.0
    PK = np.array([[11, 3, 9, 9], [9, 9, 3, 11]], dtype=np.float64) / 32.0
    SIGNS = np.array([(-1) ** (3 - sum(m)) for m in MASKS], dtype=np.float64)
    STATS8 = np.array([
        [m[0], m[1], m[2], m[0] & m[1], m[0] & m[2], m[1] & m[2]]
        for m in MASKS
    ], dtype=np.int64)
    M_ARR = np.array(MASKS, dtype=np.int64)

    # 1. Verify custody & immutable digests (CONFIRM must be physically hidden by unshare tmpfs!)
    check(not (WT / "rounds/R28/manifests/aloi_confirm_manifest.json").exists(), "CONFIRM manifest must be hidden by unshare!")
    check(sha256_file(CALIB_MANIFEST) == EXPECTED_CALIB_MANIFEST_SHA256, "CALIB manifest SHA mismatch")
    check(sha256_file(DINO_CKPT / "model.safetensors") == EXPECTED_DINO_SHA256, "DINO ckpt SHA mismatch")
    check(sha256_file(R32_CLEAN_CLS) == EXPECTED_R32_CLS_SHA256, "R32 clean CLS SHA mismatch")

    manifest = json.loads(CALIB_MANIFEST.read_text(encoding="utf-8"))
    oids = manifest["object_ids_ordered"]
    check(len(oids) == 100 and len(manifest["images"]) == 7200, "Unexpected CALIB manifest size")
    img_map = {(r["object_id"], r["view_idx"]): r for r in manifest["images"]}
    for r in manifest["images"]:
        check(r["rel_path"].startswith("ALOI_CALIB/") and "CONFIRM" not in r["rel_path"].upper(), f"Forbidden path: {r['rel_path']}")

    # 2. Pure FP32 CUDA init (TF32 OFF, ZERO BF16) + Two-Phase Spike/Release Host-PID Handshake
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.20, 0)

    hs_buf = torch.empty((192, 1024, 1024), dtype=torch.float32, device="cuda:0")  # +768 MiB spike
    torch.cuda.synchronize()
    HS_SPIKE_READY.write_text("SPIKE_READY\n")
    t_w = time.monotonic()
    while not HS_SPIKE_ACK.exists() and (time.monotonic() - t_w) < 15.0:
        time.sleep(0.05)
    check(HS_SPIKE_ACK.exists(), "Supervisor did not acknowledge Phase-A spike within 15s!")

    del hs_buf
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    HS_FREE_READY.write_text("FREE_READY\n")
    t_w2 = time.monotonic()
    while not HS_FREE_ACK.exists() and (time.monotonic() - t_w2) < 15.0:
        time.sleep(0.05)
    check(HS_FREE_ACK.exists(), "Supervisor did not acknowledge Phase-B release within 15s!")

    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().cuda()
    proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    mean_t = torch.tensor(proc.image_mean, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
    std_t = torch.tensor(proc.image_std, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
    torch.cuda.synchronize()
    print(f"[R46-C1] Model FP32 loaded & two-phase handshake verified at {time.monotonic()-T0:.2f}s", flush=True)

    # 3. Single-read SHA-256 verification + frozen +24/+24 black pad -> 128x128 bicubic (exact 7,200 PNG opens!)
    t_ld0 = time.monotonic()
    imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    for ci, oid in enumerate(oids):
        for vi in range(72):
            rec = img_map[(oid, vi)]
            raw = (ALOI_CALIB_DIR / rec["rel_path"]).read_bytes()
            check(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Digest fail: {rec['rel_path']}")
            with Image.open(io.BytesIO(raw)) as im:
                check(im.size == (192, 144) and im.mode == "RGB", f"Size fail: {im.size}")
                arr144 = np.asarray(im, dtype=np.uint8)
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)
    print(f"[R46-C1] Single-read verified & preprocessed 7,200 ALOI-CALIB PNGs in {time.monotonic()-t_ld0:.2f}s", flush=True)

    # 4. Canonical HF-FP32 Clean Gallery (views 0::3) + Hard Parity Gates (HF-PIL-uint8 & HF-Continuous-FP32)
    r32_cls = np.load(str(R32_CLEAN_CLS)).astype(np.float64).reshape(100, 72, 768)
    r32_cls = r32_cls / np.maximum(np.linalg.norm(r32_cls, axis=-1, keepdims=True), 1e-12)

    def extract_hf_fp32_pil(arr_u8):
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr_u8), BATCH_SIZE):
                pils = [Image.fromarray(arr_u8[k]) for k in range(i, min(i + BATCH_SIZE, len(arr_u8)))]
                pv = proc(images=pils, return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                f = F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1)
                outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0)

    def extract_hf_fp32_continuous(arr_hwc_f32):
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr_hwc_f32), BATCH_SIZE):
                imgs_f = [arr_hwc_f32[k] for k in range(i, min(i + BATCH_SIZE, len(arr_hwc_f32)))]
                pv = proc(images=imgs_f, do_rescale=False, input_data_format="channels_last", return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                f = F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1)
                outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0)

    def extract_gpu_fp32(x_01):
        outs = []
        with torch.no_grad():
            for i in range(0, x_01.shape[0], BATCH_SIZE):
                b = x_01[i:i + BATCH_SIZE]
                r = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
                f = F.normalize(dino(pixel_values=r).last_hidden_state[:, 0].float(), p=2, dim=-1)
                outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0)

    strat_gal_u8 = np.stack([imgs_128[r, v] for v in (0, 18, 36, 54) for r in range(16)], axis=0)
    strat_gal_hf = extract_hf_fp32_pil(strat_gal_u8)
    strat_gal_r32 = np.stack([r32_cls[r, v] for v in (0, 18, 36, 54) for r in range(16)], axis=0)
    gal_parity_cos = (strat_gal_hf * strat_gal_r32).sum(axis=-1)
    check(float(gal_parity_cos.min()) >= 0.999999, f"R32 clean gallery parity mismatch: {gal_parity_cos.min()}")
    print(f"[R46-C1] Clean gallery HF-FP32 parity (64 imgs): min={gal_parity_cos.min():.7f} mean={gal_parity_cos.mean():.7f}", flush=True)

    def gauss_blur_gpu(x, sigma):
        if sigma <= 0.0:
            return x.clone()
        rad = int(math.ceil(3.0 * sigma))
        coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
        k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
        k1 = k1 / k1.sum()
        kh = k1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
        kv = k1.view(1, 1, -1, 1).expand(3, 1, -1, 1)
        y = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=3)
        return F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), kv, groups=3)

    def degrade_gpu(x_01, blur_sigma, cut_size, noise_sigma, gen):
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

    # Hard abort parity gate (>= 0.995) testing BOTH HF-PIL-uint8 AND HF-Continuous-FP32 (plus R32 seed 240102 on M1!)
    strat_deg_u8 = np.stack([imgs_128[r, v] for v in (2, 20, 38, 56) for r in range(16)], axis=0)
    strat_deg_x01 = torch.from_numpy(strat_deg_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
    deg_parity = {}
    parity_specs = [
        ("L2", 240102),
        ("L3", 240103),
        ("M1", 240100),
        ("M1_r32seed240102", 240102),
    ]
    for tag, pseed in parity_specs:
        lvl_key = tag.split("_")[0]
        cfg = DEGRADATION_LADDER[lvl_key]
        gp = torch.Generator(device="cuda:0").manual_seed(pseed)
        xd = degrade_gpu(strat_deg_x01, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gp)
        xd_hwc_f32 = xd.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
        xd_u8 = np.round(xd_hwc_f32 * 255.0).clip(0, 255).astype(np.uint8)
        f_gpu = extract_gpu_fp32(xd)
        f_hf_pil = extract_hf_fp32_pil(xd_u8)
        f_hf_f32 = extract_hf_fp32_continuous(xd_hwc_f32)
        cs_pil = (f_hf_pil * f_gpu).sum(axis=-1)
        cs_f32 = (f_hf_f32 * f_gpu).sum(axis=-1)
        pass_pil = bool(float(cs_pil.min()) >= 0.995)
        pass_f32 = bool(float(cs_f32.min()) >= 0.995)
        deg_parity[tag] = dict(
            seed=pseed,
            hf_pil_uint8_min_cos=float(cs_pil.min()),
            hf_pil_uint8_mean_cos=float(cs_pil.mean()),
            hf_pil_uint8_pass_0995=pass_pil,
            hf_cont_fp32_min_cos=float(cs_f32.min()),
            hf_cont_fp32_mean_cos=float(cs_f32.mean()),
            hf_cont_fp32_pass_0995=pass_f32,
        )
        check(pass_pil and pass_f32, f"HARD ABORT: Degraded parity < 0.995 on {tag}: pil={cs_pil.min():.6f}, f32={cs_f32.min():.6f}")
        print(f"[R46-C1] Degraded {tag} parity (64 imgs): HF-PIL min={cs_pil.min():.6f} | HF-ContFP32 min={cs_f32.min():.6f} [PASS>=0.995]", flush=True)
    del strat_deg_x01

    # 5. Exact R28 Disjoint 24/24/24 Pose Splits & GPU Scoring Functions (exact float64!)
    gal_np = np.ascontiguousarray(r32_cls[:, 0::3, :], dtype=np.float64)
    gf_t = torch.from_numpy(gal_np).cuda()
    proto_t = F.normalize(gf_t.mean(dim=1), p=2, dim=-1)
    proto_np = proto_t.cpu().numpy()

    def to_gpu_split(offset):
        arr = np.ascontiguousarray(imgs_128[:, offset::3, :, :, :])
        return torch.from_numpy(arr).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0

    cal_x = to_gpu_split(1)
    eval_x = to_gpu_split(2)
    del imgs_128

    y_np = np.tile(np.repeat(np.arange(100), 24), N_REAL)
    y_t = torch.from_numpy(y_np).long().cuda()
    idx_n = torch.arange(y_t.shape[0], device="cuda:0")

    def feature_avg_scores(q_f64, spacing):
        r_sh, p_sh = SPACING_SHIFTS[spacing]
        views = [torch.roll(q_f64, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
        out = {}
        for m in range(1, 8):
            act = np.flatnonzero(M_ARR[m])
            f = views[act[0]]
            for j in act[1:]:
                f = f + views[j]
            f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            out[m] = f.reshape(N_REAL * 2400, 768) @ proto_t.T
        del views
        return out

    def build_dphase(q_f64):
        q_flat = q_f64.reshape(N_REAL * 2400, 768)
        g_flat = gf_t.reshape(2400, 768)
        return (1.0 - (q_flat @ g_flat.T)).reshape(N_REAL, 100, 24, 100, 24)

    def shared_pose_scores(d_phase, spacing, g_override=None):
        r_sh, p_sh = SPACING_SHIFTS[spacing]
        g_sh = p_sh if g_override is None else g_override
        views = [torch.roll(d_phase, shifts=(-r_sh[j], -p_sh[j], -g_sh[j]), dims=(0, 2, 4)) for j in range(3)]
        out = {}
        for m in range(1, 8):
            act = np.flatnonzero(M_ARR[m])
            dm = views[act[0]]
            for j in act[1:]:
                dm = dm + views[j]
            if len(act) > 1:
                dm = dm / float(len(act))
            out[m] = -dm.min(dim=4).values.reshape(N_REAL * 2400, 100)
        del views
        return out

    def indep_pose_scores(d_phase, spacing):
        d_min = d_phase.min(dim=4).values
        r_sh, p_sh = SPACING_SHIFTS[spacing]
        views = [torch.roll(d_min, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
        out = {}
        for m in range(1, 8):
            act = np.flatnonzero(M_ARR[m])
            dm = views[act[0]]
            for j in act[1:]:
                dm = dm + views[j]
            if len(act) > 1:
                dm = dm / float(len(act))
            out[m] = -dm.reshape(N_REAL * 2400, 100)
        del views, d_min
        return out

    def alt_pool_scores_from_single_cp(sc_cp, beta1):
        single_logp = []
        for m_s in (4, 2, 1):
            lg = sc_cp[m_s] * beta1
            single_logp.append(lg - torch.logsumexp(lg, dim=1, keepdim=True))
        sc_logpool, sc_late = {}, {}
        for m in range(1, 8):
            act = np.flatnonzero(M_ARR[m])
            k = len(act)
            if k == 1:
                sc_logpool[m] = single_logp[act[0]]
                sc_late[m] = single_logp[act[0]]
            else:
                lp_sum = single_logp[act[0]]
                for j in act[1:]:
                    lp_sum = lp_sum + single_logp[j]
                sc_logpool[m] = lp_sum / float(k)
                sc_late[m] = torch.logsumexp(torch.stack([single_logp[j] for j in act], dim=0), dim=0) - math.log(float(k))
        del single_logp
        return sc_logpool, sc_late

    def fit_beta_bounded_gpu(score_list, row_idx_t=None):
        if row_idx_t is not None:
            xs = [a[row_idx_t] - a[row_idx_t].max(dim=1, keepdim=True).values for a in score_list]
            y_base = y_t[row_idx_t]
        else:
            xs = [a - a.max(dim=1, keepdim=True).values for a in score_list]
            y_base = y_t
        x = torch.cat(xs, dim=0)
        ys = y_base.repeat(len(score_list))
        n = ys.shape[0]
        ii = torch.arange(n, device=x.device)
        target = float(x[ii, ys].sum().item())

        def grad(b):
            p = torch.exp(b * x)
            ex = (p * x).sum(dim=1) / p.sum(dim=1)
            return float((ex.sum().item() - target) / n)

        def nll(b):
            lg = b * x
            lp = lg[ii, ys] - torch.logsumexp(lg, dim=1)
            return float(-lp.mean().item())

        g_lo = grad(BETA_MIN)
        if g_lo >= 0.0:
            return (BETA_MIN, True, False, g_lo, nll(BETA_MIN), "BOUND_LOWER")
        g_hi = grad(BETA_MAX)
        if g_hi <= 0.0:
            return (BETA_MAX, False, True, g_hi, nll(BETA_MAX), "BOUND_UPPER")
        b = float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-13, rtol=1e-13))
        g_b = grad(b)
        nll_b = nll(b)
        check(abs(g_b) <= 1e-8, f"Beta stationarity residual > 1e-8: {g_b}")
        check(math.isfinite(b) and BETA_MIN <= b <= BETA_MAX, f"Invalid beta: {b}")
        return (b, False, False, g_b, nll_b, "INTERIOR_CONVERGED")

    def eval_scores_gpu(sc_dict, betas, return_frame_u=False):
        u_obj = np.zeros((100, 8), dtype=np.float64)
        acc_obj = np.zeros((100, 8), dtype=np.float64)
        acc_obj[:, 0] = 0.01
        u_frame = np.zeros((N_REAL, 100, 24, 8), dtype=np.float64) if return_frame_u else None
        for m in range(1, 8):
            k_sz = int(M_ARR[m].sum())
            b = betas[k_sz] if isinstance(betas, dict) else betas
            a = sc_dict[m]
            rm = a.max(dim=1, keepdim=True).values
            im = (a == rm)
            corr = torch.where(im[idx_n, y_t], 1.0 / im.sum(dim=1).double(), 0.0)
            acc_obj[:, m] = corr.reshape(N_REAL, 100, 24).mean(dim=(0, 2)).cpu().numpy()
            lg = a * b
            lp = lg[idx_n, y_t] - torch.logsumexp(lg, dim=1)
            fv = (LOG100 + lp.reshape(N_REAL, 100, 24)).cpu().numpy()
            if return_frame_u:
                u_frame[:, :, :, m] = fv
            u_obj[:, m] = fv.mean(axis=(0, 2))
        if return_frame_u:
            return u_obj, acc_obj, u_frame
        return u_obj, acc_obj

    # Real INT8 packet framing & reversible +1-block interleaver verification (exact R28 Gate C!)
    def serialize_int8_view_packets(q_u8):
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
        check(len(wire_bytes) == n_vec * pkt_bytes, "INT8 wire byte length mismatch")
        dec = np.empty((n_vec, 768), dtype=np.uint8)
        for i in range(n_vec):
            off = i * pkt_bytes
            magic, ver, cid, plen, seq_i, crc_hdr = struct.unpack(PKT_HEADER_FMT, wire_bytes[off:off + PKT_HEADER_BYTES])
            check(magic == PKT_MAGIC and ver == PKT_VERSION and cid == PKT_CODEC_INT8 and plen == 768 and seq_i == i, f"Bad header {i}")
            pay_slice = wire_bytes[off + PKT_HEADER_BYTES:off + pkt_bytes]
            check((zlib.crc32(pay_slice) & 0xFFFFFFFF) == crc_hdr, f"Bad CRC {i}")
            dec[i] = np.frombuffer(pay_slice, dtype=np.uint8)
        max_err = 0.0 if np.array_equal(dec, q_u8) else float(np.max(np.abs(dec.astype(np.int16) - q_u8.astype(np.int16))))
        check(max_err == 0.0, f"INT8 round-trip error: {max_err}")
        return dec, pkt_bytes, max_err

    def verify_reversible_1blk_interleaver_bytes(q_u8_4d, x8_lo_u, x8_span_u, beta_sub_fa, traces_slice, frame_u_ref):
        r_sh, p_sh = SPACING_SHIFTS["60"]
        pkt_bytes = PKT_HEADER_BYTES + 768
        flush_payload = bytes(768)
        flush_crc = zlib.crc32(flush_payload) & 0xFFFFFFFF
        cams = [np.roll(q_u8_4d, shift=(-r_sh[c], -p_sh[c]), axis=(0, 2)) for c in range(3)]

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
        lo_f64 = x8_lo_u.reshape(768).astype(np.float64)
        sp_f64 = x8_span_u.reshape(768).astype(np.float64)

        def _score_from_pkts(pkts_3, obj_idx):
            vecs, mv = [], 0
            for c, rp in enumerate(pkts_3):
                if rp is not None:
                    cid, u8v = _unpack_one(rp)
                    check(cid == PKT_CODEC_INT8, "Flush decoded as data")
                    xf64 = (u8v.astype(np.float64) / 255.0) * sp_f64 + lo_f64
                    xf64 /= max(float(np.linalg.norm(xf64)), 1e-12)
                    vecs.append(xf64)
                    mv |= (1 << (2 - c))
            if not vecs:
                return 0.0, 0
            f = np.sum(vecs, axis=0)
            f /= max(float(np.linalg.norm(f)), 1e-12)
            lg = (f @ proto_np.T) * beta_sub_fa[len(vecs)]
            m_lg = float(np.max(lg))
            lp = float(lg[obj_idx] - (m_lg + math.log(float(np.sum(np.exp(lg - m_lg))))))
            return LOG100 + lp, mv

        max_clean_err = 0.0
        max_erased_u_err = 0.0
        n_bursts_verified = 0
        for r in range(N_REAL):
            for o in range(10):
                unc_slots = [[_pack_one(cams[c][r, o, t], t * 3 + c) for c in range(3)] for t in range(TRACE_BURST_LEN)]
                int_slots = []
                for t in range(TRACE_BURST_LEN):
                    if t == 0:
                        int_slots.append([_pack_one(cams[0][r, o, 0], 0), _pack_one(cams[1][r, o, 0], 1), flush_pkt])
                    elif t < TRACE_BURST_LEN - 1:
                        int_slots.append([_pack_one(cams[0][r, o, t], t * 3 + 0), _pack_one(cams[1][r, o, t], t * 3 + 1), _pack_one(cams[2][r, o, t - 1], (t - 1) * 3 + 2)])
                    else:
                        int_slots.append([flush_pkt, flush_pkt, _pack_one(cams[2][r, o, t - 1], (t - 1) * 3 + 2)])
                check(sum(len(p) for sl in unc_slots for p in sl) == sum(len(p) for sl in int_slots for p in sl) == 72 * pkt_bytes, "Wire bits mismatch")
                check(_unpack_one(int_slots[0][2])[1].max() == 0 and _unpack_one(int_slots[23][0])[1].max() == 0 and _unpack_one(int_slots[23][1])[1].max() == 0, "Nonzero flush")
                for t in range(TRACE_BURST_LEN - 1):
                    for c, pk in ((0, int_slots[t][0]), (1, int_slots[t][1]), (2, int_slots[t + 1][2])):
                        _, dv = _unpack_one(pk)
                        if not np.array_equal(dv, cams[c][r, o, t]):
                            max_clean_err = max(max_clean_err, float(np.max(np.abs(dv.astype(np.int16) - cams[c][r, o, t].astype(np.int16)))))
                check(max_clean_err == 0.0, f"Clean-wire reversibility err: {max_clean_err}")
                for ep in (0, TRACE_EPISODES_PER_REGIME):
                    m_seq = traces_slice[r, o, ep]
                    rx_unc = [[unc_slots[t][c] if ((int(m_seq[t]) >> (2 - c)) & 1) else None for c in range(3)] for t in range(TRACE_BURST_LEN)]
                    rx_int = [[int_slots[t][c] if ((int(m_seq[t]) >> (2 - c)) & 1) else None for c in range(3)] for t in range(TRACE_BURST_LEN)]
                    for t in range(TRACE_BURST_LEN):
                        uu, mvu = _score_from_pkts(rx_unc[t], o)
                        check(mvu == int(m_seq[t]), "Unc mask mismatch")
                        max_erased_u_err = max(max_erased_u_err, abs(uu - float(frame_u_ref[r, o, t, mvu])))
                    for t in range(TRACE_BURST_LEN - 1):
                        ui, mvi = _score_from_pkts([rx_int[t][0], rx_int[t][1], rx_int[t + 1][2]], o)
                        expm = (int(m_seq[t]) & 6) | (int(m_seq[t + 1]) & 1)
                        check(mvi == expm, "Int mask mismatch")
                        max_erased_u_err = max(max_erased_u_err, abs(ui - float(frame_u_ref[r, o, t, expm])))
                    n_bursts_verified += 1
        check(max_erased_u_err <= 1e-12, f"Byte erased decode mismatch: {max_erased_u_err}")
        return dict(
            bursts_byte_verified=n_bursts_verified,
            wire_bytes_per_24slot_burst=72 * pkt_bytes,
            wire_bits_per_24slot_burst=72 * pkt_bytes * 8,
            max_clean_reversibility_abs_diff=max_clean_err,
            max_erased_decode_abs_diff=max_erased_u_err,
        )

    # Pre-generate deterministic paired channel traces for L2 Gate C (576,000 paired slots)
    rng_tr = np.random.default_rng(TRACE_SEED)
    traces_l2 = np.empty((len(SEEDS), N_REAL, 100, 2 * TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), dtype=np.uint8)
    for e_idx in (0, 1):
        sl = slice(e_idx * TRACE_EPISODES_PER_REGIME, (e_idx + 1) * TRACE_EPISODES_PER_REGIME)
        traces_l2[:, :, :, sl, :] = rng_tr.choice(
            8, size=(len(SEEDS), N_REAL, 100, TRACE_EPISODES_PER_REGIME, TRACE_BURST_LEN), p=P[e_idx]
        ).astype(np.uint8)

    # 6. Execute FULL remediated factorial across L2, L3, M1 x 5 seeds x 3 spacings x 6 receivers!
    per_obj_u = {}
    per_obj_acc = {}
    int8_u = {}
    int8_acc = {}
    for rx in ("feature_avg", "common_pose"):
        for cm in ("fixed_beta1", "subset_beta"):
            for sp in ("cal", "eval"):
                int8_u[("L2", rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)
                int8_acc[("L2", rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)
    int8_l2_fa_frame_u = np.zeros((len(SEEDS), N_REAL, 100, 24, 8), dtype=np.float64)
    int8_l2_byte_verify = None
    int8_l2_meta_checks = []

    # True object-disjoint 50/50 partitions on L2 60 deg (refitting betas EXCLUSIVELY on 50 cal objects!)
    PARTITIONS_50 = [
        ("first50_to_last50", np.arange(0, 50), np.arange(50, 100)),
        ("last50_to_first50", np.arange(50, 100), np.arange(0, 50)),
        ("even50_to_odd50", np.arange(0, 100, 2), np.arange(1, 100, 2)),
        ("odd50_to_even50", np.arange(1, 100, 2), np.arange(0, 100, 2)),
    ]
    row_idx_50_t = {
        pname: torch.from_numpy(np.flatnonzero(np.isin(y_np, cal_idx))).long().cuda()
        for pname, cal_idx, _ in PARTITIONS_50
    }
    split50_u = {
        (pname, rx, sp): np.zeros((len(SEEDS), 50, 8), dtype=np.float64)
        for pname, _, _ in PARTITIONS_50
        for rx in ("feature_avg", "common_pose")
        for sp in ("cal50", "val50")
    }

    betas_rec = []
    s2_level_records = {}
    invariant_stats = dict(
        max_fixed_subset_singleton_u_diff=0.0,
        max_fixed_subset_acc_diff=0.0,
        max_interior_beta_grad=0.0,
        max_0D_fa_pred_diff=0,
        max_0D_fa_score_diff=0.0,
        max_0D_kappa3_err=0.0,
        min_60_wp_vs_cp_max_diff=float("inf"),
        singleton_comparisons_checked=0,
        raw_l2_score_files={},
    )

    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        slot = cfg["seed_slot"]
        t_lv0 = time.monotonic()
        for spc in SPACINGS:
            rx_list = ALL_RX if spc == "60" else BASE_RX
            for rx in rx_list:
                for cm in ("fixed_beta1", "subset_beta"):
                    for sp in ("cal", "eval"):
                        per_obj_u[(lvl, spc, rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)
                        per_obj_acc[(lvl, spc, rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)

        for si, seed in enumerate(SEEDS):
            gen_cal = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 1)
            gen_eval = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 2)

            cal_list, eval_list = [], []
            for _r in range(N_REAL):
                dc = degrade_gpu(cal_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_cal)
                cal_list.append(extract_gpu_fp32(dc).reshape(100, 24, 768))
                del dc
                de = degrade_gpu(eval_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_eval)
                eval_list.append(extract_gpu_fp32(de).reshape(100, 24, 768))
                del de

            qc_np = np.stack(cal_list, axis=0)   # (3, 100, 24, 768) float32
            qe_np = np.stack(eval_list, axis=0)  # (3, 100, 24, 768) float32
            del cal_list, eval_list

            qc_t = torch.from_numpy(qc_np.astype(np.float64)).cuda()
            qe_t = torch.from_numpy(qe_np.astype(np.float64)).cuda()
            dp_c = build_dphase(qc_t)
            dp_e = build_dphase(qe_t)

            # Check in-process VRAM ceiling on every (level, seed)
            alloc_gib = float(torch.cuda.max_memory_allocated()) / (1024 ** 3)
            resv_gib = float(torch.cuda.max_memory_reserved()) / (1024 ** 3)
            check(alloc_gib <= HARD_VRAM_GIB and resv_gib <= HARD_VRAM_GIB, f"VRAM > 16 GiB: alloc={alloc_gib:.3f}, resv={resv_gib:.3f}")

            for spc in SPACINGS:
                sc_cal = {}
                sc_eval = {}
                sc_cal["feature_avg"] = feature_avg_scores(qc_t, spc)
                sc_eval["feature_avg"] = feature_avg_scores(qe_t, spc)
                sc_cal["common_pose"] = shared_pose_scores(dp_c, spc, None)
                sc_eval["common_pose"] = shared_pose_scores(dp_e, spc, None)
                if spc == "60":
                    sc_cal["wrong_pose"] = shared_pose_scores(dp_c, spc, WRONG_POSE_G_SHIFT_60)
                    sc_eval["wrong_pose"] = shared_pose_scores(dp_e, spc, WRONG_POSE_G_SHIFT_60)
                    wp_diff = float((sc_eval["wrong_pose"][7] - sc_eval["common_pose"][7]).abs().max().item())
                    check(wp_diff > 1e-3, f"wrong_pose not genuinely misaligned at 60 deg: {wp_diff}")
                    invariant_stats["min_60_wp_vs_cp_max_diff"] = min(invariant_stats["min_60_wp_vs_cp_max_diff"], wp_diff)
                else:
                    sc_cal["wrong_pose"] = sc_cal["common_pose"]
                    sc_eval["wrong_pose"] = sc_eval["common_pose"]
                sc_cal["indep_pose"] = indep_pose_scores(dp_c, spc)
                sc_eval["indep_pose"] = indep_pose_scores(dp_e, spc)

                # Save L2 60 deg raw calibration scores to private cache for independent beta-refit audit
                # AND fit truly object-disjoint 50/50 betas strictly on 50 cal objects!
                if lvl == "L2" and spc == "60":
                    raw_path = RAW_SCORES_DIR / f"l2_60_cal_scores_seed{seed}.npz"
                    save_d = {}
                    for rx_s in BASE_RX:
                        for mk in range(1, 8):
                            if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                continue  # identical to common_pose singletons
                            save_d[f"{rx_s}_m{mk}"] = sc_cal[rx_s][mk].cpu().numpy()
                    np.savez(str(raw_path), **save_d)
                    invariant_stats["raw_l2_score_files"][raw_path.name] = sha256_file(raw_path)
                    del save_d

                    for pname, cal_idx, val_idx in PARTITIONS_50:
                        ridx_t = row_idx_50_t[pname]
                        for rx50 in ("feature_avg", "common_pose"):
                            b1_50 = fit_beta_bounded_gpu([sc_cal[rx50][m] for m in (1, 2, 4)], row_idx_t=ridx_t)[0]
                            b2_50 = fit_beta_bounded_gpu([sc_cal[rx50][m] for m in (3, 5, 6)], row_idx_t=ridx_t)[0]
                            b3_50 = fit_beta_bounded_gpu([sc_cal[rx50][7]], row_idx_t=ridx_t)[0]
                            bm50 = {1: b1_50, 2: b2_50, 3: b3_50}
                            uc50, _ = eval_scores_gpu(sc_cal[rx50], bm50)
                            ue50, _ = eval_scores_gpu(sc_eval[rx50], bm50)
                            split50_u[(pname, rx50, "cal50")][si] = uc50[cal_idx]
                            split50_u[(pname, rx50, "val50")][si] = ue50[val_idx]

                # Base 4 receivers: P0-FIXED betas_fixed = {1: b1, 2: b1, 3: b1}!!
                b1_g24_val = None
                for rx in BASE_RX:
                    b1_info = fit_beta_bounded_gpu([sc_cal[rx][m] for m in (1, 2, 4)])
                    b2_info = fit_beta_bounded_gpu([sc_cal[rx][m] for m in (3, 5, 6)])
                    b3_info = fit_beta_bounded_gpu([sc_cal[rx][7]])
                    if rx == "common_pose":
                        b1_g24_val = b1_info[0]
                    elif rx in ("wrong_pose", "indep_pose"):
                        check(abs(b1_info[0] - b1_g24_val) <= 1e-11, f"Gallery24 singleton beta mismatch on {rx}")

                    b1 = b1_info[0]
                    betas_fixed = {1: b1, 2: b1, 3: b1}
                    betas_subset = {1: b1, 2: b2_info[0], 3: b3_info[0]}

                    for bi in (b1_info, b2_info, b3_info):
                        if bi[5] == "INTERIOR_CONVERGED":
                            invariant_stats["max_interior_beta_grad"] = max(invariant_stats["max_interior_beta_grad"], abs(bi[3]))

                    betas_rec.append(dict(
                        scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx,
                        cal_mode="fixed_beta1", subset_size=1, beta=b1, underlying_beta1=b1,
                        hit_lower_bound=b1_info[1], hit_upper_bound=b1_info[2],
                        grad_at_beta=b1_info[3], cal_nll=b1_info[4], status=b1_info[5],
                    ))
                    for sz, bi in ((1, b1_info), (2, b2_info), (3, b3_info)):
                        betas_rec.append(dict(
                            scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx,
                            cal_mode="subset_beta", subset_size=sz, beta=bi[0], underlying_beta1=b1,
                            hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                            grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                        ))

                    uc_f, ac_f = eval_scores_gpu(sc_cal[rx], betas_fixed)
                    ue_f, ae_f = eval_scores_gpu(sc_eval[rx], betas_fixed)
                    uc_s, ac_s = eval_scores_gpu(sc_cal[rx], betas_subset)
                    ue_s, ae_s = eval_scores_gpu(sc_eval[rx], betas_subset)

                    # HARD P0 INVARIANT CHECKS: singleton utilities MUST match to <= 1e-12; ALL accs MUST match == 0.0!
                    d_uc = float(np.max(np.abs(uc_f[:, [1, 2, 4]] - uc_s[:, [1, 2, 4]])))
                    d_ue = float(np.max(np.abs(ue_f[:, [1, 2, 4]] - ue_s[:, [1, 2, 4]])))
                    d_ac = float(np.max(np.abs(ac_f - ac_s)))
                    d_ae = float(np.max(np.abs(ae_f - ae_s)))
                    check(d_uc <= 1e-12 and d_ue <= 1e-12, f"P0 SINGLETON INVARIANT BREACH {lvl}/{seed}/{spc}/{rx}: cal={d_uc}, eval={d_ue}")
                    check(d_ac == 0.0 and d_ae == 0.0, f"ACC INVARIANT BREACH {lvl}/{seed}/{spc}/{rx}: cal={d_ac}, eval={d_ae}")
                    invariant_stats["max_fixed_subset_singleton_u_diff"] = max(invariant_stats["max_fixed_subset_singleton_u_diff"], d_uc, d_ue)
                    invariant_stats["max_fixed_subset_acc_diff"] = max(invariant_stats["max_fixed_subset_acc_diff"], d_ac, d_ae)
                    invariant_stats["singleton_comparisons_checked"] += 600

                    # 0_D fixed-beta feature_avg exact idempotence check!
                    if spc == "0_D" and rx == "feature_avg":
                        ref_p = (sc_eval[rx][4] * b1).argmax(dim=1)
                        for mk in range(1, 8):
                            pm = (sc_eval[rx][mk] * b1).argmax(dim=1)
                            invariant_stats["max_0D_fa_pred_diff"] = max(invariant_stats["max_0D_fa_pred_diff"], int((pm != ref_p).sum().item()))
                            invariant_stats["max_0D_fa_score_diff"] = max(invariant_stats["max_0D_fa_score_diff"], float((sc_eval[rx][mk] - sc_eval[rx][4]).abs().max().item()))
                        check(invariant_stats["max_0D_fa_pred_diff"] == 0, "0_D prediction diff != 0")
                        check(invariant_stats["max_0D_fa_score_diff"] <= 1e-13, "0_D score diff > 1e-13")

                    if spc == "0_D":
                        m_f = ue_f.mean(axis=0)
                        k3_0d = float((m_f / m_f[[1, 2, 4]].mean()) @ SIGNS)
                        invariant_stats["max_0D_kappa3_err"] = max(invariant_stats["max_0D_kappa3_err"], abs(k3_0d - 1.0))
                        check(abs(k3_0d - 1.0) <= 1e-10, f"0_D kappa3 != 1.0 on {lvl}/{seed}/{rx}: {k3_0d}")

                    per_obj_u[(lvl, spc, rx, "fixed_beta1", "cal")][si] = uc_f
                    per_obj_acc[(lvl, spc, rx, "fixed_beta1", "cal")][si] = ac_f
                    per_obj_u[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ue_f
                    per_obj_acc[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ae_f
                    per_obj_u[(lvl, spc, rx, "subset_beta", "cal")][si] = uc_s
                    per_obj_acc[(lvl, spc, rx, "subset_beta", "cal")][si] = ac_s
                    per_obj_u[(lvl, spc, rx, "subset_beta", "eval")][si] = ue_s
                    per_obj_acc[(lvl, spc, rx, "subset_beta", "eval")][si] = ae_s

                # Alt-pool receivers (log_opinion_pool, late_probability) at 60 deg (exact R28 definitions!)
                if spc == "60":
                    sc_c_lp, sc_c_la = alt_pool_scores_from_single_cp(sc_cal["common_pose"], b1_g24_val)
                    sc_e_lp, sc_e_la = alt_pool_scores_from_single_cp(sc_eval["common_pose"], b1_g24_val)
                    for rx_alt, scc_a, sce_a in (("log_opinion_pool", sc_c_lp, sc_e_lp), ("late_probability", sc_c_la, sc_e_la)):
                        g1_i = fit_beta_bounded_gpu([scc_a[m] for m in (1, 2, 4)])
                        g2_i = fit_beta_bounded_gpu([scc_a[m] for m in (3, 5, 6)])
                        g3_i = fit_beta_bounded_gpu([scc_a[7]])
                        bf_a = {1: 1.0, 2: 1.0, 3: 1.0}
                        bs_a = {1: g1_i[0], 2: g2_i[0], 3: g3_i[0]}
                        a1 = scc_a[4]
                        p1 = torch.softmax(a1, dim=1)
                        g_at_1 = float(((p1 * a1).sum(dim=1) - a1[idx_n, y_t]).mean().item())
                        nll_at_1 = float(-(a1[idx_n, y_t] - torch.logsumexp(a1, dim=1)).mean().item())
                        betas_rec.append(dict(
                            scope="factorial", level=lvl, seed=seed, spacing="60", receiver=rx_alt,
                            cal_mode="fixed_beta1", subset_size=1, beta=1.0, underlying_beta1=b1_g24_val,
                            hit_lower_bound=False, hit_upper_bound=False,
                            grad_at_beta=g_at_1, cal_nll=nll_at_1, status="FIXED_OUTER_GAMMA_1",
                        ))
                        for sz, bi in ((1, g1_i), (2, g2_i), (3, g3_i)):
                            betas_rec.append(dict(
                                scope="factorial", level=lvl, seed=seed, spacing="60", receiver=rx_alt,
                                cal_mode="subset_beta", subset_size=sz, beta=bi[0], underlying_beta1=b1_g24_val,
                                hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                                grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                            ))
                        for cm_a, bmap_a in (("fixed_beta1", bf_a), ("subset_beta", bs_a)):
                            uca, aca = eval_scores_gpu(scc_a, bmap_a)
                            uea, aea = eval_scores_gpu(sce_a, bmap_a)
                            per_obj_u[(lvl, "60", rx_alt, cm_a, "cal")][si] = uca
                            per_obj_acc[(lvl, "60", rx_alt, cm_a, "cal")][si] = aca
                            per_obj_u[(lvl, "60", rx_alt, cm_a, "eval")][si] = uea
                            per_obj_acc[(lvl, "60", rx_alt, cm_a, "eval")][si] = aea
                    del sc_c_lp, sc_c_la, sc_e_lp, sc_e_la
                del sc_cal, sc_eval

            del dp_c, dp_e, qc_t, qe_t

            # L2 Real Serialized INT8 Codec & Byte-Level Reversible +1-Block Interleaver (exact R28 Gate C!)
            if lvl == "L2":
                n_vec = N_REAL * 2400
                cal_f32 = np.ascontiguousarray(qc_np.reshape(n_vec, 768), dtype=np.float32)
                ev_f32 = np.ascontiguousarray(qe_np.reshape(n_vec, 768), dtype=np.float32)
                cal_f32_t = torch.from_numpy(cal_f32).cuda()
                ev_f32_t = torch.from_numpy(ev_f32).cuda()
                cal_f64_t = cal_f32_t.double()
                x8_lo = torch.quantile(cal_f64_t, 0.001, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
                x8_hi = torch.quantile(cal_f64_t, 0.999, dim=0, keepdim=True).float().cpu().numpy().astype(np.float32)
                del cal_f64_t
                raw_meta = x8_lo.tobytes() + x8_hi.tobytes()
                check(len(raw_meta) == 6144, "INT8 meta != 6144 bytes")
                x8_lo_u = np.frombuffer(raw_meta[:3072], dtype=np.float32).reshape(1, 768).copy()
                x8_hi_u = np.frombuffer(raw_meta[3072:], dtype=np.float32).reshape(1, 768).copy()
                check(np.array_equal(x8_lo_u, x8_lo) and np.array_equal(x8_hi_u, x8_hi), "INT8 meta roundtrip fail")
                x8_span_u = np.maximum(x8_hi_u - x8_lo_u, np.float32(1e-8))
                x8_lo_t = torch.from_numpy(x8_lo_u).cuda()
                x8_span_t = torch.from_numpy(x8_span_u).cuda()

                i8_gpu = {}
                ev_q_u8_4d = None
                for spn, arr_t in (("cal", cal_f32_t), ("eval", ev_f32_t)):
                    q_t = torch.round((arr_t - x8_lo_t) / x8_span_t * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
                    q_np = np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.uint8)
                    q_dec, pkt_b, pay_err = serialize_int8_view_packets(q_np)
                    check(pkt_b == 784 and pay_err == 0.0, "INT8 framed packet fail")
                    if spn == "eval":
                        ev_q_u8_4d = q_dec.reshape(N_REAL, 100, 24, 768)
                    xr_t = (torch.from_numpy(q_dec).cuda().double() / 255.0) * x8_span_t.double() + x8_lo_t.double()
                    xr_t = xr_t / xr_t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    i8_gpu[spn] = xr_t.reshape(N_REAL, 100, 24, 768)
                int8_l2_meta_checks.append(dict(seed=seed, meta_bytes=6144, pkt_bytes=784, max_payload_err=0.0))

                qc_i8, qe_i8 = i8_gpu["cal"], i8_gpu["eval"]
                dc_i8, de_i8 = build_dphase(qc_i8), build_dphase(qe_i8)
                for rx_i in ("feature_avg", "common_pose"):
                    scc_i = feature_avg_scores(qc_i8, "60") if rx_i == "feature_avg" else shared_pose_scores(dc_i8, "60")
                    sce_i = feature_avg_scores(qe_i8, "60") if rx_i == "feature_avg" else shared_pose_scores(de_i8, "60")
                    b1i = fit_beta_bounded_gpu([scc_i[m] for m in (1, 2, 4)])
                    b2i = fit_beta_bounded_gpu([scc_i[m] for m in (3, 5, 6)])
                    b3i = fit_beta_bounded_gpu([scc_i[7]])
                    for sz, bi in ((1, b1i), (2, b2i), (3, b3i)):
                        betas_rec.append(dict(
                            scope="codec_int8", level="L2", seed=seed, spacing="60", receiver=rx_i,
                            cal_mode="subset_beta", subset_size=sz, beta=bi[0], underlying_beta1=b1i[0],
                            hit_lower_bound=bi[1], hit_upper_bound=bi[2],
                            grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5],
                        ))
                    for cm_i, bmap_i in (("fixed_beta1", {1: b1i[0], 2: b1i[0], 3: b1i[0]}), ("subset_beta", {1: b1i[0], 2: b2i[0], 3: b3i[0]})):
                        uci, aci = eval_scores_gpu(scc_i, bmap_i)
                        if rx_i == "feature_avg" and cm_i == "subset_beta":
                            uei, aei, fui = eval_scores_gpu(sce_i, bmap_i, return_frame_u=True)
                            int8_l2_fa_frame_u[si] = fui
                            if si == 0:
                                int8_l2_byte_verify = verify_reversible_1blk_interleaver_bytes(
                                    ev_q_u8_4d, x8_lo_u, x8_span_u, bmap_i, traces_l2[0], fui
                                )
                        else:
                            uei, aei = eval_scores_gpu(sce_i, bmap_i)
                        int8_u[("L2", rx_i, cm_i, "cal")][si] = uci
                        int8_acc[("L2", rx_i, cm_i, "cal")][si] = aci
                        int8_u[("L2", rx_i, cm_i, "eval")][si] = uei
                        int8_acc[("L2", rx_i, cm_i, "eval")][si] = aei
                    del scc_i, sce_i
                del qc_i8, qe_i8, dc_i8, de_i8, i8_gpu, cal_f32_t, ev_f32_t, ev_q_u8_4d

            del qc_np, qe_np
            print(f"[R46-C1] {lvl} seed={seed} done at {time.monotonic()-T0:.1f}s | alloc={alloc_gib:.3f} resv={resv_gib:.3f} GiB", flush=True)

        # R28 Amendment S2 single-view Acc1 (exact counts + fractional ties)
        seed_acc1 = [float(per_obj_acc[(lvl, "60", "feature_avg", "subset_beta", "eval")][si, :, [1, 2, 4]].mean()) for si in range(len(SEEDS))]
        a_mean = float(np.mean(seed_acc1))
        s2_level_records[lvl] = dict(
            seed_acc1=seed_acc1,
            acc1_5seed_mean=a_mean,
            equiv_correct_out_of_36000=round(a_mean * 36000.0, 6),
            abs_diff_from_a_ref=abs(a_mean - A_REF),
            eligible=(A_ELIG_LO <= a_mean <= A_ELIG_HI),
        )
        print(f"[R46-C1] LEVEL {lvl} DONE ({time.monotonic()-t_lv0:.1f}s) | R28-S2 Acc1={a_mean:.6f} ({a_mean*36000:.1f}/36000, elig={s2_level_records[lvl]['eligible']})", flush=True)

    # Precompute L2 paired 576,000-slot interleaver per-object arrays & archive full trace bundle privately
    s_idx = np.arange(len(SEEDS))[:, None, None, None, None]
    r_idx = np.arange(N_REAL)[None, :, None, None, None]
    o_idx = np.arange(100)[None, None, :, None, None]
    t_all = np.arange(TRACE_BURST_LEN)[None, None, None, None, :]
    t_int = np.arange(TRACE_BURST_LEN - 1)[None, None, None, None, :]
    l2_int8_u_unc_obj = int8_l2_fa_frame_u[s_idx, r_idx, o_idx, t_all, traces_l2].mean(axis=(0, 1, 3, 4))
    m_int_l2 = (traces_l2[:, :, :, :, :-1] & 6) | (traces_l2[:, :, :, :, 1:] & 1)
    l2_int8_u_int_obj = int8_l2_fa_frame_u[s_idx, r_idx, o_idx, t_int, m_int_l2].sum(axis=4).mean(axis=(0, 1, 3)) / float(TRACE_BURST_LEN)
    trace_bundle_path = RAW_SCORES_DIR / "l2_int8_interleaver_traces.npz"
    np.savez_compressed(str(trace_bundle_path), frame_u=int8_l2_fa_frame_u, traces=traces_l2)
    invariant_stats["raw_l2_score_files"][trace_bundle_path.name] = sha256_file(trace_bundle_path)

    # Save TWO lossless IEEE-754 float64 NPZs (< 2 MB each for Plan-A GitHub transparency!)
    npz_60 = {}
    for (lvl, spc, rx, cm, sp), arr in per_obj_u.items():
        if spc == "60":
            npz_60[f"u__{lvl}__{rx}__{cm}__{sp}"] = arr
            npz_60[f"a__{lvl}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, spc, rx, cm, sp)]
    for (lvl, rx, cm, sp), arr in int8_u.items():
        npz_60[f"int8_u__{lvl}__{rx}__{cm}__{sp}"] = arr
        npz_60[f"int8_a__{lvl}__{rx}__{cm}__{sp}"] = int8_acc[(lvl, rx, cm, sp)]
    for (pname, rx, sp), arr in split50_u.items():
        npz_60[f"s50_u__{pname}__{rx}__{sp}"] = arr
    npz_60["int8_l2_interleaver_u_unc_obj"] = l2_int8_u_unc_obj
    npz_60["int8_l2_interleaver_u_int_obj"] = l2_int8_u_int_obj
    npz_60_path = OUT_DIR / "aloi_calib_r46_spacing60_per_object.npz"
    np.savez_compressed(str(npz_60_path), **npz_60)

    npz_ctrl = {}
    for (lvl, spc, rx, cm, sp), arr in per_obj_u.items():
        if spc in ("0_D", "0_I"):
            npz_ctrl[f"u__{lvl}__{spc}__{rx}__{cm}__{sp}"] = arr
            npz_ctrl[f"a__{lvl}__{spc}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, spc, rx, cm, sp)]
    npz_ctrl_path = OUT_DIR / "aloi_calib_r46_controls_0D_0I_per_object.npz"
    np.savez_compressed(str(npz_ctrl_path), **npz_ctrl)

    # 7. Exact H=16 Enumeration (Full, D, Six, Conditional Shuffle Q) + 20,000-Draw PCG64(20261229) Bootstrap
    fact = np.array([math.factorial(i) for i in range(17)], dtype=np.float64)
    sz8 = math.comb(23, 7)
    check(sz8 == 245157, "Unexpected H=16 count vectors")
    bars8 = np.fromiter(itertools.combinations(range(23), 7), dtype=(np.int32, 7), count=sz8)
    n8 = np.diff(bars8, axis=1, prepend=np.int32(-1), append=np.int32(23)) - 1
    prob8 = (fact[16] / fact[n8].prod(axis=1))[:, None] * np.prod(P.T[None, :, :] ** n8[:, :, None], axis=1)
    check(np.all(np.abs(prob8.sum(axis=0) - 1.0) <= 1e-11), "Prob mass err")

    packed6 = n8 @ (STATS8 @ (17 ** np.arange(6, dtype=np.int64)))
    _, idx6 = np.unique(packed6, return_inverse=True)
    p_six16 = np.column_stack([np.bincount(idx6, weights=prob8[:, e]) for e in (0, 1)])

    mix_full = prob8.sum(axis=1)
    mix_low = p_six16.sum(axis=1)[idx6]
    shuffled8 = p_six16[idx6] * (mix_full / mix_low)[:, None]
    check(np.all(np.abs(shuffled8.sum(axis=0) - 1.0) <= 1e-11), "Shuffle mass err")

    n0 = n8[:, 0]
    n1 = n8[:, [1, 2, 4]].sum(axis=1)
    n2 = n8[:, [3, 5, 6]].sum(axis=1)
    n3 = n8[:, 7]
    lr_key = (n3 - n0 + 16) * 33 + (n1 - n2 + 16)
    _, f_inv = np.unique(lr_key, return_inverse=True)
    p_full16 = np.column_stack([np.bincount(f_inv, weights=prob8[:, e]) for e in (0, 1)])
    p_shuf16 = np.column_stack([np.bincount(f_inv, weights=shuffled8[:, e]) for e in (0, 1)])

    p_d16 = np.zeros((33, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_d16[:, e], (n1 - n2) + 16, prob8[:, e])
    check(np.all(np.abs(p_d16.sum(axis=0) - 1.0) <= 1e-11), "D mass err")

    # Fast exact Six rates via sorted posterior (exact R28 algorithm)
    q6 = p_six16[:, 1] / p_six16.sum(axis=1)
    ord6 = np.argsort(q6, kind="mergesort")
    q6_s, low_s = q6[ord6], p_six16[ord6]
    um = np.empty(len(q6_s), dtype=bool)
    um[0] = True
    um[1:] = q6_s[1:] != q6_s[:-1]
    u_st = np.flatnonzero(um)
    q6_u = q6_s[u_st]
    low_u = np.column_stack([np.add.reduceat(low_s[:, 0], u_st), np.add.reduceat(low_s[:, 1], u_st)])
    low_pref = np.vstack([np.zeros((1, 2)), np.cumsum(low_u, axis=0)])

    def exact_full_shuf_d_six_rates(dc):
        dl, dh = float(dc[0]), float(dc[1])
        ch_f = (p_full16 @ dc >= 0.0).astype(np.float64)
        r_f = np.clip(ch_f @ p_full16, 0.0, 1.0)
        r_q = np.clip(ch_f @ p_shuf16, 0.0, 1.0)
        ch_d = (p_d16 @ dc >= 0.0).astype(np.float64)
        r_d = np.clip(ch_d @ p_d16, 0.0, 1.0)
        tot = low_pref[-1]
        if dl >= 0.0 and dh >= 0.0:
            r_s = tot.copy()
        elif dl < 0.0 and dh < 0.0:
            r_s = np.zeros(2, dtype=np.float64)
        elif dh > dl:
            t = -dl / (dh - dl)
            idx = int(np.searchsorted(q6_u, t, side="left"))
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) >= 0.0:
                idx -= 1
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) < 0.0:
                idx += 1
            r_s = tot - low_pref[idx]
        else:
            t = dl / (dl - dh)
            idx = int(np.searchsorted(q6_u, t, side="right"))
            while idx < len(q6_u) and (low_u[idx, 0] * dl + low_u[idx, 1] * dh) >= 0.0:
                idx += 1
            while idx > 0 and (low_u[idx - 1, 0] * dl + low_u[idx - 1, 1] * dh) < 0.0:
                idx -= 1
            r_s = low_pref[idx]
        return r_f, np.clip(r_s, 0.0, 1.0), r_q, r_d

    def ci95_lin(arr):
        return [float(x) for x in np.quantile(arr, [0.025, 0.975], method="linear")]

    def action_diffs(u8, w, plabel):
        aab = np.zeros_like(u8)
        for m in range(8):
            b0, b1, b2 = MASKS[m]
            if plabel == "110":
                mp_m, mb_m = (b0 << 2) | (b1 << 1), b2
            elif plabel == "101":
                mp_m, mb_m = (b0 << 2) | b2, (b1 << 1)
            else:
                mp_m, mb_m = (b1 << 1) | b2, (b0 << 2)
            aab[..., m] = u8[..., mp_m] + w * u8[..., mb_m]
        return u8 - aab, aab

    def build_boot_matrix(n_obj, seed_val, n_draws):
        rng = np.random.default_rng(seed_val)
        bidx = rng.integers(0, n_obj, size=(n_draws, n_obj))
        bw = np.zeros((n_draws, n_obj), dtype=np.float64)
        inv_n = 1.0 / float(n_obj)
        for bi in range(n_draws):
            np.add.at(bw[bi], bidx[bi], inv_n)
        return bw

    BOOT = build_boot_matrix(100, BOOT_SEED, BOOT_DRAWS)

    def eval_norm_policy_boot(ev_u_obj, rates_2, w_val, plabel="110", norm_u_obj=None):
        _, aab_e = action_diffs(ev_u_obj, w_val, plabel)
        # U_obj(o) = 0.5 * sum_e [ r_e * (P[e] @ u(o)) + (1 - r_e) * (P[e] @ aab(o)) ]
        u_pol_obj = np.zeros(ev_u_obj.shape[0], dtype=np.float64)
        for e in (0, 1):
            r_e = float(rates_2[e])
            u_pol_obj += 0.5 * (r_e * (ev_u_obj @ P[e]) + (1.0 - r_e) * (aab_e @ P[e]))
        ref_obj = ev_u_obj if norm_u_obj is None else norm_u_obj
        u1_obj = ref_obj[:, [1, 2, 4]].mean(axis=1)
        pt = float(u_pol_obj.mean() / u1_obj.mean())
        b_u1 = BOOT @ u1_obj
        n_nonpos = int(np.sum(b_u1 <= 1e-12))
        if n_nonpos > 0:
            return pt, None, n_nonpos
        b_vals = (BOOT @ u_pol_obj) / b_u1
        return pt, b_vals, 0

    def safe_ci95(a_b, b_b=None):
        if a_b is None or (b_b is not None and b_b is None):
            return [None, None]
        arr = a_b if b_b is None else (a_b - b_b)
        return ci95_lin(arr)

    # 8. Compute ALL Gate A, Gate B, Gate C, Two-Axis (270 rows), and Truly Object-Disjoint 50/50 Sensitivity!
    def compute_all_tables(u_store, i8_store, s50_store, u_unc_obj, u_int_obj):
        p_indep = np.full(8, 0.125, dtype=np.float64)
        p_avg = 0.5 * (P[0] + P[1])
        twoaxis_rows = []
        decomp_rows = []
        gates = {"gate_a": {}, "gate_b": {}, "gate_c": {}}

        for lvl in LEVELS:
            # --- R28 GATE B (exact corrected fixed_beta1 = {1:b1,2:b1,3:b1} + 0_D/0_I controls + 20,000-draw CIs!) ---
            def _k3_pb(u_obj):
                m = u_obj.mean(axis=0)
                k_pt = float((m / m[[1, 2, 4]].mean()) @ SIGNS)
                b = BOOT @ u_obj
                d = b[:, [1, 2, 4]].mean(axis=1)
                n_np = int(np.sum(d <= 1e-12))
                if n_np > 0:
                    return k_pt, None, n_np
                return k_pt, (b / d[:, None]) @ SIGNS, 0

            kI0, kI0_b, np_I0 = _k3_pb(u_store[(lvl, "60", "indep_pose", "fixed_beta1", "eval")].mean(axis=0))
            kW0, kW0_b, np_W0 = _k3_pb(u_store[(lvl, "60", "wrong_pose", "fixed_beta1", "eval")].mean(axis=0))
            kC0, kC0_b, np_C0 = _k3_pb(u_store[(lvl, "60", "common_pose", "fixed_beta1", "eval")].mean(axis=0))
            kC1, kC1_b, np_C1 = _k3_pb(u_store[(lvl, "60", "common_pose", "subset_beta", "eval")].mean(axis=0))
            kW1, kW1_b, np_W1 = _k3_pb(u_store[(lvl, "60", "wrong_pose", "subset_beta", "eval")].mean(axis=0))
            kI1, kI1_b, np_I1 = _k3_pb(u_store[(lvl, "60", "indep_pose", "subset_beta", "eval")].mean(axis=0))
            kFA1, kFA1_b, np_FA1 = _k3_pb(u_store[(lvl, "60", "feature_avg", "subset_beta", "eval")].mean(axis=0))

            kI0_0D, kI0_0D_b, np_0Da = _k3_pb(u_store[(lvl, "0_D", "indep_pose", "fixed_beta1", "eval")].mean(axis=0))
            kC1_0D, kC1_0D_b, np_0Db = _k3_pb(u_store[(lvl, "0_D", "common_pose", "subset_beta", "eval")].mean(axis=0))
            kI0_0I, kI0_0I_b, np_0Ia = _k3_pb(u_store[(lvl, "0_I", "indep_pose", "fixed_beta1", "eval")].mean(axis=0))
            kC1_0I, kC1_0I_b, np_0Ib = _k3_pb(u_store[(lvl, "0_I", "common_pose", "subset_beta", "eval")].mean(axis=0))
            max_np_b = max(np_I0, np_W0, np_C0, np_C1, np_W1, np_I1, np_FA1, np_0Da, np_0Db, np_0Ia, np_0Ib)
            if lvl == "L2":
                check(max_np_b == 0, f"Unexpected non-positive bootstrap u1 on eligible level L2: {max_np_b}")

            R_pt, A_pt, B_pt = kI0 - kW0, kW0 - kC0, kC0 - kC1
            Rp_pt, Ap_pt, Bp_pt = kI1 - kW1, kW1 - kC1, kI0 - kI1
            T_pt, J_pt = kI0 - kC1, Bp_pt - B_pt
            err_ord = abs((R_pt + A_pt + B_pt) - T_pt)
            err_rev = abs((Rp_pt + Ap_pt + Bp_pt) - T_pt)
            err_J = abs(J_pt - ((R_pt + A_pt) - (Rp_pt + Ap_pt)))
            check(err_ord <= 1e-12 and err_rev <= 1e-12 and err_J <= 1e-12, f"Gate B telescoping error on {lvl}")

            abs_sup_pt = abs(kFA1) - abs(kC1)
            T0D_pt, T0I_pt = kI0_0D - kC1_0D, kI0_0I - kC1_0I
            Tm0D_pt, Tm0I_pt = T_pt - T0D_pt, T_pt - T0I_pt

            if max_np_b == 0:
                T_b, R_b, A_b, B_b = kI0_b - kC1_b, kI0_b - kW0_b, kW0_b - kC0_b, kC0_b - kC1_b
                Rp_b, Ap_b, Bp_b = kI1_b - kW1_b, kW1_b - kC1_b, kI0_b - kI1_b
                J_b = Bp_b - B_b
                abs_sup_b = np.abs(kFA1_b) - np.abs(kC1_b)
                Tm0D_b, Tm0I_b = T_b - (kI0_0D_b - kC1_0D_b), T_b - (kI0_0I_b - kC1_0I_b)
                T_ci, R_ci, A_ci, B_ci = ci95_lin(T_b), ci95_lin(R_b), ci95_lin(A_b), ci95_lin(B_b)
                Rp_ci, Ap_ci, Bp_ci, J_ci = ci95_lin(Rp_b), ci95_lin(Ap_b), ci95_lin(Bp_b), ci95_lin(J_b)
                abs_sup_ci = ci95_lin(abs_sup_b)
                Tm0D_ci, Tm0I_ci = ci95_lin(Tm0D_b), ci95_lin(Tm0I_b)
                c_T = bool(T_pt >= 0.10 and T_ci[0] > 0.0)
                c_R, c_A, c_B, c_J = bool(R_ci[0] > 0.0), bool(A_ci[0] > 0.0), bool(B_ci[0] > 0.0), bool(J_ci[1] < 0.0)
                c_asup = bool(abs_sup_ci[0] > 0.0 and abs_sup_pt >= 0.05)
                c_0D, c_0I = bool(Tm0D_ci[0] > 0.0), bool(Tm0I_ci[0] > 0.0)
                sup_ok = bool(c_T and c_asup and c_0D and c_0I)
                mech_ok = bool(c_R and c_A and c_B and c_J)
                gb_class = "GATE_B_FULL_MECHANISM_PASS" if (sup_ok and mech_ok) else ("SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED" if sup_ok else "GATE_B_FAILED")
            else:
                T_ci = R_ci = A_ci = B_ci = Rp_ci = Ap_ci = Bp_ci = J_ci = abs_sup_ci = Tm0D_ci = Tm0I_ci = [None, None]
                c_T = c_R = c_A = c_B = c_J = c_asup = c_0D = c_0I = sup_ok = mech_ok = False
                gb_class = f"NORM_BOOT_UNDEFINED_NONPOS_U1_{max_np_b}"

            decomp_rows.append(dict(
                level=lvl, max_nonpos_u1_boot=max_np_b,
                kI0=kI0, kW0=kW0, kC0=kC0, kI1=kI1, kW1=kW1, kC1=kC1, kFA1=kFA1,
                T=T_pt, T_ci95_lo=T_ci[0], T_ci95_hi=T_ci[1],
                R_ord=R_pt, R_ci95_lo=R_ci[0], R_ci95_hi=R_ci[1],
                A_ord=A_pt, A_ci95_lo=A_ci[0], A_ci95_hi=A_ci[1],
                B_ord=B_pt, B_ci95_lo=B_ci[0], B_ci95_hi=B_ci[1],
                B_rev=Bp_pt, B_rev_ci95_lo=Bp_ci[0], B_rev_ci95_hi=Bp_ci[1],
                R_rev=Rp_pt, R_rev_ci95_lo=Rp_ci[0], R_rev_ci95_hi=Rp_ci[1],
                A_rev=Ap_pt, A_rev_ci95_lo=Ap_ci[0], A_rev_ci95_hi=Ap_ci[1],
                J_interaction=J_pt, J_ci95_lo=J_ci[0], J_ci95_hi=J_ci[1],
                abs_sup_FA_minus_C1=abs_sup_pt, abs_sup_ci95_lo=abs_sup_ci[0], abs_sup_ci95_hi=abs_sup_ci[1],
                T_0D=T0D_pt, T_0I=T0I_pt,
                T_60_minus_T_0D=Tm0D_pt, T_60_minus_T_0D_ci95_lo=Tm0D_ci[0], T_60_minus_T_0D_ci95_hi=Tm0D_ci[1],
                T_60_minus_T_0I=Tm0I_pt, T_60_minus_T_0I_ci95_lo=Tm0I_ci[0], T_60_minus_T_0I_ci95_hi=Tm0I_ci[1],
                gate_b_class=gb_class,
            ))
            gates["gate_b"][lvl] = dict(
                max_nonpos_u1_boot=max_np_b,
                T=T_pt, T_ci95=T_ci, R=R_pt, R_ci95=R_ci, A=A_pt, A_ci95=A_ci, B=B_pt, B_ci95=B_ci,
                R_prime=Rp_pt, R_prime_ci95=Rp_ci, A_prime=Ap_pt, A_prime_ci95=Ap_ci, B_prime=Bp_pt, B_prime_ci95=Bp_ci,
                J=J_pt, J_ci95=J_ci, abs_sup=abs_sup_pt, abs_sup_ci95=abs_sup_ci,
                T_0D=T0D_pt, T_0I=T0I_pt, T_60_minus_T_0D=Tm0D_pt, T_60_minus_T_0D_ci95=Tm0D_ci,
                T_60_minus_T_0I=Tm0I_pt, T_60_minus_T_0I_ci95=Tm0I_ci,
                telescoping_err=max(err_ord, err_rev, err_J),
                criteria=dict(c_T=c_T, c_R=c_R, c_A=c_A, c_B=c_B, c_J=c_J, c_abs_sup=c_asup, c_0D=c_0D, c_0I=c_0I),
                classification=gb_class, gate_b_pass=(sup_ok and mech_ok),
            )

            # --- R28 GATE A (normalized accuracy-equivalent utility, H=16, feature_avg & strong_rx, w=0.23 & w=0.20) ---
            cal_fa_5 = u_store[(lvl, "60", "feature_avg", "subset_beta", "cal")]
            ev_fa_5 = u_store[(lvl, "60", "feature_avg", "subset_beta", "eval")]
            cal_cp_5 = u_store[(lvl, "60", "common_pose", "subset_beta", "cal")]
            ev_cp_5 = u_store[(lvl, "60", "common_pose", "subset_beta", "eval")]
            use_cp_sub = cal_cp_5.mean(axis=(0, 1)) >= cal_fa_5.mean(axis=(0, 1))
            cal_sr_5 = np.where(use_cp_sub[None, None, :], cal_cp_5, cal_fa_5)
            ev_sr_5 = np.where(use_cp_sub[None, None, :], ev_cp_5, ev_fa_5)

            gates["gate_a"][lvl] = {}
            for ga_tag, c5, e5, w_ga in (
                ("r28_locked_fa_w023", cal_fa_5, ev_fa_5, 0.23),
                ("fa_w020", cal_fa_5, ev_fa_5, 0.20),
                ("strong_rx_w020", cal_sr_5, ev_sr_5, 0.20),
                ("strong_rx_w023", cal_sr_5, ev_sr_5, 0.23),
            ):
                cm_a = c5.mean(axis=(0, 1))
                u_cn = cm_a / float(cm_a[[1, 2, 4]].mean())
                fc_a, _ = action_diffs(u_cn, w_ga, "110")
                dc_a = P @ fc_a
                rf, rs, rq, rd = exact_full_shuf_d_six_rates(dc_a)
                rst = np.array([1.0, 1.0] if dc_a.sum() >= 0.0 else [0.0, 0.0], dtype=np.float64)
                ev_m = e5.mean(axis=0)
                F_p, F_b, np_ga = eval_norm_policy_boot(ev_m, rf, w_ga, "110")
                S_p, S_b, _ = eval_norm_policy_boot(ev_m, rs, w_ga, "110")
                Q_p, Q_b, _ = eval_norm_policy_boot(ev_m, rq, w_ga, "110")
                D_p, D_b, _ = eval_norm_policy_boot(ev_m, rd, w_ga, "110")
                St_p, St_b, _ = eval_norm_policy_boot(ev_m, rst, w_ga, "110")
                if lvl == "L2":
                    check(np_ga == 0, f"Unexpected non-positive u1 on L2 Gate A {ga_tag}")
                fs_p = F_p - S_p
                fq_p = F_p - Q_p
                qs_p = Q_p - S_p
                fst_p = F_p - St_p
                fs_ci = safe_ci95(F_b, S_b)
                fq_ci = safe_ci95(F_b, Q_b)
                qs_ci = safe_ci95(Q_b, S_b)
                fst_ci = safe_ci95(F_b, St_b)
                seeds_pos = 0
                for si_s in range(len(SEEDS)):
                    cms = c5[si_s].mean(axis=0)
                    fcs, _ = action_diffs(cms / float(cms[[1, 2, 4]].mean()), w_ga, "110")
                    rfs, rss, _, _ = exact_full_shuf_d_six_rates(P @ fcs)
                    fp_s, _, _ = eval_norm_policy_boot(e5[si_s], rfs, w_ga, "110")
                    sp_s, _, _ = eval_norm_policy_boot(e5[si_s], rss, w_ga, "110")
                    if fp_s - sp_s > 0.0:
                        seeds_pos += 1
                c1 = bool(fs_p >= 0.001)
                c2 = bool(fs_ci[0] is not None and fs_ci[0] > 0.0)
                c3 = bool(seeds_pos == len(SEEDS))
                c4 = bool(fq_ci[0] is not None and fq_ci[0] > 0.0)
                c5_ok = bool(qs_p <= 0.10 * fs_p) if fs_p > 0.0 else False
                c6 = bool(fst_ci[0] is not None and fst_ci[0] > 0.0)
                gates["gate_a"][lvl][ga_tag] = dict(
                    w=w_ga, n_nonpos_u1_boot=np_ga,
                    F=F_p, S=S_p, Q=Q_p, D=D_p, BestStatic=St_p,
                    F_minus_S=fs_p, F_minus_S_ci95=fs_ci,
                    F_minus_Q=fq_p, F_minus_Q_ci95=fq_ci,
                    Q_minus_S=qs_p, Q_minus_S_ci95=qs_ci,
                    F_minus_BestStatic=fst_p, F_minus_BestStatic_ci95=fst_ci,
                    shuffle_removal_uncapped=(None if abs(fs_p) <= 1e-14 else fq_p / fs_p),
                    seeds_F_minus_S_gt_0=seeds_pos,
                    criteria=dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5_ok, c6=c6),
                    gate_a_pass=bool(c1 and c2 and c3 and c4 and c5_ok and c6),
                )

            # --- COMPLETE TWO-AXIS & 1D PROTOCOL TABLE (ALL 3 EXPLICIT PAIRS: 110, 101, 011 -> 270 rows!) ---
            for cm in ("subset_beta", "fixed_beta1"):
                cal_fa = u_store[(lvl, "60", "feature_avg", cm, "cal")].mean(axis=0)
                ev_fa = u_store[(lvl, "60", "feature_avg", cm, "eval")].mean(axis=0)
                cal_cp = u_store[(lvl, "60", "common_pose", cm, "cal")].mean(axis=0)
                ev_cp = u_store[(lvl, "60", "common_pose", cm, "eval")].mean(axis=0)
                use_cp = cal_cp.mean(axis=0) >= cal_fa.mean(axis=0)
                pmask_sr = "".join("C" if use_cp[m] else "F" for m in range(1, 8))
                cal_sr = np.where(use_cp[None, :], cal_cp, cal_fa)
                ev_sr = np.where(use_cp[None, :], ev_cp, ev_fa)

                for rx_name, cal_s, ev_s, pmask in (
                    ("feature_avg", cal_fa, ev_fa, "FFFFFFF"),
                    ("common_pose", cal_cp, ev_cp, "CCCCCCC"),
                    ("strong_rx_fa_cp", cal_sr, ev_sr, pmask_sr),
                ):
                    cal_m = cal_s.mean(axis=0)
                    ev_m = ev_s.mean(axis=0)
                    u1_e = float(ev_m[[1, 2, 4]].mean())
                    k_raw_c = float(SIGNS @ cal_m)
                    k_raw_e = float(SIGNS @ ev_m)
                    k3_norm_e = k_raw_e / u1_e
                    best_pair = max(("110", "101", "011"), key=lambda pl: float(cal_m[PAIR_DEFS[pl][0]]))
                    b_raw = BOOT @ ev_s
                    b_u1 = b_raw[:, [1, 2, 4]].mean(axis=1)

                    for plabel in ("110", "101", "011"):
                        fc0, _ = action_diffs(cal_m, 0.0, plabel)
                        fc1, _ = action_diffs(cal_m, 1.0, plabel)
                        fe0, _ = action_diffs(ev_m, 0.0, plabel)
                        fe1, _ = action_diffs(ev_m, 1.0, plabel)
                        d0c, spc = P @ fc0, P @ (fc0 - fc1)
                        d0e, spe = P @ fe0, P @ (fe0 - fe1)
                        w_lo_c, w_hi_c = sorted([float(d0c[0] / spc[0]), float(d0c[1] / spc[1])])
                        w_lo_e, w_hi_e = sorted([float(d0e[0] / spe[0]), float(d0e[1] / spe[1])])
                        check(abs(float(SIGNS @ fe0) - k_raw_e) <= 1e-12, "K(f)!=K(u)")
                        check(abs((d0e[1] - d0e[0]) - k_raw_e / 16.0) <= 1e-12, "Delta_H-Delta_L!=K/16")

                        for w_val in W_EVAL_LIST:
                            fc, aab_c = action_diffs(cal_m, w_val, plabel)
                            fe, aab_e = action_diffs(ev_m, w_val, plabel)
                            dc, de, base_e = P @ fc, P @ fe, P @ aab_e
                            st_aaa = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
                            r_st = np.full(2, 1.0 if st_aaa else 0.0)
                            r_fl, r_six, r_q, r_d = exact_full_shuf_d_six_rates(dc)
                            p_rep5 = 10 * (0.20 ** 3) - 15 * (0.20 ** 4) + 6 * (0.20 ** 5)
                            py1 = (1.0 - p_rep5) * r_d + p_rep5 * (1.0 - r_d)
                            p_r5 = np.vstack([1.0 - py1, py1])
                            r_d_rep5 = ((p_r5 @ dc >= 0.0).astype(np.float64)) @ p_r5
                            r_or = (de >= -TIE_TOL * float(np.abs(de).max())).astype(np.float64)

                            u_st = float((base_e + r_st * de).mean())
                            u_six = float((base_e + r_six * de).mean())
                            u_d = float((base_e + r_d * de).mean())
                            u_fl = float((base_e + r_fl * de).mean())
                            u_dr5 = float((base_e + r_d_rep5 * de).mean())
                            u_or = float((base_e + r_or * de).mean())

                            # Deterministic interleave_rho_star with explicit endpoint classification!
                            u_aaa_0, u_aab_0 = float(ev_m @ p_indep), float(aab_e @ p_indep)
                            u_aaa_1, u_aab_1 = float(ev_m @ p_avg), float(aab_e @ p_avg)
                            c_aaa_0, c_aab_0 = float(cal_m @ p_indep), float(aab_c @ p_indep)
                            c_aaa_1, c_aab_1 = float(cal_m @ p_avg), float(aab_c @ p_avg)
                            if abs(u_fl - u_st) <= TIE_TOL:
                                # Static == Full; check if cal-selected action at rho=1 has u0 > u1c
                                u0_st = u_aaa_0 if st_aaa else u_aab_0
                                u1_st = u_aaa_1 if st_aaa else u_aab_1
                                if u0_st > u1_st + TIE_TOL:
                                    rho_star, rho_status = 1.0, "ENDPOINT_TIE_1.0"
                                else:
                                    rho_star, rho_status = "", "NO_CROSSING"
                            else:
                                rhos = []
                                for is_a, u0, u1c in ((True, u_aaa_0, u_aaa_1), (False, u_aab_0, u_aab_1)):
                                    if (u0 - u_fl) > TIE_TOL and (u_fl - u1c) > TIE_TOL:
                                        rr = (u0 - u_fl) / (u0 - u1c)
                                        c_pick = ((1.0 - rr) * c_aaa_0 + rr * c_aaa_1) >= ((1.0 - rr) * c_aab_0 + rr * c_aab_1) - TIE_TOL
                                        if c_pick == is_a:
                                            rhos.append(rr)
                                if len(rhos) == 1:
                                    rho_star, rho_status = rhos[0], "INTERIOR"
                                elif len(rhos) > 1:
                                    rho_star, rho_status = max(rhos), "DEGENERATE_MULTI"
                                else:
                                    rho_star, rho_status = "", "NO_CROSSING"

                            b_f, _ = action_diffs(b_raw, w_val, plabel)
                            b_de = b_f @ P.T
                            b_fl_st = ((r_fl - r_st)[None, :] * b_de).mean(axis=1)
                            b_d_st = ((r_d - r_st)[None, :] * b_de).mean(axis=1)
                            b_fl_six = ((r_fl - r_six)[None, :] * b_de).mean(axis=1)
                            b_ni95 = b_d_st - 0.95 * b_fl_st
                            ci_fl = ci95_lin(b_fl_st)
                            ci_d = ci95_lin(b_d_st)
                            ci_fvs = ci95_lin(b_fl_six)
                            ci_ni95 = ci95_lin(b_ni95)

                            fl_st_nat = u_fl - u_st
                            d_st_nat = u_d - u_st
                            fl_six_nat = u_fl - u_six
                            ni95_pt = d_st_nat - 0.95 * fl_st_nat

                            twoaxis_rows.append(dict(
                                level=lvl, cal_mode=cm, receiver=rx_name, pick_mask=pmask,
                                pair_chosen=plabel, is_cal_opt_pair=(plabel == best_pair), w=w_val,
                                u1_nat=u1_e, u3_nat=float(ev_m[7]),
                                K_raw_cal=k_raw_c, K_raw_eval=k_raw_e, kappa3_eval=k3_norm_e,
                                w_lo_cal=w_lo_c, w_hi_cal=w_hi_c, w_lo_eval=w_lo_e, w_hi_eval=w_hi_e,
                                cal_in_iv=(w_lo_c < w_val < w_hi_c), eval_in_iv=(w_lo_e < w_val < w_hi_e),
                                iv_hit=((w_lo_c < w_val < w_hi_c) == (w_lo_e < w_val < w_hi_e)),
                                U_static_nat=u_st,
                                Six_minus_Static_nat=u_six - u_st,
                                D_minus_Static_nat=d_st_nat,
                                D_ci95_lo=ci_d[0], D_ci95_hi=ci_d[1],
                                Full_minus_Static_nat=fl_st_nat,
                                Full_ci95_lo=ci_fl[0], Full_ci95_hi=ci_fl[1],
                                Full_minus_Six_nat=fl_six_nat,
                                Full_minus_Six_ci95_lo=ci_fvs[0], Full_minus_Six_ci95_hi=ci_fvs[1],
                                Full_minus_Static_norm=fl_st_nat / u1_e,
                                Full_minus_Six_norm=fl_six_nat / u1_e,
                                D_ni95_margin_nat=ni95_pt,
                                D_ni95_ci95_lo=ci_ni95[0], D_ni95_ci95_hi=ci_ni95[1],
                                D_rep5_eps20_nat=u_dr5 - u_st,
                                Oracle_minus_Static_nat=u_or - u_st,
                                D_over_Full=(d_st_nat / fl_st_nat) if fl_st_nat > 1e-12 else "",
                                interleave_rho_star=rho_star,
                                interleave_rho_star_status=rho_status,
                            ))

        # --- R28 GATE C ON L2 (Real Framed INT8 + Paired 576,000-slot Reversible +1-Block Interleaver!) ---
        cal_i8_fa = i8_store[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=0)
        ev_i8_fa = i8_store[("L2", "feature_avg", "subset_beta", "eval")].mean(axis=0)
        ev_fp_fa = u_store[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=0)
        cal_i8_cp = i8_store[("L2", "common_pose", "subset_beta", "cal")].mean(axis=0)
        ev_i8_cp = i8_store[("L2", "common_pose", "subset_beta", "eval")].mean(axis=0)
        use_cp_i8 = cal_i8_cp.mean(axis=0) >= cal_i8_fa.mean(axis=0)
        cal_i8_sr = np.where(use_cp_i8[None, :], cal_i8_cp, cal_i8_fa)
        ev_i8_sr = np.where(use_cp_i8[None, :], ev_i8_cp, ev_i8_fa)
        cal_fp_cp = u_store[("L2", "60", "common_pose", "subset_beta", "cal")].mean(axis=0)
        ev_fp_cp = u_store[("L2", "60", "common_pose", "subset_beta", "eval")].mean(axis=0)
        cal_fp_fa = u_store[("L2", "60", "feature_avg", "subset_beta", "cal")].mean(axis=0)
        use_cp_fp = cal_fp_cp.mean(axis=0) >= cal_fp_fa.mean(axis=0)
        ev_fp_sr = np.where(use_cp_fp[None, :], ev_fp_cp, ev_fp_fa)

        for gc_tag, c_i8, e_i8, c_fp, e_fp, w_gc in (
            ("r28_locked_fa_w023", cal_i8_fa, ev_i8_fa, cal_fp_fa, ev_fp_fa, 0.23),
            ("strong_rx_w020", cal_i8_sr, ev_i8_sr, np.where(use_cp_fp[None, :], cal_fp_cp, cal_fp_fa), ev_fp_sr, 0.20),
        ):
            cm_i = c_i8.mean(axis=0)
            fc_i, _ = action_diffs(cm_i / float(cm_i[[1, 2, 4]].mean()), w_gc, "110")
            rf_i, rs_i, _, rd_i = exact_full_shuf_d_six_rates(P @ fc_i)
            cm_f = c_fp.mean(axis=0)
            fc_f, _ = action_diffs(cm_f / float(cm_f[[1, 2, 4]].mean()), w_gc, "110")
            rf_f, _, _, _ = exact_full_shuf_d_six_rates(P @ fc_f)

            Fi_p, Fi_b, np_gc1 = eval_norm_policy_boot(e_i8, rf_i, w_gc, "110", norm_u_obj=e_fp)
            Si_p, Si_b, _ = eval_norm_policy_boot(e_i8, rs_i, w_gc, "110", norm_u_obj=e_fp)
            Ff_p, Ff_b, _ = eval_norm_policy_boot(e_fp, rf_f, w_gc, "110", norm_u_obj=e_fp)
            check(np_gc1 == 0, f"Unexpected non-positive u1 on L2 Gate C {gc_tag}")
            diff_i8_fp_p, diff_i8_fp_ci = Fi_p - Ff_p, ci95_lin(Fi_b - Ff_b)
            fs_i8_p, fs_i8_ci = Fi_p - Si_p, ci95_lin(Fi_b - Si_b)
            gates["gate_c"][gc_tag] = dict(
                w=w_gc,
                int8_pick_mask="".join("C" if x else "F" for x in use_cp_i8[1:]) if "strong" in gc_tag else "FFFFFFF",
                U_INT8_fp32norm=Fi_p, U_FP32_fp32norm=Ff_p,
                U_INT8_minus_U_FP32=diff_i8_fp_p, U_INT8_minus_U_FP32_ci95=diff_i8_fp_ci,
                INT8_Full_minus_Six=fs_i8_p, INT8_Full_minus_Six_ci95=fs_i8_ci,
                c_fidelity_gt_m0005=bool(diff_i8_fp_ci[0] > -0.005),
                c_int8_fs_gt_0=bool(fs_i8_ci[0] > 0.0),
            )

        # Paired 576,000-slot reversible +1-block interleaver (exact R28 Gate C!)
        u1_i8_obj = ev_i8_fa[:, [1, 2, 4]].mean(axis=1)
        lam_pt = float((u_int_obj.mean() - u_unc_obj.mean()) / u1_i8_obj.mean())
        lam_ci = ci95_lin(((BOOT @ u_int_obj) - (BOOT @ u_unc_obj)) / (BOOT @ u1_i8_obj))
        gates["gate_c"]["l2_interleaver_1blk"] = dict(
            total_paired_slots=int(traces_l2.size),
            U_uncoded_int8=float(u_unc_obj.mean() / u1_i8_obj.mean()),
            U_interleaved_int8=float(u_int_obj.mean() / u1_i8_obj.mean()),
            lambda_lat_star=lam_pt, lambda_lat_star_ci95=lam_ci,
            verdict="INTERLEAVING_SUPPORTED" if (lam_pt >= 0.001 and lam_ci[0] > 0.0) else ("INTERLEAVING_HARMFUL" if lam_ci[1] < 0.0 else "INTERLEAVING_UNRESOLVED"),
            byte_verify=int8_l2_byte_verify,
            meta_roundtrip_checks=int8_l2_meta_checks,
        )

        # --- TRULY OBJECT-DISJOINT 50/50 SPLIT SENSITIVITY (INDEPENDENT BETAS + ROUTE ON 50 CAL OBJECTS!) ---
        split50_rows = []
        BOOT50 = build_boot_matrix(50, BOOT_SEED + 50, BOOT_DRAWS)
        fixed_mask = np.array([False, False, False, True, False, False, True, True])  # FFCFFCC
        for pname, _, _ in PARTITIONS_50:
            c_fa50 = s50_store[(pname, "feature_avg", "cal50")].mean(axis=0)
            v_fa50 = s50_store[(pname, "feature_avg", "val50")].mean(axis=0)
            c_cp50 = s50_store[(pname, "common_pose", "cal50")].mean(axis=0)
            v_cp50 = s50_store[(pname, "common_pose", "val50")].mean(axis=0)
            refit_mask = c_cp50.mean(axis=0) >= c_fa50.mean(axis=0)
            for route_mode, rmask in (("refit_beta_and_route_on_cal50", refit_mask), ("refit_beta_fixed_FFCFFCC", fixed_mask)):
                pmask_s = "".join("C" if rmask[m] else "F" for m in range(1, 8))
                c_sr = np.where(rmask[None, :], c_cp50, c_fa50)
                v_sr = np.where(rmask[None, :], v_cp50, v_fa50)
                cm50, vm50 = c_sr.mean(axis=0), v_sr.mean(axis=0)
                b50 = BOOT50 @ v_sr
                for pl in ("110", "101"):
                    for w_val in (0.15, 0.16, 0.20, 0.23, 0.25):
                        fc, _ = action_diffs(cm50, w_val, pl)
                        fe, aab_v = action_diffs(vm50, w_val, pl)
                        dc, de, base_v = P @ fc, P @ fe, P @ aab_v
                        st_a = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
                        r_st = np.full(2, 1.0 if st_a else 0.0)
                        r_fl, r_six, _, r_d = exact_full_shuf_d_six_rates(dc)
                        u_st = float((base_v + r_st * de).mean())
                        u_six = float((base_v + r_six * de).mean())
                        u_d = float((base_v + r_d * de).mean())
                        u_fl = float((base_v + r_fl * de).mean())
                        b_f, _ = action_diffs(b50, w_val, pl)
                        b_de = b_f @ P.T
                        ci_fl = ci95_lin(((r_fl - r_st)[None, :] * b_de).mean(axis=1))
                        ci_fvs = ci95_lin(((r_fl - r_six)[None, :] * b_de).mean(axis=1))
                        split50_rows.append(dict(
                            partition=pname, route_mode=route_mode, pick_mask=pmask_s, pair=pl, w=w_val,
                            Full_minus_Static_nat=u_fl - u_st, Full_ci95_lo=ci_fl[0], Full_ci95_hi=ci_fl[1],
                            Full_minus_Six_nat=u_fl - u_six, Full_minus_Six_ci95_lo=ci_fvs[0], Full_minus_Six_ci95_hi=ci_fvs[1],
                            D_minus_Static_nat=u_d - u_st,
                            D_over_Full=((u_d - u_st) / (u_fl - u_st)) if (u_fl - u_st) > 1e-12 else "",
                        ))

        return twoaxis_rows, decomp_rows, gates, split50_rows

    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "r46_betas.csv", betas_rec)
    twoaxis_rows, decomp_rows, gates, split50_rows = compute_all_tables(per_obj_u, int8_u, split50_u, l2_int8_u_unc_obj, l2_int8_u_int_obj)

    # 9. Built-in Fresh Disk Self-Replay Check (<= 1e-12) from Saved Lossless NPZs!
    ld60 = np.load(str(npz_60_path))
    ldct = np.load(str(npz_ctrl_path))
    u_re = {}
    i8_re = {}
    s50_re_in = {}
    for k in ld60.files:
        parts = k.split("__")
        if parts[0] == "u":
            u_re[(parts[1], "60", parts[2], parts[3], parts[4])] = ld60[k]
        elif parts[0] == "int8_u":
            i8_re[(parts[1], parts[2], parts[3], parts[4])] = ld60[k]
        elif parts[0] == "s50_u":
            s50_re_in[(parts[1], parts[2], parts[3])] = ld60[k]
    for k in ldct.files:
        parts = k.split("__")
        if parts[0] == "u":
            u_re[(parts[1], parts[2], parts[3], parts[4], parts[5])] = ldct[k]
    ta_re, dc_re, g_re, s50_re = compute_all_tables(
        u_re, i8_re, s50_re_in, ld60["int8_l2_interleaver_u_unc_obj"], ld60["int8_l2_interleaver_u_int_obj"]
    )
    max_replay_err = 0.0
    for r1, r2 in zip(twoaxis_rows, ta_re):
        for kf in r1:
            if isinstance(r1[kf], float):
                max_replay_err = max(max_replay_err, abs(r1[kf] - r2[kf]))
    for r1, r2 in zip(decomp_rows, dc_re):
        for kf in r1:
            if isinstance(r1[kf], float):
                max_replay_err = max(max_replay_err, abs(r1[kf] - r2[kf]))
    for r1, r2 in zip(split50_rows, s50_re):
        for kf in r1:
            if isinstance(r1[kf], float):
                max_replay_err = max(max_replay_err, abs(r1[kf] - r2[kf]))

    def _diff_rec(a, b):
        nonlocal max_replay_err
        if isinstance(a, dict):
            for kk in a:
                _diff_rec(a[kk], b[kk])
        elif isinstance(a, list):
            for x, y in zip(a, b):
                _diff_rec(x, y)
        elif isinstance(a, float):
            max_replay_err = max(max_replay_err, abs(a - b))

    _diff_rec(gates, g_re)
    check(max_replay_err <= 1e-12, f"Self-replay mismatch > 1e-12: {max_replay_err}")
    print(f"[R46-C1] Built-in fresh disk self-replay PASS: max_err={max_replay_err:.3e}", flush=True)

    write_csv(OUT_DIR / "r46_aloi_calib_twoaxis.csv", twoaxis_rows)
    write_csv(OUT_DIR / "r46_aloi_calib_decomp.csv", decomp_rows)
    write_csv(OUT_DIR / "r46_aloi_calib_50_50_sensitivity.csv", split50_rows)
    (OUT_DIR / "r46_gate_a_b_c.json").write_text(json.dumps(gates, indent=2) + "\n")

    elig_lvls = [l for l in LEVELS if s2_level_records[l]["eligible"]]
    locked_primary = min(elig_lvls, key=lambda l: (s2_level_records[l]["abs_diff_from_a_ref"], {"M1": 0, "L3": 1, "L2": 2}[l])) if elig_lvls else "OPERATING_POINT_UNRESOLVED"

    sub_rows = [r for r in twoaxis_rows if r["cal_mode"] == "subset_beta"]
    fix_rows = [r for r in twoaxis_rows if r["cal_mode"] == "fixed_beta1"]
    wall_s = time.monotonic() - T0
    summary = dict(
        experiment="R46-C1",
        protocol="EXACT_R28_24_24_24_NREAL3_PURE_FP32_FIXED_BETA1_REMEDIATED_FULL_GATES",
        aloi_confirm_opened=False,
        locked_holdouts_opened=0,
        clean_gallery_hf_parity=dict(min_cos=float(gal_parity_cos.min()), mean_cos=float(gal_parity_cos.mean())),
        degraded_hf_vs_gpu_fp32_parity=deg_parity,
        invariants_verified=invariant_stats,
        self_replay_max_err=max_replay_err,
        r28_s2_operating_point=dict(a_ref=A_REF, elig_band=[A_ELIG_LO, A_ELIG_HI], levels=s2_level_records, locked_primary=locked_primary),
        r28_3way_decomposition=decomp_rows,
        interval_hits=dict(
            all_270=dict(hits=sum(1 for r in twoaxis_rows if r["iv_hit"]), total=len(twoaxis_rows)),
            subset_beta_135=dict(hits=sum(1 for r in sub_rows if r["iv_hit"]), total=len(sub_rows)),
            fixed_beta1_135=dict(hits=sum(1 for r in fix_rows if r["iv_hit"]), total=len(fix_rows)),
        ),
        npz_sizes_bytes=dict(
            spacing60=npz_60_path.stat().st_size,
            controls_0D_0I=npz_ctrl_path.stat().st_size,
        ),
        inproc_vram_gib=dict(
            peak_allocated=float(torch.cuda.max_memory_allocated()) / (1024 ** 3),
            peak_reserved=float(torch.cuda.max_memory_reserved()) / (1024 ** 3),
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
    )
    (OUT_DIR / "r46_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[R46-C1] COMPLETE in {wall_s:.1f}s ({wall_s/60:.2f} GPU-min) | S2_PRIMARY={locked_primary} | max_singleton_diff={invariant_stats['max_fixed_subset_singleton_u_diff']:.3e}", flush=True)
    for d in decomp_rows:
        t_lo = f"{d['T_ci95_lo']:+.4f}" if d["T_ci95_lo"] is not None else "N/A"
        t_hi = f"{d['T_ci95_hi']:+.4f}" if d["T_ci95_hi"] is not None else "N/A"
        j_lo = f"{d['J_ci95_lo']:+.4f}" if d["J_ci95_lo"] is not None else "N/A"
        j_hi = f"{d['J_ci95_hi']:+.4f}" if d["J_ci95_hi"] is not None else "N/A"
        print(
            f"  DECOMP {d['level']}: T={d['T']:+.4f} [{t_lo},{t_hi}] | "
            f"R={d['R_ord']:+.4f} A={d['A_ord']:+.4f} B={d['B_ord']:+.4f} | "
            f"B'={d['B_rev']:+.4f} J={d['J_interaction']:+.4f} [{j_lo},{j_hi}] | "
            f"T-T0D={d['T_60_minus_T_0D']:+.4f} | T-T0I={d['T_60_minus_T_0I']:+.4f} | {d['gate_b_class']}"
        )


if __name__ == "__main__":
    main()
