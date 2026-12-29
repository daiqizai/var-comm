#!/usr/bin/env python3
"""
R45-C1: Exact R28-Faithful ALOI-CALIB Qualification & Prospective Two-Axis / 1D D=N1-N2 Calibration.

Executed strictly inside `supervisor_r45_c1.py` (`unshare -m -n` + `LD_PRELOAD open_audit.so`
+ independent external host-PID nvidia-smi monitor):
  - ZERO ALOI-CONFIRM access (physically overmounted with empty RO tmpfs + EACCES preload).
  - Exact R28 disjoint 24/24/24 pose split:
      * gal  = views 0::3 (24 poses, 0..345 deg step 15 deg) -> CANONICAL HF-FP32 (verified R32 s3_calib_hf_fp32_cls.npy, min_cos=1.000000 vs live HF AutoImageProcessor!)
      * cal  = views 1::3 (24 poses, 5..350 deg step 15 deg) -> N_REAL=3 independent optical realizations
      * eval = views 2::3 (24 poses, 10..355 deg step 15 deg) -> N_REAL=3 independent optical realizations
  - Exact R28 spacing "60": SPACING_SHIFTS["60"] = ((0, 1, 2), (0, 4, 8)) (0/60/120 deg with independent optical noise/cutout across slots!).
  - Pure FP32 (TF32 strictly OFF, ZERO BF16) + 64-image HF-vs-GPU parity check across ALL 3 levels (L2, L3, M1).
  - Exact R26/R28 information-gain utility: u(S) = log(100) + log p_S(y_true) so u(000) = 0.0 >= 0!
  - Evaluates ALL 5 core receivers (feature_avg, common_pose, wrong_pose, indep_pose, strong_rx_fa_cp)
    for BOTH subset_beta & fixed_beta1, BOTH adj_110 & opt_pair_cal, ALL locked/prospective weights
    w in {0.15, 0.16, 0.20, 0.23, 0.25}, exact R28 3-way kappa3 decomposition (T = R+A+B = R'+A'+B', J),
    R28 Amendment S2 operating-point selection, H=16 (Best_Fixed, Six, D=N1-N2, Full/1-bit FB, Rep-5 BSC),
    and 3-block interleaving break-even rho*.
"""
import os
import sys
import time
import math
import json
import csv
import hashlib
import itertools
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

T0 = float(os.environ.get("R45_C1_START_MONO", repr(time.monotonic())))
WT = Path("<WORKTREE>")
CACHE = Path("<LOCAL_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

OUT_DIR = WT / "experiments/R45-C1_aloi_calib_qual_twoaxis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ALOI_CALIB_DIR = CACHE / "datasets_r28/extracted"
CALIB_MANIFEST = WT / "rounds/R28/manifests/aloi_calib_manifest.json"
R32_CLEAN_CLS = CACHE / "r32_c1_outputs/s3_calib_hf_fp32_cls.npy"
DINO_CKPT = Path("<LOCAL_CKPT_ROOT>/checkpoints/dinov2_wreg_base")
HANDSHAKE_READY = OUT_DIR / ".handshake_ready"
HANDSHAKE_ACK = OUT_DIR / ".handshake_ack"

EXPECTED_CALIB_MANIFEST_SHA256 = "ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_R32_CLS_SHA256 = "4c2b8219146c7f0073b80314c5eeef6af607fca46c5fca0575146ee743803633"

SEEDS = (2401, 2402, 2403, 2404, 2405)
N_REAL = 3
LEVELS = ("L2", "L3", "M1")
DEGRADATION_LADDER = {
    "L2": dict(blur_sigma=1.40, cutout=32, noise_sigma=0.15, seed_slot=2),
    "L3": dict(blur_sigma=1.70, cutout=40, noise_sigma=0.20, seed_slot=3),
    "M1": dict(blur_sigma=2.00, cutout=48, noise_sigma=0.25, seed_slot=0),
}
SPACING_60 = ((0, 1, 2), (0, 4, 8))
WRONG_POSE_G_SHIFT_60 = (0, 12, 6)
A_REF = 6007.0 / 36000.0
A_ELIG_LO = 3307.0 / 36000.0
A_ELIG_HI = 8707.0 / 36000.0
BETA_MIN, BETA_MAX = 1e-4, 100.0
TIE_TOL = 1e-12
BATCH_SIZE = 128
LOG100 = math.log(100.0)
BOOT_SEED = 4501
BOOT_DRAWS = 10000
W_EVAL_LIST = (0.15, 0.16, 0.20, 0.23, 0.25)

MASKS = list(itertools.product((0, 1), repeat=3))
PAIR_DEFS = {"110": (6, 1), "101": (5, 2), "011": (3, 4)}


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
    from scipy.special import factorial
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

    # 1. Verify custody & immutable digests (CONFIRM is physically hidden by unshare tmpfs!)
    check(not Path(WT / "rounds/R28/manifests/aloi_confirm_manifest.json").exists(), "CONFIRM manifest should be hidden by unshare!")
    check(sha256_file(CALIB_MANIFEST) == EXPECTED_CALIB_MANIFEST_SHA256, "CALIB manifest SHA mismatch")
    check(sha256_file(DINO_CKPT / "model.safetensors") == EXPECTED_DINO_SHA256, "DINO ckpt SHA mismatch")
    check(sha256_file(R32_CLEAN_CLS) == EXPECTED_R32_CLS_SHA256, "R32 clean CLS SHA mismatch")

    manifest = json.loads(CALIB_MANIFEST.read_text(encoding="utf-8"))
    oids = manifest["object_ids_ordered"]
    check(len(oids) == 100 and len(manifest["images"]) == 7200, "Unexpected CALIB manifest size")
    img_map = {(r["object_id"], r["view_idx"]): r for r in manifest["images"]}
    for r in manifest["images"]:
        check(r["rel_path"].startswith("ALOI_CALIB/") and "CONFIRM" not in r["rel_path"].upper(), f"Forbidden path: {r['rel_path']}")

    # 2. Pure FP32 CUDA init (TF32 OFF, ZERO BF16) + Controlled Host-PID Handshake with External Supervisor
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.20, 0)  # <= 16.0 GiB hard ceiling on 80 GiB A800

    hs_buf = torch.empty((192, 1024, 1024), dtype=torch.float32, device="cuda:0")  # 768 MiB spike
    torch.cuda.synchronize()
    HANDSHAKE_READY.write_text("READY\n")
    t_wait = time.monotonic()
    while not HANDSHAKE_ACK.exists() and (time.monotonic() - t_wait) < 15.0:
        time.sleep(0.1)
    check(HANDSHAKE_ACK.exists(), "External supervisor did not acknowledge host-PID handshake within 15s!")
    del hs_buf
    torch.cuda.empty_cache()

    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().cuda()
    proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    mean_t = torch.tensor(proc.image_mean, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
    std_t = torch.tensor(proc.image_std, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
    torch.cuda.synchronize()
    print(f"[R45-C1] Model FP32 loaded at {time.monotonic()-T0:.2f}s", flush=True)

    # 3. Load all 7,200 ALOI-CALIB PNGs with SHA-256 verification + frozen +24/+24 black pad -> 128x128 bicubic
    t_ld0 = time.monotonic()
    imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
    for ci, oid in enumerate(oids):
        for vi in range(72):
            rec = img_map[(oid, vi)]
            raw = (ALOI_CALIB_DIR / rec["rel_path"]).read_bytes()
            check(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Digest fail: {rec['rel_path']}")
            with Image.open(ALOI_CALIB_DIR / rec["rel_path"]) as im:
                check(im.size == (192, 144) and im.mode == "RGB", f"Size fail: {im.size}")
                arr144 = np.asarray(im, dtype=np.uint8)
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)
    print(f"[R45-C1] Verified & preprocessed 7,200 ALOI-CALIB PNGs in {time.monotonic()-t_ld0:.2f}s", flush=True)

    # 4. Canonical HF-FP32 Clean Gallery (views 0::3) verified 1.000000 against live HF AutoImageProcessor!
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

    # Verify exact 1.000000 parity of R32 clean CLS on 64 stratified imgs (ranks 0..15 x views {0, 18, 36, 54} in gallery 0::3)
    strat_gal_u8 = np.stack([imgs_128[r, v] for v in (0, 18, 36, 54) for r in range(16)], axis=0)
    strat_gal_hf = extract_hf_fp32_pil(strat_gal_u8)
    strat_gal_r32 = np.stack([r32_cls[r, v] for v in (0, 18, 36, 54) for r in range(16)], axis=0)
    gal_parity_cos = (strat_gal_hf * strat_gal_r32).sum(axis=-1)
    check(float(gal_parity_cos.min()) >= 0.999999, f"R32 clean gallery parity mismatch: {gal_parity_cos.min()}")
    print(f"[R45-C1] Clean gallery HF-FP32 parity (64 imgs): min={gal_parity_cos.min():.7f} mean={gal_parity_cos.mean():.7f}", flush=True)

    # Exact R28 optical degradation operator on canonical 128x128 grid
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

    # Check degraded HF-PIL-FP32 vs GPU-FP32 parity across ALL 3 levels (L2, L3, M1) on 64 stratified imgs!
    strat_deg_u8 = np.stack([imgs_128[r, v] for v in (2, 20, 38, 56) for r in range(16)], axis=0)
    strat_deg_x01 = torch.from_numpy(strat_deg_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
    deg_parity = {}
    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        gp = torch.Generator(device="cuda:0").manual_seed(240100 + cfg["seed_slot"])
        xd = degrade_gpu(strat_deg_x01, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gp)
        xd_u8 = np.round(xd.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        f_hf = extract_hf_fp32_pil(xd_u8)
        f_gpu = extract_gpu_fp32(xd)
        cs = (f_hf * f_gpu).sum(axis=-1)
        deg_parity[lvl] = dict(min_cos=float(cs.min()), mean_cos=float(cs.mean()), pass_0995=bool(cs.min() >= 0.995))
        print(f"[R45-C1] Degraded {lvl} HF-PIL vs GPU FP32 parity (64 imgs): min={cs.min():.6f} mean={cs.mean():.6f}", flush=True)
    del strat_deg_x01

    # 5. Build exact R28 disjoint 24/24/24 pose splits!
    gf_t = torch.from_numpy(np.ascontiguousarray(r32_cls[:, 0::3, :])).cuda()  # (100, 24, 768) float64!
    proto_t = F.normalize(gf_t.mean(dim=1), p=2, dim=-1)                       # (100, 768) float64

    def to_gpu_split(offset):
        arr = np.ascontiguousarray(imgs_128[:, offset::3, :, :, :])
        return torch.from_numpy(arr).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0

    cal_x = to_gpu_split(1)   # (2400, 3, 128, 128)
    eval_x = to_gpu_split(2)  # (2400, 3, 128, 128)
    del imgs_128

    y_np = np.tile(np.repeat(np.arange(100), 24), N_REAL)
    y_t = torch.from_numpy(y_np).long().cuda()
    idx_n = torch.arange(y_t.shape[0], device="cuda:0")

    # Exact R28 GPU scoring functions (float64 precision!)
    def feature_avg_scores(q_f64):
        r_sh, p_sh = SPACING_60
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

    def shared_pose_scores(d_phase, g_override=None):
        r_sh, p_sh = SPACING_60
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

    def indep_pose_scores(d_phase):
        d_min = d_phase.min(dim=4).values
        r_sh, p_sh = SPACING_60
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

    def fit_beta_gpu(score_list):
        xs = [a - a.max(dim=1, keepdim=True).values for a in score_list]
        x = torch.cat(xs, dim=0)
        ys = y_t.repeat(len(score_list))
        n = ys.shape[0]
        ii = torch.arange(n, device=x.device)
        target = float(x[ii, ys].sum().item())

        def grad(b):
            p = torch.exp(b * x)
            ex = (p * x).sum(dim=1) / p.sum(dim=1)
            return float((ex.sum().item() - target) / n)

        if grad(BETA_MIN) >= 0.0:
            return BETA_MIN
        if grad(BETA_MAX) <= 0.0:
            return BETA_MAX
        return float(brentq(grad, BETA_MIN, BETA_MAX, xtol=1e-13, rtol=1e-13))

    def eval_scores_gpu(sc_dict, betas):
        u_obj = np.zeros((100, 8), dtype=np.float64)
        acc_obj = np.zeros((100, 8), dtype=np.float64)
        # Mask 0 (empty): u = 0.0 (information gain above uniform 1/100), acc = 0.01
        acc_obj[:, 0] = 0.01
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
            u_obj[:, m] = (LOG100 + lp.reshape(N_REAL, 100, 24)).mean(dim=(0, 2)).cpu().numpy()
        return u_obj, acc_obj

    # 6. Run ALL 3 levels x 5 seeds x N_REAL=3 (216,000 pure FP32 forwards, exact R28 seeds!)
    RX_NAMES = ("feature_avg", "common_pose", "wrong_pose", "indep_pose")
    per_obj_u = {}
    per_obj_acc = {}
    betas_rec = []
    s2_level_records = {}

    for lvl in LEVELS:
        cfg = DEGRADATION_LADDER[lvl]
        slot = cfg["seed_slot"]
        t_lv0 = time.monotonic()
        for rx in RX_NAMES:
            for cm in ("fixed_beta1", "subset_beta"):
                for sp in ("cal", "eval"):
                    per_obj_u[(lvl, rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)
                    per_obj_acc[(lvl, rx, cm, sp)] = np.zeros((len(SEEDS), 100, 8), dtype=np.float64)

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

            qc_t = torch.from_numpy(np.stack(cal_list, axis=0).astype(np.float64)).cuda()
            qe_t = torch.from_numpy(np.stack(eval_list, axis=0).astype(np.float64)).cuda()
            del cal_list, eval_list

            # Score all 4 receivers on CAL & EVAL
            sc_cal = {}
            sc_eval = {}
            sc_cal["feature_avg"] = feature_avg_scores(qc_t)
            sc_eval["feature_avg"] = feature_avg_scores(qe_t)

            dp_c = build_dphase(qc_t)
            sc_cal["common_pose"] = shared_pose_scores(dp_c)
            sc_cal["wrong_pose"] = shared_pose_scores(dp_c, g_override=WRONG_POSE_G_SHIFT_60)
            sc_cal["indep_pose"] = indep_pose_scores(dp_c)
            del dp_c

            dp_e = build_dphase(qe_t)
            sc_eval["common_pose"] = shared_pose_scores(dp_e)
            sc_eval["wrong_pose"] = shared_pose_scores(dp_e, g_override=WRONG_POSE_G_SHIFT_60)
            sc_eval["indep_pose"] = indep_pose_scores(dp_e)
            del dp_e, qc_t, qe_t

            for rx in RX_NAMES:
                beta_k = {}
                for k_sz in (1, 2, 3):
                    ms_k = [m for m in range(1, 8) if int(M_ARR[m].sum()) == k_sz]
                    bk = fit_beta_gpu([sc_cal[rx][m] for m in ms_k])
                    beta_k[k_sz] = bk
                    betas_rec.append(dict(level=lvl, seed=seed, receiver=rx, k_size=k_sz, beta_cal=bk))

                for cm, b_use in (("fixed_beta1", 1.0), ("subset_beta", beta_k)):
                    uc, ac = eval_scores_gpu(sc_cal[rx], b_use)
                    ue, ae = eval_scores_gpu(sc_eval[rx], b_use)
                    per_obj_u[(lvl, rx, cm, "cal")][si] = uc
                    per_obj_acc[(lvl, rx, cm, "cal")][si] = ac
                    per_obj_u[(lvl, rx, cm, "eval")][si] = ue
                    per_obj_acc[(lvl, rx, cm, "eval")][si] = ae

            del sc_cal, sc_eval
            print(f"[R45-C1] {lvl} seed={seed} done at {time.monotonic()-T0:.1f}s | resv={torch.cuda.max_memory_reserved()/1024**3:.3f} GiB", flush=True)

        # R28 Amendment S2 single-view Acc1 (feature_avg, subset_beta, eval split, 5 seeds)
        seed_acc1 = [float(per_obj_acc[(lvl, "feature_avg", "subset_beta", "eval")][si, :, [1, 2, 4]].mean()) for si in range(len(SEEDS))]
        a_mean = float(np.mean(seed_acc1))
        s2_level_records[lvl] = dict(
            seed_acc1=seed_acc1,
            acc1_5seed_mean=a_mean,
            abs_diff_from_a_ref=abs(a_mean - A_REF),
            eligible=(A_ELIG_LO <= a_mean <= A_ELIG_HI),
        )
        print(f"[R45-C1] LEVEL {lvl} DONE ({time.monotonic()-t_lv0:.1f}s) | R28-S2 Acc1={a_mean:.5f} (ref={A_REF:.5f}, elig={s2_level_records[lvl]['eligible']})", flush=True)

    # Save lossless float64 per-object utilities & accuracies for independent xhigh audit!
    raw_npz = {}
    for (lvl, rx, cm, sp), arr in per_obj_u.items():
        raw_npz[f"u__{lvl}__{rx}__{cm}__{sp}"] = arr
    for (lvl, rx, cm, sp), arr in per_obj_acc.items():
        raw_npz[f"a__{lvl}__{rx}__{cm}__{sp}"] = arr
    np.savez_compressed(str(OUT_DIR / "aloi_calib_r28proto_per_object.npz"), **raw_npz)

    # 7. Exact H=16 Policies (Full, D, Six) + Two-Axis Geometric Law + R28 3-Way Decomposition + Interleaving rho*
    fact = factorial(np.arange(17), exact=False)
    bars4 = np.fromiter(itertools.combinations(range(19), 3), dtype=(np.int32, 3), count=math.comb(19, 3))
    n4 = np.diff(bars4, axis=1, prepend=np.int32(-1), append=np.int32(19)) - 1
    prob4 = (fact[16] / fact[n4].prod(axis=1))[:, None] * np.prod(PK.T[None, :, :] ** n4[:, :, None], axis=1)
    u_d, v_d = n4[:, 3] - n4[:, 0], n4[:, 1] - n4[:, 2]
    _, inv_f = np.unique((u_d + 16) * 33 + (v_d + 16), return_inverse=True)
    p_full16 = np.column_stack([np.bincount(inv_f, weights=prob4[:, e]) for e in (0, 1)])
    p_d16 = np.zeros((33, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_d16[:, e], v_d + 16, prob4[:, e])

    # Exact H=16 Six
    sz8 = math.comb(23, 7)
    bars8 = np.fromiter(itertools.combinations(range(23), 7), dtype=(np.int32, 7), count=sz8)
    n8 = np.diff(bars8, axis=1, prepend=np.int32(-1), append=np.int32(23)) - 1
    prob8 = (fact[16] / fact[n8].prod(axis=1))[:, None] * np.prod(P.T[None, :, :] ** n8[:, :, None], axis=1)
    packed6 = n8 @ (STATS8 @ (17 ** np.arange(6, dtype=np.int64)))
    _, idx6 = np.unique(packed6, return_inverse=True)
    p_six16 = np.column_stack([np.bincount(idx6, weights=prob8[:, e]) for e in (0, 1)])

    def bayes_rates(p_mat, dc):
        score = p_mat @ dc
        mag = np.abs(p_mat) @ np.abs(dc)
        ch = (score >= -TIE_TOL * mag).astype(np.float64)
        return np.array([float(ch @ p_mat[:, 0]), float(ch @ p_mat[:, 1])])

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

    rng_b = np.random.default_rng(BOOT_SEED)
    b_idx = rng_b.integers(0, 100, size=(BOOT_DRAWS, 100))
    boot_w = np.zeros((BOOT_DRAWS, 100), dtype=np.float64)
    for bi in range(BOOT_DRAWS):
        np.add.at(boot_w[bi], b_idx[bi], 0.01)

    p_indep = np.full(8, 0.125, dtype=np.float64)
    p_avg = 0.5 * (P[0] + P[1])
    twoaxis_rows = []
    decomp_rows = []

    for lvl in LEVELS:
        # R28 3-way kappa3 decomposition (ordered & reversed paths)
        def k3_of(rx, cm):
            m = per_obj_u[(lvl, rx, cm, "eval")].mean(axis=(0, 1))
            u1 = float(m[[1, 2, 4]].mean())
            return float((m / u1) @ SIGNS), float(m @ SIGNS)

        kI0, _ = k3_of("indep_pose", "fixed_beta1")
        kW0, _ = k3_of("wrong_pose", "fixed_beta1")
        kC0, _ = k3_of("common_pose", "fixed_beta1")
        kI1, _ = k3_of("indep_pose", "subset_beta")
        kW1, _ = k3_of("wrong_pose", "subset_beta")
        kC1, _ = k3_of("common_pose", "subset_beta")
        R_ord, A_ord, B_ord = kI0 - kW0, kW0 - kC0, kC0 - kC1
        B_rev, R_rev, A_rev = kI0 - kI1, kI1 - kW1, kW1 - kC1
        T_tot = R_ord + A_ord + B_ord
        check(abs(T_tot - (B_rev + R_rev + A_rev)) <= 1e-12, "Telescoping identity mismatch")
        decomp_rows.append(dict(
            level=lvl, kI0=kI0, kW0=kW0, kC0=kC0, kI1=kI1, kW1=kW1, kC1=kC1,
            T=T_tot, R_ord=R_ord, A_ord=A_ord, B_ord=B_ord, B_rev=B_rev, R_rev=R_rev, A_rev=A_rev,
            J_interaction=B_rev - B_ord,
        ))

        for cm in ("subset_beta", "fixed_beta1"):
            cal_fa = per_obj_u[(lvl, "feature_avg", cm, "cal")].mean(axis=0)
            ev_fa = per_obj_u[(lvl, "feature_avg", cm, "eval")].mean(axis=0)
            cal_cp = per_obj_u[(lvl, "common_pose", cm, "cal")].mean(axis=0)
            ev_cp = per_obj_u[(lvl, "common_pose", cm, "eval")].mean(axis=0)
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

                for pair_mode, plabel in (("adj_110", "110"), ("opt_pair_cal", best_pair)):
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

                    b_raw = boot_w @ ev_s
                    for w_val in W_EVAL_LIST:
                        fc, aab_c = action_diffs(cal_m, w_val, plabel)
                        fe, aab_e = action_diffs(ev_m, w_val, plabel)
                        dc, de, base_e = P @ fc, P @ fe, P @ aab_e
                        st_aaa = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
                        r_st = np.full(2, 1.0 if st_aaa else 0.0)
                        r_six = bayes_rates(p_six16, dc)
                        r_d = bayes_rates(p_d16, dc)
                        r_fl = bayes_rates(p_full16, dc)
                        # Rep-5 BSC eps=0.20 (D-derived)
                        p_rep5 = 10 * (0.20 ** 3) - 15 * (0.20 ** 4) + 6 * (0.20 ** 5)
                        py1 = (1.0 - p_rep5) * r_d + p_rep5 * (1.0 - r_d)
                        r_d_rep5 = bayes_rates(np.vstack([1.0 - py1, py1]), dc)
                        r_or = (de >= -TIE_TOL * float(np.abs(de).max())).astype(np.float64)

                        u_st = float((base_e + r_st * de).mean())
                        u_six = float((base_e + r_six * de).mean())
                        u_d = float((base_e + r_d * de).mean())
                        u_fl = float((base_e + r_fl * de).mean())
                        u_dr5 = float((base_e + r_d_rep5 * de).mean())
                        u_or = float((base_e + r_or * de).mean())

                        # Cal-selected interleaving break-even rho*
                        u_aaa_0, u_aab_0 = float(ev_m @ p_indep), float(aab_e @ p_indep)
                        u_aaa_1, u_aab_1 = float(ev_m @ p_avg), float(aab_e @ p_avg)
                        c_aaa_0, c_aab_0 = float(cal_m @ p_indep), float(aab_c @ p_indep)
                        c_aaa_1, c_aab_1 = float(cal_m @ p_avg), float(aab_c @ p_avg)
                        rhos = []
                        for is_a, u0, u1c in ((True, u_aaa_0, u_aaa_1), (False, u_aab_0, u_aab_1)):
                            if u0 > u_fl > u1c:
                                rr = (u0 - u_fl) / (u0 - u1c)
                                c_pick = ((1 - rr) * c_aaa_0 + rr * c_aaa_1) >= ((1 - rr) * c_aab_0 + rr * c_aab_1) - TIE_TOL
                                if c_pick == is_a:
                                    rhos.append(rr)
                        rho_star = max(rhos) if rhos else ""

                        b_f, _ = action_diffs(b_raw, w_val, plabel)
                        b_de = b_f @ P.T
                        ci_fl = np.quantile(((r_fl - r_st)[None, :] * b_de).mean(axis=1), [0.025, 0.975])
                        ci_d = np.quantile(((r_d - r_st)[None, :] * b_de).mean(axis=1), [0.025, 0.975])
                        ci_fvs = np.quantile(((r_fl - r_six)[None, :] * b_de).mean(axis=1), [0.025, 0.975])

                        twoaxis_rows.append(dict(
                            level=lvl, cal_mode=cm, receiver=rx_name, pick_mask=pmask,
                            pair_mode=pair_mode, pair_chosen=plabel, w=w_val,
                            u1_nat=u1_e, u3_nat=float(ev_m[7]),
                            K_raw_cal=k_raw_c, K_raw_eval=k_raw_e, kappa3_eval=k3_norm_e,
                            w_lo_cal=w_lo_c, w_hi_cal=w_hi_c, w_lo_eval=w_lo_e, w_hi_eval=w_hi_e,
                            cal_in_iv=(w_lo_c < w_val < w_hi_c), eval_in_iv=(w_lo_e < w_val < w_hi_e),
                            iv_hit=((w_lo_c < w_val < w_hi_c) == (w_lo_e < w_val < w_hi_e)),
                            U_static_nat=u_st,
                            Six_minus_Static_nat=u_six - u_st,
                            D_minus_Static_nat=u_d - u_st,
                            D_ci95_lo=float(ci_d[0]), D_ci95_hi=float(ci_d[1]),
                            Full_minus_Static_nat=u_fl - u_st,
                            Full_ci95_lo=float(ci_fl[0]), Full_ci95_hi=float(ci_fl[1]),
                            Full_minus_Six_nat=u_fl - u_six,
                            Full_minus_Six_ci95_lo=float(ci_fvs[0]), Full_minus_Six_ci95_hi=float(ci_fvs[1]),
                            D_rep5_eps20_nat=u_dr5 - u_st,
                            Oracle_minus_Static_nat=u_or - u_st,
                            D_over_Full=((u_d - u_st) / (u_fl - u_st)) if (u_fl - u_st) > 1e-12 else "",
                            interleave_rho_star=rho_star,
                        ))

    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "r45_aloi_calib_twoaxis.csv", twoaxis_rows)
    write_csv(OUT_DIR / "r45_aloi_calib_decomp.csv", decomp_rows)
    write_csv(OUT_DIR / "r45_betas.csv", betas_rec)

    elig_lvls = [l for l in LEVELS if s2_level_records[l]["eligible"]]
    locked_primary = min(elig_lvls, key=lambda l: (s2_level_records[l]["abs_diff_from_a_ref"], {"M1": 0, "L3": 1, "L2": 2}[l])) if elig_lvls else "OPERATING_POINT_UNRESOLVED"

    wall_s = time.monotonic() - T0
    summary = dict(
        experiment="R45-C1",
        protocol="EXACT_R28_24_24_24_NREAL3_PURE_FP32_CANONICAL_HF_GALLERY",
        aloi_confirm_opened=False,
        locked_holdouts_opened=0,
        clean_gallery_hf_parity=dict(min_cos=float(gal_parity_cos.min()), mean_cos=float(gal_parity_cos.mean())),
        degraded_hf_vs_gpu_fp32_parity=deg_parity,
        r28_s2_operating_point=dict(a_ref=A_REF, elig_band=[A_ELIG_LO, A_ELIG_HI], levels=s2_level_records, locked_primary=locked_primary),
        r28_3way_decomposition=decomp_rows,
        interval_hits=dict(hits=sum(1 for r in twoaxis_rows if r["iv_hit"]), total=len(twoaxis_rows)),
        inproc_vram_gib=dict(
            peak_allocated=float(torch.cuda.max_memory_allocated()) / 1024 ** 3,
            peak_reserved=float(torch.cuda.max_memory_reserved()) / 1024 ** 3,
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
    )
    (OUT_DIR / "r45_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[R45-C1] COMPLETE in {wall_s:.1f}s ({wall_s/60:.2f} GPU-min) | S2_PRIMARY={locked_primary} | iv_hits={summary['interval_hits']['hits']}/{summary['interval_hits']['total']}", flush=True)
    for r in twoaxis_rows:
        if r["cal_mode"] == "subset_beta" and r["pair_mode"] == "opt_pair_cal" and r["w"] in (0.16, 0.20, 0.23):
            print(
                f"  {r['level']} {r['receiver']:15s} ({r['pick_mask']}) {r['pair_chosen']} w={r['w']:.2f} | "
                f"u1={r['u1_nat']:.3f} K={r['K_raw_eval']:+.3f} (k3={r['kappa3_eval']:+.3f}) "
                f"[{r['w_lo_eval']:.3f},{r['w_hi_eval']:.3f}] cal:[{r['w_lo_cal']:.3f},{r['w_hi_cal']:.3f}] hit={r['iv_hit']} | "
                f"Full={r['Full_minus_Static_nat']:+.5f} [{r['Full_ci95_lo']:+.5f},{r['Full_ci95_hi']:+.5f}] | "
                f"D={r['D_minus_Static_nat']:+.5f} | F-Six={r['Full_minus_Six_nat']:+.5f} [{r['Full_minus_Six_ci95_lo']:+.5f},{r['Full_minus_Six_ci95_hi']:+.5f}]"
            )


if __name__ == "__main__":
    main()
