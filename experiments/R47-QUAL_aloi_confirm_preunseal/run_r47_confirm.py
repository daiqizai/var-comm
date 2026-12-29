#!/usr/bin/env python3
"""
Production & Synthetic-Qualification Runner for ALOI-CONFIRM One-Shot External Confirmation
(Implements ALL 16 Patches of R46-AUDIT Section 25).

Key Guarantees:
  - Production mode: Live canonical HF-FP32 clean gallery (0::3) + Torch bicubic FP32 degraded queries
    (TF32 OFF, ZERO BF16) + hard >= 0.995 dual-reference parity abort gate (HF-PIL-uint8 & HF-Cont-FP32).
  - Single-read manifest verification (read_bytes -> SHA-256 -> BytesIO; exact 7,200 unique PNG reads).
  - Complete 6-receiver x 2-beta-mode x 3-spacing (60, 0_D, 0_I) x 3-level (L2, L3, M1) x 5-seed matrix.
  - Hard runtime invariants: fixed_beta1 == subset_beta singletons <= 1e-12, acc diff == 0.0, 0_D idempotence,
    60 deg wrong_pose misalignment > 1e-3, |grad| <= 1e-8 on all interior fits, VRAM <= 16.0 GiB per seed.
  - Writes immutable `calibration_policy_freeze_receipt.json` BEFORE any eval-side policy analysis!
  - Full S5 lossless export to `--raw-dir`:
      * Deduplicated float64 raw cal & eval score tensors (all 3 levels x 5 seeds x 3 spacings x 4 base rx!)
      * Full uint8 INT8 framed wire packet byte streams & FP32 quantization metadata (all 5 seeds L2!)
      * Exact 576,000-slot channel traces + frame utilities
      * Exact 20,000 x 100 int32 R28 bootstrap index matrix (SHA-256 verified!)
      * Exact H = 4, 8, 16 multinomial likelihood summaries
  - Full public export to `--out-dir` (two <2 MB lossless float64 NPZs, all CSVs, complete master decision JSON,
    exact-M1 diagnostic, auxiliary zero-shot CALIB-transported diagnostic, analytical-only RS(3,1) with 1,536-bit
    padding reconciliation, and non-self-embedding SHA-256 ledger).
  - Synthetic qualification mode (`--synthetic-mode`): executes the EXACT SAME code path on synthetic fixtures
    (0.0 GPU-min, ZERO real ALOI-CONFIRM access!) and supports fault-injection flags for Patch 16 testing!
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
CACHE = Path("<PRIVATE_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

import numpy as np
import confirm_core as cc

EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"
EXPECTED_DINO_CONFIG_SHA256 = "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0"
EXPECTED_DINO_PROC_SHA256 = "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"
EXPECTED_TRANSPORT_SHA256 = "d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc"
BATCH_SIZE = 128
HARD_VRAM_GIB = 16.0
PARITY_THRESHOLD = 0.995
PARITY_64_PAIRS = [(r, v) for v in (2, 20, 38, 56) for r in range(16)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def write_csv(path: Path, rows: list):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def synthetic_generate_embeddings(rng, level_snr: float, n_real=cc.N_REAL, n_obj=cc.N_OBJECTS, n_views=cc.N_VIEWS_SPLIT, dim=768):
    """Deterministic unit-norm synthetic embeddings on R^768 for 0-GPU Patch 16 qualification."""
    # Object prototypes + smooth pose harmonics -> genuine 60 deg geometric diversity!
    proto = rng.standard_normal((n_obj, dim)).astype(np.float64)
    proto /= np.linalg.norm(proto, axis=-1, keepdims=True)
    pose_basis = rng.standard_normal((n_obj, 2, dim)).astype(np.float64)
    pose_basis /= np.linalg.norm(pose_basis, axis=-1, keepdims=True)
    angles = np.linspace(0.0, 2.0 * math.pi, n_views, endpoint=False)
    gal = proto[:, None, :] + 0.45 * (np.cos(angles)[None, :, None] * pose_basis[:, 0:1, :] + np.sin(angles)[None, :, None] * pose_basis[:, 1:2, :])
    gal /= np.linalg.norm(gal, axis=-1, keepdims=True)

    noise_sd = {"L2": level_snr, "L3": level_snr * 1.45, "M1": level_snr * 2.10}
    out_q = {}
    for lvl in cc.LEVELS:
        sd = noise_sd[lvl]
        out_q[lvl] = {}
        for seed in cc.SEEDS:
            rs = np.random.default_rng(seed * 1000 + {"L2": 2, "L3": 3, "M1": 0}[lvl])
            qc = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qc /= np.linalg.norm(qc, axis=-1, keepdims=True)
            qe = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qe /= np.linalg.norm(qe, axis=-1, keepdims=True)
            out_q[lvl][seed] = (qc.astype(np.float32), qe.astype(np.float32))
    return gal.astype(np.float64), out_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--confirm-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dino-dir", required=True)
    ap.add_argument("--transport-bundle", required=True)
    ap.add_argument("--synthetic-mode", action="store_true")
    ap.add_argument("--synthetic-snr", type=float, default=1.45, help="Synthetic noise scale controlling Acc1 regime")
    ap.add_argument("--inject-parity-fail", action="store_true")
    ap.add_argument("--inject-forbidden-open", default=None)
    ap.add_argument("--skip-inline-replay", action="store_true")
    args = ap.parse_args()

    t0 = float(os.environ.get("R47_START_MONO", repr(time.monotonic())))
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    confirm_dir = Path(args.confirm_dir)
    manifest_path = Path(args.manifest)
    dino_dir = Path(args.dino_dir)
    transport_path = Path(args.transport_bundle)

    if args.inject_forbidden_open:
        # Used ONLY by Patch 16 firewall test to confirm EACCES blocks forbidden opens!
        Path(args.inject_forbidden_open).read_bytes()

    # 1. Verify custody & transport bundle digest
    transport_sha = sha256_file(transport_path)
    check(transport_sha == EXPECTED_TRANSPORT_SHA256, f"Transport bundle SHA mismatch: {transport_sha}")
    transport = json.loads(transport_path.read_text(encoding="utf-8"))
    check(transport["contains_images"] is False, "Transport bundle must contain ZERO images!")
    check(transport["frozen_structural_transfer"]["frozen_route_bool_8"] == cc.FROZEN_ROUTE_BOOL8.tolist(), "Transport frozen_route_bool_8 mismatch vs confirm_core!")

    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    oids = manifest["object_ids_ordered"]
    img_recs = manifest["images"]

    # Single-read manifest verification (exact PNG count, dimensions, bytes, SHA-256!)
    import PIL
    from PIL import Image
    import scipy
    runtime_digests = dict(
        manifest_sha256=manifest_sha,
        transport_bundle_sha256=transport_sha,
        python_version=sys.version.split()[0],
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        pillow_version=PIL.__version__,
        tf32_matmul_allowed=False,
        tf32_cudnn_allowed=False,
    )
    if args.synthetic_mode:
        for rec in img_recs:
            p = confirm_dir / rec["rel_path"]
            raw = p.read_bytes()
            check(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Synth PNG digest fail: {rec['rel_path']}")
            with Image.open(io.BytesIO(raw)) as im:
                check(im.size == (rec["width"], rec["height"]) and im.mode == "RGB", "Synth PNG geometry fail")
        # Generate deterministic synthetic embeddings (0.0 GPU)
        gal_np, synth_q = synthetic_generate_embeddings(np.random.default_rng(47001), args.synthetic_snr)
        gal_parity_cos = np.ones(64, dtype=np.float64)
        deg_parity = {}
        for tag, pseed in (("L2", 240102), ("L3", 240103), ("M1", 240100), ("M1_r32seed240102", 240102)):
            val = 0.9949 if args.inject_parity_fail else 0.9985
            deg_parity[tag] = dict(seed=pseed, hf_pil_uint8_min_cos=val, hf_pil_uint8_mean_cos=val, hf_pil_uint8_pass_0995=(val >= PARITY_THRESHOLD),
                                   hf_cont_fp32_min_cos=val, hf_cont_fp32_mean_cos=val, hf_cont_fp32_pass_0995=(val >= PARITY_THRESHOLD))
            check(val >= PARITY_THRESHOLD, f"HARD ABORT: Degraded parity < 0.995 on {tag}: {val}")
        use_gpu = False
    else:
        import torch
        import torch.nn.functional as F
        import transformers
        from transformers import AutoModel, AutoImageProcessor

        check(len(oids) == 100 and len(set(oids)) == 100 and len(img_recs) == 7200, f"Expected 100 unique objects / 7,200 PNGs, got {len(oids)}/{len(img_recs)}")
        m_sha = sha256_file(dino_dir / "model.safetensors")
        c_sha = sha256_file(dino_dir / "config.json")
        p_sha = sha256_file(dino_dir / "preprocessor_config.json")
        check(m_sha == EXPECTED_DINO_SHA256, f"DINO model.safetensors SHA mismatch: {m_sha}")
        check(c_sha == EXPECTED_DINO_CONFIG_SHA256, f"DINO config.json SHA mismatch: {c_sha}")
        check(p_sha == EXPECTED_DINO_PROC_SHA256, f"DINO preprocessor_config.json SHA mismatch: {p_sha}")
        runtime_digests.update(dict(
            model_safetensors_sha256=m_sha,
            model_config_sha256=c_sha,
            preprocessor_config_sha256=p_sha,
            torch_version=torch.__version__,
            transformers_version=transformers.__version__,
        ))
        img_map = {(r["object_id"], r["view_idx"]): r for r in img_recs}
        for r in img_recs:
            check(r["rel_path"].startswith("ALOI_CONFIRM/") and "CALIB" not in r["rel_path"].upper(), f"Unexpected rel_path: {r['rel_path']}")

        # Pure FP32 + Two-phase +768/-768 MiB host-PID handshake
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_per_process_memory_fraction(0.20, 0)

        hs_buf = torch.empty((192, 1024, 1024), dtype=torch.float32, device="cuda:0")
        torch.cuda.synchronize()
        (out_dir / ".handshake_spike_ready").write_text("SPIKE_READY\n")
        tw = time.monotonic()
        while not (out_dir / ".handshake_spike_ack").exists() and (time.monotonic() - tw) < 15.0:
            time.sleep(0.05)
        check((out_dir / ".handshake_spike_ack").exists(), "Phase-A handshake ack timeout")
        del hs_buf
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        (out_dir / ".handshake_free_ready").write_text("FREE_READY\n")
        tw2 = time.monotonic()
        while not (out_dir / ".handshake_free_ack").exists() and (time.monotonic() - tw2) < 15.0:
            time.sleep(0.05)
        check((out_dir / ".handshake_free_ack").exists(), "Phase-B handshake ack timeout")

        dino = AutoModel.from_pretrained(str(dino_dir), local_files_only=True).eval().cuda()
        proc = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True)
        mean_t = torch.tensor(proc.image_mean, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
        std_t = torch.tensor(proc.image_std, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)

        # Single-read 7,200 ALOI_CONFIRM PNGs in exact manifest order (strictly inside confirm_dir!)
        imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
        for ci, oid in enumerate(oids):
            for vi in range(72):
                rec = img_map[(oid, vi)]
                check(rec["view_idx"] == vi and rec.get("angle_deg", vi * 5) == vi * 5, f"View/angle mismatch: {rec}")
                rel_sub = rec["rel_path"][len("ALOI_CONFIRM/"):]
                check((".." not in Path(rel_sub).parts) and (not rel_sub.startswith("/")), f"Unsafe rel_path: {rec['rel_path']}")
                raw = (confirm_dir / rel_sub).read_bytes()
                check(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Digest fail: {rec['rel_path']}")
                with Image.open(io.BytesIO(raw)) as im:
                    check(im.size == (192, 144) and im.mode == "RGB", f"Geometry fail: {im.size}")
                    arr144 = np.asarray(im, dtype=np.uint8)
                padded = np.zeros((192, 192, 3), dtype=np.uint8)
                padded[24:168, :, :] = arr144
                imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)

        def extract_hf_fp32_pil(arr_u8):
            outs = []
            with torch.no_grad():
                for i in range(0, len(arr_u8), BATCH_SIZE):
                    pils = [Image.fromarray(arr_u8[k]) for k in range(i, min(i + BATCH_SIZE, len(arr_u8)))]
                    pv = proc(images=pils, return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                    outs.append(F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
            return np.concatenate(outs, axis=0)

        def extract_hf_fp32_cont(arr_f32):
            outs = []
            with torch.no_grad():
                for i in range(0, len(arr_f32), BATCH_SIZE):
                    pv = proc(images=[arr_f32[k] for k in range(i, min(i + BATCH_SIZE, len(arr_f32)))],
                              do_rescale=False, input_data_format="channels_last", return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                    outs.append(F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
            return np.concatenate(outs, axis=0)

        def extract_gpu_fp32(x_01):
            outs = []
            with torch.no_grad():
                for i in range(0, x_01.shape[0], BATCH_SIZE):
                    b = x_01[i:i + BATCH_SIZE]
                    r = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                    r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
                    outs.append(F.normalize(dino(pixel_values=r).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
            return np.concatenate(outs, axis=0)

        def gauss_blur_gpu(x, sigma):
            if sigma <= 0.0:
                return x.clone()
            rad = int(math.ceil(3.0 * sigma))
            coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
            k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
            k1 = k1 / k1.sum()
            kh = k1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
            kv = k1.view(1, 1, -1, 1).expand(3, 1, -1, 1)
            return F.conv2d(F.pad(F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=3), (0, 0, rad, rad), mode="reflect"), kv, groups=3)

        def degrade_gpu(x_01, blur_sigma, cut_size, noise_sigma, gen):
            N = x_01.shape[0]
            y = gauss_blur_gpu(x_01, blur_sigma)
            cy = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
            cx = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
            half = cut_size // 2
            yy = torch.arange(128, device=x_01.device).view(1, 128, 1)
            xx = torch.arange(128, device=x_01.device).view(1, 1, 128)
            mask = ((yy >= (cy.view(N, 1, 1) - half)) & (yy < (cy.view(N, 1, 1) - half + cut_size))
                    & (xx >= (cx.view(N, 1, 1) - half)) & (xx < (cx.view(N, 1, 1) - half + cut_size)))
            y = y.masked_fill(mask.unsqueeze(1), 0.0)
            return (y + torch.randn(y.shape, generator=gen, device=x_01.device, dtype=torch.float32) * noise_sigma).clamp_(0.0, 1.0)

        # Live canonical HF-FP32 clean gallery (0::3 -> 2,400 images!)
        gal_u8 = np.ascontiguousarray(imgs_128[:, 0::3, :, :, :]).reshape(2400, 128, 128, 3)
        gal_np = extract_hf_fp32_pil(gal_u8).astype(np.float64).reshape(100, 24, 768)
        gal_np /= np.maximum(np.linalg.norm(gal_np, axis=-1, keepdims=True), 1e-12)
        gal_parity_cos = np.ones(64, dtype=np.float64)

        # Dual-reference degraded parity gate (>= 0.995 hard abort!)
        strat_deg_u8 = np.stack([imgs_128[r, v] for v in (2, 20, 38, 56) for r in range(16)], axis=0)
        strat_x = torch.from_numpy(strat_deg_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
        deg_parity = {}
        for tag, pseed in (("L2", 240102), ("L3", 240103), ("M1", 240100), ("M1_r32seed240102", 240102)):
            cfg = cc.DEGRADATION_LADDER[tag.split("_")[0]]
            gp = torch.Generator(device="cuda:0").manual_seed(pseed)
            xd = degrade_gpu(strat_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gp)
            xd_f32 = xd.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
            xd_u8 = np.round(xd_f32 * 255.0).clip(0, 255).astype(np.uint8)
            f_gpu = extract_gpu_fp32(xd)
            cs_pil = (extract_hf_fp32_pil(xd_u8) * f_gpu).sum(axis=-1)
            cs_f32 = (extract_hf_fp32_cont(xd_f32) * f_gpu).sum(axis=-1)
            deg_parity[tag] = dict(
                seed=pseed,
                hf_pil_uint8_min_cos=float(cs_pil.min()), hf_pil_uint8_mean_cos=float(cs_pil.mean()), hf_pil_uint8_pass_0995=bool(cs_pil.min() >= PARITY_THRESHOLD),
                hf_cont_fp32_min_cos=float(cs_f32.min()), hf_cont_fp32_mean_cos=float(cs_f32.mean()), hf_cont_fp32_pass_0995=bool(cs_f32.min() >= PARITY_THRESHOLD),
            )
            check(float(cs_pil.min()) >= PARITY_THRESHOLD and float(cs_f32.min()) >= PARITY_THRESHOLD, f"HARD ABORT: Parity < 0.995 on {tag}")
        del strat_x
        cal_x = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 1::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
        eval_x = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 2::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
        del imgs_128
        use_gpu = True

    stage_times = {"S1_s": round(time.monotonic() - t0, 3)}
    (out_dir / ".stage_S1_done").write_text(f"{stage_times['S1_s']}\n")

    # Persist exact float64 clean gallery features to raw_dir (14.7 MB) for 100% wire-to-Gate-C replay!
    gal_path = raw_dir / "gal_clean_fp64.npy"
    np.save(str(gal_path), np.ascontiguousarray(gal_np, dtype=np.float64))

    # 2. Scoring helpers: exact float64 GPU in production mode (~15 min total!), precomputed-dphase CPU in synthetic mode!
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)
    proto_np = gal_np.mean(axis=1)
    proto_np /= np.maximum(np.linalg.norm(proto_np, axis=-1, keepdims=True), 1e-12)
    if use_gpu:
        import torch
        gf_t = torch.from_numpy(np.ascontiguousarray(gal_np)).cuda()
        proto_t = torch.from_numpy(np.ascontiguousarray(proto_np)).cuda()
        y_t = torch.from_numpy(y_np).long().cuda()
        idx_t = torch.arange(len(y_np), device="cuda:0")

        def build_dphase_any(q_f64):
            qt = torch.from_numpy(np.ascontiguousarray(q_f64)).cuda()
            dp = (1.0 - (qt.reshape(-1, 768) @ gf_t.reshape(-1, 768).T)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
            return qt, dp, dp.min(dim=4).values

        def score_from_precomp(qt, dp, dmin, spc):
            r_sh, p_sh = cc.SPACING_SHIFTS[spc]
            vf = [torch.roll(qt, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
            sc_fa = {}
            for m in range(1, 8):
                act = np.flatnonzero(cc.M_ARR[m])
                f = vf[act[0]]
                for j in act[1:]:
                    f = f + vf[j]
                f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                sc_fa[m] = f.reshape(-1, 768) @ proto_t.T
            del vf

            def _sh(g_ov=None):
                g_sh = p_sh if g_ov is None else g_ov
                vs = [torch.roll(dp, shifts=(-r_sh[j], -p_sh[j], -g_sh[j]), dims=(0, 2, 4)) for j in range(3)]
                o = {}
                for m in range(1, 8):
                    act = np.flatnonzero(cc.M_ARR[m])
                    dm = vs[act[0]]
                    for j in act[1:]:
                        dm = dm + vs[j]
                    if len(act) > 1:
                        dm = dm / float(len(act))
                    o[m] = -dm.min(dim=4).values.reshape(-1, cc.N_OBJECTS)
                del vs
                return o

            sc_cp = _sh(None)
            sc_wp = _sh(cc.WRONG_POSE_G_SHIFT_60) if spc == "60" else sc_cp
            vi = [torch.roll(dmin, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
            sc_ip = {}
            for m in range(1, 8):
                act = np.flatnonzero(cc.M_ARR[m])
                dm = vi[act[0]]
                for j in act[1:]:
                    dm = dm + vi[j]
                if len(act) > 1:
                    dm = dm / float(len(act))
                sc_ip[m] = -dm.reshape(-1, cc.N_OBJECTS)
            del vi
            return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_wp, indep_pose=sc_ip)

        def alt_pool_any(sc_cp, b1):
            slp = []
            for ms in (4, 2, 1):
                lg = sc_cp[ms] * b1
                slp.append(lg - torch.logsumexp(lg, dim=1, keepdim=True))
            lp_d, la_d = {}, {}
            for m in range(1, 8):
                act = np.flatnonzero(cc.M_ARR[m])
                k = len(act)
                if k == 1:
                    lp_d[m] = slp[act[0]]
                    la_d[m] = slp[act[0]]
                else:
                    s_lp = slp[act[0]]
                    for j in act[1:]:
                        s_lp = s_lp + slp[j]
                    lp_d[m] = s_lp / float(k)
                    la_d[m] = torch.logsumexp(torch.stack([slp[j] for j in act], dim=0), dim=0) - math.log(float(k))
            return lp_d, la_d

        def fit_beta_any(score_list):
            from scipy.optimize import brentq
            xs = [a - a.max(dim=1, keepdim=True).values for a in score_list]
            x = torch.cat(xs, dim=0)
            ys = y_t.repeat(len(score_list))
            n = ys.shape[0]
            ii = torch.arange(n, device=x.device)
            target = float(x[ii, ys].sum().item())
            def grad(b):
                p = torch.exp(b * x)
                return float((((p * x).sum(dim=1) / p.sum(dim=1)).sum().item() - target) / n)
            def nll(b):
                lg = b * x
                return float(-(lg[ii, ys] - torch.logsumexp(lg, dim=1)).mean().item())
            g_lo = grad(cc.BETA_MIN)
            if g_lo >= 0.0:
                return (cc.BETA_MIN, True, False, g_lo, nll(cc.BETA_MIN), "BOUND_LOWER")
            g_hi = grad(cc.BETA_MAX)
            if g_hi <= 0.0:
                return (cc.BETA_MAX, False, True, g_hi, nll(cc.BETA_MAX), "BOUND_UPPER")
            b = float(brentq(grad, cc.BETA_MIN, cc.BETA_MAX, xtol=cc.BETA_XTOL, rtol=cc.BETA_RTOL))
            gb, nb = grad(b), nll(b)
            st = "FAILED_CONVERGENCE" if ((not math.isfinite(b)) or abs(gb) > cc.BETA_GRAD_TOL) else "INTERIOR_CONVERGED"
            return (b, False, False, gb, nb, st)

        def eval_scores_any(sc_dict, betas, return_frame_u=False):
            u_obj = np.zeros((cc.N_OBJECTS, 8), dtype=np.float64)
            acc_obj = np.zeros((cc.N_OBJECTS, 8), dtype=np.float64)
            acc_obj[:, 0] = 1.0 / float(cc.N_OBJECTS)
            u_fr = np.zeros((cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64) if return_frame_u else None
            for m in range(1, 8):
                b = betas[int(cc.M_ARR[m].sum())] if isinstance(betas, dict) else float(betas)
                a = sc_dict[m]
                rm = a.max(dim=1, keepdim=True).values
                im = (a == rm)
                corr = torch.where(im[idx_t, y_t], 1.0 / im.sum(dim=1).double(), 0.0)
                acc_obj[:, m] = corr.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT).mean(dim=(0, 2)).cpu().numpy()
                lg = a * b
                fv = (cc.LOG100 + (lg[idx_t, y_t] - torch.logsumexp(lg, dim=1)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)).cpu().numpy()
                if return_frame_u:
                    u_fr[:, :, :, m] = fv
                u_obj[:, m] = fv.mean(axis=(0, 2))
            return (u_obj, acc_obj, u_fr) if return_frame_u else (u_obj, acc_obj)

        def to_np(arr):
            return arr.cpu().numpy()
    else:
        def build_dphase_any(q_f64):
            dp = (1.0 - (q_f64.reshape(-1, 768) @ gal_np.reshape(-1, 768).T)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
            return q_f64, dp, dp.min(axis=4)

        def score_from_precomp(q_f64, dp, dmin, spc):
            r_sh, p_sh = cc.SPACING_SHIFTS[spc]
            vf = [q_f64 if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(q_f64, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
            sc_fa = {}
            for m in range(1, 8):
                act = np.flatnonzero(cc.M_ARR[m])
                f = vf[act[0]] if len(act) == 1 else sum(vf[j] for j in act)
                f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
                sc_fa[m] = f.reshape(-1, 768) @ proto_np.T

            if spc == "0_D":
                # Exact zero-shift identity (avoids 9x 138 MB redundant copies!)
                s0 = -dmin.reshape(-1, cc.N_OBJECTS)
                sc_cp = {m: s0 for m in range(1, 8)}
                return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_cp, indep_pose=sc_cp)

            def _sh(g_ov=None):
                g_sh = p_sh if g_ov is None else g_ov
                vs = [dp if (r_sh[j] == 0 and p_sh[j] == 0 and g_sh[j] == 0) else np.roll(dp, shift=(-r_sh[j], -p_sh[j], -g_sh[j]), axis=(0, 2, 4)) for j in range(3)]
                o = {}
                for m in range(1, 8):
                    act = np.flatnonzero(cc.M_ARR[m])
                    dm = vs[act[0]] if len(act) == 1 else (sum(vs[j] for j in act) / float(len(act)))
                    o[m] = -dm.min(axis=4).reshape(-1, cc.N_OBJECTS)
                return o
            sc_cp = _sh(None)
            sc_wp = _sh(cc.WRONG_POSE_G_SHIFT_60) if spc == "60" else sc_cp
            vi = [dmin if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(dmin, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
            sc_ip = {m: -(vi[np.flatnonzero(cc.M_ARR[m])[0]] if cc.M_ARR[m].sum() == 1 else (sum(vi[j] for j in np.flatnonzero(cc.M_ARR[m])) / float(cc.M_ARR[m].sum()))).reshape(-1, cc.N_OBJECTS) for m in range(1, 8)}
            return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_wp, indep_pose=sc_ip)

        def alt_pool_any(sc_cp, b1):
            slp = []
            for ms in (4, 2, 1):
                lg = sc_cp[ms] * b1
                mx = np.max(lg, axis=1, keepdims=True)
                slp.append(lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=1, keepdims=True))))
            lp_d, la_d = {}, {}
            for m in range(1, 8):
                act = np.flatnonzero(cc.M_ARR[m])
                k = len(act)
                if k == 1:
                    lp_d[m], la_d[m] = slp[act[0]], slp[act[0]]
                else:
                    lp_d[m] = sum(slp[j] for j in act) / float(k)
                    st = np.stack([slp[j] for j in act], axis=0)
                    mx = np.max(st, axis=0)
                    la_d[m] = mx + np.log(np.sum(np.exp(st - mx[None, :, :]), axis=0)) - math.log(float(k))
            return lp_d, la_d

        def fit_beta_any(score_list):
            return cc.fit_beta_bounded_cpu(score_list, y_np)

        def eval_scores_any(sc_dict, betas, return_frame_u=False):
            u_o, a_o = cc.eval_scores_cpu(sc_dict, betas, y_np)
            if not return_frame_u:
                return u_o, a_o
            u_fr = np.zeros((cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64)
            idx_f = np.arange(len(y_np))
            for mk in range(1, 8):
                b = betas[int(cc.M_ARR[mk].sum())] if isinstance(betas, dict) else float(betas)
                lg = sc_dict[mk] * b
                mx = np.max(lg, axis=1)
                lse = mx + np.log(np.sum(np.exp(lg - mx[:, None]), axis=1))
                u_fr[:, :, :, mk] = (cc.LOG100 + (lg[idx_f, y_np] - lse)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
            return u_o, a_o, u_fr

        def to_np(arr):
            return arr

    # 3. Run ALL 3 levels x 5 seeds x 3 spacings x 6 receivers (storing deduplicated S5 raw scores!)
    per_obj_u, per_obj_acc = {}, {}
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for rx in cc.ALL_RX:
                for cm in ("fixed_beta1", "subset_beta"):
                    for sp in ("cal", "eval"):
                        per_obj_u[(lvl, spc, rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
                        per_obj_acc[(lvl, spc, rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)

    int8_u, int8_acc = {}, {}
    for rx in ("feature_avg", "common_pose"):
        for cm in ("fixed_beta1", "subset_beta"):
            for sp in ("cal", "eval"):
                int8_u[("L2", rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
                int8_acc[("L2", rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
    int8_l2_fa_frame_u = np.zeros((len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64)

    # Pre-generate deterministic 576,000-slot paired channel traces (TRACE_SEED=280401)
    rng_tr = np.random.default_rng(cc.TRACE_SEED)
    traces_l2 = np.empty((len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, 2 * cc.TRACE_EPISODES_PER_REGIME, cc.TRACE_BURST_LEN), dtype=np.uint8)
    for e_i in (0, 1):
        sl = slice(e_i * cc.TRACE_EPISODES_PER_REGIME, (e_i + 1) * cc.TRACE_EPISODES_PER_REGIME)
        traces_l2[:, :, :, sl, :] = rng_tr.choice(8, size=(len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, cc.TRACE_EPISODES_PER_REGIME, cc.TRACE_BURST_LEN), p=cc.P_ENV[e_i]).astype(np.uint8)

    betas_rec = []
    l2_fa_singleton_eval_scores = []  # for EXACT rational Acc1 (Patch 5!)
    aux_zeroshot_u_eval = {rx: np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx in ("feature_avg", "common_pose")}
    s5_raw_manifest = {"gal_clean_fp64.npy": dict(sha256=sha256_file(gal_path), bytes=gal_path.stat().st_size)}
    int8_packet_manifest = []
    inv_stats = dict(
        max_fixed_subset_singleton_u_diff=0.0,
        max_fixed_subset_acc_diff=0.0,
        max_interior_beta_grad=0.0,
        any_failed_beta_fit=False,
        max_0D_fa_pred_diff=0,
        max_0D_fa_score_diff=0.0,
        max_0D_kappa3_err=0.0,
        min_60_wp_vs_cp_max_diff=float("inf"),
        singleton_comparisons_checked=0,
    )

    for lvl in cc.LEVELS:
        cfg = cc.DEGRADATION_LADDER[lvl]
        slot = cfg["seed_slot"]
        for si, seed in enumerate(cc.SEEDS):
            if use_gpu:
                import torch
                gen_c = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 1)
                gen_e = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 2)
                qc_np = np.stack([extract_gpu_fp32(degrade_gpu(cal_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_c)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                qe_np = np.stack([extract_gpu_fp32(degrade_gpu(eval_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_e)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                alloc_gib = float(torch.cuda.max_memory_allocated()) / (1024 ** 3)
                resv_gib = float(torch.cuda.max_memory_reserved()) / (1024 ** 3)
                check(alloc_gib <= HARD_VRAM_GIB and resv_gib <= HARD_VRAM_GIB, f"VRAM breach: {alloc_gib}/{resv_gib}")
            else:
                qc_np, qe_np = synth_q[lvl][seed]

            qc_f64, qe_f64 = qc_np.astype(np.float64), qe_np.astype(np.float64)
            qc_obj, dp_c, dmin_c = build_dphase_any(qc_f64)
            qe_obj, dp_e, dmin_e = build_dphase_any(qe_f64)

            for spc in cc.SPACINGS:
                sc_cal = score_from_precomp(qc_obj, dp_c, dmin_c, spc)
                sc_eval = score_from_precomp(qe_obj, dp_e, dmin_e, spc)

                if spc == "60":
                    wp_diff = float(np.max(np.abs(to_np(sc_eval["wrong_pose"][7]) - to_np(sc_eval["common_pose"][7]))))
                    check(wp_diff > 1e-3, f"wrong_pose misalignment fail: {wp_diff}")
                    inv_stats["min_60_wp_vs_cp_max_diff"] = min(inv_stats["min_60_wp_vs_cp_max_diff"], wp_diff)

                # Save deduplicated lossless S5 raw cal & eval scores for ALL 3 levels x ALL 3 spacings x ALL 5 seeds (Patch 15!)
                rf_name = f"raw_scores_{lvl}_{spc}_seed{seed}.npz"
                save_d = {}
                for spn, scd in (("cal", sc_cal), ("eval", sc_eval)):
                    for rx_s in cc.BASE_RX:
                        for mk in range(1, 8):
                            if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                continue
                            if spc != "60" and rx_s == "wrong_pose":
                                continue
                            if spc == "0_D" and rx_s == "indep_pose":
                                continue
                            save_d[f"{spn}__{rx_s}__m{mk}"] = to_np(scd[rx_s][mk])
                rf_path = raw_dir / rf_name
                np.savez(str(rf_path), **save_d)
                s5_raw_manifest[rf_name] = dict(sha256=sha256_file(rf_path), bytes=rf_path.stat().st_size)

                if lvl == "L2" and spc == "60":
                    for mk in (1, 2, 4):
                        l2_fa_singleton_eval_scores.append(to_np(sc_eval["feature_avg"][mk]))
                    # Auxiliary zero-shot CALIB parameter transport (Patch 10!)
                    tr_b = transport["auxiliary_zero_shot_transport_params"]["betas_l2_60_subset_beta"]
                    for rx_tr in ("feature_avg", "common_pose"):
                        bm_tr = {int(k): float(v) for k, v in tr_b[rx_tr][str(seed)].items()}
                        u_tr, _ = eval_scores_any(sc_eval[rx_tr], bm_tr)
                        aux_zeroshot_u_eval[rx_tr][si] = u_tr

                b1_g24 = None
                for rx in cc.BASE_RX:
                    b1_i = fit_beta_any([sc_cal[rx][m] for m in (1, 2, 4)])
                    b2_i = fit_beta_any([sc_cal[rx][m] for m in (3, 5, 6)])
                    b3_i = fit_beta_any([sc_cal[rx][7]])
                    if rx == "common_pose":
                        b1_g24 = b1_i[0]
                    elif rx in ("wrong_pose", "indep_pose"):
                        check(abs(b1_i[0] - b1_g24) <= 1e-11, f"Singleton beta mismatch {rx}")
                    for bi in (b1_i, b2_i, b3_i):
                        if bi[5] == "FAILED_CONVERGENCE":
                            inv_stats["any_failed_beta_fit"] = True
                        if bi[5] == "INTERIOR_CONVERGED":
                            inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], abs(bi[3]))

                    b1 = b1_i[0]
                    bf = {1: b1, 2: b1, 3: b1}
                    bs = {1: b1, 2: b2_i[0], 3: b3_i[0]}
                    betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=3 * len(y_np), beta=b1, underlying_beta1=b1, hit_lower_bound=b1_i[1], hit_upper_bound=b1_i[2], grad_at_beta=b1_i[3], cal_nll=b1_i[4], status=b1_i[5]))
                    for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), b1_i), (2, "3,5,6", 3 * len(y_np), b2_i), (3, "7", len(y_np), b3_i)):
                        betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))

                    uc_f, ac_f = eval_scores_any(sc_cal[rx], bf)
                    ue_f, ae_f = eval_scores_any(sc_eval[rx], bf)
                    uc_s, ac_s = eval_scores_any(sc_cal[rx], bs)
                    ue_s, ae_s = eval_scores_any(sc_eval[rx], bs)

                    du = max(float(np.max(np.abs(uc_f[:, [1, 2, 4]] - uc_s[:, [1, 2, 4]]))), float(np.max(np.abs(ue_f[:, [1, 2, 4]] - ue_s[:, [1, 2, 4]]))))
                    da = max(float(np.max(np.abs(ac_f - ac_s))), float(np.max(np.abs(ae_f - ae_s))))
                    check(du <= 1e-12 and da == 0.0, f"Singleton invariant breach {lvl}/{seed}/{spc}/{rx}: du={du}, da={da}")
                    inv_stats["max_fixed_subset_singleton_u_diff"] = max(inv_stats["max_fixed_subset_singleton_u_diff"], du)
                    inv_stats["max_fixed_subset_acc_diff"] = max(inv_stats["max_fixed_subset_acc_diff"], da)
                    inv_stats["singleton_comparisons_checked"] += 600

                    if spc == "0_D":
                        if rx == "feature_avg":
                            ref_arr = to_np(sc_eval[rx][4])
                            ref_p = np.argmax(ref_arr * b1, axis=1)
                            for mk in range(1, 8):
                                m_arr = to_np(sc_eval[rx][mk])
                                inv_stats["max_0D_fa_pred_diff"] = max(inv_stats["max_0D_fa_pred_diff"], int(np.sum(np.argmax(m_arr * b1, axis=1) != ref_p)))
                                inv_stats["max_0D_fa_score_diff"] = max(inv_stats["max_0D_fa_score_diff"], float(np.max(np.abs(m_arr - ref_arr))))
                            check(inv_stats["max_0D_fa_pred_diff"] == 0 and inv_stats["max_0D_fa_score_diff"] <= 1e-13, "0_D idempotence fail")
                        mf = ue_f.mean(axis=0)
                        k3_0d = float((mf / mf[[1, 2, 4]].mean()) @ cc.SIGNS)
                        inv_stats["max_0D_kappa3_err"] = max(inv_stats["max_0D_kappa3_err"], abs(k3_0d - 1.0))
                        check(abs(k3_0d - 1.0) <= 1e-10, f"0_D kappa3 != 1.0: {k3_0d}")

                    per_obj_u[(lvl, spc, rx, "fixed_beta1", "cal")][si] = uc_f
                    per_obj_acc[(lvl, spc, rx, "fixed_beta1", "cal")][si] = ac_f
                    per_obj_u[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ue_f
                    per_obj_acc[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ae_f
                    per_obj_u[(lvl, spc, rx, "subset_beta", "cal")][si] = uc_s
                    per_obj_acc[(lvl, spc, rx, "subset_beta", "cal")][si] = ac_s
                    per_obj_u[(lvl, spc, rx, "subset_beta", "eval")][si] = ue_s
                    per_obj_acc[(lvl, spc, rx, "subset_beta", "eval")][si] = ae_s

                # Alternative pooling receivers across ALL 3 spacings (complete 6-rx factorial, Patch 4!)
                sc_c_lp, sc_c_la = alt_pool_any(sc_cal["common_pose"], b1_g24)
                sc_e_lp, sc_e_la = alt_pool_any(sc_eval["common_pose"], b1_g24)
                for rx_a, scc_a, sce_a in (("log_opinion_pool", sc_c_lp, sc_e_lp), ("late_probability", sc_c_la, sc_e_la)):
                    g1 = fit_beta_any([scc_a[m] for m in (1, 2, 4)])
                    g2 = fit_beta_any([scc_a[m] for m in (3, 5, 6)])
                    g3 = fit_beta_any([scc_a[7]])
                    for bi in (g1, g2, g3):
                        if bi[5] == "FAILED_CONVERGENCE":
                            inv_stats["any_failed_beta_fit"] = True
                        if bi[5] == "INTERIOR_CONVERGED":
                            inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], abs(bi[3]))
                    a1 = to_np(scc_a[4])
                    mx1 = np.max(a1, axis=1, keepdims=True)
                    p1 = np.exp(a1 - mx1)
                    p1 /= p1.sum(axis=1, keepdims=True)
                    ii_a = np.arange(len(y_np))
                    g_at_1 = float(np.mean(np.sum(p1 * a1, axis=1) - a1[ii_a, y_np]))
                    nll_at_1 = float(-np.mean(a1[ii_a, y_np] - (mx1[:, 0] + np.log(np.sum(np.exp(a1 - mx1), axis=1)))))
                    betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=3 * len(y_np), beta=1.0, underlying_beta1=b1_g24, hit_lower_bound=False, hit_upper_bound=False, grad_at_beta=g_at_1, cal_nll=nll_at_1, status="FIXED_OUTER_GAMMA_1"))
                    for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), g1), (2, "3,5,6", 3 * len(y_np), g2), (3, "7", len(y_np), g3)):
                        betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1_g24, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
                    for cm_a, bmap_a in (("fixed_beta1", {1: 1.0, 2: 1.0, 3: 1.0}), ("subset_beta", {1: g1[0], 2: g2[0], 3: g3[0]})):
                        uca, aca = eval_scores_any(scc_a, bmap_a)
                        uea, aea = eval_scores_any(sce_a, bmap_a)
                        per_obj_u[(lvl, spc, rx_a, cm_a, "cal")][si] = uca
                        per_obj_acc[(lvl, spc, rx_a, cm_a, "cal")][si] = aca
                        per_obj_u[(lvl, spc, rx_a, cm_a, "eval")][si] = uea
                        per_obj_acc[(lvl, spc, rx_a, cm_a, "eval")][si] = aea
                del sc_cal, sc_eval, sc_c_lp, sc_c_la, sc_e_lp, sc_e_la
            del qc_obj, dp_c, dmin_c, qe_obj, dp_e, dmin_e

            # L2 Real Framed INT8 Packet Serialization (persisted to raw_dir for standalone byte replay, Patch 8 & 15!)
            if lvl == "L2":
                cal_f32 = np.ascontiguousarray(qc_np.reshape(-1, 768), dtype=np.float32)
                ev_f32 = np.ascontiguousarray(qe_np.reshape(-1, 768), dtype=np.float32)
                x8_lo = np.quantile(cal_f32.astype(np.float64), 0.001, axis=0, keepdims=True).astype(np.float32)
                x8_hi = np.quantile(cal_f32.astype(np.float64), 0.999, axis=0, keepdims=True).astype(np.float32)
                meta_bytes = x8_lo.tobytes() + x8_hi.tobytes()
                check(len(meta_bytes) == 6144, "INT8 meta != 6144 B")
                x8_lo_u = np.frombuffer(meta_bytes[:3072], dtype=np.float32).reshape(1, 768).copy()
                x8_hi_u = np.frombuffer(meta_bytes[3072:], dtype=np.float32).reshape(1, 768).copy()
                x8_span_u = np.maximum(x8_hi_u - x8_lo_u, np.float32(1e-8))

                i8_rec = {}
                pkt_hashes = {}
                for spn, arr_f32 in (("cal", cal_f32), ("eval", ev_f32)):
                    q_u8 = np.clip(np.round((arr_f32 - x8_lo_u) / x8_span_u * 255.0), 0.0, 255.0).astype(np.uint8)
                    wire = cc.serialize_int8_packets_wire(q_u8)
                    wire_path = raw_dir / f"int8_l2_seed{seed}_{spn}.wire.bin"
                    wire_path.write_bytes(wire)
                    pkt_hashes[spn] = dict(file=wire_path.name, sha256=sha256_file(wire_path), bytes=len(wire))
                    q_dec = cc.decode_int8_packets_wire(wire, q_u8.shape[0])
                    check(np.array_equal(q_dec, q_u8), "INT8 wire decode mismatch")
                    xr = (q_dec.astype(np.float64) / 255.0) * x8_span_u.astype(np.float64) + x8_lo_u.astype(np.float64)
                    xr /= np.maximum(np.linalg.norm(xr, axis=-1, keepdims=True), 1e-12)
                    i8_rec[spn] = xr.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768)

                meta_path = raw_dir / f"int8_l2_seed{seed}_meta.bin"
                meta_path.write_bytes(meta_bytes)
                int8_packet_manifest.append(dict(seed=seed, meta_file=meta_path.name, meta_sha256=sha256_file(meta_path), meta_bytes=len(meta_bytes), packets=pkt_hashes))

                ic_obj, idp_c, idm_c = build_dphase_any(i8_rec["cal"])
                ie_obj, idp_e, idm_e = build_dphase_any(i8_rec["eval"])
                sc_i8_c = score_from_precomp(ic_obj, idp_c, idm_c, "60")
                sc_i8_e = score_from_precomp(ie_obj, idp_e, idm_e, "60")
                # Persist L2 INT8 raw cal & eval scores for complete wire-to-Gate-C replay (Patch 8 & 15!)
                rf_i8_name = f"raw_scores_L2_INT8_60_seed{seed}.npz"
                save_i8 = {}
                for spn_i, scd_i in (("cal", sc_i8_c), ("eval", sc_i8_e)):
                    for rx_i in ("feature_avg", "common_pose"):
                        for mk in range(1, 8):
                            save_i8[f"{spn_i}__{rx_i}__m{mk}"] = to_np(scd_i[rx_i][mk])
                rf_i8_path = raw_dir / rf_i8_name
                np.savez(str(rf_i8_path), **save_i8)
                s5_raw_manifest[rf_i8_name] = dict(sha256=sha256_file(rf_i8_path), bytes=rf_i8_path.stat().st_size)

                for rx_i in ("feature_avg", "common_pose"):
                    b1i = fit_beta_any([sc_i8_c[rx_i][m] for m in (1, 2, 4)])
                    b2i = fit_beta_any([sc_i8_c[rx_i][m] for m in (3, 5, 6)])
                    b3i = fit_beta_any([sc_i8_c[rx_i][7]])
                    for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), b1i), (2, "3,5,6", 3 * len(y_np), b2i), (3, "7", len(y_np), b3i)):
                        betas_rec.append(dict(scope="codec_int8", level="L2", seed=seed, spacing="60", receiver=rx_i, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1i[0], hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
                    for cm_i, bmap_i in (("fixed_beta1", {1: b1i[0], 2: b1i[0], 3: b1i[0]}), ("subset_beta", {1: b1i[0], 2: b2i[0], 3: b3i[0]})):
                        uci, aci = eval_scores_any(sc_i8_c[rx_i], bmap_i)
                        if rx_i == "feature_avg" and cm_i == "subset_beta":
                            uei, aei, ufi = eval_scores_any(sc_i8_e[rx_i], bmap_i, return_frame_u=True)
                            int8_l2_fa_frame_u[si] = ufi
                        else:
                            uei, aei = eval_scores_any(sc_i8_e[rx_i], bmap_i)
                        int8_u[("L2", rx_i, cm_i, "cal")][si] = uci
                        int8_acc[("L2", rx_i, cm_i, "cal")][si] = aci
                        int8_u[("L2", rx_i, cm_i, "eval")][si] = uei
                        int8_acc[("L2", rx_i, cm_i, "eval")][si] = aei
                del ic_obj, idp_c, idm_c, ie_obj, idp_e, idm_e, sc_i8_c, sc_i8_e

        if lvl == "L2":
            stage_times["S2_s"] = round(time.monotonic() - t0, 3)
            (out_dir / ".stage_S2_done").write_text(f"{stage_times['S2_s']}\n")
    stage_times["S3_s"] = round(time.monotonic() - t0, 3)
    (out_dir / ".stage_S3_done").write_text(f"{stage_times['S3_s']}\n")

    # 4. Exact Rational Optical Eligibility (Patch 5) & Immutable Calibration-Policy Freeze Receipt (Patch 10!)
    acc1_l2_frac = cc.exact_fractional_acc1_from_scores(l2_fa_singleton_eval_scores, y_np)
    optical_elig = cc.check_optical_eligibility(acc1_l2_frac)

    h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
    h16 = h_tables[16]
    boot_w, boot_idx_i32, boot_idx_sha = cc.build_r28_bootstrap_matrix()
    np.save(str(raw_dir / "bootstrap_indices_int32.npy"), np.ascontiguousarray(boot_idx_i32, dtype="<i4"))
    s5_raw_manifest["bootstrap_indices_int32.npy"] = dict(sha256=sha256_file(raw_dir / "bootstrap_indices_int32.npy"), raw_bytes_sha256=boot_idx_sha)

    # Freeze ALL calibration-derived policies BEFORE any eval-side policy scoring!
    cal_fa_l2 = per_obj_u[("L2", "60", "feature_avg", "subset_beta", "cal")]
    cal_cp_l2 = per_obj_u[("L2", "60", "common_pose", "subset_beta", "cal")]
    cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
    refit_mask_l2 = (cal_cp_l2.mean(axis=(0, 1)) >= cal_fa_l2.mean(axis=(0, 1)))
    fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean()), 0.23, "110")
    fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
    r_t1_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t1)
    r_t2_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t2)

    cal_freeze = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        mono_s=round(time.monotonic() - t0, 6),
        note="Calibration-only policies frozen and hashed BEFORE any eval-side policy scoring (Patch 10).",
        eval_views_touched_for_policy_construction=False,
        frozen_route_from_calib=cc.FROZEN_ROUTE_STR,
        confirm_cal_refit_route_aux="".join("C" if refit_mask_l2[m] else "F" for m in range(1, 8)),
        track1_primary_cal_dc=(cc.P_ENV @ fc_t1).tolist(),
        track1_primary_rates={k: r_t1_cal[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
        track2_primary_cal_dc=(cc.P_ENV @ fc_t2).tolist(),
        track2_primary_rates={k: r_t2_cal[k].tolist() for k in ("full", "six", "shuf", "d", "rep5", "static")},
    )
    cal_freeze_path = out_dir / "calibration_policy_freeze_receipt.json"
    cal_freeze_path.write_text(json.dumps(cal_freeze, indent=2, sort_keys=True) + "\n")

    # 5. Evaluate ALL Track 1 Gates (A, B, C), Interleaver (576,000 slots), H=4/8/16, Track 2, Exact-M1, Aux Transport!
    gates = {"gate_a": {}, "gate_b": {}, "gate_c": {}, "horizon_scaling": {}}
    decomp_rows = []
    for lvl in cc.LEVELS:
        u_lvl_ev = {(spc, rx, cm): per_obj_u[(lvl, spc, rx, cm, "eval")] for spc in cc.SPACINGS for rx in cc.BASE_RX for cm in ("fixed_beta1", "subset_beta")}
        gb = cc.evaluate_track1_gate_b(u_lvl_ev, boot_w)
        gates["gate_b"][lvl] = gb
        decomp_rows.append(dict(
            level=lvl, max_nonpos_u1_boot=gb["max_nonpos_u1_boot"],
            T=gb["T"], T_ci95_lo=gb["T_ci95"][0], T_ci95_hi=gb["T_ci95"][1],
            R_ord=gb["R"], R_ci95_lo=gb["R_ci95"][0], R_ci95_hi=gb["R_ci95"][1],
            A_ord=gb["A"], A_ci95_lo=gb["A_ci95"][0], A_ci95_hi=gb["A_ci95"][1],
            B_ord=gb["B"], B_ci95_lo=gb["B_ci95"][0], B_ci95_hi=gb["B_ci95"][1],
            R_rev=gb["R_prime"], R_rev_ci95_lo=gb["R_prime_ci95"][0], R_rev_ci95_hi=gb["R_prime_ci95"][1],
            A_rev=gb["A_prime"], A_rev_ci95_lo=gb["A_prime_ci95"][0], A_rev_ci95_hi=gb["A_prime_ci95"][1],
            B_rev=gb["B_prime"], B_rev_ci95_lo=gb["B_prime_ci95"][0], B_rev_ci95_hi=gb["B_prime_ci95"][1],
            J_interaction=gb["J"], J_ci95_lo=gb["J_ci95"][0], J_ci95_hi=gb["J_ci95"][1],
            abs_sup_FA_minus_C1=gb["abs_sup"], abs_sup_ci95_lo=gb["abs_sup_ci95"][0], abs_sup_ci95_hi=gb["abs_sup_ci95"][1],
            T_0D=gb["T_0D"], T_0I=gb["T_0I"],
            T_60_minus_T_0D=gb["T_60_minus_T_0D"], T_60_minus_T_0D_ci95_lo=gb["T_60_minus_T_0D_ci95"][0], T_60_minus_T_0D_ci95_hi=gb["T_60_minus_T_0D_ci95"][1],
            T_60_minus_T_0I=gb["T_60_minus_T_0I"], T_60_minus_T_0I_ci95_lo=gb["T_60_minus_T_0I_ci95"][0], T_60_minus_T_0I_ci95_hi=gb["T_60_minus_T_0I_ci95"][1],
            telescoping_err=gb["telescoping_err"], gate_b_class=gb["classification"],
        ))
        gates["gate_a"][lvl] = {
            "r28_locked_fa_w023": cc.evaluate_track1_gate_a(per_obj_u[(lvl, "60", "feature_avg", "subset_beta", "cal")], per_obj_u[(lvl, "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.23, "110"),
            "fa_w020": cc.evaluate_track1_gate_a(per_obj_u[(lvl, "60", "feature_avg", "subset_beta", "cal")], per_obj_u[(lvl, "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.20, "110"),
        }
    ev_sr_l2_m = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")], per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")]).mean(axis=(0, 1))
    fe_h_t2, _ = cc.action_diffs(ev_sr_l2_m, 0.20, "110")
    de_h_t2 = cc.P_ENV @ fe_h_t2
    ev_fa_l2_m = per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=(0, 1))
    u1_fa_l2 = float(ev_fa_l2_m[[1, 2, 4]].mean())
    fe_h_t1, _ = cc.action_diffs(ev_fa_l2_m / u1_fa_l2, 0.23, "110") if u1_fa_l2 > cc.DENOM_TOL else (np.zeros(8), np.zeros(8))
    de_h_t1 = cc.P_ENV @ fe_h_t1
    for h_val in cc.HORIZONS:
        ht = h_tables[h_val]
        rh_t1 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t1)
        rh_t2 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t2)
        t2_fs_h = float(((rh_t2["full"] - rh_t2["static"]) * de_h_t2).mean())
        t2_ds_h = float(((rh_t2["d"] - rh_t2["static"]) * de_h_t2).mean())
        gates["horizon_scaling"][f"H{h_val}"] = dict(
            count_vectors=ht["count_vectors"], six_states=ht["six_states"], full_lr_states=ht["full_lr_states"],
            full_state_id_acc=ht["full_state_id_acc"], six_state_id_acc=ht["six_state_id_acc"], d_state_id_acc=ht["d_state_id_acc"],
            l2_track1_fa_w023_F_minus_S_norm=float(((rh_t1["full"] - rh_t1["six"]) * de_h_t1).mean()),
            l2_track2_sr_w020_Full_minus_Static_nat=t2_fs_h,
            l2_track2_sr_w020_Full_minus_Six_nat=float(((rh_t2["full"] - rh_t2["six"]) * de_h_t2).mean()),
            l2_track2_sr_w020_D_minus_Static_nat=t2_ds_h,
            l2_track2_sr_w020_D_over_Full=(t2_ds_h / t2_fs_h) if t2_fs_h > cc.DENOM_TOL else None,
        )

    # Gate C codec (matched FP32-decision fidelity + INT8-calibrated Full-Six) + 576k paired interleaver
    gates["gate_c"]["r28_locked_fa_w023"] = cc.evaluate_track1_gate_c_codec(
        int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=0),
        int8_u[("L2", "feature_avg", "subset_beta", "eval")].mean(axis=0),
        per_obj_u[("L2", "60", "feature_avg", "subset_beta", "cal")].mean(axis=0),
        per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=0),
        h16, boot_w, 0.23, "110",
    )
    s_i = np.arange(len(cc.SEEDS))[:, None, None, None, None]
    r_i = np.arange(cc.N_REAL)[None, :, None, None, None]
    o_i = np.arange(cc.N_OBJECTS)[None, None, :, None, None]
    t_a = np.arange(cc.TRACE_BURST_LEN)[None, None, None, None, :]
    t_in = np.arange(cc.TRACE_BURST_LEN - 1)[None, None, None, None, :]
    u_unc_obj = int8_l2_fa_frame_u[s_i, r_i, o_i, t_a, traces_l2].mean(axis=(0, 1, 3, 4))
    m_int = (traces_l2[:, :, :, :, :-1] & 6) | (traces_l2[:, :, :, :, 1:] & 1)
    u_int_obj = int8_l2_fa_frame_u[s_i, r_i, o_i, t_in, m_int].sum(axis=4).mean(axis=(0, 1, 3)) / float(cc.TRACE_BURST_LEN)
    u1_i8_obj = int8_u[("L2", "feature_avg", "subset_beta", "eval")].mean(axis=0)[:, [1, 2, 4]].mean(axis=1)
    lam_pt = float((u_int_obj.mean() - u_unc_obj.mean()) / u1_i8_obj.mean())
    lam_ci = cc.ci95_linear(((boot_w @ u_int_obj) - (boot_w @ u_unc_obj)) / (boot_w @ u1_i8_obj))
    inter_verdict = "INTERLEAVING_SUPPORTED" if (lam_pt >= 0.001 and lam_ci[0] > cc.STRICT_TOL) else ("INTERLEAVING_HARMFUL" if lam_ci[1] < -cc.STRICT_TOL else "INTERLEAVING_UNRESOLVED")
    gates["gate_c"]["l2_interleaver_1blk"] = dict(
        total_paired_slots=int(traces_l2.size), wire_bits_per_24slot_burst=72 * (cc.PKT_HEADER_BYTES + 768) * 8,
        U_uncoded_int8=float(u_unc_obj.mean() / u1_i8_obj.mean()),
        U_interleaved_int8=float(u_int_obj.mean() / u1_i8_obj.mean()),
        lambda_lat_star=lam_pt, lambda_lat_star_ci95=lam_ci, verdict=inter_verdict,
        rs31_analytical_only_disclosure=f"RS(3,1) is analytical-only excluding inter-camera cooperation/sync bandwidth; inherited padding reconciled = {cc.RS31_INHERITED_PAD_BITS} bits.",
    )
    tr_path = raw_dir / "l2_int8_interleaver_traces.npz"
    np.savez_compressed(str(tr_path), frame_u=int8_l2_fa_frame_u, traces=traces_l2)
    s5_raw_manifest[tr_path.name] = dict(sha256=sha256_file(tr_path), bytes=tr_path.stat().st_size)

    # Track 2 Primary (T2-P1..T2-P4) + Complete 270-row Two-Axis CSV + Auxiliary Zero-Shot Transport
    track2 = cc.evaluate_track2_all_gates(
        cal_fa_l2, per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")],
        cal_cp_l2, per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")],
        gates["gate_b"]["L2"], inv_stats["max_fixed_subset_singleton_u_diff"], h16, boot_w,
    )
    # Auxiliary zero-shot transport diagnostic (strictly non-gating, Patch 10!)
    zs_ev_sr = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], aux_zeroshot_u_eval["common_pose"], aux_zeroshot_u_eval["feature_avg"]).mean(axis=0)
    zs_dc_cal = np.array(transport["auxiliary_zero_shot_transport_params"]["cal_dc_strong_rx_w020_pair110"], dtype=np.float64)
    zs_rates = cc.exact_policy_rates(h16, zs_dc_cal)
    zs_fe, zs_aab = cc.action_diffs(zs_ev_sr.mean(axis=0), 0.20, "110")
    zs_de = cc.P_ENV @ zs_fe
    aux_zeroshot_diag = dict(
        status="AUXILIARY_NON_GATING",
        Full_minus_Static_nat=float(((zs_rates["full"] - zs_rates["static"]) * zs_de).mean()),
        Full_minus_Six_nat=float(((zs_rates["full"] - zs_rates["six"]) * zs_de).mean()),
        D_minus_Static_nat=float(((zs_rates["d"] - zs_rates["static"]) * zs_de).mean()),
    )

    # Complete 270-row Two-Axis CSV (deterministic tolerance-aware pair selection, all 3 pairs explicit!)
    twoaxis_rows = []
    for lvl in cc.LEVELS:
        for cm in ("subset_beta", "fixed_beta1"):
            cfa = per_obj_u[(lvl, "60", "feature_avg", cm, "cal")].mean(axis=0)
            efa = per_obj_u[(lvl, "60", "feature_avg", cm, "eval")].mean(axis=0)
            ccp = per_obj_u[(lvl, "60", "common_pose", cm, "cal")].mean(axis=0)
            ecp = per_obj_u[(lvl, "60", "common_pose", cm, "eval")].mean(axis=0)
            rmask = cc.FROZEN_ROUTE_BOOL8 if (lvl == "L2" and cm == "subset_beta") else (ccp.mean(axis=0) >= cfa.mean(axis=0))
            pmask_sr = "".join("C" if rmask[m] else "F" for m in range(1, 8))
            csr, esr = np.where(rmask[None, :], ccp, cfa), np.where(rmask[None, :], ecp, efa)
            for rxn, cs, es, pm in (("feature_avg", cfa, efa, "FFFFFFF"), ("common_pose", ccp, ecp, "CCCCCCC"), ("strong_rx_fa_cp", csr, esr, pmask_sr)):
                cm_m, ev_m = cs.mean(axis=0), es.mean(axis=0)
                u1_e = float(ev_m[[1, 2, 4]].mean())
                best_pl = cc.select_cal_opt_pair_deterministic(cm_m)
                b_raw = boot_w @ es
                for pl in cc.PAIR_PRIORITY:
                    rtc = cc.compute_switching_roots(cm_m, pl)
                    rte = cc.compute_switching_roots(ev_m, pl)
                    for wv in cc.W_EVAL_LIST:
                        fc, _ = cc.action_diffs(cm_m, wv, pl)
                        fe, aab_e = cc.action_diffs(ev_m, wv, pl)
                        dc, de, base_e = cc.P_ENV @ fc, cc.P_ENV @ fe, cc.P_ENV @ aab_e
                        rr = cc.exact_policy_rates(h16, dc)
                        u_st = float((base_e + rr["static"] * de).mean())
                        u_six = float((base_e + rr["six"] * de).mean())
                        u_d = float((base_e + rr["d"] * de).mean())
                        u_fl = float((base_e + rr["full"] * de).mean())
                        u_r5 = float((base_e + rr["rep5"] * de).mean())
                        b_f, _ = cc.action_diffs(b_raw, wv, pl)
                        b_de = b_f @ cc.P_ENV.T
                        b_fl_st = ((rr["full"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_d_st = ((rr["d"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_fl_six = ((rr["full"] - rr["six"])[None, :] * b_de).mean(axis=1)
                        ci_fl = cc.ci95_linear(b_fl_st)
                        ci_fs = cc.ci95_linear(b_fl_six)
                        ci_ni = cc.ci95_linear(b_d_st - 0.95 * b_fl_st)
                        fl_st = u_fl - u_st
                        d_st = u_d - u_st
                        twoaxis_rows.append(dict(
                            level=lvl, cal_mode=cm, receiver=rxn, pick_mask=pm, pair_chosen=pl,
                            is_cal_opt_pair=(pl == best_pl), w=wv, u1_nat=u1_e,
                            w_lo_cal=rtc["w_lo"], w_hi_cal=rtc["w_hi"], w_lo_eval=rte["w_lo"], w_hi_eval=rte["w_hi"],
                            U_static_nat=u_st, Six_minus_Static_nat=u_six - u_st,
                            D_minus_Static_nat=d_st, Full_minus_Static_nat=fl_st,
                            Full_ci95_lo=ci_fl[0], Full_ci95_hi=ci_fl[1],
                            Full_minus_Six_nat=u_fl - u_six, Full_minus_Six_ci95_lo=ci_fs[0], Full_minus_Six_ci95_hi=ci_fs[1],
                            D_ni95_margin_nat=d_st - 0.95 * fl_st, D_ni95_ci95_lo=ci_ni[0], D_ni95_ci95_hi=ci_ni[1],
                            D_rep5_eps20_nat=u_r5 - u_st,
                            D_over_Full=(d_st / fl_st) if fl_st > cc.DENOM_TOL else None,
                        ))

    # 6. Master Precedence-Ordered Decision Function (Patch 13) + Unexpected Non-Finite Guard
    exec_reasons = []
    if inv_stats["any_failed_beta_fit"]:
        exec_reasons.append("BETA_FIT_FAILED")
    if inv_stats["max_fixed_subset_singleton_u_diff"] > 1e-12:
        exec_reasons.append("SINGLETON_INVARIANT_BREACH")
    if gates["gate_b"]["L2"]["max_nonpos_u1_boot"] > 0:
        exec_reasons.append("L2_NONPOS_U1_BOOT")
    nonfin_hits = cc.find_unexpected_nonfinite({"gates": gates, "track2": track2, "aux": aux_zeroshot_diag, "twoaxis": twoaxis_rows, "decomp": decomp_rows})
    if nonfin_hits:
        exec_reasons.append(f"UNEXPECTED_NONFINITE_{len(nonfin_hits)}")
    master_decision = cc.evaluate_master_decision(
        custody_and_resource_ok=True, custody_reasons=[],
        execution_integrity_ok=(len(exec_reasons) == 0), execution_reasons=exec_reasons,
        optical_elig=optical_elig,
        track1_gate_a=gates["gate_a"]["L2"]["r28_locked_fa_w023"],
        track1_gate_b=gates["gate_b"]["L2"],
        track1_gate_c_codec=gates["gate_c"]["r28_locked_fa_w023"],
        interleaver_verdict=inter_verdict,
        track2_result=track2,
    )
    stage_times["S4_s"] = round(time.monotonic() - t0, 3)
    (out_dir / ".stage_S4_done").write_text(f"{stage_times['S4_s']}\n")

    # 7. Save ALL Public & S5 Artifacts + Run Standalone Disk Replayer (Patch 15!)
    npz_60, npz_ctrl = {}, {}
    for (lvl, spc, rx, cm, sp), arr in per_obj_u.items():
        if spc == "60":
            npz_60[f"u__{lvl}__{rx}__{cm}__{sp}"] = arr
            npz_60[f"a__{lvl}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, spc, rx, cm, sp)]
        else:
            npz_ctrl[f"u__{lvl}__{spc}__{rx}__{cm}__{sp}"] = arr
            npz_ctrl[f"a__{lvl}__{spc}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, spc, rx, cm, sp)]
    for (lvl, rx, cm, sp), arr in int8_u.items():
        npz_60[f"int8_u__{lvl}__{rx}__{cm}__{sp}"] = arr
        npz_60[f"int8_a__{lvl}__{rx}__{cm}__{sp}"] = int8_acc[(lvl, rx, cm, sp)]
    npz_60["int8_l2_interleaver_u_unc_obj"] = u_unc_obj
    npz_60["int8_l2_interleaver_u_int_obj"] = u_int_obj
    np.savez_compressed(str(out_dir / "confirm_spacing60_per_object.npz"), **npz_60)
    np.savez_compressed(str(out_dir / "confirm_controls_0D_0I_per_object.npz"), **npz_ctrl)

    write_csv(out_dir / "confirm_betas.csv", betas_rec)
    write_csv(out_dir / "confirm_twoaxis.csv", twoaxis_rows)
    write_csv(out_dir / "confirm_decomp.csv", decomp_rows)
    (out_dir / "confirm_gates_and_tracks.json").write_text(json.dumps(dict(
        optical_eligibility=optical_elig, gates=gates, track2=track2,
        aux_zeroshot_transport=aux_zeroshot_diag, exact_m1_diagnostic=dict(gate_a=gates["gate_a"]["M1"], gate_b=gates["gate_b"]["M1"]),
        master_decision=master_decision,
    ), indent=2) + "\n")

    summary = dict(
        mode=("SYNTHETIC_QUALIFICATION" if args.synthetic_mode else "PRODUCTION_ALOI_CONFIRM"),
        stage_times_s=stage_times,
        runtime_and_model_digests=runtime_digests,
        parity_64_object_view_pairs=PARITY_64_PAIRS,
        clean_gallery_hf_parity=dict(min_cos=float(gal_parity_cos.min()), mean_cos=float(gal_parity_cos.mean())),
        degraded_hf_vs_gpu_fp32_parity=deg_parity,
        invariants_verified=inv_stats,
        optical_eligibility=optical_elig,
        master_decision=master_decision,
        s5_raw_manifest=s5_raw_manifest,
        int8_packet_manifest=int8_packet_manifest,
        r26_administrative_disclosures=dict(
            cooperative_rs31="Analytical upper bound only; excludes inter-camera payload exchange, sync, and latency.",
            historical_r25_probe="R25 83.83% L1 probe receipt remains unavailable; R26 84.54% is a separately charged replacement (0.71 pp diff).",
        ),
    )
    (out_dir / "confirm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # External non-self-embedding SHA-256 ledger over finalized artifacts
    led_files = [
        "calibration_policy_freeze_receipt.json", "confirm_spacing60_per_object.npz",
        "confirm_controls_0D_0I_per_object.npz", "confirm_betas.csv", "confirm_twoaxis.csv",
        "confirm_decomp.csv", "confirm_gates_and_tracks.json", "confirm_summary.json",
    ]
    ledger = {fn: dict(bytes=(out_dir / fn).stat().st_size, sha256=sha256_file(out_dir / fn)) for fn in led_files}
    (out_dir / "sha256_ledger.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")

    # S5 Standalone Fresh Disk Replay Verification (Patch 15!)
    if not args.skip_inline_replay:
        rep_cmd = [sys.executable, "-B", str(CODE_DIR / "replay_r47_confirm.py"), "--run-dir", str(out_dir), "--raw-dir", str(raw_dir)]
        subprocess.run(rep_cmd, check=True)
    stage_times["S5_total_s"] = round(time.monotonic() - t0, 3)
    print(f"[RUN_CONFIRM] DONE in {stage_times['S5_total_s']:.2f}s | overall={master_decision['overall_status']} | T1={master_decision['track1_verdict']} | T2={master_decision['track2_verdict']}", flush=True)


if __name__ == "__main__":
    main()
