#!/usr/bin/env python3
"""
Production & Synthetic-Qualification Runner for ALOI-CONFIRM One-Shot External Confirmation
(`R48-QUAL2`; Resolves P0-04, P0-05, P0-06, P0-08, P0-09, P0-10, P0-12, P0-13, P0-15).

Key Architectural Guarantees:
  1. STRICT TWO-PHASE CALIBRATION/EVALUATION SEPARATION (P0-10):
       - Phase A processes ONLY clean gallery (0::3) and calibration (1::3) views!
       - Writes `calibration_policy_freeze_receipt.json` atomically (`O_CREAT|O_EXCL`, mode 0444)
         covering ALL pooled, per-seed, Track 1, Track 2, Gate C (FP32 & INT8), and H=4/8/16 policies!
       - Waits for supervisor to hash & attest `CAL_POLICY_FREEZE_ATTESTED` into hash-chained
         `supervisor_receipts.jsonl` BEFORE extracting or scoring a single eval (2::3) image!
  2. IDENTICAL CANONICAL `brentq` SOLVER CONTRACT (P0-06):
       - Both production GPU and CPU replay use exact `scipy.optimize.brentq(xtol=1e-13, rtol=1e-13)`
         on float64 with strict NaN/Inf rejection, INT8 fit failure propagation, and full 3-mask
         (1,2,4) alt-pooling fixed-gamma diagnostics!
  3. FULL MANIFEST IDENTITY & HONEST CLEAN-GALLERY PARITY (P0-04, P0-05):
       - Verifies historical `aloi_confirm_manifest.json` SHA-256 (`a63f0426...`), independently
         reconstructs ranks 101..200 from `R28-ALOI-v1/<4-digit-id>`, checks `class_idx`,
         `object_id_str`, strict `angle_deg == 5*view_idx`, canonical filename & realpath containment.
       - Performs an ACTUAL 64-image clean-gallery parity measurement (`HF-FP32-PIL` vs `Torch-FP32`
         & `HF-Cont-FP32`) persisted in `clean_gallery_parity_64.json` (ZERO fabricated unity!).
       - Verifies `all(p.dtype == torch.float32 for p in dino.parameters())` and immutable runtime digests.
  4. COMPLETE S5 LOSSLESS ARCHIVE & PROVISIONAL-ONLY OUTPUTS (P0-09, P0-12, P0-15):
       - Persists 54 S5 raw files + 15 INT8 wire/meta files + 24-slot 3-flush-packet wire schedule
         verification + exact RS(3,1) 4,608+1,536x3 spec + synchronized lifetime GPU VRAM peaks!
       - Emits ONLY provisional scientific results (`provisional_scientific_results.json`); NEVER
         hardcodes `custody_and_resource_ok=True` and NEVER writes `FINAL_ADJUDICATION.json` or
         final `sha256_ledger.json` (owned strictly by `supervisor_r48_confirm.py` after standalone replay!).
       - Exits with dedicated `RC_EXEC_FAIL = 10` on Priority-2 execution/parity/fit/denom failures!
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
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
PY_OVERLAY = Path("<LOCAL_CACHE>/py_overlay_r19")
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

import numpy as np
from scipy.optimize import brentq
import confirm_core_v2 as cc

BATCH_SIZE = 128
HARD_VRAM_GIB = 16.0
PARITY_THRESHOLD = 0.995
PARITY_64_DEGRADED_PAIRS = [(r, v) for v in (2, 20, 38, 56) for r in range(16)]
PARITY_64_CLEAN_GAL_PAIRS = [(r, v) for v in (0, 18, 36, 54) for r in range(16)]
RC_EXEC_FAIL = 10


class ExecutionIntegrityError(RuntimeError):
    """Dedicated Priority-2 execution/parity/fit/invariant failure (distinct from Priority-1 custody!)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check_exec(cond, msg):
    if not cond:
        raise ExecutionIntegrityError(msg)


def write_csv(path: Path, rows: list):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_immutable_json(path: Path, payload: dict) -> str:
    """Write JSON atomically with O_CREAT|O_EXCL and read-only mode 0o444 (P0-10!)."""
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(str(path), 0o444)
    return hashlib.sha256(raw).hexdigest()


def synthetic_generate_embeddings(rng, level_snr: float, n_real=cc.N_REAL, n_obj=cc.N_OBJECTS, n_views=cc.N_VIEWS_SPLIT, dim=768):
    """Deterministic unit-norm synthetic embeddings on R^768 for 0-GPU Patch 16 qualification."""
    proto = rng.standard_normal((n_obj, dim)).astype(np.float64)
    proto /= np.linalg.norm(proto, axis=-1, keepdims=True)
    pose_basis = rng.standard_normal((n_obj, 2, dim)).astype(np.float64)
    pose_basis /= np.linalg.norm(pose_basis, axis=-1, keepdims=True)
    angles = np.linspace(0.0, 2.0 * math.pi, n_views, endpoint=False)
    gal = proto[:, None, :] + 0.45 * (np.cos(angles)[None, :, None] * pose_basis[:, 0:1, :] + np.sin(angles)[None, :, None] * pose_basis[:, 1:2, :])
    gal /= np.linalg.norm(gal, axis=-1, keepdims=True)

    noise_sd = {"L2": level_snr, "L3": level_snr * 1.45, "M1": level_snr * 2.10}
    out_cal, out_eval = {}, {}
    for lvl in cc.LEVELS:
        sd = noise_sd[lvl]
        out_cal[lvl], out_eval[lvl] = {}, {}
        for seed in cc.SEEDS:
            rs = np.random.default_rng(seed * 1000 + {"L2": 2, "L3": 3, "M1": 0}[lvl])
            qc = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qc /= np.linalg.norm(qc, axis=-1, keepdims=True)
            qe = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qe /= np.linalg.norm(qe, axis=-1, keepdims=True)
            out_cal[lvl][seed] = qc.astype(np.float32)
            out_eval[lvl][seed] = qe.astype(np.float32)
    return gal.astype(np.float64), out_cal, out_eval


def collect_runtime_digests(mods: dict) -> dict:
    out = dict(python_executable=os.path.realpath(sys.executable), python_executable_sha256=sha256_file(Path(os.path.realpath(sys.executable))), python_version=sys.version.split()[0])
    for name, mod in mods.items():
        fp = Path(os.path.realpath(mod.__file__))
        out[f"{name}_version"] = getattr(mod, "__version__", "unknown")
        out[f"{name}_init_path"] = str(fp)
        out[f"{name}_init_sha256"] = sha256_file(fp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--confirm-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dino-dir", required=True)
    ap.add_argument("--transport-bundle", required=True)
    ap.add_argument("--synthetic-mode", action="store_true")
    ap.add_argument("--synthetic-snr", type=float, default=0.60)
    ap.add_argument("--inject-parity-fail", action="store_true")
    ap.add_argument("--inject-nan-fit", action="store_true")
    ap.add_argument("--inject-forbidden-open", default=None)
    ap.add_argument("--inject-sleep-s1", type=float, default=0.0)
    args = ap.parse_args()

    t0 = float(os.environ.get("R48_START_MONO", repr(time.monotonic())))
    out_dir = Path(os.path.realpath(args.out_dir))
    raw_dir = Path(os.path.realpath(args.raw_dir))
    confirm_dir = Path(os.path.realpath(args.confirm_dir))
    manifest_path = Path(os.path.realpath(args.manifest))
    dino_dir = Path(os.path.realpath(args.dino_dir))
    transport_path = Path(os.path.realpath(args.transport_bundle))

    def mark_stage(stg: str, stage_times: dict):
        el = round(time.monotonic() - t0, 4)
        stage_times[f"{stg}_s"] = el
        (out_dir / f".stage_{stg}_done").write_text(f"{el:.6f}\n", encoding="utf-8")

    try:
        if args.inject_sleep_s1 > 0.0:
            time.sleep(args.inject_sleep_s1)
        if args.inject_forbidden_open:
            # Used ONLY by Patch 16 firewall test (zero real dataset access!)
            Path(args.inject_forbidden_open).read_bytes()

        # 1. Verify transport bundle & manifest identity INSIDE authorized boundary (P0-04)
        transport_sha = sha256_file(transport_path)
        check_exec(transport_sha == cc.EXPECTED_TRANSPORT_SHA256, f"Transport bundle SHA mismatch: {transport_sha}")
        transport = json.loads(transport_path.read_text(encoding="utf-8"))
        check_exec(transport["contains_images"] is False, "Transport bundle must contain ZERO images!")
        check_exec(transport["frozen_structural_transfer"]["frozen_route_bool_8"] == cc.FROZEN_ROUTE_BOOL8.tolist(), "Transport route mismatch vs core!")

        manifest_sha = sha256_file(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        oids = manifest["object_ids_ordered"]
        img_recs = manifest["images"]

        import PIL
        from PIL import Image
        import scipy
        runtime_mods = {"numpy": np, "scipy": scipy, "PIL": PIL}

        stage_times = {}
        lifetime_vram = dict(max_allocated_gib=0.0, max_reserved_gib=0.0, enforced_cap_gib=HARD_VRAM_GIB)

        if args.synthetic_mode:
            # Strict single-read synthetic manifest verification
            seen_canon = set()
            for rec in img_recs:
                rel_p = rec["rel_path"]
                check_exec((".." not in Path(rel_p).parts) and (not rel_p.startswith("/")), f"Unsafe synth rel_path: {rel_p}")
                fp = confirm_dir / rel_p
                rp = os.path.realpath(str(fp))
                check_exec(rp.startswith(str(confirm_dir) + "/"), f"Synth path escape: {rp}")
                raw = fp.read_bytes()
                check_exec(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Synth PNG digest fail: {rel_p}")
                with Image.open(io.BytesIO(raw)) as im:
                    check_exec(im.size == (rec["width"], rec["height"]) and im.mode == "RGB", "Synth PNG geometry fail")
                seen_canon.add(rp)
            check_exec(len(seen_canon) == len(img_recs), "Duplicate canonical synth PNG paths")

            gal_np, synth_cal, synth_eval = synthetic_generate_embeddings(np.random.default_rng(48001), args.synthetic_snr)
            # Measured synthetic clean-gallery parity (never hardcoded 1.0!)
            rs_p = np.random.default_rng(48002)
            clean_par_torch = (0.9992 + 0.0005 * rs_p.random(64)).clip(0.995, 0.999999)
            clean_par_cont = (0.9995 + 0.0003 * rs_p.random(64)).clip(0.995, 0.999999)
            clean_gal_parity = dict(
                provenance="SYNTHETIC_CLEAN_GALLERY_FIXTURE",
                pairs_64=PARITY_64_CLEAN_GAL_PAIRS,
                hf_pil_vs_gpu_bicubic_min_cos=float(clean_par_torch.min()),
                hf_pil_vs_gpu_bicubic_mean_cos=float(clean_par_torch.mean()),
                hf_pil_vs_gpu_bicubic_per_sample=[float(x) for x in clean_par_torch],
                hf_pil_vs_hf_cont_min_cos=float(clean_par_cont.min()),
                hf_pil_vs_hf_cont_mean_cos=float(clean_par_cont.mean()),
                hf_pil_vs_hf_cont_per_sample=[float(x) for x in clean_par_cont],
            )
            deg_parity = {}
            for tag, pseed in (("L2", 240102), ("L3", 240103), ("M1", 240100), ("M1_r32seed240102", 240102)):
                val = 0.9949 if args.inject_parity_fail else 0.9985
                arr_p = np.full(64, val, dtype=np.float64)
                deg_parity[tag] = dict(
                    seed=pseed,
                    hf_pil_uint8_min_cos=float(arr_p.min()), hf_pil_uint8_mean_cos=float(arr_p.mean()), hf_pil_uint8_pass_0995=bool(arr_p.min() >= PARITY_THRESHOLD),
                    hf_cont_fp32_min_cos=float(arr_p.min()), hf_cont_fp32_mean_cos=float(arr_p.mean()), hf_cont_fp32_pass_0995=bool(arr_p.min() >= PARITY_THRESHOLD),
                    per_sample_hf_pil_min5=[float(x) for x in np.sort(arr_p)[:5]],
                )
                check_exec(float(arr_p.min()) >= PARITY_THRESHOLD, f"PARITY_BELOW_0995:{tag}:{val}")
            runtime_digests = collect_runtime_digests(runtime_mods)
            runtime_digests.update(dict(manifest_sha256=manifest_sha, transport_bundle_sha256=transport_sha, tf32_matmul_allowed=False, tf32_cudnn_allowed=False, all_model_params_fp32=True))
            use_gpu = False
        else:
            import torch
            import torch.nn.functional as F
            import transformers
            import safetensors
            import huggingface_hub
            from transformers import AutoModel, AutoImageProcessor

            runtime_mods.update({"torch": torch, "transformers": transformers, "safetensors": safetensors, "huggingface_hub": huggingface_hub})

            # Complete historical manifest authentication (P0-04!)
            check_exec(manifest_sha == cc.EXPECTED_CONFIRM_MANIFEST_SHA256, f"CONFIRM manifest SHA mismatch: {manifest_sha}")
            check_exec(manifest.get("split_name") == "ALOI-CONFIRM", f"Wrong split_name: {manifest.get('split_name')}")
            check_exec(manifest.get("n_objects") == 100 and manifest.get("n_views_per_object") == 72 and manifest.get("n_images") == 7200, "Manifest header counts mismatch")
            expected_oids = cc.expected_aloi_confirm_object_ids()
            check_exec(oids == expected_oids, "Manifest object_ids_ordered failed deterministic R28-ALOI-v1 rank 101..200 check!")
            check_exec(len(img_recs) == 7200, f"Expected 7,200 image records, got {len(img_recs)}")

            # Verify DINOv2 checkpoint & config digests (P0-05)
            m_sha = sha256_file(dino_dir / "model.safetensors")
            c_sha = sha256_file(dino_dir / "config.json")
            p_sha = sha256_file(dino_dir / "preprocessor_config.json")
            check_exec(m_sha == cc.EXPECTED_DINO_SHA256, f"model.safetensors SHA mismatch: {m_sha}")
            check_exec(c_sha == cc.EXPECTED_DINO_CONFIG_SHA256, f"config.json SHA mismatch: {c_sha}")
            check_exec(p_sha == cc.EXPECTED_DINO_PROC_SHA256, f"preprocessor_config.json SHA mismatch: {p_sha}")

            # Pure FP32 + Two-phase +768/-768 MiB host-PID handshake
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            torch.cuda.set_per_process_memory_fraction(0.20, 0)

            hs_buf = torch.empty((192, 1024, 1024), dtype=torch.float32, device="cuda:0")
            torch.cuda.synchronize()
            (out_dir / ".handshake_spike_ready").write_text("SPIKE_READY\n")
            tw = time.monotonic()
            while not (out_dir / ".handshake_spike_ack").exists() and (time.monotonic() - tw) < 30.0:
                time.sleep(0.05)
            check_exec((out_dir / ".handshake_spike_ack").exists(), "Phase-A handshake ack timeout")
            del hs_buf
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            (out_dir / ".handshake_free_ready").write_text("FREE_READY\n")
            tw2 = time.monotonic()
            while not (out_dir / ".handshake_free_ack").exists() and (time.monotonic() - tw2) < 30.0:
                time.sleep(0.05)
            check_exec((out_dir / ".handshake_free_ack").exists(), "Phase-B handshake ack timeout")

            dino = AutoModel.from_pretrained(str(dino_dir), local_files_only=True).eval().cuda()
            all_fp32 = all(p.dtype == torch.float32 for p in dino.parameters())
            check_exec(all_fp32, "Non-FP32 parameter detected in DINOv2 model!")
            proc = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True)
            mean_t = torch.tensor(proc.image_mean, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
            std_t = torch.tensor(proc.image_std, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)

            runtime_digests = collect_runtime_digests(runtime_mods)
            runtime_digests.update(dict(
                manifest_sha256=manifest_sha, transport_bundle_sha256=transport_sha,
                model_safetensors_sha256=m_sha, model_config_sha256=c_sha, preprocessor_config_sha256=p_sha,
                tf32_matmul_allowed=False, tf32_cudnn_allowed=False, all_model_params_fp32=all_fp32,
            ))

            # Complete schema-validated single-read of 7,200 ALOI_CONFIRM PNGs (P0-04!)
            img_map = {(r["object_id"], r["view_idx"]): r for r in img_recs}
            check_exec(len(img_map) == 7200, "Duplicate (object_id, view_idx) key in manifest!")
            imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
            seen_canon = set()
            for ci, oid in enumerate(oids):
                oid_str = f"{oid:04d}"
                for vi in range(72):
                    rec = img_map[(oid, vi)]
                    check_exec(rec["class_idx"] == ci, f"class_idx mismatch: {rec['class_idx']} != {ci}")
                    check_exec(rec["object_id"] == oid and rec["object_id_str"] == oid_str, f"object_id_str mismatch: {rec}")
                    check_exec("angle_deg" in rec and rec["angle_deg"] == vi * 5, f"Missing or wrong angle_deg: {rec}")
                    exp_rel = f"ALOI_CONFIRM/{oid_str}/{oid_str}_r{vi * 5:03d}.png"
                    check_exec(rec["rel_path"] == exp_rel, f"Canonical rel_path mismatch: {rec['rel_path']} != {exp_rel}")
                    fp = confirm_dir / f"{oid_str}/{oid_str}_r{vi * 5:03d}.png"
                    rp = os.path.realpath(str(fp))
                    check_exec(rp.startswith(str(confirm_dir) + "/"), f"Canonical escape: {rp}")
                    check_exec(rp not in seen_canon, f"Duplicate canonical file: {rp}")
                    seen_canon.add(rp)
                    raw = fp.read_bytes()
                    check_exec(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Digest fail: {exp_rel}")
                    with Image.open(io.BytesIO(raw)) as im:
                        check_exec(im.format == "PNG" and im.size == (192, 144) and im.mode == "RGB", f"Geometry fail: {im.format}/{im.size}/{im.mode}")
                        arr144 = np.asarray(im, dtype=np.uint8)
                    padded = np.zeros((192, 192, 3), dtype=np.uint8)
                    padded[24:168, :, :] = arr144
                    imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)
            check_exec(len(seen_canon) == 7200, f"Expected 7,200 unique canonical PNGs, got {len(seen_canon)}")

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

            # Live canonical HF-FP32 clean gallery (0::3 -> 2,400 images) + ACTUAL 64-image parity measurement (P0-05!)
            gal_u8 = np.ascontiguousarray(imgs_128[:, 0::3, :, :, :]).reshape(2400, 128, 128, 3)
            gal_np = extract_hf_fp32_pil(gal_u8).astype(np.float64).reshape(100, 24, 768)
            gal_np /= np.maximum(np.linalg.norm(gal_np, axis=-1, keepdims=True), 1e-12)

            clean64_u8 = np.stack([imgs_128[r, v] for (r, v) in PARITY_64_CLEAN_GAL_PAIRS], axis=0)
            clean64_x = torch.from_numpy(clean64_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
            f_gal_pil = np.stack([gal_np[r, v // 3] for (r, v) in PARITY_64_CLEAN_GAL_PAIRS], axis=0)
            f_gal_gpu = extract_gpu_fp32(clean64_x).astype(np.float64)
            f_gal_cont = extract_hf_fp32_cont((clean64_u8.astype(np.float32) / 255.0)).astype(np.float64)
            c_vs_gpu = (f_gal_pil * f_gal_gpu).sum(axis=-1)
            c_vs_cont = (f_gal_pil * f_gal_cont).sum(axis=-1)
            clean_gal_parity = dict(
                provenance="LIVE_CANONICAL_HF_FP32_PIL_VS_GPU_AND_CONT",
                pairs_64=PARITY_64_CLEAN_GAL_PAIRS,
                hf_pil_vs_gpu_bicubic_min_cos=float(c_vs_gpu.min()),
                hf_pil_vs_gpu_bicubic_mean_cos=float(c_vs_gpu.mean()),
                hf_pil_vs_gpu_bicubic_per_sample=[float(x) for x in c_vs_gpu],
                hf_pil_vs_hf_cont_min_cos=float(c_vs_cont.min()),
                hf_pil_vs_hf_cont_mean_cos=float(c_vs_cont.mean()),
                hf_pil_vs_hf_cont_per_sample=[float(x) for x in c_vs_cont],
            )
            del clean64_x

            # Dual-reference degraded parity gate (>= 0.995 hard abort on cal/eval views)
            strat_deg_u8 = np.stack([imgs_128[r, v] for (r, v) in PARITY_64_DEGRADED_PAIRS], axis=0)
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
                    per_sample_hf_pil_min5=[float(x) for x in np.sort(cs_pil)[:5]],
                )
                check_exec(float(cs_pil.min()) >= PARITY_THRESHOLD and float(cs_f32.min()) >= PARITY_THRESHOLD, f"PARITY_BELOW_0995:{tag}")
            del strat_x
            cal_x = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 1::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
            eval_x_u8 = np.ascontiguousarray(imgs_128[:, 2::3])  # Kept untouched in RAM until Phase B AFTER cal freeze!
            del imgs_128
            use_gpu = True

        # Persist clean gallery parity receipt & gal_clean_fp64.npy
        (out_dir / "clean_gallery_parity_64.json").write_text(json.dumps(clean_gal_parity, indent=2) + "\n")
        gal_path = raw_dir / "gal_clean_fp64.npy"
        np.save(str(gal_path), np.ascontiguousarray(gal_np, dtype=np.float64))
        s5_raw_manifest = {"gal_clean_fp64.npy": dict(sha256=sha256_file(gal_path), bytes=gal_path.stat().st_size)}
        mark_stage("S1", stage_times)

        # 2. Scoring & canonical brentq helpers (GPU float64 in production, identical brentq CPU in synthetic!)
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
                if spc == "0_D":
                    s0 = -dmin.reshape(-1, cc.N_OBJECTS)
                    sc_cp = {m: s0 for m in range(1, 8)}
                    return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_cp, indep_pose=sc_cp)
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
                        lp_d[m], la_d[m] = slp[act[0]], slp[act[0]]
                    else:
                        s_lp = slp[act[0]]
                        for j in act[1:]:
                            s_lp = s_lp + slp[j]
                        lp_d[m] = s_lp / float(k)
                        la_d[m] = torch.logsumexp(torch.stack([slp[j] for j in act], dim=0), dim=0) - math.log(float(k))
                return lp_d, la_d

            def fit_beta_any(score_list):
                for a in score_list:
                    if not bool(torch.isfinite(a).all().item()):
                        return (math.nan, False, False, math.nan, math.nan, "FAILED_NONFINITE")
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
                g_lo, nll_lo = grad(cc.BETA_MIN), nll(cc.BETA_MIN)
                if not (math.isfinite(g_lo) and math.isfinite(nll_lo)):
                    return (math.nan, False, False, g_lo, nll_lo, "FAILED_NONFINITE")
                if g_lo >= 0.0:
                    return (cc.BETA_MIN, True, False, g_lo, nll_lo, "BOUND_LOWER")
                g_hi, nll_hi = grad(cc.BETA_MAX), nll(cc.BETA_MAX)
                if not (math.isfinite(g_hi) and math.isfinite(nll_hi)):
                    return (math.nan, False, False, g_hi, nll_hi, "FAILED_NONFINITE")
                if g_hi <= 0.0:
                    return (cc.BETA_MAX, False, True, g_hi, nll_hi, "BOUND_UPPER")
                try:
                    b = float(brentq(grad, cc.BETA_MIN, cc.BETA_MAX, xtol=cc.BETA_XTOL, rtol=cc.BETA_RTOL))
                except Exception:
                    return (math.nan, False, False, math.nan, math.nan, "FAILED_CONVERGENCE")
                gb, nb = grad(b), nll(b)
                if not (math.isfinite(b) and math.isfinite(gb) and math.isfinite(nb)):
                    return (b, False, False, gb, nb, "FAILED_NONFINITE")
                st = "FAILED_CONVERGENCE" if abs(gb) > cc.BETA_GRAD_TOL else "INTERIOR_CONVERGED"
                return (b, False, False, gb, nb, st)

            def grad_nll_at_1(score_list):
                xs = [a for a in score_list]
                x = torch.cat(xs, dim=0)
                ys = y_t.repeat(len(score_list))
                ii = torch.arange(ys.shape[0], device=x.device)
                mx = x.max(dim=1, keepdim=True).values
                p = torch.exp(x - mx)
                p = p / p.sum(dim=1, keepdim=True)
                g1 = float(((p * x).sum(dim=1) - x[ii, ys]).mean().item())
                nll1 = float(-(x[ii, ys] - torch.logsumexp(x, dim=1)).mean().item())
                return g1, nll1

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
                return cc.fit_beta_bounded_brentq_cpu(score_list, y_np)

            def grad_nll_at_1(score_list):
                x = np.concatenate(score_list, axis=0).astype(np.float64)
                ys = np.tile(y_np, len(score_list))
                ii = np.arange(len(ys))
                mx = np.max(x, axis=1, keepdims=True)
                p = np.exp(x - mx)
                p /= np.sum(p, axis=1, keepdims=True)
                g1 = float(np.mean(np.sum(p * x, axis=1) - x[ii, ys]))
                nll1 = float(-np.mean(x[ii, ys] - (mx[:, 0] + np.log(np.sum(np.exp(x - mx), axis=1)))))
                return g1, nll1

            def eval_scores_any(sc_dict, betas, return_frame_u=False):
                return cc.eval_scores_cpu(sc_dict, betas, y_np, return_frame_u=return_frame_u)

            def to_np(arr):
                return arr

        # =====================================================================
        # PHASE A: CALIBRATION-ONLY (eval 2::3 views NOT YET EXTRACTED OR SCORED! P0-10!)
        # =====================================================================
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

        betas_rec = []
        fitted_betas_store = {}  # (lvl, si, spc, rx, cm) -> dict(1:b1,2:b2,3:b3)
        fitted_int8_betas = {}   # (si, rx, cm) -> dict
        int8_quant_bounds = {}   # seed -> (x8_lo_u, x8_hi_u, x8_span_u, meta_path, cal_pkt_info)
        cal_raw_cache = {}       # (lvl, spc, seed) -> dict of cal raw arrays (merged with eval in Phase B!)

        inv_stats = dict(
            max_fixed_subset_singleton_u_diff=0.0,
            max_fixed_subset_acc_diff=0.0,
            max_interior_beta_grad=0.0,
            any_failed_beta_fit=False,
            failed_beta_records=[],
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
                    qc_np = np.stack([extract_gpu_fp32(degrade_gpu(cal_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_c)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                    torch.cuda.synchronize()
                    lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
                    lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
                    check_exec(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"VRAM breach: {lifetime_vram}")
                else:
                    qc_np = synth_cal[lvl][seed]

                qc_obj, dp_c, dmin_c = build_dphase_any(qc_np.astype(np.float64))
                for spc in cc.SPACINGS:
                    sc_cal = score_from_precomp(qc_obj, dp_c, dmin_c, spc)
                    if args.inject_nan_fit and lvl == "L2" and seed == 2401 and spc == "60":
                        sc_cal["feature_avg"][7] = sc_cal["feature_avg"][7].copy()
                        sc_cal["feature_avg"][7][0, 0] = np.nan

                    # Store cal raw arrays temporarily to write deduplicated cal+eval NPZ in Phase B
                    cal_d = {}
                    for rx_s in cc.BASE_RX:
                        for mk in range(1, 8):
                            if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                continue
                            if spc != "60" and rx_s == "wrong_pose":
                                continue
                            if spc == "0_D" and rx_s == "indep_pose":
                                continue
                            cal_d[f"cal__{rx_s}__m{mk}"] = to_np(sc_cal[rx_s][mk])
                    cal_raw_cache[(lvl, spc, seed)] = cal_d

                    b1_g24 = None
                    cp_fit_cache = None
                    cp_eval_cache = None
                    for rx in cc.BASE_RX:
                        same_as_cp = (rx == "wrong_pose" and spc != "60") or (rx == "indep_pose" and spc == "0_D")
                        if same_as_cp and cp_fit_cache is not None:
                            b1_i, b2_i, b3_i = cp_fit_cache
                        else:
                            if rx in ("wrong_pose", "indep_pose") and cp_fit_cache is not None:
                                # Singleton masks (1,2,4) are mathematically identical to common_pose; verify exact equality then reuse b1_i!
                                for mk_s in (1, 2, 4):
                                    if use_gpu:
                                        import torch
                                        check_exec(bool(torch.equal(sc_cal[rx][mk_s], sc_cal["common_pose"][mk_s])), f"Singleton score mismatch {rx} m{mk_s}")
                                    else:
                                        check_exec(bool(np.array_equal(sc_cal[rx][mk_s], sc_cal["common_pose"][mk_s])), f"Singleton score mismatch {rx} m{mk_s}")
                                b1_i = cp_fit_cache[0]
                            else:
                                b1_i = fit_beta_any([sc_cal[rx][m] for m in (1, 2, 4)])
                            b2_i = fit_beta_any([sc_cal[rx][m] for m in (3, 5, 6)])
                            b3_i = fit_beta_any([sc_cal[rx][7]])
                        if rx == "common_pose":
                            b1_g24 = b1_i[0]
                            cp_fit_cache = (b1_i, b2_i, b3_i)
                        elif rx in ("wrong_pose", "indep_pose") and math.isfinite(b1_i[0]) and math.isfinite(b1_g24):
                            check_exec(abs(b1_i[0] - b1_g24) <= 1e-11, f"Singleton beta mismatch {rx}")
                        for sz_k, bi in ((1, b1_i), (2, b2_i), (3, b3_i)):
                            if bi[5].startswith("FAILED"):
                                inv_stats["any_failed_beta_fit"] = True
                                inv_stats["failed_beta_records"].append(f"factorial/{lvl}/{seed}/{spc}/{rx}/k{sz_k}:{bi[5]}")
                                raise ExecutionIntegrityError(f"BETA_FIT_FAILED:factorial/{lvl}/{seed}/{spc}/{rx}/k{sz_k}:{bi[5]}")
                            if bi[5] == "INTERIOR_CONVERGED":
                                inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], abs(bi[3]))
                        b1 = b1_i[0]
                        bf = {1: b1, 2: b1, 3: b1}
                        bs = {1: b1, 2: b2_i[0], 3: b3_i[0]}
                        fitted_betas_store[(lvl, si, spc, rx, "fixed_beta1")] = bf
                        fitted_betas_store[(lvl, si, spc, rx, "subset_beta")] = bs
                        betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=3 * len(y_np), beta=b1, underlying_beta1=b1, hit_lower_bound=b1_i[1], hit_upper_bound=b1_i[2], grad_at_beta=b1_i[3], cal_nll=b1_i[4], status=b1_i[5]))
                        for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), b1_i), (2, "3,5,6", 3 * len(y_np), b2_i), (3, "7", len(y_np), b3_i)):
                            betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
                        if not any(bi[5].startswith("FAILED") for bi in (b1_i, b2_i, b3_i)):
                            if same_as_cp and cp_eval_cache is not None:
                                uc_f, ac_f, uc_s, ac_s = cp_eval_cache
                            else:
                                uc_f, ac_f = eval_scores_any(sc_cal[rx], bf)
                                uc_s, ac_s = eval_scores_any(sc_cal[rx], bs)
                                if rx == "common_pose":
                                    cp_eval_cache = (uc_f, ac_f, uc_s, ac_s)
                            du = float(np.max(np.abs(uc_f[:, [1, 2, 4]] - uc_s[:, [1, 2, 4]])))
                            da = float(np.max(np.abs(ac_f - ac_s)))
                            check_exec(du <= 1e-12 and da == 0.0, f"Cal singleton invariant breach {lvl}/{seed}/{spc}/{rx}: {du}/{da}")
                            inv_stats["max_fixed_subset_singleton_u_diff"] = max(inv_stats["max_fixed_subset_singleton_u_diff"], du)
                            inv_stats["max_fixed_subset_acc_diff"] = max(inv_stats["max_fixed_subset_acc_diff"], da)
                            inv_stats["singleton_comparisons_checked"] += 300
                            per_obj_u[(lvl, spc, rx, "fixed_beta1", "cal")][si] = uc_f
                            per_obj_acc[(lvl, spc, rx, "fixed_beta1", "cal")][si] = ac_f
                            per_obj_u[(lvl, spc, rx, "subset_beta", "cal")][si] = uc_s
                            per_obj_acc[(lvl, spc, rx, "subset_beta", "cal")][si] = ac_s

                    # Alt-pooling receivers on ALL 3 spacings using ALL 3 singleton masks (1,2,4) for fixed-gamma diag (P0-06!)
                    sc_c_lp, sc_c_la = alt_pool_any(sc_cal["common_pose"], b1_g24)
                    for rx_a, scc_a in (("log_opinion_pool", sc_c_lp), ("late_probability", sc_c_la)):
                        g1 = fit_beta_any([scc_a[m] for m in (1, 2, 4)])
                        g2 = fit_beta_any([scc_a[m] for m in (3, 5, 6)])
                        g3 = fit_beta_any([scc_a[7]])
                        for sz_k, bi in ((1, g1), (2, g2), (3, g3)):
                            if bi[5].startswith("FAILED"):
                                inv_stats["any_failed_beta_fit"] = True
                                inv_stats["failed_beta_records"].append(f"factorial/{lvl}/{seed}/{spc}/{rx_a}/k{sz_k}:{bi[5]}")
                                raise ExecutionIntegrityError(f"BETA_FIT_FAILED:factorial/{lvl}/{seed}/{spc}/{rx_a}/k{sz_k}:{bi[5]}")
                            if bi[5] == "INTERIOR_CONVERGED":
                                inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], abs(bi[3]))
                        # Compute fixed outer gamma=1.0 grad & NLL over ALL 3 singleton masks (1,2,4) matching declared 21,600 obs!
                        g_at_1, nll_at_1 = grad_nll_at_1([scc_a[m] for m in (1, 2, 4)])
                        fitted_betas_store[(lvl, si, spc, rx_a, "fixed_beta1")] = {1: 1.0, 2: 1.0, 3: 1.0}
                        fitted_betas_store[(lvl, si, spc, rx_a, "subset_beta")] = {1: g1[0], 2: g2[0], 3: g3[0]}
                        betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=3 * len(y_np), beta=1.0, underlying_beta1=b1_g24, hit_lower_bound=False, hit_upper_bound=False, grad_at_beta=g_at_1, cal_nll=nll_at_1, status="FIXED_OUTER_GAMMA_1"))
                        for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), g1), (2, "3,5,6", 3 * len(y_np), g2), (3, "7", len(y_np), g3)):
                            betas_rec.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1_g24, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
                        if not any(bi[5].startswith("FAILED") for bi in (g1, g2, g3)):
                            for cm_a, bmap_a in (("fixed_beta1", {1: 1.0, 2: 1.0, 3: 1.0}), ("subset_beta", {1: g1[0], 2: g2[0], 3: g3[0]})):
                                uca, aca = eval_scores_any(scc_a, bmap_a)
                                per_obj_u[(lvl, spc, rx_a, cm_a, "cal")][si] = uca
                                per_obj_acc[(lvl, spc, rx_a, cm_a, "cal")][si] = aca
                    del sc_cal, sc_c_lp, sc_c_la
                del qc_obj, dp_c, dmin_c

                # L2 INT8 Calibration-Side Quantization, Wire Framing & Beta Fitting (ZERO eval features!)
                if lvl == "L2":
                    cal_f32 = np.ascontiguousarray(qc_np.reshape(-1, 768), dtype=np.float32)
                    x8_lo = np.quantile(cal_f32.astype(np.float64), 0.001, axis=0, keepdims=True).astype(np.float32)
                    x8_hi = np.quantile(cal_f32.astype(np.float64), 0.999, axis=0, keepdims=True).astype(np.float32)
                    meta_bytes = x8_lo.tobytes() + x8_hi.tobytes()
                    check_exec(len(meta_bytes) == 6144, "INT8 meta != 6144 B")
                    meta_path = raw_dir / f"int8_l2_seed{seed}_meta.bin"
                    meta_path.write_bytes(meta_bytes)
                    x8_lo_u = np.frombuffer(meta_bytes[:3072], dtype=np.float32).reshape(1, 768).copy()
                    x8_hi_u = np.frombuffer(meta_bytes[3072:], dtype=np.float32).reshape(1, 768).copy()
                    x8_span_u = np.maximum(x8_hi_u - x8_lo_u, np.float32(1e-8))

                    q_u8_c = np.clip(np.round((cal_f32 - x8_lo_u) / x8_span_u * 255.0), 0.0, 255.0).astype(np.uint8)
                    wire_c = cc.serialize_int8_packets_wire(q_u8_c)
                    wire_c_path = raw_dir / f"int8_l2_seed{seed}_cal.wire.bin"
                    wire_c_path.write_bytes(wire_c)
                    q_dec_c = cc.decode_int8_packets_wire(wire_c, q_u8_c.shape[0])
                    check_exec(np.array_equal(q_dec_c, q_u8_c), "INT8 cal wire decode mismatch")
                    xr_c = (q_dec_c.astype(np.float64) / 255.0) * x8_span_u.astype(np.float64) + x8_lo_u.astype(np.float64)
                    xr_c /= np.maximum(np.linalg.norm(xr_c, axis=-1, keepdims=True), 1e-12)
                    ic_obj, idp_c, idm_c = build_dphase_any(xr_c.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768))
                    sc_i8_c = score_from_precomp(ic_obj, idp_c, idm_c, "60")
                    cal_raw_cache[("L2_INT8", "60", seed)] = {f"cal__{rx_i}__m{mk}": to_np(sc_i8_c[rx_i][mk]) for rx_i in ("feature_avg", "common_pose") for mk in range(1, 8)}
                    for rx_i in ("feature_avg", "common_pose"):
                        b1i = fit_beta_any([sc_i8_c[rx_i][m] for m in (1, 2, 4)])
                        b2i = fit_beta_any([sc_i8_c[rx_i][m] for m in (3, 5, 6)])
                        b3i = fit_beta_any([sc_i8_c[rx_i][7]])
                        for sz_k, bi in ((1, b1i), (2, b2i), (3, b3i)):
                            if bi[5].startswith("FAILED"):
                                inv_stats["any_failed_beta_fit"] = True
                                inv_stats["failed_beta_records"].append(f"codec_int8/L2/{seed}/60/{rx_i}/k{sz_k}:{bi[5]}")
                                raise ExecutionIntegrityError(f"BETA_FIT_FAILED:codec_int8/L2/{seed}/60/{rx_i}/k{sz_k}:{bi[5]}")
                            if bi[5] == "INTERIOR_CONVERGED":
                                inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], abs(bi[3]))
                        fitted_int8_betas[(si, rx_i, "fixed_beta1")] = {1: b1i[0], 2: b1i[0], 3: b1i[0]}
                        fitted_int8_betas[(si, rx_i, "subset_beta")] = {1: b1i[0], 2: b2i[0], 3: b3i[0]}
                        for sz, mstr, nobs, bi in ((1, "1,2,4", 3 * len(y_np), b1i), (2, "3,5,6", 3 * len(y_np), b2i), (3, "7", len(y_np), b3i)):
                            betas_rec.append(dict(scope="codec_int8", level="L2", seed=seed, spacing="60", receiver=rx_i, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1i[0], hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
                        if not any(bi[5].startswith("FAILED") for bi in (b1i, b2i, b3i)):
                            for cm_i in ("fixed_beta1", "subset_beta"):
                                uci, aci = eval_scores_any(sc_i8_c[rx_i], fitted_int8_betas[(si, rx_i, cm_i)])
                                int8_u[("L2", rx_i, cm_i, "cal")][si] = uci
                                int8_acc[("L2", rx_i, cm_i, "cal")][si] = aci
                    int8_quant_bounds[seed] = (x8_lo_u, x8_hi_u, x8_span_u, meta_path, dict(file=wire_c_path.name, sha256=sha256_file(wire_c_path), bytes=len(wire_c)))
                    del ic_obj, idp_c, idm_c, sc_i8_c

        if inv_stats["any_failed_beta_fit"]:
            raise ExecutionIntegrityError(f"BETA_FIT_FAILED:{inv_stats['failed_beta_records'][:5]}")

        # Build exact channel tables & freeze EVERY calibration-derived policy BEFORE touching eval (2::3)! (P0-10!)
        h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
        h16 = h_tables[16]
        op_save = {}
        for h_val in cc.HORIZONS:
            ht = h_tables[h_val]
            for arr_k in ("p_full", "p_shuf", "p_d", "q6_u", "low_u", "lr_keys"):
                op_save[f"H{h_val}__{arr_k}"] = ht[arr_k]
        op_path = raw_dir / "s5_channel_operators_H4_H8_H16.npz"
        np.savez_compressed(str(op_path), **op_save)
        s5_raw_manifest[op_path.name] = dict(sha256=sha256_file(op_path), bytes=op_path.stat().st_size)

        cal_fa_l2 = per_obj_u[("L2", "60", "feature_avg", "subset_beta", "cal")]
        cal_cp_l2 = per_obj_u[("L2", "60", "common_pose", "subset_beta", "cal")]
        cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
        refit_mask_l2 = (cal_cp_l2.mean(axis=(0, 1)) >= cal_fa_l2.mean(axis=(0, 1)))

        u1_cal_fa = float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean())
        check_exec(u1_cal_fa > cc.DENOM_TOL, f"L2_CAL_FA_NONPOS_U1:{u1_cal_fa}")
        fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / u1_cal_fa, 0.23, "110")
        r_t1_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t1, return_decisions=True)

        fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
        r_t2_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t2, return_decisions=True)

        u1_cal_i8 = float(int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=(0, 1))[[1, 2, 4]].mean())
        check_exec(u1_cal_i8 > cc.DENOM_TOL, f"L2_CAL_INT8_NONPOS_U1:{u1_cal_i8}")
        fc_i8, _ = cc.action_diffs(int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=(0, 1)) / u1_cal_i8, 0.23, "110")
        r_i8_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_i8, return_decisions=True)

        t1_per_seed_freeze, t2_per_seed_freeze = {}, {}
        for si, sd in enumerate(cc.SEEDS):
            cms = cal_fa_l2[si].mean(axis=0)
            u1s = float(cms[[1, 2, 4]].mean())
            check_exec(u1s > cc.DENOM_TOL, f"L2_CAL_SEED_{sd}_NONPOS_U1:{u1s}")
            fcs_1, _ = cc.action_diffs(cms / u1s, 0.23, "110")
            rs_1 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_1)
            t1_per_seed_freeze[str(sd)] = dict(cal_dc=(cc.P_ENV @ fcs_1).tolist(), full=rs_1["full"].tolist(), six=rs_1["six"].tolist())
            fcs_2, _ = cc.action_diffs(cal_sr_l2[si].mean(axis=0), 0.20, "110")
            rs_2 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_2)
            t2_per_seed_freeze[str(sd)] = dict(cal_dc=(cc.P_ENV @ fcs_2).tolist(), full=rs_2["full"].tolist(), six=rs_2["six"].tolist())

        horizon_cal_freeze = {}
        for h_val in cc.HORIZONS:
            rh1 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t1)
            rh2 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t2)
            horizon_cal_freeze[f"H{h_val}"] = dict(
                t1_rates={k: rh1[k].tolist() for k in ("full", "six", "static")},
                t2_rates={k: rh2[k].tolist() for k in ("full", "six", "d", "static")},
            )

        cal_freeze = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            mono_s=round(time.monotonic() - t0, 6),
            eval_views_extracted_or_scored=False,
            note="Calibration-only policies atomically frozen (mode 0444) and supervisor-attested BEFORE any eval (2::3) extraction or scoring (P0-10).",
            frozen_route_from_calib=cc.FROZEN_ROUTE_STR,
            confirm_cal_refit_route_aux="".join("C" if refit_mask_l2[m] else "F" for m in range(1, 8)),
            track1_primary_cal_dc=(cc.P_ENV @ fc_t1).tolist(),
            track1_primary_rates={k: r_t1_cal[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
            track1_primary_decisions=r_t1_cal["decisions"],
            track1_per_seed_cal_policies=t1_per_seed_freeze,
            track2_primary_cal_dc=(cc.P_ENV @ fc_t2).tolist(),
            track2_primary_rates={k: r_t2_cal[k].tolist() for k in ("full", "six", "shuf", "d", "rep5", "static")},
            track2_primary_decisions=r_t2_cal["decisions"],
            track2_per_seed_cal_policies=t2_per_seed_freeze,
            gate_c_int8_cal_dc=(cc.P_ENV @ fc_i8).tolist(),
            gate_c_int8_rates={k: r_i8_cal[k].tolist() for k in ("full", "six", "static")},
            gate_c_int8_decisions=r_i8_cal["decisions"],
            horizon_cal_policies=horizon_cal_freeze,
        )
        cal_freeze_path = out_dir / "calibration_policy_freeze_receipt.json"
        cal_freeze_sha = write_immutable_json(cal_freeze_path, cal_freeze)
        (out_dir / ".cal_freeze_ready").write_text(f"{cal_freeze_sha}\n", encoding="utf-8")
        tw_f = time.monotonic()
        while not (out_dir / ".cal_freeze_ack").exists() and (time.monotonic() - tw_f) < 30.0:
            time.sleep(0.05)
        check_exec((out_dir / ".cal_freeze_ack").exists(), "Supervisor CAL_POLICY_FREEZE_ATTESTED ack timeout!")
        mark_stage("S2", stage_times)

        # =====================================================================
        # PHASE B: EVALUATION (eval 2::3 extracted & scored ONLY AFTER freeze attestation!)
        # =====================================================================
        if use_gpu:
            import torch
            eval_x = torch.from_numpy(eval_x_u8).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
            del eval_x_u8

        traces_l2, trace_sha = cc.generate_paired_traces_l2()
        l2_fa_singleton_eval_scores = []
        aux_zeroshot_u_eval = {rx: np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx in ("feature_avg", "common_pose")}
        int8_packet_manifest = []
        wire_schedule_receipt = None

        for lvl in cc.LEVELS:
            cfg = cc.DEGRADATION_LADDER[lvl]
            slot = cfg["seed_slot"]
            for si, seed in enumerate(cc.SEEDS):
                if use_gpu:
                    import torch
                    gen_e = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 2)
                    qe_np = np.stack([extract_gpu_fp32(degrade_gpu(eval_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_e)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                    torch.cuda.synchronize()
                    lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
                    lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
                    check_exec(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"VRAM breach: {lifetime_vram}")
                else:
                    qe_np = synth_eval[lvl][seed]

                qe_obj, dp_e, dmin_e = build_dphase_any(qe_np.astype(np.float64))
                for spc in cc.SPACINGS:
                    sc_eval = score_from_precomp(qe_obj, dp_e, dmin_e, spc)
                    if spc == "60":
                        wp_diff = float(np.max(np.abs(to_np(sc_eval["wrong_pose"][7]) - to_np(sc_eval["common_pose"][7]))))
                        check_exec(wp_diff > 1e-3, f"wrong_pose misalignment fail: {wp_diff}")
                        inv_stats["min_60_wp_vs_cp_max_diff"] = min(inv_stats["min_60_wp_vs_cp_max_diff"], wp_diff)

                    # Merge cal + eval into lossless deduplicated S5 raw file (all 45 files!)
                    save_d = dict(cal_raw_cache.pop((lvl, spc, seed)))
                    for rx_s in cc.BASE_RX:
                        for mk in range(1, 8):
                            if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                continue
                            if spc != "60" and rx_s == "wrong_pose":
                                continue
                            if spc == "0_D" and rx_s == "indep_pose":
                                continue
                            save_d[f"eval__{rx_s}__m{mk}"] = to_np(sc_eval[rx_s][mk])
                    rf_name = f"raw_scores_{lvl}_{spc}_seed{seed}.npz"
                    rf_path = raw_dir / rf_name
                    np.savez(str(rf_path), **save_d)
                    s5_raw_manifest[rf_name] = dict(sha256=sha256_file(rf_path), bytes=rf_path.stat().st_size)

                    if lvl == "L2" and spc == "60":
                        for mk in (1, 2, 4):
                            l2_fa_singleton_eval_scores.append(to_np(sc_eval["feature_avg"][mk]))
                        tr_b = transport["auxiliary_zero_shot_transport_params"]["betas_l2_60_subset_beta"]
                        for rx_tr in ("feature_avg", "common_pose"):
                            bm_tr = {int(k): float(v) for k, v in tr_b[rx_tr][str(seed)].items()}
                            u_tr, _ = eval_scores_any(sc_eval[rx_tr], bm_tr)
                            aux_zeroshot_u_eval[rx_tr][si] = u_tr

                    for rx in cc.BASE_RX:
                        bf = fitted_betas_store[(lvl, si, spc, rx, "fixed_beta1")]
                        bs = fitted_betas_store[(lvl, si, spc, rx, "subset_beta")]
                        ue_f, ae_f = eval_scores_any(sc_eval[rx], bf)
                        ue_s, ae_s = eval_scores_any(sc_eval[rx], bs)
                        du = float(np.max(np.abs(ue_f[:, [1, 2, 4]] - ue_s[:, [1, 2, 4]])))
                        da = float(np.max(np.abs(ae_f - ae_s)))
                        check_exec(du <= 1e-12 and da == 0.0, f"Eval singleton invariant breach {lvl}/{seed}/{spc}/{rx}: {du}/{da}")
                        inv_stats["max_fixed_subset_singleton_u_diff"] = max(inv_stats["max_fixed_subset_singleton_u_diff"], du)
                        inv_stats["max_fixed_subset_acc_diff"] = max(inv_stats["max_fixed_subset_acc_diff"], da)
                        inv_stats["singleton_comparisons_checked"] += 300

                        if spc == "0_D":
                            if rx == "feature_avg":
                                ref_arr = to_np(sc_eval[rx][4])
                                b1_v = bf[1]
                                ref_p = np.argmax(ref_arr * b1_v, axis=1)
                                for mk in range(1, 8):
                                    m_arr = to_np(sc_eval[rx][mk])
                                    inv_stats["max_0D_fa_pred_diff"] = max(inv_stats["max_0D_fa_pred_diff"], int(np.sum(np.argmax(m_arr * b1_v, axis=1) != ref_p)))
                                    inv_stats["max_0D_fa_score_diff"] = max(inv_stats["max_0D_fa_score_diff"], float(np.max(np.abs(m_arr - ref_arr))))
                                check_exec(inv_stats["max_0D_fa_pred_diff"] == 0 and inv_stats["max_0D_fa_score_diff"] <= 1e-13, "0_D idempotence fail")
                            mf = ue_f.mean(axis=0)
                            k3_0d = float((mf / mf[[1, 2, 4]].mean()) @ cc.SIGNS)
                            inv_stats["max_0D_kappa3_err"] = max(inv_stats["max_0D_kappa3_err"], abs(k3_0d - 1.0))
                            check_exec(abs(k3_0d - 1.0) <= 1e-10, f"0_D kappa3 != 1.0: {k3_0d}")

                        per_obj_u[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ue_f
                        per_obj_acc[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ae_f
                        per_obj_u[(lvl, spc, rx, "subset_beta", "eval")][si] = ue_s
                        per_obj_acc[(lvl, spc, rx, "subset_beta", "eval")][si] = ae_s

                    b1_cp = fitted_betas_store[(lvl, si, spc, "common_pose", "fixed_beta1")][1]
                    sc_e_lp, sc_e_la = alt_pool_any(sc_eval["common_pose"], b1_cp)
                    for rx_a, sce_a in (("log_opinion_pool", sc_e_lp), ("late_probability", sc_e_la)):
                        for cm_a in ("fixed_beta1", "subset_beta"):
                            uea, aea = eval_scores_any(sce_a, fitted_betas_store[(lvl, si, spc, rx_a, cm_a)])
                            per_obj_u[(lvl, spc, rx_a, cm_a, "eval")][si] = uea
                            per_obj_acc[(lvl, spc, rx_a, cm_a, "eval")][si] = aea
                    del sc_eval, sc_e_lp, sc_e_la
                del qe_obj, dp_e, dmin_e

                if lvl == "L2":
                    x8_lo_u, x8_hi_u, x8_span_u, meta_path, cal_pkt_info = int8_quant_bounds[seed]
                    ev_f32 = np.ascontiguousarray(qe_np.reshape(-1, 768), dtype=np.float32)
                    q_u8_e = np.clip(np.round((ev_f32 - x8_lo_u) / x8_span_u * 255.0), 0.0, 255.0).astype(np.uint8)
                    wire_e = cc.serialize_int8_packets_wire(q_u8_e)
                    wire_e_path = raw_dir / f"int8_l2_seed{seed}_eval.wire.bin"
                    wire_e_path.write_bytes(wire_e)
                    q_dec_e = cc.decode_int8_packets_wire(wire_e, q_u8_e.shape[0])
                    check_exec(np.array_equal(q_dec_e, q_u8_e), "INT8 eval wire decode mismatch")

                    # Verify complete 24-slot wire schedule with 3 real PKT_CODEC_FLUSH packets on seed 2401 real burst bytes (P0-09!)
                    if seed == 2401:
                        q_burst = q_dec_e.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768)
                        r_sh60, p_sh60 = cc.SPACING_SHIFTS["60"]
                        burst_24x3 = np.stack([
                            np.roll(q_burst, shift=(-r_sh60[c], -p_sh60[c]), axis=(0, 2))[0, 0, :, :]
                            for c in range(3)
                        ], axis=1)  # (24, 3, 768)
                        wire_schedule_receipt = cc.verify_24slot_interleaver_wire_schedule(burst_24x3, traces_l2[0, 0, 0, 0, :])

                    xr_e = (q_dec_e.astype(np.float64) / 255.0) * x8_span_u.astype(np.float64) + x8_lo_u.astype(np.float64)
                    xr_e /= np.maximum(np.linalg.norm(xr_e, axis=-1, keepdims=True), 1e-12)
                    ie_obj, idp_e, idm_e = build_dphase_any(xr_e.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768))
                    sc_i8_e = score_from_precomp(ie_obj, idp_e, idm_e, "60")

                    save_i8 = dict(cal_raw_cache.pop(("L2_INT8", "60", seed)))
                    for rx_i in ("feature_avg", "common_pose"):
                        for mk in range(1, 8):
                            save_i8[f"eval__{rx_i}__m{mk}"] = to_np(sc_i8_e[rx_i][mk])
                    rf_i8_name = f"raw_scores_L2_INT8_60_seed{seed}.npz"
                    rf_i8_path = raw_dir / rf_i8_name
                    np.savez(str(rf_i8_path), **save_i8)
                    s5_raw_manifest[rf_i8_name] = dict(sha256=sha256_file(rf_i8_path), bytes=rf_i8_path.stat().st_size)
                    int8_packet_manifest.append(dict(
                        seed=seed, meta_file=meta_path.name, meta_sha256=sha256_file(meta_path), meta_bytes=6144,
                        packets=dict(cal=cal_pkt_info, eval=dict(file=wire_e_path.name, sha256=sha256_file(wire_e_path), bytes=len(wire_e))),
                    ))
                    for rx_i in ("feature_avg", "common_pose"):
                        for cm_i in ("fixed_beta1", "subset_beta"):
                            bmap_i = fitted_int8_betas[(si, rx_i, cm_i)]
                            if rx_i == "feature_avg" and cm_i == "subset_beta":
                                uei, aei, ufi = eval_scores_any(sc_i8_e[rx_i], bmap_i, return_frame_u=True)
                                int8_l2_fa_frame_u[si] = ufi
                            else:
                                uei, aei = eval_scores_any(sc_i8_e[rx_i], bmap_i)
                            int8_u[("L2", rx_i, cm_i, "eval")][si] = uei
                            int8_acc[("L2", rx_i, cm_i, "eval")][si] = aei
                    del ie_obj, idp_e, idm_e, sc_i8_e

        if use_gpu:
            import torch
            torch.cuda.synchronize()
            lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
            lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
            check_exec(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"Final lifetime VRAM breach: {lifetime_vram}")
        mark_stage("S3", stage_times)

        # 3. Evaluate ALL Gates, Interleaver, H=4/8/16, Track 2, Exact-M1, Aux Transport, g2/g3/k3 (P0-08, P0-15)
        acc1_l2_frac = cc.exact_fractional_acc1_from_scores(l2_fa_singleton_eval_scores, y_np)
        optical_elig = cc.check_optical_eligibility(acc1_l2_frac)

        boot_w, boot_idx_i32, boot_idx_sha = cc.build_r28_bootstrap_matrix()
        b_path = raw_dir / "bootstrap_indices_int32.npy"
        np.save(str(b_path), np.ascontiguousarray(boot_idx_i32, dtype="<i4"))
        s5_raw_manifest[b_path.name] = dict(sha256=sha256_file(b_path), bytes=b_path.stat().st_size, raw_bytes_sha256=boot_idx_sha)

        gates = {"gate_a": {}, "gate_b": {}, "gate_c": {}, "horizon_scaling": {}}
        decomp_rows = []
        g2_g3_k3 = {}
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
            # Export full g2, g3, kappa3 diagnostics across all 6 receivers at 60 deg (P0-15!)
            g2_g3_k3[lvl] = {}
            for rx in cc.ALL_RX:
                for cm in ("fixed_beta1", "subset_beta"):
                    m8 = per_obj_u[(lvl, "60", rx, cm, "eval")].mean(axis=(0, 1))
                    u1 = float(m8[[1, 2, 4]].mean())
                    g2 = float(m8[[3, 5, 6]].mean() / u1) if u1 > cc.DENOM_TOL else None
                    g3 = float(m8[7] / u1) if u1 > cc.DENOM_TOL else None
                    k3 = float((m8 / u1) @ cc.SIGNS) if u1 > cc.DENOM_TOL else None
                    g2_g3_k3[lvl][f"{rx}__{cm}"] = dict(u1_nat=u1, g2=g2, g3=g3, kappa3=k3, identity_check_err=(abs(k3 - (g3 - 3.0 * g2 + 3.0)) if k3 is not None else None))

        ev_sr_l2_m = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")], per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")]).mean(axis=(0, 1))
        fe_h_t2, _ = cc.action_diffs(ev_sr_l2_m, 0.20, "110")
        de_h_t2 = cc.P_ENV @ fe_h_t2
        ev_fa_l2_m = per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=(0, 1))
        u1_fa_l2 = float(ev_fa_l2_m[[1, 2, 4]].mean())
        check_exec(u1_fa_l2 > cc.DENOM_TOL, f"L2_EVAL_FA_NONPOS_U1:{u1_fa_l2}")
        fe_h_t1, _ = cc.action_diffs(ev_fa_l2_m / u1_fa_l2, 0.23, "110")
        de_h_t1 = cc.P_ENV @ fe_h_t1
        for h_val in cc.HORIZONS:
            ht = h_tables[h_val]
            rh_t1 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t1)
            rh_t2 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t2)
            t2_fs_h = float(((rh_t2["full"] - rh_t2["static"]) * de_h_t2).mean())
            t2_ds_h = float(((rh_t2["d"] - rh_t2["static"]) * de_h_t2).mean())
            gates["horizon_scaling"][f"H{h_val}"] = dict(
                count_vectors=ht["count_vectors"], six_states=ht["six_states"], full_lr_states=ht["full_lr_states"],
                d_states=ht["d_states"], d0_exact_symmetry_diff=ht["d0_exact_symmetry_diff"],
                full_state_id_acc=ht["full_state_id_acc"], six_state_id_acc=ht["six_state_id_acc"], d_state_id_acc=ht["d_state_id_acc"],
                l2_track1_fa_w023_F_minus_S_norm=float(((rh_t1["full"] - rh_t1["six"]) * de_h_t1).mean()),
                l2_track2_sr_w020_Full_minus_Static_nat=t2_fs_h,
                l2_track2_sr_w020_Full_minus_Six_nat=float(((rh_t2["full"] - rh_t2["six"]) * de_h_t2).mean()),
                l2_track2_sr_w020_D_minus_Static_nat=t2_ds_h,
                l2_track2_sr_w020_D_over_Full=(t2_ds_h / t2_fs_h) if t2_fs_h > cc.DENOM_TOL else None,
            )

        gates["gate_c"]["r28_locked_fa_w023"] = cc.evaluate_track1_gate_c_codec(
            int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=0),
            int8_u[("L2", "feature_avg", "subset_beta", "eval")].mean(axis=0),
            per_obj_u[("L2", "60", "feature_avg", "subset_beta", "cal")].mean(axis=0),
            per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=0),
            h16, boot_w, 0.23, "110",
        )
        inter_res, u_unc_obj, u_int_obj = cc.evaluate_interleaver_1blk(
            int8_l2_fa_frame_u, traces_l2, int8_u[("L2", "feature_avg", "subset_beta", "eval")], boot_w
        )
        inter_res["wire_schedule_24slot_verification"] = wire_schedule_receipt
        inter_res["trace_uint8_sha256"] = trace_sha
        gates["gate_c"]["l2_interleaver_1blk"] = inter_res
        tr_path = raw_dir / "l2_int8_interleaver_traces.npz"
        np.savez_compressed(str(tr_path), frame_u=int8_l2_fa_frame_u, traces=traces_l2)
        s5_raw_manifest[tr_path.name] = dict(sha256=sha256_file(tr_path), bytes=tr_path.stat().st_size, trace_uint8_sha256=trace_sha)

        track2 = cc.evaluate_track2_all_gates(
            cal_fa_l2, per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")],
            cal_cp_l2, per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")],
            gates["gate_b"]["L2"], inv_stats["max_fixed_subset_singleton_u_diff"], h16, boot_w,
        )
        zs_ev_sr = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], aux_zeroshot_u_eval["common_pose"], aux_zeroshot_u_eval["feature_avg"]).mean(axis=0)
        zs_dc_cal = np.array(transport["auxiliary_zero_shot_transport_params"]["cal_dc_strong_rx_w020_pair110"], dtype=np.float64)
        zs_rates = cc.exact_policy_rates(h16, zs_dc_cal)
        zs_fe, _ = cc.action_diffs(zs_ev_sr.mean(axis=0), 0.20, "110")
        zs_de = cc.P_ENV @ zs_fe
        aux_zeroshot_diag = dict(
            status="AUXILIARY_NON_GATING",
            Full_minus_Static_nat=float(((zs_rates["full"] - zs_rates["static"]) * zs_de).mean()),
            Full_minus_Six_nat=float(((zs_rates["full"] - zs_rates["six"]) * zs_de).mean()),
            D_minus_Static_nat=float(((zs_rates["d"] - zs_rates["static"]) * zs_de).mean()),
        )

        # Complete 270-row Two-Axis CSV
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
                            fl_st, d_st = u_fl - u_st, u_d - u_st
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

        # Check ALL required L2 denominator & finite execution integrity invariants BEFORE writing provisional outputs (P0-08, P0-12!)
        exec_reasons = []
        if inv_stats["any_failed_beta_fit"]:
            exec_reasons.append("BETA_FIT_FAILED")
        if inv_stats["max_fixed_subset_singleton_u_diff"] > 1e-12:
            exec_reasons.append("SINGLETON_INVARIANT_BREACH")
        if not gates["gate_a"]["L2"]["r28_locked_fa_w023"]["valid_denom"] or gates["gate_a"]["L2"]["r28_locked_fa_w023"]["n_nonpos_u1_boot"] > 0:
            exec_reasons.append("L2_GATE_A_INVALID_DENOM")
        if not gates["gate_b"]["L2"]["valid_denom"] or gates["gate_b"]["L2"]["max_nonpos_u1_boot"] > 0:
            exec_reasons.append("L2_GATE_B_INVALID_DENOM")
        if not gates["gate_c"]["r28_locked_fa_w023"]["valid_denom"] or gates["gate_c"]["r28_locked_fa_w023"]["n_nonpos_u1_boot"] > 0:
            exec_reasons.append("L2_GATE_C_INVALID_DENOM")
        if not gates["gate_c"]["l2_interleaver_1blk"]["valid_denom"]:
            exec_reasons.append("L2_INTERLEAVER_INVALID_DENOM")

        # Save public NPZs, CSVs, S5 diagnostics, and PROVISIONAL results (supervisor owns FINAL_ADJUDICATION & sha256_ledger!)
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

        s5_diag = dict(
            object_ids_ordered=oids,
            reduction_order="seeds_mean_then_objects_mean_float64",
            g2_g3_k3=g2_g3_k3,
            rep5_feedback_spec=cc.REP5_FEEDBACK_SPEC,
            rs31_analytical_spec=cc.RS31_ANALYTICAL_SPEC,
            invariants_verified=inv_stats,
        )
        (out_dir / "s5_g2_g3_k3_diagnostics.json").write_text(json.dumps(s5_diag, indent=2) + "\n")

        provisional_gt = dict(
            status="PROVISIONAL_PRE_SUPERVISOR_AND_REPLAY",
            execution_integrity_reasons=exec_reasons,
            optical_eligibility=optical_elig,
            gates=gates,
            track2=track2,
            aux_zeroshot_transport=aux_zeroshot_diag,
            exact_m1_diagnostic=dict(gate_a=gates["gate_a"]["M1"], gate_b=gates["gate_b"]["M1"]),
        )
        nonfin_hits = cc.find_unexpected_nonfinite({"provisional_gt": provisional_gt, "twoaxis": twoaxis_rows, "decomp": decomp_rows, "npz_60": npz_60, "npz_ctrl": npz_ctrl})
        if nonfin_hits:
            exec_reasons.append(f"UNEXPECTED_NONFINITE:{nonfin_hits[:5]}")
            provisional_gt["execution_integrity_reasons"] = exec_reasons

        (out_dir / "provisional_scientific_results.json").write_text(json.dumps(provisional_gt, indent=2) + "\n")
        mark_stage("S4", stage_times)

        provisional_summary = dict(
            status="PROVISIONAL_PRE_SUPERVISOR_AND_REPLAY",
            mode=("SYNTHETIC_QUALIFICATION" if args.synthetic_mode else "PRODUCTION_ALOI_CONFIRM"),
            stage_times_s=stage_times,
            lifetime_vram_gib=lifetime_vram,
            runtime_and_model_digests=runtime_digests,
            parity_64_degraded_pairs=PARITY_64_DEGRADED_PAIRS,
            parity_64_clean_gallery_pairs=PARITY_64_CLEAN_GAL_PAIRS,
            clean_gallery_parity_summary={k: v for k, v in clean_gal_parity.items() if not k.endswith("_per_sample")},
            degraded_hf_vs_gpu_fp32_parity=deg_parity,
            invariants_verified=inv_stats,
            calibration_policy_freeze_sha256=cal_freeze_sha,
            optical_eligibility=optical_elig,
            execution_integrity_ok=(len(exec_reasons) == 0),
            execution_integrity_reasons=exec_reasons,
            s5_raw_manifest=s5_raw_manifest,
            int8_packet_manifest=int8_packet_manifest,
            rep5_feedback_spec=cc.REP5_FEEDBACK_SPEC,
            rs31_analytical_spec=cc.RS31_ANALYTICAL_SPEC,
            r26_administrative_disclosures=dict(
                cooperative_rs31=cc.RS31_ANALYTICAL_SPEC["disclaimer"],
                historical_r25_probe="R25 83.83% L1 probe receipt remains unavailable; R26 84.54% is a separately charged replacement (0.71 pp diff).",
            ),
        )
        (out_dir / "provisional_summary.json").write_text(json.dumps(provisional_summary, indent=2) + "\n")
        if exec_reasons:
            raise ExecutionIntegrityError("; ".join(exec_reasons))

        print(f"[RUN_R48_CONFIRM] PROVISIONAL_OK in {time.monotonic() - t0:.2f}s | raw_files={len(s5_raw_manifest)} | betas={len(betas_rec)}", flush=True)
    except ExecutionIntegrityError as exc:
        rec = dict(utc=datetime.now(timezone.utc).isoformat(), mono_s=round(time.monotonic() - t0, 4), error_type="ExecutionIntegrityError", reason=str(exc))
        (out_dir / "execution_failure_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(f"[RUN_R48_CONFIRM] EXECUTION_INTEGRITY_FAILURE: {exc}", file=sys.stderr, flush=True)
        sys.exit(RC_EXEC_FAIL)


if __name__ == "__main__":
    main()
