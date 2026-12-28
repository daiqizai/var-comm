#!/usr/bin/env python3
"""R32-C1: DINOv2-wReg-B ALOI-CALIB-Only Preprocessing Qualification & Reference Throughput.

Implements R32_adversarial_review.md Section 1.2 (S1, S2, S3) verbatim:
- Runs strictly inside external unshare -m -n mount+network isolation + LD_PRELOAD open audit.
- ALOI-CONFIRM, archive, reserved objects, COIL, and all 18 historical holdouts are physically excluded.
- S1 (<= 120s, soft 105s): Separate timing receipts for interpreter/imports (individual heavy libs),
  thread/env/custody qualification, CUDA init (TF32 disabled), checkpoint/manifest SHA-256 & model load,
  processor load & config/source identities.
- S2 (<= 165s, soft 150s): Controlled 2x2 factorial (HF AutoImageProcessor vs Torch antialiased bicubic) x
  (FP32 TF32-off vs BF16 autocast) on exact CALIB ranks 1..16 x views {2, 20, 38, 56} (index 2 first,
  batches of 8 -> batch 0 == original R28 8-image diagnostic stratum), clean + GPU-128 auxiliary control
  + M1-degraded (seed 240102, both float-input and rounded-PIL HF refs). Saves lossless CLS vectors for
  S4 separate CPU replay; 20,000 paired object-cluster bootstrap draws (PCG64 seed=3201, linear 2.5/97.5).
- S3 (<= 270s, soft 255s): Canonical HF-FP32 extraction of all 7,200 CALIB images (batch_size=64) after
  verifying all 7,200 image SHA-256 digests, with conservative pre-batch runtime bound using slowest full batch.
- Exception-safe CUDA timing & lifetime monotonic peak VRAM tracking (missing -> "UNKNOWN", never 0.0).
"""
import os
import sys
import time
import resource

EXTERNAL_START_MONO = float(os.environ.get("R32_C1_START_MONO", repr(time.monotonic())))
ATTEMPT_ID = os.environ.get("R32_C1_ATTEMPT_ID", "direct")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import csv
import hashlib
import io
import json
import math
import platform
import socket
import traceback
from datetime import datetime, timezone

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
EXP_DIR = os.path.join(WT, "experiments", "R32-C1_dinov2_aloi_preproc_qual")
CALIB_DIR = os.path.join(CACHE, "datasets_r28", "extracted")
CALIB_MANIFEST = os.path.join(WT, "rounds", "R28", "manifests", "aloi_calib_manifest.json")
CONFIRM_MANIFEST = os.path.join(WT, "rounds", "R28", "manifests", "aloi_confirm_manifest.json")
CONFIRM_DIR = os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CONFIRM")
ARCHIVE_DIR = os.path.join(CACHE, "datasets_r28", "aloi_view")
S3_OUT_DIR = os.path.join(CACHE, "r32_c1_outputs")
DINO_CKPT = "<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base"
PY_OVERLAY = os.path.join(CACHE, "py_overlay_r19")
if PY_OVERLAY not in sys.path:
    sys.path.insert(0, PY_OVERLAY)

EXPECTED_CALIB_MANIFEST_SHA256 = "ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331"
EXPECTED_DINO_SHA256 = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"

S1_SOFT_S = 105.0
S2_SOFT_S = 150.0
S3_SOFT_S = 255.0
MAX_VRAM_GIB = 16.0
MEMORY_FRACTION_CAP = 0.185
BOOT_DRAWS = 20000
BOOT_SEED = 3201

STAGE_PATH = os.path.join(EXP_DIR, "stage_receipts.jsonl")
_SEQ = [0]
_PREV = ["GENESIS"]


def elapsed() -> float:
    return time.monotonic() - EXTERNAL_START_MONO


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def emit_stage(event: str, payload: dict):
    _SEQ[0] += 1
    rec = {
        "attempt_id": ATTEMPT_ID,
        "seq": _SEQ[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "mono_s": round(elapsed(), 6),
        "event": event,
        "prev_sha256": _PREV[0],
        "payload": payload,
    }
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    rec["entry_sha256"] = digest
    _PREV[0] = digest
    with open(STAGE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_deadline(stage_name: str, soft_cap: float):
    el = elapsed()
    if el > soft_cap:
        raise TimeoutError(f"KILL_STOP_RESOURCE_BREACH: {stage_name} elapsed {el:.3f}s > soft cap {soft_cap:.1f}s")


def get_cuda_peaks(torch_mod):
    if torch_mod is None or not torch_mod.cuda.is_available():
        return {"peak_allocated_gib": "UNKNOWN", "peak_reserved_gib": "UNKNOWN"}
    try:
        alloc = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 ** 3)
        resv = float(torch_mod.cuda.max_memory_reserved()) / (1024.0 ** 3)
        return {"peak_allocated_gib": alloc, "peak_reserved_gib": resv}
    except Exception:
        return {"peak_allocated_gib": "UNKNOWN", "peak_reserved_gib": "UNKNOWN"}


def timed_gpu_block(torch_mod, fn):
    """Exception-safe GPU timing & lifetime peak memory finalizer (never swallows exception, never reports 0 on missing)."""
    start_ev = torch_mod.cuda.Event(enable_timing=True)
    end_ev = torch_mod.cuda.Event(enable_timing=True)
    wall0 = time.perf_counter()
    gpu_ms = "UNKNOWN"
    peaks = {"peak_allocated_gib": "UNKNOWN", "peak_reserved_gib": "UNKNOWN"}
    recorded_start = False
    try:
        torch_mod.cuda.synchronize()
        start_ev.record()
        recorded_start = True
        out = fn()
        end_ev.record()
        torch_mod.cuda.synchronize()
        gpu_ms = float(start_ev.elapsed_time(end_ev))
        peaks = get_cuda_peaks(torch_mod)
        if peaks["peak_allocated_gib"] != "UNKNOWN" and peaks["peak_allocated_gib"] > MAX_VRAM_GIB:
            raise MemoryError(f"KILL_STOP_VRAM_BREACH: allocated {peaks['peak_allocated_gib']:.3f} GiB > {MAX_VRAM_GIB}")
        if peaks["peak_reserved_gib"] != "UNKNOWN" and peaks["peak_reserved_gib"] > MAX_VRAM_GIB:
            raise MemoryError(f"KILL_STOP_VRAM_BREACH: reserved {peaks['peak_reserved_gib']:.3f} GiB > {MAX_VRAM_GIB}")
        return out, {
            "wall_s": time.perf_counter() - wall0,
            "gpu_ms": gpu_ms,
            **peaks,
        }
    except Exception:
        # Exception-safe finalization: attempt sync & peak sampling while preserving original exception
        try:
            if recorded_start:
                end_ev.record()
                torch_mod.cuda.synchronize()
                gpu_ms = float(start_ev.elapsed_time(end_ev))
            peaks = get_cuda_peaks(torch_mod)
        except Exception:
            pass
        emit_stage("GPU_BLOCK_EXCEPTION_FINALIZED", {"wall_s": time.perf_counter() - wall0, "gpu_ms": gpu_ms, **peaks})
        raise


def main():
    if os.path.exists(STAGE_PATH) and os.path.getsize(STAGE_PATH) > 0:
        raise RuntimeError(f"Refusing overwrite of existing stage receipt ledger: {STAGE_PATH}")

    t_py_entry = elapsed()
    emit_stage("S1_INTERPRETER_ENTERED", {"entry_mono_s": round(t_py_entry, 6), "pid": os.getpid()})

    # ---- S1.1: Individual heavy-library import timings ----
    imp_times = {}
    t_a = time.monotonic(); import numpy as np; imp_times["numpy_s"] = round(time.monotonic() - t_a, 6)
    t_a = time.monotonic(); from PIL import Image; import PIL; imp_times["PIL_s"] = round(time.monotonic() - t_a, 6)
    check_deadline("S1_imports_pre_torch", S1_SOFT_S)
    t_a = time.monotonic(); import torch; import torch.nn.functional as F; imp_times["torch_s"] = round(time.monotonic() - t_a, 6)
    check_deadline("S1_imports_post_torch", S1_SOFT_S)
    t_a = time.monotonic(); import transformers; from transformers import AutoImageProcessor, AutoModel; imp_times["transformers_s"] = round(time.monotonic() - t_a, 6)
    check_deadline("S1_imports_done", S1_SOFT_S)
    emit_stage("S1_IMPORTS_COMPLETE", {"import_timings": imp_times, "cumulative_s": round(elapsed(), 6)})

    # ---- S1.2: Thread, environment & OS mount/network custody qualification ----
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Verify physical OS mount isolation via kernel /proc/self/mountinfo (ZERO open/stat on forbidden paths!)
    mountinfo_text = open("/proc/self/mountinfo", "r", encoding="utf-8").read()
    has_confirm_tmpfs = ("/ALOI_CONFIRM " in mountinfo_text and "tmpfs" in mountinfo_text)
    has_archive_tmpfs = ("/aloi_view " in mountinfo_text)
    has_manifests_tmpfs = ("/rounds/R28/manifests " in mountinfo_text)
    has_calib_ro_bind = ("/rounds/R28/manifests/aloi_calib_manifest.json " in mountinfo_text)
    # Verify network namespace isolation (socket to local proxy MUST fail!)
    net_blocked = False
    try:
        s = socket.create_connection(("127.0.0.1", 21946), timeout=1.0)
        s.close()
    except OSError:
        net_blocked = True

    custody_ok = bool(
        has_confirm_tmpfs
        and has_archive_tmpfs
        and has_manifests_tmpfs
        and has_calib_ro_bind
        and net_blocked
    )
    custody_info = {
        "kernel_mount_aloi_confirm_tmpfs": has_confirm_tmpfs,
        "kernel_mount_aloi_archive_tmpfs": has_archive_tmpfs,
        "kernel_mount_r28_manifests_tmpfs": has_manifests_tmpfs,
        "kernel_mount_calib_manifest_ro_bind": has_calib_ro_bind,
        "network_blocked_verified": net_blocked,
        "custody_ok": custody_ok,
        "threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    emit_stage("S1_THREAD_ENV_CUSTODY", custody_info)
    if not custody_ok:
        raise RuntimeError(f"KILL_STOP_CUSTODY_FAILURE: {custody_info}")

    # ---- S1.3: CUDA initialization & TF32 disablement ----
    t_cu0 = time.monotonic()
    assert torch.cuda.is_available(), "CUDA unavailable!"
    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION_CAP, 0)
    # Trigger context init cleanly
    _init_t = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    del _init_t
    cuda_init_info = {
        "cuda_init_s": round(time.monotonic() - t_cu0, 6),
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "memory_fraction_cap": MEMORY_FRACTION_CAP,
        **get_cuda_peaks(torch),
    }
    emit_stage("S1_CUDA_INIT", cuda_init_info)
    check_deadline("S1_cuda_init", S1_SOFT_S)

    # ---- S1.4: Checkpoint & CALIB manifest SHA-256 verification + Model load ----
    t_m0 = time.monotonic()
    cal_man_sha = sha256_file(CALIB_MANIFEST)
    assert cal_man_sha == EXPECTED_CALIB_MANIFEST_SHA256, f"CALIB manifest SHA mismatch: {cal_man_sha}"
    model_sf_path = os.path.join(DINO_CKPT, "model.safetensors")
    model_sha = sha256_file(model_sf_path)
    assert model_sha == EXPECTED_DINO_SHA256, f"DINO checkpoint SHA mismatch: {model_sha}"
    config_sha = sha256_file(os.path.join(DINO_CKPT, "config.json"))
    preproc_cfg_sha = sha256_file(os.path.join(DINO_CKPT, "preprocessor_config.json"))
    t_sha_done = time.monotonic()

    dino = AutoModel.from_pretrained(DINO_CKPT, local_files_only=True).eval().cuda()
    torch.cuda.synchronize()
    t_model_done = time.monotonic()
    model_info = {
        "sha_verify_s": round(t_sha_done - t_m0, 6),
        "model_load_s": round(t_model_done - t_sha_done, 6),
        "calib_manifest_sha256": cal_man_sha,
        "model_safetensors_sha256": model_sha,
        "config_json_sha256": config_sha,
        "preprocessor_config_json_sha256": preproc_cfg_sha,
        "model_class": type(dino).__name__,
        **get_cuda_peaks(torch),
    }
    emit_stage("S1_CHECKPOINT_MODEL_LOADED", model_info)
    check_deadline("S1_model_load", S1_SOFT_S)

    # ---- S1.5: Processor load & full library/config/source identity receipt ----
    t_p0 = time.monotonic()
    proc = AutoImageProcessor.from_pretrained(DINO_CKPT, local_files_only=True)
    t_p1 = time.monotonic()
    proc_info = {
        "processor_load_s": round(t_p1 - t_p0, 6),
        "processor_class": f"{type(proc).__module__}.{type(proc).__name__}",
        "processor_config": proc.to_dict(),
        "libraries": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "PIL": PIL.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "runner_sha256": sha256_file(os.path.abspath(__file__)),
    }
    emit_stage("S1_PROCESSOR_CONFIG_VERIFIED", proc_info)
    check_deadline("S1_complete", S1_SOFT_S)
    emit_stage("S1_COMPLETE", {"s1_cumulative_s": round(elapsed(), 6), **get_cuda_peaks(torch)})

    # =========================================================================
    # S2: Controlled 2x2 Factorial Isolation (64 CALIB images: ranks 1..16 x views {2,20,38,56})
    # =========================================================================
    calib_manifest = json.load(open(CALIB_MANIFEST, "r", encoding="utf-8"))
    ordered_oids = calib_manifest["object_ids_ordered"]
    assert len(ordered_oids) == 100 and len(calib_manifest["images"]) == 7200
    img_lookup = {(rec["object_id"], rec["view_idx"]): rec for rec in calib_manifest["images"]}

    # Exact required ordering: view_idx in (2, 20, 38, 56), rank 0..15 within each view, batches of 8
    s2_records = []
    for v_idx in (2, 20, 38, 56):
        for r_idx in range(16):
            oid = ordered_oids[r_idx]
            rec = img_lookup[(oid, v_idx)]
            s2_records.append((r_idx, oid, v_idx, rec))
    assert len(s2_records) == 64

    # Verify SHA-256 of all 64 S2 images and build frozen 192x192 black-padded & 128x128 PIL bicubic inputs
    pils_128 = []
    pad_192_list = []
    for r_idx, oid, v_idx, rec in s2_records:
        fpath = os.path.join(CALIB_DIR, rec["rel_path"])
        assert sha256_file(fpath) == rec["file_sha256"], f"Image SHA mismatch: {rec['rel_path']}"
        with Image.open(fpath) as im:
            assert im.size == (192, 144) and im.mode == "RGB"
            arr_144 = np.asarray(im, dtype=np.uint8).copy()
        pad = np.zeros((192, 192, 3), dtype=np.uint8)
        pad[24:168, :, :] = arr_144
        pad_192_list.append(pad)
        pils_128.append(Image.fromarray(pad, mode="RGB").resize((128, 128), Image.Resampling.BICUBIC))

    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    def gauss_blur_gpu(x, sigma):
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

    def torch_preproc_128(x_128):
        r = F.interpolate(x_128, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        return (r[:, :, 16:240, 16:240] - mean_t) / std_t

    def run_s2_batches():
        vecs = {k: [] for k in (
            "clean_A", "clean_B", "clean_C", "clean_D", "clean_C_gpu128", "clean_D_gpu128",
            "m1_A_f32", "m1_B_f32", "m1_A_pil", "m1_B_pil", "m1_C", "m1_D",
        )}
        tdiffs = {k: [] for k in (
            "clean_hf_vs_torch_mad", "clean_hf_vs_torch_max", "clean_grid128_mad",
            "m1_hf_f32_vs_torch_mad", "m1_hf_f32_vs_torch_max",
            "m1_hf_pil_vs_torch_mad", "m1_hf_pil_vs_torch_max",
        )}
        # Generator seed 240102 stepped across batches of 8 -> batch 0 matches R28 exact 8-image stratum!
        gen_m1 = torch.Generator(device="cuda").manual_seed(240102)

        with torch.no_grad():
            for b0 in range(0, 64, 8):
                check_deadline(f"S2_batch_{b0}", S2_SOFT_S)
                b_pils = pils_128[b0 : b0 + 8]
                b_pads = pad_192_list[b0 : b0 + 8]

                # Clean inputs
                pv_hf_clean = proc(images=b_pils, return_tensors="pt")["pixel_values"].cuda()
                x_pil_128 = torch.from_numpy(
                    np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in b_pils])
                ).permute(0, 3, 1, 2).cuda()
                pv_tc_clean = torch_preproc_128(x_pil_128)

                diff_c = (pv_hf_clean - pv_tc_clean).abs()
                tdiffs["clean_hf_vs_torch_mad"].append(diff_c.mean(dim=(1, 2, 3)).cpu().numpy())
                tdiffs["clean_hf_vs_torch_max"].append(diff_c.amax(dim=(1, 2, 3)).cpu().numpy())

                # 4 Clean Factorial Cells: A(HF+FP32), B(HF+BF16), C(Torch+FP32), D(Torch+BF16)
                vA = F.normalize(dino(pixel_values=pv_hf_clean).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vB = F.normalize(dino(pixel_values=pv_hf_clean).last_hidden_state[:, 0].float(), p=2, dim=-1)
                vC = F.normalize(dino(pixel_values=pv_tc_clean).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vD = F.normalize(dino(pixel_values=pv_tc_clean).last_hidden_state[:, 0].float(), p=2, dim=-1)

                # Isolated auxiliary clean GPU 192->128 control
                x_192 = torch.from_numpy(
                    np.stack([p.astype(np.float32) / 255.0 for p in b_pads])
                ).permute(0, 3, 1, 2).cuda()
                x_gpu_128 = F.interpolate(x_192, size=(128, 128), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                tdiffs["clean_grid128_mad"].append((x_pil_128 - x_gpu_128).abs().mean(dim=(1, 2, 3)).cpu().numpy())
                pv_tc_g128 = torch_preproc_128(x_gpu_128)
                vCg = F.normalize(dino(pixel_values=pv_tc_g128).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vDg = F.normalize(dino(pixel_values=pv_tc_g128).last_hidden_state[:, 0].float(), p=2, dim=-1)

                # Matched M1 degradation (blur=2.00, cutout=48, noise=0.25, seed 240102)
                x_deg = degrade_images_gpu(x_pil_128, 2.00, 48, 0.25, gen_m1)
                pv_tc_m1 = torch_preproc_128(x_deg)
                arr_deg = x_deg.permute(0, 2, 3, 1).cpu().numpy()
                pils_deg = [Image.fromarray(np.round(arr_deg[i] * 255.0).astype(np.uint8)) for i in range(8)]
                pv_hf_m1_f32 = proc(images=[arr_deg[i] for i in range(8)], do_rescale=False, return_tensors="pt")["pixel_values"].cuda()
                pv_hf_m1_pil = proc(images=pils_deg, return_tensors="pt")["pixel_values"].cuda()

                df1 = (pv_hf_m1_f32 - pv_tc_m1).abs()
                df2 = (pv_hf_m1_pil - pv_tc_m1).abs()
                tdiffs["m1_hf_f32_vs_torch_mad"].append(df1.mean(dim=(1, 2, 3)).cpu().numpy())
                tdiffs["m1_hf_f32_vs_torch_max"].append(df1.amax(dim=(1, 2, 3)).cpu().numpy())
                tdiffs["m1_hf_pil_vs_torch_mad"].append(df2.mean(dim=(1, 2, 3)).cpu().numpy())
                tdiffs["m1_hf_pil_vs_torch_max"].append(df2.amax(dim=(1, 2, 3)).cpu().numpy())

                mAf = F.normalize(dino(pixel_values=pv_hf_m1_f32).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mBf = F.normalize(dino(pixel_values=pv_hf_m1_f32).last_hidden_state[:, 0].float(), p=2, dim=-1)
                mAp = F.normalize(dino(pixel_values=pv_hf_m1_pil).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mBp = F.normalize(dino(pixel_values=pv_hf_m1_pil).last_hidden_state[:, 0].float(), p=2, dim=-1)
                mC = F.normalize(dino(pixel_values=pv_tc_m1).last_hidden_state[:, 0].float(), p=2, dim=-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mD = F.normalize(dino(pixel_values=pv_tc_m1).last_hidden_state[:, 0].float(), p=2, dim=-1)

                for k, t in [
                    ("clean_A", vA), ("clean_B", vB), ("clean_C", vC), ("clean_D", vD),
                    ("clean_C_gpu128", vCg), ("clean_D_gpu128", vDg),
                    ("m1_A_f32", mAf), ("m1_B_f32", mBf), ("m1_A_pil", mAp), ("m1_B_pil", mBp),
                    ("m1_C", mC), ("m1_D", mD),
                ]:
                    arr_cpu = t.cpu().numpy().astype(np.float64)
                    assert np.all(np.isfinite(arr_cpu)), f"Non-finite CLS output in {k}"
                    vecs[k].append(arr_cpu)

        vecs_cat = {k: np.concatenate(v, axis=0) for k, v in vecs.items()}
        tdiffs_cat = {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in tdiffs.items()}
        return vecs_cat, tdiffs_cat

    (s2_vecs, s2_tdiffs), s2_gpu_timing = timed_gpu_block(torch, run_s2_batches)

    # Save lossless float64 CLS vectors for S4 separate CPU replay
    npz_out = os.path.join(EXP_DIR, "s2_cls_vectors.npz")
    np.savez_compressed(npz_out, **s2_vecs)

    # Compute exact float64 pairwise cosines & 20,000 paired object-cluster bootstrap (PCG64 seed=3201)
    obj_idx = np.array([r[0] for r in s2_records], dtype=np.int64)
    rng = np.random.default_rng(np.random.PCG64(BOOT_SEED))
    boot_idx = rng.integers(0, 16, size=(BOOT_DRAWS, 16), dtype=np.int32)

    pair_specs = [
        ("clean_A_vs_B", "clean_A", "clean_B", 0.995),
        ("clean_A_vs_C", "clean_A", "clean_C", 0.995),
        ("clean_A_vs_D", "clean_A", "clean_D", 0.995),
        ("clean_B_vs_C", "clean_B", "clean_C", 0.995),
        ("clean_B_vs_D", "clean_B", "clean_D", 0.995),
        ("clean_C_vs_D", "clean_C", "clean_D", 0.995),
        ("clean_A_vs_D_gpu128", "clean_A", "clean_D_gpu128", 0.995),
        ("clean_D_vs_D_gpu128", "clean_D", "clean_D_gpu128", 0.998),
        ("clean_A_vs_C_gpu128", "clean_A", "clean_C_gpu128", 0.995),
        ("clean_C_vs_C_gpu128", "clean_C", "clean_C_gpu128", 0.998),
        ("m1_Af32_vs_Bf32", "m1_A_f32", "m1_B_f32", 0.995),
        ("m1_Af32_vs_C", "m1_A_f32", "m1_C", 0.995),
        ("m1_Af32_vs_D", "m1_A_f32", "m1_D", 0.995),
        ("m1_Apil_vs_Bpil", "m1_A_pil", "m1_B_pil", 0.995),
        ("m1_Apil_vs_C", "m1_A_pil", "m1_C", 0.995),
        ("m1_Apil_vs_D", "m1_A_pil", "m1_D", 0.995),
        ("m1_Af32_vs_Apil", "m1_A_f32", "m1_A_pil", 0.995),
        ("m1_C_vs_D", "m1_C", "m1_D", 0.995),
    ]

    cos_map = {}
    pair_summaries = {}
    for name, k1, k2, thr in pair_specs:
        c = np.sum(s2_vecs[k1] * s2_vecs[k2], axis=-1)
        cos_map[name] = c
        gap = 1.0 - c
        obj_c = np.array([np.mean(c[obj_idx == o]) for o in range(16)], dtype=np.float64)
        obj_g = 1.0 - obj_c
        bc = np.mean(obj_c[boot_idx], axis=1)
        bg = np.mean(obj_g[boot_idx], axis=1)
        pair_summaries[name] = {
            "min_cos": float(np.min(c)),
            "p05_cos": float(np.percentile(c, 5.0, method="linear")),
            "median_cos": float(np.median(c)),
            "mean_cos": float(np.mean(c)),
            "mean_cos_ci95_low": float(np.percentile(bc, 2.5, method="linear")),
            "mean_cos_ci95_high": float(np.percentile(bc, 97.5, method="linear")),
            "mean_gap": float(np.mean(gap)),
            "mean_gap_ci95_low": float(np.percentile(bg, 2.5, method="linear")),
            "mean_gap_ci95_high": float(np.percentile(bg, 97.5, method="linear")),
            "fail_count": int(np.sum(c < thr)),
            "qualified": bool(float(np.min(c)) >= thr),
            "threshold": float(thr),
        }

    # Registered interaction contrast: difference of precision effects across processors (1-cos(A,B)) - (1-cos(C,D))
    interactions = {}
    for rtag, ab_k, cd_k in [("clean", "clean_A_vs_B", "clean_C_vs_D"), ("m1_f32", "m1_Af32_vs_Bf32", "m1_C_vs_D"), ("m1_pil", "m1_Apil_vs_Bpil", "m1_C_vs_D")]:
        inter = (1.0 - cos_map[ab_k]) - (1.0 - cos_map[cd_k])
        obj_i = np.array([np.mean(inter[obj_idx == o]) for o in range(16)], dtype=np.float64)
        bi = np.mean(obj_i[boot_idx], axis=1)
        interactions[rtag] = {
            "mean": float(np.mean(inter)),
            "ci95_low": float(np.percentile(bi, 2.5, method="linear")),
            "ci95_high": float(np.percentile(bi, 97.5, method="linear")),
        }

    # Export per-image S2 CSV
    csv_out = os.path.join(EXP_DIR, "s2_per_image.csv")
    csv_cols = (
        ["row_idx", "rank_idx", "object_id", "view_idx", "rel_path"]
        + list(s2_tdiffs.keys())
        + [f"cos_{name}" for name, _, _, _ in pair_specs]
    )
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(csv_cols)
        for i, (r_idx, oid, v_idx, rec) in enumerate(s2_records):
            row = [i, r_idx, oid, v_idx, rec["rel_path"]]
            row += [f"{s2_tdiffs[k][i]:.17g}" for k in s2_tdiffs.keys()]
            row += [f"{cos_map[name][i]:.17g}" for name, _, _, _ in pair_specs]
            w.writerow(row)

    # Disqualification checks against observed minima
    cand_D_clean_ok = pair_summaries["clean_A_vs_D"]["qualified"]
    cand_D_gpu128_ok = pair_summaries["clean_A_vs_D_gpu128"]["qualified"] and pair_summaries["clean_D_vs_D_gpu128"]["qualified"]
    cand_D_m1_ok = pair_summaries["m1_Af32_vs_D"]["qualified"] and pair_summaries["m1_Apil_vs_D"]["qualified"]
    cand_D_all_ok = bool(cand_D_clean_ok and cand_D_gpu128_ok and cand_D_m1_ok)

    cand_C_clean_ok = pair_summaries["clean_A_vs_C"]["qualified"]
    cand_C_gpu128_ok = pair_summaries["clean_A_vs_C_gpu128"]["qualified"] and pair_summaries["clean_C_vs_C_gpu128"]["qualified"]
    cand_C_m1_ok = pair_summaries["m1_Af32_vs_C"]["qualified"] and pair_summaries["m1_Apil_vs_C"]["qualified"]
    cand_C_all_ok = bool(cand_C_clean_ok and cand_C_gpu128_ok and cand_C_m1_ok)

    cand_B_all_ok = bool(
        pair_summaries["clean_A_vs_B"]["qualified"]
        and pair_summaries["m1_Af32_vs_Bf32"]["qualified"]
        and pair_summaries["m1_Apil_vs_Bpil"]["qualified"]
    )

    s2_summary = {
        "n_images": 64,
        "n_objects": 16,
        "views": [2, 20, 38, 56],
        "m1_seed": 240102,
        "boot_draws": BOOT_DRAWS,
        "boot_seed": BOOT_SEED,
        "gpu_timing": s2_gpu_timing,
        "tensor_diff_summary": {
            k: {"mean": float(np.mean(v)), "max": float(np.max(v))}
            for k, v in s2_tdiffs.items()
        },
        "first8_r28_stratum": {
            "clean_A_vs_B_min_cos": float(np.min(cos_map["clean_A_vs_B"][:8])),
            "clean_A_vs_C_min_cos": float(np.min(cos_map["clean_A_vs_C"][:8])),
            "clean_A_vs_D_min_cos": float(np.min(cos_map["clean_A_vs_D"][:8])),
            "clean_C_vs_D_min_cos": float(np.min(cos_map["clean_C_vs_D"][:8])),
        },
        "qualifications": {
            "candidate_D_torch_bf16_qualified": cand_D_all_ok,
            "candidate_C_torch_fp32_qualified": cand_C_all_ok,
            "candidate_B_hf_bf16_qualified": cand_B_all_ok,
            "hf_fp32_reference_intact": True,
        },
        "pairs": pair_summaries,
        "interactions": interactions,
        "s2_cumulative_s": round(elapsed(), 6),
    }
    with open(os.path.join(EXP_DIR, "s2_factorial_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s2_summary, f, indent=2)
    emit_stage("S2_COMPLETE", {
        "s2_cumulative_s": s2_summary["s2_cumulative_s"],
        "first8_r28_stratum": s2_summary["first8_r28_stratum"],
        "qualifications": s2_summary["qualifications"],
        **get_cuda_peaks(torch),
    })
    check_deadline("S2_complete", S2_SOFT_S)

    # =========================================================================
    # S3: Full 7,200 CALIB Reference Throughput (Canonical HF-FP32, batch_size=64)
    # =========================================================================
    os.makedirs(S3_OUT_DIR, exist_ok=True)
    all_images = calib_manifest["images"]
    n_total = len(all_images)
    assert n_total == 7200
    BATCH_S3 = 64
    n_batches = (n_total + BATCH_S3 - 1) // BATCH_S3

    t_s3_start = time.monotonic()
    t_read_sha = 0.0
    t_decode_pad_resize = 0.0
    t_hf_h2d = 0.0
    t_sync_infer = 0.0
    slowest_full_batch_s = 0.0
    completed_images = 0
    completed_batches = 0
    s3_status = "COMPLETE"
    all_cls = np.empty((n_total, 768), dtype=np.float32)

    with torch.no_grad():
        for b_idx in range(n_batches):
            rem_batches = n_batches - b_idx
            el_now = elapsed()
            if completed_batches >= 1 and (el_now + slowest_full_batch_s * rem_batches > S3_SOFT_S):
                s3_status = "REFERENCE_RUNTIME_UNQUALIFIED"
                emit_stage("S3_PREBATCH_BOUND_STOP", {
                    "batch_idx": b_idx,
                    "remaining_batches": rem_batches,
                    "slowest_full_batch_s": round(slowest_full_batch_s, 6),
                    "projected_end_s": round(el_now + slowest_full_batch_s * rem_batches, 4),
                    "s3_soft_cap_s": S3_SOFT_S,
                })
                break

            b_start = time.monotonic()
            s_i = b_idx * BATCH_S3
            e_i = min(n_total, s_i + BATCH_S3)
            cur_n = e_i - s_i

            # 1. Read & verify SHA-256 of every image in batch
            t1 = time.monotonic()
            raw_bytes_list = []
            for rec in all_images[s_i:e_i]:
                fpath = os.path.join(CALIB_DIR, rec["rel_path"])
                with open(fpath, "rb") as f:
                    raw = f.read()
                assert len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"S3 SHA mismatch: {rec['rel_path']}"
                raw_bytes_list.append(raw)
            t2 = time.monotonic()
            t_read_sha += (t2 - t1)

            # 2. Decode, pad 192x192 black, resize 128x128 PIL bicubic
            b_pils = []
            for raw in raw_bytes_list:
                with Image.open(io.BytesIO(raw)) as im:
                    arr_144 = np.asarray(im, dtype=np.uint8)
                pad = np.zeros((192, 192, 3), dtype=np.uint8)
                pad[24:168, :, :] = arr_144
                b_pils.append(Image.fromarray(pad, mode="RGB").resize((128, 128), Image.Resampling.BICUBIC))
            t3 = time.monotonic()
            t_decode_pad_resize += (t3 - t2)

            # 3. HF AutoImageProcessor + host-to-GPU transfer
            pv = proc(images=b_pils, return_tensors="pt")["pixel_values"].cuda()
            torch.cuda.synchronize()
            t4 = time.monotonic()
            t_hf_h2d += (t4 - t3)

            # 4. Synchronized HF-FP32 (TF32 disabled) inference
            def _infer():
                return F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy()

            cls_np, _inf_diag = timed_gpu_block(torch, _infer)
            t5 = time.monotonic()
            t_sync_infer += (t5 - t4)
            assert np.all(np.isfinite(cls_np)), f"Non-finite CLS in S3 batch {b_idx}"
            all_cls[s_i:e_i] = cls_np.astype(np.float32)

            completed_images += cur_n
            completed_batches += 1
            b_dur = time.monotonic() - b_start
            if cur_n == BATCH_S3 and b_dur > slowest_full_batch_s:
                slowest_full_batch_s = b_dur

    # 5. Output serialization (only if complete)
    t_ser0 = time.monotonic()
    s3_npy_path = os.path.join(S3_OUT_DIR, "s3_calib_hf_fp32_cls.npy")
    s3_npy_sha = None
    s3_npy_bytes = 0
    if s3_status == "COMPLETE":
        np.save(s3_npy_path, all_cls)
        s3_npy_sha = sha256_file(s3_npy_path)
        s3_npy_bytes = os.path.getsize(s3_npy_path)
    t_ser_s = time.monotonic() - t_ser0
    s3_total_s = time.monotonic() - t_s3_start

    s3_summary = {
        "status": s3_status,
        "batch_size": BATCH_S3,
        "images_completed": completed_images,
        "images_total": n_total,
        "batches_completed": completed_batches,
        "batches_total": n_batches,
        "slowest_full_batch_s": round(slowest_full_batch_s, 6),
        "timings_s": {
            "read_and_sha256_s": round(t_read_sha, 6),
            "decode_pad_resize_s": round(t_decode_pad_resize, 6),
            "hf_proc_and_h2d_s": round(t_hf_h2d, 6),
            "sync_inference_s": round(t_sync_infer, 6),
            "serialization_s": round(t_ser_s, 6),
            "s3_end_to_end_s": round(s3_total_s, 6),
        },
        "throughput_img_per_s": {
            "end_to_end": round(completed_images / s3_total_s, 3) if s3_total_s > 0 else 0.0,
            "sync_inference_only": round(completed_images / t_sync_infer, 3) if t_sync_infer > 0 else 0.0,
            "hf_proc_plus_infer": round(completed_images / (t_hf_h2d + t_sync_infer), 3) if (t_hf_h2d + t_sync_infer) > 0 else 0.0,
        },
        "projected_full_r28_s2_218400_forwards_infer_only_s": round(218400.0 / (completed_images / t_sync_infer), 2) if (t_sync_infer > 0 and completed_images > 0) else None,
        "projected_full_r28_s2_218400_forwards_hf_plus_infer_s": round(218400.0 / (completed_images / (t_hf_h2d + t_sync_infer)), 2) if ((t_hf_h2d + t_sync_infer) > 0 and completed_images > 0) else None,
        "s3_cls_npy_bytes": s3_npy_bytes,
        "s3_cls_npy_sha256": s3_npy_sha,
        "s3_cumulative_s": round(elapsed(), 6),
        **get_cuda_peaks(torch),
    }
    with open(os.path.join(EXP_DIR, "s3_throughput_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s3_summary, f, indent=2)
    emit_stage("S3_COMPLETE", {
        "status": s3_status,
        "images_completed": completed_images,
        "s3_end_to_end_s": s3_summary["timings_s"]["s3_end_to_end_s"],
        "throughput_end_to_end": s3_summary["throughput_img_per_s"]["end_to_end"],
        "s3_cumulative_s": s3_summary["s3_cumulative_s"],
        **get_cuda_peaks(torch),
    })

    print(f"=== R32-C1 GPU RUNNER COMPLETE | S2_D_qual={cand_D_all_ok} | S2_C_qual={cand_C_all_ok} | S2_B_qual={cand_B_all_ok} | S3={s3_status} ({completed_images}/7200 in {s3_total_s:.2f}s) | cum={elapsed():.2f}s ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit_stage("RUNNER_EXCEPTION", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
