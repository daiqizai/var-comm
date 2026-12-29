#!/usr/bin/env python3
"""GPU execution engine for R39-P1 (Frozen Marigold Depth v1.1 + Depth Anything V2 Small on iBims-1).

Strictly enforces R39-REV Section 3:
- Stage 0: Synthetic equivalence check vs official MarigoldDepthPipeline.__call__.
- Stage 1: Full schedule on the 8 calibration scenes ONLY + throughput feasibility check against 1,800 GPU-s cap.
- Stage 2: Full schedule on the 16 sealed evaluation scenes (hard stop if cumulative GPU seconds > 1,800 s).
- Logs real CUDA event timings, wall clock, and process-level peak VRAM (torch + PID-matched nvidia-smi).
- Saves complete raw per-fact CSVs (< 2 MB each) with SHA-256 hashes for independent recomputation (G08).
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from diffusers import DDIMScheduler, MarigoldDepthPipeline
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from codecs_r39 import decode_equal_byte_frame, encode_equal_byte_frame, shift_reflect, unshift_reflect


EXP_DIR = Path(__file__).resolve().parent
PREREG_PATH = EXP_DIR / "prereg_config.json"
DEFAULT_CACHE_DIR = Path(os.environ.get("SEMCOM_R39_CACHE", ".cache/datasets_r39/ibims1"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_seed(salt: str, *parts) -> int:
    msg = "|".join([salt] + [str(p) for p in parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(msg).digest()[:4], "big")


def query_pid_gpu_mem_mib(pid: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return int(parts[1])
    except Exception:
        pass
    return -1


class GPUTimerLedger:
    def __init__(self, hard_cap_sec: float) -> None:
        self.hard_cap_sec = float(hard_cap_sec)
        self.cum_cuda_sec = 0.0
        self.cum_wall_gpu_sec = 0.0
        self.breakdown_cuda_sec: Dict[str, float] = {}
        self.breakdown_wall_sec: Dict[str, float] = {}
        self.counters: Dict[str, int] = {
            "marigold_unet_evals": 0,
            "marigold_vae_encodes": 0,
            "marigold_vae_decodes": 0,
            "marigold_vae_diag_roundtrips": 0,
            "dav2_forward_calls": 0,
        }
        self.peak_allocated_bytes = 0
        self.peak_reserved_bytes = 0
        self.peak_nvsmi_pid_mib = -1

    def record_cuda_span(self, key: str, cuda_sec: float, wall_sec: float) -> None:
        self.cum_cuda_sec += cuda_sec
        self.cum_wall_gpu_sec += wall_sec
        self.breakdown_cuda_sec[key] = self.breakdown_cuda_sec.get(key, 0.0) + cuda_sec
        self.breakdown_wall_sec[key] = self.breakdown_wall_sec.get(key, 0.0) + wall_sec

    def sample_vram(self) -> None:
        if torch.cuda.is_available():
            self.peak_allocated_bytes = max(self.peak_allocated_bytes, int(torch.cuda.max_memory_allocated()))
            self.peak_reserved_bytes = max(self.peak_reserved_bytes, int(torch.cuda.max_memory_reserved()))
            mib = query_pid_gpu_mem_mib(os.getpid())
            if mib > self.peak_nvsmi_pid_mib:
                self.peak_nvsmi_pid_mib = mib

    def effective_gpu_sec(self) -> float:
        return max(self.cum_cuda_sec, self.cum_wall_gpu_sec)

    def check_cap(self, label: str) -> None:
        if self.effective_gpu_sec() > self.hard_cap_sec:
            raise RuntimeError(
                f"HARD_COMPUTE_CAP_EXCEEDED at {label}: "
                f"cuda={self.cum_cuda_sec:.2f}s wall={self.cum_wall_gpu_sec:.2f}s > {self.hard_cap_sec:.1f}s"
            )


def rgb_u8_to_marigold_tensor(
    pipe: MarigoldDepthPipeline, rgb_u8: np.ndarray, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    # Call official MarigoldImageProcessor.preprocess directly with processing_resolution=0
    # and assert zero padding on native 480x640 frames (exact bit-for-bit match to pipeline).
    img_t, padding, orig_res = pipe.image_processor.preprocess(
        Image.fromarray(rgb_u8, mode="RGB"),
        processing_resolution=0,
        resample_method_input="bilinear",
        device=device,
        dtype=dtype,
    )
    if padding != (0, 0) or orig_res != (rgb_u8.shape[0], rgb_u8.shape[1]):
        raise RuntimeError(f"Unexpected Marigold preprocessing: padding={padding}, orig_res={orig_res}")
    return img_t


@torch.no_grad()
def marigold_infer_batch(
    pipe: MarigoldDepthPipeline,
    empty_text_emb: torch.Tensor,
    rgb_u8: np.ndarray,
    seeds: List[int],
    num_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    ledger: GPUTimerLedger,
    timer_key: str,
) -> np.ndarray:
    """Run exact batched Marigold Depth v1.1 inference for one input image across len(seeds) independent noise latents.

    Returns numpy float32 array of shape [M, H, W] in [0, 1] (smaller = closer).
    """
    m = len(seeds)
    h, w, _ = rgb_u8.shape
    assert h % 8 == 0 and w % 8 == 0
    lh, lw = h // 8, w // 8

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev_start.record()

    img_t = rgb_u8_to_marigold_tensor(pipe, rgb_u8, device, dtype)
    enc = pipe.vae.encode(img_t)
    img_lat = enc.latent_dist.mode() * pipe.vae.config.scaling_factor  # [1, 4, lh, lw]
    img_lat_rep = img_lat.repeat(m, 1, 1, 1)

    noises = []
    for sd in seeds:
        g = torch.Generator(device=device)
        g.manual_seed(int(sd))
        noises.append(torch.randn((1, 4, lh, lw), generator=g, device=device, dtype=dtype))
    pred_lat = torch.cat(noises, dim=0)  # [M, 4, lh, lw]

    txt_rep = empty_text_emb.repeat(m, 1, 1)
    pipe.scheduler.set_timesteps(int(num_steps), device=device)
    for t in pipe.scheduler.timesteps:
        unet_in = torch.cat([img_lat_rep, pred_lat], dim=1)  # [M, 8, lh, lw]
        noise_pred = pipe.unet(unet_in, t, encoder_hidden_states=txt_rep, return_dict=False)[0]
        pred_lat = pipe.scheduler.step(noise_pred, t, pred_lat, eta=0.0).prev_sample

    pred = pipe.decode_prediction(pred_lat)  # [M, 1, H, W]
    out_np = pred[:, 0].float().cpu().numpy()

    ev_end.record()
    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    cuda_sec = ev_start.elapsed_time(ev_end) / 1000.0

    ledger.record_cuda_span(timer_key, cuda_sec, wall_sec)
    ledger.counters["marigold_vae_encodes"] += 1
    ledger.counters["marigold_unet_evals"] += m * int(num_steps)
    ledger.counters["marigold_vae_decodes"] += m
    return out_np


@torch.no_grad()
def verify_marigold_equivalence(
    pipe: MarigoldDepthPipeline,
    empty_text_emb: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    ledger: GPUTimerLedger,
) -> float:
    """Stage 0 synthetic unit test: verify our batched runner matches official MarigoldDepthPipeline.__call__."""
    rng = np.random.default_rng(777)
    synth = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    seed = 424242

    # Official pipeline call with explicit latent
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    lat = torch.randn((1, 4, 60, 80), generator=g, device=device, dtype=dtype)

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    res_official = pipe(
        Image.fromarray(synth, mode="RGB"),
        num_inference_steps=1,
        ensemble_size=1,
        processing_resolution=0,
        match_input_resolution=True,
        latents=lat,
        output_type="np",
    ).prediction[0, :, :, 0]
    ev1.record()
    torch.cuda.synchronize()
    ledger.record_cuda_span("stage0_equivalence_check", ev0.elapsed_time(ev1) / 1000.0, time.perf_counter() - t0)

    res_ours = marigold_infer_batch(
        pipe, empty_text_emb, synth, [seed], 1, device, dtype, ledger, "stage0_equivalence_check"
    )[0]
    max_diff = float(np.max(np.abs(res_official.astype(np.float32) - res_ours.astype(np.float32))))
    if max_diff > 5e-3:
        raise RuntimeError(f"Marigold batched runner mismatch vs official pipeline: max_abs_diff={max_diff}")
    print(f"[stage0] Official MarigoldDepthPipeline equivalence VERIFIED: max_abs_diff={max_diff:.6e}")
    return max_diff


@torch.no_grad()
def vae_roundtrip_error_at_facts(
    pipe: MarigoldDepthPipeline,
    rgb_u8: np.ndarray,
    facts: List[Dict],
    dy: int,
    dx: int,
    device: torch.device,
    dtype: torch.dtype,
    ledger: GPUTimerLedger,
    timer_key: str,
) -> np.ndarray:
    """Measure frozen VAE encode-decode pixel L1 error around each fact's endpoints under shift (dy, dx)."""
    shifted = shift_reflect(rgb_u8, dy=dy, dx=dx)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    img_t = rgb_u8_to_marigold_tensor(pipe, shifted, device, dtype)
    lat = pipe.vae.encode(img_t).latent_dist.mode()
    rec = pipe.vae.decode(lat, return_dict=False)[0]
    rec_u8f = ((torch.clamp(rec[0], -1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).float().cpu().numpy()
    ev1.record()
    torch.cuda.synchronize()
    ledger.record_cuda_span(timer_key, ev0.elapsed_time(ev1) / 1000.0, time.perf_counter() - t0)
    ledger.counters["marigold_vae_diag_roundtrips"] += 1

    rec_aligned = unshift_reflect(rec_u8f, dy=dy, dx=dx)
    err_map = np.mean(np.abs(rec_aligned - rgb_u8.astype(np.float32)), axis=2)  # [H, W] in [0, 255]
    errs = np.empty(len(facts), dtype=np.float32)
    for idx, f in enumerate(facts):
        ur, uc, vr, vc = f["u_r"], f["u_c"], f["v_r"], f["v_c"]
        eu = err_map[ur - 1 : ur + 2, uc - 1 : uc + 2].mean()
        ev = err_map[vr - 1 : vr + 2, vc - 1 : vc + 2].mean()
        errs[idx] = 0.5 * (eu + ev)
    return errs


def extract_fact_votes_and_margins(
    depth_maps: np.ndarray,
    facts: List[Dict],
    dy: int,
    dx: int,
    flip_h: bool,
    iqr_lo: float,
    iqr_hi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract votes [M, F] in {0, 1, 2=tie} and standardized signed depth margins [M, F] = (D(v)-D(u))/IQR(D)."""
    m, h, w = depth_maps.shape
    nf = len(facts)
    votes = np.empty((m, nf), dtype=np.int8)
    margins = np.empty((m, nf), dtype=np.float32)

    ur = np.array([f["u_r"] for f in facts], dtype=np.int64)
    uc = np.array([f["u_c"] for f in facts], dtype=np.int64)
    vr = np.array([f["v_r"] for f in facts], dtype=np.int64)
    vc = np.array([f["v_c"] for f in facts], dtype=np.int64)

    if flip_h:
        ur_q, uc_q = ur, (w - 1) - uc
        vr_q, vc_q = vr, (w - 1) - vc
    else:
        # Under shift_reflect(X, dy, dx), original pixel (r, c) resides at (r + dy, c + dx).
        ur_q, uc_q = ur + dy, uc + dx
        vr_q, vc_q = vr + dy, vc + dx

    for i in range(m):
        d = depth_maps[i]
        p_lo, p_hi = np.percentile(d, [iqr_lo, iqr_hi])
        scale = float(p_hi - p_lo) + 1e-6
        du = d[ur_q, uc_q]
        dv = d[vr_q, vc_q]
        diff = dv - du  # positive when u is closer than v (D(u) < D(v))
        margins[i] = (diff / scale).astype(np.float32)
        v = np.where(du < dv, 1, np.where(du > dv, 0, 2)).astype(np.int8)
        votes[i] = v
    return votes, margins


def votes_to_str(arr_1d: np.ndarray) -> str:
    return "".join("T" if int(x) == 2 else str(int(x)) for x in arr_1d)


@torch.no_grad()
def run_dav2_on_image(
    dav2_proc,
    dav2_model,
    rgb_u8: np.ndarray,
    facts: List[Dict],
    device: torch.device,
    iqr_lo: float,
    iqr_hi: float,
    ledger: GPUTimerLedger,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen Depth Anything V2 Small (disparity: higher = closer) and extract ordering votes & margins."""
    h, w, _ = rgb_u8.shape
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    inputs = dav2_proc(images=Image.fromarray(rgb_u8, mode="RGB"), return_tensors="pt").to(device)
    pred = dav2_model(**inputs).predicted_depth  # [1, h', w']
    pred_up = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    )[0, 0]
    # Negate disparity so smaller = closer, aligning polarity with depth D(u) < D(v)
    depth_surrogate = (-pred_up).float().cpu().numpy()[None, :, :]
    ev1.record()
    torch.cuda.synchronize()
    ledger.record_cuda_span("dav2_small", ev0.elapsed_time(ev1) / 1000.0, time.perf_counter() - t0)
    ledger.counters["dav2_forward_calls"] += 1

    votes, margins = extract_fact_votes_and_margins(depth_surrogate, facts, 0, 0, False, iqr_lo, iqr_hi)
    return votes[0], margins[0]


def load_manifests() -> Tuple[List[Dict], Dict[str, List[Dict]]]:
    scenes = []
    with (EXP_DIR / "scene_manifest.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            row["scene_idx_in_split"] = int(row["scene_idx_in_split"])
            row["scene_idx_global"] = int(row["scene_idx_global"])
            scenes.append(row)
    facts_by_scene: Dict[str, List[Dict]] = {}
    with (EXP_DIR / "fact_manifest.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            for k in ("fact_idx", "edge_r", "edge_c", "u_r", "u_c", "v_r", "v_c", "gt_label"):
                row[k] = int(row[k])
            for k in ("gt_depth_u", "gt_depth_v", "gt_abs_diff"):
                row[k] = float(row[k])
            facts_by_scene.setdefault(row["scene_id"], []).append(row)
    for sid in facts_by_scene:
        facts_by_scene[sid].sort(key=lambda x: x["fact_idx"])
    return scenes, facts_by_scene


def process_scene(
    scene_row: Dict,
    facts: List[Dict],
    cfg: Dict,
    cache_dir: Path,
    pipe: MarigoldDepthPipeline,
    empty_text_emb: torch.Tensor,
    dav2_proc,
    dav2_model,
    device: torch.device,
    dtype: torch.dtype,
    ledger: GPUTimerLedger,
    codec_rows: List[Dict],
    int_a_vote_rows: List[Dict],
    int_a_margin_rows: List[Dict],
    int_b_rows: List[Dict],
    int_c_rows: List[Dict],
    vae_rows: List[Dict],
    run_vae_diag: bool,
) -> None:
    sid = scene_row["scene_id"]
    split = scene_row["split"]
    gidx = scene_row["scene_idx_global"]
    codec_cfg = cfg["codecs"]
    int_a_cfg = cfg["interventions"]["A_phase_mixing"]
    int_b_cfg = cfg["interventions"]["B_codec_origin"]
    int_c_cfg = cfg["interventions"]["C_controls"]
    iqr_lo = float(cfg["statistics"]["iqr_low_pct"])
    iqr_hi = float(cfg["statistics"]["iqr_high_pct"])

    npz = np.load(cache_dir / "active24" / f"{sid}.npz")
    rgb_orig = np.ascontiguousarray(npz["rgb"], dtype=np.uint8)
    h, w, _ = rgb_orig.shape

    # 1. Encode and decode equal-byte (12,288 B) streams for a=0 across JPEG, JPEG2000, WebP, plus RGB control
    decoded_a0: Dict[str, np.ndarray] = {"RGB": rgb_orig}
    for arm in codec_cfg["rate_matched_arms"]:
        ef = encode_equal_byte_frame(rgb_orig, arm, codec_cfg)
        dec_codec, dec_rgb = decode_equal_byte_frame(ef.packet, (h, w))
        assert dec_codec == arm
        decoded_a0[arm] = dec_rgb
        psnr = float(
            10.0
            * np.log10(
                255.0**2 / (float(np.mean((rgb_orig.astype(np.float64) - dec_rgb.astype(np.float64)) ** 2)) + 1e-12)
            )
        )
        codec_rows.append(
            {
                "split": split,
                "scene_id": sid,
                "arm": arm,
                "codec_origin_a": 0,
                "total_bytes": ef.total_bytes,
                "header_bytes": ef.header_bytes,
                "useful_payload_bytes": ef.useful_payload_bytes,
                "padding_bytes": ef.padding_bytes,
                "quality_param": f"{ef.quality_param:.4f}",
                "psnr_db": f"{psnr:.4f}",
                "packet_sha256_prefix": ef.packet_sha256[:16],
            }
        )

    # 2. Intervention A: 8 horizontal shifts j in {0..7} x 8 seeds k in {0..7} across all 4 arms
    # Store a=0, b in {0,4} first-4-seed votes to reuse seamlessly in Intervention B and Flip TTA!
    reused_ab_votes: Dict[Tuple[str, int], np.ndarray] = {}
    reused_flip_unflipped_votes: np.ndarray | None = None
    reused_flip_unflipped_margins: np.ndarray | None = None

    for arm in int_a_cfg["arms"]:
        y_img = decoded_a0[arm]
        votes_mat = np.empty((8, 8, len(facts)), dtype=np.int8)
        margins_mat = np.empty((8, 8, len(facts)), dtype=np.float32)

        for j in int_a_cfg["shifts_dx"]:
            shifted = shift_reflect(y_img, dy=0, dx=j)
            seeds = [make_seed(int_a_cfg["seed_salt"], gidx, j, k) for k in range(8)]
            dmaps = marigold_infer_batch(
                pipe, empty_text_emb, shifted, seeds, 1, device, dtype, ledger, f"intA_{split}_{arm}"
            )
            v, mg = extract_fact_votes_and_margins(dmaps, facts, dy=0, dx=j, flip_h=False, iqr_lo=iqr_lo, iqr_hi=iqr_hi)
            votes_mat[j] = v
            margins_mat[j] = mg
            if j in (0, 4) and arm in int_b_cfg["arms"]:
                reused_ab_votes[(arm, j)] = v[:4].copy()
            if j == 0 and arm == int_c_cfg["flip_tta_arm"]:
                reused_flip_unflipped_votes = v[:4].copy()
                reused_flip_unflipped_margins = mg[:4].copy()

        # Save raw 64-vote string + fixed/mixed ensemble signed mean margins per fact
        for fi, fact in enumerate(facts):
            v64 = votes_mat[:, :, fi].reshape(-1)  # row-major j=0..7, k=0..7
            int_a_vote_rows.append(
                {
                    "split": split,
                    "scene_id": sid,
                    "arm": arm,
                    "fact_idx": fi,
                    "gt_label": fact["gt_label"],
                    "votes_64": votes_to_str(v64),
                }
            )
            mg_row = {
                "split": split,
                "scene_id": sid,
                "arm": arm,
                "fact_idx": fi,
                "gt_label": fact["gt_label"],
            }
            for j in range(8):
                mg_row[f"m_F{j}"] = f"{float(np.mean(margins_mat[j, :, fi])):.5f}"
            for g in range(8):
                m_vals = [margins_mat[j, (j + g) % 8, fi] for j in range(8)]
                mg_row[f"m_M{g}"] = f"{float(np.mean(m_vals)):.5f}"
            int_a_margin_rows.append(mg_row)

    # 3. Intervention B: Independent codec-origin manipulation a in {0,4}, b in {0,4,8,12} across JPEG, JP2, RGB
    rgb_shift4 = shift_reflect(rgb_orig, dy=0, dx=4)
    decoded_a4: Dict[str, np.ndarray] = {"RGB": unshift_reflect(rgb_shift4, dy=0, dx=4)}
    for arm in ("JPEG", "JPEG2000"):
        ef4 = encode_equal_byte_frame(rgb_shift4, arm, codec_cfg)
        dec_codec, dec_rgb4 = decode_equal_byte_frame(ef4.packet, (h, w))
        assert dec_codec == arm
        y4 = unshift_reflect(dec_rgb4, dy=0, dx=4)
        decoded_a4[arm] = y4
        codec_rows.append(
            {
                "split": split,
                "scene_id": sid,
                "arm": arm,
                "codec_origin_a": 4,
                "total_bytes": ef4.total_bytes,
                "header_bytes": ef4.header_bytes,
                "useful_payload_bytes": ef4.useful_payload_bytes,
                "padding_bytes": ef4.padding_bytes,
                "quality_param": f"{ef4.quality_param:.4f}",
                "psnr_db": f"{float(10.0 * np.log10(255.0**2 / (float(np.mean((rgb_shift4.astype(np.float64) - dec_rgb4.astype(np.float64)) ** 2)) + 1e-12))):.4f}",
                "packet_sha256_prefix": ef4.packet_sha256[:16],
            }
        )

    for arm in int_b_cfg["arms"]:
        cell_votes: Dict[Tuple[int, int], np.ndarray] = {
            (0, 0): reused_ab_votes[(arm, 0)],
            (0, 4): reused_ab_votes[(arm, 4)],
        }
        for a, b in int_b_cfg["additional_cells"]:
            y_src = decoded_a0[arm] if a == 0 else decoded_a4[arm]
            shifted = shift_reflect(y_src, dy=0, dx=b)
            seeds = [make_seed(int_b_cfg["seed_salt"], gidx, a, b, m) for m in range(4)]
            dmaps = marigold_infer_batch(
                pipe, empty_text_emb, shifted, seeds, 1, device, dtype, ledger, f"intB_{split}_{arm}"
            )
            v, _ = extract_fact_votes_and_margins(dmaps, facts, dy=0, dx=b, flip_h=False, iqr_lo=iqr_lo, iqr_hi=iqr_hi)
            cell_votes[(a, b)] = v

        for fi, fact in enumerate(facts):
            gt = fact["gt_label"]
            row = {
                "split": split,
                "scene_id": sid,
                "arm": arm,
                "fact_idx": fi,
                "gt_label": gt,
            }
            for a in (0, 4):
                for b in (0, 4, 8, 12):
                    vv = cell_votes[(a, b)][:, fi]
                    row[f"v_a{a}_b{b}"] = votes_to_str(vv)
                    corr = np.where(vv == 2, 0.5, (vv == gt).astype(np.float64))
                    row[f"p_a{a}_b{b}"] = f"{float(np.mean(corr)):.6f}"
            int_b_rows.append(row)

    # 4. Intervention C: Vertical controls (dy in {4, 8} on JPEG & RGB, 4 noises each)
    vert_votes: Dict[Tuple[str, int], np.ndarray] = {}
    for arm in int_c_cfg["vertical_arms"]:
        y_src = decoded_a0[arm]
        for dy in int_c_cfg["vertical_shifts_dy"]:
            shifted = shift_reflect(y_src, dy=dy, dx=0)
            seeds = [make_seed(int_c_cfg["vertical_seed_salt"], gidx, dy, m) for m in range(4)]
            dmaps = marigold_infer_batch(
                pipe, empty_text_emb, shifted, seeds, 1, device, dtype, ledger, f"intC_vert_{split}_{arm}"
            )
            v, _ = extract_fact_votes_and_margins(dmaps, facts, dy=dy, dx=0, flip_h=False, iqr_lo=iqr_lo, iqr_hi=iqr_hi)
            vert_votes[(arm, dy)] = v

    # 5. Flip TTA (4 additional flipped predictions on JPEG, paired with 4 unflipped from A j=0 k=0..3)
    jpeg_flipped = np.ascontiguousarray(decoded_a0["JPEG"][:, ::-1, :])
    flip_seeds = [make_seed(int_c_cfg["flip_tta_seed_salt"], gidx, m) for m in range(4)]
    flip_dmaps = marigold_infer_batch(
        pipe, empty_text_emb, jpeg_flipped, flip_seeds, 1, device, dtype, ledger, f"intC_flip_{split}_JPEG"
    )
    flip_v, flip_mg = extract_fact_votes_and_margins(
        flip_dmaps, facts, dy=0, dx=0, flip_h=True, iqr_lo=iqr_lo, iqr_hi=iqr_hi
    )
    assert reused_flip_unflipped_votes is not None and reused_flip_unflipped_margins is not None
    flip_all_v = np.concatenate([reused_flip_unflipped_votes, flip_v], axis=0)  # [8, F]
    flip_all_mg = np.concatenate([reused_flip_unflipped_margins, flip_mg], axis=0)  # [8, F]

    # 6. Two-step DDIM (4 samples = 8 denoiser evals) & Four-step DDIM (2 samples = 8 denoiser evals) on JPEG
    s2_seeds = [make_seed(int_c_cfg["multistep_seed_salt"], gidx, 2, m) for m in range(4)]
    dmaps_2s = marigold_infer_batch(
        pipe, empty_text_emb, decoded_a0["JPEG"], s2_seeds, 2, device, dtype, ledger, f"intC_2step_{split}_JPEG"
    )
    v_2s, mg_2s = extract_fact_votes_and_margins(dmaps_2s, facts, dy=0, dx=0, flip_h=False, iqr_lo=iqr_lo, iqr_hi=iqr_hi)

    s4_seeds = [make_seed(int_c_cfg["multistep_seed_salt"], gidx, 4, m) for m in range(2)]
    dmaps_4s = marigold_infer_batch(
        pipe, empty_text_emb, decoded_a0["JPEG"], s4_seeds, 4, device, dtype, ledger, f"intC_4step_{split}_JPEG"
    )
    v_4s, mg_4s = extract_fact_votes_and_margins(dmaps_4s, facts, dy=0, dx=0, flip_h=False, iqr_lo=iqr_lo, iqr_hi=iqr_hi)

    # 7. Depth Anything V2 Small on all 4 arms
    dav2_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for arm in cfg["codecs"]["arms"]:
        dav2_res[arm] = run_dav2_on_image(
            dav2_proc, dav2_model, decoded_a0[arm], facts, device, iqr_lo, iqr_hi, ledger
        )

    for fi, fact in enumerate(facts):
        row = {
            "split": split,
            "scene_id": sid,
            "fact_idx": fi,
            "gt_label": fact["gt_label"],
            "vert_JPEG_dy4": votes_to_str(vert_votes[("JPEG", 4)][:, fi]),
            "vert_JPEG_dy8": votes_to_str(vert_votes[("JPEG", 8)][:, fi]),
            "vert_RGB_dy4": votes_to_str(vert_votes[("RGB", 4)][:, fi]),
            "vert_RGB_dy8": votes_to_str(vert_votes[("RGB", 8)][:, fi]),
            "flip_tta_8v": votes_to_str(flip_all_v[:, fi]),
            "flip_tta_margin": f"{float(np.mean(flip_all_mg[:, fi])):.5f}",
            "ddim2s_4v": votes_to_str(v_2s[:, fi]),
            "ddim2s_margin": f"{float(np.mean(mg_2s[:, fi])):.5f}",
            "ddim4s_2v": votes_to_str(v_4s[:, fi]),
            "ddim4s_margin": f"{float(np.mean(mg_4s[:, fi])):.5f}",
        }
        for arm in cfg["codecs"]["arms"]:
            dv, dmg = dav2_res[arm]
            row[f"dav2_{arm}_vote"] = "T" if int(dv[fi]) == 2 else str(int(dv[fi]))
            row[f"dav2_{arm}_margin"] = f"{float(dmg[fi]):.5f}"
        int_c_rows.append(row)

    # 8. Optional Frozen VAE Encode-Decode Diagnostic (localization of periodic degradation inside VAE)
    if run_vae_diag:
        for arm in int_c_cfg["vae_diag_arms"]:
            y0 = decoded_a0[arm]
            y4 = decoded_a4[arm]
            err_j = [
                vae_roundtrip_error_at_facts(pipe, y0, facts, 0, j, device, dtype, ledger, f"vae_diag_{split}")
                for j in range(8)
            ]
            # Codec-origin interaction on VAE pixel L1 error: a in {0,4}, b in {0,4,8,12}
            # Note (0,0) and (0,4) already computed in err_j[0] and err_j[4]
            err_ab = {
                (0, 0): err_j[0],
                (0, 4): err_j[4],
                (0, 8): vae_roundtrip_error_at_facts(pipe, y0, facts, 0, 8, device, dtype, ledger, f"vae_diag_{split}"),
                (0, 12): vae_roundtrip_error_at_facts(pipe, y0, facts, 0, 12, device, dtype, ledger, f"vae_diag_{split}"),
                (4, 0): vae_roundtrip_error_at_facts(pipe, y4, facts, 0, 0, device, dtype, ledger, f"vae_diag_{split}"),
                (4, 4): vae_roundtrip_error_at_facts(pipe, y4, facts, 0, 4, device, dtype, ledger, f"vae_diag_{split}"),
                (4, 8): vae_roundtrip_error_at_facts(pipe, y4, facts, 0, 8, device, dtype, ledger, f"vae_diag_{split}"),
                (4, 12): vae_roundtrip_error_at_facts(pipe, y4, facts, 0, 12, device, dtype, ledger, f"vae_diag_{split}"),
            }
            for fi in range(len(facts)):
                vrow = {"split": split, "scene_id": sid, "arm": arm, "fact_idx": fi}
                for j in range(8):
                    vrow[f"vae_l1_j{j}"] = f"{float(err_j[j][fi]):.4f}"
                for a in (0, 4):
                    for b in (0, 4, 8, 12):
                        vrow[f"vae_l1_a{a}_b{b}"] = f"{float(err_ab[(a, b)][fi]):.4f}"
                vae_rows.append(vrow)


def write_csv(path: Path, rows: List[Dict]) -> str:
    if not rows:
        return ""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return sha256_file(path)


def main() -> None:
    cache_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CACHE_DIR
    cfg = json.loads(PREREG_PATH.read_text())
    scenes, facts_by_scene = load_manifests()
    cal_scenes = [s for s in scenes if s["split"] == "calibration"]
    eval_scenes = [s for s in scenes if s["split"] == "evaluation"]
    assert len(cal_scenes) == cfg["population"]["num_cal_scenes"]
    assert len(eval_scenes) == cfg["population"]["num_eval_scenes"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for R39-P1.")
    device = torch.device("cuda:0")
    dtype = torch.float16
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[run_r39_p1] Starting on {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    ledger = GPUTimerLedger(hard_cap_sec=cfg["compute_budget"]["hard_cap_gpu_seconds"])

    # Load frozen models pinned to exact HF commit SHAs
    t_load0 = time.perf_counter()
    m_cfg = cfg["models"]["marigold"]
    pipe = MarigoldDepthPipeline.from_pretrained(
        m_cfg["repo_id"],
        revision=m_cfg["revision"],
        torch_dtype=dtype,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing=m_cfg["timestep_spacing"])
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.eval()
    pipe.unet.eval()
    pipe.text_encoder.eval()

    text_inputs = pipe.tokenizer(
        "",
        padding="do_not_pad",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        empty_text_emb = pipe.text_encoder(text_inputs.input_ids.to(device))[0].to(device=device, dtype=dtype)

    d_cfg = cfg["models"]["dav2_small"]
    dav2_proc = AutoImageProcessor.from_pretrained(d_cfg["repo_id"], revision=d_cfg["revision"])
    dav2_model = AutoModelForDepthEstimation.from_pretrained(
        d_cfg["repo_id"], revision=d_cfg["revision"]
    ).to(device)
    dav2_model.eval()
    load_wall_sec = time.perf_counter() - t_load0
    print(f"[run_r39_p1] Loaded frozen Marigold v1.1 + Depth Anything V2 Small in {load_wall_sec:.2f}s")

    # Stage 0: Verify equivalence vs official MarigoldDepthPipeline.__call__
    equiv_max_diff = verify_marigold_equivalence(pipe, empty_text_emb, device, dtype, ledger)
    ledger.sample_vram()

    codec_rows: List[Dict] = []
    int_a_vote_rows: List[Dict] = []
    int_a_margin_rows: List[Dict] = []
    int_b_rows: List[Dict] = []
    int_c_rows: List[Dict] = []
    vae_rows: List[Dict] = []

    # Stage 1: Calibration scenes ONLY + throughput feasibility gate
    t_cal_start_cuda = ledger.cum_cuda_sec
    t_cal_start_wall = ledger.cum_wall_gpu_sec
    for idx, srow in enumerate(cal_scenes):
        print(f"[stage1-cal] Scene {idx+1}/{len(cal_scenes)}: {srow['scene_id']}")
        process_scene(
            srow,
            facts_by_scene[srow["scene_id"]],
            cfg,
            cache_dir,
            pipe,
            empty_text_emb,
            dav2_proc,
            dav2_model,
            device,
            dtype,
            ledger,
            codec_rows,
            int_a_vote_rows,
            int_a_margin_rows,
            int_b_rows,
            int_c_rows,
            vae_rows,
            run_vae_diag=True,
        )
        ledger.sample_vram()
        ledger.check_cap(f"cal_scene_{idx+1}")

    cal_cuda_sec = ledger.cum_cuda_sec - t_cal_start_cuda
    cal_wall_sec = ledger.cum_wall_gpu_sec - t_cal_start_wall
    cal_eff_sec = max(cal_cuda_sec, cal_wall_sec)
    projected_total_gpu_sec = ledger.effective_gpu_sec() + 2.0 * cal_eff_sec
    cal_marigold_evals = ledger.counters["marigold_unet_evals"] - 1  # subtract stage0 check
    throughput_evals_per_sec = cal_marigold_evals / max(cal_eff_sec, 1e-6)
    print(
        f"[stage1-cal] COMPLETE: cal_cuda={cal_cuda_sec:.2f}s cal_wall={cal_wall_sec:.2f}s "
        f"throughput={throughput_evals_per_sec:.2f} evals/s projected_total={projected_total_gpu_sec:.2f}s "
        f"(cap={ledger.hard_cap_sec:.1f}s)"
    )

    # Sanity-check polarity on calibration scenes ONLY (RGB arm) before opening eval
    cal_marigold_acc = []
    for r in int_a_vote_rows:
        if r["split"] == "calibration" and r["arm"] == "RGB":
            v0 = r["votes_64"][:8]
            gt = str(r["gt_label"])
            cal_marigold_acc.append(sum(1.0 if ch == gt else (0.5 if ch == "T" else 0.0) for ch in v0) / 8.0)
    cal_dav2_acc = []
    for r in int_c_rows:
        if r["split"] == "calibration":
            ch = r["dav2_RGB_vote"]
            gt = str(r["gt_label"])
            cal_dav2_acc.append(1.0 if ch == gt else (0.5 if ch == "T" else 0.0))
    print(
        f"[stage1-cal] Polarity sanity check (RGB cal8): "
        f"Marigold_j0_acc={np.mean(cal_marigold_acc):.4f}, DAV2_acc={np.mean(cal_dav2_acc):.4f}"
    )
    if float(np.mean(cal_marigold_acc)) < 0.55 or float(np.mean(cal_dav2_acc)) < 0.55:
        raise RuntimeError(
            f"Polarity sanity check FAILED on cal8: Marigold={np.mean(cal_marigold_acc):.4f}, "
            f"DAV2={np.mean(cal_dav2_acc):.4f}"
        )

    status = "COMPLETED"
    if projected_total_gpu_sec > ledger.hard_cap_sec:
        status = "FEASIBILITY_FAILURE_PROJECTED_CAP"
        print(f"[stage1-cal] STOPPING: projected {projected_total_gpu_sec:.1f}s > {ledger.hard_cap_sec:.1f}s cap!")
    else:
        # Stage 2: Sealed evaluation scenes (16 scenes)
        run_vae_eval = (ledger.hard_cap_sec - projected_total_gpu_sec) >= float(
            cfg["interventions"]["C_controls"]["vae_diag_min_remaining_gpu_sec"]
        )
        for idx, srow in enumerate(eval_scenes):
            print(f"[stage2-eval] Scene {idx+1}/{len(eval_scenes)}: {srow['scene_id']}")
            process_scene(
                srow,
                facts_by_scene[srow["scene_id"]],
                cfg,
                cache_dir,
                pipe,
                empty_text_emb,
                dav2_proc,
                dav2_model,
                device,
                dtype,
                ledger,
                codec_rows,
                int_a_vote_rows,
                int_a_margin_rows,
                int_b_rows,
                int_c_rows,
                vae_rows,
                run_vae_diag=run_vae_eval,
            )
            ledger.sample_vram()
            ledger.check_cap(f"eval_scene_{idx+1}")

    # Persist all immutable raw per-unit CSVs (G08)
    csv_hashes = {
        "codec_byte_ledger.csv": write_csv(EXP_DIR / "codec_byte_ledger.csv", codec_rows),
        "raw_intervention_a_votes.csv": write_csv(EXP_DIR / "raw_intervention_a_votes.csv", int_a_vote_rows),
        "raw_intervention_a_margins.csv": write_csv(EXP_DIR / "raw_intervention_a_margins.csv", int_a_margin_rows),
        "raw_intervention_b_cells.csv": write_csv(EXP_DIR / "raw_intervention_b_cells.csv", int_b_rows),
        "raw_intervention_c_controls.csv": write_csv(EXP_DIR / "raw_intervention_c_controls.csv", int_c_rows),
        "raw_vae_diagnostic.csv": write_csv(EXP_DIR / "raw_vae_diagnostic.csv", vae_rows),
    }

    compute_ledger = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pid": os.getpid(),
        "model_load_wall_sec": round(load_wall_sec, 4),
        "stage0_equivalence_max_abs_diff": equiv_max_diff,
        "cal8_cuda_sec": round(cal_cuda_sec, 4),
        "cal8_wall_gpu_sec": round(cal_wall_sec, 4),
        "cal8_throughput_evals_per_sec": round(throughput_evals_per_sec, 4),
        "projected_total_gpu_sec_from_cal8": round(projected_total_gpu_sec, 4),
        "cal8_polarity_check": {
            "marigold_rgb_j0_acc": round(float(np.mean(cal_marigold_acc)), 6),
            "dav2_rgb_acc": round(float(np.mean(cal_dav2_acc)), 6),
        },
        "cumulative_cuda_sec": round(ledger.cum_cuda_sec, 4),
        "cumulative_wall_gpu_sec": round(ledger.cum_wall_gpu_sec, 4),
        "effective_gpu_sec": round(ledger.effective_gpu_sec(), 4),
        "effective_gpu_minutes": round(ledger.effective_gpu_sec() / 60.0, 4),
        "hard_cap_gpu_seconds": ledger.hard_cap_sec,
        "within_cap": ledger.effective_gpu_sec() <= ledger.hard_cap_sec,
        "peak_vram_torch_allocated_mib": round(ledger.peak_allocated_bytes / (1024.0**2), 2),
        "peak_vram_torch_reserved_mib": round(ledger.peak_reserved_bytes / (1024.0**2), 2),
        "peak_vram_nvsmi_pid_mib": ledger.peak_nvsmi_pid_mib,
        "counters": ledger.counters,
        "breakdown_cuda_sec": {k: round(v, 4) for k, v in sorted(ledger.breakdown_cuda_sec.items())},
        "breakdown_wall_sec": {k: round(v, 4) for k, v in sorted(ledger.breakdown_wall_sec.items())},
        "csv_sha256": csv_hashes,
    }
    (EXP_DIR / "compute_ledger.json").write_text(json.dumps(compute_ledger, indent=2) + "\n")
    print(
        f"[run_r39_p1] FINISHED status={status} cuda={ledger.cum_cuda_sec:.2f}s "
        f"wall={ledger.cum_wall_gpu_sec:.2f}s ({ledger.effective_gpu_sec()/60.0:.3f} GPU-min), "
        f"peak_vram_alloc={compute_ledger['peak_vram_torch_allocated_mib']} MiB, "
        f"nvsmi_pid={compute_ledger['peak_vram_nvsmi_pid_mib']} MiB, "
        f"unet_evals={ledger.counters['marigold_unet_evals']}"
    )
    del pipe, dav2_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
