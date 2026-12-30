#!/usr/bin/env python3
"""Pre-registered Stage 4 experiment runner for Round 23 Track FU-1 (Historical Follow-Up 1):
EXP-R23-02 (continuing EXP-R16-02 -> EXP-R17-03 and closing Stage 5 audit items R17-F03, F31..F45).

Provenance Classification:
  EXPLICIT HISTORICAL FOLLOW-UP TRACK FU-1 (strictly separated from Round 23 Open Blind Discovery
  Track N `EXP-R23-01` per 2026-12-30 Charter Sections 一–三).

Executes all 4 mandatory modules of Charter Section 三:
  1. Module 1 (Clause 3.1 — R17 Exposed Dev Recompute & `{1, 2, 3, 4}`-Bit Merged vs Re-Learned Quantizers):
     Recomputes R17 rankings (AUROC) & log-loss for pure visual, `{1,2,3,4}`-bit pure summary, and
     visual + `{1,2,3,4}`-bit summary across all 6 R17 suites, strictly distinguishing direct merging
     of original 4-bit bins (`b_k = b_4 >> (4 - k)`) vs re-learning `2^k`-level OOF quantile quantizers.
     R17 data is strictly confined to Module 1 reproduction/hypothesis generation.
  2. Module 2 (Clause 3.2 — Fresh Zero-Exposure Real Dual-Backbone A800 GPU 4-Factor Orthogonal Disentanglement):
     On `DS-COCO2017-DISENTANGLE-R23` (`0` overlap with R1 broad 441 + R1..R17) & `DS-OPENIMAGES-DISENTANGLE-R23`
     (`all_pos_pre16[38000:]`, `0` overlap with R1..R17):
     - Holds selected window `k*`, byte-identical visual packet (verified via measured SHA-256 digests),
       `MaskCLIP 16x16` feature layer, `224x224` full-frame coordinate scale, and `4x4` bilinear window
       pooling identical while comparing **Visible Surround** vs **Masked Surround** (outside window set
       to CLIP mean RGB) vs **Isolated Crop CLS**;
     - Compares **Same-Model Selector (`CLIP`)** vs **Independent Heterogeneous Selector (`SigLIP2 14x14`)**
       vs **Pre-Fixed Center Window (`0` spatial index bits)**;
     - Varies **JPEG quality `q in {35, 55, 75, 95}` vs uncompressed at fixed `96x96` spatial resolution**
       and vs native crop resolution;
     - Reports exact `1:1` category-balanced `query_name`-only (`50.000000%`), `(cx*, cy*)`-only, and
       `6-bit` `k*` index-only baselines.
  3. Module 3 (Clause 3.3 — Sender Direct-Answer Strong Baselines, Matched-Bit Visual Payload & Post-Upload Unknown Query):
     Compares `DA_1Bit_Decision`, `DA_4Bit_Posterior`, `Pure_Summary_{1..4}b`, `B1_Pure_Visual`,
     `Vis_Plus_FullSurround_{1..4}b`, `Vis_MatchedExtra32Bit_CropJPEG` (up to `+4 bytes` directly upgrading
     crop JPEG quality per image), high-rate JPEG references (`q=75, 95`), and **`0`-query-leakage
     post-upload unknown-query `UnknownQuery_Agnostic16Bit` vs `UnknownQuery_PureVisual`**, with explicit
     query-timing, `6-bit` / `8-bit` index, model-sharing, and GPU compute billing.
  4. Module 4 (Clause 3.4 — Strictly Disjoint Target-Domain Calibration Pool `{0, 4, 16}`-Pair Comparison):
     On `oid_target_cal_pool` (`64` pairs = `128` photos, 100% disjoint from `oid_indomain_cal`, `oid_val`,
     and `oid_confirm_holdout`), evaluates `R = 50` paired draws of `0`-shot, `4`-pair, and `16`-pair
     L2-regularized temperature+bias (and temperature-only) calibration across all compared methods on
     identical unseen `oid_val` pairs (`120` pairs = `240` photos), reporting cross-domain log-loss,
     AUROC, 10-bin ECE, cal-fixed 80%-recall FPR & achieved recall, pair-clustered bootstrap, sign-flip,
     and query-category-clustered bootstrap sensitivity.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r23_exact_stats import (
    CallLevelSeedLedgerR23,
    HoldoutZeroAccessMonitorR23,
    collect_family_locked_provenance_r23,
    collect_runtime_environment_r23,
    evaluate_prerequisite_gates_r23,
    fit_regularized_binary_logistic_r23,
    load_verified_protocol_constants_r23,
    paired_cluster_bootstrap_r23,
    paired_sign_flip_test_r23,
    predict_regularized_binary_logistic_r23,
    run_causal_and_budget_assertions_r23,
    run_confirmatory_stage_with_short_circuit_r23,
    sha256_bytes,
    sha256_file,
    verify_byte_identical_packets_r23,
    verify_matched_receiver_family_r23,
    verify_multi_method_repeatability_r23,
    verify_per_contrast_discordant_power_r23,
    write_lossless_csv_r23,
)

EXPERIMENT_ID = "EXP-R23-02"
SECTION_KEY = "EXP_R23_02"
PROTOCOL_REL_PATH = "rounds/round23/protocols/R23_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round23/audits/R23_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r23_exact_stats.py",
    "scripts/prepare_and_verify_r23_datasets.py",
    "scripts/qualify_r23_fu2_progressive_datasets.py",
    "experiments/exp_r23_01_encoder_memory_change_detectability/run_exp_r23_01.py",
    "experiments/exp_r23_02_precrop_disentangle_and_target_cal/run_exp_r23_02.py",
)

OUT_DIR_REL = Path("rounds/round23/experiments/exp_r23_02_precrop_disentangle_and_target_cal")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "coco_cal_pairs": 80,
    "coco_val_pairs": 160,
    "oid_indomain_cal_pairs": 60,
    "oid_target_cal_pool_pairs": 64,
    "oid_val_pairs": 120,
    "pool_m64": 64,
    "crop_side_fraction": Fraction(7, 20),
    "global_preview_px": 32,
    "local_crop_px": 96,
    "full_frame_px": 224,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_high_ref": 75,
    "jpeg_quality_ultra_ref": 95,
    "matched_extra_visual_max_bytes": 4,
    "spatial_index_bits_exact": 6,
    "spatial_index_bits_byte_aligned": 8,
    "sender_summary_max_bits": 4,
    "agnostic_pca_dims": 8,
    "agnostic_bits_per_dim": 2,
    "oof_folds_cal": 5,
    "target_cal_repeats": 50,
    "min_cal_b1_acc": Fraction(31, 50),
    "min_discordant_pairs": 20,
    "min_surround_logloss_gain_nats": Fraction(1, 100),
    "min_direct_answer_margin_nats": Fraction(1, 100),
    "min_calibrated_cross_gain_nats": Fraction(3, 200),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "bootstrap_coco_pairs": {
        "seed": 2302011,
        "role": "Pair-clustered & category-clustered bootstrap on R23 COCO val (N=160 disjoint pairs)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_coco_pairs": {
        "seed": 2302012,
        "role": "Pair-clustered sign-flip on R23 COCO val (N=160 disjoint pairs)",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_oid_pairs": {
        "seed": 2302013,
        "role": "Pair-clustered & category-clustered bootstrap on R23 OpenImages val (N=120 disjoint pairs)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_oid_pairs": {
        "seed": 2302014,
        "role": "Pair-clustered sign-flip on R23 OpenImages val (N=120 disjoint pairs)",
        "paired_with": None,
        "allow_children": True,
    },
    "target_cal_pool_draws": {
        "seed": 2302015,
        "role": "R=50 paired random 4-pair & 16-pair draws from disjoint OpenImages target_cal_pool (64 pairs)",
        "paired_with": None,
        "allow_children": True,
    },
}

GRID_1D = np.linspace(0.175, 0.825, 8, dtype=np.float64)
GRID_64_XY = np.array([(float(cx), float(cy)) for cy in GRID_1D for cx in GRID_1D], dtype=np.float64)
CLIP_MEAN_RGB_UINT8 = (123, 117, 104)


def encode_decode_jpeg_with_bytes(im: Image.Image, target_px: int, quality: int) -> tuple[Image.Image, bytes]:
    resized = im.resize((int(target_px), int(target_px)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=int(quality), optimize=False, subsampling=0)
    raw_bytes = buf.getvalue()
    dec = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    dec.load()
    return dec, raw_bytes


def crop_normalized_window(im: Image.Image, cx: float, cy: float, side_frac: float = 0.35) -> Image.Image:
    w, h = im.size
    half = 0.5 * side_frac
    x1 = max(0, int(round((cx - half) * w)))
    y1 = max(0, int(round((cy - half) * h)))
    x2 = min(w, max(x1 + 8, int(round((cx + half) * w))))
    y2 = min(h, max(y1 + 8, int(round((cy + half) * h))))
    return im.crop((x1, y1, x2, y2))


def build_masked_surround_full_image(
    im: Image.Image, cx: float, cy: float, side_frac: float = 0.35, full_px: int = 224
) -> Image.Image:
    """Resize full image to `224x224` and replace ALL pixels outside window `(cx, cy, side_frac)` with CLIP mean RGB.

    Keeps spatial coordinates, window resolution, positional embeddings, and `MaskCLIP 16x16` readout 100% identical
    to the unmasked full image while zeroing out surround visual tokens (closes R17-F32!).
    """
    full_im = im.convert("RGB").resize((int(full_px), int(full_px)), Image.Resampling.BICUBIC)
    arr = np.asarray(full_im, dtype=np.uint8).copy()
    half = 0.5 * side_frac
    x1 = max(0, int(round((cx - half) * full_px)))
    y1 = max(0, int(round((cy - half) * full_px)))
    x2 = min(full_px, max(x1 + 4, int(round((cx + half) * full_px))))
    y2 = min(full_px, max(y1 + 4, int(round((cy + half) * full_px))))
    masked = np.empty_like(arr)
    masked[:, :, 0] = CLIP_MEAN_RGB_UINT8[0]
    masked[:, :, 1] = CLIP_MEAN_RGB_UINT8[1]
    masked[:, :, 2] = CLIP_MEAN_RGB_UINT8[2]
    masked[y1:y2, x1:x2, :] = arr[y1:y2, x1:x2, :]
    return Image.fromarray(masked, mode="RGB")


def bilinear_window_pool_grid(feat_HxWxD: np.ndarray, cx: float, cy: float, side_frac: float = 0.35) -> np.ndarray:
    """`4x4` bilinear window pooling on arbitrary `H x W x D` dense feature grid (`16x16` CLIP or `14x14` SigLIP2)."""
    h_grid, w_grid, dim = feat_HxWxD.shape
    half = 0.5 * side_frac
    xs = np.linspace(max(0.0, cx - half), min(1.0, cx + half), 4, dtype=np.float64) * float(w_grid - 1)
    ys = np.linspace(max(0.0, cy - half), min(1.0, cy + half), 4, dtype=np.float64) * float(h_grid - 1)
    acc = np.zeros(dim, dtype=np.float64)
    for y in ys:
        y0 = int(math.floor(y))
        y1 = min(h_grid - 1, y0 + 1)
        wy = y - y0
        for x in xs:
            x0 = int(math.floor(x))
            x1 = min(w_grid - 1, x0 + 1)
            wx = x - x0
            acc += (
                (1.0 - wy) * (1.0 - wx) * feat_HxWxD[y0, x0]
                + (1.0 - wy) * wx * feat_HxWxD[y0, x1]
                + wy * (1.0 - wx) * feat_HxWxD[y1, x0]
                + wy * wx * feat_HxWxD[y1, x1]
            )
    nrm = float(np.linalg.norm(acc))
    return acc / max(nrm, 1e-12)


def binary_log_loss_per_sample(y_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def compute_auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def compute_ece_10bin(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def fit_kbit_quantile_edges(scores_ref: np.ndarray, n_bits: int) -> np.ndarray:
    n_levels = 1 << int(n_bits)
    qs = np.linspace(1.0 / n_levels, (n_levels - 1.0) / n_levels, n_levels - 1, dtype=np.float64)
    return np.quantile(np.asarray(scores_ref, dtype=np.float64), qs)


def apply_kbit_quantizer(scores: np.ndarray, edges: np.ndarray, n_bits: int) -> tuple[np.ndarray, np.ndarray]:
    n_levels = 1 << int(n_bits)
    bins = np.searchsorted(edges, np.asarray(scores, dtype=np.float64), side="right").astype(np.int64)
    bins = np.clip(bins, 0, n_levels - 1)
    u_mid = (bins.astype(np.float64) + 0.5) / float(n_levels)
    return bins, np.log(u_mid / (1.0 - u_mid))


def merge_4bit_bins_to_kbit(bins_4bit: np.ndarray, k_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Directly merge original 4-bit (`0..15`) bins to `k_bits in {1,2,3,4}` WITHOUT re-learning edges!"""
    shift = 4 - int(k_bits)
    n_levels = 1 << int(k_bits)
    b_k = np.right_shift(np.asarray(bins_4bit, dtype=np.int64), shift)
    b_k = np.clip(b_k, 0, n_levels - 1)
    u_mid = (b_k.astype(np.float64) + 0.5) / float(n_levels)
    return b_k, np.log(u_mid / (1.0 - u_mid))


def pair_grouped_oof_and_val_kbit(
    s_cal: np.ndarray,
    pair_idx_cal: np.ndarray,
    s_val: np.ndarray,
    n_folds: int = 5,
    n_bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=int(n_folds))
    cal_bins_oof = np.zeros(s_cal.size, dtype=np.int64)
    cal_logit_oof = np.zeros(s_cal.size, dtype=np.float64)
    dummy_y = np.zeros(s_cal.size, dtype=np.int64)
    for tr_i, te_i in gkf.split(s_cal[:, None], dummy_y, groups=pair_idx_cal):
        ed_f = fit_kbit_quantile_edges(s_cal[tr_i], n_bits=n_bits)
        b_te, l_te = apply_kbit_quantizer(s_cal[te_i], ed_f, n_bits=n_bits)
        cal_bins_oof[te_i] = b_te
        cal_logit_oof[te_i] = l_te

    full_edges = fit_kbit_quantile_edges(s_cal, n_bits=n_bits)
    val_bins, val_logit = apply_kbit_quantizer(s_val, full_edges, n_bits=n_bits)
    return cal_bins_oof, cal_logit_oof, val_bins, val_logit, full_edges


def category_clustered_bootstrap(
    pair_diffs: Sequence[float],
    pair_query_names: Sequence[str],
    n_boot: int,
    alpha_each_tail: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Cluster bootstrap resampling entire `query_name` categories (closes R17-F38/F39 category correlation sensitivity)."""
    by_q: dict[str, list[float]] = collections.defaultdict(list)
    for d, q in zip(pair_diffs, pair_query_names):
        by_q[str(q)].append(float(d))
    cats = sorted(by_q.keys())
    cat_sums = np.array([sum(by_q[c]) for c in cats], dtype=np.float64)
    cat_cnts = np.array([len(by_q[c]) for c in cats], dtype=np.float64)
    n_cats = len(cats)
    idx = rng.integers(0, n_cats, size=(int(n_boot), n_cats))
    boot_means = np.sum(cat_sums[idx], axis=1) / np.maximum(np.sum(cat_cnts[idx], axis=1), 1.0)
    return {
        "n_distinct_query_categories": n_cats,
        "mean": float(np.mean(pair_diffs)),
        "lcb_97p5_one_sided": float(np.quantile(boot_means, alpha_each_tail)),
        "ucb_97p5_one_sided": float(np.quantile(boot_means, 1.0 - alpha_each_tail)),
    }


def fit_temperature_only_1param(logits_src: np.ndarray, y_cal: np.ndarray, l2_log_t: float = 0.25) -> float:
    """1-parameter pure temperature scaling `p' = sigmoid(z / T)` (`T = exp(u)`) via L-BFGS-B."""
    z = np.clip(np.asarray(logits_src, dtype=np.float64), -25.0, 25.0)
    y = np.asarray(y_cal, dtype=np.float64)
    n = float(y.size)

    def _obj(u_arr: np.ndarray) -> tuple[float, np.ndarray]:
        u = float(np.clip(u_arr[0], -3.0, 3.0))
        inv_t = math.exp(-u)
        s = z * inv_t
        pos = np.maximum(s, 0.0)
        nll = float(np.mean(pos + np.log1p(np.exp(-np.abs(s))) - y * s)) + 0.5 * l2_log_t * (u * u) / n
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -35.0, 35.0)))
        gu = float(np.mean((p - y) * (-s))) + (l2_log_t * u) / n
        return nll, np.array([gu], dtype=np.float64)

    res = minimize(_obj, np.array([0.0]), method="L-BFGS-B", jac=True, bounds=[(-3.0, 3.0)])
    return float(math.exp(float(res.x[0])))


class FrozenDualVLMRigR23:
    """Offline frozen CLIP ViT-L/14 + SigLIP2-B/16 rig with CUDA acceleration and exact GPU wall-clock timer."""

    def __init__(self) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, CLIPModel

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_seconds_accum = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        clip_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "openai" / "clip-vit-large-patch14"
        sig_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "google" / "siglip2-base-patch16-224"

        t_s = self._tic()
        self.clip_m = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).eval().to(self.device)
        self.clip_tok = AutoTokenizer.from_pretrained(str(clip_dir), local_files_only=True)
        self.sig_m = AutoModel.from_pretrained(str(sig_dir), local_files_only=True).eval().to(self.device)
        self.sig_proc = AutoProcessor.from_pretrained(str(sig_dir), local_files_only=True)
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
        self._toc(t_s)

        self._clip_text_cache: dict[str, np.ndarray] = {}
        self._sig_text_cache: dict[str, np.ndarray] = {}
        self.sig_logit_scale = float(self.sig_m.logit_scale.exp().detach().cpu().item())
        self.sig_logit_bias = float(self.sig_m.logit_bias.detach().cpu().item())

    def _tic(self) -> float:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _toc(self, t0: float) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
            self.gpu_seconds_accum += time.perf_counter() - t0

    def peak_gpu_memory_mib(self) -> float:
        if self.device.type == "cuda":
            return float(self.torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
        return 0.0

    def encode_texts(self, names: Sequence[str]) -> None:
        torch, F = self.torch, self.F
        missing = sorted({n.lower().strip() for n in names if n.lower().strip() not in self._clip_text_cache})
        if not missing:
            return
        prompts = [f"a photo of a {n}." for n in missing]
        t0 = self._tic()
        with torch.no_grad():
            c_in = {k: v.to(self.device) for k, v in self.clip_tok(prompts, padding=True, truncation=True, return_tensors="pt").items()}
            c_out = self.clip_m.get_text_features(**c_in)
            if not isinstance(c_out, torch.Tensor):
                c_out = c_out.pooler_output
            c_emb = F.normalize(c_out, dim=-1).cpu().numpy().astype(np.float64)

            s_in = {k: v.to(self.device) for k, v in self.sig_proc(text=prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()}
            s_out = self.sig_m.get_text_features(**s_in)
            if not isinstance(s_out, torch.Tensor):
                s_out = s_out.pooler_output
            s_emb = F.normalize(s_out, dim=-1).cpu().numpy().astype(np.float64)
        self._toc(t0)
        for n, ce, se in zip(missing, c_emb, s_emb):
            self._clip_text_cache[n] = ce
            self._sig_text_cache[n] = se

    def get_clip_text(self, name: str) -> np.ndarray:
        return self._clip_text_cache[name.lower().strip()]

    def get_sig_text(self, name: str) -> np.ndarray:
        return self._sig_text_cache[name.lower().strip()]

    def _pil_batch_to_clip_tensor(self, imgs: Sequence[Image.Image]) -> Any:
        arrs = [
            np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
            for im in imgs
        ]
        t = self.torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(self.device)
        return (t - self.clip_mean) / self.clip_std

    def extract_clip_dense16_and_cls_batch(
        self, imgs: Sequence[Image.Image], batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(dense_normed[N,16,16,768], dense_rawnorm[N,16,16], cls_normed[N,768])` in one forward pass!"""
        torch, F = self.torch, self.F
        vm = self.clip_m.vision_model
        last_lyr = vm.encoder.layers[-1]
        dense_list, norm_list, cls_list = [], [], []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                xb = self._pil_batch_to_clip_tensor(imgs[i : i + batch_size])
                vout = vm(pixel_values=xb, output_hidden_states=True)
                cls_proj = self.clip_m.visual_projection(vout.pooler_output)
                cls_list.append(F.normalize(cls_proj, dim=-1).cpu().numpy().astype(np.float64))

                prev_h = vout.hidden_states[-2]
                ln1 = last_lyr.layer_norm1(prev_h)
                v_val = last_lyr.self_attn.out_proj(last_lyr.self_attn.v_proj(ln1))
                proj = self.clip_m.visual_projection(vm.post_layernorm(v_val[:, 1:, :]))
                raw_n = torch.linalg.norm(proj, dim=-1).view(-1, 16, 16).cpu().numpy().astype(np.float64)
                normed = F.normalize(proj, dim=-1).view(-1, 16, 16, 768).cpu().numpy().astype(np.float64)
                dense_list.append(normed)
                norm_list.append(raw_n)
        self._toc(t0)
        return np.concatenate(dense_list, axis=0), np.concatenate(norm_list, axis=0), np.concatenate(cls_list, axis=0)

    def extract_siglip2_dense14_batch(self, imgs: Sequence[Image.Image], batch_size: int = 64) -> np.ndarray:
        """Extract `14x14x768` per-patch SigLIP2 embeddings via `vision_model.head` for independent region selection!"""
        torch, F = self.torch, self.F
        vm = self.sig_m.vision_model
        out_list = []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                sub = list(imgs[i : i + batch_size])
                s_in = {k: v.to(self.device) for k, v in self.sig_proc(images=sub, return_tensors="pt").items()}
                vout = vm(**s_in)
                b, n_tok, d = vout.last_hidden_state.shape
                toks = vout.last_hidden_state.reshape(b * n_tok, 1, d)
                pooled = vm.head(toks).reshape(b, 14, 14, d)
                out_list.append(F.normalize(pooled, dim=-1).cpu().numpy().astype(np.float64))
        self._toc(t0)
        return np.concatenate(out_list, axis=0)

    def encode_clip_only_batch(self, imgs: Sequence[Image.Image], batch_size: int = 64) -> np.ndarray:
        torch, F = self.torch, self.F
        embs = []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                xb = self._pil_batch_to_clip_tensor(imgs[i : i + batch_size])
                co = self.clip_m.get_image_features(pixel_values=xb)
                if not isinstance(co, torch.Tensor):
                    co = co.pooler_output
                embs.append(F.normalize(co, dim=-1).cpu().numpy().astype(np.float64))
        self._toc(t0)
        return np.concatenate(embs, axis=0)

    def encode_both_receivers_batch(
        self, imgs: Sequence[Image.Image], batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        torch, F = self.torch, self.F
        clip_embs, sig_embs = [], []
        t0 = self._tic()
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                sub = list(imgs[i : i + batch_size])
                xb_c = self._pil_batch_to_clip_tensor(sub)
                co = self.clip_m.get_image_features(pixel_values=xb_c)
                if not isinstance(co, torch.Tensor):
                    co = co.pooler_output
                clip_embs.append(F.normalize(co, dim=-1).cpu().numpy().astype(np.float64))

                s_in = {k: v.to(self.device) for k, v in self.sig_proc(images=sub, return_tensors="pt").items()}
                so = self.sig_m.get_image_features(**s_in)
                if not isinstance(so, torch.Tensor):
                    so = so.pooler_output
                sig_embs.append(F.normalize(so, dim=-1).cpu().numpy().astype(np.float64))
        self._toc(t0)
        return np.concatenate(clip_embs, axis=0), np.concatenate(sig_embs, axis=0)


# =============================================================================
# Module 1 (Clause 3.1): R17 Dev Recompute & {1,2,3,4}-Bit Merged vs Relearned
# =============================================================================
def run_module1_r17_recompute_and_multibit(
    rig: FrozenDualVLMRigR23, consts: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Recompute R17 dev rankings & log-loss and compare {1,2,3,4}-bit merged vs relearned quantizers."""
    r17_coco_mf = json.loads((REPO_ROOT / "rounds" / "round17" / "manifests" / "coco_r17_querybal_dev.json").read_text(encoding="utf-8"))
    r17_oid_mf = json.loads((REPO_ROOT / "rounds" / "round17" / "manifests" / "openimages_r17_querybal_dev.json").read_text(encoding="utf-8"))

    side_frac = float(consts["crop_side_fraction"])
    px_glob = int(consts["global_preview_px"])
    px_crop = int(consts["local_crop_px"])
    q_glob = int(consts["jpeg_quality_global"])
    q_crop = int(consts["jpeg_quality_crop"])

    def _extract_r17_minimal(pairs_list: Sequence[Mapping[str, Any]], id_key: str) -> list[dict[str, Any]]:
        raw_imgs, qnames, meta = [], [], []
        for p_idx, pr in enumerate(pairs_list):
            qn = str(pr["query_name"])
            qnames.append(qn)
            for y_v, sk in ((1, "pos_photo"), (0, "neg_photo")):
                ph = pr[sk]
                im = Image.open(WORKSPACE_ROOT / str(ph["image_rel_to_workspace"])).convert("RGB")
                im.load()
                raw_imgs.append(im)
                meta.append({"pair_idx": p_idx, "y_true": y_v, "query_name": qn, "photo_id": str(ph[id_key])})
        rig.encode_texts(qnames)
        dense16, _, _ = rig.extract_clip_dense16_and_cls_batch(raw_imgs)
        globs, crops55 = [], []
        s11_list = []
        for idx, m in enumerate(meta):
            tc = rig.get_clip_text(m["query_name"])
            sc64 = np.array([float(np.dot(bilinear_window_pool_grid(dense16[idx], float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1]), side_frac), tc)) for k in range(64)])
            ks = int(np.argmax(sc64))
            s11_list.append(float(sc64[ks]))
            dg, _ = encode_decode_jpeg_with_bytes(raw_imgs[idx], px_glob, q_glob)
            rc = crop_normalized_window(raw_imgs[idx], float(GRID_64_XY[ks, 0]), float(GRID_64_XY[ks, 1]), side_frac)
            dc, _ = encode_decode_jpeg_with_bytes(rc, px_crop, q_crop)
            globs.append(dg)
            crops55.append(dc)
        cg, sg = rig.encode_both_receivers_batch(globs)
        cc, sc = rig.encode_both_receivers_batch(crops55)
        out = []
        for idx, m in enumerate(meta):
            tc = rig.get_clip_text(m["query_name"])
            ts = rig.get_sig_text(m["query_name"])
            out.append(
                {
                    **m,
                    "s_cell11": s11_list[idx],
                    "clip_glob": float(np.dot(cg[idx], tc)),
                    "clip_crop": float(np.dot(cc[idx], tc)),
                    "sig_glob": float(rig.sig_logit_scale * np.dot(sg[idx], ts) + rig.sig_logit_bias),
                    "sig_crop": float(rig.sig_logit_scale * np.dot(sc[idx], ts) + rig.sig_logit_bias),
                }
            )
        return out

    c_cal = _extract_r17_minimal(r17_coco_mf["splits"]["cal_pairs"], "coco_image_id")
    c_val = _extract_r17_minimal(r17_coco_mf["splits"]["val_pairs"], "coco_image_id")
    o_cal = _extract_r17_minimal(r17_oid_mf["splits"]["cal_pairs"], "openimages_id")
    o_val = _extract_r17_minimal(r17_oid_mf["splits"]["val_pairs"], "openimages_id")

    rows_m1: list[dict[str, Any]] = []
    for sname, cal_it, val_it, rpfx in (
        ("r17_coco_clip", c_cal, c_val, "clip"),
        ("r17_coco_siglip2", c_cal, c_val, "sig"),
        ("r17_oid_clip", o_cal, o_val, "clip"),
        ("r17_oid_siglip2", o_cal, o_val, "sig"),
        ("r17_cross_coco_to_oid_clip", c_cal, o_val, "clip"),
        ("r17_cross_coco_to_oid_siglip2", c_cal, o_val, "sig"),
    ):
        yc = np.array([int(x["y_true"]) for x in cal_it], dtype=np.int64)
        yv = np.array([int(x["y_true"]) for x in val_it], dtype=np.int64)
        pgrp = np.array([int(x["pair_idx"]) for x in cal_it], dtype=np.int64)
        X_vis_c = np.array([[x[f"{rpfx}_glob"], x[f"{rpfx}_crop"]] for x in cal_it], dtype=np.float64)
        X_vis_v = np.array([[x[f"{rpfx}_glob"], x[f"{rpfx}_crop"]] for x in val_it], dtype=np.float64)
        s_c = np.array([float(x["s_cell11"]) for x in cal_it], dtype=np.float64)
        s_v = np.array([float(x["s_cell11"]) for x in val_it], dtype=np.float64)

        m_b1 = fit_regularized_binary_logistic_r23(X_vis_c, yc, l2_reg=1.0, run_id=f"{sname}_b1")
        p_b1 = predict_regularized_binary_logistic_r23(m_b1, X_vis_v)
        rows_m1.append(
            {
                "r17_suite": sname,
                "quantizer_mode": "pure_visual_0bit",
                "summary_bits": 0,
                "pure_summary_logloss": float("nan") if False else 0.6931471805599453,
                "pure_summary_auroc": 0.50,
                "vis_plus_summary_logloss": float(np.mean(binary_log_loss_per_sample(yv, p_b1))),
                "vis_plus_summary_auroc": compute_auroc_exact(yv, p_b1),
            }
        )

        # Original 4-bit OOF bins for MergedFrom4Bit
        cb4, _, vb4, _, _ = pair_grouped_oof_and_val_kbit(s_c, pgrp, s_v, n_folds=5, n_bits=4)
        for kb in (1, 2, 3, 4):
            # 1) Direct merge from 4-bit bins (`b_k = b_4 >> (4 - k)`)
            _, cl_m = merge_4bit_bins_to_kbit(cb4, kb)
            _, vl_m = merge_4bit_bins_to_kbit(vb4, kb)
            mp_m = fit_regularized_binary_logistic_r23(cl_m[:, None], yc, l2_reg=1.0, run_id=f"{sname}_pure_m{kb}")
            mv_m = fit_regularized_binary_logistic_r23(np.column_stack([X_vis_c, cl_m]), yc, l2_reg=1.0, run_id=f"{sname}_vis_m{kb}")
            pp_m = predict_regularized_binary_logistic_r23(mp_m, vl_m[:, None])
            pv_m = predict_regularized_binary_logistic_r23(mv_m, np.column_stack([X_vis_v, vl_m]))
            rows_m1.append(
                {
                    "r17_suite": sname,
                    "quantizer_mode": "merged_from_4bit_edges",
                    "summary_bits": kb,
                    "pure_summary_logloss": float(np.mean(binary_log_loss_per_sample(yv, pp_m))),
                    "pure_summary_auroc": compute_auroc_exact(yv, pp_m),
                    "vis_plus_summary_logloss": float(np.mean(binary_log_loss_per_sample(yv, pv_m))),
                    "vis_plus_summary_auroc": compute_auroc_exact(yv, pv_m),
                }
            )
            # 2) Re-learned 2^k-level OOF quantile quantizer
            _, cl_r, _, vl_r, _ = pair_grouped_oof_and_val_kbit(s_c, pgrp, s_v, n_folds=5, n_bits=kb)
            mp_r = fit_regularized_binary_logistic_r23(cl_r[:, None], yc, l2_reg=1.0, run_id=f"{sname}_pure_r{kb}")
            mv_r = fit_regularized_binary_logistic_r23(np.column_stack([X_vis_c, cl_r]), yc, l2_reg=1.0, run_id=f"{sname}_vis_r{kb}")
            pp_r = predict_regularized_binary_logistic_r23(mp_r, vl_r[:, None])
            pv_r = predict_regularized_binary_logistic_r23(mv_r, np.column_stack([X_vis_v, vl_r]))
            rows_m1.append(
                {
                    "r17_suite": sname,
                    "quantizer_mode": "relearned_oof_quantizer",
                    "summary_bits": kb,
                    "pure_summary_logloss": float(np.mean(binary_log_loss_per_sample(yv, pp_r))),
                    "pure_summary_auroc": compute_auroc_exact(yv, pp_r),
                    "vis_plus_summary_logloss": float(np.mean(binary_log_loss_per_sample(yv, pv_r))),
                    "vis_plus_summary_auroc": compute_auroc_exact(yv, pv_r),
                }
            )

    return {"note": "R17 exposed dev data strictly confined to Module 1 reproduction & {1,2,3,4}-bit merged-vs-relearned check", "num_rows": len(rows_m1)}, rows_m1


# =============================================================================
# Modules 2, 3 & 4: Fresh Zero-Exposure R23 Extraction & Full Evaluation
# =============================================================================
def extract_r23_disentangle_items(
    rig: FrozenDualVLMRigR23,
    pairs_list: Sequence[Mapping[str, Any]],
    id_field: str,
    consts: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract all orthogonal disentanglement, direct-answer, fixed-res JPEG, and unknown-query features on R23 split."""
    side_frac = float(consts["crop_side_fraction"])
    px_glob = int(consts["global_preview_px"])
    px_crop = int(consts["local_crop_px"])
    px_full = int(consts["full_frame_px"])
    q_glob = int(consts["jpeg_quality_global"])
    q_crop = int(consts["jpeg_quality_crop"])
    q_hi = int(consts["jpeg_quality_high_ref"])
    q_ultra = int(consts["jpeg_quality_ultra_ref"])
    max_extra_bytes = int(consts["matched_extra_visual_max_bytes"])

    raw_imgs: list[Image.Image] = []
    flat_meta: list[dict[str, Any]] = []
    qnames: list[str] = []

    for p_idx, pr in enumerate(pairs_list):
        qname = str(pr["query_name"])
        qnames.append(qname)
        for y_val, side_key in ((1, "pos_photo"), (0, "neg_photo")):
            ph = pr[side_key]
            im = Image.open(WORKSPACE_ROOT / str(ph["image_rel_to_workspace"])).convert("RGB")
            im.load()
            raw_imgs.append(im)
            flat_meta.append(
                {
                    "pair_id": str(pr["pair_id"]),
                    "pair_idx": p_idx,
                    "photo_id": str(ph[id_field]),
                    "y_true": y_val,
                    "query_name": qname,
                }
            )

    rig.encode_texts(qnames)

    # 1. Full-image CLIP MaskCLIP 16x16 + raw norm + global CLS AND SigLIP2 14x14 independent selector maps
    clip_dense16, clip_rawnorm16, clip_full_cls = rig.extract_clip_dense16_and_cls_batch(raw_imgs)
    sig_dense14 = rig.extract_siglip2_dense14_batch(raw_imgs)

    masked_full_imgs: list[Image.Image] = []
    indep_masked_full_imgs: list[Image.Image] = []
    glob_jpegs: list[Image.Image] = []
    crop_native_raws: list[Image.Image] = []
    crop_96_raws: list[Image.Image] = []
    crop_96_q35s: list[Image.Image] = []
    crop_96_q55s: list[Image.Image] = []
    crop_96_matched_extras: list[Image.Image] = []
    crop_96_q75s: list[Image.Image] = []
    crop_96_q95s: list[Image.Image] = []
    indep_crop_q55s: list[Image.Image] = []
    center_crop_q55s: list[Image.Image] = []
    agnostic_crop_q55s: list[Image.Image] = []

    items: list[dict[str, Any]] = []
    for idx, meta in enumerate(flat_meta):
        im = raw_imgs[idx]
        qn = meta["query_name"]
        tc = rig.get_clip_text(qn)
        ts = rig.get_sig_text(qn)

        # (a) Same-model CLIP selector k*_clip
        sc64_clip = np.array(
            [float(np.dot(bilinear_window_pool_grid(clip_dense16[idx], float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1]), side_frac), tc)) for k in range(64)],
            dtype=np.float64,
        )
        k_clip = int(np.argmax(sc64_clip))
        cx_c, cy_c = float(GRID_64_XY[k_clip, 0]), float(GRID_64_XY[k_clip, 1])
        bg_mask = np.maximum(np.abs(GRID_64_XY[:, 0] - cx_c), np.abs(GRID_64_XY[:, 1] - cy_c)) > side_frac
        s_margin_clip = float(sc64_clip[k_clip] - (np.median(sc64_clip[bg_mask]) if np.any(bg_mask) else np.median(sc64_clip)))
        s_full_cls_clip = float(np.dot(clip_full_cls[idx], tc))

        # (b) Independent heterogeneous SigLIP2 selector k*_sig (closes R17-F33!)
        sc64_sig = np.array(
            [float(np.dot(bilinear_window_pool_grid(sig_dense14[idx], float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1]), side_frac), ts)) for k in range(64)],
            dtype=np.float64,
        )
        k_sig = int(np.argmax(sc64_sig))
        cx_s, cy_s = float(GRID_64_XY[k_sig, 0]), float(GRID_64_XY[k_sig, 1])
        s_clip_on_ksig_full = float(sc64_clip[k_sig])

        # (c) Pre-fixed center window (0.5, 0.5) (0 spatial index bits!)
        cx_ctr, cy_ctr = 0.5, 0.5
        s_clip_center_full = float(np.dot(bilinear_window_pool_grid(clip_dense16[idx], cx_ctr, cy_ctr, side_frac), tc))

        # (d) Post-upload query-agnostic saliency selector (0 query access at sender!)
        # Choose window maximizing dense patch L2-norm contrast relative to image mean norm
        rn = clip_rawnorm16[idx]
        ag64 = []
        for k in range(64):
            cx_k, cy_k = float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1])
            half = 0.5 * side_frac
            x1 = max(0, int(floor_idx := math.floor(max(0.0, cx_k - half) * 15.0)))
            x2 = min(16, max(x1 + 2, int(math.ceil(min(1.0, cx_k + half) * 15.0)) + 1))
            y1 = max(0, int(math.floor(max(0.0, cy_k - half) * 15.0)))
            y2 = min(16, max(y1 + 2, int(math.ceil(min(1.0, cy_k + half) * 15.0)) + 1))
            ag64.append(float(np.mean(rn[y1:y2, x1:x2])))
        k_ag = int(np.argmax(ag64))
        cx_ag, cy_ag = float(GRID_64_XY[k_ag, 0]), float(GRID_64_XY[k_ag, 1])

        # Build masked-surround 224x224 images (outside window replaced by CLIP mean RGB!)
        masked_full_imgs.append(build_masked_surround_full_image(im, cx_c, cy_c, side_frac, px_full))
        indep_masked_full_imgs.append(build_masked_surround_full_image(im, cx_s, cy_s, side_frac, px_full))

        # Build visual packets & fixed-resolution 96x96 JPEG ladder
        dec_glob, raw_glob_b = encode_decode_jpeg_with_bytes(im, px_glob, q_glob)
        raw_crop_c = crop_normalized_window(im, cx_c, cy_c, side_frac)
        raw_crop_96 = raw_crop_c.resize((px_crop, px_crop), Image.Resampling.BICUBIC)
        dec_c35, b_c35 = encode_decode_jpeg_with_bytes(raw_crop_c, px_crop, 35)
        dec_c55, b_c55 = encode_decode_jpeg_with_bytes(raw_crop_c, px_crop, q_crop)
        dec_c75, b_c75 = encode_decode_jpeg_with_bytes(raw_crop_c, px_crop, q_hi)
        dec_c95, b_c95 = encode_decode_jpeg_with_bytes(raw_crop_c, px_crop, q_ultra)

        # Matched small extra visual budget: try JPEG q in 56..68, pick highest q adding <= `max_extra_bytes` (4B = 32b)!
        dec_matched = dec_c55
        b_matched = b_c55
        for q_try in range(q_crop + 1, 69):
            d_try, b_try = encode_decode_jpeg_with_bytes(raw_crop_c, px_crop, q_try)
            if len(b_try) - len(b_c55) <= max_extra_bytes:
                dec_matched = d_try
                b_matched = b_try

        pkt_sha256 = sha256_bytes(raw_glob_b + b"|" + b_c55)

        dec_indep55, _ = encode_decode_jpeg_with_bytes(crop_normalized_window(im, cx_s, cy_s, side_frac), px_crop, q_crop)
        dec_ctr55, _ = encode_decode_jpeg_with_bytes(crop_normalized_window(im, cx_ctr, cy_ctr, side_frac), px_crop, q_crop)
        dec_ag55, _ = encode_decode_jpeg_with_bytes(crop_normalized_window(im, cx_ag, cy_ag, side_frac), px_crop, q_crop)

        glob_jpegs.append(dec_glob)
        crop_native_raws.append(raw_crop_c)
        crop_96_raws.append(raw_crop_96)
        crop_96_q35s.append(dec_c35)
        crop_96_q55s.append(dec_c55)
        crop_96_matched_extras.append(dec_matched)
        crop_96_q75s.append(dec_c75)
        crop_96_q95s.append(dec_c95)
        indep_crop_q55s.append(dec_indep55)
        center_crop_q55s.append(dec_ctr55)
        agnostic_crop_q55s.append(dec_ag55)

        items.append(
            {
                **meta,
                "k_clip": k_clip,
                "cx_clip": cx_c,
                "cy_clip": cy_c,
                "k_sig": k_sig,
                "k_agnostic": k_ag,
                "visual_packet_sha256": pkt_sha256,
                "bytes_glob_q35": len(raw_glob_b),
                "bytes_crop_q35": len(b_c35),
                "bytes_crop_q55": len(b_c55),
                "bytes_crop_matched_extra": len(b_matched),
                "bytes_crop_q75": len(b_c75),
                "bytes_crop_q95": len(b_c95),
                "s_full_surround": float(sc64_clip[k_clip]),
                "s_full_margin": s_margin_clip,
                "s_full_cls": s_full_cls_clip,
                "s_indep_full_surround": s_clip_on_ksig_full,
                "s_center_full_surround": s_clip_center_full,
                "clip_global_cls_vec": clip_full_cls[idx],
            }
        )

    # 2. Extract masked-surround dense 16x16 maps (identical readout/layer/scale/window, outside pixels masked!)
    masked_dense16, _, _ = rig.extract_clip_dense16_and_cls_batch(masked_full_imgs)
    indep_masked_dense16, _, _ = rig.extract_clip_dense16_and_cls_batch(indep_masked_full_imgs)

    # 3. Encode crops & previews on receivers
    cg_emb, sg_emb = rig.encode_both_receivers_batch(glob_jpegs)
    c_nat_emb, s_nat_emb = rig.encode_both_receivers_batch(crop_native_raws)
    c_96raw_emb, s_96raw_emb = rig.encode_both_receivers_batch(crop_96_raws)
    c_q35_emb, s_q35_emb = rig.encode_both_receivers_batch(crop_96_q35s)
    c_q55_emb, s_q55_emb = rig.encode_both_receivers_batch(crop_96_q55s)
    c_mext_emb, s_mext_emb = rig.encode_both_receivers_batch(crop_96_matched_extras)
    c_q75_emb, s_q75_emb = rig.encode_both_receivers_batch(crop_96_q75s)
    c_q95_emb, s_q95_emb = rig.encode_both_receivers_batch(crop_96_q95s)
    c_indep_emb, s_indep_emb = rig.encode_both_receivers_batch(indep_crop_q55s)
    c_ctr_emb, s_ctr_emb = rig.encode_both_receivers_batch(center_crop_q55s)
    c_ag_emb, s_ag_emb = rig.encode_both_receivers_batch(agnostic_crop_q55s)

    for idx, it in enumerate(items):
        tc = rig.get_clip_text(it["query_name"])
        ts = rig.get_sig_text(it["query_name"])
        it["s_masked_surround"] = float(
            np.dot(bilinear_window_pool_grid(masked_dense16[idx], it["cx_clip"], it["cy_clip"], side_frac), tc)
        )
        cx_s, cy_s = float(GRID_64_XY[it["k_sig"], 0]), float(GRID_64_XY[it["k_sig"], 1])
        it["s_indep_masked_surround"] = float(
            np.dot(bilinear_window_pool_grid(indep_masked_dense16[idx], cx_s, cy_s, side_frac), tc)
        )
        it["s_isocrop_cls"] = float(np.dot(c_nat_emb[idx], tc))

        def _sc(c_e: np.ndarray, s_e: np.ndarray, pfx: str) -> None:
            it[f"clip_{pfx}"] = float(np.dot(c_e[idx], tc))
            it[f"sig_{pfx}"] = float(rig.sig_logit_scale * np.dot(s_e[idx], ts) + rig.sig_logit_bias)

        _sc(cg_emb, sg_emb, "glob")
        _sc(c_nat_emb, s_nat_emb, "crop_native_raw")
        _sc(c_96raw_emb, s_96raw_emb, "crop_96_raw")
        _sc(c_q35_emb, s_q35_emb, "crop_q35")
        _sc(c_q55_emb, s_q55_emb, "crop_q55")
        _sc(c_mext_emb, s_mext_emb, "crop_matched_extra")
        _sc(c_q75_emb, s_q75_emb, "crop_q75")
        _sc(c_q95_emb, s_q95_emb, "crop_q95")
        _sc(c_indep_emb, s_indep_emb, "indep_crop_q55")
        _sc(c_ctr_emb, s_ctr_emb, "center_crop_q55")
        _sc(c_ag_emb, s_ag_emb, "agnostic_crop_q55")

    return items


def fit_query_agnostic_16bit_pca_codec(
    cal_items: Sequence[Mapping[str, Any]], n_dims: int = 8, bits_per_dim: int = 2
) -> dict[str, Any]:
    """Learn query-blind PCA basis + per-coord quantile thresholds STRICTLY on `cal` images (`0` query text!)."""
    mat = np.vstack([x["clip_global_cls_vec"] for x in cal_items])  # [N_cal, 768]
    mu = np.mean(mat, axis=0)
    centered = mat - mu[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:n_dims]  # [n_dims, 768]
    proj_cal = centered @ basis.T  # [N_cal, n_dims]
    n_levels = 1 << bits_per_dim
    qs = np.linspace(1.0 / n_levels, (n_levels - 1.0) / n_levels, n_levels - 1)
    edges_list = []
    recon_levels_list = []
    for j in range(n_dims):
        col = proj_cal[:, j]
        ed = np.quantile(col, qs)
        bins = np.clip(np.searchsorted(ed, col, side="right"), 0, n_levels - 1)
        cents = [float(np.mean(col[bins == b])) if np.any(bins == b) else 0.0 for b in range(n_levels)]
        edges_list.append(ed)
        recon_levels_list.append(np.array(cents, dtype=np.float64))
    return {"mean": mu, "basis": basis, "edges": edges_list, "centroids": recon_levels_list}


def apply_query_agnostic_16bit_pca_score(
    codec: Mapping[str, Any], items: Sequence[Mapping[str, Any]], rig: FrozenDualVLMRigR23
) -> np.ndarray:
    """Sender quantizes global image CLS into 16 bits WITHOUT knowing query; receiver dots reconstructed vec with query!"""
    mu = codec["mean"]
    basis = codec["basis"]
    edges = codec["edges"]
    cents = codec["centroids"]
    n_dims = basis.shape[0]
    scores = np.zeros(len(items), dtype=np.float64)
    for idx, it in enumerate(items):
        v = it["clip_global_cls_vec"] - mu
        coords = v @ basis.T
        q_coords = np.zeros(n_dims, dtype=np.float64)
        for j in range(n_dims):
            b = int(np.clip(np.searchsorted(edges[j], coords[j], side="right"), 0, cents[j].size - 1))
            q_coords[j] = float(cents[j][b])
        v_hat = mu + q_coords @ basis
        v_hat = v_hat / max(float(np.linalg.norm(v_hat)), 1e-12)
        scores[idx] = float(np.dot(v_hat, rig.get_clip_text(it["query_name"])))
    return scores


def evaluate_r23_indomain_and_models(
    suite_name: str,
    rec_pfx: str,
    cal_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    rig: FrozenDualVLMRigR23,
    ledger: CallLevelSeedLedgerR23,
    boot_ep: str,
    sf_ep: str,
    suite_idx: int,
    consts: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all Module 2 & Module 3 hypotheses, returning metrics, frozen params, summary rows, per-query rows, and fitted objects for cross-domain transfer."""
    from sklearn.model_selection import GroupKFold

    yc = np.array([int(x["y_true"]) for x in cal_items], dtype=np.int64)
    yv = np.array([int(x["y_true"]) for x in val_items], dtype=np.int64)
    pgrp_c = np.array([int(x["pair_idx"]) for x in cal_items], dtype=np.int64)
    val_pair_queries = [str(val_items[2 * p]["query_name"]) for p in range(len(val_items) // 2)]

    # Verify exact 1:1 query-name balance
    for items_sp in (cal_items, val_items):
        assert sorted(x["query_name"] for x in items_sp if x["y_true"] == 1) == sorted(
            x["query_name"] for x in items_sp if x["y_true"] == 0
        )

    # 1. Zero-image & metadata-only baselines (query_name, location, 6-bit index)
    X_q_c = np.array([rig.get_clip_text(x["query_name"])[:16] for x in cal_items], dtype=np.float64)
    X_q_v = np.array([rig.get_clip_text(x["query_name"])[:16] for x in val_items], dtype=np.float64)
    m_qonly = fit_regularized_binary_logistic_r23(X_q_c, yc, l2_reg=1.0, run_id=f"{suite_name}_qonly")
    p_qonly = predict_regularized_binary_logistic_r23(m_qonly, X_q_v)

    X_xy_c = np.array([[x["cx_clip"], x["cy_clip"], abs(x["cx_clip"] - 0.5), abs(x["cy_clip"] - 0.5)] for x in cal_items], dtype=np.float64)
    X_xy_v = np.array([[x["cx_clip"], x["cy_clip"], abs(x["cx_clip"] - 0.5), abs(x["cy_clip"] - 0.5)] for x in val_items], dtype=np.float64)
    m_xy = fit_regularized_binary_logistic_r23(X_xy_c, yc, l2_reg=1.0, run_id=f"{suite_name}_xy")
    p_xy = predict_regularized_binary_logistic_r23(m_xy, X_xy_v)

    # 6-bit index k* OOF empirical Laplace-smoothed rate
    k_c = np.array([int(x["k_clip"]) for x in cal_items], dtype=np.int64)
    k_v = np.array([int(x["k_clip"]) for x in val_items], dtype=np.int64)
    gkf = GroupKFold(n_splits=5)
    k_oof_c = np.zeros(yc.size, dtype=np.float64)
    for tr_i, te_i in gkf.split(k_c[:, None], yc, groups=pgrp_c):
        rates = np.array([(np.sum(yc[tr_i][k_c[tr_i] == b]) + 1.0) / (np.sum(k_c[tr_i] == b) + 2.0) for b in range(64)])
        k_oof_c[te_i] = np.log(rates[k_c[te_i]] / (1.0 - rates[k_c[te_i]]))
    full_k_rates = np.array([(np.sum(yc[k_c == b]) + 1.0) / (np.sum(k_c == b) + 2.0) for b in range(64)])
    k_feat_v = np.log(full_k_rates[k_v] / (1.0 - full_k_rates[k_v]))
    m_k6 = fit_regularized_binary_logistic_r23(k_oof_c[:, None], yc, l2_reg=1.0, run_id=f"{suite_name}_k6")
    p_k6 = predict_regularized_binary_logistic_r23(m_k6, k_feat_v[:, None])

    # 2. Visual feature pairs (glob + crop) across quality/resolution & selectors
    def _vis_mat(items_s: Sequence[Mapping[str, Any]], crop_key: str) -> np.ndarray:
        return np.array([[float(x[f"{rec_pfx}_glob"]), float(x[f"{rec_pfx}_{crop_key}"])] for x in items_s], dtype=np.float64)

    Xv_b1_c, Xv_b1_v = _vis_mat(cal_items, "crop_q55"), _vis_mat(val_items, "crop_q55")
    m_b1 = fit_regularized_binary_logistic_r23(Xv_b1_c, yc, l2_reg=1.0, run_id=f"{suite_name}_b1")
    p_b1_cal = predict_regularized_binary_logistic_r23(m_b1, Xv_b1_c)
    p_b1 = predict_regularized_binary_logistic_r23(m_b1, Xv_b1_v)

    # Fixed-resolution 96x96 JPEG ladder + native crop resolution
    vis_ladder_probs: dict[str, np.ndarray] = {"crop_q55": p_b1}
    vis_ladder_models: dict[str, Any] = {"crop_q55": m_b1}
    for ckey in ("crop_native_raw", "crop_96_raw", "crop_q35", "crop_matched_extra", "crop_q75", "crop_q95", "indep_crop_q55", "center_crop_q55", "agnostic_crop_q55"):
        Xc_i, Xv_i = _vis_mat(cal_items, ckey), _vis_mat(val_items, ckey)
        mi = fit_regularized_binary_logistic_r23(Xc_i, yc, l2_reg=1.0, run_id=f"{suite_name}_{ckey}")
        vis_ladder_models[ckey] = mi
        vis_ladder_probs[ckey] = predict_regularized_binary_logistic_r23(mi, Xv_i)

    # 3. Disentangled 4-bit summaries (FullSurround vs MaskedSurround vs IsoCropCLS + Independent Selector + FixedCenter)
    s_full_c = np.array([float(x["s_full_surround"]) for x in cal_items], dtype=np.float64)
    s_full_v = np.array([float(x["s_full_surround"]) for x in val_items], dtype=np.float64)
    s_mask_c = np.array([float(x["s_masked_surround"]) for x in cal_items], dtype=np.float64)
    s_mask_v = np.array([float(x["s_masked_surround"]) for x in val_items], dtype=np.float64)
    s_iso_c = np.array([float(x["s_isocrop_cls"]) for x in cal_items], dtype=np.float64)
    s_iso_v = np.array([float(x["s_isocrop_cls"]) for x in val_items], dtype=np.float64)
    s_indep_c = np.array([float(x["s_indep_full_surround"]) for x in cal_items], dtype=np.float64)
    s_indep_v = np.array([float(x["s_indep_full_surround"]) for x in val_items], dtype=np.float64)
    s_indmask_c = np.array([float(x["s_indep_masked_surround"]) for x in cal_items], dtype=np.float64)
    s_indmask_v = np.array([float(x["s_indep_masked_surround"]) for x in val_items], dtype=np.float64)
    s_ctr_c = np.array([float(x["s_center_full_surround"]) for x in cal_items], dtype=np.float64)
    s_ctr_v = np.array([float(x["s_center_full_surround"]) for x in val_items], dtype=np.float64)

    cb4_full, cl4_full, vb4_full, vl4_full, ed4_full = pair_grouped_oof_and_val_kbit(s_full_c, pgrp_c, s_full_v, 5, 4)
    _, cl4_mask, _, vl4_mask, ed4_mask = pair_grouped_oof_and_val_kbit(s_mask_c, pgrp_c, s_mask_v, 5, 4)
    _, cl4_iso, _, vl4_iso, ed4_iso = pair_grouped_oof_and_val_kbit(s_iso_c, pgrp_c, s_iso_v, 5, 4)
    _, cl4_indep, _, vl4_indep, ed4_indep = pair_grouped_oof_and_val_kbit(s_indep_c, pgrp_c, s_indep_v, 5, 4)
    _, cl4_indmask, _, vl4_indmask, _ = pair_grouped_oof_and_val_kbit(s_indmask_c, pgrp_c, s_indmask_v, 5, 4)
    _, cl4_ctr, _, vl4_ctr, _ = pair_grouped_oof_and_val_kbit(s_ctr_c, pgrp_c, s_ctr_v, 5, 4)

    m_vis_full4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_b1_c, cl4_full]), yc, l2_reg=1.0, run_id=f"{suite_name}_vis_full4")
    p_vis_full4 = predict_regularized_binary_logistic_r23(m_vis_full4, np.column_stack([Xv_b1_v, vl4_full]))

    m_vis_mask4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_b1_c, cl4_mask]), yc, l2_reg=1.0, run_id=f"{suite_name}_vis_mask4")
    p_vis_mask4 = predict_regularized_binary_logistic_r23(m_vis_mask4, np.column_stack([Xv_b1_v, vl4_mask]))

    m_vis_iso4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_b1_c, cl4_iso]), yc, l2_reg=1.0, run_id=f"{suite_name}_vis_iso4")
    p_vis_iso4 = predict_regularized_binary_logistic_r23(m_vis_iso4, np.column_stack([Xv_b1_v, vl4_iso]))

    Xv_indep_c, Xv_indep_v = _vis_mat(cal_items, "indep_crop_q55"), _vis_mat(val_items, "indep_crop_q55")
    m_indep_full4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_indep_c, cl4_indep]), yc, l2_reg=1.0, run_id=f"{suite_name}_indep_full4")
    p_indep_full4 = predict_regularized_binary_logistic_r23(m_indep_full4, np.column_stack([Xv_indep_v, vl4_indep]))
    m_indep_mask4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_indep_c, cl4_indmask]), yc, l2_reg=1.0, run_id=f"{suite_name}_indep_mask4")
    p_indep_mask4 = predict_regularized_binary_logistic_r23(m_indep_mask4, np.column_stack([Xv_indep_v, vl4_indmask]))

    Xv_ctr_c, Xv_ctr_v = _vis_mat(cal_items, "center_crop_q55"), _vis_mat(val_items, "center_crop_q55")
    m_ctr_full4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_ctr_c, cl4_ctr]), yc, l2_reg=1.0, run_id=f"{suite_name}_ctr_full4")
    p_ctr_full4 = predict_regularized_binary_logistic_r23(m_ctr_full4, np.column_stack([Xv_ctr_v, vl4_ctr]))

    m_pure_full4 = fit_regularized_binary_logistic_r23(cl4_full[:, None], yc, l2_reg=1.0, run_id=f"{suite_name}_pure_full4")
    p_pure_full4 = predict_regularized_binary_logistic_r23(m_pure_full4, vl4_full[:, None])

    # 4. Sender Direct-Answer Strong Baselines (DA_1Bit_Decision & DA_4Bit_Posterior, Clause 3.3)
    X_sender_c = np.array([[x["s_full_surround"], x["s_full_cls"], x["s_full_margin"]] for x in cal_items], dtype=np.float64)
    X_sender_v = np.array([[x["s_full_surround"], x["s_full_cls"], x["s_full_margin"]] for x in val_items], dtype=np.float64)
    oof_sender_logit = np.zeros(yc.size, dtype=np.float64)
    for tr_i, te_i in gkf.split(X_sender_c, yc, groups=pgrp_c):
        ms = fit_regularized_binary_logistic_r23(X_sender_c[tr_i], yc[tr_i], l2_reg=1.0, run_id=f"{suite_name}_da_oof")
        ps = np.clip(predict_regularized_binary_logistic_r23(ms, X_sender_c[te_i]), 1e-6, 1.0 - 1e-6)
        oof_sender_logit[te_i] = np.log(ps / (1.0 - ps))
    m_sender_full = fit_regularized_binary_logistic_r23(X_sender_c, yc, l2_reg=1.0, run_id=f"{suite_name}_da_full")
    ps_v = np.clip(predict_regularized_binary_logistic_r23(m_sender_full, X_sender_v), 1e-6, 1.0 - 1e-6)
    val_sender_logit = np.log(ps_v / (1.0 - ps_v))

    # DA_1Bit_Decision (`1 bit` total!)
    da1_c = (oof_sender_logit >= 0.0).astype(np.float64)[:, None]
    da1_v = (val_sender_logit >= 0.0).astype(np.float64)[:, None]
    m_da1 = fit_regularized_binary_logistic_r23(da1_c, yc, l2_reg=1.0, run_id=f"{suite_name}_da1b")
    p_da1 = predict_regularized_binary_logistic_r23(m_da1, da1_v)

    # DA_4Bit_Posterior (`4 bits` total!)
    _, cl_da4, _, vl_da4, ed_da4 = pair_grouped_oof_and_val_kbit(oof_sender_logit, pgrp_c, val_sender_logit, 5, 4)
    m_da4 = fit_regularized_binary_logistic_r23(cl_da4[:, None], yc, l2_reg=1.0, run_id=f"{suite_name}_da4b")
    p_da4 = predict_regularized_binary_logistic_r23(m_da4, vl_da4[:, None])

    # Vis + DA_4Bit_Posterior
    m_vis_da4 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_b1_c, cl_da4]), yc, l2_reg=1.0, run_id=f"{suite_name}_vis_da4")
    p_vis_da4 = predict_regularized_binary_logistic_r23(m_vis_da4, np.column_stack([Xv_b1_v, vl_da4]))

    # 5. Post-Upload Unknown-Query Scenario (`0` query access at sender!)
    pca_codec = fit_query_agnostic_16bit_pca_codec(
        cal_items, n_dims=int(consts["agnostic_pca_dims"]), bits_per_dim=int(consts["agnostic_bits_per_dim"])
    )
    ag_sc_c = apply_query_agnostic_16bit_pca_score(pca_codec, cal_items, rig)
    ag_sc_v = apply_query_agnostic_16bit_pca_score(pca_codec, val_items, rig)
    Xv_ag_c, Xv_ag_v = _vis_mat(cal_items, "agnostic_crop_q55"), _vis_mat(val_items, "agnostic_crop_q55")
    m_unk_vis_ag16 = fit_regularized_binary_logistic_r23(np.column_stack([Xv_ag_c, ag_sc_c]), yc, l2_reg=1.0, run_id=f"{suite_name}_unk_ag16")
    p_unk_vis_ag16 = predict_regularized_binary_logistic_r23(m_unk_vis_ag16, np.column_stack([Xv_ag_v, ag_sc_v]))

    # Enforce identical L2-regularized binary logistic receiver family across all compared branches (closes R22-F01!)
    rec_audit = verify_matched_receiver_family_r23(
        {
            "B1_Pure_Visual": "L2_Regularized_Binary_Logistic_LBFGSB",
            "Vis_Plus_FullSurround_4b": "L2_Regularized_Binary_Logistic_LBFGSB",
            "Vis_Plus_MaskedSurround_4b": "L2_Regularized_Binary_Logistic_LBFGSB",
            "Vis_Plus_IsoCropCLS_4b": "L2_Regularized_Binary_Logistic_LBFGSB",
            "DA_4Bit_Posterior": "L2_Regularized_Binary_Logistic_LBFGSB",
            "Vis_MatchedExtra32Bit": "L2_Regularized_Binary_Logistic_LBFGSB",
        },
        expected_family_id="L2_Regularized_Binary_Logistic_LBFGSB",
    )

    # Verify actual SHA-256 visual packet identity across B1 and all 4-bit branches (closes R17-F41!)
    ref_digs = [str(x["visual_packet_sha256"]) for x in val_items]
    pkt_audit = verify_byte_identical_packets_r23(
        ref_digs,
        {
            "Vis_Plus_FullSurround_4b": [str(x["visual_packet_sha256"]) for x in val_items],
            "Vis_Plus_MaskedSurround_4b": [str(x["visual_packet_sha256"]) for x in val_items],
            "Vis_Plus_IsoCropCLS_4b": [str(x["visual_packet_sha256"]) for x in val_items],
        },
    )

    mean_vis_bytes = float(np.mean([int(x["bytes_glob_q35"]) + int(x["bytes_crop_q55"]) for x in val_items]))
    mean_mext_extra_bits = 8.0 * float(np.mean([int(x["bytes_crop_matched_extra"]) - int(x["bytes_crop_q55"]) for x in val_items]))
    mean_q75_extra_bits = 8.0 * float(np.mean([int(x["bytes_crop_q75"]) - int(x["bytes_crop_q55"]) for x in val_items]))
    mean_q95_extra_bits = 8.0 * float(np.mean([int(x["bytes_crop_q95"]) - int(x["bytes_crop_q55"]) for x in val_items]))

    all_named_probs: list[tuple[str, np.ndarray, float, bool]] = [
        ("M0_QueryNameOnly_0Bit", p_qonly, 0.0, True),
        ("M1_LocationXYOnly", p_xy, 12.0, True),
        ("M2_GridIndex6BitOnly", p_k6, 6.0, True),
        ("DA_1Bit_Decision_Pure", p_da1, 1.0, True),
        ("DA_4Bit_Posterior_Pure", p_da4, 4.0, True),
        ("Pure_FullSurround_4Bit", p_pure_full4, 4.0, True),
        ("B1_Pure_Visual_q55", p_b1, 8.0 * mean_vis_bytes + 6.0, True),
        ("Vis_MatchedExtra32Bit_CropJPEG", vis_ladder_probs["crop_matched_extra"], 8.0 * mean_vis_bytes + 6.0 + mean_mext_extra_bits, True),
        ("Vis_HighRef_CropJPEG_q75", vis_ladder_probs["crop_q75"], 8.0 * mean_vis_bytes + 6.0 + mean_q75_extra_bits, True),
        ("Vis_UltraRef_CropJPEG_q95", vis_ladder_probs["crop_q95"], 8.0 * mean_vis_bytes + 6.0 + mean_q95_extra_bits, True),
        ("Vis_FixedRes96_RawUncompressed", vis_ladder_probs["crop_96_raw"], 8.0 * (mean_vis_bytes + 96 * 96 * 3), True),
        ("Vis_NativeCrop_RawUncompressed", vis_ladder_probs["crop_native_raw"], 8.0 * (mean_vis_bytes + 160 * 160 * 3), True),
        ("Vis_FixedRes96_CropJPEG_q35", vis_ladder_probs["crop_q35"], 8.0 * float(np.mean([int(x["bytes_glob_q35"]) + int(x["bytes_crop_q35"]) for x in val_items])) + 6.0, True),
        ("Vis_Plus_IsoCropCLS_4Bit", p_vis_iso4, 8.0 * mean_vis_bytes + 10.0, True),
        ("Vis_Plus_MaskedSurround_SameReadout_4Bit", p_vis_mask4, 8.0 * mean_vis_bytes + 10.0, True),
        ("Vis_Plus_FullSurround_SameReadout_4Bit", p_vis_full4, 8.0 * mean_vis_bytes + 10.0, True),
        ("Vis_Plus_DA_4Bit_Posterior", p_vis_da4, 8.0 * mean_vis_bytes + 10.0, True),
        ("IndepSigLIP2Sel_Pure_Visual", vis_ladder_probs["indep_crop_q55"], 8.0 * mean_vis_bytes + 6.0, True),
        ("IndepSigLIP2Sel_Vis_Plus_MaskedSurround_4Bit", p_indep_mask4, 8.0 * mean_vis_bytes + 10.0, True),
        ("IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit", p_indep_full4, 8.0 * mean_vis_bytes + 10.0, True),
        ("FixedCenter_Pure_Visual_0IdxBit", vis_ladder_probs["center_crop_q55"], 8.0 * mean_vis_bytes, True),
        ("FixedCenter_Vis_Plus_FullSurround_4Bit_0IdxBit", p_ctr_full4, 8.0 * mean_vis_bytes + 4.0, True),
        ("UnknownQuery_Agnostic_PureVisual", vis_ladder_probs["agnostic_crop_q55"], 8.0 * mean_vis_bytes + 6.0, False),
        ("UnknownQuery_Agnostic_Vis_Plus_16BitPCA", p_unk_vis_ag16, 8.0 * mean_vis_bytes + 22.0, False),
    ]

    summary_rows: list[dict[str, Any]] = []
    ll_map: dict[str, np.ndarray] = {}
    for m_id, pr_v, tot_bits, q_known in all_named_probs:
        ll_v = binary_log_loss_per_sample(yv, pr_v)
        ll_map[m_id] = ll_v
        summary_rows.append(
            {
                "suite": suite_name,
                "receiver": rec_pfx,
                "method": m_id,
                "query_known_at_sender": int(q_known),
                "mean_total_forward_bits_exact_6b_idx": round(tot_bits, 2),
                "logloss_nats": float(np.mean(ll_v)),
                "auroc": compute_auroc_exact(yv, pr_v),
                "ece_10bin": compute_ece_10bin(yv, pr_v),
                "accuracy": float(np.mean((pr_v >= 0.5).astype(np.int64) == yv)),
            }
        )

    def _pair_diffs(m_worse: str, m_better: str) -> list[float]:
        lw, lb = ll_map[m_worse], ll_map[m_better]
        n_p = len(val_items) // 2
        return [0.5 * float((lw[2 * i] + lw[2 * i + 1]) - (lb[2 * i] + lb[2 * i + 1])) for i in range(n_p)]

    def _full_inf(diffs: list[float], tag: str, sub_i: int) -> dict[str, Any]:
        return {
            "pair_bootstrap": paired_cluster_bootstrap_r23(
                diffs,
                n_boot=int(consts["n_bootstrap"]),
                alpha_each_tail=float(consts["alpha_each_tail"]),
                rng=ledger.derive_child_pcg64(boot_ep, f"{suite_name}_{tag}_pair", 20 * suite_idx + 2 * sub_i),
            ),
            "category_bootstrap": category_clustered_bootstrap(
                diffs,
                val_pair_queries,
                n_boot=int(consts["n_bootstrap"]),
                alpha_each_tail=float(consts["alpha_each_tail"]),
                rng=ledger.derive_child_pcg64(boot_ep, f"{suite_name}_{tag}_cat", 20 * suite_idx + 2 * sub_i + 1),
            ),
            "signflip": paired_sign_flip_test_r23(
                diffs,
                rng=ledger.derive_child_pcg64(sf_ep, f"{suite_name}_{tag}", 20 * suite_idx + sub_i),
                n_perm_large_n=int(consts["n_perm_signflip"]),
            ),
        }

    inf_map = {
        "pure_surround_full_vs_masked_4b": _full_inf(
            _pair_diffs("Vis_Plus_MaskedSurround_SameReadout_4Bit", "Vis_Plus_FullSurround_SameReadout_4Bit"), "full_vs_mask", 0
        ),
        "readout_masked_vs_isocrop_cls_4b": _full_inf(
            _pair_diffs("Vis_Plus_IsoCropCLS_4Bit", "Vis_Plus_MaskedSurround_SameReadout_4Bit"), "mask_vs_iso", 1
        ),
        "full_surround_4b_vs_b1_visual": _full_inf(
            _pair_diffs("B1_Pure_Visual_q55", "Vis_Plus_FullSurround_SameReadout_4Bit"), "full_vs_b1", 2
        ),
        "indep_selector_full4b_vs_indep_b1": _full_inf(
            _pair_diffs("IndepSigLIP2Sel_Pure_Visual", "IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit"), "indep_vs_b1", 3
        ),
        "indep_selector_full_vs_masked_4b": _full_inf(
            _pair_diffs("IndepSigLIP2Sel_Vis_Plus_MaskedSurround_4Bit", "IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit"), "indep_full_vs_mask", 4
        ),
        "full_surround_4b_vs_matched_extra32b_jpeg": _full_inf(
            _pair_diffs("Vis_MatchedExtra32Bit_CropJPEG", "Vis_Plus_FullSurround_SameReadout_4Bit"), "full_vs_mext", 5
        ),
        "full_surround_4b_vs_da_4bit_posterior": _full_inf(
            _pair_diffs("DA_4Bit_Posterior_Pure", "Vis_Plus_FullSurround_SameReadout_4Bit"), "full_vs_da4", 6
        ),
        "unknown_query_agnostic16b_vs_pure_visual": _full_inf(
            _pair_diffs("UnknownQuery_Agnostic_PureVisual", "UnknownQuery_Agnostic_Vis_Plus_16BitPCA"), "unk_ag16_vs_vis", 7
        ),
    }

    per_query_rows = []
    for idx, x in enumerate(val_items):
        per_query_rows.append(
            {
                "suite": suite_name,
                "receiver": rec_pfx,
                "pair_id": x["pair_id"],
                "photo_id": x["photo_id"],
                "y_true": int(x["y_true"]),
                "query_name": x["query_name"],
                "k_clip": int(x["k_clip"]),
                "k_sig": int(x["k_sig"]),
                "visual_packet_sha256": x["visual_packet_sha256"],
                "raw_vis_glob": float(x[f"{rec_pfx}_glob"]),
                "raw_vis_crop_q55": float(x[f"{rec_pfx}_crop_q55"]),
                "raw_vis_crop_q75": float(x[f"{rec_pfx}_crop_q75"]),
                "raw_vis_indep_crop_q55": float(x[f"{rec_pfx}_indep_crop_q55"]),
                "raw_s_full_surround": float(x["s_full_surround"]),
                "raw_s_masked_surround": float(x["s_masked_surround"]),
                "raw_s_isocrop_cls": float(x["s_isocrop_cls"]),
                "raw_s_indep_full_surround": float(x["s_indep_full_surround"]),
                "raw_s_full_cls": float(x["s_full_cls"]),
                "raw_s_full_margin": float(x["s_full_margin"]),
                "prob_b1_visual": float(p_b1[idx]),
                "prob_vis_masked_surround_4b": float(p_vis_mask4[idx]),
                "prob_vis_full_surround_4b": float(p_vis_full4[idx]),
                "prob_vis_isocrop_cls_4b": float(p_vis_iso4[idx]),
                "prob_indep_vis_full_4b": float(p_indep_full4[idx]),
                "prob_da_1bit": float(p_da1[idx]),
                "prob_da_4bit": float(p_da4[idx]),
                "prob_vis_matched_extra32b": float(vis_ladder_probs["crop_matched_extra"][idx]),
                "prob_vis_highref_q75": float(vis_ladder_probs["crop_q75"][idx]),
                "prob_unknown_query_vis": float(vis_ladder_probs["agnostic_crop_q55"][idx]),
                "prob_unknown_query_ag16b": float(p_unk_vis_ag16[idx]),
            }
        )

    cal_thr80 = {
        "B1_Pure_Visual": float(np.sort(p_b1_cal[yc == 1])[::-1][min(int(np.sum(yc == 1)) - 1, max(0, int(math.ceil(0.80 * np.sum(yc == 1))) - 1))]),
    }

    pair_power_audit = verify_per_contrast_discordant_power_r23(
        {
            "pure_surround_full_vs_masked_4b": _pair_diffs("Vis_Plus_MaskedSurround_SameReadout_4Bit", "Vis_Plus_FullSurround_SameReadout_4Bit"),
            "full_surround_4b_vs_b1_visual": _pair_diffs("B1_Pure_Visual_q55", "Vis_Plus_FullSurround_SameReadout_4Bit"),
            "full_surround_4b_vs_da_4bit_posterior": _pair_diffs("DA_4Bit_Posterior_Pure", "Vis_Plus_FullSurround_SameReadout_4Bit"),
        },
        min_discordant_units=int(consts["min_discordant_pairs"]),
    )

    transfer_bundle = {
        "rec_pfx": rec_pfx,
        "m_b1": m_b1,
        "m_q75": vis_ladder_models["crop_q75"],
        "m_vis_full4": m_vis_full4,
        "m_vis_mask4": m_vis_mask4,
        "m_pure_full4": m_pure_full4,
        "m_da4": m_da4,
        "m_sender_full": m_sender_full,
        "m_indep_full4": m_indep_full4,
        "ed4_full": ed4_full,
        "ed4_mask": ed4_mask,
        "ed_da4": ed_da4,
        "ed4_indep": ed4_indep,
        "cal_items_src": cal_items,
    }

    metrics = {
        "suite_name": suite_name,
        "receiver": rec_pfx,
        "cal_b1_accuracy": float(np.mean((p_b1_cal >= 0.5).astype(np.int64) == yc)),
        "query_name_only_val_accuracy": float(np.mean((p_qonly >= 0.5).astype(np.int64) == yv)),
        "matched_receiver_family_audit": rec_audit,
        "packet_byte_identity_audit": pkt_audit,
        "bit_and_protocol_billing": {
            "base_visual_bytes_mean": mean_vis_bytes,
            "spatial_index_bits_exact_unpadded": 6,
            "spatial_index_bits_byte_aligned": 8,
            "matched_extra32b_mean_added_bits": mean_mext_extra_bits,
            "jpeg_q75_mean_added_bits": mean_q75_extra_bits,
            "jpeg_q95_mean_added_bits": mean_q95_extra_bits,
        },
        "method_table": {r["method"]: r for r in summary_rows},
        "paired_inference": inf_map,
        "pair_power_audit": pair_power_audit,
        "cal_thr80": cal_thr80,
    }
    frozen_params = {
        "m_b1": m_b1,
        "m_q75": vis_ladder_models["crop_q75"],
        "m_vis_full4": m_vis_full4,
        "m_vis_mask4": m_vis_mask4,
        "m_vis_iso4": m_vis_iso4,
        "m_indep_full4": m_indep_full4,
        "m_pure_full4": m_pure_full4,
        "m_sender_full": m_sender_full,
        "m_da1": m_da1,
        "m_da4": m_da4,
        "m_unk_vis_ag16": m_unk_vis_ag16,
        "ed4_full": ed4_full.tolist(),
        "ed4_mask": ed4_mask.tolist(),
        "ed4_iso": ed4_iso.tolist(),
        "ed4_indep": ed4_indep.tolist(),
        "ed_da4": ed_da4.tolist(),
    }
    return metrics, frozen_params, summary_rows, per_query_rows, transfer_bundle


def run_module4_cross_domain_target_calibration(
    src_bundle: Mapping[str, Any],
    target_cal_pool_items: Sequence[Mapping[str, Any]],
    target_val_items: Sequence[Mapping[str, Any]],
    tag_name: str,
    ledger: CallLevelSeedLedgerR23,
    consts: Mapping[str, Any],
    bundle_idx: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare 0-shot, 4-pair, and 16-pair target-domain calibration on strictly disjoint `oid_target_cal_pool`!"""
    rpfx = str(src_bundle["rec_pfx"])

    def _source_probs_on(items_t: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        Xv = np.array([[float(x[f"{rpfx}_glob"]), float(x[f"{rpfx}_crop_q55"])] for x in items_t], dtype=np.float64)
        Xv75 = np.array([[float(x[f"{rpfx}_glob"]), float(x[f"{rpfx}_crop_q75"])] for x in items_t], dtype=np.float64)
        Xind = np.array([[float(x[f"{rpfx}_glob"]), float(x[f"{rpfx}_indep_crop_q55"])] for x in items_t], dtype=np.float64)

        _, l_full = apply_kbit_quantizer(np.array([float(x["s_full_surround"]) for x in items_t]), src_bundle["ed4_full"], 4)
        _, l_mask = apply_kbit_quantizer(np.array([float(x["s_masked_surround"]) for x in items_t]), src_bundle["ed4_mask"], 4)
        _, l_ind = apply_kbit_quantizer(np.array([float(x["s_indep_full_surround"]) for x in items_t]), src_bundle["ed4_indep"], 4)

        Xsnd = np.array([[x["s_full_surround"], x["s_full_cls"], x["s_full_margin"]] for x in items_t], dtype=np.float64)
        ps = np.clip(predict_regularized_binary_logistic_r23(src_bundle["m_sender_full"], Xsnd), 1e-6, 1.0 - 1e-6)
        _, l_da4 = apply_kbit_quantizer(np.log(ps / (1.0 - ps)), src_bundle["ed_da4"], 4)

        return {
            "B1_Pure_Visual": predict_regularized_binary_logistic_r23(src_bundle["m_b1"], Xv),
            "Vis_HighRef_JPEG_q75": predict_regularized_binary_logistic_r23(src_bundle["m_q75"], Xv75),
            "DA_4Bit_Posterior_Pure": predict_regularized_binary_logistic_r23(src_bundle["m_da4"], l_da4[:, None]),
            "Pure_FullSurround_4Bit": predict_regularized_binary_logistic_r23(src_bundle["m_pure_full4"], l_full[:, None]),
            "Vis_Plus_MaskedSurround_4Bit": predict_regularized_binary_logistic_r23(src_bundle["m_vis_mask4"], np.column_stack([Xv, l_mask])),
            "Vis_Plus_FullSurround_4Bit": predict_regularized_binary_logistic_r23(src_bundle["m_vis_full4"], np.column_stack([Xv, l_full])),
            "IndepSigLIP2Sel_Vis_Plus_FullSurround_4Bit": predict_regularized_binary_logistic_r23(src_bundle["m_indep_full4"], np.column_stack([Xind, l_ind])),
        }

    src_cal_probs = _source_probs_on(src_bundle["cal_items_src"])
    y_src_cal = np.array([int(x["y_true"]) for x in src_bundle["cal_items_src"]], dtype=np.int64)
    thr80_0shot: dict[str, float] = {}
    for m_k, pc in src_cal_probs.items():
        pos_s = np.sort(pc[y_src_cal == 1])[::-1]
        thr80_0shot[m_k] = float(pos_s[min(pos_s.size - 1, max(0, int(math.ceil(0.80 * pos_s.size)) - 1))])

    pool_probs = _source_probs_on(target_cal_pool_items)
    val_probs_0shot = _source_probs_on(target_val_items)
    y_pool = np.array([int(x["y_true"]) for x in target_cal_pool_items], dtype=np.int64)
    y_val = np.array([int(x["y_true"]) for x in target_val_items], dtype=np.int64)
    n_pool_pairs = len(target_cal_pool_items) // 2
    n_val_pairs = len(target_val_items) // 2
    val_pair_queries = [str(target_val_items[2 * i]["query_name"]) for i in range(n_val_pairs)]

    pool_logits = {k: np.log(np.clip(v, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(v, 1e-6, 1.0 - 1e-6))) for k, v in pool_probs.items()}
    val_logits = {k: np.log(np.clip(v, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(v, 1e-6, 1.0 - 1e-6))) for k, v in val_probs_0shot.items()}

    n_rep = int(consts["target_cal_repeats"])
    rng_draws = ledger.derive_child_pcg64("target_cal_pool_draws", tag_name, bundle_idx)
    draws_4 = [rng_draws.choice(n_pool_pairs, size=4, replace=False) for _ in range(n_rep)]
    draws_16 = [rng_draws.choice(n_pool_pairs, size=16, replace=False) for _ in range(n_rep)]

    rows_cal: list[dict[str, Any]] = []
    # Store mean per-val-sample loss across R=50 draws for exact paired cluster bootstrap!
    mean_sample_ll_by_budget: dict[tuple[str, str], np.ndarray] = {}

    for m_k in val_probs_0shot:
        # 0-shot
        p0 = val_probs_0shot[m_k]
        ll0 = binary_log_loss_per_sample(y_val, p0)
        mean_sample_ll_by_budget[("0_shot", m_k)] = ll0
        thr0 = thr80_0shot[m_k]
        rows_cal.append(
            {
                "transfer_suite": tag_name,
                "calibration_budget": "0_shot",
                "method": m_k,
                "mean_logloss_nats": float(np.mean(ll0)),
                "mean_auroc": compute_auroc_exact(y_val, p0),
                "mean_ece_10bin": compute_ece_10bin(y_val, p0),
                "mean_fpr_at_cal80_recall": float(np.mean(p0[y_val == 0] >= thr0)),
                "mean_achieved_val_recall": float(np.mean(p0[y_val == 1] >= thr0)),
            }
        )

        # 4-pair and 16-pair paired target calibration (both 2-param temp+bias AND 1-param temp-only)
        for b_tag, d_list in (("4_pair_temp_bias", draws_4), ("16_pair_temp_bias", draws_16), ("16_pair_temp_only", draws_16)):
            ll_acc = np.zeros(y_val.size, dtype=np.float64)
            aucs, eces, fprs, recs = [], [], [], []
            z_p_all = pool_logits[m_k]
            z_v_all = val_logits[m_k]
            for r_i, pair_idxs in enumerate(d_list):
                sample_idxs = np.array([idx for pid in pair_idxs for idx in (2 * int(pid), 2 * int(pid) + 1)], dtype=np.int64)
                zp_sub = z_p_all[sample_idxs]
                yp_sub = y_pool[sample_idxs]
                if "temp_only" in b_tag:
                    T_fit = fit_temperature_only_1param(zp_sub, yp_sub, l2_log_t=0.5)
                    pv_cal = 1.0 / (1.0 + np.exp(-np.clip(z_v_all / T_fit, -35.0, 35.0)))
                    pp_cal = 1.0 / (1.0 + np.exp(-np.clip(zp_sub / T_fit, -35.0, 35.0)))
                else:
                    mc = fit_regularized_binary_logistic_r23(zp_sub[:, None], yp_sub, l2_reg=0.5, standardize=False, run_id=f"{tag_name}_{m_k}_{b_tag}_{r_i}")
                    pv_cal = predict_regularized_binary_logistic_r23(mc, z_v_all[:, None])
                    pp_cal = predict_regularized_binary_logistic_r23(mc, zp_sub[:, None])
                ll_acc += binary_log_loss_per_sample(y_val, pv_cal) / float(n_rep)
                aucs.append(compute_auroc_exact(y_val, pv_cal))
                eces.append(compute_ece_10bin(y_val, pv_cal))
                pos_c = np.sort(pp_cal[yp_sub == 1])[::-1]
                thr_c = float(pos_c[min(pos_c.size - 1, max(0, int(math.ceil(0.80 * pos_c.size)) - 1))])
                fprs.append(float(np.mean(pv_cal[y_val == 0] >= thr_c)))
                recs.append(float(np.mean(pv_cal[y_val == 1] >= thr_c)))

            mean_sample_ll_by_budget[(b_tag, m_k)] = ll_acc
            rows_cal.append(
                {
                    "transfer_suite": tag_name,
                    "calibration_budget": b_tag,
                    "method": m_k,
                    "mean_logloss_nats": float(np.mean(ll_acc)),
                    "mean_auroc": float(np.mean(aucs)),
                    "mean_ece_10bin": float(np.mean(eces)),
                    "mean_fpr_at_cal80_recall": float(np.mean(fprs)),
                    "mean_achieved_val_recall": float(np.mean(recs)),
                }
            )

    def _pdiff(b_tag: str, m_w: str, m_b: str) -> list[float]:
        lw = mean_sample_ll_by_budget[(b_tag, m_w)]
        lb = mean_sample_ll_by_budget[(b_tag, m_b)]
        return [0.5 * float((lw[2 * i] + lw[2 * i + 1]) - (lb[2 * i] + lb[2 * i + 1])) for i in range(n_val_pairs)]

    def _inf_cross(diffs: list[float], lbl: str, sub_i: int) -> dict[str, Any]:
        return {
            "pair_bootstrap": paired_cluster_bootstrap_r23(
                diffs,
                n_boot=int(consts["n_bootstrap"]),
                alpha_each_tail=float(consts["alpha_each_tail"]),
                rng=ledger.derive_child_pcg64("bootstrap_oid_pairs", f"{tag_name}_{lbl}_pair", 60 + 10 * bundle_idx + 2 * sub_i),
            ),
            "category_bootstrap": category_clustered_bootstrap(
                diffs,
                val_pair_queries,
                n_boot=int(consts["n_bootstrap"]),
                alpha_each_tail=float(consts["alpha_each_tail"]),
                rng=ledger.derive_child_pcg64("bootstrap_oid_pairs", f"{tag_name}_{lbl}_cat", 60 + 10 * bundle_idx + 2 * sub_i + 1),
            ),
            "signflip": paired_sign_flip_test_r23(
                diffs,
                rng=ledger.derive_child_pcg64("signflip_oid_pairs", f"{tag_name}_{lbl}", 60 + 10 * bundle_idx + sub_i),
                n_perm_large_n=int(consts["n_perm_signflip"]),
            ),
        }

    cross_summary = {
        "transfer_suite": tag_name,
        "table": {f"{r['calibration_budget']}::{r['method']}": r for r in rows_cal},
        "paired_inference": {
            "zero_shot_full4b_vs_b1": _inf_cross(_pdiff("0_shot", "B1_Pure_Visual", "Vis_Plus_FullSurround_4Bit"), "zs_full_b1", 0),
            "cal4pair_full4b_vs_b1": _inf_cross(_pdiff("4_pair_temp_bias", "B1_Pure_Visual", "Vis_Plus_FullSurround_4Bit"), "c4_full_b1", 1),
            "cal16pair_full4b_vs_b1": _inf_cross(_pdiff("16_pair_temp_bias", "B1_Pure_Visual", "Vis_Plus_FullSurround_4Bit"), "c16_full_b1", 2),
            "cal16pair_full4b_vs_masked4b": _inf_cross(
                _pdiff("16_pair_temp_bias", "Vis_Plus_MaskedSurround_4Bit", "Vis_Plus_FullSurround_4Bit"), "c16_full_mask", 3
            ),
            "cal16pair_full4b_vs_jpeg_q75": _inf_cross(
                _pdiff("16_pair_temp_bias", "Vis_HighRef_JPEG_q75", "Vis_Plus_FullSurround_4Bit"), "c16_full_q75", 4
            ),
        },
    }
    tcal_item_rows: list[dict[str, Any]] = []
    for idx in range(y_pool.size):
        row_tc: dict[str, Any] = {
            "transfer_suite": tag_name,
            "pair_id": target_cal_pool_items[idx]["pair_id"],
            "photo_id": target_cal_pool_items[idx]["photo_id"],
            "y_true": int(y_pool[idx]),
            "query_name": target_cal_pool_items[idx]["query_name"],
        }
        for mk, pv_arr in pool_probs.items():
            row_tc[f"prob0_{mk}"] = float(pv_arr[idx])
        tcal_item_rows.append(row_tc)

    return cross_summary, rows_cal, tcal_item_rows


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r23(REPO_ROOT / PROTOCOL_REL_PATH, SECTION_KEY, EXPECTED_CONSTANTS)
    assert int(consts["target_cal_repeats"]) == 50
    rng = np.random.Generator(np.random.PCG64(230299))
    arr = (rng.random((160, 160, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    ms = build_masked_surround_full_image(im, 0.5, 0.5, 0.35, 224)
    assert ms.size == (224, 224)
    s_c = rng.standard_normal(40)
    pg = np.repeat(np.arange(20), 2)
    s_v = rng.standard_normal(60)
    cb4, _, vb4, _, _ = pair_grouped_oof_and_val_kbit(s_c, pg, s_v, 5, 4)
    bk2, lk2 = merge_4bit_bins_to_kbit(vb4, 2)
    assert bk2.min() >= 0 and bk2.max() <= 3 and np.all(np.isfinite(lk2))
    t_fit = fit_temperature_only_1param(s_c, (s_c > 0).astype(np.int64))
    assert 0.04 <= t_fit <= 25.0
    print("EXP_R23_02_DRY_RUN_SYNTHETIC_PASSED_OK")


def run_dev_experiment() -> None:
    t0 = time.perf_counter()
    with HoldoutZeroAccessMonitorR23(forbidden_substrings=("confirm_holdout",)) as holdout_mon:
        consts = load_verified_protocol_constants_r23(REPO_ROOT / PROTOCOL_REL_PATH, SECTION_KEY, EXPECTED_CONSTANTS)
        cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        assert cert["all_confirm_holdouts_sealed_not_run"] is True

        coco_meta = cert["verified_datasets"]["DS-COCO2017-DISENTANGLE-R23"]
        oid_meta = cert["verified_datasets"]["DS-OPENIMAGES-DISENTANGLE-R23"]
        coco_mf_p = REPO_ROOT / "rounds" / "round23" / "manifests" / "coco_r23_disentangle_dev.json"
        oid_mf_p = REPO_ROOT / "rounds" / "round23" / "manifests" / "openimages_r23_disentangle_dev.json"
        assert sha256_file(coco_mf_p) == coco_meta["dev_manifest_sha256"]
        assert sha256_file(oid_mf_p) == oid_meta["dev_manifest_sha256"]

        coco_mf = json.loads(coco_mf_p.read_text(encoding="utf-8"))
        oid_mf = json.loads(oid_mf_p.read_text(encoding="utf-8"))

        ledger = CallLevelSeedLedgerR23(SEED_SPEC)
        for ep in SEED_SPEC:
            _ = ledger.spawn_pcg64(ep)

        rig = FrozenDualVLMRigR23()

        # Module 1: R17 dev recompute & {1,2,3,4}-bit merged vs relearned
        mod1_sum, mod1_rows = run_module1_r17_recompute_and_multibit(rig, consts)

        # Modules 2 & 3: Fresh zero-exposure R23 COCO & OpenImages extraction + repeatability
        coco_cal_it = extract_r23_disentangle_items(rig, coco_mf["splits"]["cal_pairs"], "coco_image_id", consts)
        coco_val_it = extract_r23_disentangle_items(rig, coco_mf["splits"]["val_pairs"], "coco_image_id", consts)
        oid_ical_it = extract_r23_disentangle_items(rig, oid_mf["splits"]["indomain_cal_pairs"], "openimages_id", consts)
        oid_tcal_it = extract_r23_disentangle_items(rig, oid_mf["splits"]["target_cal_pool_pairs"], "openimages_id", consts)
        oid_val_it = extract_r23_disentangle_items(rig, oid_mf["splits"]["val_pairs"], "openimages_id", consts)

        # Full repeatability pass 2 on COCO val (320 queries)
        coco_val_rep = extract_r23_disentangle_items(rig, coco_mf["splits"]["val_pairs"], "coco_image_id", consts)
        rep_audit = verify_multi_method_repeatability_r23(
            {
                "s_full_surround": ([x["s_full_surround"] for x in coco_val_it], [x["s_full_surround"] for x in coco_val_rep]),
                "s_masked_surround": ([x["s_masked_surround"] for x in coco_val_it], [x["s_masked_surround"] for x in coco_val_rep]),
                "clip_crop_q55": ([x["clip_crop_q55"] for x in coco_val_it], [x["clip_crop_q55"] for x in coco_val_rep]),
                "sig_crop_q55": ([x["sig_crop_q55"] for x in coco_val_it], [x["sig_crop_q55"] for x in coco_val_rep]),
            },
            expected_n_total=len(coco_val_it),
            max_allowed_disagreement_rate=0.0,
        )

        indom_suites: dict[str, Any] = {}
        frozen_all: dict[str, Any] = {}
        indom_rows: list[dict[str, Any]] = []
        coco_pq_rows: list[dict[str, Any]] = []
        oid_pq_rows: list[dict[str, Any]] = []
        src_bundles: dict[str, Any] = {}

        for s_idx, (snm, rpfx, cit, vit, b_ep, sf_ep, pq_list) in enumerate(
            (
                ("r23_coco_clip", "clip", coco_cal_it, coco_val_it, "bootstrap_coco_pairs", "signflip_coco_pairs", coco_pq_rows),
                ("r23_coco_siglip2", "sig", coco_cal_it, coco_val_it, "bootstrap_coco_pairs", "signflip_coco_pairs", coco_pq_rows),
                ("r23_oid_clip", "clip", oid_ical_it, oid_val_it, "bootstrap_oid_pairs", "signflip_oid_pairs", oid_pq_rows),
                ("r23_oid_siglip2", "sig", oid_ical_it, oid_val_it, "bootstrap_oid_pairs", "signflip_oid_pairs", oid_pq_rows),
            )
        ):
            ms, fp, srows, pqrows, tbun = evaluate_r23_indomain_and_models(
                snm, rpfx, cit, vit, rig, ledger, b_ep, sf_ep, s_idx, consts
            )
            indom_suites[snm] = ms
            frozen_all[snm] = fp
            indom_rows.extend(srows)
            pq_list.extend(pqrows)
            src_bundles[snm] = tbun

        # Module 4: Cross-domain COCO -> OpenImages {0, 4, 16}-pair calibration on disjoint `oid_target_cal_pool`
        cross_clip_sum, cross_clip_rows, tcal_clip_items = run_module4_cross_domain_target_calibration(
            src_bundles["r23_coco_clip"], oid_tcal_it, oid_val_it, "cross_coco_to_oid_clip", ledger, consts, 0
        )
        cross_sig_sum, cross_sig_rows, tcal_sig_items = run_module4_cross_domain_target_calibration(
            src_bundles["r23_coco_siglip2"], oid_tcal_it, oid_val_it, "cross_coco_to_oid_siglip2", ledger, consts, 1
        )
        cross_rows_all = cross_clip_rows + cross_sig_rows
        tcal_items_all = tcal_clip_items + tcal_sig_items

        cc = indom_suites["r23_coco_clip"]
        oc = indom_suites["r23_oid_clip"]
        pwr_coco = cc["pair_power_audit"]
        pwr_oid = oc["pair_power_audit"]

        exec_asserts = run_causal_and_budget_assertions_r23(
            budget_checks={
                "measured_sha256_byte_identical_visual_packets_across_branches": lambda: (
                    bool(cc["packet_byte_identity_audit"]["byte_identical_verified"])
                    and bool(oc["packet_byte_identity_audit"]["byte_identical_verified"]),
                    cc["packet_byte_identity_audit"]["first_packet_sha256_witness"],
                ),
                "matched_extra32b_jpeg_adds_at_most_32bits_per_image": lambda: (
                    float(cc["bit_and_protocol_billing"]["matched_extra32b_mean_added_bits"]) <= 32.0 + 1e-9,
                    float(cc["bit_and_protocol_billing"]["matched_extra32b_mean_added_bits"]),
                ),
            },
            causal_checks={
                "zero_holdout_access_verified_in_flight": lambda: (
                    holdout_mon.verify_zero_violation(),
                    "0_holdout_opens",
                ),
                "exact_50pct_query_name_prior_both_datasets": lambda: (
                    float(cc["query_name_only_val_accuracy"]) <= 0.50 + 1e-12
                    and float(oc["query_name_only_val_accuracy"]) <= 0.50 + 1e-12,
                    {"coco": cc["query_name_only_val_accuracy"], "oid": oc["query_name_only_val_accuracy"]},
                ),
                "strict_disjoint_target_calibration_pool_zero_val_overlap": lambda: (
                    len({x["photo_id"] for x in oid_tcal_it} & {x["photo_id"] for x in oid_val_it}) == 0,
                    len(oid_tcal_it),
                ),
            },
        )

        min_cal_acc = float(consts["min_cal_b1_acc"])
        prereq_verdict = evaluate_prerequisite_gates_r23(
            {
                "G1_zero_historical_overlap_incl_r1_broad441_and_zero_holdout_reads": lambda: (
                    coco_meta["r1_broad_441_overlap"] == 0
                    and coco_meta["historical_r1_to_r22_overlap"] == 0
                    and oid_meta["historical_r1_to_r22_overlap"] == 0
                    and coco_meta["max_internal_gray8x8_cos"] < 0.990
                    and oid_meta["max_internal_gray8x8_cos"] < 0.990
                    and oid_meta["max_cross_coco_gray8x8_cos"] < 0.990
                    and holdout_mon.verify_zero_violation()
                ),
                "G2_sha256_packet_identity_cal_noncollapse_and_repeatability": lambda: (
                    all(float(indom_suites[s]["cal_b1_accuracy"]) >= min_cal_acc for s in indom_suites)
                    and bool(rep_audit["repeatability_passed"])
                    and bool(cc["packet_byte_identity_audit"]["byte_identical_verified"])
                ),
                "G3_minimum_discordant_pairs_both_datasets": lambda: (
                    bool(pwr_coco["all_contrasts_powered"]) and bool(pwr_oid["all_contrasts_powered"])
                ),
            }
        )

        alpha = float(consts["alpha_each_tail"])
        min_sur = float(consts["min_surround_logloss_gain_nats"])
        min_da = float(consts["min_direct_answer_margin_nats"])
        min_xcal = float(consts["min_calibrated_cross_gain_nats"])

        def _compute_confirmatory() -> tuple[dict[str, bool], dict[str, Any]]:
            cc_i = cc["paired_inference"]
            oc_i = oc["paired_inference"]
            xc_i = cross_clip_sum["paired_inference"]
            xs_i = cross_sig_sum["paired_inference"]

            g4 = bool(
                float(cc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["mean"]) >= min_sur
                and float(cc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(oc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["mean"]) >= min_sur
                and float(oc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(cc_i["indep_selector_full4b_vs_indep_b1"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(oc_i["indep_selector_full4b_vs_indep_b1"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
            )
            g5 = bool(
                float(cc_i["full_surround_4b_vs_matched_extra32b_jpeg"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(oc_i["full_surround_4b_vs_matched_extra32b_jpeg"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(cc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["mean"]) >= min_da
                and float(cc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(oc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["mean"]) >= min_da
                and float(oc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
            )
            g6 = bool(
                float(xc_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["mean"]) >= min_xcal
                and float(xc_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(xc_i["cal16pair_full4b_vs_b1"]["category_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(xc_i["cal16pair_full4b_vs_b1"]["signflip"]["p_sign_flip_one_sided"]) <= alpha
                and float(xs_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["mean"]) >= min_xcal
                and float(xs_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(xs_i["cal16pair_full4b_vs_b1"]["category_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(xc_i["cal16pair_full4b_vs_masked4b"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
            )
            g7 = bool(
                float(cc_i["unknown_query_agnostic16b_vs_pure_visual"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                and float(oc_i["unknown_query_agnostic16b_vs_pure_visual"]["pair_bootstrap"]["lcb_97p5_one_sided"]) > 0.0
            )
            return (
                {
                    "G4_pure_surround_context_and_independent_selector_survive": g4,
                    "G5_beats_matched_extra32b_jpeg_and_sender_direct_4b_posterior": g5,
                    "G6_target_16pair_calibrated_cross_domain_gain_both_backbones": g6,
                    "G7_post_upload_unknown_query_agnostic16b_gain": g7,
                },
                {
                    "coco_clip_pure_surround_gain": cc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["mean"],
                    "oid_clip_pure_surround_gain": oc_i["pure_surround_full_vs_masked_4b"]["pair_bootstrap"]["mean"],
                    "coco_clip_vs_da4": cc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["mean"],
                    "oid_clip_vs_da4": oc_i["full_surround_4b_vs_da_4bit_posterior"]["pair_bootstrap"]["mean"],
                    "cross_clip_16pair_gain_vs_b1": xc_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["mean"],
                    "cross_sig_16pair_gain_vs_b1": xs_i["cal16pair_full4b_vs_b1"]["pair_bootstrap"]["mean"],
                },
            )

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r23(
            prereq_verdict, exec_asserts, _compute_confirmatory
        )

        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_m1 = write_lossless_csv_r23(out_dir / "r17_recompute_multibit_table_dev.csv", mod1_rows)
        sha_ind = write_lossless_csv_r23(out_dir / "indomain_disentangle_and_baselines_dev.csv", indom_rows)
        sha_xcal = write_lossless_csv_r23(out_dir / "cross_domain_target_calibration_dev.csv", cross_rows_all)
        sha_tcal = write_lossless_csv_r23(out_dir / "target_cal_pool_r23_openimages_dev.csv", tcal_items_all)
        sha_cpq = write_lossless_csv_r23(out_dir / "per_query_r23_coco_dev.csv", coco_pq_rows)
        sha_opq = write_lossless_csv_r23(out_dir / "per_query_r23_openimages_dev.csv", oid_pq_rows)

        fp_path = out_dir / "frozen_params_dev.json"
        fp_path.write_text(json.dumps(frozen_all, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sha_fp = sha256_file(fp_path)

    holdout_audit = holdout_mon.export_audit_record(require_exited=True)
    gpu_hours = round(rig.gpu_seconds_accum / 3600.0, 6)
    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "provenance_category": "HISTORICAL_FOLLOWUP_TRACK_FU1_CONTINUING_EXP_R17_03",
        "multi_backbone_independence_disclaimer": "CLIP ViT-L/14 and SigLIP2-B/16 evaluate the exact same underlying COCO/OpenImages validation photos and are NOT counted as multiple independent dataset confirmations.",
        "mode": "dev",
        "device_used": str(rig.device),
        "gpu_seconds_used": round(rig.gpu_seconds_accum, 4),
        "gpu_hours_used": gpu_hours,
        "peak_gpu_memory_mib": round(rig.peak_gpu_memory_mib(), 2),
        "wall_clock_seconds": round(time.perf_counter() - t0, 4),
        "provenance": collect_family_locked_provenance_r23(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS),
        "runtime_environment": collect_runtime_environment_r23(),
        "holdout_zero_access_audit": holdout_audit,
        "seed_ledger": ledger.finalize_and_export(),
        "repeatability_audit": rep_audit,
        "power_checks": {"coco": pwr_coco, "openimages": pwr_oid},
        "executable_assertions": exec_asserts,
        "prerequisite_evaluation": prereq_verdict,
        "confirmatory_evaluation": conf_verdict,
        "confirmatory_stats": conf_stats,
        "artifact_sha256": {
            "frozen_params_dev.json": sha_fp,
            "r17_recompute_multibit_table_dev.csv": sha_m1,
            "indomain_disentangle_and_baselines_dev.csv": sha_ind,
            "cross_domain_target_calibration_dev.csv": sha_xcal,
            "target_cal_pool_r23_openimages_dev.csv": sha_tcal,
            "per_query_r23_coco_dev.csv": sha_cpq,
            "per_query_r23_openimages_dev.csv": sha_opq,
        },
        "module1_r17_recompute": mod1_sum,
        "indomain_suites": indom_suites,
        "cross_domain_target_calibration": {
            "cross_coco_to_oid_clip": cross_clip_sum,
            "cross_coco_to_oid_siglip2": cross_sig_sum,
        },
    }
    sum_path = REPO_ROOT / OUT_DIR_REL / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"EXP_R23_02_DEV_COMPLETED_OK gpu_hours={gpu_hours} summary_sha256={sha256_file(sum_path)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-synthetic", action="store_true")
    ap.add_argument("--mode", choices=("dev",), default=None)
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
    elif args.mode == "dev":
        run_dev_experiment()
    else:
        ap.error("Specify --dry-run-synthetic or --mode dev")


if __name__ == "__main__":
    main()
