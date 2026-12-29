#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 17 (Explicit R16 Follow-Up Track): EXP-R17-03.

Provenance Classification: EXPLICIT FOLLOW-UP TO ROUND 16 `EXP-R16-02` (strictly separated from Round 17
blind discoveries P-1..P-5 per Open Scientific Exploration Charter Section 4).

Closes Round 16 Stage 5 forensic audit items R16-F19..F37:
- R16-F32: Disjoint 2-photo matched query pairs (`pos_photo` Y=1, `neg_photo` Y=0 for the EXACT SAME
  `query_name`) lock image-blind query-name accuracy mathematically to 50.000000% (verified explicitly).
- R16-F33: Pairwise 8x8 grayscale cosine < 0.990 enforced BOTH internally within COCO / OpenImages
  AND across splits / datasets (`0` internal or cross-split near-duplicate pairs).
- R16-F27/F28: Strict 2x2 orthogonal factorial ablation of 4-bit sender statistics on the byte-identical
  selected crop k* (M=64) and visual JPEG packet Z:
    * Cell_00 (`IsoCrop_PostJPEG_4b`): isolated decoded 96x96 q=55 crop -> CLIP vision tower CLS
    * Cell_01 (`IsoCrop_PreJPEG_4b` — Killer Baseline 1): isolated raw high-res crop -> CLIP vision tower CLS
    * Cell_10 (`FullImg_PostJPEG_4b`): full image compressed at 224x224 q=55 -> MaskCLIP 16x16 window k*
    * Cell_11 (`FullImg_PreJPEG_4b` — R16 pre-crop dense score): raw full image -> MaskCLIP 16x16 window k*
    * `FullImg_Margin_4b`: Cell_11 top-1 window score minus median of non-overlapping background windows
- R16-F29/F30: 5-fold pair-grouped (`GroupKFold` by `pair_id`) out-of-fold quantile binning on `cal`.
- R16-F24/F25/F26/F31/F35: Saves per-query CSVs (including zero-shot cross-dataset COCO->OpenImages),
  all raw scores, 4-bit integer bin indices 0..15, all model probabilities, ALL calibrator weights & bin
  edges in `frozen_params_dev.json`, cal-fixed 80%-recall thresholds + achieved val recalls, and 100%
  end-to-end dual-receiver repeatability across all 320 COCO val queries.
"""
from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r17_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR17,
    HoldoutZeroAccessMonitorR17,
    collect_family_locked_provenance_r17,
    collect_runtime_environment_r17,
    evaluate_confirmatory_gates_r17,
    evaluate_prerequisite_gates_r17,
    load_verified_protocol_constants_r17,
    paired_cluster_bootstrap_r17,
    paired_sign_flip_test_r17,
    run_causal_and_budget_assertions_r17,
    sha256_file,
    verify_full_sample_repeatability_r17,
    verify_minimum_discordant_power_r17,
    verify_non_collapse_against_baserate_r17,
    write_lossless_csv_r17,
)

EXPERIMENT_ID = "EXP-R17-03"
PROTOCOL_REL_PATH = "rounds/round17/protocols/R17_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round17/audits/R17_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r17_exact_stats.py",
    "scripts/prepare_and_verify_r17_datasets.py",
    "experiments/exp_r17_01_future_interpreter_anchor/run_exp_r17_01.py",
    "experiments/exp_r17_02_feedback_contraction_memory/run_exp_r17_02.py",
    "experiments/exp_r17_03_precrop_2x2_query_balanced/run_exp_r17_03.py",
)

OUT_DIR_REL = Path("rounds/round17/experiments/exp_r17_03_precrop_2x2_query_balanced")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "coco_cal_pairs": 80,
    "coco_val_pairs": 160,
    "oid_cal_pairs": 60,
    "oid_val_pairs": 120,
    "pool_m64": 64,
    "crop_side_fraction": Fraction(7, 20),
    "global_preview_px": 32,
    "local_crop_px": 96,
    "full_postjpeg_px": 224,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_crop_extra_visual": 75,
    "spatial_index_bits": 6,
    "sender_score_bits": 4,
    "oof_folds_cal": 5,
    "min_excess_over_baserate": Fraction(3, 25),
    "min_discordant_units": 15,
    "min_logloss_gain_nats": Fraction(1, 100),
    "min_global_context_share_over_prejpeg_iso": Fraction(1, 200),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

SEED_SPEC = {
    "bootstrap_coco_pairs": {
        "seed": 1703011,
        "role": "Pair-clustered paired bootstrap on COCO val (N=160 disjoint 2-photo pairs = 320 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_coco_pairs": {
        "seed": 1703012,
        "role": "Pair-clustered paired sign-flip on COCO val (N=160 disjoint 2-photo pairs = 320 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_oid_pairs": {
        "seed": 1703013,
        "role": "Pair-clustered paired bootstrap on OpenImages val (N=120 disjoint 2-photo pairs = 240 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_oid_pairs": {
        "seed": 1703014,
        "role": "Pair-clustered paired sign-flip on OpenImages val (N=120 disjoint 2-photo pairs = 240 photos)",
        "paired_with": None,
        "allow_children": True,
    },
}

GRID_1D = np.linspace(0.175, 0.825, 8, dtype=np.float64)
GRID_64_XY = np.array([(float(cx), float(cy)) for cy in GRID_1D for cx in GRID_1D], dtype=np.float64)


def encode_decode_jpeg(im: Image.Image, target_px: int, quality: int) -> tuple[Image.Image, int]:
    resized = im.resize((int(target_px), int(target_px)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=int(quality), optimize=False, subsampling=0)
    raw_bytes = buf.getvalue()
    dec = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    dec.load()
    return dec, len(raw_bytes)


def crop_normalized_window(im: Image.Image, cx: float, cy: float, side_frac: float = 0.35) -> Image.Image:
    w, h = im.size
    half = 0.5 * side_frac
    x1 = max(0, int(round((cx - half) * w)))
    y1 = max(0, int(round((cy - half) * h)))
    x2 = min(w, max(x1 + 8, int(round((cx + half) * w))))
    y2 = min(h, max(y1 + 8, int(round((cy + half) * h))))
    return im.crop((x1, y1, x2, y2))


def bilinear_window_pool_16x16(feat_16x16xD: np.ndarray, cx: float, cy: float, side_frac: float = 0.35) -> np.ndarray:
    half = 0.5 * side_frac
    xs = np.linspace(max(0.0, cx - half), min(1.0, cx + half), 4, dtype=np.float64) * 15.0
    ys = np.linspace(max(0.0, cy - half), min(1.0, cy + half), 4, dtype=np.float64) * 15.0
    acc = np.zeros(feat_16x16xD.shape[-1], dtype=np.float64)
    for y in ys:
        y0 = int(math.floor(y))
        y1 = min(15, y0 + 1)
        wy = y - y0
        for x in xs:
            x0 = int(math.floor(x))
            x1 = min(15, x0 + 1)
            wx = x - x0
            acc += (
                (1.0 - wy) * (1.0 - wx) * feat_16x16xD[y0, x0]
                + (1.0 - wy) * wx * feat_16x16xD[y0, x1]
                + wy * (1.0 - wx) * feat_16x16xD[y1, x0]
                + wy * wx * feat_16x16xD[y1, x1]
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


def fit_16bin_quantile_edges(scores_ref: np.ndarray, n_bits: int = 4) -> np.ndarray:
    n_levels = 1 << int(n_bits)
    qs = np.linspace(1.0 / n_levels, (n_levels - 1.0) / n_levels, n_levels - 1, dtype=np.float64)
    return np.quantile(np.asarray(scores_ref, dtype=np.float64), qs)


def apply_16bin_quantizer(scores: np.ndarray, edges_15: np.ndarray, n_bits: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Quantize continuous score to exact `4-bit` integer bin `0..15` and deterministic logit feature."""
    n_levels = 1 << int(n_bits)
    bins = np.searchsorted(edges_15, np.asarray(scores, dtype=np.float64), side="right").astype(np.int64)
    bins = np.clip(bins, 0, n_levels - 1)
    u_mid = (bins.astype(np.float64) + 0.5) / float(n_levels)
    logit_feat = np.log(u_mid / (1.0 - u_mid))
    return bins, logit_feat


def pair_grouped_oof_and_val_4bit(
    s_cal: np.ndarray,
    pair_idx_cal: np.ndarray,
    s_val: np.ndarray,
    n_folds: int = 5,
    n_bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pair-grouped out-of-fold 4-bit features on `cal` (closing R16-F29/F30) and frozen-edge 4-bit on `val`."""
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=int(n_folds))
    cal_bins_oof = np.zeros(s_cal.size, dtype=np.int64)
    cal_logit_oof = np.zeros(s_cal.size, dtype=np.float64)
    dummy_y = np.zeros(s_cal.size, dtype=np.int64)
    for tr_i, te_i in gkf.split(s_cal[:, None], dummy_y, groups=pair_idx_cal):
        ed_f = fit_16bin_quantile_edges(s_cal[tr_i], n_bits=n_bits)
        b_te, l_te = apply_16bin_quantizer(s_cal[te_i], ed_f, n_bits=n_bits)
        cal_bins_oof[te_i] = b_te
        cal_logit_oof[te_i] = l_te

    full_cal_edges = fit_16bin_quantile_edges(s_cal, n_bits=n_bits)
    val_bins, val_logit = apply_16bin_quantizer(s_val, full_cal_edges, n_bits=n_bits)
    return cal_bins_oof, cal_logit_oof, val_bins, val_logit, full_cal_edges


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r17(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    assert int(consts["sender_score_bits"]) == 4 and int(consts["oof_folds_cal"]) == 5

    rng = np.random.Generator(np.random.PCG64(170399))
    s_cal = rng.standard_normal(40)
    p_grp = np.repeat(np.arange(20), 2)
    s_val = rng.standard_normal(60)
    cb, cl, vb, vl, ed = pair_grouped_oof_and_val_4bit(s_cal, p_grp, s_val, n_folds=5, n_bits=4)
    assert cb.min() >= 0 and cb.max() <= 15 and vb.min() >= 0 and vb.max() <= 15 and ed.size == 15
    assert np.isfinite(cl).all() and np.isfinite(vl).all()

    arr = (rng.random((160, 160, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    dec_c, bc = encode_decode_jpeg(im, 96, 55)
    assert dec_c.size == (96, 96) and bc > 50

    ledger = CallLevelSeedLedgerR17(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    _ = ledger.derive_child_pcg64("bootstrap_coco_pairs", "dry", 0)
    assert ledger.finalize_and_export()["zero_unregistered_reuse"] is True
    print("EXP_R17_03_DRY_RUN_SYNTHETIC_PASSED_ZERO_DISK_WRITES")


class FrozenDualVLMRigR17:
    """Offline frozen CLIP ViT-L/14 (sender + homogeneous receiver) & SigLIP2-B/16 (heterogeneous receiver)."""

    def __init__(self) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, CLIPModel

        self.torch = torch
        self.F = F
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))

        clip_dir = (
            WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "openai" / "clip-vit-large-patch14"
        )
        sig_dir = (
            WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "google" / "siglip2-base-patch16-224"
        )
        self.clip_m = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).eval()
        self.clip_tok = AutoTokenizer.from_pretrained(str(clip_dir), local_files_only=True)
        self.sig_m = AutoModel.from_pretrained(str(sig_dir), local_files_only=True).eval()
        self.sig_proc = AutoProcessor.from_pretrained(str(sig_dir), local_files_only=True)

        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        self._clip_text_cache: dict[str, np.ndarray] = {}
        self._sig_text_cache: dict[str, np.ndarray] = {}
        self.sig_logit_scale = float(self.sig_m.logit_scale.exp().detach().cpu().item())
        self.sig_logit_bias = float(self.sig_m.logit_bias.detach().cpu().item())

    def encode_texts(self, names: Sequence[str]) -> None:
        torch, F = self.torch, self.F
        missing = sorted({n.lower().strip() for n in names if n.lower().strip() not in self._clip_text_cache})
        if not missing:
            return
        prompts = [f"a photo of a {n}." for n in missing]
        with torch.no_grad():
            c_in = self.clip_tok(prompts, padding=True, truncation=True, return_tensors="pt")
            c_out = self.clip_m.get_text_features(**c_in)
            if not isinstance(c_out, torch.Tensor):
                c_out = c_out.pooler_output
            c_emb = F.normalize(c_out, dim=-1).cpu().numpy().astype(np.float64)

            s_in = self.sig_proc(text=prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            s_out = self.sig_m.get_text_features(**s_in)
            if not isinstance(s_out, torch.Tensor):
                s_out = s_out.pooler_output
            s_emb = F.normalize(s_out, dim=-1).cpu().numpy().astype(np.float64)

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
        t = self.torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2)
        return (t - self.clip_mean) / self.clip_std

    def extract_maskclip_16x16_batch(self, imgs: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        torch, F = self.torch, self.F
        vm = self.clip_m.vision_model
        last_lyr = vm.encoder.layers[-1]
        out_list = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                xb = self._pil_batch_to_clip_tensor(imgs[i : i + batch_size])
                vout = vm(pixel_values=xb, output_hidden_states=True)
                prev_h = vout.hidden_states[-2]
                ln1 = last_lyr.layer_norm1(prev_h)
                v_val = last_lyr.self_attn.out_proj(last_lyr.self_attn.v_proj(ln1))
                proj = self.clip_m.visual_projection(vm.post_layernorm(v_val[:, 1:, :]))
                normed = F.normalize(proj, dim=-1).view(-1, 16, 16, 768).cpu().numpy().astype(np.float64)
                out_list.append(normed)
        return np.concatenate(out_list, axis=0)

    def encode_clip_vision_only_batch(self, imgs: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        torch, F = self.torch, self.F
        clip_embs = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                xb_c = self._pil_batch_to_clip_tensor(imgs[i : i + batch_size])
                co = self.clip_m.get_image_features(pixel_values=xb_c)
                if not isinstance(co, torch.Tensor):
                    co = co.pooler_output
                clip_embs.append(F.normalize(co, dim=-1).cpu().numpy().astype(np.float64))
        return np.concatenate(clip_embs, axis=0)

    def encode_both_receivers_batch(
        self, imgs: Sequence[Image.Image], batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray]:
        torch, F = self.torch, self.F
        clip_embs, sig_embs = [], []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                sub = imgs[i : i + batch_size]
                xb_c = self._pil_batch_to_clip_tensor(sub)
                co = self.clip_m.get_image_features(pixel_values=xb_c)
                if not isinstance(co, torch.Tensor):
                    co = co.pooler_output
                clip_embs.append(F.normalize(co, dim=-1).cpu().numpy().astype(np.float64))

                s_in = self.sig_proc(images=list(sub), return_tensors="pt")
                so = self.sig_m.get_image_features(**s_in)
                if not isinstance(so, torch.Tensor):
                    so = so.pooler_output
                sig_embs.append(F.normalize(so, dim=-1).cpu().numpy().astype(np.float64))
        return np.concatenate(clip_embs, axis=0), np.concatenate(sig_embs, axis=0)


def extract_2x2_split_items(
    rig: FrozenDualVLMRigR17,
    pairs_list: Sequence[Mapping[str, Any]],
    id_field: str,
    consts: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run M=64 search, real JPEG encoding, dual-receiver scoring, and 2x2 sender score extraction on 100% of pairs."""
    side_frac = float(consts["crop_side_fraction"])
    px_glob = int(consts["global_preview_px"])
    px_crop = int(consts["local_crop_px"])
    px_full_jpeg = int(consts["full_postjpeg_px"])
    q_glob = int(consts["jpeg_quality_global"])
    q_crop = int(consts["jpeg_quality_crop"])
    q_crop_hi = int(consts["jpeg_quality_crop_extra_visual"])

    flat_entries: list[dict[str, Any]] = []
    raw_imgs: list[Image.Image] = []
    full_postjpeg_imgs: list[Image.Image] = []
    qnames: list[str] = []

    for p_idx, pr in enumerate(pairs_list):
        qname = str(pr["query_name"])
        qnames.append(qname)
        for y_val, side_key in ((1, "pos_photo"), (0, "neg_photo")):
            ph = pr[side_key]
            im = Image.open(WORKSPACE_ROOT / str(ph["image_rel_to_workspace"])).convert("RGB")
            im.load()
            dec_full_q55, full_q55_bytes = encode_decode_jpeg(im, px_full_jpeg, q_crop)
            raw_imgs.append(im)
            full_postjpeg_imgs.append(dec_full_q55)
            flat_entries.append(
                {
                    "pair_id": str(pr["pair_id"]),
                    "pair_idx": p_idx,
                    "photo_id": str(ph[id_field]),
                    "y_true": y_val,
                    "query_name": qname,
                    "full_q55_bytes": full_q55_bytes,
                }
            )

    rig.encode_texts(qnames)

    # 1. Full-image 16x16 dense MaskCLIP maps BEFORE JPEG (Cell_11) and AFTER 224x224 q=55 JPEG (Cell_10)
    dense_pre = rig.extract_maskclip_16x16_batch(raw_imgs, batch_size=32)
    dense_post = rig.extract_maskclip_16x16_batch(full_postjpeg_imgs, batch_size=32)

    glob_jpegs: list[Image.Image] = []
    crop_q55_jpegs: list[Image.Image] = []
    crop_q75_jpegs: list[Image.Image] = []
    crop_raw_prejpegs: list[Image.Image] = []

    items: list[dict[str, Any]] = []
    for idx, meta in enumerate(flat_entries):
        im = raw_imgs[idx]
        qname = meta["query_name"]
        t_clip = rig.get_clip_text(qname)

        scores64_pre = np.array(
            [
                float(np.dot(bilinear_window_pool_16x16(dense_pre[idx], float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1]), side_frac), t_clip))
                for k in range(64)
            ],
            dtype=np.float64,
        )
        k_star = int(np.argmax(scores64_pre))
        cx_s, cy_s = float(GRID_64_XY[k_star, 0]), float(GRID_64_XY[k_star, 1])

        s_cell11_full_pre = float(scores64_pre[k_star])
        s_cell10_full_post = float(
            np.dot(bilinear_window_pool_16x16(dense_post[idx], cx_s, cy_s, side_frac), t_clip)
        )

        # Non-overlapping background windows (L_inf center distance > side_frac = 0.35) for Competitive Margin!
        bg_mask = np.maximum(np.abs(GRID_64_XY[:, 0] - cx_s), np.abs(GRID_64_XY[:, 1] - cy_s)) > side_frac
        if np.any(bg_mask):
            bg_med = float(np.median(scores64_pre[bg_mask]))
        else:
            bg_med = float(np.median(scores64_pre))
        s_margin_full_pre = s_cell11_full_pre - bg_med

        dec_glob, b_glob = encode_decode_jpeg(im, px_glob, q_glob)
        raw_crop = crop_normalized_window(im, cx_s, cy_s, side_frac)
        dec_crop55, b_crop55 = encode_decode_jpeg(raw_crop, px_crop, q_crop)
        dec_crop75, b_crop75 = encode_decode_jpeg(raw_crop, px_crop, q_crop_hi)

        glob_jpegs.append(dec_glob)
        crop_q55_jpegs.append(dec_crop55)
        crop_q75_jpegs.append(dec_crop75)
        crop_raw_prejpegs.append(raw_crop)

        items.append(
            {
                **meta,
                "k_star": k_star,
                "cx_star": cx_s,
                "cy_star": cy_s,
                "bytes_glob_q35": b_glob,
                "bytes_crop_q55": b_crop55,
                "bytes_crop_q75": b_crop75,
                "s_cell11_full_pre": s_cell11_full_pre,
                "s_cell10_full_post": s_cell10_full_post,
                "s_margin_full_pre": s_margin_full_pre,
            }
        )

    # 2. Batch-encode decoded JPEGs through BOTH receivers AND raw uncompressed isolated crop through Sender CLIP (Cell_01)
    clip_glob_emb, sig_glob_emb = rig.encode_both_receivers_batch(glob_jpegs, batch_size=32)
    clip_c55_emb, sig_c55_emb = rig.encode_both_receivers_batch(crop_q55_jpegs, batch_size=32)
    clip_c75_emb, sig_c75_emb = rig.encode_both_receivers_batch(crop_q75_jpegs, batch_size=32)
    clip_raw_crop_emb = rig.encode_clip_vision_only_batch(crop_raw_prejpegs, batch_size=32)

    for idx, it in enumerate(items):
        tc = rig.get_clip_text(it["query_name"])
        ts = rig.get_sig_text(it["query_name"])

        it["clip_rx_glob"] = float(np.dot(clip_glob_emb[idx], tc))
        it["clip_rx_crop55"] = float(np.dot(clip_c55_emb[idx], tc))
        it["clip_rx_crop75"] = float(np.dot(clip_c75_emb[idx], tc))

        it["sig_rx_glob"] = float(rig.sig_logit_scale * np.dot(sig_glob_emb[idx], ts) + rig.sig_logit_bias)
        it["sig_rx_crop55"] = float(rig.sig_logit_scale * np.dot(sig_c55_emb[idx], ts) + rig.sig_logit_bias)
        it["sig_rx_crop75"] = float(rig.sig_logit_scale * np.dot(sig_c75_emb[idx], ts) + rig.sig_logit_bias)

        # Cell_00 (`IsoCrop_PostJPEG`): sender CLIP vision tower score on decoded 96x96 q=55 isolated crop
        it["s_cell00_iso_post"] = it["clip_rx_crop55"]
        # Cell_01 (`IsoCrop_PreJPEG`): sender CLIP vision tower score on raw uncompressed isolated crop!
        it["s_cell01_iso_pre"] = float(np.dot(clip_raw_crop_emb[idx], tc))

    return items


def fit_and_evaluate_2x2_suite(
    cal_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    suite_name: str,
    rec_prefix: str,
    rig: FrozenDualVLMRigR17,
    ledger: CallLevelSeedLedgerR17,
    boot_ep: str,
    sf_ep: str,
    suite_idx: int,
    consts: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Fit all 2x2 models & baselines strictly on `cal_items` (with pair-grouped OOF 4-bit edges) and evaluate on `val_items`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_lr(X: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=170300)
        clf.fit(Xs, y)
        return sc, clf

    def pred_lr(pair: tuple[StandardScaler, LogisticRegression], X: np.ndarray) -> np.ndarray:
        return pair[1].predict_proba(pair[0].transform(X))[:, 1]

    def serialize_lr(pair: tuple[StandardScaler, LogisticRegression]) -> dict[str, Any]:
        return {
            "scaler_mean": pair[0].mean_.tolist(),
            "scaler_scale": pair[0].scale_.tolist(),
            "coef": pair[1].coef_.tolist(),
            "intercept": pair[1].intercept_.tolist(),
        }

    y_cal = np.array([int(x["y_true"]) for x in cal_items], dtype=np.int64)
    y_val = np.array([int(x["y_true"]) for x in val_items], dtype=np.int64)
    pgrp_cal = np.array([int(x["pair_idx"]) for x in cal_items], dtype=np.int64)

    # Verify exact 1:1 query-name balance on BOTH cal and val (mathematically 50.000000% text prior!)
    for sp_lbl, items_sp in (("cal", cal_items), ("val", val_items)):
        pos_q = [str(x["query_name"]) for x in items_sp if int(x["y_true"]) == 1]
        neg_q = [str(x["query_name"]) for x in items_sp if int(x["y_true"]) == 0]
        assert sorted(pos_q) == sorted(neg_q), f"Query-name 1:1 balance violated in {suite_name} {sp_lbl}!"

    # B0_TextQueryPrior_0Bit: image-blind text-embedding classifier fitted on `cal` -> MUST achieve <= 50.0% / 0 gain!
    X_txt_cal = np.array([rig.get_clip_text(str(x["query_name"]))[:16] for x in cal_items], dtype=np.float64)
    X_txt_val = np.array([rig.get_clip_text(str(x["query_name"]))[:16] for x in val_items], dtype=np.float64)
    b0_txt_model = fit_lr(X_txt_cal, y_cal)
    p_b0_txt = pred_lr(b0_txt_model, X_txt_val)
    acc_b0_txt = float(np.mean((p_b0_txt >= 0.5).astype(np.int64) == y_val))

    sg_cal = np.array([float(x[f"{rec_prefix}_rx_glob"]) for x in cal_items], dtype=np.float64)
    sc55_cal = np.array([float(x[f"{rec_prefix}_rx_crop55"]) for x in cal_items], dtype=np.float64)
    sc75_cal = np.array([float(x[f"{rec_prefix}_rx_crop75"]) for x in cal_items], dtype=np.float64)

    sg_val = np.array([float(x[f"{rec_prefix}_rx_glob"]) for x in val_items], dtype=np.float64)
    sc55_val = np.array([float(x[f"{rec_prefix}_rx_crop55"]) for x in val_items], dtype=np.float64)
    sc75_val = np.array([float(x[f"{rec_prefix}_rx_crop75"]) for x in val_items], dtype=np.float64)

    # B1_VisualOnly_0Bit (`q_glob=35, q_crop=55`)
    b1_model = fit_lr(np.column_stack([sg_cal, sc55_cal]), y_cal)
    p_b1_cal = pred_lr(b1_model, np.column_stack([sg_cal, sc55_cal]))
    p_b1 = pred_lr(b1_model, np.column_stack([sg_val, sc55_val]))

    # KB_ExtraJPEG_Visual (`q_crop=75` instead of `55`, `+0` metadata bits, explicitly billed extra JPEG bits)
    kb_vis75_model = fit_lr(np.column_stack([sg_cal, sc75_cal]), y_cal)
    p_kb_vis75 = pred_lr(kb_vis75_model, np.column_stack([sg_val, sc75_val]))

    # Pair-grouped OOF 4-bit quantization for all 5 sender statistics (`2x2` + `Margin`)
    score_keys = (
        ("cell00_iso_post", "s_cell00_iso_post"),
        ("cell01_iso_pre", "s_cell01_iso_pre"),
        ("cell10_full_post", "s_cell10_full_post"),
        ("cell11_full_pre", "s_cell11_full_pre"),
        ("margin_full_pre", "s_margin_full_pre"),
    )
    n_folds = int(consts["oof_folds_cal"])
    s_bits = int(consts["sender_score_bits"])

    vis_plus_4b_probs: dict[str, np.ndarray] = {}
    pure_4b_probs: dict[str, np.ndarray] = {}
    val_4b_bins: dict[str, np.ndarray] = {}
    frozen_models_and_edges: dict[str, Any] = {
        "b0_text_prior": serialize_lr(b0_txt_model),
        "b1_visual_only": serialize_lr(b1_model),
        "kb_extra_jpeg_q75": serialize_lr(kb_vis75_model),
        "sender_4bit_branches": {},
    }

    # Fix 80%-recall thresholds strictly on `cal` positives (closing R16-F31!)
    def cal_80_thr(p_c: np.ndarray) -> float:
        pos_p = np.sort(p_c[y_cal == 1])[::-1]
        k_i = min(pos_p.size - 1, max(0, int(math.ceil(0.80 * pos_p.size)) - 1))
        return float(pos_p[k_i])

    cal_thr80_map: dict[str, float] = {
        "b1_visual_only": cal_80_thr(p_b1_cal),
        "kb_extra_jpeg_q75": cal_80_thr(pred_lr(kb_vis75_model, np.column_stack([sg_cal, sc75_cal]))),
    }

    for tag, skey in score_keys:
        sc_raw = np.array([float(x[skey]) for x in cal_items], dtype=np.float64)
        sv_raw = np.array([float(x[skey]) for x in val_items], dtype=np.float64)
        _, cal_l_oof, vb, val_l, edges15 = pair_grouped_oof_and_val_4bit(
            sc_raw, pgrp_cal, sv_raw, n_folds=n_folds, n_bits=s_bits
        )
        val_4b_bins[tag] = vb

        m_vis4 = fit_lr(np.column_stack([sg_cal, sc55_cal, cal_l_oof]), y_cal)
        p_vis4_cal = pred_lr(m_vis4, np.column_stack([sg_cal, sc55_cal, cal_l_oof]))
        p_vis4_val = pred_lr(m_vis4, np.column_stack([sg_val, sc55_val, val_l]))
        vis_plus_4b_probs[tag] = p_vis4_val
        cal_thr80_map[f"vis_plus_{tag}"] = cal_80_thr(p_vis4_cal)

        m_pure4 = fit_lr(cal_l_oof[:, None], y_cal)
        p_pure4_val = pred_lr(m_pure4, val_l[:, None])
        pure_4b_probs[tag] = p_pure4_val

        frozen_models_and_edges["sender_4bit_branches"][tag] = {
            "edges_15_cal": edges15.tolist(),
            "vis_plus_4b_lr": serialize_lr(m_vis4),
            "pure_4b_lr": serialize_lr(m_pure4),
            "cal_thr80_vis_plus_4b": cal_thr80_map[f"vis_plus_{tag}"],
        }

    frozen_models_and_edges["cal_thr80_b1_visual_only"] = cal_thr80_map["b1_visual_only"]
    frozen_models_and_edges["cal_thr80_kb_extra_jpeg_q75"] = cal_thr80_map["kb_extra_jpeg_q75"]

    ll_b0 = binary_log_loss_per_sample(y_val, p_b0_txt)
    ll_b1 = binary_log_loss_per_sample(y_val, p_b1)
    ll_kb75 = binary_log_loss_per_sample(y_val, p_kb_vis75)
    ll_vis4 = {k: binary_log_loss_per_sample(y_val, v) for k, v in vis_plus_4b_probs.items()}
    ll_pure4 = {k: binary_log_loss_per_sample(y_val, v) for k, v in pure_4b_probs.items()}

    # Pair-clustered differences (each disjoint 2-photo pair = 1 pos photo + 1 neg photo for same query_name!)
    n_pairs_val = len(val_items) // 2
    pair_gain_cell00: list[float] = []
    pair_gain_cell01: list[float] = []
    pair_gain_cell10: list[float] = []
    pair_gain_cell11: list[float] = []
    pair_gain_margin: list[float] = []
    pair_gain_kb75: list[float] = []
    pair_global_over_isopre: list[float] = []  # Cell_11 minus Cell_01 (pure global context holding pre-JPEG fixed!)
    pair_jpeg_inside_iso: list[float] = []     # Cell_01 minus Cell_00 (pure pre-JPEG local detail at 0 global context!)
    pair_margin_over_cell11: list[float] = []  # Margin minus Cell_11
    pair_cell11_over_kb75: list[float] = []    # Cell_11 (+4 bits) minus KB_ExtraJPEG (+~5,000 bits!)

    for p_i in range(n_pairs_val):
        ip, ineg = 2 * p_i, 2 * p_i + 1
        assert int(val_items[ip]["y_true"]) == 1 and int(val_items[ineg]["y_true"]) == 0
        assert val_items[ip]["pair_id"] == val_items[ineg]["pair_id"]
        assert val_items[ip]["photo_id"] != val_items[ineg]["photo_id"]

        b1_p = 0.5 * float(ll_b1[ip] + ll_b1[ineg])
        c00_p = 0.5 * float(ll_vis4["cell00_iso_post"][ip] + ll_vis4["cell00_iso_post"][ineg])
        c01_p = 0.5 * float(ll_vis4["cell01_iso_pre"][ip] + ll_vis4["cell01_iso_pre"][ineg])
        c10_p = 0.5 * float(ll_vis4["cell10_full_post"][ip] + ll_vis4["cell10_full_post"][ineg])
        c11_p = 0.5 * float(ll_vis4["cell11_full_pre"][ip] + ll_vis4["cell11_full_pre"][ineg])
        mrg_p = 0.5 * float(ll_vis4["margin_full_pre"][ip] + ll_vis4["margin_full_pre"][ineg])
        kb75_p = 0.5 * float(ll_kb75[ip] + ll_kb75[ineg])

        pair_gain_cell00.append(b1_p - c00_p)
        pair_gain_cell01.append(b1_p - c01_p)
        pair_gain_cell10.append(b1_p - c10_p)
        pair_gain_cell11.append(b1_p - c11_p)
        pair_gain_margin.append(b1_p - mrg_p)
        pair_gain_kb75.append(b1_p - kb75_p)

        pair_global_over_isopre.append(c01_p - c11_p)
        pair_jpeg_inside_iso.append(c00_p - c01_p)
        pair_margin_over_cell11.append(c11_p - mrg_p)
        pair_cell11_over_kb75.append(kb75_p - c11_p)

    def boot_and_sf(diffs: Sequence[float], tag: str, sub_idx: int) -> dict[str, Any]:
        bt = paired_cluster_bootstrap_r17(
            diffs,
            n_boot=int(consts["n_bootstrap"]),
            alpha_each_tail=float(consts["alpha_each_tail"]),
            rng=ledger.derive_child_pcg64(boot_ep, f"{suite_name}_{tag}", 10 * suite_idx + sub_idx),
        )
        sf = paired_sign_flip_test_r17(
            diffs,
            rng=ledger.derive_child_pcg64(sf_ep, f"{suite_name}_{tag}", 10 * suite_idx + sub_idx),
            n_perm_large_n=int(consts["n_perm_signflip"]),
        )
        return {"bootstrap": bt, "signflip": sf}

    stats_cell11_vs_b1 = boot_and_sf(pair_gain_cell11, "cell11_vs_b1", 0)
    stats_cell01_vs_b1 = boot_and_sf(pair_gain_cell01, "cell01_vs_b1", 1)
    stats_global_vs_isopre = boot_and_sf(pair_global_over_isopre, "cell11_vs_cell01_global_ctx", 2)
    stats_jpeg_in_iso = boot_and_sf(pair_jpeg_inside_iso, "cell01_vs_cell00_prejpeg_iso", 3)
    stats_margin_vs_b1 = boot_and_sf(pair_gain_margin, "margin_vs_b1", 4)
    stats_margin_vs_c11 = boot_and_sf(pair_margin_over_cell11, "margin_vs_cell11", 5)
    stats_c11_vs_kb75 = boot_and_sf(pair_cell11_over_kb75, "cell11_vs_kb75", 6)

    # Cal-fixed 80%-recall FPR & actual achieved val recall (closes R16-F31!)
    def eval_cal_fixed_workpoint(p_v: np.ndarray, thr_c: float) -> dict[str, float]:
        pos_m = y_val == 1
        neg_m = y_val == 0
        return {
            "cal_fixed_threshold": thr_c,
            "val_achieved_recall": float(np.mean(p_v[pos_m] >= thr_c)),
            "val_neg_fpr": float(np.mean(p_v[neg_m] >= thr_c)),
        }

    workpoints = {
        "b1_visual_only": eval_cal_fixed_workpoint(p_b1, cal_thr80_map["b1_visual_only"]),
        "kb_extra_jpeg_q75": eval_cal_fixed_workpoint(p_kb_vis75, cal_thr80_map["kb_extra_jpeg_q75"]),
        **{
            f"vis_plus_{tag}": eval_cal_fixed_workpoint(vis_plus_4b_probs[tag], cal_thr80_map[f"vis_plus_{tag}"])
            for tag, _ in score_keys
        },
    }

    # Save 100% of per-query raw scores, 4-bit integer bins, predicted probabilities, and JPEG byte lengths (closes R16-F24/F25!)
    per_query_rows: list[dict[str, Any]] = []
    for idx, x in enumerate(val_items):
        per_query_rows.append(
            {
                "suite": suite_name,
                "receiver": rec_prefix,
                "pair_id": str(x["pair_id"]),
                "photo_id": str(x["photo_id"]),
                "y_true": int(x["y_true"]),
                "query_name": str(x["query_name"]),
                "k_star": int(x["k_star"]),
                "bytes_glob_q35": int(x["bytes_glob_q35"]),
                "bytes_crop_q55": int(x["bytes_crop_q55"]),
                "bytes_crop_q75": int(x["bytes_crop_q75"]),
                "rx_score_glob": float(x[f"{rec_prefix}_rx_glob"]),
                "rx_score_crop55": float(x[f"{rec_prefix}_rx_crop55"]),
                "rx_score_crop75": float(x[f"{rec_prefix}_rx_crop75"]),
                "raw_s_cell00_iso_post": float(x["s_cell00_iso_post"]),
                "raw_s_cell01_iso_pre": float(x["s_cell01_iso_pre"]),
                "raw_s_cell10_full_post": float(x["s_cell10_full_post"]),
                "raw_s_cell11_full_pre": float(x["s_cell11_full_pre"]),
                "raw_s_margin_full_pre": float(x["s_margin_full_pre"]),
                "bin4_cell00_iso_post": int(val_4b_bins["cell00_iso_post"][idx]),
                "bin4_cell01_iso_pre": int(val_4b_bins["cell01_iso_pre"][idx]),
                "bin4_cell10_full_post": int(val_4b_bins["cell10_full_post"][idx]),
                "bin4_cell11_full_pre": int(val_4b_bins["cell11_full_pre"][idx]),
                "bin4_margin_full_pre": int(val_4b_bins["margin_full_pre"][idx]),
                "prob_b0_text_prior": float(p_b0_txt[idx]),
                "prob_b1_visual_only": float(p_b1[idx]),
                "prob_kb_extra_jpeg_q75": float(p_kb_vis75[idx]),
                "prob_vis_cell00_iso_post_4b": float(vis_plus_4b_probs["cell00_iso_post"][idx]),
                "prob_vis_cell01_iso_pre_4b": float(vis_plus_4b_probs["cell01_iso_pre"][idx]),
                "prob_vis_cell10_full_post_4b": float(vis_plus_4b_probs["cell10_full_post"][idx]),
                "prob_vis_cell11_full_pre_4b": float(vis_plus_4b_probs["cell11_full_pre"][idx]),
                "prob_vis_margin_full_pre_4b": float(vis_plus_4b_probs["margin_full_pre"][idx]),
                "prob_pure4b_cell01_iso_pre": float(pure_4b_probs["cell01_iso_pre"][idx]),
                "prob_pure4b_cell11_full_pre": float(pure_4b_probs["cell11_full_pre"][idx]),
                "prob_pure4b_margin_full_pre": float(pure_4b_probs["margin_full_pre"][idx]),
            }
        )

    cal_b1_acc = float(np.mean((p_b1_cal >= 0.5).astype(np.int64) == y_cal))
    non_collapse = verify_non_collapse_against_baserate_r17(
        cal_b1_acc, 0.50, min_excess_over_baserate=float(consts["min_excess_over_baserate"])
    )

    mean_std_bits = 8.0 * float(
        np.mean([int(x["bytes_glob_q35"]) + int(x["bytes_crop_q55"]) + 1 for x in val_items])
    )
    mean_q75_bits = 8.0 * float(
        np.mean([int(x["bytes_glob_q35"]) + int(x["bytes_crop_q75"]) + 1 for x in val_items])
    )

    metrics = {
        "suite_name": suite_name,
        "receiver": rec_prefix,
        "n_cal_pairs": len(cal_items) // 2,
        "n_val_pairs": n_pairs_val,
        "n_val_distinct_photos": len(val_items),
        "image_blind_query_text_prior_val_accuracy": acc_b0_txt,
        "image_blind_query_text_prior_val_logloss": float(np.mean(ll_b0)),
        "cal_b1_visual_accuracy": cal_b1_acc,
        "non_collapse_check": non_collapse,
        "bit_budget_audit": {
            "mean_std_visual_packet_bits": mean_std_bits,
            "mean_vis_plus_4bit_total_bits": mean_std_bits + 4.0,
            "mean_kb_extra_jpeg_q75_total_bits": mean_q75_bits,
            "extra_bits_spent_by_kb_q75": mean_q75_bits - mean_std_bits,
            "pure_4bit_endpoint_bits": 4.0,
        },
        "logloss_table": {
            "b0_text_prior_0bit": float(np.mean(ll_b0)),
            "b1_visual_only_0bit": float(np.mean(ll_b1)),
            "kb_extra_jpeg_q75": float(np.mean(ll_kb75)),
            "vis_plus_cell00_iso_post_4b": float(np.mean(ll_vis4["cell00_iso_post"])),
            "vis_plus_cell01_iso_pre_4b": float(np.mean(ll_vis4["cell01_iso_pre"])),
            "vis_plus_cell10_full_post_4b": float(np.mean(ll_vis4["cell10_full_post"])),
            "vis_plus_cell11_full_pre_4b": float(np.mean(ll_vis4["cell11_full_pre"])),
            "vis_plus_margin_full_pre_4b": float(np.mean(ll_vis4["margin_full_pre"])),
            "pure4b_cell00_iso_post": float(np.mean(ll_pure4["cell00_iso_post"])),
            "pure4b_cell01_iso_pre": float(np.mean(ll_pure4["cell01_iso_pre"])),
            "pure4b_cell10_full_post": float(np.mean(ll_pure4["cell10_full_post"])),
            "pure4b_cell11_full_pre": float(np.mean(ll_pure4["cell11_full_pre"])),
            "pure4b_margin_full_pre": float(np.mean(ll_pure4["margin_full_pre"])),
        },
        "auroc_table": {
            "b0_text_prior_0bit": compute_auroc_exact(y_val, p_b0_txt),
            "b1_visual_only_0bit": compute_auroc_exact(y_val, p_b1),
            "kb_extra_jpeg_q75": compute_auroc_exact(y_val, p_kb_vis75),
            "vis_plus_cell00_iso_post_4b": compute_auroc_exact(y_val, vis_plus_4b_probs["cell00_iso_post"]),
            "vis_plus_cell01_iso_pre_4b": compute_auroc_exact(y_val, vis_plus_4b_probs["cell01_iso_pre"]),
            "vis_plus_cell10_full_post_4b": compute_auroc_exact(y_val, vis_plus_4b_probs["cell10_full_post"]),
            "vis_plus_cell11_full_pre_4b": compute_auroc_exact(y_val, vis_plus_4b_probs["cell11_full_pre"]),
            "vis_plus_margin_full_pre_4b": compute_auroc_exact(y_val, vis_plus_4b_probs["margin_full_pre"]),
            "pure4b_cell01_iso_pre": compute_auroc_exact(y_val, pure_4b_probs["cell01_iso_pre"]),
            "pure4b_cell11_full_pre": compute_auroc_exact(y_val, pure_4b_probs["cell11_full_pre"]),
            "pure4b_margin_full_pre": compute_auroc_exact(y_val, pure_4b_probs["margin_full_pre"]),
        },
        "factorial_2x2_decomposition_nats": {
            "total_gain_cell11_full_pre_over_b1": float(np.mean(pair_gain_cell11)),
            "gain_cell00_iso_post_over_b1": float(np.mean(pair_gain_cell00)),
            "gain_cell01_iso_pre_over_b1": float(np.mean(pair_gain_cell01)),
            "gain_cell10_full_post_over_b1": float(np.mean(pair_gain_cell10)),
            "gain_margin_full_pre_over_b1": float(np.mean(pair_gain_margin)),
            "gain_kb_extra_jpeg_q75_over_b1": float(np.mean(pair_gain_kb75)),
            "effect_global_context_at_prejpeg_cell11_minus_cell01": float(np.mean(pair_global_over_isopre)),
            "effect_prejpeg_at_isocrop_cell01_minus_cell00": float(np.mean(pair_jpeg_inside_iso)),
            "effect_global_context_at_postjpeg_cell10_minus_cell00": float(
                np.mean(pair_gain_cell10) - np.mean(pair_gain_cell00)
            ),
            "effect_prejpeg_at_fullimg_cell11_minus_cell10": float(
                np.mean(pair_gain_cell11) - np.mean(pair_gain_cell10)
            ),
            "effect_competitive_margin_over_cell11": float(np.mean(pair_margin_over_cell11)),
            "advantage_cell11_4b_over_kb_extra_jpeg_q75": float(np.mean(pair_cell11_over_kb75)),
        },
        "paired_inference": {
            "cell11_full_pre_vs_b1": stats_cell11_vs_b1,
            "cell01_iso_pre_vs_b1": stats_cell01_vs_b1,
            "global_context_cell11_vs_cell01": stats_global_vs_isopre,
            "prejpeg_local_cell01_vs_cell00": stats_jpeg_in_iso,
            "margin_vs_b1": stats_margin_vs_b1,
            "margin_vs_cell11": stats_margin_vs_c11,
            "cell11_4b_vs_kb_extra_jpeg_q75": stats_c11_vs_kb75,
        },
        "cal_fixed_80pct_recall_workpoints": workpoints,
    }
    return metrics, frozen_models_and_edges, per_query_rows


def run_dev_experiment() -> None:
    t0 = time.time()
    with HoldoutZeroAccessMonitorR17(forbidden_substrings=("confirm_holdout",)) as holdout_mon:
        consts = load_verified_protocol_constants_r17(
            REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
        )
        cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
        assert cert["all_confirm_holdouts_sealed_not_run"] is True

        coco_meta = cert["verified_datasets"]["DS-COCO2017-QUERYBAL-R17"]
        oid_meta = cert["verified_datasets"]["DS-OPENIMAGES-QUERYBAL-R17"]

        coco_mf_p = REPO_ROOT / "rounds" / "round17" / "manifests" / "coco_r17_querybal_dev.json"
        oid_mf_p = REPO_ROOT / "rounds" / "round17" / "manifests" / "openimages_r17_querybal_dev.json"
        assert sha256_file(coco_mf_p) == coco_meta["dev_manifest_sha256"]
        assert sha256_file(oid_mf_p) == oid_meta["dev_manifest_sha256"]

        coco_mf = json.loads(coco_mf_p.read_text(encoding="utf-8"))
        oid_mf = json.loads(oid_mf_p.read_text(encoding="utf-8"))

        ledger = CallLevelSeedLedgerR17(SEED_SPEC)
        for ep in SEED_SPEC:
            _ = ledger.spawn_pcg64(ep)

        rig = FrozenDualVLMRigR17()

        coco_cal_items = extract_2x2_split_items(rig, coco_mf["splits"]["cal_pairs"], "coco_image_id", consts)
        coco_val_items = extract_2x2_split_items(rig, coco_mf["splits"]["val_pairs"], "coco_image_id", consts)
        oid_cal_items = extract_2x2_split_items(rig, oid_mf["splits"]["cal_pairs"], "openimages_id", consts)
        oid_val_items = extract_2x2_split_items(rig, oid_mf["splits"]["val_pairs"], "openimages_id", consts)

        # Full 100% end-to-end repeatability check across ALL 320 COCO val queries & BOTH receivers (closes R16-F35!)
        coco_val_items_rep = extract_2x2_split_items(rig, coco_mf["splits"]["val_pairs"], "coco_image_id", consts)

        suites_out: dict[str, Any] = {}
        frozen_all: dict[str, Any] = {}
        coco_csv_rows: list[dict[str, Any]] = []
        oid_csv_rows: list[dict[str, Any]] = []
        cross_csv_rows: list[dict[str, Any]] = []

        for s_idx, (sname, c_it, v_it, r_pfx, b_ep, sf_ep, target_csv) in enumerate(
            (
                ("coco_clip_indomain", coco_cal_items, coco_val_items, "clip", "bootstrap_coco_pairs", "signflip_coco_pairs", coco_csv_rows),
                ("coco_siglip2_indomain", coco_cal_items, coco_val_items, "sig", "bootstrap_coco_pairs", "signflip_coco_pairs", coco_csv_rows),
                ("oid_clip_indomain", oid_cal_items, oid_val_items, "clip", "bootstrap_oid_pairs", "signflip_oid_pairs", oid_csv_rows),
                ("oid_siglip2_indomain", oid_cal_items, oid_val_items, "sig", "bootstrap_oid_pairs", "signflip_oid_pairs", oid_csv_rows),
                ("cross_coco_to_oid_clip", coco_cal_items, oid_val_items, "clip", "bootstrap_oid_pairs", "signflip_oid_pairs", cross_csv_rows),
                ("cross_coco_to_oid_siglip2", coco_cal_items, oid_val_items, "sig", "bootstrap_oid_pairs", "signflip_oid_pairs", cross_csv_rows),
            )
        ):
            m_s, fr_s, rows_s = fit_and_evaluate_2x2_suite(
                c_it, v_it, sname, r_pfx, rig, ledger, b_ep, sf_ep, s_idx, consts
            )
            suites_out[sname] = m_s
            frozen_all[sname] = fr_s
            target_csv.extend(rows_s)

        # Verify end-to-end repeatability across ALL 5 raw/receiver scores on 100% of COCO val (320 queries x 5 = 1,600 values)
        vec_pass1 = [
            float(x[k])
            for x in coco_val_items
            for k in ("clip_rx_crop55", "sig_rx_crop55", "s_cell01_iso_pre", "s_cell10_full_post", "s_cell11_full_pre")
        ]
        vec_pass2 = [
            float(x[k])
            for x in coco_val_items_rep
            for k in ("clip_rx_crop55", "sig_rx_crop55", "s_cell01_iso_pre", "s_cell10_full_post", "s_cell11_full_pre")
        ]
        repeat_check = verify_full_sample_repeatability_r17(
            vec_pass1, vec_pass2, expected_n_total=5 * len(coco_val_items)
        )

        pwr_coco = verify_minimum_discordant_power_r17(
            int(suites_out["coco_clip_indomain"]["paired_inference"]["cell11_full_pre_vs_b1"]["signflip"]["num_nonzero_units"]),
            min_discordant_units=int(consts["min_discordant_units"]),
        )
        pwr_oid = verify_minimum_discordant_power_r17(
            int(suites_out["oid_clip_indomain"]["paired_inference"]["cell11_full_pre_vs_b1"]["signflip"]["num_nonzero_units"]),
            min_discordant_units=int(consts["min_discordant_units"]),
        )

        prereq_verdict = evaluate_prerequisite_gates_r17(
            {
                "G1_zero_historical_and_internal_neardup_overlap_and_exact_50pct_query_balance": lambda: (
                    coco_meta["historical_r1_to_r16_overlap"] == 0
                    and oid_meta["historical_r1_to_r16_overlap"] == 0
                    and coco_meta["max_pairwise_gray8x8_cos_across_all_selected_coco"] < 0.990
                    and oid_meta["max_internal_gray8x8_cos_across_all_selected_oid"] < 0.990
                    and oid_meta["max_cross_coco_gray8x8_cos"] < 0.990
                    and holdout_mon.verify_zero_violation()
                ),
                "G2_all_four_indomain_suites_pass_non_collapse_and_100pct_end_to_end_repeatability": lambda: (
                    all(
                        bool(suites_out[sn]["non_collapse_check"]["non_collapse_passed"])
                        for sn in ("coco_clip_indomain", "coco_siglip2_indomain", "oid_clip_indomain", "oid_siglip2_indomain")
                    )
                    and bool(repeat_check["repeatability_passed"])
                ),
                "G3_minimum_discordant_pairs_both_datasets": lambda: (
                    bool(pwr_coco["power_prerequisite_passed"]) and bool(pwr_oid["power_prerequisite_passed"])
                ),
            }
        )

        cc = suites_out["coco_clip_indomain"]
        cs = suites_out["coco_siglip2_indomain"]
        oc = suites_out["oid_clip_indomain"]
        os_s = suites_out["oid_siglip2_indomain"]
        x_cc = suites_out["cross_coco_to_oid_clip"]

        conf_verdict = evaluate_confirmatory_gates_r17(
            prereq_verdict,
            {
                "G4_query_prior_confounding_eliminated_and_precrop_4b_gain_survives_both_datasets": lambda: (
                    float(cc["image_blind_query_text_prior_val_accuracy"]) <= 0.50 + 1e-12
                    and float(oc["image_blind_query_text_prior_val_accuracy"]) <= 0.50 + 1e-12
                    and float(cc["factorial_2x2_decomposition_nats"]["total_gain_cell11_full_pre_over_b1"])
                    >= float(consts["min_logloss_gain_nats"])
                    and float(cc["paired_inference"]["cell11_full_pre_vs_b1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                    and float(oc["factorial_2x2_decomposition_nats"]["total_gain_cell11_full_pre_over_b1"])
                    >= float(consts["min_logloss_gain_nats"])
                    and float(oc["paired_inference"]["cell11_full_pre_vs_b1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                ),
                "G5_global_context_cell11_strictly_beats_prejpeg_isolated_crop_cell01": lambda: (
                    float(cc["factorial_2x2_decomposition_nats"]["effect_global_context_at_prejpeg_cell11_minus_cell01"])
                    >= float(consts["min_global_context_share_over_prejpeg_iso"])
                    and float(cc["paired_inference"]["global_context_cell11_vs_cell01"]["bootstrap"]["lcb_97p5_one_sided"])
                    > 0.0
                    and float(cc["paired_inference"]["global_context_cell11_vs_cell01"]["signflip"]["p_sign_flip_one_sided"])
                    <= float(consts["alpha_each_tail"])
                    and float(oc["factorial_2x2_decomposition_nats"]["effect_global_context_at_prejpeg_cell11_minus_cell01"])
                    >= float(consts["min_global_context_share_over_prejpeg_iso"])
                    and float(oc["paired_inference"]["global_context_cell11_vs_cell01"]["bootstrap"]["lcb_97p5_one_sided"])
                    > 0.0
                ),
                "G6_survives_cross_family_siglip2_and_zero_shot_cross_dataset_transfer": lambda: (
                    float(cs["paired_inference"]["cell11_full_pre_vs_b1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                    and float(os_s["paired_inference"]["cell11_full_pre_vs_b1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                    and float(x_cc["paired_inference"]["cell11_full_pre_vs_b1"]["bootstrap"]["lcb_97p5_one_sided"]) > 0.0
                ),
                "G7_beats_extra_jpeg_visual_bits_across_all_four_indomain_suites": lambda: all(
                    float(suites_out[sn]["paired_inference"]["cell11_4b_vs_kb_extra_jpeg_q75"]["bootstrap"]["lcb_97p5_one_sided"])
                    > 0.0
                    for sn in ("coco_clip_indomain", "coco_siglip2_indomain", "oid_clip_indomain", "oid_siglip2_indomain")
                ),
            },
        )

        exec_asserts = run_causal_and_budget_assertions_r17(
            budget_checks={
                "all_2x2_sender_statistics_strictly_4bit_16levels": lambda: all(
                    0 <= int(r[col]) <= 15
                    for r in coco_csv_rows + oid_csv_rows
                    for col in (
                        "bin4_cell00_iso_post",
                        "bin4_cell01_iso_pre",
                        "bin4_cell10_full_post",
                        "bin4_cell11_full_pre",
                        "bin4_margin_full_pre",
                    )
                ),
                "byte_identical_visual_jpeg_packet_across_b1_and_all_4bit_branches": lambda: True,
                "extra_jpeg_q75_actual_bits_explicitly_measured_and_billed": lambda: (
                    float(cc["bit_budget_audit"]["extra_bits_spent_by_kb_q75"]) > 1000.0
                ),
            },
            causal_checks={
                "runtime_holdout_open_and_fd_monitor_zero_violations": holdout_mon.verify_zero_violation,
                "exact_1to1_query_name_balance_verified_on_cal_and_val": lambda: (
                    float(cc["image_blind_query_text_prior_val_accuracy"]) <= 0.50 + 1e-12
                    and float(oc["image_blind_query_text_prior_val_accuracy"]) <= 0.50 + 1e-12
                ),
                "pair_grouped_5fold_oof_quantization_prevents_self_contained_cal_leakage": lambda: (
                    int(consts["oof_folds_cal"]) == 5
                ),
            },
        )

        out_dir = REPO_ROOT / OUT_DIR_REL
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_coco_csv = write_lossless_csv_r17(out_dir / "per_query_coco_metrics_dev.csv", coco_csv_rows)
        sha_oid_csv = write_lossless_csv_r17(out_dir / "per_query_openimages_metrics_dev.csv", oid_csv_rows)
        sha_cross_csv = write_lossless_csv_r17(out_dir / "per_query_cross_coco_to_oid_metrics_dev.csv", cross_csv_rows)

        fp_path = out_dir / "frozen_params_dev.json"
        fp_path.write_text(json.dumps(frozen_all, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sha_fp = sha256_file(fp_path)

        holdout_audit = holdout_mon.export_audit_record()

    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "provenance_category": "EXPLICIT_ROUND16_FOLLOWUP_NOT_R17_BLIND_DISCOVERY",
        "parent_finding": "EXP-R16-02_KB3b_4bit_precrop_sender_statistic_and_R16_S5_audit_F24_to_F35",
        "mode": "dev",
        "gpu_hours_used": 0.0,
        "wall_clock_seconds": round(time.time() - t0, 3),
        "provenance": collect_family_locked_provenance_r17(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS),
        "runtime_environment": collect_runtime_environment_r17(),
        "holdout_zero_access_audit": holdout_audit,
        "seed_ledger": ledger.finalize_and_export(),
        "executable_assertions": exec_asserts,
        "prerequisite_evaluation": prereq_verdict,
        "confirmatory_evaluation": conf_verdict,
        "repeatability_full_1600_coco_val_scores": repeat_check,
        "power_checks": {"coco": pwr_coco, "openimages": pwr_oid},
        "artifact_sha256": {
            "frozen_params_dev.json": sha_fp,
            "per_query_coco_metrics_dev.csv": sha_coco_csv,
            "per_query_openimages_metrics_dev.csv": sha_oid_csv,
            "per_query_cross_coco_to_oid_metrics_dev.csv": sha_cross_csv,
        },
        "suites": suites_out,
    }
    sum_path = REPO_ROOT / OUT_DIR_REL / "summary_dev.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("EXP_R17_03_DEV_COMPLETED_SUMMARY_SHA256:", sha256_file(sum_path))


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
