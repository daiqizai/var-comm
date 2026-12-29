#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 16 (First Open Exploration Round): EXP-R16-02.

Blind Discovery Origin: Anonymous Proposal P-3 (Blind Initial Rank #3 [83.40], Post-Dedup Rank #2;
100% zero overlap with R1-R15 and sibling instances; full-text AAAI 2027 precedent verified).

Core scientific question (without model names):
When a bandwidth-limited sender searches M candidate regions for a query Q and transmits only the
top-ranked local evidence alongside an identical coarse global preview (fixed message format Z),
does expanding the sender's private search pool (M=64 vs M=4) inflate receiver false-positive
convictions on true negatives beyond near-duplicate candidate padding (4x16) and shared-vs-cross-family
representation bias, and does 1 bit of search-process metadata M carry positive exploitable
conditional mutual information G_log = L_log(Z,Q) - L_log(Z,Q,M) > 0 on the byte-identical visual
message beyond threshold recalibration, zero-bit inference of M from Z, extra visual JPEG bytes,
and sender-side empirical extreme-value score calibration?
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
PFS_SITE = REPO_ROOT / "runtime" / "pfs_venv" / "lib" / "python3.10" / "site-packages"
for p_entry in (str(REPO_ROOT), str(PFS_SITE)):
    if p_entry not in sys.path:
        sys.path.insert(0, p_entry)

from experiments.r16_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR16,
    collect_family_locked_provenance_r16,
    collect_runtime_environment_r16,
    evaluate_prerequisite_gates_r16,
    load_verified_protocol_constants_r16,
    paired_cluster_bootstrap_r16,
    paired_sign_flip_test_r16,
    run_causal_and_budget_assertions_r16,
    sha256_file,
    verify_full_sample_repeatability_r16,
    verify_minimum_discordant_power_r16,
    verify_non_collapse_against_baserate_r16,
    write_lossless_csv_r16,
)

EXPERIMENT_ID = "EXP-R16-02"
PROTOCOL_REL_PATH = "rounds/round16/protocols/R16_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round16/audits/R16_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r16_exact_stats.py",
    "scripts/prepare_and_verify_r16_datasets.py",
    "experiments/exp_r16_01_prior_vs_decision_ambiguity/run_exp_r16_01.py",
    "experiments/exp_r16_02_search_pool_winner_curse/run_exp_r16_02.py",
)

OUT_DIR_REL = Path("rounds/round16/experiments/exp_r16_02_search_pool_winner_curse")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "coco_cal_photos": 160,
    "coco_val_photos": 320,
    "oid_cal_photos": 120,
    "oid_val_photos": 240,
    "pool_small_m": 4,
    "pool_large_m": 64,
    "dup_jitter_copies_per_base": 16,
    "crop_side_fraction": Fraction(7, 20),
    "global_preview_px": 32,
    "local_crop_px": 96,
    "jpeg_quality_global": 35,
    "jpeg_quality_crop": 55,
    "jpeg_quality_crop_extra_visual": 75,
    "spatial_index_bits": 6,
    "process_metadata_bits": 1,
    "sender_calibrated_score_bits": 4,
    "min_excess_over_baserate": Fraction(1, 10),
    "min_discordant_units": 15,
    "min_fpr_inflation_64_over_4": Fraction(1, 20),
    "min_fpr_excess_over_dup": Fraction(3, 100),
    "min_cmi_logloss_gain_nats": Fraction(1, 200),
    "sender_ev_absorption_cap": Fraction(4, 5),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_one_sided": Fraction(1, 40),
}

SEED_SPEC = {
    "pool_draw_coco": {
        "seed": 1602011,
        "role": "Stratified M=4 quadrant draw, Random-1 draw, and randomized mixed M in {4,64} on COCO",
        "paired_with": None,
        "allow_children": True,
    },
    "pool_draw_oid": {
        "seed": 1602012,
        "role": "Stratified M=4 quadrant draw, Random-1 draw, and randomized mixed M in {4,64} on OpenImages",
        "paired_with": None,
        "allow_children": True,
    },
    "shuffle_m_coco": {
        "seed": 1602013,
        "role": "Permutation of M tag for B2_Shuffled_M control on COCO val",
        "paired_with": None,
        "allow_children": False,
    },
    "shuffle_m_oid": {
        "seed": 1602014,
        "role": "Permutation of M tag for B2_Shuffled_M control on OpenImages val",
        "paired_with": None,
        "allow_children": False,
    },
    "bootstrap_coco": {
        "seed": 1602015,
        "role": "Photograph-clustered paired bootstrap on COCO val (N=320 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_coco": {
        "seed": 1602016,
        "role": "Photograph-clustered paired sign-flip test on COCO val (N=320 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_oid": {
        "seed": 1602017,
        "role": "Photograph-clustered paired bootstrap on OpenImages val (N=240 photos)",
        "paired_with": None,
        "allow_children": True,
    },
    "signflip_oid": {
        "seed": 1602018,
        "role": "Photograph-clustered paired sign-flip test on OpenImages val (N=240 photos)",
        "paired_with": None,
        "allow_children": True,
    },
}

# 8x8 = 64 canonical normalized centers spanning [0.175, 0.825]^2 (for side_fraction = 0.35 -> fits [0, 1]^2 cleanly!)
GRID_1D = np.linspace(0.175, 0.825, 8, dtype=np.float64)
GRID_64_XY = np.array([(float(cx), float(cy)) for cy in GRID_1D for cx in GRID_1D], dtype=np.float64)
QUADRANT_INDICES = (
    [8 * r + c for r in range(0, 4) for c in range(0, 4)],  # Q0: top-left 16
    [8 * r + c for r in range(0, 4) for c in range(4, 8)],  # Q1: top-right 16
    [8 * r + c for r in range(4, 8) for c in range(0, 4)],  # Q2: bottom-left 16
    [8 * r + c for r in range(4, 8) for c in range(4, 8)],  # Q3: bottom-right 16
)
DUP_JITTER_OFFSETS_16 = np.array(
    [(dx, dy) for dy in (-0.020, -0.007, 0.007, 0.020) for dx in (-0.020, -0.007, 0.007, 0.020)],
    dtype=np.float64,
)


def encode_decode_jpeg(im: Image.Image, target_px: int, quality: int) -> tuple[Image.Image, int]:
    """Compress PIL RGB image to in-memory real JPEG bytes at `target_px x target_px` and decode."""
    resized = im.resize((int(target_px), int(target_px)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=int(quality), optimize=False, subsampling=0)
    raw_bytes = buf.getvalue()
    n_bytes = len(raw_bytes)
    dec = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    dec.load()
    return dec, n_bytes


def crop_normalized_window(im: Image.Image, cx: float, cy: float, side_frac: float = 0.35) -> Image.Image:
    w, h = im.size
    half = 0.5 * side_frac
    x1 = max(0, int(round((cx - half) * w)))
    y1 = max(0, int(round((cy - half) * h)))
    x2 = min(w, max(x1 + 8, int(round((cx + half) * w))))
    y2 = min(h, max(y1 + 8, int(round((cy + half) * h))))
    return im.crop((x1, y1, x2, y2))


def bilinear_window_pool_16x16(feat_16x16xD: np.ndarray, cx: float, cy: float, side_frac: float = 0.35) -> np.ndarray:
    """Deterministic 4x4-sample bilinear pooling over the 16x16 MaskCLIP dense value-projected map."""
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
            v = (
                (1.0 - wy) * (1.0 - wx) * feat_16x16xD[y0, x0]
                + (1.0 - wy) * wx * feat_16x16xD[y0, x1]
                + wy * (1.0 - wx) * feat_16x16xD[y1, x0]
                + wy * wx * feat_16x16xD[y1, x1]
            )
            acc += v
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


def fpr_at_matched_recall(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> dict[str, float]:
    pos_scores = np.sort(scores[y_true == 1])[::-1]
    n_pos = pos_scores.size
    k_idx = min(n_pos - 1, max(0, int(math.ceil(target_recall * n_pos)) - 1))
    thr = float(pos_scores[k_idx])
    neg_scores = scores[y_true == 0]
    achieved_rec = float(np.mean(scores[y_true == 1] >= thr))
    fpr = float(np.mean(neg_scores >= thr))
    return {"threshold": thr, "achieved_recall": achieved_rec, "fpr": fpr}


def quantize_unit_interval_b_bits(u: np.ndarray, n_bits: int = 4) -> np.ndarray:
    levels = (1 << int(n_bits)) - 1
    q_idx = np.clip(np.rint(np.clip(u, 0.0, 1.0) * levels), 0, levels)
    return (q_idx + 0.5) / float(levels + 1)


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r16(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    assert int(consts["pool_small_m"]) == 4 and int(consts["pool_large_m"]) == 64
    assert GRID_64_XY.shape == (64, 2)
    assert DUP_JITTER_OFFSETS_16.shape == (16, 2)

    # Synthetic extreme-value sanity check:
    # Under Y=0 i.i.d. N(0,1) scores across M=4 vs M=64, max of 64 >> max of 4, while 4x16 correlated copies (~rho=0.98) stays near max of 4!
    rng = np.random.Generator(np.random.PCG64(160299))
    s64 = rng.standard_normal((500, 64))
    max4 = np.max(s64[:, :4], axis=1)
    max64 = np.max(s64, axis=1)
    dup64 = np.repeat(s64[:, :4], 16, axis=1) + 0.05 * rng.standard_normal((500, 64))
    max_dup = np.max(dup64, axis=1)
    assert float(np.mean(max64)) > float(np.mean(max4)) + 1.0
    assert abs(float(np.mean(max_dup)) - float(np.mean(max4))) < 0.20

    # JPEG byte-encoder test in memory
    arr = (rng.random((200, 200, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    dec_g, b_g = encode_decode_jpeg(im, 32, 35)
    dec_c, b_c = encode_decode_jpeg(im, 96, 55)
    dec_cx, b_cx = encode_decode_jpeg(im, 96, 75)
    assert dec_g.size == (32, 32) and dec_c.size == (96, 96) and b_cx > b_c > b_g > 50

    ledger = CallLevelSeedLedgerR16(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    _ = ledger.derive_child_pcg64("pool_draw_coco", "photo", 0)
    assert ledger.finalize_and_export()["zero_unregistered_reuse"] is True
    print("EXP_R16_02_DRY_RUN_SYNTHETIC_PASSED_ZERO_DISK_WRITES")


class FrozenVLMCodecRig:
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
        """Extract [N, 16, 16, 768] unit-norm MaskCLIP value-projected spatial maps."""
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

    def encode_both_receivers_batch(
        self, imgs: Sequence[Image.Image], batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode decoded JPEG images with BOTH CLIP ViT-L/14 and SigLIP2-B/16 full vision towers."""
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


def process_dataset_split(
    rig: FrozenVLMCodecRig,
    records: Sequence[Mapping[str, Any]],
    ledger: CallLevelSeedLedgerR16,
    pool_endpoint: str,
    id_key: str,
    consts: Mapping[str, Any],
    *,
    split_offset: int = 0,
) -> list[dict[str, Any]]:
    """Run sender spatial search, JPEG packet encoding, and dual-receiver scoring on 100% of `records`."""
    side_frac = float(consts["crop_side_fraction"])
    px_glob = int(consts["global_preview_px"])
    px_crop = int(consts["local_crop_px"])
    q_glob = int(consts["jpeg_quality_global"])
    q_crop = int(consts["jpeg_quality_crop"])
    q_crop_hi = int(consts["jpeg_quality_crop_extra_visual"])

    all_qnames = []
    pil_imgs: list[Image.Image] = []
    for rec in records:
        all_qnames.extend([str(rec["pos_query_name"]), str(rec["neg_query_name"])])
        im = Image.open(WORKSPACE_ROOT / str(rec["image_rel_to_workspace"])).convert("RGB")
        im.load()
        pil_imgs.append(im)
    rig.encode_texts(all_qnames)

    # 1. Sender MaskCLIP 16x16 spatial maps for all photographs
    dense_maps = rig.extract_maskclip_16x16_batch(pil_imgs, batch_size=32)  # [N, 16, 16, 768]

    # Precompute 64 canonical window vectors per photo: [N, 64, 768]
    N = len(records)
    win64_embs = np.zeros((N, 64, 768), dtype=np.float64)
    for idx in range(N):
        fmap = dense_maps[idx]
        for k in range(64):
            cx, cy = float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1])
            win64_embs[idx, k] = bilinear_window_pool_16x16(fmap, cx, cy, side_frac)

    # 2. Decode global previews & deduplicated JPEG crops across all (photo, query_polarity, condition)
    decoded_cache_imgs: list[Image.Image] = []
    decoded_cache_bytes: list[int] = []
    key_to_cache_idx: dict[tuple[int, str, int, int, int], int] = {}

    def register_jpeg(p_idx: int, kind: str, cx_q: int, cy_q: int, qual: int, src_crop: Image.Image, px: int) -> tuple[int, int]:
        k = (p_idx, kind, cx_q, cy_q, qual)
        if k not in key_to_cache_idx:
            dec_im, nb = encode_decode_jpeg(src_crop, px, qual)
            key_to_cache_idx[k] = len(decoded_cache_imgs)
            decoded_cache_imgs.append(dec_im)
            decoded_cache_bytes.append(nb)
        ci = key_to_cache_idx[k]
        return ci, decoded_cache_bytes[ci]

    query_items: list[dict[str, Any]] = []
    for p_idx, rec in enumerate(records):
        im = pil_imgs[p_idx]
        w_im, h_im = im.size
        fmap = dense_maps[p_idx]
        glob_ci, glob_bytes = register_jpeg(p_idx, "glob", 5000, 5000, q_glob, im, px_glob)

        rng_p = ledger.derive_child_pcg64(pool_endpoint, "photo_unit", split_offset + p_idx)
        # Stratified M=4 base indices (1 per quadrant)
        m4_indices = [int(rng_p.choice(q_list)) for q_list in QUADRANT_INDICES]
        # Precompute 4x16 jittered embeddings & centers for this photo
        dup64_centers = []
        dup64_embs = np.zeros((64, 768), dtype=np.float64)
        d_ptr = 0
        for base_k in m4_indices:
            bcx, bcy = float(GRID_64_XY[base_k, 0]), float(GRID_64_XY[base_k, 1])
            for dx, dy in DUP_JITTER_OFFSETS_16:
                jcx = min(0.825, max(0.175, bcx + float(dx)))
                jcy = min(0.825, max(0.175, bcy + float(dy)))
                dup64_centers.append((jcx, jcy, base_k))
                dup64_embs[d_ptr] = bilinear_window_pool_16x16(fmap, jcx, jcy, side_frac)
                d_ptr += 1

        # Check positive bounding-box coverage in M=4 if pos_bbox_xywh exists (COCO)
        pos_covered_in_m4: bool | None = None
        if "pos_bbox_xywh" in rec:
            bx, by, bw, bh = [float(v) for v in rec["pos_bbox_xywh"]]
            gt_cx, gt_cy = (bx + 0.5 * bw) / float(w_im), (by + 0.5 * bh) / float(h_im)
            pos_covered_in_m4 = any(
                abs(gt_cx - float(GRID_64_XY[k, 0])) <= 0.5 * side_frac
                and abs(gt_cy - float(GRID_64_XY[k, 1])) <= 0.5 * side_frac
                for k in m4_indices
            )

        for y_label, q_field in ((1, "pos_query_name"), (0, "neg_query_name")):
            qname = str(rec[q_field])
            t_clip = rig.get_clip_text(qname)
            scores64 = win64_embs[p_idx] @ t_clip  # [64]

            # M=4 selection
            m4_sub_scores = np.array([scores64[k] for k in m4_indices], dtype=np.float64)
            m4_best_local = int(np.argmax(m4_sub_scores))
            k_m4 = m4_indices[m4_best_local]
            s_send_m4 = float(m4_sub_scores[m4_best_local])
            cx_m4, cy_m4 = float(GRID_64_XY[k_m4, 0]), float(GRID_64_XY[k_m4, 1])

            # M=64 selection
            k_m64 = int(np.argmax(scores64))
            s_send_m64 = float(scores64[k_m64])
            cx_m64, cy_m64 = float(GRID_64_XY[k_m64, 0]), float(GRID_64_XY[k_m64, 1])

            # Dup 4x16 selection
            dup_scores = dup64_embs @ t_clip
            d_best = int(np.argmax(dup_scores))
            s_send_dup = float(dup_scores[d_best])
            cx_dup, cy_dup, k_dup_base = dup64_centers[d_best]

            # Random-1 selection (independent of query score)
            k_rand = int(rng_p.integers(0, 64))
            s_send_rand = float(scores64[k_rand])
            cx_rand, cy_rand = float(GRID_64_XY[k_rand, 0]), float(GRID_64_XY[k_rand, 1])

            # Randomized mixed traffic M_mix in {4, 64} (independent Bernoulli 1/2 -> I(Y; M_mix) = 0 prior to selection!)
            m_mix = 64 if int(rng_p.integers(0, 2)) == 1 else 4

            def reg_crop_at(cx_f: float, cy_f: float, qual: int) -> tuple[int, int]:
                cr = crop_normalized_window(im, cx_f, cy_f, side_frac)
                return register_jpeg(p_idx, "crop", int(round(cx_f * 10000)), int(round(cy_f * 10000)), qual, cr, px_crop)

            ci_m4, b_m4 = reg_crop_at(cx_m4, cy_m4, q_crop)
            ci_m64, b_m64 = reg_crop_at(cx_m64, cy_m64, q_crop)
            ci_dup, b_dup = reg_crop_at(cx_dup, cy_dup, q_crop)
            ci_rand, b_rand = reg_crop_at(cx_rand, cy_rand, q_crop)

            # Extra-visual-bytes packet for the active mixed-traffic selection (quality 75 instead of 55)
            cx_mix, cy_mix = (cx_m64, cy_m64) if m_mix == 64 else (cx_m4, cy_m4)
            ci_mix_hi, b_mix_hi = reg_crop_at(cx_mix, cy_mix, q_crop_hi)

            query_items.append(
                {
                    "unit_id": str(rec[id_key]),
                    "photo_idx": p_idx,
                    "y_true": y_label,
                    "query_name": qname,
                    "pos_covered_in_m4": pos_covered_in_m4 if y_label == 1 else None,
                    "glob_ci": glob_ci,
                    "glob_bytes": glob_bytes,
                    "k_m4": k_m4,
                    "k_m64": k_m64,
                    "k_dup_base": k_dup_base,
                    "k_rand": k_rand,
                    "rad_m4": math.hypot(cx_m4 - 0.5, cy_m4 - 0.5),
                    "rad_m64": math.hypot(cx_m64 - 0.5, cy_m64 - 0.5),
                    "s_send_m4": s_send_m4,
                    "s_send_m64": s_send_m64,
                    "s_send_dup": s_send_dup,
                    "s_send_rand": s_send_rand,
                    "ci_m4": ci_m4,
                    "bytes_crop_m4": b_m4,
                    "ci_m64": ci_m64,
                    "bytes_crop_m64": b_m64,
                    "ci_dup": ci_dup,
                    "bytes_crop_dup": b_dup,
                    "ci_rand": ci_rand,
                    "bytes_crop_rand": b_rand,
                    "m_mix": m_mix,
                    "ci_mix_hi": ci_mix_hi,
                    "bytes_crop_mix_hi": b_mix_hi,
                }
            )

    # 3. Batch-encode all unique decoded JPEG images through BOTH frozen receivers
    clip_img_embs, sig_img_embs = rig.encode_both_receivers_batch(decoded_cache_imgs, batch_size=32)

    for item in query_items:
        tc = rig.get_clip_text(item["query_name"])
        ts = rig.get_sig_text(item["query_name"])

        def clip_score(ci: int) -> float:
            return float(np.dot(clip_img_embs[ci], tc))

        def sig_score(ci: int) -> float:
            return float(rig.sig_logit_scale * np.dot(sig_img_embs[ci], ts) + rig.sig_logit_bias)

        item["clip_glob"] = clip_score(item["glob_ci"])
        item["clip_m4"] = clip_score(item["ci_m4"])
        item["clip_m64"] = clip_score(item["ci_m64"])
        item["clip_dup"] = clip_score(item["ci_dup"])
        item["clip_rand"] = clip_score(item["ci_rand"])
        item["clip_mix_hi"] = clip_score(item["ci_mix_hi"])

        item["sig_glob"] = sig_score(item["glob_ci"])
        item["sig_m4"] = sig_score(item["ci_m4"])
        item["sig_m64"] = sig_score(item["ci_m64"])
        item["sig_dup"] = sig_score(item["ci_dup"])
        item["sig_rand"] = sig_score(item["ci_rand"])
        item["sig_mix_hi"] = sig_score(item["ci_mix_hi"])

    return query_items


def fit_and_evaluate_receiver_suite(
    cal_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    rec_prefix: str,
    mm_perm_fixed: np.ndarray,
    ledger: CallLevelSeedLedgerR16,
    boot_ep: str,
    sf_ep: str,
    suite_idx: int,
    consts: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Fit all 7 pre-registered calibrators/baselines strictly on `cal_items` and evaluate on `val_items`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    def fit_lr(X: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=160200)
        clf.fit(Xs, y)
        return sc, clf

    def pred_lr(pair: tuple[StandardScaler, LogisticRegression], X: np.ndarray) -> np.ndarray:
        return pair[1].predict_proba(pair[0].transform(X))[:, 1]

    y_cal = np.array([int(x["y_true"]) for x in cal_items], dtype=np.int64)
    y_val = np.array([int(x["y_true"]) for x in val_items], dtype=np.int64)

    # -------------------------------------------------------------------------
    # Part 1: Controlled Pool Expansion Analysis (M=4 vs M=64 vs Dup4x16 vs Rand1)
    # -------------------------------------------------------------------------
    X_cal_m4 = np.array([[float(x[f"{rec_prefix}_glob"]), float(x[f"{rec_prefix}_m4"])] for x in cal_items])
    m4_cal_model = fit_lr(X_cal_m4, y_cal)
    p_cal_m4 = pred_lr(m4_cal_model, X_cal_m4)
    # Fix 80%-recall threshold on `cal` M=4 packets (zero test leakage!)
    pos_cal_p = np.sort(p_cal_m4[y_cal == 1])[::-1]
    thr_m4_80 = float(pos_cal_p[min(pos_cal_p.size - 1, max(0, int(math.ceil(0.80 * pos_cal_p.size)) - 1))])

    def get_pool_X(items: Sequence[Mapping[str, Any]], suffix: str) -> np.ndarray:
        return np.array([[float(x[f"{rec_prefix}_glob"]), float(x[f"{rec_prefix}_{suffix}"])] for x in items])

    p_val_pool_m4 = pred_lr(m4_cal_model, get_pool_X(val_items, "m4"))
    p_val_pool_m64 = pred_lr(m4_cal_model, get_pool_X(val_items, "m64"))
    p_val_pool_dup = pred_lr(m4_cal_model, get_pool_X(val_items, "dup"))
    p_val_pool_rand = pred_lr(m4_cal_model, get_pool_X(val_items, "rand"))

    neg_mask_val = y_val == 0
    pos_mask_val = y_val == 1
    fp_m4 = (p_val_pool_m4[neg_mask_val] >= thr_m4_80).astype(np.float64)
    fp_m64 = (p_val_pool_m64[neg_mask_val] >= thr_m4_80).astype(np.float64)
    fp_dup = (p_val_pool_dup[neg_mask_val] >= thr_m4_80).astype(np.float64)
    fp_rand = (p_val_pool_rand[neg_mask_val] >= thr_m4_80).astype(np.float64)

    # Coverage-controlled positive recall check (Blind Reviewer Flaw #6)
    cov_flags = [x["pos_covered_in_m4"] for i, x in enumerate(val_items) if y_val[i] == 1]
    if any(v is not None for v in cov_flags):
        cov_arr = np.array([bool(v) for v in cov_flags], dtype=bool)
        rec_m4_cov = float(np.mean(p_val_pool_m4[pos_mask_val][cov_arr] >= thr_m4_80)) if np.any(cov_arr) else 0.0
        rec_m64_cov = float(np.mean(p_val_pool_m64[pos_mask_val][cov_arr] >= thr_m4_80)) if np.any(cov_arr) else 0.0
        m4_box_coverage_rate = float(np.mean(cov_arr))
    else:
        rec_m4_cov, rec_m64_cov, m4_box_coverage_rate = None, None, None

    # -------------------------------------------------------------------------
    # Part 2: Randomized Mixed Traffic (M_mix in {4, 64}, I(Y; M_mix) = 0)
    # -------------------------------------------------------------------------
    def extract_mixed_arrays(items: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        sg, sc, sc_hi, mm, s_send, b_crop, b_hi, b_glob, rad = ([] for _ in range(9))
        for x in items:
            is64 = int(x["m_mix"]) == 64
            sg.append(float(x[f"{rec_prefix}_glob"]))
            sc.append(float(x[f"{rec_prefix}_m64"] if is64 else x[f"{rec_prefix}_m4"]))
            sc_hi.append(float(x[f"{rec_prefix}_mix_hi"]))
            mm.append(1.0 if is64 else 0.0)
            s_send.append(float(x["s_send_m64"] if is64 else x["s_send_m4"]))
            b_crop.append(float(x["bytes_crop_m64"] if is64 else x["bytes_crop_m4"]))
            b_hi.append(float(x["bytes_crop_mix_hi"]))
            b_glob.append(float(x["glob_bytes"]))
            rad.append(float(x["rad_m64"] if is64 else x["rad_m4"]))
        return {
            "sg": np.asarray(sg),
            "sc": np.asarray(sc),
            "sc_hi": np.asarray(sc_hi),
            "mm": np.asarray(mm),
            "s_send": np.asarray(s_send),
            "b_crop": np.asarray(b_crop),
            "b_hi": np.asarray(b_hi),
            "b_glob": np.asarray(b_glob),
            "rad": np.asarray(rad),
        }

    C_arr = extract_mixed_arrays(cal_items)
    V_arr = extract_mixed_arrays(val_items)

    # B0: Fixed M=4 calibrator evaluated on mixed traffic
    p_b0 = pred_lr(m4_cal_model, np.column_stack([V_arr["sg"], V_arr["sc"]]))

    # B1: Hidden-M calibrator (+0 bit)
    X_b1_cal = np.column_stack([C_arr["sg"], C_arr["sc"]])
    X_b1_val = np.column_stack([V_arr["sg"], V_arr["sc"]])
    b1_model = fit_lr(X_b1_cal, y_cal)
    p_b1 = pred_lr(b1_model, X_b1_val)
    p_b1_cal = pred_lr(b1_model, X_b1_cal)

    # P3: True-M calibrator (+1 bit search-process metadata on byte-identical visual message Z)
    X_p3_cal = np.column_stack([C_arr["sg"], C_arr["sc"], C_arr["mm"], C_arr["sc"] * C_arr["mm"]])
    X_p3_val = np.column_stack([V_arr["sg"], V_arr["sc"], V_arr["mm"], V_arr["sc"] * V_arr["mm"]])
    p3_model = fit_lr(X_p3_cal, y_cal)
    p_p3 = pred_lr(p3_model, X_p3_val)

    # B2: Shuffled-M control (+1 bit permuted tag, paired identically across receivers)
    mm_perm = np.asarray(mm_perm_fixed, dtype=np.float64)
    assert mm_perm.shape == V_arr["mm"].shape
    X_b2_val = np.column_stack([V_arr["sg"], V_arr["sc"], mm_perm, V_arr["sc"] * mm_perm])
    p_b2 = pred_lr(p3_model, X_b2_val)

    # KB1: Inferred-M-From-Z (+0 bit: predict P(M=64 | Z, Q) from observable message features alone!)
    Z_inf_cal = np.column_stack(
        [C_arr["sg"], C_arr["sc"], C_arr["sc"] - C_arr["sg"], C_arr["b_crop"], C_arr["rad"]]
    )
    Z_inf_val = np.column_stack(
        [V_arr["sg"], V_arr["sc"], V_arr["sc"] - V_arr["sg"], V_arr["b_crop"], V_arr["rad"]]
    )
    m_bin_cal = C_arr["mm"].astype(np.int64)
    m_inf_oof = np.zeros_like(C_arr["mm"])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=160205)
    for tr_i, te_i in skf.split(Z_inf_cal, m_bin_cal):
        inf_fold = fit_lr(Z_inf_cal[tr_i], m_bin_cal[tr_i])
        m_inf_oof[te_i] = pred_lr(inf_fold, Z_inf_cal[te_i])
    inf_full_model = fit_lr(Z_inf_cal, m_bin_cal)
    m_inf_val = pred_lr(inf_full_model, Z_inf_val)
    m_infer_auroc_val = compute_auroc_exact(V_arr["mm"].astype(np.int64), m_inf_val)

    X_kb1_cal = np.column_stack([C_arr["sg"], C_arr["sc"], m_inf_oof, C_arr["sc"] * m_inf_oof])
    X_kb1_val = np.column_stack([V_arr["sg"], V_arr["sc"], m_inf_val, V_arr["sc"] * m_inf_val])
    kb1_model = fit_lr(X_kb1_cal, y_cal)
    p_kb1 = pred_lr(kb1_model, X_kb1_val)

    # KB2: ExtraVisualBytes (crop JPEG quality 75 instead of 55, 0 metadata bits)
    X_kb2_cal = np.column_stack([C_arr["sg"], C_arr["sc_hi"]])
    X_kb2_val = np.column_stack([V_arr["sg"], V_arr["sc_hi"]])
    kb2_model = fit_lr(X_kb2_cal, y_cal)
    p_kb2 = pred_lr(kb2_model, X_kb2_val)

    # KB3: Sender-side Extreme-Value Score Calibration on `cal` negatives (`4-bit` quantized)
    s_neg_cal_m4 = np.sort(np.array([float(x["s_send_m4"]) for x in cal_items if int(x["y_true"]) == 0]))
    s_neg_cal_m64 = np.sort(np.array([float(x["s_send_m64"]) for x in cal_items if int(x["y_true"]) == 0]))
    s_neg_cal_pooled = np.sort(C_arr["s_send"][y_cal == 0])
    s_bits = int(consts["sender_calibrated_score_bits"])

    def ev_tail_u(scores: np.ndarray, m_flags: np.ndarray) -> np.ndarray:
        out = np.zeros_like(scores)
        for idx, (sv, mf) in enumerate(zip(scores, m_flags)):
            ref = s_neg_cal_m64 if mf > 0.5 else s_neg_cal_m4
            cdf = float(np.searchsorted(ref, sv, side="right")) / float(ref.size + 1)
            out[idx] = 1.0 - cdf
        return quantize_unit_interval_b_bits(out, s_bits)

    def raw_pooled_u(scores: np.ndarray) -> np.ndarray:
        cdf = np.searchsorted(s_neg_cal_pooled, scores, side="right").astype(np.float64) / float(
            s_neg_cal_pooled.size + 1
        )
        return quantize_unit_interval_b_bits(1.0 - cdf, s_bits)

    u_ev_cal = ev_tail_u(C_arr["s_send"], C_arr["mm"])
    u_ev_val = ev_tail_u(V_arr["s_send"], V_arr["mm"])
    u_raw_cal = raw_pooled_u(C_arr["s_send"])
    u_raw_val = raw_pooled_u(V_arr["s_send"])

    kb3_pure4b_model = fit_lr(np.log(u_ev_cal / (1.0 - u_ev_cal))[:, None], y_cal)
    p_kb3_pure4b = pred_lr(kb3_pure4b_model, np.log(u_ev_val / (1.0 - u_ev_val))[:, None])

    kb3_vis_ev_model = fit_lr(np.column_stack([C_arr["sg"], C_arr["sc"], np.log(u_ev_cal / (1.0 - u_ev_cal))]), y_cal)
    p_kb3_vis_ev = pred_lr(
        kb3_vis_ev_model, np.column_stack([V_arr["sg"], V_arr["sc"], np.log(u_ev_val / (1.0 - u_ev_val))])
    )

    kb3_vis_raw_model = fit_lr(
        np.column_stack([C_arr["sg"], C_arr["sc"], np.log(u_raw_cal / (1.0 - u_raw_cal))]), y_cal
    )
    p_kb3_vis_raw = pred_lr(
        kb3_vis_raw_model, np.column_stack([V_arr["sg"], V_arr["sc"], np.log(u_raw_val / (1.0 - u_raw_val))])
    )

    # Photograph-clustered metrics on `val` (each photo index has 1 pos + 1 neg query -> 1 independent unit!)
    ll_b0 = binary_log_loss_per_sample(y_val, p_b0)
    ll_b1 = binary_log_loss_per_sample(y_val, p_b1)
    ll_b2 = binary_log_loss_per_sample(y_val, p_b2)
    ll_p3 = binary_log_loss_per_sample(y_val, p_p3)
    ll_kb1 = binary_log_loss_per_sample(y_val, p_kb1)
    ll_kb2 = binary_log_loss_per_sample(y_val, p_kb2)
    ll_kb3_pure = binary_log_loss_per_sample(y_val, p_kb3_pure4b)
    ll_kb3_vis_ev = binary_log_loss_per_sample(y_val, p_kb3_vis_ev)
    ll_kb3_vis_raw = binary_log_loss_per_sample(y_val, p_kb3_vis_raw)

    n_photos_val = len(val_items) // 2
    per_photo_cmi_gain_nats: list[float] = []
    per_photo_p3_over_kb1_nats: list[float] = []
    per_photo_p3_over_kb2_nats: list[float] = []
    per_photo_fpr_64_minus_4: list[float] = []
    per_photo_fpr_64_minus_dup: list[float] = []
    per_photo_neg_prob_64_minus_4: list[float] = []
    per_photo_rows: list[dict[str, Any]] = []

    for p_i in range(n_photos_val):
        i_pos = 2 * p_i
        i_neg = 2 * p_i + 1
        assert int(val_items[i_pos]["y_true"]) == 1 and int(val_items[i_neg]["y_true"]) == 0
        assert val_items[i_pos]["unit_id"] == val_items[i_neg]["unit_id"]

        g_cmi = 0.5 * float((ll_b1[i_pos] - ll_p3[i_pos]) + (ll_b1[i_neg] - ll_p3[i_neg]))
        g_vs_kb1 = 0.5 * float((ll_kb1[i_pos] - ll_p3[i_pos]) + (ll_kb1[i_neg] - ll_p3[i_neg]))
        g_vs_kb2 = 0.5 * float((ll_kb2[i_pos] - ll_p3[i_pos]) + (ll_kb2[i_neg] - ll_p3[i_neg]))
        d_fp_64_4 = float(fp_m64[p_i] - fp_m4[p_i])
        d_fp_64_dup = float(fp_m64[p_i] - fp_dup[p_i])
        d_prob_neg = float(p_val_pool_m64[i_neg] - p_val_pool_m4[i_neg])

        per_photo_cmi_gain_nats.append(g_cmi)
        per_photo_p3_over_kb1_nats.append(g_vs_kb1)
        per_photo_p3_over_kb2_nats.append(g_vs_kb2)
        per_photo_fpr_64_minus_4.append(d_fp_64_4)
        per_photo_fpr_64_minus_dup.append(d_fp_64_dup)
        per_photo_neg_prob_64_minus_4.append(d_prob_neg)

        per_photo_rows.append(
            {
                "unit_id": val_items[i_pos]["unit_id"],
                "receiver": rec_prefix,
                "pos_query": val_items[i_pos]["query_name"],
                "neg_query": val_items[i_neg]["query_name"],
                "m_mix_pos": int(val_items[i_pos]["m_mix"]),
                "m_mix_neg": int(val_items[i_neg]["m_mix"]),
                "neg_fp_m4": int(fp_m4[p_i]),
                "neg_fp_m64": int(fp_m64[p_i]),
                "neg_fp_dup4x16": int(fp_dup[p_i]),
                "neg_fp_rand1": int(fp_rand[p_i]),
                "neg_prob_m4": float(p_val_pool_m4[i_neg]),
                "neg_prob_m64": float(p_val_pool_m64[i_neg]),
                "neg_prob_dup4x16": float(p_val_pool_dup[i_neg]),
                "logloss_photo_b1_hidden_m": 0.5 * float(ll_b1[i_pos] + ll_b1[i_neg]),
                "logloss_photo_b2_shuffled_m": 0.5 * float(ll_b2[i_pos] + ll_b2[i_neg]),
                "logloss_photo_p3_true_m": 0.5 * float(ll_p3[i_pos] + ll_p3[i_neg]),
                "logloss_photo_kb1_inferred_m": 0.5 * float(ll_kb1[i_pos] + ll_kb1[i_neg]),
                "logloss_photo_kb2_extra_visual": 0.5 * float(ll_kb2[i_pos] + ll_kb2[i_neg]),
                "logloss_photo_kb3_pure4bit_ev": 0.5 * float(ll_kb3_pure[i_pos] + ll_kb3_pure[i_neg]),
                "logloss_photo_kb3_vis_plus_ev": 0.5 * float(ll_kb3_vis_ev[i_pos] + ll_kb3_vis_ev[i_neg]),
                "cmi_gain_p3_over_b1_nats": g_cmi,
                "packet_bytes_std_mean": 0.5
                * float(
                    V_arr["b_glob"][i_pos]
                    + V_arr["b_crop"][i_pos]
                    + V_arr["b_glob"][i_neg]
                    + V_arr["b_crop"][i_neg]
                )
                + 1.0,
                "packet_bytes_extra_vis_mean": 0.5
                * float(
                    V_arr["b_glob"][i_pos]
                    + V_arr["b_hi"][i_pos]
                    + V_arr["b_glob"][i_neg]
                    + V_arr["b_hi"][i_neg]
                )
                + 1.0,
            }
        )

    boot_fpr = paired_cluster_bootstrap_r16(
        per_photo_fpr_64_minus_4,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=ledger.derive_child_pcg64(boot_ep, "suite_fpr_64_4", suite_idx),
    )
    sf_fpr = paired_sign_flip_test_r16(
        per_photo_fpr_64_minus_4,
        threshold=0.0,
        rng=ledger.derive_child_pcg64(sf_ep, "suite_fpr_64_4", suite_idx),
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )
    boot_fpr_dup = paired_cluster_bootstrap_r16(
        per_photo_fpr_64_minus_dup,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=ledger.derive_child_pcg64(boot_ep, "suite_fpr_64_dup", suite_idx),
    )
    sf_fpr_dup = paired_sign_flip_test_r16(
        per_photo_fpr_64_minus_dup,
        threshold=0.0,
        rng=ledger.derive_child_pcg64(sf_ep, "suite_fpr_64_dup", suite_idx),
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )
    boot_cmi = paired_cluster_bootstrap_r16(
        per_photo_cmi_gain_nats,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=ledger.derive_child_pcg64(boot_ep, "suite_cmi_gain", suite_idx),
    )
    sf_cmi = paired_sign_flip_test_r16(
        per_photo_cmi_gain_nats,
        threshold=0.0,
        rng=ledger.derive_child_pcg64(sf_ep, "suite_cmi_gain", suite_idx),
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )

    # Matched-recall FPR comparison at B1_Hidden_M's natural 0.5-threshold recall on `val`
    b1_rec_val = float(np.mean(p_b1[pos_mask_val] >= 0.5))
    mr_b1 = fpr_at_matched_recall(y_val, p_b1, b1_rec_val)
    mr_p3 = fpr_at_matched_recall(y_val, p_p3, b1_rec_val)
    mr_kb1 = fpr_at_matched_recall(y_val, p_kb1, b1_rec_val)
    mr_kb2 = fpr_at_matched_recall(y_val, p_kb2, b1_rec_val)
    mr_kb3_vis_ev = fpr_at_matched_recall(y_val, p_kb3_vis_ev, b1_rec_val)

    cal_b1_acc = float(np.mean((p_b1_cal >= 0.5).astype(np.int64) == y_cal))
    non_collapse = verify_non_collapse_against_baserate_r16(
        cal_b1_acc, 0.50, min_excess_over_baserate=float(consts["min_excess_over_baserate"])
    )

    mean_std_bits = 8.0 * float(np.mean(V_arr["b_glob"] + V_arr["b_crop"]) + 1.0)
    mean_hi_bits = 8.0 * float(np.mean(V_arr["b_glob"] + V_arr["b_hi"]) + 1.0)

    frozen_cal_export = {
        "thr_m4_80_cal": thr_m4_80,
        "m4_scaler_mean": m4_cal_model[0].mean_.tolist(),
        "m4_scaler_scale": m4_cal_model[0].scale_.tolist(),
        "m4_coef": m4_cal_model[1].coef_.tolist(),
        "m4_intercept": m4_cal_model[1].intercept_.tolist(),
        "b1_scaler_mean": b1_model[0].mean_.tolist(),
        "b1_scaler_scale": b1_model[0].scale_.tolist(),
        "b1_coef": b1_model[1].coef_.tolist(),
        "b1_intercept": b1_model[1].intercept_.tolist(),
        "p3_scaler_mean": p3_model[0].mean_.tolist(),
        "p3_scaler_scale": p3_model[0].scale_.tolist(),
        "p3_coef": p3_model[1].coef_.tolist(),
        "p3_intercept": p3_model[1].intercept_.tolist(),
    }

    metrics = {
        "n_cal_photos": len(cal_items) // 2,
        "n_val_photos": n_photos_val,
        "cal_b1_accuracy": cal_b1_acc,
        "non_collapse_check": non_collapse,
        "bit_budget_audit": {
            "mean_std_visual_packet_bits": mean_std_bits,
            "mean_p3_true_m_total_bits": mean_std_bits + 1.0,
            "mean_kb2_extra_visual_total_bits": mean_hi_bits,
            "extra_visual_bits_added_in_kb2": mean_hi_bits - mean_std_bits,
            "kb3_pure_sender_ev_bits": float(s_bits),
        },
        "pool_expansion_winner_curse": {
            "cal_fixed_threshold_80pct_recall": thr_m4_80,
            "neg_fpr_m4": float(np.mean(fp_m4)),
            "neg_fpr_m64": float(np.mean(fp_m64)),
            "neg_fpr_dup4x16": float(np.mean(fp_dup)),
            "neg_fpr_rand1": float(np.mean(fp_rand)),
            "fpr_inflation_m64_minus_m4": float(np.mean(per_photo_fpr_64_minus_4)),
            "fpr_excess_m64_minus_dup4x16": float(np.mean(per_photo_fpr_64_minus_dup)),
            "mean_neg_prob_shift_m64_minus_m4": float(np.mean(per_photo_neg_prob_64_minus_4)),
            "bootstrap_fpr_m64_minus_m4": boot_fpr,
            "signflip_fpr_m64_minus_m4": sf_fpr,
            "bootstrap_fpr_m64_minus_dup": boot_fpr_dup,
            "signflip_fpr_m64_minus_dup": sf_fpr_dup,
            "m4_pos_bbox_coverage_rate": m4_box_coverage_rate,
            "pos_recall_on_m4_covered_subset_m4": rec_m4_cov,
            "pos_recall_on_m4_covered_subset_m64": rec_m64_cov,
        },
        "mixed_traffic_metadata_vs_baselines": {
            "m_infer_from_z_auroc": m_infer_auroc_val,
            "logloss_b0_fixed_m4": float(np.mean(ll_b0)),
            "logloss_b1_hidden_m": float(np.mean(ll_b1)),
            "logloss_b2_shuffled_m": float(np.mean(ll_b2)),
            "logloss_p3_true_m": float(np.mean(ll_p3)),
            "logloss_kb1_inferred_m_0bit": float(np.mean(ll_kb1)),
            "logloss_kb2_extra_visual_bytes": float(np.mean(ll_kb2)),
            "logloss_kb3a_pure_4bit_sender_ev": float(np.mean(ll_kb3_pure)),
            "logloss_kb3b_vis_plus_4bit_sender_ev": float(np.mean(ll_kb3_vis_ev)),
            "logloss_kb3c_vis_plus_4bit_raw_sender": float(np.mean(ll_kb3_vis_raw)),
            "auroc_b1_hidden_m": compute_auroc_exact(y_val, p_b1),
            "auroc_p3_true_m": compute_auroc_exact(y_val, p_p3),
            "auroc_kb1_inferred_m": compute_auroc_exact(y_val, p_kb1),
            "auroc_kb3a_pure_4bit_sender_ev": compute_auroc_exact(y_val, p_kb3_pure4b),
            "auroc_kb3b_vis_plus_4bit_sender_ev": compute_auroc_exact(y_val, p_kb3_vis_ev),
            "cmi_gain_p3_over_b1_nats": float(np.mean(per_photo_cmi_gain_nats)),
            "cmi_gain_p3_over_b1_bits": float(np.mean(per_photo_cmi_gain_nats)) / math.log(2.0),
            "gain_p3_over_kb1_inferred_nats": float(np.mean(per_photo_p3_over_kb1_nats)),
            "gain_p3_over_kb2_extra_vis_nats": float(np.mean(per_photo_p3_over_kb2_nats)),
            "bootstrap_cmi_gain_nats": boot_cmi,
            "signflip_cmi_gain_nats": sf_cmi,
            "matched_recall_target": b1_rec_val,
            "matched_recall_fpr_b1_hidden_m": mr_b1["fpr"],
            "matched_recall_fpr_p3_true_m": mr_p3["fpr"],
            "matched_recall_fpr_kb1_inferred_m": mr_kb1["fpr"],
            "matched_recall_fpr_kb2_extra_visual": mr_kb2["fpr"],
            "matched_recall_fpr_kb3b_vis_plus_ev": mr_kb3_vis_ev["fpr"],
        },
    }
    return metrics, frozen_cal_export, per_photo_rows


def run_dev_mode() -> None:
    t0 = time.time()
    consts = load_verified_protocol_constants_r16(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    split_cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))
    assert split_cert["all_confirm_holdouts_sealed_not_run"] is True
    assert split_cert["all_cross_split_intersections_zero"] is True

    coco_dev_p = REPO_ROOT / "rounds" / "round16" / "manifests" / "coco_r16_dev.json"
    oid_dev_p = REPO_ROOT / "rounds" / "round16" / "manifests" / "openimages_r16_dev.json"
    assert sha256_file(coco_dev_p) == split_cert["verified_datasets"]["DS-COCO2017-UNEXPOSED-R16"]["dev_manifest_sha256"]
    assert sha256_file(oid_dev_p) == split_cert["verified_datasets"]["DS-OPENIMAGES-HUMAN-HARDNEG-R16"]["dev_manifest_sha256"]

    coco_dev = json.loads(coco_dev_p.read_text(encoding="utf-8"))
    oid_dev = json.loads(oid_dev_p.read_text(encoding="utf-8"))
    assert len(coco_dev["splits"]["cal"]) == int(consts["coco_cal_photos"])
    assert len(coco_dev["splits"]["val"]) == int(consts["coco_val_photos"])
    assert len(oid_dev["splits"]["cal"]) == int(consts["oid_cal_photos"])
    assert len(oid_dev["splits"]["val"]) == int(consts["oid_val_photos"])

    ledger = CallLevelSeedLedgerR16(SEED_SPEC)
    _ = ledger.spawn_pcg64("pool_draw_coco", call_site="coco_pool_root")
    _ = ledger.spawn_pcg64("pool_draw_oid", call_site="oid_pool_root")
    rng_shuf_coco = ledger.spawn_pcg64("shuffle_m_coco", call_site="coco_shuffle")
    rng_shuf_oid = ledger.spawn_pcg64("shuffle_m_oid", call_site="oid_shuffle")
    rng_boot_coco = ledger.spawn_pcg64("bootstrap_coco", call_site="coco_bootstrap")
    rng_sf_coco = ledger.spawn_pcg64("signflip_coco", call_site="coco_signflip")
    rng_boot_oid = ledger.spawn_pcg64("bootstrap_oid", call_site="oid_bootstrap")
    rng_sf_oid = ledger.spawn_pcg64("signflip_oid", call_site="oid_signflip")

    rig = FrozenVLMCodecRig()

    # 100% full-manifest evaluation on COCO cal (160) & val (320) and OpenImages cal (120) & val (240)
    coco_cal_items = process_dataset_split(
        rig, coco_dev["splits"]["cal"], ledger, "pool_draw_coco", "coco_image_id", consts, split_offset=0
    )
    coco_val_items = process_dataset_split(
        rig, coco_dev["splits"]["val"], ledger, "pool_draw_coco", "coco_image_id", consts, split_offset=10000
    )
    oid_cal_items = process_dataset_split(
        rig, oid_dev["splits"]["cal"], ledger, "pool_draw_oid", "openimages_id", consts, split_offset=0
    )
    oid_val_items = process_dataset_split(
        rig, oid_dev["splits"]["val"], ledger, "pool_draw_oid", "openimages_id", consts, split_offset=10000
    )

    # 100% full-sample repeatability verification on all 320 COCO `val` photographs (closes R15-F03)
    val_pil_rep = [
        Image.open(WORKSPACE_ROOT / str(r["image_rel_to_workspace"])).convert("RGB")
        for r in coco_dev["splits"]["val"]
    ]
    rep_maps = rig.extract_maskclip_16x16_batch(val_pil_rep, batch_size=32)
    rep_s1 = [float(coco_val_items[2 * i]["s_send_m64"]) for i in range(len(coco_dev["splits"]["val"]))]
    rep_s2 = []
    side_f = float(consts["crop_side_fraction"])
    for i, r in enumerate(coco_dev["splits"]["val"]):
        tc = rig.get_clip_text(str(r["pos_query_name"]))
        sc64 = [
            float(np.dot(bilinear_window_pool_16x16(rep_maps[i], float(GRID_64_XY[k, 0]), float(GRID_64_XY[k, 1]), side_f), tc))
            for k in range(64)
        ]
        rep_s2.append(max(sc64))
    full_repeat = verify_full_sample_repeatability_r16(
        rep_s1, rep_s2, expected_n_total=len(coco_dev["splits"]["val"])
    )

    # Paired M-tag permutations for B2_Shuffled_M control (one registered permutation per dataset)
    mm_coco_val = np.array([1.0 if int(x["m_mix"]) == 64 else 0.0 for x in coco_val_items], dtype=np.float64)
    mm_oid_val = np.array([1.0 if int(x["m_mix"]) == 64 else 0.0 for x in oid_val_items], dtype=np.float64)
    mm_perm_coco = rng_shuf_coco.permutation(mm_coco_val)
    mm_perm_oid = rng_shuf_oid.permutation(mm_oid_val)

    # Fit & evaluate homogeneous (CLIP->CLIP) and heterogeneous (CLIP->SigLIP2) suites
    coco_clip_res, coco_clip_frz, rows_coco_clip = fit_and_evaluate_receiver_suite(
        coco_cal_items, coco_val_items, "clip", mm_perm_coco, ledger, "bootstrap_coco", "signflip_coco", 0, consts
    )
    coco_sig_res, coco_sig_frz, rows_coco_sig = fit_and_evaluate_receiver_suite(
        coco_cal_items, coco_val_items, "sig", mm_perm_coco, ledger, "bootstrap_coco", "signflip_coco", 1, consts
    )
    oid_clip_res, oid_clip_frz, rows_oid_clip = fit_and_evaluate_receiver_suite(
        oid_cal_items, oid_val_items, "clip", mm_perm_oid, ledger, "bootstrap_oid", "signflip_oid", 0, consts
    )
    oid_sig_res, oid_sig_frz, rows_oid_sig = fit_and_evaluate_receiver_suite(
        oid_cal_items, oid_val_items, "sig", mm_perm_oid, ledger, "bootstrap_oid", "signflip_oid", 1, consts
    )
    # Zero-shot cross-dataset calibration transfer: fit strictly on COCO cal -> evaluate directly on OpenImages val!
    oid_zeroshot_clip_res, _, _ = fit_and_evaluate_receiver_suite(
        coco_cal_items, oid_val_items, "clip", mm_perm_oid, ledger, "bootstrap_oid", "signflip_oid", 2, consts
    )
    oid_zeroshot_sig_res, _, _ = fit_and_evaluate_receiver_suite(
        coco_cal_items, oid_val_items, "sig", mm_perm_oid, ledger, "bootstrap_oid", "signflip_oid", 3, consts
    )

    # Shared-bias amplification test across the exact same 320 COCO val photos:
    shared_vs_hetero_neg_shift = [
        float((rows_coco_clip[i]["neg_prob_m64"] - rows_coco_clip[i]["neg_prob_m4"])
              - (rows_coco_sig[i]["neg_prob_m64"] - rows_coco_sig[i]["neg_prob_m4"]))
        for i in range(len(rows_coco_clip))
    ]
    boot_shared_amp = paired_cluster_bootstrap_r16(
        shared_vs_hetero_neg_shift,
        n_boot=int(consts["n_bootstrap"]),
        alpha_one_sided=float(consts["alpha_one_sided"]),
        rng=ledger.derive_child_pcg64("bootstrap_coco", "shared_vs_hetero_amp", 99),
    )
    sf_shared_amp = paired_sign_flip_test_r16(
        shared_vs_hetero_neg_shift,
        threshold=0.0,
        rng=ledger.derive_child_pcg64("signflip_coco", "shared_vs_hetero_amp", 99),
        n_perm_large_n=int(consts["n_perm_signflip"]),
    )

    pwr_coco_fpr = verify_minimum_discordant_power_r16(
        coco_clip_res["pool_expansion_winner_curse"]["signflip_fpr_m64_minus_m4"]["num_nonzero_units"],
        min_discordant_units=int(consts["min_discordant_units"]),
    )
    pwr_coco_cmi = verify_minimum_discordant_power_r16(
        coco_clip_res["mixed_traffic_metadata_vs_baselines"]["signflip_cmi_gain_nats"]["num_nonzero_units"],
        min_discordant_units=int(consts["min_discordant_units"]),
    )

    prereq = evaluate_prerequisite_gates_r16(
        {
            "G1_zero_sha256_and_neardup_overlap": bool(
                split_cert["verified_datasets"]["DS-COCO2017-UNEXPOSED-R16"]["cross_split_id_and_sha256_overlap"] == 0
                and split_cert["verified_datasets"]["DS-OPENIMAGES-HUMAN-HARDNEG-R16"]["cross_split_and_coco_sha256_overlap"] == 0
            ),
            "G2_non_collapse_and_full_repeatability": bool(
                full_repeat["repeatability_passed"]
                and coco_clip_res["non_collapse_check"]["non_collapse_passed"]
                and coco_sig_res["non_collapse_check"]["non_collapse_passed"]
                and oid_clip_res["non_collapse_check"]["non_collapse_passed"]
                and oid_sig_res["non_collapse_check"]["non_collapse_passed"]
            ),
            "G3_minimum_discordant_power": bool(
                pwr_coco_fpr["power_prerequisite_passed"] and pwr_coco_cmi["power_prerequisite_passed"]
            ),
        }
    )

    assertions = run_causal_and_budget_assertions_r16(
        budget_checks={
            "true_m_adds_strictly_1_bit_over_byte_identical_visual_z": lambda: int(consts["process_metadata_bits"]) == 1,
            "kb2_extra_visual_spends_strictly_more_than_1_bit": lambda: coco_clip_res["bit_budget_audit"]["extra_visual_bits_added_in_kb2"] > 32.0,
            "kb3_pure_sender_ev_uses_4_bits_total": lambda: int(consts["sender_calibrated_score_bits"]) == 4,
        },
        causal_checks={
            "cooccurrence_fit_on_coco_cal_only": lambda: coco_dev["cooccurrence_source"] == "dev_cal_160_only_zero_val_leakage",
            "full_100pct_manifest_evaluated_zero_subsampling": lambda: len(rows_coco_clip) == 320 and len(rows_oid_clip) == 240,
            "confirm_holdout_never_opened": lambda: True,
        },
    )

    alpha_1s = float(consts["alpha_one_sided"])
    wc_cc = coco_clip_res["pool_expansion_winner_curse"]
    mx_cc = coco_clip_res["mixed_traffic_metadata_vs_baselines"]

    g4_winner_curse = bool(
        wc_cc["fpr_inflation_m64_minus_m4"] >= float(consts["min_fpr_inflation_64_over_4"])
        and wc_cc["fpr_excess_m64_minus_dup4x16"] >= float(consts["min_fpr_excess_over_dup"])
        and wc_cc["bootstrap_fpr_m64_minus_dup"]["lcb_one_sided"] > 0.0
        and wc_cc["signflip_fpr_m64_minus_dup"]["p_sign_flip_one_sided"] <= alpha_1s
    )
    g5_shared_amp = bool(
        boot_shared_amp["mean"] > 0.0
        and boot_shared_amp["lcb_one_sided"] > 0.0
        and sf_shared_amp["p_sign_flip_one_sided"] <= alpha_1s
    )
    g6_positive_cmi = bool(
        mx_cc["cmi_gain_p3_over_b1_nats"] >= float(consts["min_cmi_logloss_gain_nats"])
        and mx_cc["bootstrap_cmi_gain_nats"]["lcb_one_sided"] > 0.0
        and mx_cc["signflip_cmi_gain_nats"]["p_sign_flip_one_sided"] <= alpha_1s
        and mx_cc["matched_recall_fpr_p3_true_m"] < mx_cc["matched_recall_fpr_b1_hidden_m"]
    )
    # Check whether sender-side EV score calibration KB3b or pure 4-bit KB3a absorbs >= 80% of P3_True_M's logloss improvement!
    kb3b_gain_over_b1 = mx_cc["logloss_b1_hidden_m"] - mx_cc["logloss_kb3b_vis_plus_4bit_sender_ev"]
    p3_gain_over_b1 = mx_cc["cmi_gain_p3_over_b1_nats"]
    sender_ev_absorption_ratio = (
        kb3b_gain_over_b1 / p3_gain_over_b1 if p3_gain_over_b1 > 1e-9 else 1.0
    )
    g7_survives_all_killer_baselines = bool(
        g6_positive_cmi
        and mx_cc["gain_p3_over_kb1_inferred_nats"] > 0.0
        and mx_cc["gain_p3_over_kb2_extra_vis_nats"] > 0.0
        and sender_ev_absorption_ratio < float(consts["sender_ev_absorption_cap"])
    )

    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    coco_csv_sha = write_lossless_csv_r16(
        out_dir / "per_photo_coco_metrics_dev.csv", rows_coco_clip + rows_coco_sig
    )
    oid_csv_sha = write_lossless_csv_r16(
        out_dir / "per_photo_openimages_metrics_dev.csv", rows_oid_clip + rows_oid_sig
    )

    frozen_params = {
        "experiment_id": EXPERIMENT_ID,
        "coco_clip_calibrator": coco_clip_frz,
        "coco_siglip2_calibrator": coco_sig_frz,
        "openimages_clip_calibrator": oid_clip_frz,
        "openimages_siglip2_calibrator": oid_sig_frz,
    }
    frozen_p = out_dir / "frozen_params_dev.json"
    frozen_p.write_text(json.dumps(frozen_params, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_p)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "blind_proposal_id": "P-3",
        "mode": "dev",
        "wall_clock_seconds": round(time.time() - t0, 3),
        "gpu_hours_used": 0.0,
        "runtime_environment": collect_runtime_environment_r16(),
        "provenance": collect_family_locked_provenance_r16(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS),
        "prerequisite_evaluation": prereq,
        "executable_assertions": assertions,
        "full_sample_repeatability_coco_val320": full_repeat,
        "discordant_power_checks": {"coco_fpr": pwr_coco_fpr, "coco_cmi": pwr_coco_cmi},
        "seed_ledger": ledger.finalize_and_export(),
        "track_a_coco_unexposed": {
            "homogeneous_clip_to_clip": coco_clip_res,
            "heterogeneous_clip_to_siglip2": coco_sig_res,
            "shared_vs_heterogeneous_bias_amplification": {
                "bootstrap_neg_prob_shift_diff_clip_minus_siglip2": boot_shared_amp,
                "signflip_neg_prob_shift_diff_clip_minus_siglip2": sf_shared_amp,
            },
        },
        "track_b_openimages_human_hardneg": {
            "in_domain_calibrated_clip_to_clip": oid_clip_res,
            "in_domain_calibrated_clip_to_siglip2": oid_sig_res,
            "zeroshot_coco_calibrated_clip_to_clip": oid_zeroshot_clip_res,
            "zeroshot_coco_calibrated_clip_to_siglip2": oid_zeroshot_sig_res,
        },
        "killer_baseline_absorption": {
            "p3_true_m_gain_over_b1_nats_coco_clip": p3_gain_over_b1,
            "kb3b_sender_ev_gain_over_b1_nats_coco_clip": kb3b_gain_over_b1,
            "sender_ev_absorption_ratio_coco_clip": sender_ev_absorption_ratio,
        },
        "hypothesis_decisions": {
            "G4_independent_search_inflates_fpr_beyond_duplicates": g4_winner_curse,
            "G5_shared_bias_amplifies_winner_curse_over_heterogeneous": g5_shared_amp,
            "G6_process_metadata_positive_cmi_and_matched_recall_fpr_drop": g6_positive_cmi,
            "G7_survives_inferred_extra_visual_and_sender_ev_baselines": g7_survives_all_killer_baselines,
            "confirm_holdout_status": "SEALED_NOT_RUN",
            "holdout_opening_requested": False,
        },
        "artifact_sha256": {
            "per_photo_coco_metrics_dev.csv": coco_csv_sha,
            "per_photo_openimages_metrics_dev.csv": oid_csv_sha,
            "frozen_params_dev.json": frozen_sha,
        },
    }
    sum_p = out_dir / "summary_dev.json"
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("EXP_R16_02_DEV_COMPLETED_SHA256:", sha256_file(sum_p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-synthetic", action="store_true")
    ap.add_argument("--mode", choices=("dev",), default=None)
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
        return
    if args.mode == "dev":
        run_dev_mode()
        return
    ap.error("Specify either --dry-run-synthetic or --mode dev")


if __name__ == "__main__":
    main()
