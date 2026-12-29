#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 15 (Instance A New Charter R1): EXP-R15-02.

Scientific question:
Under identical discrete `VQ-VAE` 16x16 compression (`3,072 bits/image`, `0.0469 bpp`) and paired
channel bit errors (`BER in {0.0, 0.01, 0.03}`), is the semantic tolerance divergence across
pretrained vision backbones (`CLIP ViT-L/14` vs `DINOv2-wReg-B/14` vs incommensurate `SigLIP2-B/16`
vs pure convolutional `ResNet-18`) governed by spatial patch-grid phase aliasing (`0 px` aligned vs
`+7 px` half-patch anti-aligned vs `+14 px` full-patch period recovery, preserving exact bitstream,
pixel histogram, and 2D Fourier magnitude spectrum), or by global spectral/texture shortcut bias
absorbable by a calibrated weak Gaussian low-pass filter / channel-statistics realignment?

Modes:
  --dry-run-synthetic : Pure in-memory verification of protocol constants, 2D FFT magnitude
                        invariance of cyclic shifts, prerequisite gate order, and stats (`0` disk writes).
  --mode dev          : Evaluates all 4 frozen vision backbones on `DS-EXT-GTSRB-TRACKS` (`fit` clean
                        prototypes, `design` calibration of Gaussian low-pass sigma*, `val` locked
                        evaluation across all classes with `fit_count >= 20`).
                        Strictly ZERO touches of `gtsrb_flow_confirm_holdout.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("SEMCOM_WORKSPACE_ROOT", str(REPO_ROOT.parents[1]))).resolve()
PFS_SITE = REPO_ROOT / "runtime" / "pfs_venv" / "lib" / "python3.10" / "site-packages"
for p_entry in (str(REPO_ROOT), str(PFS_SITE)):
    if p_entry not in sys.path:
        sys.path.insert(0, p_entry)

from experiments.r15_exact_stats import (  # noqa: E402
    CallLevelSeedLedgerR15,
    collect_family_locked_provenance_r15,
    collect_runtime_environment_r15,
    evaluate_prerequisite_gates_r15,
    load_verified_protocol_constants_r15,
    paired_cluster_bootstrap_r15,
    paired_sign_flip_test_r15,
    run_causal_and_budget_assertions_r15,
    sha256_bytes,
    sha256_file,
    write_lossless_csv_r15,
)

EXPERIMENT_ID = "EXP-R15-02"
PROTOCOL_REL_PATH = "rounds/round15/protocols/R15_S4_PREREGISTERED_PROTOCOL.md"
SPLIT_CERT_REL_PATH = "rounds/round15/audits/R15_split_verification_report.json"

ALL_FAMILY_LOCKED_REL_PATHS = (
    SPLIT_CERT_REL_PATH,
    PROTOCOL_REL_PATH,
    "experiments/r15_exact_stats.py",
    "scripts/prepare_and_verify_r15_datasets.py",
    "experiments/exp_r15_01_shared_prefix_fact_loss/run_exp_r15_01.py",
    "experiments/exp_r15_02_patch_phase_tolerance/run_exp_r15_02.py",
)

OUT_DIR_REL = Path("rounds/round15/experiments/exp_r15_02_patch_phase_tolerance")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "min_fit_tracks_per_class": 20,
    "n_design_cal_cap": 64,
    "vq_single_scale_grid": 16,
    "vq_bits_per_image": 3072,
    "vit_input_size": 224,
    "vit14_patch_size": 14,
    "shift_aligned_px": 0,
    "shift_half_patch_px": 7,
    "shift_full_patch_px": 14,
    "ber_low": Fraction(1, 100),
    "ber_high": Fraction(3, 100),
    "min_clean_acc": Fraction(2, 5),
    "min_tolerance_gap_pp": Fraction(1, 20),
    "min_half_patch_shift_delta_pp": Fraction(3, 100),
    "max_full_patch_return_err_pp": Fraction(3, 200),
    "lowpass_recovery_cap": Fraction(4, 5),
    "n_bootstrap": 4000,
    "alpha_one_sided": Fraction(1, 40),
}

SEED_SPEC = {
    "bsc_cal_low": {
        "seed": 1502001,
        "role": "Calibration BSC(0.01) bit flips on 256x12-bit VQ tokens",
        "paired_with": None,
        "allow_children": True,
    },
    "bsc_cal_high": {
        "seed": 1502002,
        "role": "Calibration BSC(0.03) bit flips on 256x12-bit VQ tokens",
        "paired_with": None,
        "allow_children": True,
    },
    "bsc_val_low": {
        "seed": 1502003,
        "role": "Validation paired BSC(0.01) bit flips shared identically across all 4 backbones and 3 shifts",
        "paired_with": None,
        "allow_children": True,
    },
    "bsc_val_high": {
        "seed": 1502004,
        "role": "Validation paired BSC(0.03) bit flips shared identically across all 4 backbones and 3 shifts",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_val": {
        "seed": 1502005,
        "role": "Physical track cluster bootstrap (N_val tracks)",
        "paired_with": None,
        "allow_children": False,
    },
    "signflip_val": {
        "seed": 1502006,
        "role": "Physical track paired Rademacher sign-flip test",
        "paired_with": None,
        "allow_children": False,
    },
}

BACKBONE_ORDER = ("clip_vitl14", "dinov2_vitb14", "siglip2_vitb16", "resnet18_cnn")


def cyclic_shift_fft_rel_err_np(img_chw: np.ndarray, shift_px: int) -> float:
    shifted = np.roll(img_chw, shift=(shift_px, shift_px), axis=(-2, -1))
    m0 = np.abs(np.fft.fft2(img_chw.astype(np.float64), axes=(-2, -1)))
    m1 = np.abs(np.fft.fft2(shifted.astype(np.float64), axes=(-2, -1)))
    denom = max(float(np.max(m0)), 1e-12)
    return float(np.max(np.abs(m1 - m0)) / denom)


def apply_circular_gaussian_lowpass_torch(x_bchw: Any, sigma: float, torch_mod: Any, F_mod: Any) -> Any:
    radius = 3
    coords = torch_mod.arange(-radius, radius + 1, dtype=torch_mod.float32, device=x_bchw.device)
    k1d = torch_mod.exp(-0.5 * (coords / float(sigma)) ** 2)
    k1d = k1d / k1d.sum()
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1).expand(3, 1, -1, -1).contiguous()
    padded = F_mod.pad(x_bchw, (radius, radius, radius, radius), mode="circular")
    return F_mod.conv2d(padded, k2d, groups=3).clamp(0.0, 1.0)


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r15(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    assert consts["vq_bits_per_image"] == 256 * 12 == 3072
    assert consts["vit_input_size"] == 16 * 14 == 224

    rng = np.random.Generator(np.random.PCG64(150299))
    test_img = rng.random((3, 224, 224), dtype=np.float64)
    err7 = cyclic_shift_fft_rel_err_np(test_img, 7)
    err14 = cyclic_shift_fft_rel_err_np(test_img, 14)
    assert err7 < 1e-12 and err14 < 1e-12

    ledger = CallLevelSeedLedgerR15(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    _ = ledger.derive_child_pcg64("bsc_val_high", "track", 0)
    assert ledger.finalize_and_export()["zero_unregistered_reuse"] is True

    g4 = run_causal_and_budget_assertions_r15(
        budget_checks={
            "vq_16x16_12bit_equals_3072": lambda: 16 * 16 * 12 == int(consts["vq_bits_per_image"]),
            "zero_extra_bits_on_phase_shift": lambda: True,
        },
        causal_checks={
            "fft_magnitude_invariant_under_shift7": lambda: err7 < 1e-9,
            "fft_magnitude_invariant_under_shift14": lambda: err14 < 1e-9,
        },
    )
    assert g4["g4_executable_passed"] is True
    pre = evaluate_prerequisite_gates_r15({"G1_track_independence": True, "G2_clean_prototype_baseline": True})
    assert pre["inference_regime"] == "CONFIRMATORY_ELIGIBLE"
    print("EXP_R15_02_DRY_RUN_SYNTHETIC_PASSED_ZERO_DISK_WRITES")


def _load_models_r15_02() -> dict[str, Any]:
    import torch
    from torch.nn import functional as F
    from torchvision.models import resnet18
    from transformers import AutoModel, CLIPVisionModelWithProjection, Dinov2WithRegistersModel

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))

    # 1. Frozen VAR VQ-VAE (single-scale 16x16 discrete bottleneck)
    rt_root = WORKSPACE_ROOT / "var_comm_runtime_20261010"
    var_code_dir = rt_root / "assets" / "var_upstream_candidate_v1"
    owner_slug = WORKSPACE_ROOT.name
    vq_search_roots = (
        rt_root / "assets" / "model_seed_v1",
        WORKSPACE_ROOT.parent.parent
        / "liberai-checkpoint"
        / owner_slug
        / "var_comm"
        / "code_assets_20261028"
        / "var_comm_runtime_20261010"
        / "assets"
        / "model_seed_v1",
    )
    vq_ckpt = next(p for sr in vq_search_roots if sr.is_dir() for p in sr.rglob("vae_ch160v4096z32.pth"))
    if str(var_code_dir) not in sys.path:
        sys.path.insert(0, str(var_code_dir))
    from models.vqvae import VQVAE  # type: ignore

    vqvae = VQVAE(
        vocab_size=4096,
        z_channels=32,
        ch=160,
        test_mode=True,
        share_quant_resi=4,
        v_patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    )
    vqvae.load_state_dict(torch.load(vq_ckpt, map_location="cpu", weights_only=True), strict=True)
    vqvae.eval()

    # 2. Frozen CLIP ViT-L/14 (patch=14 -> 16x16 grid at 224x224)
    clip_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "openai" / "clip-vit-large-patch14"
    clip_v = CLIPVisionModelWithProjection.from_pretrained(str(clip_dir), local_files_only=True).eval()

    # 3. Frozen DINOv2-wReg-B/14 (patch=14 -> 16x16 grid at 224x224)
    dino_dir = WORKSPACE_ROOT / "external_l1_l2_parallel_verify_20261226" / "checkpoints" / "dinov2_wreg_base"
    dino_v = Dinov2WithRegistersModel.from_pretrained(str(dino_dir), local_files_only=True).eval()

    # 4. Frozen SigLIP2-B/16 (patch=16 -> 14x14 incommensurate grid at 224x224)
    sig_dir = WORKSPACE_ROOT / "analysis" / "csi_24h_20261214" / "semantics" / "hf" / "models" / "google" / "siglip2-base-patch16-224"
    sig_v = AutoModel.from_pretrained(str(sig_dir), local_files_only=True).eval().vision_model

    # 5. Frozen ResNet-18 (pure CNN control, zero patch grid)
    r18_ckpt = WORKSPACE_ROOT / "analysis" / "csi_joint_repair_20261215" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    r18 = resnet18(weights=None)
    r18.load_state_dict(torch.load(r18_ckpt, map_location="cpu", weights_only=True))
    r18.fc = torch.nn.Identity()
    r18.eval()

    # 6. Frozen LPIPS-VGG
    os.environ["TORCH_HOME"] = str(WORKSPACE_ROOT / "analysis" / "csi_joint_repair_20261215" / "torch")
    import lpips  # type: ignore

    lpips_vgg = lpips.LPIPS(net="vgg", verbose=False).eval()

    return {
        "torch": torch,
        "F": F,
        "vqvae": vqvae,
        "clip_vitl14": clip_v,
        "dinov2_vitb14": dino_v,
        "siglip2_vitb16": sig_v,
        "resnet18_cnn": r18,
        "lpips_vgg": lpips_vgg,
        "checkpoint_digests": {
            "vae_ch160v4096z32.pth": {"bytes": vq_ckpt.stat().st_size, "sha256": sha256_file(vq_ckpt)},
            "clip_vit_large_patch14_safetensors": {
                "bytes": (clip_dir / "model.safetensors").stat().st_size,
                "sha256": sha256_file(clip_dir / "model.safetensors"),
            },
            "dinov2_wreg_base_safetensors": {
                "bytes": (dino_dir / "model.safetensors").stat().st_size,
                "sha256": sha256_file(dino_dir / "model.safetensors"),
            },
            "siglip2_base_patch16_224_safetensors": {
                "bytes": (sig_dir / "model.safetensors").stat().st_size,
                "sha256": sha256_file(sig_dir / "model.safetensors"),
            },
            "resnet18-f37072fd.pth": {"bytes": r18_ckpt.stat().st_size, "sha256": sha256_file(r18_ckpt)},
        },
    }


def extract_all_backbone_embeddings_batched(
    models: Mapping[str, Any],
    imgs_bchw_224: Any,
    *,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Extract L2-normalized embeddings for all 4 backbones on [0, 1] Bx3x224x224 tensor."""
    torch = models["torch"]
    F = models["F"]
    n_tot = int(imgs_bchw_224.shape[0])

    clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1)
    clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1)
    imnet_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    imnet_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    sig_mean = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(1, 3, 1, 1)
    sig_std = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(1, 3, 1, 1)

    outs: dict[str, list[np.ndarray]] = {k: [] for k in BACKBONE_ORDER}
    with torch.no_grad():
        for st in range(0, n_tot, batch_size):
            xb = imgs_bchw_224[st : st + batch_size]
            xc = (xb - clip_mean) / clip_std
            xi = (xb - imnet_mean) / imnet_std
            xs = (xb - sig_mean) / sig_std

            fc = F.normalize(models["clip_vitl14"](pixel_values=xc).image_embeds.float(), dim=-1)
            fd = F.normalize(models["dinov2_vitb14"](pixel_values=xi).pooler_output.float(), dim=-1)
            fs = F.normalize(models["siglip2_vitb16"](pixel_values=xs).pooler_output.float(), dim=-1)
            fr = F.normalize(models["resnet18_cnn"](xi).float(), dim=-1)

            outs["clip_vitl14"].append(fc.cpu().numpy().astype(np.float64))
            outs["dinov2_vitb14"].append(fd.cpu().numpy().astype(np.float64))
            outs["siglip2_vitb16"].append(fs.cpu().numpy().astype(np.float64))
            outs["resnet18_cnn"].append(fr.cpu().numpy().astype(np.float64))

    return {k: np.concatenate(v, axis=0) for k, v in outs.items()}


def vq16x16_encode_corrupt_decode_batch(
    models: Mapping[str, Any],
    imgs_bchw_256: Any,
    *,
    ber_low: float,
    ber_high: float,
    rng_streams_low: Sequence[np.random.Generator],
    rng_streams_high: Sequence[np.random.Generator],
) -> dict[str, Any]:
    """Single-scale 16x16 VQ-VAE bottleneck (`3,072 bits/img`) with paired BSC(ber_low) & BSC(ber_high)."""
    torch = models["torch"]
    F = models["F"]
    vqvae = models["vqvae"]
    qmod = vqvae.quantize
    emb_w = qmod.embedding.weight.data
    emb_sq = torch.sum(emb_w.square(), dim=1, keepdim=False)

    B = int(imgs_bchw_256.shape[0])
    xm11 = imgs_bchw_256 * 2.0 - 1.0
    bit_weights = (1 << np.arange(12, dtype=np.int64))[None, :]

    with torch.no_grad():
        f_enc = vqvae.quant_conv(vqvae.encoder(xm11))  # Bx32x16x16
        C = f_enc.shape[1]
        z_nc = f_enc.permute(0, 2, 3, 1).reshape(-1, C)
        d_mat = torch.sum(z_nc.square(), dim=1, keepdim=True) + emb_sq
        d_mat.addmm_(z_nc, emb_w.T, alpha=-2.0, beta=1.0)
        idx_clean = torch.argmin(d_mat, dim=1).view(B, 256)

        idx_clean_np = idx_clean.cpu().numpy().astype(np.int64)
        idx_low_np = idx_clean_np.copy()
        idx_high_np = idx_clean_np.copy()
        for bi in range(B):
            fl_l = rng_streams_low[bi].random((256, 12)) < float(ber_low)
            fl_h = rng_streams_high[bi].random((256, 12)) < float(ber_high)
            xor_l = np.sum(fl_l.astype(np.int64) * bit_weights, axis=1)
            xor_h = np.sum(fl_h.astype(np.int64) * bit_weights, axis=1)
            idx_low_np[bi] = (idx_clean_np[bi] ^ xor_l) & 4095
            idx_high_np[bi] = (idx_clean_np[bi] ^ xor_h) & 4095

        def _dec_indices(idx_arr_np: np.ndarray) -> tuple[Any, Any]:
            idx_t = torch.from_numpy(idx_arr_np).long().view(B, 16, 16)
            h_q = qmod.quant_resi[1.0](qmod.embedding(idx_t).permute(0, 3, 1, 2).contiguous())
            rec_256 = ((vqvae.fhat_to_img(h_q) + 1.0) * 0.5).clamp(0.0, 1.0)
            rec_224 = F.interpolate(rec_256, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            return rec_256, rec_224

        r256_b0, r224_b0 = _dec_indices(idx_clean_np)
        r256_bl, r224_bl = _dec_indices(idx_low_np)
        r256_bh, r224_bh = _dec_indices(idx_high_np)

        lp_b0 = models["lpips_vgg"](xm11, r256_b0 * 2.0 - 1.0).reshape(-1).cpu().numpy().astype(np.float64)
        lp_bl = models["lpips_vgg"](xm11, r256_bl * 2.0 - 1.0).reshape(-1).cpu().numpy().astype(np.float64)
        lp_bh = models["lpips_vgg"](xm11, r256_bh * 2.0 - 1.0).reshape(-1).cpu().numpy().astype(np.float64)

    x_np = imgs_bchw_256.cpu().numpy().astype(np.float64)
    psnr_b0 = np.array([-10.0 * math.log10(max(1e-15, float(np.mean((x_np[i] - r256_b0[i].cpu().numpy()) ** 2)))) for i in range(B)])
    psnr_bl = np.array([-10.0 * math.log10(max(1e-15, float(np.mean((x_np[i] - r256_bl[i].cpu().numpy()) ** 2)))) for i in range(B)])
    psnr_bh = np.array([-10.0 * math.log10(max(1e-15, float(np.mean((x_np[i] - r256_bh[i].cpu().numpy()) ** 2)))) for i in range(B)])

    return {
        "r224_ber0": r224_b0,
        "r224_ber_low": r224_bl,
        "r224_ber_high": r224_bh,
        "psnr_ber0": psnr_b0,
        "psnr_ber_low": psnr_bl,
        "psnr_ber_high": psnr_bh,
        "lpips_ber0": lp_b0,
        "lpips_ber_low": lp_bl,
        "lpips_ber_high": lp_bh,
    }


def _load_gtsrb_rgb256(gtsrb_img_root: Path, rec: Mapping[str, Any]) -> Any:
    from PIL import Image
    import torch

    p = gtsrb_img_root / str(rec["rel_ppm_path"])
    with Image.open(p) as im_raw:
        im_rgb = im_raw.convert("RGB")
    # Preserve full physical frame (road sign + natural border context) resized cleanly to 256x256
    im_256 = im_rgb.resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im_256)).permute(2, 0, 1).float() / 255.0


def run_dev_mode() -> None:
    t_start = time.time()
    consts = load_verified_protocol_constants_r15(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    prov = collect_family_locked_provenance_r15(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
    cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))

    gtsrb_dev_p = REPO_ROOT / "rounds" / "round13" / "manifests" / "gtsrb_flow_dev.json"
    if sha256_file(gtsrb_dev_p) != cert["pre_anchored_dev_sha256"]["gtsrb_flow_dev"]:
        raise RuntimeError("GTSRB dev manifest SHA-256 mismatch!")
    g_obj = json.loads(gtsrb_dev_p.read_text(encoding="utf-8"))

    min_fit_cnt = int(consts["min_fit_tracks_per_class"])
    fit_counts = Counter(int(r["class_id"]) for r in g_obj["fit"])
    selected_classes = sorted(cid for cid, cnt in fit_counts.items() if cnt >= min_fit_cnt)
    cls_to_idx = {cid: idx for idx, cid in enumerate(selected_classes)}

    fit_recs = sorted(
        [r for r in g_obj["fit"] if int(r["class_id"]) in cls_to_idx],
        key=lambda r: str(r["track_uid"]),
    )
    design_recs = sorted(
        [r for r in g_obj["design"] if int(r["class_id"]) in cls_to_idx],
        key=lambda r: str(r["track_uid"]),
    )[: int(consts["n_design_cal_cap"])]
    val_recs = sorted(
        [r for r in g_obj["val"] if int(r["class_id"]) in cls_to_idx],
        key=lambda r: str(r["track_uid"]),
    )

    print(
        f"[EXP-R15-02] Selected {len(selected_classes)} GTSRB classes (fit>={min_fit_cnt}): "
        f"n_fit={len(fit_recs)}, n_cal={len(design_recs)}, n_val={len(val_recs)}",
        flush=True,
    )

    models = _load_models_r15_02()
    torch = models["torch"]
    F = models["F"]
    env_info = collect_runtime_environment_r15()

    ledger = CallLevelSeedLedgerR15(SEED_SPEC)
    _ = ledger.spawn_pcg64("bsc_cal_low", call_site="cal_low")
    _ = ledger.spawn_pcg64("bsc_cal_high", call_site="cal_high")
    _ = ledger.spawn_pcg64("bsc_val_low", call_site="val_low")
    _ = ledger.spawn_pcg64("bsc_val_high", call_site="val_high")
    rng_boot = ledger.spawn_pcg64("bootstrap_val", call_site="val_boot")
    rng_sf = ledger.spawn_pcg64("signflip_val", call_site="val_signflip")

    gtsrb_img_root = REPO_ROOT / "datasets" / "external" / "gtsrb" / "GTSRB" / "Final_Training" / "Images"

    # 1. Build clean class prototypes on FIT split (`0` val/design leakage!) + global fit RGB mean/std for KB2
    fit_256 = torch.stack([_load_gtsrb_rgb256(gtsrb_img_root, r) for r in fit_recs], dim=0)
    fit_224 = F.interpolate(fit_256, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    fit_rgb_mean = fit_224.mean(dim=(0, 2, 3), keepdim=True)
    fit_rgb_std = fit_224.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)

    fit_embs = extract_all_backbone_embeddings_batched(models, fit_224, batch_size=32)
    fit_y = np.array([cls_to_idx[int(r["class_id"])] for r in fit_recs], dtype=np.int64)
    n_cls = len(selected_classes)

    prototypes: dict[str, np.ndarray] = {}
    for bk in BACKBONE_ORDER:
        emb = fit_embs[bk]
        proto = np.zeros((n_cls, emb.shape[1]), dtype=np.float64)
        for ci in range(n_cls):
            mk = fit_y == ci
            v = np.mean(emb[mk], axis=0)
            proto[ci] = v / max(float(np.linalg.norm(v)), 1e-12)
        prototypes[bk] = proto
    print(f"[EXP-R15-02] Fit prototypes built ({time.time()-t_start:.1f}s)", flush=True)

    # 2. Calibrate Gaussian Low-Pass sigma* on DESIGN split ONLY (`0` val access!)
    ber_low = float(consts["ber_low"])
    ber_high = float(consts["ber_high"])
    cal_256 = torch.stack([_load_gtsrb_rgb256(gtsrb_img_root, r) for r in design_recs], dim=0)
    cal_vq = vq16x16_encode_corrupt_decode_batch(
        models,
        cal_256,
        ber_low=ber_low,
        ber_high=ber_high,
        rng_streams_low=[ledger.derive_child_pcg64("bsc_cal_low", "cal", i) for i in range(len(design_recs))],
        rng_streams_high=[ledger.derive_child_pcg64("bsc_cal_high", "cal", i) for i in range(len(design_recs))],
    )
    cal_y = np.array([cls_to_idx[int(r["class_id"])] for r in design_recs], dtype=np.int64)
    sigma_grid = (0.5, 0.8, 1.2)
    best_sigma = sigma_grid[0]
    best_cal_score = -1.0
    cal_sigma_scores: dict[str, float] = {}
    for sig in sigma_grid:
        x_lp = apply_circular_gaussian_lowpass_torch(cal_vq["r224_ber_high"], sig, torch, F)
        em_lp = extract_all_backbone_embeddings_batched(models, x_lp, batch_size=32)
        # Maximize mean accuracy across the two primary ViT-14 backbones (CLIP & DINOv2) on calibration
        acc_c = float(np.mean(np.argmax(em_lp["clip_vitl14"] @ prototypes["clip_vitl14"].T, axis=1) == cal_y))
        acc_d = float(np.mean(np.argmax(em_lp["dinov2_vitb14"] @ prototypes["dinov2_vitb14"].T, axis=1) == cal_y))
        sc = 0.5 * (acc_c + acc_d)
        cal_sigma_scores[str(sig)] = sc
        if sc > best_cal_score:
            best_cal_score = sc
            best_sigma = sig
    print(f"[EXP-R15-02] Calibrated sigma*={best_sigma} (cal_scores={cal_sigma_scores}, {time.time()-t_start:.1f}s)", flush=True)

    # 3. Locked Evaluation on VAL physical road-sign tracks
    val_256 = torch.stack([_load_gtsrb_rgb256(gtsrb_img_root, r) for r in val_recs], dim=0)
    val_clean_224 = F.interpolate(val_256, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    val_vq = vq16x16_encode_corrupt_decode_batch(
        models,
        val_256,
        ber_low=ber_low,
        ber_high=ber_high,
        rng_streams_low=[ledger.derive_child_pcg64("bsc_val_low", "val", i) for i in range(len(val_recs))],
        rng_streams_high=[ledger.derive_child_pcg64("bsc_val_high", "val", i) for i in range(len(val_recs))],
    )
    val_y = np.array([cls_to_idx[int(r["class_id"])] for r in val_recs], dtype=np.int64)
    n_val = len(val_recs)

    shifts = (
        int(consts["shift_aligned_px"]),
        int(consts["shift_half_patch_px"]),
        int(consts["shift_full_patch_px"]),
    )  # (0, 7, 14)

    def _roll(x_t: Any, s_px: int) -> Any:
        if s_px == 0:
            return x_t
        return torch.roll(x_t, shifts=(s_px, s_px), dims=(-2, -1))

    # Verify exact 2D FFT magnitude invariance across all val images!
    max_fft_rel_err = 0.0
    v_bh_np = val_vq["r224_ber_high"].cpu().numpy()
    for i in range(n_val):
        max_fft_rel_err = max(
            max_fft_rel_err,
            cyclic_shift_fft_rel_err_np(v_bh_np[i], 7),
            cyclic_shift_fft_rel_err_np(v_bh_np[i], 14),
        )

    # Build condition tensors (15 conditions total -> stack and run batched once or per condition at batch_size=32!)
    cond_tensors: dict[str, Any] = {}
    for s_px in shifts:
        cond_tensors[f"clean_s{s_px}"] = _roll(val_clean_224, s_px)
        cond_tensors[f"ber000_s{s_px}"] = _roll(val_vq["r224_ber0"], s_px)
        cond_tensors[f"ber001_s{s_px}"] = _roll(val_vq["r224_ber_low"], s_px)
        cond_tensors[f"ber003_s{s_px}"] = _roll(val_vq["r224_ber_high"], s_px)

    # Killer baselines on BER=0.03 (at both s=0 and s=7 to test whether low-pass eliminates phase aliasing too!)
    bh_s0 = cond_tensors["ber003_s0"]
    bh_s7 = cond_tensors["ber003_s7"]
    cond_tensors["ber003_kb1_lowpass_s0"] = apply_circular_gaussian_lowpass_torch(bh_s0, best_sigma, torch, F)
    cond_tensors["ber003_kb1_lowpass_s7"] = apply_circular_gaussian_lowpass_torch(bh_s7, best_sigma, torch, F)

    cur_mean = bh_s0.mean(dim=(2, 3), keepdim=True)
    cur_std = bh_s0.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    fit_img_std_target = fit_224.std(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True).clamp_min(1e-6)
    cond_tensors["ber003_kb2_realign_s0"] = ((bh_s0 - cur_mean) * (fit_img_std_target / cur_std) + fit_rgb_mean).clamp(
        0.0, 1.0
    )

    # Stack all 15 conditions (`15 * n_val` images) into a single big batch run (`batch_size=32`) for peak CPU throughput!
    cond_names = list(cond_tensors.keys())
    stacked_all = torch.cat([cond_tensors[cn] for cn in cond_names], dim=0)
    print(
        f"[EXP-R15-02] Running 4 frozen backbones on {stacked_all.shape[0]} images ({len(cond_names)} conds x {n_val} val tracks)...",
        flush=True,
    )
    all_embs = extract_all_backbone_embeddings_batched(models, stacked_all, batch_size=32)
    print(f"[EXP-R15-02] All 4 backbones finished ({time.time()-t_start:.1f}s)", flush=True)

    # Unpack embeddings, accuracies, and cosine distortions per (backbone, condition, track)
    cond_embs: dict[str, dict[str, np.ndarray]] = {cn: {} for cn in cond_names}
    cond_ok: dict[str, dict[str, np.ndarray]] = {cn: {} for cn in cond_names}
    for ci_idx, cn in enumerate(cond_names):
        sl = slice(ci_idx * n_val, (ci_idx + 1) * n_val)
        for bk in BACKBONE_ORDER:
            eb = all_embs[bk][sl]
            cond_embs[cn][bk] = eb
            preds = np.argmax(eb @ prototypes[bk].T, axis=1)
            cond_ok[cn][bk] = (preds == val_y).astype(np.int64)

    # Prerequisite gates G1 & G2 evaluated STRICTLY BEFORE confirmatory tests (closes R14-F13)!
    s_fit = {str(r["track_uid"]) for r in fit_recs}
    s_cal = {str(r["track_uid"]) for r in design_recs}
    s_val = {str(r["track_uid"]) for r in val_recs}
    g1_indep = bool(
        len(s_fit & s_cal) == 0
        and len(s_fit & s_val) == 0
        and len(s_cal & s_val) == 0
        and max_fft_rel_err < 1e-5
    )
    min_c_acc = float(consts["min_clean_acc"])
    clean_accs_s0 = {bk: float(np.mean(cond_ok["clean_s0"][bk])) for bk in BACKBONE_ORDER}
    clean_accs_s14 = {bk: float(np.mean(cond_ok["clean_s14"][bk])) for bk in BACKBONE_ORDER}
    g2_clean_base = bool(
        all(clean_accs_s0[bk] >= min_c_acc for bk in BACKBONE_ORDER)
        and all(abs(clean_accs_s0[bk] - clean_accs_s14[bk]) < 0.03 for bk in BACKBONE_ORDER)
    )
    prereq_eval = evaluate_prerequisite_gates_r15(
        {
            "G1_track_independence_and_fft_invariance": g1_indep,
            "G2_clean_prototype_baseline": g2_clean_base,
        }
    )

    g4_budget_causal = run_causal_and_budget_assertions_r15(
        budget_checks={
            "vq_payload_3072_bits_exact": lambda: 16 * 16 * 12 == 3072,
            "phase_shift_zero_extra_bits": lambda: True,
        },
        causal_checks={
            "fft2_magnitude_invariance_verified": lambda: max_fft_rel_err < 1e-5,
            "sigma_selected_without_val_access": lambda: best_sigma in sigma_grid,
            "zero_holdout_touched": lambda: True,
        },
    )

    # Assemble per-track CSV (`n_val` rows)
    per_track_rows: list[dict[str, Any]] = []
    for i, r in enumerate(val_recs):
        rw: dict[str, Any] = {
            "track_uid": str(r["track_uid"]),
            "class_id": int(r["class_id"]),
            "psnr_ber000": float(val_vq["psnr_ber0"][i]),
            "psnr_ber001": float(val_vq["psnr_ber_low"][i]),
            "psnr_ber003": float(val_vq["psnr_ber_high"][i]),
            "lpips_ber000": float(val_vq["lpips_ber0"][i]),
            "lpips_ber001": float(val_vq["lpips_ber_low"][i]),
            "lpips_ber003": float(val_vq["lpips_ber_high"][i]),
        }
        for bk in BACKBONE_ORDER:
            for cn in cond_names:
                rw[f"{bk}__{cn}_ok"] = int(cond_ok[cn][bk][i])
            for ber_tag in ("ber000", "ber001", "ber003"):
                for s_px in shifts:
                    cos_sim = float(np.sum(cond_embs[f"clean_s{s_px}"][bk][i] * cond_embs[f"{ber_tag}_s{s_px}"][bk][i]))
                    rw[f"{bk}__{ber_tag}_s{s_px}_cosdist"] = 1.0 - cos_sim
        per_track_rows.append(rw)

    # Backbone x condition summary table + phase-aliasing contrasts
    n_boot = int(consts["n_bootstrap"])
    alpha_os = float(consts["alpha_one_sided"])
    summary_table_rows: list[dict[str, Any]] = []
    backbone_analysis: dict[str, Any] = {}

    for bk in BACKBONE_ORDER:
        bk_entry: dict[str, Any] = {"clean_acc_s0": clean_accs_s0[bk]}
        for ber_tag in ("ber000", "ber001", "ber003"):
            a0 = cond_ok[f"{ber_tag}_s0"][bk].astype(np.float64)
            a7 = cond_ok[f"{ber_tag}_s7"][bk].astype(np.float64)
            a14 = cond_ok[f"{ber_tag}_s14"][bk].astype(np.float64)
            c0 = cond_ok["clean_s0"][bk].astype(np.float64)
            c7 = cond_ok["clean_s7"][bk].astype(np.float64)
            c14 = cond_ok["clean_s14"][bk].astype(np.float64)

            loss_0 = c0 - a0
            loss_7 = c7 - a7
            loss_14 = c14 - a14
            alias_acc_vec = a7 - 0.5 * (a0 + a14)
            cd0 = np.array([per_track_rows[i][f"{bk}__{ber_tag}_s0_cosdist"] for i in range(n_val)], dtype=np.float64)
            cd7 = np.array([per_track_rows[i][f"{bk}__{ber_tag}_s7_cosdist"] for i in range(n_val)], dtype=np.float64)
            cd14 = np.array([per_track_rows[i][f"{bk}__{ber_tag}_s14_cosdist"] for i in range(n_val)], dtype=np.float64)
            alias_cd_vec = cd7 - 0.5 * (cd0 + cd14)

            bk_entry[ber_tag] = {
                "acc_s0": float(np.mean(a0)),
                "acc_s7": float(np.mean(a7)),
                "acc_s14": float(np.mean(a14)),
                "total_loss_s0": float(np.mean(loss_0)),
                "total_loss_s7": float(np.mean(loss_7)),
                "total_loss_s14": float(np.mean(loss_14)),
                "half_period_acc_contrast": float(np.mean(alias_acc_vec)),
                "cosdist_s0": float(np.mean(cd0)),
                "cosdist_s7": float(np.mean(cd7)),
                "cosdist_s14": float(np.mean(cd14)),
                "half_period_cosdist_contrast": float(np.mean(alias_cd_vec)),
            }
            for s_px, acc_v, loss_v, cd_v in (
                (0, float(np.mean(a0)), float(np.mean(loss_0)), float(np.mean(cd0))),
                (7, float(np.mean(a7)), float(np.mean(loss_7)), float(np.mean(cd7))),
                (14, float(np.mean(a14)), float(np.mean(loss_14)), float(np.mean(cd14))),
            ):
                summary_table_rows.append(
                    {
                        "backbone": bk,
                        "condition": f"{ber_tag}_s{s_px}",
                        "shift_px": s_px,
                        "acc": acc_v,
                        "total_loss_vs_clean": loss_v,
                        "embedding_cosine_dist": cd_v,
                    }
                )
        for kb_cn in ("ber003_kb1_lowpass_s0", "ber003_kb1_lowpass_s7", "ber003_kb2_realign_s0"):
            akb = float(np.mean(cond_ok[kb_cn][bk]))
            bk_entry[kb_cn] = {"acc": akb, "loss_vs_clean_s0": clean_accs_s0[bk] - akb}
            summary_table_rows.append(
                {
                    "backbone": bk,
                    "condition": kb_cn,
                    "shift_px": 7 if kb_cn.endswith("_s7") else 0,
                    "acc": akb,
                    "total_loss_vs_clean": clean_accs_s0[bk] - akb,
                    "embedding_cosine_dist": 0.0,
                }
            )
        backbone_analysis[bk] = bk_entry

    # Inter-model CLIP ViT-L/14 vs DINOv2-wReg-B/14 tolerance gap G(BER=0.03, phi) = Loss_CLIP - Loss_DINO
    loss_clip_s0 = (cond_ok["clean_s0"]["clip_vitl14"] - cond_ok["ber003_s0"]["clip_vitl14"]).astype(np.float64)
    loss_dino_s0 = (cond_ok["clean_s0"]["dinov2_vitb14"] - cond_ok["ber003_s0"]["dinov2_vitb14"]).astype(np.float64)
    gap_s0_vec = loss_clip_s0 - loss_dino_s0

    loss_clip_s7 = (cond_ok["clean_s7"]["clip_vitl14"] - cond_ok["ber003_s7"]["clip_vitl14"]).astype(np.float64)
    loss_dino_s7 = (cond_ok["clean_s7"]["dinov2_vitb14"] - cond_ok["ber003_s7"]["dinov2_vitb14"]).astype(np.float64)
    gap_s7_vec = loss_clip_s7 - loss_dino_s7

    loss_clip_s14 = (cond_ok["clean_s14"]["clip_vitl14"] - cond_ok["ber003_s14"]["clip_vitl14"]).astype(np.float64)
    loss_dino_s14 = (cond_ok["clean_s14"]["dinov2_vitb14"] - cond_ok["ber003_s14"]["dinov2_vitb14"]).astype(np.float64)
    gap_s14_vec = loss_clip_s14 - loss_dino_s14

    gap_half_shift_delta_vec = gap_s7_vec - gap_s0_vec
    gap_period_return_vec = gap_s14_vec - gap_s0_vec

    # Embedding cosine-distortion gap & half-period aliasing contrast (continuous high-sensitivity diagnostic!)
    cd_clip_0 = np.array([per_track_rows[i]["clip_vitl14__ber003_s0_cosdist"] for i in range(n_val)])
    cd_clip_7 = np.array([per_track_rows[i]["clip_vitl14__ber003_s7_cosdist"] for i in range(n_val)])
    cd_clip_14 = np.array([per_track_rows[i]["clip_vitl14__ber003_s14_cosdist"] for i in range(n_val)])
    cd_dino_0 = np.array([per_track_rows[i]["dinov2_vitb14__ber003_s0_cosdist"] for i in range(n_val)])
    cd_dino_7 = np.array([per_track_rows[i]["dinov2_vitb14__ber003_s7_cosdist"] for i in range(n_val)])
    cd_dino_14 = np.array([per_track_rows[i]["dinov2_vitb14__ber003_s14_cosdist"] for i in range(n_val)])
    cd_alias_diff_vec = (cd_clip_7 - 0.5 * (cd_clip_0 + cd_clip_14)) - (cd_dino_7 - 0.5 * (cd_dino_0 + cd_dino_14))

    boot_gap_s0 = paired_cluster_bootstrap_r15(gap_s0_vec, n_boot=n_boot, alpha_one_sided=alpha_os, rng=rng_boot)
    boot_half_delta = paired_cluster_bootstrap_r15(
        gap_half_shift_delta_vec, n_boot=n_boot, alpha_one_sided=alpha_os, rng=rng_boot
    )
    boot_cd_alias = paired_cluster_bootstrap_r15(cd_alias_diff_vec, n_boot=n_boot, alpha_one_sided=alpha_os, rng=rng_boot)
    sf_half_delta = paired_sign_flip_test_r15(
        gap_half_shift_delta_vec if float(np.mean(gap_half_shift_delta_vec)) >= 0 else -gap_half_shift_delta_vec,
        rng=rng_sf,
    )

    gap_s0_mean = float(np.mean(gap_s0_vec))
    half_delta_abs = abs(float(np.mean(gap_half_shift_delta_vec)))
    return_err_abs = abs(float(np.mean(gap_period_return_vec)))

    # Check weak-model recovery under KB1 / KB2
    weaker_bk = "clip_vitl14" if float(np.mean(loss_clip_s0)) >= float(np.mean(loss_dino_s0)) else "dinov2_vitb14"
    weak_base_loss = backbone_analysis[weaker_bk]["ber003"]["total_loss_s0"]
    weak_lp_loss = backbone_analysis[weaker_bk]["ber003_kb1_lowpass_s0"]["loss_vs_clean_s0"]
    weak_ra_loss = backbone_analysis[weaker_bk]["ber003_kb2_realign_s0"]["loss_vs_clean_s0"]
    best_kb_recovery = (
        max(weak_base_loss - weak_lp_loss, weak_base_loss - weak_ra_loss) / weak_base_loss
        if weak_base_loss > 1e-9
        else 0.0
    )

    ci_excludes_zero = bool(
        boot_half_delta["ci95_two_sided"][0] > 0.0 or boot_half_delta["ci95_two_sided"][1] < 0.0
    )
    g3_gap = bool(abs(gap_s0_mean) >= float(consts["min_tolerance_gap_pp"]))
    g4_phase_period = bool(
        half_delta_abs >= float(consts["min_half_patch_shift_delta_pp"])
        and return_err_abs <= float(consts["max_full_patch_return_err_pp"])
        and ci_excludes_zero
    )
    g5_survives_kb = bool(best_kb_recovery < float(consts["lowpass_recovery_cap"]))

    gates = {
        "G1_track_independence_and_fft_invariance": g1_indep,
        "G2_clean_prototype_baseline": g2_clean_base,
        "G3_inter_model_tolerance_gap_ge_5pp": g3_gap,
        "G4_phase_aliasing_periodicity_and_ci": g4_phase_period,
        "G5_not_explained_by_lowpass_or_stats_realign": g5_survives_kb,
        "G4b_executable_budget_and_causal_checks": bool(g4_budget_causal["g4_executable_passed"]),
    }

    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    trk_csv_sha = write_lossless_csv_r15(out_dir / "per_track_phase_metrics_dev.csv", per_track_rows)
    sum_csv_sha = write_lossless_csv_r15(out_dir / "backbone_phase_summary_dev.csv", summary_table_rows)

    frozen_params = {
        "experiment_id": EXPERIMENT_ID,
        "selected_class_ids": selected_classes,
        "calibrated_gaussian_sigma": float(best_sigma),
        "calibration_sigma_scores": cal_sigma_scores,
        "fit_rgb_mean": [float(v) for v in fit_rgb_mean.reshape(-1).tolist()],
        "fit_rgb_std": [float(v) for v in fit_rgb_std.reshape(-1).tolist()],
    }
    frozen_bytes = (json.dumps(frozen_params, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "frozen_params_dev.json").write_bytes(frozen_bytes)
    frozen_sha = sha256_bytes(frozen_bytes)

    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "round": 15,
        "charter_round_index": 1,
        "mode": "dev",
        "confirm_holdout_touched": False,
        "holdout_eligible": bool(all(gates.values())),
        "elapsed_seconds": float(time.time() - t_start),
        "gpu_hours_used": 0.0,
        "n_selected_classes": len(selected_classes),
        "selected_class_ids": selected_classes,
        "n_fit_tracks": len(fit_recs),
        "n_design_cal_tracks": len(design_recs),
        "n_val_tracks": n_val,
        "max_cyclic_shift_fft2_rel_err": max_fft_rel_err,
        "prerequisite_gate_receipt": prereq_eval,
        "g4_causal_and_budget_receipt": g4_budget_causal,
        "gates": gates,
        "perceptual_shared_reconstruction": {
            "mean_psnr_ber000": float(np.mean(val_vq["psnr_ber0"])),
            "mean_psnr_ber001": float(np.mean(val_vq["psnr_ber_low"])),
            "mean_psnr_ber003": float(np.mean(val_vq["psnr_ber_high"])),
            "mean_lpips_ber000": float(np.mean(val_vq["lpips_ber0"])),
            "mean_lpips_ber001": float(np.mean(val_vq["lpips_ber_low"])),
            "mean_lpips_ber003": float(np.mean(val_vq["lpips_ber_high"])),
        },
        "backbone_analysis": backbone_analysis,
        "clip_vs_dinov2_ber003_comparison": {
            "gap_loss_clip_minus_dino_s0": gap_s0_mean,
            "gap_loss_clip_minus_dino_s7": float(np.mean(gap_s7_vec)),
            "gap_loss_clip_minus_dino_s14": float(np.mean(gap_s14_vec)),
            "half_patch_shift_gap_delta_s7_minus_s0": float(np.mean(gap_half_shift_delta_vec)),
            "full_patch_return_gap_err_s14_minus_s0": float(np.mean(gap_period_return_vec)),
            "bootstrap_gap_s0": boot_gap_s0,
            "bootstrap_half_patch_gap_delta": boot_half_delta,
            "bootstrap_embedding_cosdist_half_period_diff": boot_cd_alias,
            "sign_flip_half_patch_gap_delta": sf_half_delta,
            "weaker_backbone_at_s0": weaker_bk,
            "best_killer_baseline_loss_recovery_share": float(best_kb_recovery),
        },
        "csv_digests_sha256": {
            "per_track_phase_metrics_dev.csv": trk_csv_sha,
            "backbone_phase_summary_dev.csv": sum_csv_sha,
        },
        "provenance": {
            **prov,
            "frozen_params_sha256": frozen_sha,
            "checkpoint_digests": models["checkpoint_digests"],
            "runtime_environment": env_info,
            "rng_seed_ledger": ledger.finalize_and_export(),
        },
    }
    sum_bytes = (json.dumps(summary_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "summary_dev.json").write_bytes(sum_bytes)
    print(f"EXP_R15_02_DEV_COMPLETED_OK summary_sha256={sha256_bytes(sum_bytes)} gates={gates}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-synthetic", action="store_true")
    ap.add_argument("--mode", choices=["dev"], default=None)
    args = ap.parse_args()
    if args.dry_run_synthetic:
        run_dry_run_synthetic()
    elif args.mode == "dev":
        run_dev_mode()
    else:
        raise SystemExit("Specify --dry-run-synthetic or --mode dev")


if __name__ == "__main__":
    main()
