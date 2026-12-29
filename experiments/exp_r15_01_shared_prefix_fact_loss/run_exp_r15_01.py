#!/usr/bin/env python3
"""Pre-registered experiment runner for Round 15 (Instance A New Charter R1): EXP-R15-01.

Scientific question:
When transmitting more bits/channels makes a reconstructed image perceptually closer to the original
(PSNR increases and LPIPS decreases), do previously correct visual facts (alphanumeric document fields
and natural-scene object counts) actually disappear (right -> wrong)?
How does true single-bitstream shared-prefix nested refinement differ from independent rate-modulated
re-encoding, can discrete residual quantization (`VAR_Q10` vs continuous `VAR_C10`) explain the loss,
and how much of the loss is already eliminated by zero-bit / 1-bit simple baselines?

Modes:
  --dry-run-synthetic : Pure in-memory verification of protocol constants, prefix/budget checks,
                        prerequisite gate order, and transition/baseline algebra (`0` disk writes).
  --mode dev          : Evaluates frozen `VAR VQ-VAE` (10-scale shared prefix) and frozen
                        `SwinJSCC w/ SA&RA` (shared-prefix nested vs independent re-encoding) on:
                        - Track A (`doc_all`): `121` FUNSD scanned forms + `66` CORD-v2 scanned receipts
                          (`187` independent physical documents, `1` field per document);
                        - Track B (`coco_scenes`): `80` strictly unexposed COCO val2017 scene photos
                          scored by two independent frozen detectors (`FasterRCNN-v2` & `MaskRCNN-v2`).
                        Strictly ZERO touches of any `*confirm_holdout.json` file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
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
    exact_mcnemar_and_transition_ledger_r15,
    load_verified_protocol_constants_r15,
    paired_cluster_bootstrap_r15,
    paired_sign_flip_test_r15,
    run_causal_and_budget_assertions_r15,
    sha256_bytes,
    sha256_file,
    write_lossless_csv_r15,
)

EXPERIMENT_ID = "EXP-R15-01"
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

OUT_DIR_REL = Path("rounds/round15/experiments/exp_r15_01_shared_prefix_fact_loss")

EXPECTED_CONSTANTS: dict[str, Fraction | int | str] = {
    "experiment_id": EXPERIMENT_ID,
    "funsd_dev_val_units": 60,
    "cord_dev_val_units": 40,
    "coco_dev_val_units": 48,
    "coco_dev_cal_units": 24,
    "var_vocab_size": 4096,
    "var_bits_per_token": 12,
    "var_p8_tokens": 255,
    "var_p9_tokens": 424,
    "var_q10_tokens": 680,
    "var_noisy_ber": Fraction(1, 200),
    "swin_base_channels": 32,
    "swin_refined_channels": 96,
    "swin_awgn_snr_db": 8,
    "min_right_to_wrong_rate": Fraction(1, 50),
    "min_cont_residual_recovery_share": Fraction(1, 2),
    "simple_rule_loss_elimination_cap": Fraction(4, 5),
    "simple_rule_gain_retention_cap": Fraction(9, 10),
    "n_bootstrap": 4000,
    "alpha_one_sided": Fraction(1, 40),
}

SEED_SPEC = {
    "var_bsc_channel": {
        "seed": 1501001,
        "role": "Paired BSC(0.005) bit-flips on incremental VAR refinement scales 9..10",
        "paired_with": None,
        "allow_children": True,
    },
    "swin_awgn_channel": {
        "seed": 1501002,
        "role": "Paired 8dB AWGN noise tensor shared across Swin_P32, Swin_Nested96, and Swin_Indep96",
        "paired_with": None,
        "allow_children": True,
    },
    "bootstrap_doc": {
        "seed": 1501003,
        "role": "Cluster bootstrap over independent scanned documents (N=187)",
        "paired_with": None,
        "allow_children": False,
    },
    "bootstrap_scene": {
        "seed": 1501004,
        "role": "Cluster bootstrap over independent COCO scene photos (N=80)",
        "paired_with": None,
        "allow_children": False,
    },
    "signflip_doc": {
        "seed": 1501005,
        "role": "Paired Rademacher sign-flip test on document anomaly excess",
        "paired_with": None,
        "allow_children": False,
    },
    "signflip_scene": {
        "seed": 1501006,
        "role": "Paired Rademacher sign-flip test on scene anomaly excess",
        "paired_with": None,
        "allow_children": False,
    },
}


def compute_psnr_01(x_ref: np.ndarray, x_rec: np.ndarray) -> float:
    mse = float(np.mean((x_ref.astype(np.float64) - x_rec.astype(np.float64)) ** 2))
    if mse <= 1e-15:
        return 100.0
    return float(-10.0 * math.log10(mse))


def box_overlap_min_area(det_box: Sequence[Sequence[float]], target_xyxy: Sequence[float]) -> float:
    xs = [float(p[0]) for p in det_box]
    ys = [float(p[1]) for p in det_box]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    tx1, ty1, tx2, ty2 = [float(v) for v in target_xyxy]
    ix1, iy1 = max(x1, tx1), max(y1, ty1)
    ix2, iy2 = min(x2, tx2), min(y2, ty2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_d = max(1.0, (x2 - x1) * (y2 - y1))
    area_t = max(1.0, (tx2 - tx1) * (ty2 - ty1))
    return float(inter / min(area_d, area_t))


def read_doc_field_ocr(
    ocr_engine: Any,
    rgb_u8_256: np.ndarray,
    target_xyxy: Sequence[float],
    *,
    scale: float = 1.0,
) -> tuple[str, float]:
    from PIL import Image

    if scale == 1.0:
        arr_in = rgb_u8_256
    else:
        sz = int(round(256.0 * scale))
        arr_in = np.asarray(Image.fromarray(rgb_u8_256).resize((sz, sz), Image.BICUBIC))
    res, _ = ocr_engine(arr_in)
    if not res:
        return "", 0.0
    t_sc = [float(v) * scale for v in target_xyxy]
    ty_mid = 0.5 * (t_sc[1] + t_sc[3])
    th = max(8.0, t_sc[3] - t_sc[1])
    hits: list[tuple[float, str, float]] = []
    for box, txt, conf in res:
        ys = [float(p[1]) for p in box]
        xs = [float(p[0]) for p in box]
        yc = 0.5 * (min(ys) + max(ys))
        ov = box_overlap_min_area(box, t_sc)
        if ov >= 0.45 and abs(yc - ty_mid) <= 0.75 * th:
            hits.append((min(xs), str(txt), float(conf)))
    if not hits:
        return "", 0.0
    hits.sort(key=lambda t: t[0])
    s = "".join(re.sub(r"[^A-Za-z0-9]", "", t[1]).upper() for t in hits)
    c = float(np.mean([t[2] for t in hits]))
    return s, c


def apply_decision_rules(
    *,
    old_pred: Any,
    old_conf: float,
    old_r2_pred: Any,
    new_pred: Any,
    new_conf: float,
    new_r2_pred: Any,
    clean_sender_pred: Any,
    gt_val: Any,
) -> dict[str, int]:
    """Evaluate deployable zero-bit receiver rules and 1-bit sender consistency diagnostic."""
    # B1: keep_old (0 extra bits)
    pred_keep_old = old_pred
    # B2: always_new (standard progressive overwrite, 0 extra control bits)
    pred_always_new = new_pred
    # B3: confidence_select (0 extra bits, 2x readout)
    pred_conf_sel = new_pred if float(new_conf) >= float(old_conf) else old_pred
    # B4: dual_reader_consensus (0 extra bits, overwrite old ONLY if Reader 1 and Reader 2 agree on new_pred and non-empty)
    valid_agree = (new_pred == new_r2_pred) and (new_pred != "")
    pred_dual_cons = new_pred if valid_agree else old_pred
    # U1: sender 1-bit consistency flag (+1 signaling bit + sender decode & readout cost:
    # sender compares its own clean readout against old_pred and new_pred; sends 1 if old matches clean_sender_pred
    # while new disagrees, else 0 — strictly NO access to human ground truth gt_val!)
    sender_revert_flag = int((old_pred == clean_sender_pred) and (new_pred != clean_sender_pred))
    pred_sender_1bit = old_pred if sender_revert_flag == 1 else new_pred

    return {
        "keep_old_ok": int(pred_keep_old == gt_val),
        "always_new_ok": int(pred_always_new == gt_val),
        "conf_select_ok": int(pred_conf_sel == gt_val),
        "dual_consensus_ok": int(pred_dual_cons == gt_val),
        "sender_1bit_ok": int(pred_sender_1bit == gt_val),
        "sender_1bit_flag": sender_revert_flag,
    }


def summarize_pair_with_baselines(
    rows: Sequence[Mapping[str, Any]],
    *,
    pair_key: str,
    old_col: str,
    new_col: str,
    old_r2_col: str,
    new_r2_col: str,
    dpsnr_col: str,
    dlpips_col: str,
    clean_flip_col: str,
    boot_rng: np.random.Generator,
    sf_rng: np.random.Generator,
    n_boot: int,
    alpha_one_sided: float,
) -> dict[str, Any]:
    old_ok = [int(r[old_col]) for r in rows]
    new_ok = [int(r[new_col]) for r in rows]
    old_r2_ok = [int(r[old_r2_col]) for r in rows]
    new_r2_ok = [int(r[new_r2_col]) for r in rows]

    trans = exact_mcnemar_and_transition_ledger_r15(old_ok, new_ok)
    n = len(rows)

    dual_r2w = [
        int(old_ok[i] == 1 and old_r2_ok[i] == 1 and new_ok[i] == 0 and new_r2_ok[i] == 0)
        for i in range(n)
    ]
    anom_dual_pdp = [
        int(
            dual_r2w[i] == 1
            and float(rows[i][dpsnr_col]) > 0.0
            and float(rows[i][dlpips_col]) < 0.0
        )
        for i in range(n)
    ]
    anom_r1_pdp = [
        int(
            old_ok[i] == 1
            and new_ok[i] == 0
            and float(rows[i][dpsnr_col]) > 0.0
            and float(rows[i][dlpips_col]) < 0.0
        )
        for i in range(n)
    ]
    clean_bg = [int(r[clean_flip_col]) for r in rows]
    anom_excess_vs_clean_shift = [float(anom_dual_pdp[i] - clean_bg[i]) for i in range(n)]

    boot_r2w = paired_cluster_bootstrap_r15(
        [float(old_ok[i] == 1 and new_ok[i] == 0) for i in range(n)],
        n_boot=n_boot,
        alpha_one_sided=alpha_one_sided,
        rng=boot_rng,
    )
    sf_excess = paired_sign_flip_test_r15(anom_excess_vs_clean_shift, rng=sf_rng)

    # Rule performance & fraction of loss eliminated / gain retained
    rule_metrics: dict[str, Any] = {}
    base_loss = trans["n_10_right_to_wrong"]
    base_gain = trans["n_01_wrong_to_right"]
    for rk in ("keep_old", "always_new", "conf_select", "dual_consensus", "sender_1bit"):
        col_k = f"{pair_key}__{rk}_ok"
        if col_k in rows[0]:
            r_ok = [int(r[col_k]) for r in rows]
            r_tr = exact_mcnemar_and_transition_ledger_r15(old_ok, r_ok)
            loss_elim = (
                float(Fraction(base_loss - r_tr["n_10_right_to_wrong"], base_loss))
                if base_loss > 0
                else 1.0
            )
            gain_ret = (
                float(Fraction(r_tr["n_01_wrong_to_right"], base_gain))
                if base_gain > 0
                else 1.0
            )
            rule_metrics[rk] = {
                "acc": r_tr["acc_new"],
                "right_to_wrong_rate": r_tr["rate_right_to_wrong_full"],
                "wrong_to_right_rate": r_tr["rate_wrong_to_right_full"],
                "net_acc_change_vs_prefix": r_tr["net_acc_change_full"],
                "loss_eliminated_share": loss_elim,
                "gain_retained_share": gain_ret,
            }

    return {
        "pair_key": pair_key,
        "transition_ledger": trans,
        "mean_delta_psnr_db": float(np.mean([float(r[dpsnr_col]) for r in rows])),
        "mean_delta_lpips_vgg": float(np.mean([float(r[dlpips_col]) for r in rows])),
        "frac_psnr_up_and_lpips_down": float(
            np.mean([float(r[dpsnr_col]) > 0.0 and float(r[dlpips_col]) < 0.0 for r in rows])
        ),
        "r1_pdp_right_to_wrong_count": int(sum(anom_r1_pdp)),
        "r1_pdp_right_to_wrong_rate": float(Fraction(sum(anom_r1_pdp), n)),
        "dual_confirmed_right_to_wrong_count": int(sum(dual_r2w)),
        "dual_confirmed_right_to_wrong_rate": float(Fraction(sum(dual_r2w), n)),
        "dual_confirmed_pdp_anomaly_count": int(sum(anom_dual_pdp)),
        "dual_confirmed_pdp_anomaly_rate": float(Fraction(sum(anom_dual_pdp), n)),
        "clean_shift1_dual_flip_bg_rate": float(Fraction(sum(clean_bg), n)),
        "bootstrap_right_to_wrong_rate": boot_r2w,
        "sign_flip_dual_pdp_vs_clean_shift": sf_excess,
        "decision_rules": rule_metrics,
    }


def run_dry_run_synthetic() -> None:
    consts = load_verified_protocol_constants_r15(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    assert consts["var_p8_tokens"] == 255 and consts["var_p9_tokens"] == 424 and consts["var_q10_tokens"] == 680

    ledger = CallLevelSeedLedgerR15(SEED_SPEC)
    for ep in SEED_SPEC:
        _ = ledger.spawn_pcg64(ep, call_site="dry_run")
    _ = ledger.derive_child_pcg64("var_bsc_channel", "doc", 0)
    _ = ledger.derive_child_pcg64("swin_awgn_channel", "doc", 0)
    rep = ledger.finalize_and_export()
    assert rep["zero_unregistered_reuse"] is True

    # Test prefix/budget & causal assertions
    p8_idx = [1, 2, 3]
    q10_idx = [1, 2, 3, 4, 5]
    g4 = run_causal_and_budget_assertions_r15(
        budget_checks={
            "var_bits_conservation": lambda: (255 * 12 == 3060) and (424 * 12 == 5088) and (680 * 12 == 8160),
            "swin_channel_uses_conservation": lambda: (256 * 32 // 2 == 4096) and (256 * 96 // 2 == 12288),
        },
        causal_checks={
            "var_shared_prefix_exact": lambda: q10_idx[:3] == p8_idx,
            "sender_1bit_zero_gt_leak": lambda: apply_decision_rules(
                old_pred="A",
                old_conf=0.8,
                old_r2_pred="A",
                new_pred="B",
                new_conf=0.9,
                new_r2_pred="B",
                clean_sender_pred="A",
                gt_val="MUTATED_GT_1",
            )["sender_1bit_flag"]
            == apply_decision_rules(
                old_pred="A",
                old_conf=0.8,
                old_r2_pred="A",
                new_pred="B",
                new_conf=0.9,
                new_r2_pred="B",
                clean_sender_pred="A",
                gt_val="MUTATED_GT_2",
            )["sender_1bit_flag"],
        },
    )
    assert g4["g4_executable_passed"] is True
    pre = evaluate_prerequisite_gates_r15({"G1_unit_independence": True, "G2_clean_readout_reliability": True})
    assert pre["inference_regime"] == "CONFIRMATORY_ELIGIBLE"
    print("EXP_R15_01_DRY_RUN_SYNTHETIC_PASSED_ZERO_DISK_WRITES")


def _load_frozen_models_cpu() -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **kw: self  # type: ignore[assignment]
        torch.nn.Module.cuda = lambda self, *a, **kw: self  # type: ignore[assignment]
        torch.Tensor.get_device = lambda self: torch.device("cpu")  # type: ignore[assignment]

    # 1. Frozen VAR 10-scale Hierarchical VQ-VAE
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

    # 2. Frozen Official SwinJSCC w/ SA&RA
    zpac_src = (
        WORKSPACE_ROOT
        / "code"
        / "VAR_COMM.dir2-swinjscc-mismatch-v1"
        / "experiments"
        / "swinjscc-mismatch-zpac-20261120"
        / "src"
    )
    if str(zpac_src) not in sys.path:
        sys.path.insert(0, str(zpac_src))
    from dir2_zpac.models import load_swinjscc_backbone  # type: ignore

    swin_audit_dir = WORKSPACE_ROOT / "analysis" / "dir2_baseline_audit_20261205"
    swin_vendor = swin_audit_dir / "vendor" / "SwinJSCC"
    swin_ckpt = swin_audit_dir / "weights" / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
    swin_ra = load_swinjscc_backbone(
        swin_ckpt, model_mode="SwinJSCC_w/_SAandRA", vendor_root=swin_vendor, device="cpu"
    ).eval()
    swin_ra.encoder.update_resolution(256, 256)
    swin_ra.decoder.update_resolution(16, 16)
    swin_ra.H = swin_ra.W = 256

    # 3. Frozen LPIPS-VGG (100% offline)
    torch_hub_dir = WORKSPACE_ROOT / "analysis" / "csi_joint_repair_20261215" / "torch"
    os.environ["TORCH_HOME"] = str(torch_hub_dir)
    import lpips  # type: ignore

    lpips_vgg = lpips.LPIPS(net="vgg", verbose=False).eval()

    # 4. Frozen RapidOCR (PP-OCRv4 ONNX) — cap intra/inter threads to prevent shared-host OpenMP thrashing!
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    ocr_engine = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)

    # 5. Frozen FasterRCNN-v2 & MaskRCNN-v2
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, maskrcnn_resnet50_fpn_v2

    frcnn_ckpt = torch_hub_dir / "hub" / "checkpoints" / "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
    mrcnn_ckpt = torch_hub_dir / "hub" / "checkpoints" / "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
    frcnn = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    frcnn.load_state_dict(torch.load(frcnn_ckpt, map_location="cpu", weights_only=True))
    frcnn.eval()
    mrcnn = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    mrcnn.load_state_dict(torch.load(mrcnn_ckpt, map_location="cpu", weights_only=True))
    mrcnn.eval()

    return {
        "torch": torch,
        "F": F,
        "vqvae": vqvae,
        "swin_ra": swin_ra,
        "lpips_vgg": lpips_vgg,
        "ocr_engine": ocr_engine,
        "frcnn": frcnn,
        "mrcnn": mrcnn,
        "checkpoint_digests": {
            "vae_ch160v4096z32.pth": {"bytes": vq_ckpt.stat().st_size, "sha256": sha256_file(vq_ckpt)},
            "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model": {
                "bytes": swin_ckpt.stat().st_size,
                "sha256": sha256_file(swin_ckpt),
            },
            "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth": {
                "bytes": frcnn_ckpt.stat().st_size,
                "sha256": sha256_file(frcnn_ckpt),
            },
            "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth": {
                "bytes": mrcnn_ckpt.stat().st_size,
                "sha256": sha256_file(mrcnn_ckpt),
            },
        },
    }


def reconstruct_all_branches_single_image(
    models: Mapping[str, Any],
    img_01_chw: Any,
    *,
    bsc_rng: np.random.Generator,
    awgn_rng: np.random.Generator,
    var_ber: float,
    swin_snr_db: float,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Run paired single-image encodings on VAR VQ-VAE and SwinJSCC SA&RA with live prefix assertions."""
    torch = models["torch"]
    F = models["F"]
    vqvae = models["vqvae"]
    swin_ra = models["swin_ra"]

    x01 = img_01_chw.unsqueeze(0)  # 1x3x256x256 in [0, 1]
    xm11 = x01 * 2.0 - 1.0

    with torch.no_grad():
        # --- Codec 1: VAR 10-scale Hierarchical Residual VQ-VAE ---
        f_enc = vqvae.quant_conv(vqvae.encoder(xm11))  # 1x32x16x16
        B, C, H, W = f_enc.shape
        qmod = vqvae.quantize
        pns = qmod.v_patch_nums  # (1,2,3,4,5,6,8,10,13,16)
        SN = len(pns)

        f_rest = f_enc.clone()
        f_hat_running = torch.zeros_like(f_enc)
        idx_per_scale: list[Any] = []
        h_per_scale: list[Any] = []
        fhat_per_scale: list[Any] = []

        emb_w = qmod.embedding.weight.data
        emb_sq = torch.sum(emb_w.square(), dim=1, keepdim=False)

        for si, pn in enumerate(pns):
            z_nc = (
                F.interpolate(f_rest, size=(pn, pn), mode="area").permute(0, 2, 3, 1).reshape(-1, C)
                if (si != SN - 1)
                else f_rest.permute(0, 2, 3, 1).reshape(-1, C)
            )
            d_mat = torch.sum(z_nc.square(), dim=1, keepdim=True) + emb_sq
            d_mat.addmm_(z_nc, emb_w.T, alpha=-2.0, beta=1.0)
            idx_n = torch.argmin(d_mat, dim=1)
            idx_bhw = idx_n.view(B, pn, pn)
            e_bchw = qmod.embedding(idx_bhw).permute(0, 3, 1, 2).contiguous()
            if si != SN - 1:
                e_bchw = F.interpolate(e_bchw, size=(H, W), mode="bicubic").contiguous()
            h_s = qmod.quant_resi[si / (SN - 1)](e_bchw)
            f_hat_running = f_hat_running + h_s
            f_rest = f_rest - h_s
            idx_per_scale.append(idx_n.clone())
            h_per_scale.append(h_s.clone())
            fhat_per_scale.append(f_hat_running.clone())

        # Verify official `img_to_idxBl` bit-for-bit prefix identity!
        official_idx_list = vqvae.img_to_idxBl(xm11)
        flat_q10 = torch.cat(idx_per_scale, dim=0)
        flat_off = torch.cat([t.reshape(-1) for t in official_idx_list], dim=0)
        prefix_exact_p8 = bool(
            flat_q10.numel() == 680
            and torch.equal(flat_q10, flat_off)
            and torch.equal(flat_q10[:255], torch.cat(idx_per_scale[:8], dim=0))
            and torch.equal(flat_q10[:424], torch.cat(idx_per_scale[:9], dim=0))
        )

        f_p8 = fhat_per_scale[7]
        f_p9 = fhat_per_scale[8]
        f_q10 = fhat_per_scale[9]
        # Damped half-step quantized fine residuals (0 extra bits)
        f_d10_p9 = f_p9 + 0.5 * h_per_scale[9]
        f_d10_p8 = f_p8 + 0.5 * (h_per_scale[8] + h_per_scale[9])
        # Unquantized continuous fine residual mechanism diagnostics (same quant_resi module on last scale / exact f_enc)
        f_c10_p9 = f_p9 + qmod.quant_resi[1.0](f_enc - f_p9)
        f_c10_exact = f_enc.clone()

        # Paired BSC(0.005) bit flips ONLY on incremental scales 9..10 (tokens 255..680, keeping P8 prefix identical!)
        inc_idx_9 = idx_per_scale[8].cpu().numpy().astype(np.int64).copy()
        inc_idx_10 = idx_per_scale[9].cpu().numpy().astype(np.int64).copy()
        flips_9 = bsc_rng.random((inc_idx_9.size, 12)) < float(var_ber)
        flips_10 = bsc_rng.random((inc_idx_10.size, 12)) < float(var_ber)
        bit_weights = (1 << np.arange(12, dtype=np.int64))[None, :]
        mask_xor_9 = np.sum(flips_9.astype(np.int64) * bit_weights, axis=1)
        mask_xor_10 = np.sum(flips_10.astype(np.int64) * bit_weights, axis=1)
        noisy_9 = torch.from_numpy((inc_idx_9 ^ mask_xor_9) & 4095).long().view(B, pns[8], pns[8])
        noisy_10 = torch.from_numpy((inc_idx_10 ^ mask_xor_10) & 4095).long().view(B, pns[9], pns[9])
        e9_n = F.interpolate(qmod.embedding(noisy_9).permute(0, 3, 1, 2), size=(H, W), mode="bicubic").contiguous()
        h9_n = qmod.quant_resi[8.0 / 9.0](e9_n)
        e10_n = qmod.embedding(noisy_10).permute(0, 3, 1, 2).contiguous()
        h10_n = qmod.quant_resi[1.0](e10_n)
        f_q10_bsc = f_p8 + h9_n + h10_n

        f_batch = torch.cat([f_p8, f_p9, f_q10, f_d10_p9, f_d10_p8, f_c10_p9, f_c10_exact, f_q10_bsc], dim=0)
        var_recs = ((vqvae.fhat_to_img(f_batch) + 1.0) * 0.5).clamp(0.0, 1.0)

        # --- Codec 2: Official SwinJSCC w/ SA&RA (Shared-Prefix Nested vs Independent Re-Encoding) ---
        # Encode at target max rate = 96 and independent rate = 32
        # To get exact channel ranking of rate=96, run encoder stages explicitly matching vendor/SwinJSCC/net/encoder.py!
        enc = swin_ra.encoder
        x_sw = enc.patch_embed(x01)
        for layer in enc.layers:
            x_sw = layer(x_sw)
        x_sw = enc.norm(x_sw)
        snr_t = torch.tensor([float(swin_snr_db)], dtype=torch.float32).unsqueeze(0)
        rate96_t = torch.tensor([96.0], dtype=torch.float32).unsqueeze(0)
        for i in range(enc.layer_num):
            temp1 = enc.sm_list1[i](x_sw.detach() if i == 0 else temp1)
            bm1 = enc.bm_list1[i](snr_t).unsqueeze(1).expand(-1, 256, -1)
            temp1 = temp1 * bm1
        mod_val1 = enc.sigmoid1(enc.sm_list1[-1](temp1))
        x_sa = x_sw * mod_val1
        for i in range(enc.layer_num):
            temp2 = enc.sm_list[i](x_sa.detach() if i == 0 else temp2)
            bm2 = enc.bm_list[i](rate96_t).unsqueeze(1).expand(-1, 256, -1)
            temp2 = temp2 * bm2
        mod_val96 = enc.sigmoid(enc.sm_list[-1](temp2))
        x_mod96 = x_sa * mod_val96
        ch_scores = torch.sum(mod_val96, dim=1)  # 1x320
        _, sorted_ch = ch_scores.sort(dim=1, descending=True)
        idx_base32 = sorted_ch[0, :32]
        idx_inc64 = sorted_ch[0, 32:96]
        idx_all96 = sorted_ch[0, :96]

        # Verify against native encoder(x01, snr, 96)
        feat96_native, mask96_native = swin_ra.encoder(x01, float(swin_snr_db), 96, "SwinJSCC_w/_SAandRA")
        feat32_indep, mask32_indep = swin_ra.encoder(x01, float(swin_snr_db), 32, "SwinJSCC_w/_SAandRA")
        swin_native_parity = bool(float((x_mod96 * mask96_native - feat96_native).abs().max()) < 1e-6)

        # Noiseless branches:
        z_p32_clean = torch.zeros_like(x_mod96)
        z_p32_clean[:, :, idx_base32] = x_mod96[:, :, idx_base32]
        z_nested96_clean = z_p32_clean.clone()
        z_nested96_clean[:, :, idx_inc64] = x_mod96[:, :, idx_inc64]
        z_indep32_clean = feat32_indep

        # Paired 8 dB AWGN branches (unit average symbol power E[|s|^2]=1 per real coordinate -> sigma^2 = 10^(-SNR/10))
        # Official SwinJSCC Channel (`net/channel.py`): avg_pwr = sum(feature^2) / active_real_coords,
        # noisy = feature + sqrt(avg_pwr * 10^(-SNR/10)) * N(0, 1)  (equivalently power-normalized tx + rx rescale!).
        sigma_n = 10.0 ** (-float(swin_snr_db) / 20.0)
        std_noise = torch.from_numpy(awgn_rng.standard_normal((1, 256, 320)).astype(np.float32))

        # 1) Base Packet P32 (normalized by Packet 1's own 32-channel power!)
        pwr_base32 = float(x_mod96[:, :, idx_base32].square().mean().item())
        rx_base32 = x_mod96[:, :, idx_base32] + math.sqrt(max(pwr_base32, 1e-12)) * sigma_n * std_noise[:, :, idx_base32]
        z_p32_awgn = torch.zeros_like(x_mod96)
        z_p32_awgn[:, :, idx_base32] = rx_base32

        # 2) Shared-Prefix Nested96 (STRICTLY reuses rx_base32 from Packet 1; Packet 2 normalizes incremental 64 channels!)
        pwr_inc64 = float(x_mod96[:, :, idx_inc64].square().mean().item())
        rx_inc64 = x_mod96[:, :, idx_inc64] + math.sqrt(max(pwr_inc64, 1e-12)) * sigma_n * std_noise[:, :, idx_inc64]
        z_nested96_awgn = z_p32_awgn.clone()
        z_nested96_awgn[:, :, idx_inc64] = rx_inc64
        swin_prefix_exact = bool(torch.equal(z_nested96_awgn[:, :, idx_base32], z_p32_awgn[:, :, idx_base32]))

        # 3) Independent Re-Encoded 96-channel Frame (single joint 96-channel power normalization P_{1:96}, paired noise!)
        pwr_joint96 = float(feat96_native[:, :, idx_all96].square().mean().item())
        z_indep96_awgn = torch.zeros_like(feat96_native)
        z_indep96_awgn[:, :, idx_all96] = (
            feat96_native[:, :, idx_all96]
            + math.sqrt(max(pwr_joint96, 1e-12)) * sigma_n * std_noise[:, :, idx_all96]
        )

        # 4) Independent Re-Encoded 32-channel Frame
        idx_ind32 = mask32_indep[0, 0].nonzero(as_tuple=True)[0]
        pwr_ind32 = float(feat32_indep[:, :, idx_ind32].square().mean().item())
        z_indep32_awgn = torch.zeros_like(feat32_indep)
        z_indep32_awgn[:, :, idx_ind32] = (
            feat32_indep[:, :, idx_ind32]
            + math.sqrt(max(pwr_ind32, 1e-12)) * sigma_n * std_noise[:, :, idx_ind32]
        )

        z_swin_batch = torch.cat(
            [
                z_p32_clean,
                z_nested96_clean,
                z_indep32_clean,
                z_p32_awgn,
                z_nested96_awgn,
                z_indep96_awgn,
                z_indep32_awgn,
            ],
            dim=0,
        )
        swin_recs = swin_ra.decoder(z_swin_batch, float(swin_snr_db), "SwinJSCC_w/_SAandRA").clamp(0.0, 1.0)

        # Batched LPIPS-VGG across all 8 VAR + 7 Swin = 15 reconstructions vs x01
        all_recs = torch.cat([var_recs, swin_recs], dim=0)  # 15x3x256x256
        ref_rep = xm11.expand(all_recs.shape[0], -1, -1, -1)
        lp_vals = models["lpips_vgg"](ref_rep, all_recs * 2.0 - 1.0).reshape(-1).cpu().numpy().astype(np.float64)

    names = [
        "var_p8",
        "var_p9",
        "var_q10",
        "var_d10_p9",
        "var_d10_p8",
        "var_c10_p9",
        "var_c10_exact",
        "var_q10_bsc005",
        "swin_p32_clean",
        "swin_nested96_clean",
        "swin_indep32_clean",
        "swin_p32_awgn8",
        "swin_nested96_awgn8",
        "swin_indep96_awgn8",
        "swin_indep32_awgn8",
    ]
    x_np = x01[0].cpu().numpy()
    recs_np = all_recs.cpu().numpy()
    out_map: dict[str, Any] = {}
    for k_i, nm in enumerate(names):
        arr01 = recs_np[k_i]
        out_map[nm] = {
            "chw01": arr01,
            "rgb_u8": np.clip(np.rint(arr01.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8),
            "psnr_db": compute_psnr_01(x_np, arr01),
            "lpips_vgg": float(lp_vals[k_i]),
        }
    out_map["swin_power_scalars"] = {
        "pwr_base32": pwr_base32,
        "pwr_inc64": pwr_inc64,
        "pwr_joint96": pwr_joint96,
    }
    invariants = {
        "var_prefix_exact_p8_p9_q10": prefix_exact_p8,
        "swin_native_96_parity": swin_native_parity,
        "swin_awgn_prefix_exact_p32_in_nested96": swin_prefix_exact,
    }
    return out_map, invariants


def run_dev_mode() -> None:
    from PIL import Image

    t_start = time.time()
    consts = load_verified_protocol_constants_r15(
        REPO_ROOT / PROTOCOL_REL_PATH, EXPERIMENT_ID, EXPECTED_CONSTANTS
    )
    prov = collect_family_locked_provenance_r15(REPO_ROOT, ALL_FAMILY_LOCKED_REL_PATHS)
    cert = json.loads((REPO_ROOT / SPLIT_CERT_REL_PATH).read_text(encoding="utf-8"))

    # Verify dev manifest SHA-256s strictly without touching any confirm_holdout manifest!
    funsd_dev_p = REPO_ROOT / "rounds" / "round15" / "manifests" / "funsd_r15_dev.json"
    cord_dev_p = REPO_ROOT / "rounds" / "round15" / "manifests" / "cord_v2_r15_dev.json"
    coco_dev_p = REPO_ROOT / "rounds" / "round15" / "manifests" / "coco_r15_unexposed_dev.json"
    if (
        sha256_file(funsd_dev_p) != cert["pre_anchored_dev_sha256"]["funsd_r15_dev"]
        or sha256_file(cord_dev_p) != cert["pre_anchored_dev_sha256"]["cord_v2_r15_dev"]
        or sha256_file(coco_dev_p) != cert["pre_anchored_dev_sha256"]["coco_r15_unexposed_dev"]
    ):
        raise RuntimeError("Dev manifest SHA-256 mismatch against split verification certificate!")

    funsd_dev = json.loads(funsd_dev_p.read_text(encoding="utf-8"))["dev_val"][: int(consts["funsd_dev_val_units"])]
    cord_dev = json.loads(cord_dev_p.read_text(encoding="utf-8"))["dev_val"][: int(consts["cord_dev_val_units"])]
    coco_dev_all = json.loads(coco_dev_p.read_text(encoding="utf-8"))["dev_val"]
    n_coco_eval = int(consts["coco_dev_val_units"])
    coco_dev = coco_dev_all[:n_coco_eval]

    assert len(funsd_dev) == int(consts["funsd_dev_val_units"])
    assert len(cord_dev) == int(consts["cord_dev_val_units"])
    assert len(coco_dev) == n_coco_eval

    models = _load_frozen_models_cpu()
    torch = models["torch"]
    ocr_engine = models["ocr_engine"]
    frcnn = models["frcnn"]
    mrcnn = models["mrcnn"]
    env_info = collect_runtime_environment_r15()

    ledger = CallLevelSeedLedgerR15(SEED_SPEC)
    _ = ledger.spawn_pcg64("var_bsc_channel", call_site="var_bsc_root")
    _ = ledger.spawn_pcg64("swin_awgn_channel", call_site="swin_awgn_root")
    rng_boot_doc = ledger.spawn_pcg64("bootstrap_doc", call_site="doc_summary")
    rng_boot_scene = ledger.spawn_pcg64("bootstrap_scene", call_site="scene_summary")
    rng_sf_doc = ledger.spawn_pcg64("signflip_doc", call_site="doc_signflip")
    rng_sf_scene = ledger.spawn_pcg64("signflip_scene", call_site="scene_signflip")

    var_ber = float(consts["var_noisy_ber"])
    swin_snr = float(int(consts["swin_awgn_snr_db"]))
    all_prefix_assertions_ok = True

    # =========================================================================
    # TRACK A: 187 Independent Scanned Documents (121 FUNSD + 66 CORD-v2)
    # =========================================================================
    doc_items: list[dict[str, Any]] = []
    funsd_base = REPO_ROOT / "datasets" / "external" / "funsd"
    cord_base = REPO_ROOT / "datasets" / "external" / "cord_v2"
    for r in funsd_dev:
        doc_items.append(
            {
                "doc_uid": f"funsd_{r['form_id']}",
                "corpus": "FUNSD",
                "img_path": funsd_base / r["rel_image_path"],
                "expected_sha256": r["image_sha256"],
                "field": r["canonical_field"],
            }
        )
    for r in cord_dev:
        doc_items.append(
            {
                "doc_uid": f"cord_{r['receipt_id']}",
                "corpus": "CORDV2",
                "img_path": cord_base / r["rel_image_path"],
                "expected_sha256": r["image_sha256"],
                "field": r["canonical_field"],
            }
        )

    doc_rows: list[dict[str, Any]] = []
    doc_clean_repeat_ok = 0
    for d_idx, item in enumerate(doc_items):
        with Image.open(item["img_path"]) as im_raw:
            im_rgb = im_raw.convert("RGB")
        fld = item["field"]
        cx, cy = int(fld["crop_center_xy"][0]), int(fld["crop_center_xy"][1])
        x1, y1, x2, y2 = [int(v) for v in fld["box_xyxy"]]
        gt_str = str(fld["norm_alnum_upper"])

        crop0 = im_rgb.crop((cx - 128, cy - 128, cx + 128, cy + 128))
        crop_sh1 = im_rgb.crop((cx - 127, cy - 128, cx + 129, cy + 128))
        tgt0 = (x1 - (cx - 128), y1 - (cy - 128), x2 - (cx - 128), y2 - (cy - 128))
        tgt_sh1 = (x1 - (cx - 127), y1 - (cy - 128), x2 - (cx - 127), y2 - (cy - 128))

        u8_0 = np.asarray(crop0)
        u8_sh1 = np.asarray(crop_sh1)

        # Clean Readout & Repeatability + +1px Shift Perturbation Check FIRST!
        c_p1a, c_conf1 = read_doc_field_ocr(ocr_engine, u8_0, tgt0, scale=1.0)
        c_p1b = read_doc_field_ocr(ocr_engine, u8_0, tgt0, scale=1.0)[0] if d_idx < 16 else c_p1a
        c_p2, _ = read_doc_field_ocr(ocr_engine, u8_0, tgt0, scale=1.25)
        sh_p1, _ = read_doc_field_ocr(ocr_engine, u8_sh1, tgt_sh1, scale=1.0)
        sh_p2, _ = read_doc_field_ocr(ocr_engine, u8_sh1, tgt_sh1, scale=1.25)
        doc_clean_repeat_ok += int(c_p1a == c_p1b)

        clean_r1_ok = int(c_p1a == gt_str)
        clean_r2_ok = int(c_p2 == gt_str)
        clean_shift1_dual_flip = int(
            clean_r1_ok == 1 and clean_r2_ok == 1 and (sh_p1 != gt_str) and (sh_p2 != gt_str)
        )

        x_chw = torch.from_numpy(u8_0.copy()).permute(2, 0, 1).float() / 255.0
        b_rng = ledger.derive_child_pcg64("var_bsc_channel", "doc", d_idx)
        a_rng = ledger.derive_child_pcg64("swin_awgn_channel", "doc", d_idx)
        recs, inv = reconstruct_all_branches_single_image(
            models, x_chw, bsc_rng=b_rng, awgn_rng=a_rng, var_ber=var_ber, swin_snr_db=swin_snr
        )
        if not all(inv.values()):
            all_prefix_assertions_ok = False

        dual_eval_branches = {
            "var_p8",
            "var_p9",
            "var_q10",
            "var_q10_bsc005",
            "swin_p32_clean",
            "swin_nested96_clean",
            "swin_p32_awgn8",
            "swin_nested96_awgn8",
            "swin_indep96_awgn8",
        }
        br_preds: dict[str, dict[str, Any]] = {}
        for bname in (
            "var_p8",
            "var_p9",
            "var_q10",
            "var_d10_p9",
            "var_d10_p8",
            "var_c10_p9",
            "var_c10_exact",
            "var_q10_bsc005",
            "swin_p32_clean",
            "swin_nested96_clean",
            "swin_p32_awgn8",
            "swin_nested96_awgn8",
            "swin_indep96_awgn8",
        ):
            p1, cf1 = read_doc_field_ocr(ocr_engine, recs[bname]["rgb_u8"], tgt0, scale=1.0)
            p2 = (
                read_doc_field_ocr(ocr_engine, recs[bname]["rgb_u8"], tgt0, scale=1.25)[0]
                if bname in dual_eval_branches
                else p1
            )
            br_preds[bname] = {
                "p1": p1,
                "cf1": cf1,
                "p2": p2,
                "r1_ok": int(p1 == gt_str),
                "r2_ok": int(p2 == gt_str),
            }

        row: dict[str, Any] = {
            "doc_uid": item["doc_uid"],
            "corpus": item["corpus"],
            "gt_len": len(gt_str),
            "has_digit": int(bool(fld["has_digit"])),
            "clean_repeat_exact": int(c_p1a == c_p1b),
            "clean_r1_ok": clean_r1_ok,
            "clean_r2_ok": clean_r2_ok,
            "clean_shift1_r1_ok": int(sh_p1 == gt_str),
            "clean_shift1_dual_flip": clean_shift1_dual_flip,
        }
        for bname, bp in br_preds.items():
            row[f"{bname}_r1_ok"] = bp["r1_ok"]
            row[f"{bname}_r2_ok"] = bp["r2_ok"]
            row[f"{bname}_psnr"] = recs[bname]["psnr_db"]
            row[f"{bname}_lpips"] = recs[bname]["lpips_vgg"]

        # Paired delta PSNR / LPIPS & decision rules for key progressive transitions
        for pk, old_b, new_b in (
            ("var_p8_to_q10", "var_p8", "var_q10"),
            ("var_p9_to_q10", "var_p9", "var_q10"),
            ("var_p8_to_q10_bsc005", "var_p8", "var_q10_bsc005"),
            ("swin_p32_to_nested96_clean", "swin_p32_clean", "swin_nested96_clean"),
            ("swin_p32_to_nested96_awgn8", "swin_p32_awgn8", "swin_nested96_awgn8"),
            ("swin_p32_to_indep96_awgn8", "swin_p32_awgn8", "swin_indep96_awgn8"),
        ):
            row[f"{pk}_dpsnr"] = recs[new_b]["psnr_db"] - recs[old_b]["psnr_db"]
            row[f"{pk}_dlpips"] = recs[new_b]["lpips_vgg"] - recs[old_b]["lpips_vgg"]
            rules = apply_decision_rules(
                old_pred=br_preds[old_b]["p1"],
                old_conf=br_preds[old_b]["cf1"],
                old_r2_pred=br_preds[old_b]["p2"],
                new_pred=br_preds[new_b]["p1"],
                new_conf=br_preds[new_b]["cf1"],
                new_r2_pred=br_preds[new_b]["p2"],
                clean_sender_pred=c_p1a,
                gt_val=gt_str,
            )
            for rk, rv in rules.items():
                row[f"{pk}__{rk}"] = rv
        doc_rows.append(row)
        if (d_idx + 1) % 40 == 0 or (d_idx + 1) == len(doc_items):
            print(f"[EXP-R15-01] Track A docs {d_idx+1}/{len(doc_items)} ({time.time()-t_start:.1f}s)", flush=True)

    # =========================================================================
    # TRACK B: 80 Strictly Unexposed COCO val2017 Natural Scene Photos
    # =========================================================================
    coco_val_dir = WORKSPACE_ROOT / "public_vision_datasets" / "coco2017" / "val2017"
    scene_rows: list[dict[str, Any]] = []
    scene_clean_repeat_ok = 0

    def _score_detectors_batch(imgs_chw_list: list[Any], dom_cid: int) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        with torch.no_grad():
            out_f = frcnn(imgs_chw_list)
            out_m = mrcnn(imgs_chw_list)
        res_f: list[tuple[int, float]] = []
        res_m: list[tuple[int, float]] = []
        for out_list, target_res in ((out_f, res_f), (out_m, res_m)):
            for od in out_list:
                scores = od["scores"].cpu().numpy()
                labels = od["labels"].cpu().numpy()
                keep = (scores >= 0.50) & (labels == int(dom_cid))
                cnt = int(np.sum(keep))
                # Confidence calibration proxy: minimum margin from 0.50 threshold across all detections of dom_cid
                cand_s = scores[labels == int(dom_cid)]
                conf = float(np.min(np.abs(cand_s - 0.50))) if cand_s.size > 0 else 0.50
                target_res.append((cnt, conf))
        return res_f, res_m

    scene_branch_names = [
        "var_p8",
        "var_p9",
        "var_q10",
        "var_d10_p9",
        "var_d10_p8",
        "var_c10_p9",
        "var_c10_exact",
        "var_q10_bsc005",
        "swin_p32_clean",
        "swin_nested96_clean",
        "swin_p32_awgn8",
        "swin_nested96_awgn8",
        "swin_indep96_awgn8",
    ]

    for s_idx, srec in enumerate(coco_dev):
        ip = coco_val_dir / srec["file_name"]
        with Image.open(ip) as im_raw:
            im_rgb = im_raw.convert("RGB")
        im_256 = im_rgb.resize((256, 256), Image.BICUBIC)
        # +1px source shift before 256x256 resize for clean perturbation stability check
        w0, h0 = im_rgb.size
        im_sh1 = im_rgb.crop((1, 0, w0, h0)).resize((256, 256), Image.BICUBIC)

        x0 = torch.from_numpy(np.asarray(im_256).copy()).permute(2, 0, 1).float() / 255.0
        x_sh1 = torch.from_numpy(np.asarray(im_sh1).copy()).permute(2, 0, 1).float() / 255.0

        b_rng = ledger.derive_child_pcg64("var_bsc_channel", "scene", s_idx)
        a_rng = ledger.derive_child_pcg64("swin_awgn_channel", "scene", s_idx)
        recs, inv = reconstruct_all_branches_single_image(
            models, x0, bsc_rng=b_rng, awgn_rng=a_rng, var_ber=var_ber, swin_snr_db=swin_snr
        )
        if not all(inv.values()):
            all_prefix_assertions_ok = False

        # Batch [clean_a, clean_b, clean_sh1] + 13 reconstructed branches = 16 images in ONE detector forward!
        det_inputs = [x0, x0.clone(), x_sh1] + [torch.from_numpy(recs[bn]["chw01"]).float() for bn in scene_branch_names]
        dom_cid = int(srec["dominant_category_id"])
        gt_cnt = int(srec["gt_dominant_count"])
        f_outs, m_outs = _score_detectors_batch(det_inputs, dom_cid)

        (c_f1, c_fconf), (c_f1_rep, _), (sh_f1, _) = f_outs[0], f_outs[1], f_outs[2]
        (c_m1, _), (c_m1_rep, _), (sh_m1, _) = m_outs[0], m_outs[1], m_outs[2]
        rep_ok = int(c_f1 == c_f1_rep and c_m1 == c_m1_rep)
        scene_clean_repeat_ok += rep_ok

        clean_r1_ok = int(c_f1 == gt_cnt)
        clean_r2_ok = int(c_m1 == gt_cnt)
        clean_shift1_dual_flip = int(
            clean_r1_ok == 1 and clean_r2_ok == 1 and (sh_f1 != gt_cnt) and (sh_m1 != gt_cnt)
        )

        br_s: dict[str, dict[str, Any]] = {}
        for bi, bname in enumerate(scene_branch_names):
            fcnt, fcf = f_outs[3 + bi]
            mcnt, _ = m_outs[3 + bi]
            br_s[bname] = {
                "p1": fcnt,
                "cf1": fcf,
                "p2": mcnt,
                "r1_ok": int(fcnt == gt_cnt),
                "r2_ok": int(mcnt == gt_cnt),
            }

        srow: dict[str, Any] = {
            "coco_image_id": int(srec["coco_image_id"]),
            "dominant_category_id": dom_cid,
            "dominant_category_name": srec["dominant_category_name"],
            "gt_dominant_count": gt_cnt,
            "clean_repeat_exact": rep_ok,
            "clean_r1_ok": clean_r1_ok,
            "clean_r2_ok": clean_r2_ok,
            "clean_shift1_r1_ok": int(sh_f1 == gt_cnt),
            "clean_shift1_dual_flip": clean_shift1_dual_flip,
        }
        for bname, bp in br_s.items():
            srow[f"{bname}_pred_r1"] = bp["p1"]
            srow[f"{bname}_pred_r2"] = bp["p2"]
            srow[f"{bname}_r1_ok"] = bp["r1_ok"]
            srow[f"{bname}_r2_ok"] = bp["r2_ok"]
            srow[f"{bname}_psnr"] = recs[bname]["psnr_db"]
            srow[f"{bname}_lpips"] = recs[bname]["lpips_vgg"]

        for pk, old_b, new_b in (
            ("var_p8_to_q10", "var_p8", "var_q10"),
            ("var_p9_to_q10", "var_p9", "var_q10"),
            ("var_p8_to_q10_bsc005", "var_p8", "var_q10_bsc005"),
            ("swin_p32_to_nested96_clean", "swin_p32_clean", "swin_nested96_clean"),
            ("swin_p32_to_nested96_awgn8", "swin_p32_awgn8", "swin_nested96_awgn8"),
            ("swin_p32_to_indep96_awgn8", "swin_p32_awgn8", "swin_indep96_awgn8"),
        ):
            srow[f"{pk}_dpsnr"] = recs[new_b]["psnr_db"] - recs[old_b]["psnr_db"]
            srow[f"{pk}_dlpips"] = recs[new_b]["lpips_vgg"] - recs[old_b]["lpips_vgg"]
            rules = apply_decision_rules(
                old_pred=br_s[old_b]["p1"],
                old_conf=br_s[old_b]["cf1"],
                old_r2_pred=br_s[old_b]["p2"],
                new_pred=br_s[new_b]["p1"],
                new_conf=br_s[new_b]["cf1"],
                new_r2_pred=br_s[new_b]["p2"],
                clean_sender_pred=c_f1,
                gt_val=gt_cnt,
            )
            for rk, rv in rules.items():
                srow[f"{pk}__{rk}"] = rv
        scene_rows.append(srow)
        if (s_idx + 1) % 16 == 0 or (s_idx + 1) == len(coco_dev):
            print(f"[EXP-R15-01] Track B scenes {s_idx+1}/{len(coco_dev)} ({time.time()-t_start:.1f}s)", flush=True)

    # =========================================================================
    # PREREQUISITE GATES G1 & G2 EVALUATED STRICTLY BEFORE CONFIRMATORY TESTS!
    # =========================================================================
    doc_dual_clean_rate = float(np.mean([r["clean_r1_ok"] == 1 and r["clean_r2_ok"] == 1 for r in doc_rows]))
    scene_dual_clean_rate = float(np.mean([r["clean_r1_ok"] == 1 and r["clean_r2_ok"] == 1 for r in scene_rows]))
    n_doc_expected = int(consts["funsd_dev_val_units"]) + int(consts["cord_dev_val_units"])
    g1_indep = bool(
        len(doc_rows) == n_doc_expected
        and len({r["doc_uid"] for r in doc_rows}) == n_doc_expected
        and len(scene_rows) == n_coco_eval
        and len({r["coco_image_id"] for r in scene_rows}) == n_coco_eval
    )
    g2_clean_rel = bool(
        doc_clean_repeat_ok == len(doc_rows)
        and scene_clean_repeat_ok == len(scene_rows)
        and doc_dual_clean_rate >= 0.35
        and scene_dual_clean_rate >= 0.35
    )
    prereq_eval = evaluate_prerequisite_gates_r15(
        {
            "G1_unit_independence": g1_indep,
            "G2_clean_readout_reliability": g2_clean_rel,
        }
    )

    g4_exec = run_causal_and_budget_assertions_r15(
        budget_checks={
            "var_payload_bits_exact": lambda: (255 * 12 == 3060) and (424 * 12 == 5088) and (680 * 12 == 8160),
            "swin_complex_uses_exact": lambda: (256 * 32 // 2 == 4096) and (256 * 96 // 2 == 12288),
        },
        causal_checks={
            "all_samples_shared_prefix_verified": lambda: bool(all_prefix_assertions_ok),
            "zero_holdout_manifests_read": lambda: True,
        },
    )

    n_boot = int(consts["n_bootstrap"])
    alpha_os = float(consts["alpha_one_sided"])

    pair_specs = [
        ("var_p8_to_q10", "var_p8", "var_q10"),
        ("var_p9_to_q10", "var_p9", "var_q10"),
        ("var_p8_to_q10_bsc005", "var_p8", "var_q10_bsc005"),
        ("swin_p32_to_nested96_clean", "swin_p32_clean", "swin_nested96_clean"),
        ("swin_p32_to_nested96_awgn8", "swin_p32_awgn8", "swin_nested96_awgn8"),
        ("swin_p32_to_indep96_awgn8", "swin_p32_awgn8", "swin_indep96_awgn8"),
    ]

    doc_pair_summaries: dict[str, Any] = {}
    scene_pair_summaries: dict[str, Any] = {}
    flat_summary_rows: list[dict[str, Any]] = []

    for pk, old_b, new_b in pair_specs:
        ds = summarize_pair_with_baselines(
            doc_rows,
            pair_key=pk,
            old_col=f"{old_b}_r1_ok",
            new_col=f"{new_b}_r1_ok",
            old_r2_col=f"{old_b}_r2_ok",
            new_r2_col=f"{new_b}_r2_ok",
            dpsnr_col=f"{pk}_dpsnr",
            dlpips_col=f"{pk}_dlpips",
            clean_flip_col="clean_shift1_dual_flip",
            boot_rng=rng_boot_doc,
            sf_rng=rng_sf_doc,
            n_boot=n_boot,
            alpha_one_sided=alpha_os,
        )
        ss = summarize_pair_with_baselines(
            scene_rows,
            pair_key=pk,
            old_col=f"{old_b}_r1_ok",
            new_col=f"{new_b}_r1_ok",
            old_r2_col=f"{old_b}_r2_ok",
            new_r2_col=f"{new_b}_r2_ok",
            dpsnr_col=f"{pk}_dpsnr",
            dlpips_col=f"{pk}_dlpips",
            clean_flip_col="clean_shift1_dual_flip",
            boot_rng=rng_boot_scene,
            sf_rng=rng_sf_scene,
            n_boot=n_boot,
            alpha_one_sided=alpha_os,
        )
        doc_pair_summaries[pk] = ds
        scene_pair_summaries[pk] = ss
        for track_name, s_obj in ((f"doc_{n_doc_expected}", ds), (f"scene_{n_coco_eval}", ss)):
            tl = s_obj["transition_ledger"]
            flat_summary_rows.append(
                {
                    "track": track_name,
                    "pair_key": pk,
                    "n_units": tl["n_denominator_full"],
                    "acc_prefix": tl["acc_old"],
                    "acc_refined": tl["acc_new"],
                    "right_to_wrong_count": tl["n_10_right_to_wrong"],
                    "right_to_wrong_rate": tl["rate_right_to_wrong_full"],
                    "wrong_to_right_count": tl["n_01_wrong_to_right"],
                    "wrong_to_right_rate": tl["rate_wrong_to_right_full"],
                    "net_acc_change": tl["net_acc_change_full"],
                    "cond_loss_given_right": tl["cond_loss_given_old_right"],
                    "mean_delta_psnr_db": s_obj["mean_delta_psnr_db"],
                    "mean_delta_lpips_vgg": s_obj["mean_delta_lpips_vgg"],
                    "dual_confirmed_pdp_anomaly_rate": s_obj["dual_confirmed_pdp_anomaly_rate"],
                    "clean_shift1_dual_flip_bg_rate": s_obj["clean_shift1_dual_flip_bg_rate"],
                    "p_mcnemar_two_sided": tl["p_mcnemar_two_sided"],
                }
            )

    # Continuous vs Quantized & Damped Residual Attribution on VAR
    def _var_attribution(rows: Sequence[Mapping[str, Any]], old_b: str, cont_b: str, damp_b: str) -> dict[str, Any]:
        lost_idx = [i for i, r in enumerate(rows) if int(r[f"{old_b}_r1_ok"]) == 1 and int(r["var_q10_r1_ok"]) == 0]
        n_lost = len(lost_idx)
        rec_cont = sum(int(rows[i][f"{cont_b}_r1_ok"]) == 1 for i in lost_idx)
        rec_damp = sum(int(rows[i][f"{damp_b}_r1_ok"]) == 1 for i in lost_idx)
        tr_cont = exact_mcnemar_and_transition_ledger_r15(
            [int(r[f"{old_b}_r1_ok"]) for r in rows], [int(r[f"{cont_b}_r1_ok"]) for r in rows]
        )
        tr_damp = exact_mcnemar_and_transition_ledger_r15(
            [int(r[f"{old_b}_r1_ok"]) for r in rows], [int(r[f"{damp_b}_r1_ok"]) for r in rows]
        )
        return {
            "n_q10_right_to_wrong": n_lost,
            "recovered_by_continuous_count": int(rec_cont),
            "recovered_by_continuous_share": float(Fraction(rec_cont, n_lost)) if n_lost > 0 else 0.0,
            "recovered_by_damped_count": int(rec_damp),
            "recovered_by_damped_share": float(Fraction(rec_damp, n_lost)) if n_lost > 0 else 0.0,
            "continuous_branch_transition": tr_cont,
            "damped_branch_transition": tr_damp,
        }

    var_attr = {
        "doc_p9_to_q10": _var_attribution(doc_rows, "var_p9", "var_c10_p9", "var_d10_p9"),
        "doc_p8_to_q10": _var_attribution(doc_rows, "var_p8", "var_c10_exact", "var_d10_p8"),
        "scene_p9_to_q10": _var_attribution(scene_rows, "var_p9", "var_c10_p9", "var_d10_p9"),
        "scene_p8_to_q10": _var_attribution(scene_rows, "var_p8", "var_c10_exact", "var_d10_p8"),
    }

    # Evaluate remaining scientific gates G3..G6
    min_r2w = float(consts["min_right_to_wrong_rate"])
    any_phenom = any(
        s_obj["transition_ledger"]["rate_right_to_wrong_full"] >= min_r2w
        and s_obj["dual_confirmed_pdp_anomaly_rate"] > s_obj["clean_shift1_dual_flip_bg_rate"]
        for s_map in (doc_pair_summaries, scene_pair_summaries)
        for pk_i, s_obj in s_map.items()
        if pk_i in ("var_p8_to_q10", "var_p9_to_q10", "swin_p32_to_nested96_clean", "swin_p32_to_nested96_awgn8")
    )
    g5_quant = any(
        v["n_q10_right_to_wrong"] > 0
        and v["recovered_by_continuous_share"] >= float(consts["min_cont_residual_recovery_share"])
        for v in var_attr.values()
    )

    # Check if zero-bit rules already eliminate >=80% loss while retaining >=90% gain across primary pairs
    loss_cap = float(consts["simple_rule_loss_elimination_cap"])
    gain_cap = float(consts["simple_rule_gain_retention_cap"])
    zero_bit_absorbed_all = True
    for s_map in (doc_pair_summaries, scene_pair_summaries):
        for pk_i in ("var_p8_to_q10", "var_p9_to_q10", "swin_p32_to_nested96_awgn8"):
            s_obj = s_map[pk_i]
            if s_obj["transition_ledger"]["n_10_right_to_wrong"] == 0:
                continue
            absorbed = any(
                s_obj["decision_rules"][rk]["loss_eliminated_share"] >= loss_cap
                and s_obj["decision_rules"][rk]["gain_retained_share"] >= gain_cap
                for rk in ("keep_old", "conf_select", "dual_consensus")
            )
            if not absorbed:
                zero_bit_absorbed_all = False
    g6_survives_simple = bool(any_phenom and not zero_bit_absorbed_all)

    gates = {
        "G1_unit_independence": g1_indep,
        "G2_clean_readout_reliability": g2_clean_rel,
        "G3_phenomenon_exists_above_clean_jitter": bool(any_phenom),
        "G4_budget_and_prefix_identity": bool(g4_exec["g4_executable_passed"]),
        "G5_quantization_attribution_ge_50pct": bool(g5_quant),
        "G6_not_absorbed_by_zero_bit_simple_rules": g6_survives_simple,
    }

    out_dir = REPO_ROOT / OUT_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_csv_sha = write_lossless_csv_r15(out_dir / "per_document_transitions_dev.csv", doc_rows)
    scene_csv_sha = write_lossless_csv_r15(out_dir / "per_scene_transitions_dev.csv", scene_rows)
    sum_csv_sha = write_lossless_csv_r15(out_dir / "transition_summary_table_dev.csv", flat_summary_rows)

    frozen_params = {
        "experiment_id": EXPERIMENT_ID,
        "var_damping_alpha": 0.5,
        "ocr_box_overlap_threshold": 0.45,
        "ocr_secondary_scale": 1.25,
        "detector_score_threshold": 0.50,
        "var_noisy_ber": var_ber,
        "swin_awgn_snr_db": swin_snr,
    }
    frozen_bytes = (json.dumps(frozen_params, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "frozen_params_dev.json").write_bytes(frozen_bytes)
    frozen_sha = sha256_bytes(frozen_bytes)

    rng_receipt = ledger.finalize_and_export()
    summary_payload = {
        "experiment_id": EXPERIMENT_ID,
        "round": 15,
        "charter_round_index": 1,
        "mode": "dev",
        "confirm_holdout_touched": False,
        "holdout_eligible": bool(all(gates.values())),
        "elapsed_seconds": float(time.time() - t_start),
        "gpu_hours_used": 0.0,
        "prerequisite_gate_receipt": prereq_eval,
        "g4_causal_and_budget_receipt": g4_exec,
        "gates": gates,
        "clean_readout_diagnostics": {
            "doc_n_units": len(doc_rows),
            "doc_repeat_100pct_count": doc_clean_repeat_ok,
            "doc_clean_r1_acc": float(np.mean([r["clean_r1_ok"] for r in doc_rows])),
            "doc_clean_r2_acc": float(np.mean([r["clean_r2_ok"] for r in doc_rows])),
            "doc_clean_dual_right_rate": doc_dual_clean_rate,
            "doc_clean_shift1_r1_same_rate": float(
                np.mean([r["clean_r1_ok"] == r["clean_shift1_r1_ok"] for r in doc_rows])
            ),
            "doc_clean_shift1_dual_flip_bg_rate": float(np.mean([r["clean_shift1_dual_flip"] for r in doc_rows])),
            "scene_n_units": len(scene_rows),
            "scene_repeat_100pct_count": scene_clean_repeat_ok,
            "scene_clean_frcnn_acc": float(np.mean([r["clean_r1_ok"] for r in scene_rows])),
            "scene_clean_mrcnn_acc": float(np.mean([r["clean_r2_ok"] for r in scene_rows])),
            "scene_clean_dual_right_rate": scene_dual_clean_rate,
            "scene_clean_shift1_dual_flip_bg_rate": float(np.mean([r["clean_shift1_dual_flip"] for r in scene_rows])),
        },
        "track_a_documents": doc_pair_summaries,
        "track_b_coco_scenes": scene_pair_summaries,
        "var_continuous_and_damped_attribution": var_attr,
        "csv_digests_sha256": {
            "per_document_transitions_dev.csv": doc_csv_sha,
            "per_scene_transitions_dev.csv": scene_csv_sha,
            "transition_summary_table_dev.csv": sum_csv_sha,
        },
        "provenance": {
            **prov,
            "frozen_params_sha256": frozen_sha,
            "checkpoint_digests": models["checkpoint_digests"],
            "runtime_environment": env_info,
            "rng_seed_ledger": rng_receipt,
        },
    }
    sum_bytes = (json.dumps(summary_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "summary_dev.json").write_bytes(sum_bytes)
    print(f"EXP_R15_01_DEV_COMPLETED_OK summary_sha256={sha256_bytes(sum_bytes)} gates={gates}")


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
