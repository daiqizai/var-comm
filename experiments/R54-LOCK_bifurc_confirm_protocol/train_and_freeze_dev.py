#!/usr/bin/env python3
"""
train_and_freeze_dev.py — R54 DEV Training, Calibration & Frozen-Bitmap Serialization.

STRICT ISOLATION:
  - Reads ONLY `COIL-100` (100 objects, head training) and `ALOI-CALIB` (ranks 1..100, DEV calibration).
  - NEVER touches `ALOI_CONFIRM` (ranks 101..200) or `aloi_red4_view.tar` (ranks 201..300)!
  - Trains 4 `COIL-100` heads (2 backbones x {LearnedAttn_COIL, QualityGate_COIL}) and saves `.pt`
    checkpoints locally outside Git (`.semcom_lead_cache/r54_frozen_lock/weights/`).
  - Fits `(beta_1, beta_2, beta_3)` strictly on `ALOI-CALIB` `cal` views (`vi % 3 == 1`) with
    `beta_cap = 5000.0` (asserts 0/30 upper-bound saturation!).
  - Evaluates DEV `u_dev_8` on disjoint `ALOI-CALIB` `eval` views (`vi % 3 == 2`) and freezes exact
    `H = 16` decision bitmaps (`full_bits`, `six_bits`, `d_bits`, `static_bit`, `oracle_bits`) at:
      * `w_mid_dev` (receiver-specific DEV midpoint — Primary E1/E2 & Table B)
      * `w_0.20` (common application weight 0.20 — Table A1)
      * `w_0.34` (symmetric common application weight 0.34 — Table A2)
      * Diagnostic common grid `w in {0.10, 0.15, 0.18, 0.22, 0.25, 0.30, 0.40}`
  - Writes:
      * Local private full bundle: `.semcom_lead_cache/r54_frozen_lock/frozen_decision_bundle.json`
      * Public commit-safe digest manifest: `experiments/R54-LOCK_bifurc_confirm_protocol/frozen_bundle_public_manifest.json`
      * DEV cross-check & pre-unseal predictions: `experiments/R54-LOCK_bifurc_confirm_protocol/r54_dev_freeze_summary.json`
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

T0 = time.monotonic()
WT = Path("<WORKTREE>").resolve()
CACHE = Path("<PRIVATE_CACHE>").resolve()
PY_OVERLAY = CACHE / "py_overlay_r19"
R50_C1_DIR = WT / "experiments/R50-C1_cross_arch_strong_fusion"
R51_C1_DIR = WT / "experiments/R51-C1_threeway_crossdomain_fusion"
R54_DIR = WT / "experiments/R54-LOCK_bifurc_confirm_protocol"
VGGT_REPO = Path("<EXTERNAL_CHECKPOINTS>/repos/vggt")

LOCK_LOCAL_DIR = CACHE / "r54_frozen_lock"
WEIGHTS_DIR = LOCK_LOCAL_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
R54_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(R54_DIR), str(R51_C1_DIR), str(R50_C1_DIR), str(PY_OVERLAY), str(VGGT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoImageProcessor
from vggt.models.aggregator import Aggregator

import bifurc_core as bc
import run_r51_c1 as r51


def load_coil100_gal_cal_only() -> tuple:
    """Load ONLY COIL-100 gallery (vi%3==0) and cal (vi%3==1) views (4,800 PNGs; skips unused eval split)."""
    obj_ids = list(range(1, 101))
    gal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    cal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    for oi, oid in enumerate(obj_ids):
        for vi in range(72):
            rem = vi % 3
            if rem == 2:
                continue
            fp = r51.COIL_EXTRACTED / f"obj{oid}__{vi * 5}.png"
            assert fp.exists(), f"Missing COIL-100 PNG: {fp}"
            im = Image.open(fp).convert("RGB")
            if im.size != (128, 128):
                im = im.resize((128, 128), Image.Resampling.BICUBIC)
            arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            if rem == 0:
                gal[oi, vi // 3] = arr
            else:
                cal[oi, vi // 3] = arr
    return obj_ids, gal, cal


@torch.no_grad()
def extract_backbone_splits(
    backbone_name: str,
    gal_128: np.ndarray,
    cal_128: np.ndarray,
    eval_128: np.ndarray | None,
    device: torch.device,
    seed_offset: int = 0,
) -> tuple:
    """Bit-for-bit identical to R51/R52 single-view extraction, optionally skipping unused eval split."""
    t_b0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    if backbone_name == "DINOv2-B":
        proc = AutoImageProcessor.from_pretrained(str(r51.DINO_B_CKPT), local_files_only=True)
        model = AutoModel.from_pretrained(str(r51.DINO_B_CKPT), local_files_only=True).to(device).eval()
        mean_t = torch.tensor(proc.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(proc.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        n_params = sum(p.numel() for p in model.parameters())

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = (x_224_01 - mean_t) / std_t
            return F.normalize(model(pixel_values=xn).last_hidden_state[:, 0].float(), p=2, dim=-1)
    elif backbone_name == "VGGT-DINOv2-L":
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(str(r51.VGGT_CKPT), device="cpu")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        agg.load_state_dict(agg_sd, strict=True)
        patch_embed = agg.patch_embed.to(device=device, dtype=torch.bfloat16).eval()
        mean_t = agg._resnet_mean.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        std_t = agg._resnet_std.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        del agg, sd, agg_sd
        torch.cuda.empty_cache()
        n_params = sum(p.numel() for p in patch_embed.parameters())

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = ((x_224_01 - mean_t) / std_t).to(torch.bfloat16)
            out = patch_embed(xn)
            tok = out["x_norm_clstoken"] if isinstance(out, dict) else out[:, 0]
            return F.normalize(tok.float(), p=2, dim=-1)
    else:
        raise ValueError(backbone_name)

    def _run_flat(arr_100_24: np.ndarray, degrade_seed: int | None) -> np.ndarray:
        x_all = torch.from_numpy(arr_100_24.reshape(2400, 3, 128, 128)).to(device)
        if degrade_seed is not None:
            x_all = r51.degrade_l2_gpu(x_all, degrade_seed)
        embs = []
        for i in range(0, 2400, 120):
            x224 = r51.resize_224_bicubic_01(x_all[i:i + 120])
            embs.append(_fwd(x224).double().cpu().numpy())
        del x_all
        return np.concatenate(embs, axis=0).reshape(100, 24, -1)

    gal_emb = _run_flat(gal_128, None)
    q_cal = np.stack([_run_flat(cal_128, sd * 100 + 2 + seed_offset) for sd in r51.SEEDS], axis=0)
    q_eval = (
        np.stack([_run_flat(eval_128, sd * 100 + 1002 + seed_offset) for sd in r51.SEEDS], axis=0)
        if eval_128 is not None
        else None
    )
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dt = time.monotonic() - t_b0
    if backbone_name == "DINOv2-B":
        del model
    else:
        del patch_embed
    torch.cuda.empty_cache()
    print(f"[R54-DEV-FREEZE] Extracted {backbone_name} (seed_off={seed_offset}, D={gal_emb.shape[-1]}) in {dt:.1f}s, peak={peak_gib:.2f} GiB", flush=True)
    return gal_emb, q_cal, q_eval, dict(backbone_params=n_params, extract_wall_s=round(dt, 2), extract_peak_gib=round(peak_gib, 3))

BETA_CAP = 5000.0
COMMON_W_GRID = (
    ("w_0.10", Fraction(1, 10)),
    ("w_0.15", Fraction(3, 20)),
    ("w_0.18", Fraction(9, 50)),
    ("w_0.20", Fraction(1, 5)),
    ("w_0.22", Fraction(11, 50)),
    ("w_0.25", Fraction(1, 4)),
    ("w_0.30", Fraction(3, 10)),
    ("w_0.34", Fraction(17, 50)),
    ("w_0.40", Fraction(2, 5)),
)


def fit_dev_betas_and_eval(cal_scores: dict, eval_scores: dict) -> tuple:
    """Fit (b1, b2, b3) strictly on ALOI-CALIB `cal` views and score disjoint `eval` views."""
    n_s, n_obj, n_v, _ = cal_scores[1].shape
    assert n_obj == 100 and n_v == 24
    y_all = np.tile(np.repeat(np.arange(100, dtype=np.int64), n_v), n_s)

    betas, beta_status = {}, {}
    for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
        s_cat = np.concatenate([cal_scores[m].reshape(-1, 100) for m in masks_k], axis=0)
        y_cat = np.tile(y_all, len(masks_k))
        bk, st = bc.fit_beta_bounded_brentq_cpu(s_cat, y_cat, b_lo=1e-3, b_hi=BETA_CAP)
        betas[k] = float(bk)
        beta_status[k] = st

    u_cal_obj_8 = np.zeros((100, 8), dtype=np.float64)
    u_ev_obj_8 = np.zeros((100, 8), dtype=np.float64)
    acc_ev_obj_8 = np.zeros((100, 8), dtype=np.float64)
    for m in range(1, 8):
        k = int(sum(bc.MASKS[m]))
        uc, _ = bc.eval_logprob_utility_nat(cal_scores[m].reshape(-1, 100), y_all, betas[k])
        u_cal_obj_8[:, m] = uc.reshape(n_s, 100, n_v).mean(axis=(0, 2))
        ue, ae = bc.eval_logprob_utility_nat(eval_scores[m].reshape(-1, 100), y_all, betas[k])
        u_ev_obj_8[:, m] = ue.reshape(n_s, 100, n_v).mean(axis=(0, 2))
        acc_ev_obj_8[:, m] = ae.reshape(n_s, 100, n_v).mean(axis=(0, 2))

    # Also check 50/50 object-disjoint stability of beta transfer inside ALOI-CALIB!
    idx_a = np.arange(0, 50, dtype=np.int64)
    idx_b = np.arange(50, 100, dtype=np.int64)
    y_a = np.tile(np.repeat(idx_a, n_v), n_s)
    y_b = np.tile(np.repeat(idx_b, n_v), n_s)
    betas_a, betas_b = {}, {}
    for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
        sa = np.concatenate([cal_scores[m][:, idx_a].reshape(-1, 100) for m in masks_k], axis=0)
        sb = np.concatenate([cal_scores[m][:, idx_b].reshape(-1, 100) for m in masks_k], axis=0)
        betas_a[str(k)] = float(bc.fit_beta_bounded_brentq_cpu(sa, np.tile(y_a, len(masks_k)), 1e-3, BETA_CAP)[0])
        betas_b[str(k)] = float(bc.fit_beta_bounded_brentq_cpu(sb, np.tile(y_b, len(masks_k)), 1e-3, BETA_CAP)[0])

    return betas, beta_status, u_cal_obj_8, u_ev_obj_8, acc_ev_obj_8, dict(halfA=betas_a, halfB=betas_b)


def choose_dev_sr_route(fa_cal: dict, cp_cal: dict) -> str:
    """Choose FA ('F') vs CP ('C') per mask m=1..7 strictly on ALOI-CALIB `cal` views."""
    n_s, n_obj, n_v, _ = fa_cal[1].shape
    y_all = np.tile(np.repeat(np.arange(n_obj, dtype=np.int64), n_v), n_s)
    chars = []
    for m in range(1, 8):
        sf = fa_cal[m].reshape(-1, 100)
        sc = cp_cal[m].reshape(-1, 100)
        bf, _ = bc.fit_beta_bounded_brentq_cpu(sf, y_all, 1e-3, BETA_CAP)
        bc_v, _ = bc.fit_beta_bounded_brentq_cpu(sc, y_all, 1e-3, BETA_CAP)
        uf, _ = bc.eval_logprob_utility_nat(sf, y_all, bf)
        uc, _ = bc.eval_logprob_utility_nat(sc, y_all, bc_v)
        chars.append("C" if float(np.mean(uc)) > float(np.mean(uf)) + 1e-12 else "F")
    return "".join(chars)


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[R54-DEV-FREEZE] Starting on {gpu_name} (25% VRAM cap)", flush=True)

    # Verify backbone checkpoint hashes up front
    backbone_files = {
        "dinov2_wreg_base/model.safetensors": r51.DINO_B_CKPT / "model.safetensors",
        "dinov2_wreg_base/config.json": r51.DINO_B_CKPT / "config.json",
        "dinov2_wreg_base/preprocessor_config.json": r51.DINO_B_CKPT / "preprocessor_config.json",
        "vggt_1b/model.safetensors": r51.VGGT_CKPT,
    }
    backbone_hashes = {}
    for label, fp in backbone_files.items():
        backbone_hashes[label] = dict(bytes=fp.stat().st_size, sha256=bc.sha256_file(fp))

    tbl16 = bc.build_exact_horizon_table(16)

    t_ld = time.monotonic()
    aloi_ids, aloi_gal, aloi_cal, aloi_evl = r51.load_aloi_calib_128()
    coil_ids, coil_gal, coil_cal = load_coil100_gal_cal_only()
    print(f"[R54-DEV-FREEZE] Loaded ALOI-CALIB (7,200 PNGs) + COIL-100 gal+cal (4,800 PNGs) in {time.monotonic()-t_ld:.1f}s", flush=True)

    head_weights_manifest = {}
    receivers_bundle = {}
    receivers_public = {}
    dev_eval_store = {}
    dev_npz = {}
    extract_meta = {}
    peak_vram_gib = 0.0

    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        al_gal, al_qcal, al_qevl, al_m = extract_backbone_splits(bname, aloi_gal, aloi_cal, aloi_evl, device, seed_offset=0)
        co_gal, co_qcal, _, co_m = extract_backbone_splits(bname, coil_gal, coil_cal, None, device, seed_offset=500)
        peak_vram_gib = max(peak_vram_gib, al_m["extract_peak_gib"], co_m["extract_peak_gib"])
        extract_meta[bname] = dict(aloi_calib=al_m, coil100=co_m)

        proto_al = al_gal.mean(axis=1)
        proto_al = proto_al / np.maximum(np.linalg.norm(proto_al, axis=-1, keepdims=True), 1e-12)
        proto_al_t = torch.from_numpy(proto_al).float().to(device)

        lf_cal = r51.compute_late_fusion_scores(al_qcal, al_gal)
        lf_evl = r51.compute_late_fusion_scores(al_qevl, al_gal)
        sr_route = choose_dev_sr_route(lf_cal["feature_avg"], lf_cal["common_pose"])
        sr_cal = {m: (lf_cal["common_pose"][m] if sr_route[m - 1] == "C" else lf_cal["feature_avg"][m]) for m in range(1, 8)}
        sr_evl = {m: (lf_evl["common_pose"][m] if sr_route[m - 1] == "C" else lf_evl["feature_avg"][m]) for m in range(1, 8)}

        # Train & freeze COIL-100 heads (exact R51/R52 hyperparameters & seeds!)
        hd_la, n_la, dt_la = r51.train_head_on_objects(
            r51.ResidualCrossViewAttentionHead, co_qcal, co_gal, (1, 2, 3, 4, 5, 6, 7), 5400, device, 18, 1.5e-3
        )
        la_cal, _ = r51.score_head_on_subset(hd_la, al_qcal, proto_al_t, device)
        la_evl, _ = r51.score_head_on_subset(hd_la, al_qevl, proto_al_t, device)
        la_fname = f"{bname.replace('-', '_')}_LearnedAttn_COIL.pt"
        la_path = WEIGHTS_DIR / la_fname
        torch.save(
            dict(
                backbone=bname, arch="ResidualCrossViewAttentionHead", dim=int(al_gal.shape[-1]),
                train_dataset="COIL-100", train_seed=5400, n_epochs=18, lr=1.5e-3,
                state_dict={k: v.detach().cpu() for k, v in hd_la.state_dict().items()},
            ),
            la_path,
        )
        head_weights_manifest[la_fname] = dict(
            bytes=la_path.stat().st_size, sha256=bc.sha256_file(la_path),
            params=int(n_la), train_wall_s=dt_la,
        )
        del hd_la

        hd_qg, n_qg, dt_qg = r51.train_head_on_objects(
            r51.SubspaceQualityGateHead, co_qcal, co_gal, (3, 5, 6, 7), 5200, device, 18, 2.0e-3
        )
        qg_cal, _ = r51.score_head_on_subset(hd_qg, al_qcal, proto_al_t, device)
        qg_evl, _ = r51.score_head_on_subset(hd_qg, al_qevl, proto_al_t, device)
        qg_fname = f"{bname.replace('-', '_')}_QualityGate_COIL.pt"
        qg_path = WEIGHTS_DIR / qg_fname
        torch.save(
            dict(
                backbone=bname, arch="SubspaceQualityGateHead", dim=int(al_gal.shape[-1]),
                train_dataset="COIL-100", train_seed=5200, n_epochs=18, lr=2.0e-3,
                state_dict={k: v.detach().cpu() for k, v in hd_qg.state_dict().items()},
            ),
            qg_path,
        )
        head_weights_manifest[qg_fname] = dict(
            bytes=qg_path.stat().st_size, sha256=bc.sha256_file(qg_path),
            params=int(n_qg), train_wall_s=dt_qg,
        )
        del hd_qg
        torch.cuda.empty_cache()

        rx_specs = [
            (f"{bname}_LearnedAttn_COIL", la_cal, la_evl, la_fname, None),
            (f"{bname}_QualityGate_COIL", qg_cal, qg_evl, qg_fname, None),
            (f"{bname}_Frozen_FA", lf_cal["feature_avg"], lf_evl["feature_avg"], None, None),
            (f"{bname}_Frozen_CP", lf_cal["common_pose"], lf_evl["common_pose"], None, None),
            (f"{bname}_Frozen_SR", sr_cal, sr_evl, None, sr_route),
        ]

        for rname, c_sc, e_sc, w_fname, route_s in rx_specs:
            betas, bstat, u_cal_obj, u_ev_obj, acc_ev_obj, half_betas = fit_dev_betas_and_eval(c_sc, e_sc)
            n_cap = sum(1 for v in bstat.values() if v == "upper_bound")
            assert n_cap == 0, f"Unexpected beta cap saturation on {rname}: {bstat}"

            u_dev_mean_8 = u_ev_obj.mean(axis=0)
            acc_dev_mean_8 = acc_ev_obj.mean(axis=0)
            roots_dev = bc.compute_switching_roots_exact(u_dev_mean_8, "110")
            assert roots_dev["valid"] and roots_dev["nondegenerate_band"], f"Invalid DEV switching band on {rname}: {roots_dev}"
            g2g3 = bc.compute_r28_g2_g3_k3(u_dev_mean_8)

            pol_bundle = {}
            pol_public = {}
            # 1. Receiver-specific DEV midpoint
            p_mid = bc.freeze_exact_policy_entry(tbl16, u_dev_mean_8, roots_dev["w_mid_exact"], "110")
            pol_bundle["w_mid_dev"] = p_mid
            pol_public["w_mid_dev"] = {k: v for k, v in p_mid.items() if not k.endswith("_b64")}

            # 2. Common application weights & diagnostic grid
            for wkey, wfrac in COMMON_W_GRID:
                pw = bc.freeze_exact_policy_entry(tbl16, u_dev_mean_8, wfrac, "110")
                pol_bundle[wkey] = pw
                pol_public[wkey] = {k: v for k, v in pw.items() if not k.endswith("_b64")}

            roots_serial = {k: v for k, v in roots_dev.items() if k != "w_mid_exact"}
            rec_common = dict(
                receiver=rname,
                backbone=bname,
                weight_file=w_fname,
                sr_route=route_s,
                betas={str(k): v for k, v in betas.items()},
                beta_status={str(k): v for k, v in bstat.items()},
                half_split_beta_stability=half_betas,
                dev_u_eval_mean_8=[float(x) for x in u_dev_mean_8],
                dev_acc_eval_mean_8=[float(x) for x in acc_dev_mean_8],
                dev_acc1=float(np.mean([acc_dev_mean_8[1], acc_dev_mean_8[2], acc_dev_mean_8[4]])),
                dev_acc2=float(np.mean([acc_dev_mean_8[3], acc_dev_mean_8[5], acc_dev_mean_8[6]])),
                dev_acc3=float(acc_dev_mean_8[7]),
                dev_g2g3=g2g3,
                dev_roots=roots_serial,
            )
            receivers_bundle[rname] = dict(**rec_common, policies=pol_bundle)
            receivers_public[rname] = dict(**rec_common, policies=pol_public)
            dev_eval_store[rname] = dict(u_ev_obj=u_ev_obj, acc_ev_obj=acc_ev_obj, roots=roots_serial)
            k_npz = rname.replace("-", "_")
            dev_npz[f"{k_npz}__u_eval_obj_8"] = u_ev_obj
            dev_npz[f"{k_npz}__acc_eval_obj_8"] = acc_ev_obj

            print(
                f"  [FROZEN DEV] {rname:30s} | betas=({betas[1]:.2f},{betas[2]:.2f},{betas[3]:.2f}) [{n_cap}/3 cap] | "
                f"Acc1/3={100*rec_common['dev_acc1']:5.2f}/{100*rec_common['dev_acc3']:5.2f}% | "
                f"u3={u_dev_mean_8[7]:.4f} | K={roots_dev['K']:.4f} | w_mid={roots_dev['w_mid']:.4f} | "
                f"width={roots_dev['width']:.4f} | static@mid={p_mid['best_static_action']}",
                flush=True,
            )

    # Compute DEV pre-unseal benchmark predictions (strictly on ALOI-CALIB)
    bw = bc.build_bootstrap_weights(100, 20_000, seed=20261255)
    dev_predictions = {}
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        la_name = f"{bname}_LearnedAttn_COIL"
        qg_name = f"{bname}_QualityGate_COIL"
        la_pol = bc.consume_frozen_policy_entry(tbl16, receivers_bundle[la_name]["policies"]["w_mid_dev"])
        qg_pol = bc.consume_frozen_policy_entry(tbl16, receivers_bundle[qg_name]["policies"]["w_mid_dev"])
        la_u = bc.eval_consumed_policy_per_object(dev_eval_store[la_name]["u_ev_obj"], la_pol)
        qg_u = bc.eval_consumed_policy_per_object(dev_eval_store[qg_name]["u_ev_obj"], qg_pol)
        d_f6 = (la_u["full"] - la_u["six"]) - (qg_u["full"] - qg_u["six"])
        d_fst = (la_u["full"] - la_u["static"]) - (qg_u["full"] - qg_u["static"])
        dev_predictions[bname] = dict(
            delta_full_minus_six=bc.paired_object_inference(d_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater"),
            delta_full_minus_static=bc.paired_object_inference(d_fst, bw, perm_seed=20261254, n_perm=100_000, direction="greater"),
            delta_K_point=float(receivers_public[la_name]["dev_roots"]["K"] - receivers_public[qg_name]["dev_roots"]["K"]),
            delta_width_point=float(receivers_public[la_name]["dev_roots"]["width"] - receivers_public[qg_name]["dev_roots"]["width"]),
            delta_w_mid_point=float(receivers_public[la_name]["dev_roots"]["w_mid"] - receivers_public[qg_name]["dev_roots"]["w_mid"]),
        )
        print(
            f"  [DEV PRED {bname:13s}] d(F-6)={dev_predictions[bname]['delta_full_minus_six']['mean']:+.5f} "
            f"CI95={dev_predictions[bname]['delta_full_minus_six']['ci95']} | "
            f"dK={dev_predictions[bname]['delta_K_point']:+.4f} | dW={dev_predictions[bname]['delta_width_point']:+.4f} | "
            f"dw_mid={dev_predictions[bname]['delta_w_mid_point']:+.4f}",
            flush=True,
        )

    # Assemble & write local frozen bundle + public manifest
    payload = dict(
        schema_version="R54_FROZEN_BUNDLE_v1",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dev_train_cohort="COIL-100 (100 objects, cal views)",
        dev_calib_cohort="ALOI-CALIB (ranks 1..100, 100 objects)",
        target_confirm_cohort="ALOI-BIFURC-CONFIRM (ranks 201..300, 100 objects, UNEXTRACTED)",
        beta_cap=BETA_CAP,
        l2_cfg=r51.L2_CFG,
        seeds=list(r51.SEEDS),
        horizon_H=16,
        pair_label="110",
        backbone_sha256=backbone_hashes,
        head_weights_sha256=head_weights_manifest,
        receivers=receivers_bundle,
    )
    bc.assert_all_finite_tree(payload)
    content_sha = bc.sha256_bytes(bc.canonical_json_bytes(payload))
    full_bundle = dict(bundle_content_sha256=content_sha, payload=payload)

    bundle_path = LOCK_LOCAL_DIR / "frozen_decision_bundle.json"
    bundle_bytes = (json.dumps(full_bundle, indent=2, sort_keys=True) + "\n").encode("utf-8")
    bundle_path.write_bytes(bundle_bytes)
    bundle_file_sha = bc.sha256_bytes(bundle_bytes)

    prereg_path = WT / "rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md"
    public_manifest = dict(
        schema_version="R54_PUBLIC_MANIFEST_v1",
        created_utc=payload["created_utc"],
        preregistration_sha256=bc.sha256_file(prereg_path) if prereg_path.exists() else None,
        bundle_file_sha256=bundle_file_sha,
        bundle_file_bytes=len(bundle_bytes),
        bundle_content_sha256=content_sha,
        aloi_tar_expected_sha256=bc.ALOI_TAR_EXPECTED_SHA256,
        aloi_tar_expected_bytes=bc.ALOI_TAR_EXPECTED_BYTES,
        confirm_cohort_ranks="201..300 (R28-ALOI-v1 SHA-256 permutation)",
        confirm_cohort_ids_sha256=bc.sha256_bytes(bc.canonical_json_bytes(bc.aloi_bifurc_confirm_ids_201_300())),
        beta_cap=BETA_CAP,
        l2_cfg=r51.L2_CFG,
        seeds=list(r51.SEEDS),
        horizon_H=16,
        pair_label="110",
        backbone_sha256=backbone_hashes,
        head_weights_sha256=head_weights_manifest,
        dev_predictions=dev_predictions,
        receivers=receivers_public,
    )
    bc.assert_all_finite_tree(public_manifest)
    manifest_path = R54_DIR / "frozen_bundle_public_manifest.json"
    manifest_path.write_text(json.dumps(public_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Immediately self-verify bundle & manifest via blind consumer!
    _, verified_consumed = bc.verify_bundle_and_weights(bundle_path, manifest_path, WEIGHTS_DIR)
    assert len(verified_consumed) == 10

    np.savez_compressed(R54_DIR / "r54_dev_calib_utilities.npz", **dev_npz)
    wall = time.monotonic() - T0
    freeze_summary = dict(
        step="R54_DEV_TRAIN_AND_FREEZE",
        status="PASS",
        gpu_name=gpu_name,
        total_wall_s=round(wall, 2),
        gpu_minutes=round(wall / 60.0, 4),
        peak_vram_gib=round(peak_vram_gib, 3),
        bundle_file_sha256=bundle_file_sha,
        bundle_content_sha256=content_sha,
        n_receivers=len(receivers_public),
        total_betas_at_cap=0,
        extract_meta=extract_meta,
        dev_predictions=dev_predictions,
    )
    (R54_DIR / "r54_dev_freeze_summary.json").write_text(json.dumps(freeze_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[R54-DEV-FREEZE] COMPLETE in {wall:.1f}s ({wall/60.0:.4f} GPU-min), peak={peak_vram_gib:.2f} GiB | bundle_sha={bundle_file_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
