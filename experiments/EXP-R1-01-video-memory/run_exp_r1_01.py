#!/usr/bin/env python3
"""
EXP-R1-01: Video State Communication — Decoupling Display-Now vs. Long-Term Memory Consolidation
under Equal-Mean Anchor Waiting Distributions on Official ETHZ DAVIS-2017 Multi-Instance Masks.

Strictly enforces pre-registered protocol rounds/round1/experiments/R1_S4_PREREGISTERED_PROTOCOL.md:
  - Split isolation: --split dev ONLY reads davis2017_annotated_dev.json and saves frozen_dev_params.json;
    --split confirm_holdout loads frozen_dev_params.json without retuning.
  - Part A: Counterfactual single-write impulse response g_k (k=1..6) at pre-fixed frame indices t0 in {6,14,22}
    with identical frame-t0 display output, measuring exact human multi-instance pixel IoU difference.
  - Part B: Full-sequence online replay under equal-mean anchor interval channels C_A (D=4 deterministic)
    vs C_B (D in {1,7} equiprobable, E[D]=4), testing against Reviewer's Deadliest Baseline
    (Channel-Conditioned Confidence-Gated EMA) and Shuffle-Channel Control.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

WT_ROOT = Path(__file__).resolve().parents[2]
OVERNIGHT_CODE = WT_ROOT.parents[1] / "l1_l2_img_video_overnight_20261226" / "code"
for p in (str(WT_ROOT / "experiments"), str(OVERNIGHT_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_eval import FrozenEvaluator, load_frozen_vae_and_var, vae_decode_continuous, vae_encode_continuous  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402


def compute_multi_object_iou(pred_labels: np.ndarray, gt_mask: np.ndarray, obj_ids: list[int]) -> float:
    """Official DAVIS frame multi-object mean Jaccard IoU (in percentage points 0..100)."""
    ious = []
    for oid in obj_ids:
        p = pred_labels == oid
        g = gt_mask == oid
        union = int(np.logical_or(p, g).sum())
        if union == 0:
            ious.append(100.0)
        else:
            inter = int(np.logical_and(p, g).sum())
            ious.append(100.0 * inter / union)
    return float(np.mean(ious))


def build_spatial_penalty(device: torch.device) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(torch.arange(16, device=device), torch.arange(16, device=device), indexing="ij"), dim=-1)
    pts = coords.reshape(256, 2).float() / 16.0
    dist_sq = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(dim=-1)  # [256, 256]
    return dist_sq


@torch.no_grad()
def query_memory_mask(
    feat_t: torch.Tensor,          # [256, 384] normalized
    k_anchor: torch.Tensor,        # [256, 384]
    v_anchor: torch.Tensor,        # [256, C]
    k_work: torch.Tensor,          # [256, 384]
    v_work: torch.Tensor,          # [256, C]
    dist_sq: torch.Tensor,         # [256, 256]
    orig_hw: tuple[int, int],
) -> tuple[np.ndarray, torch.Tensor, float]:
    """Query persistent spatial memory (15% anchor prior + 85% dynamic working memory).
    Returns:
      pred_hw: [H, W] int32 predicted object IDs
      q_soft_16: [256, C] soft label probabilities on 16x16 grid
      conf_score: scalar receiver self-confidence in [0, 1] (observable without GT!)
    """
    logits_anc = 18.0 * (feat_t @ k_anchor.T) - 3.0 * dist_sq
    attn_anc = F.softmax(logits_anc, dim=-1)
    prob_anc = attn_anc @ v_anchor  # [256, C]

    logits_wrk = 18.0 * (feat_t @ k_work.T) - 2.2 * dist_sq
    attn_wrk = F.softmax(logits_wrk, dim=-1)
    prob_wrk = attn_wrk @ v_work    # [256, C]

    prob_16 = 0.15 * prob_anc + 0.85 * prob_wrk
    prob_16 = prob_16 / prob_16.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    # Receiver observable confidence: foreground token similarity to anchor & prediction margin
    fg_weight = (1.0 - prob_16[:, 0]).clamp_min(0.0)
    fg_mass = fg_weight.sum().item()
    max_sim_anc = (feat_t @ k_anchor.T).max(dim=-1).values
    top2 = torch.topk(prob_16, k=min(2, prob_16.shape[1]), dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]) if top2.shape[1] >= 2 else top2[:, 0]
    if fg_mass > 1e-3:
        sim_score = float(((max_sim_anc * fg_weight).sum() / fg_mass).item())
        m_score = float(((margin * fg_weight).sum() / fg_mass).item())
    else:
        sim_score = float(max_sim_anc.mean().item())
        m_score = float(margin.mean().item())
    conf_score = 0.6 * sim_score + 0.4 * m_score

    c_dim = prob_16.shape[1]
    prob_grid = prob_16.T.reshape(1, c_dim, 16, 16)
    prob_up = F.interpolate(prob_grid, size=orig_hw, mode="bilinear", align_corners=False)[0]
    pred_idx = prob_up.argmax(dim=0).cpu().numpy().astype(np.int32)
    return pred_idx, prob_16, conf_score


@torch.no_grad()
def corrupt_latent_wireless(
    z_clean: torch.Tensor,         # [1, 32, 16, 16]
    z_prev_rx: torch.Tensor,       # [1, 32, 16, 16]
    rng: np.random.Generator,
    snr_db: float,
    burst_block_drop_prob: float,
) -> tuple[torch.Tensor, float]:
    """4x4 subband/spatial-block Rayleigh fading + AWGN + burst block erasure (concealed by previous latent)."""
    sig_pow = float(z_clean.pow(2).mean().item())
    noise_std = np.sqrt(max(sig_pow, 1e-6) * (10.0 ** (-snr_db / 10.0)))
    # 4x4 block Rayleigh amplitude
    h_blk = np.sqrt(0.5 * (rng.standard_normal((4, 4)) ** 2 + rng.standard_normal((4, 4)) ** 2))
    drop_blk = rng.random((4, 4)) < burst_block_drop_prob
    h_t = torch.from_numpy(h_blk).to(z_clean.device, dtype=torch.float32)
    d_t = torch.from_numpy(drop_blk).to(z_clean.device)

    h_full = h_t.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)[None, None, :, :]
    d_full = d_t.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)[None, None, :, :]

    noise = torch.from_numpy(rng.standard_normal(z_clean.shape).astype(np.float32)).to(z_clean.device) * noise_std
    # MMSE-equalized block channel
    snr_lin = 10.0 ** (snr_db / 10.0)
    y = h_full * z_clean + noise
    w_mmse = h_full / (h_full.pow(2) + 1.0 / snr_lin)
    z_eq = w_mmse * y
    z_rx = torch.where(d_full, z_prev_rx, z_eq)
    obs_ch_quality = float(((1.0 - d_t.float()) * (h_t.pow(2) / (h_t.pow(2) + 1.0 / snr_lin))).mean().item())
    return z_rx, obs_ch_quality


def mask_to_soft16(gt_mask: np.ndarray, class_values: list[int], device: torch.device) -> torch.Tensor:
    """Convert [H, W] integer mask into [256, C] area-pooled probabilities on 16x16 grid."""
    c_dim = len(class_values)
    oh = np.zeros((1, c_dim, gt_mask.shape[0], gt_mask.shape[1]), dtype=np.float32)
    for c_idx, val in enumerate(class_values):
        oh[0, c_idx] = (gt_mask == val).astype(np.float32)
    t_oh = torch.from_numpy(oh).to(device)
    pooled = F.adaptive_avg_pool2d(t_oh, (16, 16))[0]  # [C, 16, 16]
    p16 = pooled.reshape(c_dim, 256).T
    return p16 / p16.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def generate_anchor_schedule(T: int, mode: str, rng: np.random.Generator) -> list[bool]:
    """Both C_A and C_B have exact expected inter-anchor interval E[D] = 4."""
    is_anc = [False] * T
    is_anc[0] = True
    t = 0
    while t < T:
        d = 4 if mode == "C_A" else int(rng.choice([1, 7]))
        t += d
        if t < T:
            is_anc[t] = True
    return is_anc


def remaining_hazard_weights(channel_label: str, age_since_anchor: int) -> np.ndarray:
    """Exact conditional survival P(D - age > k | D > age, C) for future steps k = 1..6.
    Under C_A: D = 4 deterministic -> remaining = max(0, 4 - age).
    Under C_B: D in {1, 7} equiprobable:
      - If age == 0: P(D > k) = 1.0 for k=0, and for k>=1 only D=7 branch survives -> P(D > k) = 0.5 for k=1..6!
      - If age >= 1: receiver causally knows anchor did NOT arrive at age=1, so D MUST be 7!
        Remaining wait is 7 - age, so P(7 - age > k) = 1.0 for k < 7 - age else 0.0!
    """
    w = np.zeros(6, dtype=np.float64)
    if channel_label == "C_A":
        rem = max(0, 4 - age_since_anchor)
        for k in range(1, 7):
            w[k - 1] = 1.0 if k < rem else 0.0
    else:
        if age_since_anchor == 0:
            w[:] = 0.5
        else:
            rem = max(0, 7 - age_since_anchor)
            for k in range(1, 7):
                w[k - 1] = 1.0 if k < rem else 0.0
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--max-videos", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35, device)

    seqs = load_locked_manifest(
        WT_ROOT,
        "davis2017_annotated_dev.json",
        "davis2017_annotated_confirm_holdout.json",
        args.split,
        "seq_id",
    )
    # Deterministic selection: prioritize multi-object sequences on dev if > max_videos
    if args.split == "dev" and len(seqs) > args.max_videos:
        seqs = sorted(seqs, key=lambda r: (-int(r["num_objects"]), str(r["seq_id"])))[: args.max_videos]
    else:
        seqs = seqs[: args.max_videos]

    print(f"[EXP-R1-01] Split={args.split}, N_videos={len(seqs)}, device={device}", flush=True)
    vae, _ = load_frozen_vae_and_var(device)
    ev = FrozenEvaluator(device)
    dist_sq = build_spatial_penalty(device)

    # Pre-encode clean & corrupted frame sequences deterministically per video
    impulse_events_by_seq: dict[str, list[np.ndarray]] = {}
    cached_videos = []

    for v_idx, rec in enumerate(seqs):
        sid = rec["seq_id"]
        jpgs = sorted((WT_ROOT / rec["jpg_dir_rel"]).glob("*.jpg"))[: args.max_frames]
        pngs = sorted((WT_ROOT / rec["ann_dir_rel"]).glob("*.png"))[: args.max_frames]
        T = len(jpgs)
        obj_ids = [int(x) for x in rec["object_ids"]]
        class_values = [0] + obj_ids

        gt_masks = [np.asarray(Image.open(p), dtype=np.int32) for p in pngs]
        orig_hw = gt_masks[0].shape[:2]

        imgs_256 = []
        for p in jpgs:
            im = Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC)
            imgs_256.append(torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0))
        x_clean = torch.stack(imgs_256, dim=0).to(device)  # [T, 3, 256, 256]

        z_clean = vae_encode_continuous(vae, x_clean)      # [T, 32, 16, 16]
        f_clean = ev.dino_tokens(x_clean)[:, 1:]           # [T, 256, 384]
        v_gt_16 = [mask_to_soft16(m, class_values, device) for m in gt_masks]

        # Generate paired wireless corrupted stream (seed tied strictly to seq_id!)
        seed_seq = int.from_bytes(sid.encode("utf-8"), "little") % (2**31 - 1)
        rng_ch = np.random.default_rng(20261227 ^ seed_seq)

        z_rx_list = [z_clean[0:1]]
        ch_qual_list = [1.0]
        event_slots = {6, 14, 22}
        for t in range(1, T):
            is_bad = t in event_slots
            snr_t = -1.0 if is_bad else 5.0
            drop_p = 0.50 if is_bad else 0.15
            z_rx_t, q_ch = corrupt_latent_wireless(z_clean[t : t + 1], z_rx_list[-1], rng_ch, snr_t, drop_p)
            z_rx_list.append(z_rx_t)
            ch_qual_list.append(q_ch)

        z_rx_all = torch.cat(z_rx_list, dim=0)
        x_rx_all = vae_decode_continuous(vae, z_rx_all)
        f_rx_all = ev.dino_tokens(x_rx_all)[:, 1:]  # [T, 256, 384]

        # --- Part A: Single-write counterfactual impulse response g_1..g_6 ---
        k_anc = f_clean[0].clone()
        v_anc = v_gt_16[0].clone()
        k_wrk = k_anc.clone()
        v_wrk = v_anc.clone()

        seq_g_curves = []
        for t in range(1, T):
            pred_idx, q_soft, conf_s = query_memory_mask(f_rx_all[t], k_anc, v_anc, k_wrk, v_wrk, dist_sq, orig_hw)
            if t in event_slots and (t + 6) < T:
                # Branch 1: FULL WRITE at t (a_t = 1.0) vs Branch 2: FREEZE at t (a_t = 0.0)
                # Note: frame t display pred_idx is IDENTICAL across both branches!
                kw_w = F.normalize(f_rx_all[t], dim=-1)
                vw_w = q_soft.clone()
                kw_f = k_wrk.clone()
                vw_f = v_wrk.clone()
                g_vec = np.zeros(6, dtype=np.float64)
                for k in range(1, 7):
                    tk = t + k
                    p_w, qw_next, _ = query_memory_mask(f_rx_all[tk], k_anc, v_anc, kw_w, vw_w, dist_sq, orig_hw)
                    p_f, qf_next, _ = query_memory_mask(f_rx_all[tk], k_anc, v_anc, kw_f, vw_f, dist_sq, orig_hw)
                    pred_map_w = np.array(class_values, dtype=np.int32)[p_w]
                    pred_map_f = np.array(class_values, dtype=np.int32)[p_f]
                    iou_w = compute_multi_object_iou(pred_map_w, gt_masks[tk], obj_ids)
                    iou_f = compute_multi_object_iou(pred_map_f, gt_masks[tk], obj_ids)
                    g_vec[k - 1] = iou_w - iou_f
                    # Subsequent steps use identical gentle passive tracking update (0.20)
                    kw_w = F.normalize(0.80 * kw_w + 0.20 * f_rx_all[tk], dim=-1)
                    vw_w = 0.80 * vw_w + 0.20 * qw_next
                    kw_f = F.normalize(0.80 * kw_f + 0.20 * f_rx_all[tk], dim=-1)
                    vw_f = 0.80 * vw_f + 0.20 * qf_next
                seq_g_curves.append(g_vec)

            # Advance baseline trajectory to next event
            k_wrk = F.normalize(0.75 * k_wrk + 0.25 * f_rx_all[t], dim=-1)
            v_wrk = 0.75 * v_wrk + 0.25 * q_soft

        if seq_g_curves:
            impulse_events_by_seq[sid] = seq_g_curves

        cached_videos.append({
            "seq_id": sid,
            "T": T,
            "obj_ids": obj_ids,
            "class_values": np.array(class_values, dtype=np.int32),
            "orig_hw": orig_hw,
            "gt_masks": gt_masks,
            "f_clean": f_clean.cpu(),
            "f_rx": f_rx_all.cpu(),
            "v_gt_16": [v.cpu() for v in v_gt_16],
            "ch_qual": ch_qual_list,
            "seed_seq": seed_seq,
        })

    # Summarize Part A at STRICT video-sequence level
    seq_g_means = np.stack([np.mean(v, axis=0) for v in impulse_events_by_seq.values()], axis=0)  # [N_seq, 6]
    S_vec = seq_g_means[:, 0] + seq_g_means[:, 1]
    T_vec = seq_g_means[:, 2:6].sum(axis=1)
    VA_vec = seq_g_means[:, 0:3].sum(axis=1)
    VB_vec = 0.5 * seq_g_means[:, 0:6].sum(axis=1)

    # --- Pre-flight sanity check ---
    assert len(cached_videos) >= 5, "Too few videos"

    # --- Part B: Online policy evaluation & dev calibration ---
    def eval_online_policy(
        vrec: dict,
        true_channel: str,
        believed_channel: str,
        policy_kind: str,
        alpha_val: float = 0.0,
        tau_val: float = 0.0,
        g_profile: np.ndarray | None = None,
    ) -> float:
        T = vrec["T"]
        rng_anc = np.random.default_rng(991122 ^ vrec["seed_seq"] ^ (1 if true_channel == "C_A" else 2))
        anc_sched = generate_anchor_schedule(T, true_channel, rng_anc)

        f_clean = vrec["f_clean"].to(device)
        f_rx = vrec["f_rx"].to(device)
        cvals = vrec["class_values"]
        obj_ids = vrec["obj_ids"]
        orig_hw = vrec["orig_hw"]

        k_anc = f_clean[0].clone()
        v_anc = vrec["v_gt_16"][0].to(device).clone()
        k_wrk = k_anc.clone()
        v_wrk = v_anc.clone()
        age = 0
        frame_ious = []

        for t in range(1, T):
            if anc_sched[t]:
                # Reliable anchor frame arrives: clean feature + reliable reference mask resets memory
                k_anc = f_clean[t].clone()
                v_anc = vrec["v_gt_16"][t].to(device).clone()
                k_wrk = k_anc.clone()
                v_wrk = v_anc.clone()
                age = 0
                pred_idx, _, _ = query_memory_mask(f_clean[t], k_anc, v_anc, k_wrk, v_wrk, dist_sq, orig_hw)
                frame_ious.append(compute_multi_object_iou(cvals[pred_idx], vrec["gt_masks"][t], obj_ids))
                continue

            age += 1
            pred_idx, q_soft, conf_s = query_memory_mask(f_rx[t], k_anc, v_anc, k_wrk, v_wrk, dist_sq, orig_hw)
            frame_ious.append(compute_multi_object_iou(cvals[pred_idx], vrec["gt_masks"][t], obj_ids))

            obs_score = 0.5 * conf_s + 0.5 * vrec["ch_qual"][t]
            if policy_kind == "never":
                a_t = 0.0
            elif policy_kind == "always":
                a_t = 1.0
            elif policy_kind == "ema_conf":
                a_t = alpha_val if obs_score >= tau_val else 0.0
            elif policy_kind == "horizon_hazard":
                assert g_profile is not None
                # Modulate short-term vs long-term drift using observable quality obs_score & remaining anchor survival
                hz = remaining_hazard_weights(believed_channel, age)
                # Higher obs_score scales up short-term gain and scales down long-term drift penalty
                qual_shift = obs_score - tau_val
                pred_g = g_profile + qual_shift * np.array([2.0, 1.5, 1.0, 0.8, 0.6, 0.5])
                v_hat = float(np.dot(hz, pred_g))
                a_t = alpha_val if v_hat > 0.0 else 0.0
            else:
                raise ValueError(policy_kind)

            if a_t > 0.0:
                k_wrk = F.normalize((1.0 - a_t) * k_wrk + a_t * f_rx[t], dim=-1)
                v_wrk = (1.0 - a_t) * v_wrk + a_t * q_soft

        return float(np.mean(frame_ious))

    if args.split == "dev":
        # Exhaustive grid search on dev for Deadliest Baseline (Channel-Conditioned Conf-EMA) & Global Fixed EMA
        alphas = [0.0, 0.1, 0.25, 0.5, 1.0]
        taus = [0.0, 0.50, 0.60, 0.68, 0.75, 0.82]

        best_global_alpha, best_global_score = 0.0, -1e9
        for a in alphas:
            sc = np.mean([
                0.5 * (eval_online_policy(v, "C_A", "C_A", "ema_conf", a, 0.0) + eval_online_policy(v, "C_B", "C_B", "ema_conf", a, 0.0))
                for v in cached_videos
            ])
            if sc > best_global_score:
                best_global_score, best_global_alpha = float(sc), float(a)

        best_ch_params = {}
        for ch in ["C_A", "C_B"]:
            best_pair, best_sc = (0.0, 0.0), -1e9
            for a in alphas:
                for tau in taus:
                    sc = np.mean([eval_online_policy(v, ch, ch, "ema_conf", a, tau) for v in cached_videos])
                    if sc > best_sc:
                        best_sc, best_pair = float(sc), (float(a), float(tau))
            best_ch_params[ch] = {"alpha": best_pair[0], "tau": best_pair[1], "dev_mean_iou": best_sc}

        mean_g_dev = seq_g_means.mean(axis=0)
        best_hz_pair, best_hz_sc = (0.25, 0.60), -1e9
        for a in [0.15, 0.25, 0.4, 0.6]:
            for tau in taus:
                sc = np.mean([
                    0.5 * (
                        eval_online_policy(v, "C_A", "C_A", "horizon_hazard", a, tau, mean_g_dev)
                        + eval_online_policy(v, "C_B", "C_B", "horizon_hazard", a, tau, mean_g_dev)
                    )
                    for v in cached_videos
                ])
                if sc > best_hz_sc:
                    best_hz_sc, best_hz_pair = float(sc), (float(a), float(tau))

        frozen_params = {
            "best_global_alpha": best_global_alpha,
            "channel_cond_conf_ema": best_ch_params,
            "horizon_hazard": {
                "alpha": best_hz_pair[0],
                "tau": best_hz_pair[1],
                "mean_g_profile_dev": mean_g_dev.tolist(),
            },
        }
        (out_dir / "frozen_dev_params.json").write_text(json.dumps(frozen_params, indent=2))
    else:
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        frozen_params = json.loads(Path(args.frozen_params).read_text())

    # Final paired evaluation across all videos
    rows_csv = []
    mean_g_prof = np.array(frozen_params["horizon_hazard"]["mean_g_profile_dev"], dtype=np.float64)
    hz_a = float(frozen_params["horizon_hazard"]["alpha"])
    hz_tau = float(frozen_params["horizon_hazard"]["tau"])
    glob_a = float(frozen_params["best_global_alpha"])

    for v in cached_videos:
        sid = v["seq_id"]
        g_seq = np.mean(impulse_events_by_seq[sid], axis=0) if sid in impulse_events_by_seq else np.zeros(6)
        row = {
            "seq_id": sid,
            "num_objects": len(v["obj_ids"]),
            "T": v["T"],
            "g1": float(g_seq[0]),
            "g2": float(g_seq[1]),
            "g3": float(g_seq[2]),
            "g4": float(g_seq[3]),
            "g5": float(g_seq[4]),
            "g6": float(g_seq[5]),
            "S_short_12": float(g_seq[0] + g_seq[1]),
            "T_long_36": float(g_seq[2:6].sum()),
            "V_CA_D4": float(g_seq[0:3].sum()),
            "V_CB_D17": float(0.5 * g_seq[0:6].sum()),
        }
        for ch in ["C_A", "C_B"]:
            other_ch = "C_B" if ch == "C_A" else "C_A"
            ch_a = float(frozen_params["channel_cond_conf_ema"][ch]["alpha"])
            ch_tau = float(frozen_params["channel_cond_conf_ema"][ch]["tau"])
            row[f"{ch}_never"] = eval_online_policy(v, ch, ch, "never")
            row[f"{ch}_always"] = eval_online_policy(v, ch, ch, "always")
            row[f"{ch}_global_ema"] = eval_online_policy(v, ch, ch, "ema_conf", glob_a, 0.0)
            row[f"{ch}_deadliest_ch_conf_ema"] = eval_online_policy(v, ch, ch, "ema_conf", ch_a, ch_tau)
            row[f"{ch}_horizon_hazard"] = eval_online_policy(v, ch, ch, "horizon_hazard", hz_a, hz_tau, mean_g_prof)
            row[f"{ch}_shuffle_channel"] = eval_online_policy(v, ch, other_ch, "horizon_hazard", hz_a, hz_tau, mean_g_prof)
        rows_csv.append(row)

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)

    def col(k: str) -> np.ndarray:
        return np.array([r[k] for r in rows_csv], dtype=np.float64)

    pooled_hz = 0.5 * (col("C_A_horizon_hazard") + col("C_B_horizon_hazard"))
    pooled_deadliest = 0.5 * (col("C_A_deadliest_ch_conf_ema") + col("C_B_deadliest_ch_conf_ema"))
    pooled_global = 0.5 * (col("C_A_global_ema") + col("C_B_global_ema"))
    pooled_shuf = 0.5 * (col("C_A_shuffle_channel") + col("C_B_shuffle_channel"))

    summary = {
        "experiment_id": "EXP-R1-01",
        "split": args.split,
        "n_independent_videos": len(rows_csv),
        "elapsed_sec": time.time() - t0_wall,
        "frozen_params_used": frozen_params,
        "partA_impulse_response": {
            "g_k_means_pp": [float(col(f"g{k}").mean()) for k in range(1, 7)],
            "S_short_12_pp_frame": paired_bootstrap_ci(S_vec),
            "T_long_36_pp_frame": paired_bootstrap_ci(T_vec),
            "V_CA_D4_pp_frame": paired_bootstrap_ci(VA_vec),
            "V_CB_D17_pp_frame": paired_bootstrap_ci(VB_vec),
            "VA_minus_VB": paired_bootstrap_ci(VA_vec - VB_vec),
            "sign_flipped": bool(float(VA_vec.mean()) * float(VB_vec.mean()) < 0.0),
        },
        "partB_online_trajectory_iou_pp": {
            "C_A_never": paired_bootstrap_ci(col("C_A_never")),
            "C_A_always": paired_bootstrap_ci(col("C_A_always")),
            "C_A_global_ema": paired_bootstrap_ci(col("C_A_global_ema")),
            "C_A_deadliest_ch_conf_ema": paired_bootstrap_ci(col("C_A_deadliest_ch_conf_ema")),
            "C_A_horizon_hazard": paired_bootstrap_ci(col("C_A_horizon_hazard")),
            "C_B_never": paired_bootstrap_ci(col("C_B_never")),
            "C_B_always": paired_bootstrap_ci(col("C_B_always")),
            "C_B_global_ema": paired_bootstrap_ci(col("C_B_global_ema")),
            "C_B_deadliest_ch_conf_ema": paired_bootstrap_ci(col("C_B_deadliest_ch_conf_ema")),
            "C_B_horizon_hazard": paired_bootstrap_ci(col("C_B_horizon_hazard")),
            "paired_diff_horizon_minus_deadliest_pooled": paired_bootstrap_ci(pooled_hz - pooled_deadliest),
            "paired_diff_horizon_minus_global_ema_pooled": paired_bootstrap_ci(pooled_hz - pooled_global),
            "paired_diff_horizon_minus_shuffle_pooled": paired_bootstrap_ci(pooled_hz - pooled_shuf),
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
