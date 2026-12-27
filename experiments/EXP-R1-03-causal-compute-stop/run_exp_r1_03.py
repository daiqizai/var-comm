#!/usr/bin/env python3
"""
EXP-R1-03: Causal Optimal Stopping of Receiver Generative Restoration Compute Budget
vs. Equal-Split Half-Compute Baseline on Natural Chronological Video Windows.

Strictly enforces pre-registered protocol rounds/round1/experiments/R1_S4_PREREGISTERED_PROTOCOL.md:
  - Natural chronological 4-frame windows from disjoint video sequences (zero artificial reordering!).
  - Every frame transmits a reliable coarse VAR prefix (scales 0..4 = 55 tokens) + an unreliable fine-scale
    detail packet (scales 5..9 = 625 tokens) over non-degenerate equal-loss-count Markov channels:
      C_1 = 0.8 * Cluster({1,2},{3,4}) + 0.2 * Spread({1,3},{2,4})
      C_2 = 0.2 * Cluster({1,2},{3,4}) + 0.8 * Spread({1,3},{2,4})
    Both strictly satisfy marginal erasure P(E_t=1)=0.5 and exact 2 erasures per 4-frame window.
  - Compares at matched receiver generative Transformer compute budget:
      1) Cheap_NoGen (0 fine VAR steps)
      2) First_Loss_Greedy (spends full 5-scale = 625-token VAR completion on first erased slot)
      3) Second_Loss_Wait (waits and spends full 5-scale = 625-token VAR completion on second erased slot)
      4) Best_Fixed_Causal (calibrated on dev, blind to C_1/C_2)
      5) Channel_Aware_Causal_Stopping (uses causally observable coarse-preview temporal innovation + C_k)
      6) Shuffled_Channel_Control (permutes C_1/C_2 label on exact same erasure trajectory)
      7) Reviewer Deadliest Baseline A: Equal_Split_Strict (spends scales 5..7 = 200x2 = 400 tokens on BOTH erasures)
      8) Reviewer Deadliest Baseline B: Equal_Split_Generous (spends scales 5..8 = 369x2 = 738 > 625 tokens on BOTH!)
      9) NonCausal_Oracle_1Shot (diagnostic upper bound for 1-shot stopping)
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
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

WT_ROOT = Path(__file__).resolve().parents[2]
OVERNIGHT_CODE = WT_ROOT.parents[1] / "l1_l2_img_video_overnight_20261226" / "code"
for p in (str(WT_ROOT / "experiments"), str(OVERNIGHT_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_eval import PATCH_NUMS_10, FrozenEvaluator, load_frozen_vae_and_var  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402


@torch.no_grad()
def var_reconstruct_with_stop_scale(
    vae: torch.nn.Module,
    var_model: torch.nn.Module,
    gt_idx_BL: list[torch.Tensor],
    keep_tx_scales: int,
    gen_up_to_scales: int,
) -> torch.Tensor:
    """Reconstruct [B, 3, 256, 256] using transmitted VQ tokens for scales 0..keep_tx_scales-1,
    and frozen VAR-d16 autoregressive generation for scales keep_tx_scales..gen_up_to_scales-1!
    """
    B = gt_idx_BL[0].shape[0]
    device = gt_idx_BL[0].device
    sos_class = torch.full((B,), 1000, dtype=torch.long, device=device)  # unconditional null class embedding

    # Accumulate quantized latent f_hat and teacher/generated next-scale token inputs
    SN = len(PATCH_NUMS_10)
    f_hat = torch.zeros(B, vae.Cvae, PATCH_NUMS_10[-1], PATCH_NUMS_10[-1], device=device)

    # Enable KV caching on VAR blocks for exact prefix-conditioned next-scale rollout
    cond_BD = var_model.class_emb(sos_class)
    cond_BD_gss = var_model.shared_ada_lin(cond_BD)
    lvl_pos = var_model.lvl_embed(var_model.lvl_1L) + var_model.pos_1LC
    next_token_map = (
        cond_BD.unsqueeze(1).expand(B, var_model.first_l, -1)
        + var_model.pos_start.expand(B, var_model.first_l, -1)
        + lvl_pos[:, : var_model.first_l]
    )

    cur_L = 0
    need_var = gen_up_to_scales > keep_tx_scales
    if need_var:
        for b in var_model.blocks:
            b.attn.kv_caching(True)
    try:
        for si in range(gen_up_to_scales):
            pn = PATCH_NUMS_10[si]
            cur_L += pn * pn
            if need_var:
                h = next_token_map
                for b in var_model.blocks:
                    h = b(x=h, cond_BD=cond_BD_gss, attn_bias=None)
            if si < keep_tx_scales:
                idx_B = gt_idx_BL[si]
            else:
                logits_BlV = var_model.get_logits(h, cond_BD)
                idx_B = logits_BlV.argmax(dim=-1)

            h_BChw = vae.quantize.embedding(idx_B).transpose(1, 2).reshape(B, vae.Cvae, pn, pn)
            f_hat, next_in = vae.quantize.get_next_autoregressive_input(si, SN, f_hat, h_BChw)
            if need_var and (si + 1 < gen_up_to_scales):
                next_pn = PATCH_NUMS_10[si + 1]
                nxt_l = next_pn * next_pn
                next_token_map = var_model.word_embed(next_in.reshape(B, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + nxt_l]
    finally:
        if need_var:
            for b in var_model.blocks:
                b.attn.kv_caching(False)

    rec_m11 = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1.0, 1.0)
    return (rec_m11 + 1.0) * 0.5


MASKS_4 = [
    (1, 1, 0, 0),  # cluster A
    (0, 0, 1, 1),  # cluster B
    (1, 0, 1, 0),  # spread A
    (0, 1, 0, 1),  # spread B
]
PROBS_C1 = np.array([0.40, 0.40, 0.10, 0.10], dtype=np.float64)
PROBS_C2 = np.array([0.10, 0.10, 0.40, 0.40], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--max-videos", type=int, default=30)
    ap.add_argument("--windows-per-video", type=int, default=4)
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
    )[: args.max_videos]

    print(f"[EXP-R1-03] Split={args.split}, N_videos={len(seqs)}, device={device}", flush=True)
    vae, var_model = load_frozen_vae_and_var(device)
    ev = FrozenEvaluator(device)

    # Extract natural chronological 4-frame windows per video (stride 6, anchor frame preceding each window)
    video_windows = []
    all_proxies, all_true_gains = [], []

    for rec in seqs:
        sid = rec["seq_id"]
        jpgs = sorted((WT_ROOT / rec["jpg_dir_rel"]).glob("*.jpg"))
        starts = [1 + 6 * w for w in range(args.windows_per_video) if (1 + 6 * w + 3) < len(jpgs)]
        if not starts:
            continue

        needed_idx = sorted({s - 1 for s in starts} | {s + k for s in starts for k in range(4)})
        idx_map = {t_orig: pos for pos, t_orig in enumerate(needed_idx)}

        imgs = []
        for t_orig in needed_idx:
            im = Image.open(jpgs[t_orig]).convert("RGB").resize((256, 256), Image.BICUBIC)
            imgs.append(torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0))
        x_clean = torch.stack(imgs, dim=0).to(device)

        with torch.no_grad():
            gt_idx_BL = vae.img_to_idxBl(x_clean * 2.0 - 1.0)
            # 4 modes per frame:
            # 1) Coarse only (keep=5, gen=5 -> 0 VAR steps)
            x_coarse = var_reconstruct_with_stop_scale(vae, var_model, gt_idx_BL, keep_tx_scales=5, gen_up_to_scales=5)
            # 2) Half-compute strict (keep=5, gen=8 -> scales 5,6,7 = 200 generated tokens)
            x_half_strict = var_reconstruct_with_stop_scale(vae, var_model, gt_idx_BL, keep_tx_scales=5, gen_up_to_scales=8)
            # 3) Half-compute generous (keep=5, gen=9 -> scales 5,6,7,8 = 369 generated tokens)
            x_half_gen = var_reconstruct_with_stop_scale(vae, var_model, gt_idx_BL, keep_tx_scales=5, gen_up_to_scales=9)
            # 4) Full 1-shot generative completion (keep=5, gen=10 -> all 5 fine scales = 625 generated tokens)
            x_full_gen = var_reconstruct_with_stop_scale(vae, var_model, gt_idx_BL, keep_tx_scales=5, gen_up_to_scales=10)
            # 5) Un-erased full VQ transmission (keep=10, gen=10)
            x_tx_intact = var_reconstruct_with_stop_scale(vae, var_model, gt_idx_BL, keep_tx_scales=10, gen_up_to_scales=10)

            ref_dino = ev.dino_tokens(x_clean)
            ev_coarse = ev.evaluate_batch(x_clean, x_coarse, ref_dino_tok=ref_dino)
            ev_hstrict = ev.evaluate_batch(x_clean, x_half_strict, ref_dino_tok=ref_dino)
            ev_hgen = ev.evaluate_batch(x_clean, x_half_gen, ref_dino_tok=ref_dino)
            ev_full = ev.evaluate_batch(x_clean, x_full_gen, ref_dino_tok=ref_dino)
            ev_intact = ev.evaluate_batch(x_clean, x_tx_intact, ref_dino_tok=ref_dino)

        # Primary perceptual+semantic loss D_t = 0.5 * LPIPS + 0.5 * (1 - DINO_patch_mean)
        def frame_loss(ev_d: dict) -> np.ndarray:
            lp = ev_d["lpips"].cpu().numpy()
            dp = 1.0 - ev_d["dino_patch_cos"].mean(dim=(1, 2)).cpu().numpy()
            return 0.5 * lp + 0.5 * dp

        d_intact = frame_loss(ev_intact)
        # Cheap recovery blends coarse preview (75%) with previous intact/decoded frame (25%) when temporal motion is low,
        # OR uses coarse preview directly! Wait: let's measure causal temporal innovation proxy directly from x_coarse:
        # Receiver ALWAYS sees x_coarse[t] and previous frame reconstruction!
        # High spatial high-frequency energy in x_coarse[t] + temporal innovation ||x_coarse[t] - x_coarse[t-1]||
        # causally predicts how much detail was lost!
        d_cheap_raw = frame_loss(ev_coarse)
        d_hstrict = frame_loss(ev_hstrict)
        d_hgen = frame_loss(ev_hgen)
        d_full = frame_loss(ev_full)

        # Causally visible proxy on receiver (uses ONLY x_coarse[t] and x_coarse[t-1], zero GT access!):
        gx = (x_coarse[:, :, :, 1:] - x_coarse[:, :, :, :-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy()
        gy = (x_coarse[:, :, 1:, :] - x_coarse[:, :, :-1, :]).abs().mean(dim=(1, 2, 3)).cpu().numpy()
        edge_energy = gx + gy

        wins_this_vid = []
        for s in starts:
            p_prev = idx_map[s - 1]
            ps = [idx_map[s + k] for k in range(4)]
            # Also allow cheap temporal copy blending when motion from t-1 is tiny!
            x_prev_ref = x_coarse[p_prev]
            proxies_4 = np.zeros(4, dtype=np.float64)
            d_cheap_4 = np.zeros(4, dtype=np.float64)
            for k, p_cur in enumerate(ps):
                p_last = idx_map[s + k - 1]
                motion = float((x_coarse[p_cur] - x_coarse[p_last]).abs().mean().item())
                # If motion is very small and previous slot wasn't erased, temporal copy helps cheap baseline;
                # to stay strictly mask-compatible and fair, cheap uses x_coarse[p_cur], and proxy combines edge complexity + motion!
                proxies_4[k] = float(0.7 * edge_energy[p_cur] + 0.3 * motion)
                d_cheap_4[k] = float(d_cheap_raw[p_cur])

            r_full_4 = d_cheap_4 - d_full[ps]  # true gain (retained even if < 0!)
            all_proxies.extend(proxies_4.tolist())
            all_true_gains.extend(r_full_4.tolist())

            wins_this_vid.append({
                "d_intact": d_intact[ps],
                "d_cheap": d_cheap_4,
                "d_hstrict": d_hstrict[ps],
                "d_hgen": d_hgen[ps],
                "d_full": d_full[ps],
                "r_full": r_full_4,
                "proxy": proxies_4,
                "lpips_cheap": ev_coarse["lpips"].cpu().numpy()[ps],
                "lpips_full": ev_full["lpips"].cpu().numpy()[ps],
                "lpips_hstrict": ev_hstrict["lpips"].cpu().numpy()[ps],
            })

        video_windows.append({"seq_id": sid, "windows": wins_this_vid})

    rho_spearman, p_spearman = spearmanr(all_proxies, all_true_gains)

    # Fit linear proxy -> gain calibrator r_hat = a * proxy + b and channel-conditioned stopping thresholds ONLY on dev!
    def simulate_window_loss(w: dict, mask: tuple[int, int, int, int], policy: str, ch_belief: str, params: dict) -> float:
        # Total 4-frame window loss
        erased_slots = [t for t in range(4) if mask[t] == 1]
        assert len(erased_slots) == 2
        t_first, t_second = erased_slots[0], erased_slots[1]

        base_loss = float(sum(w["d_intact"][t] for t in range(4) if mask[t] == 0) + sum(w["d_cheap"][t] for t in erased_slots))
        if policy == "cheap_nogen":
            return base_loss
        if policy == "equal_split_strict":
            return float(sum(w["d_intact"][t] for t in range(4) if mask[t] == 0) + sum(w["d_hstrict"][t] for t in erased_slots))
        if policy == "equal_split_generous":
            return float(sum(w["d_intact"][t] for t in range(4) if mask[t] == 0) + sum(w["d_hgen"][t] for t in erased_slots))
        if policy == "first_loss":
            chosen = t_first
        elif policy == "second_loss":
            chosen = t_second
        elif policy == "oracle_1shot":
            chosen = t_first if w["r_full"][t_first] >= w["r_full"][t_second] else t_second
        elif policy == "fixed_causal":
            r_hat_first = params["slope"] * w["proxy"][t_first] + params["intercept"]
            thresh = params["fixed_tau_slot0"] if t_first == 0 else params["fixed_tau_slot1"]
            chosen = t_first if (t_first >= 2 or r_hat_first >= thresh) else t_second
        elif policy == "channel_causal":
            r_hat_first = params["slope"] * w["proxy"][t_first] + params["intercept"]
            key = f"{ch_belief}_slot{t_first}"
            thresh = params.get(key, params["mean_r"])
            chosen = t_first if (t_first >= 2 or r_hat_first >= thresh) else t_second
        else:
            raise ValueError(policy)
        return float(base_loss - w["r_full"][chosen])

    if args.split == "dev":
        px = np.array(all_proxies, dtype=np.float64)
        ry = np.array(all_true_gains, dtype=np.float64)
        slope, intercept = np.polyfit(px, ry, 1)
        r_hats = slope * px + intercept
        q_grid = np.quantile(r_hats, np.linspace(0.0, 1.0, 21)).tolist() + [-1e9, 1e9]

        params = {"slope": float(slope), "intercept": float(intercept), "mean_r": float(ry.mean())}
        # Optimize Best_Fixed_Causal across pooled 50/50 C1+C2 on dev
        best_fix_loss = 1e9
        for tau0 in q_grid:
            for tau1 in q_grid:
                cand = {**params, "fixed_tau_slot0": float(tau0), "fixed_tau_slot1": float(tau1)}
                losses = []
                for vw in video_windows:
                    for w in vw["windows"]:
                        for m_idx, m in enumerate(MASKS_4):
                            w_prob = 0.5 * (PROBS_C1[m_idx] + PROBS_C2[m_idx])
                            losses.append(w_prob * simulate_window_loss(w, m, "fixed_causal", "C1", cand))
                tot = float(np.sum(losses))
                if tot < best_fix_loss:
                    best_fix_loss = tot
                    params["fixed_tau_slot0"] = float(tau0)
                    params["fixed_tau_slot1"] = float(tau1)

        # Optimize Channel_Aware_Causal separately for C1 and C2 on dev
        for ch_name, probs in [("C1", PROBS_C1), ("C2", PROBS_C2)]:
            for sl in [0, 1]:
                best_tau, best_l = float(ry.mean()), 1e9
                for tau in q_grid:
                    cand = {**params, f"{ch_name}_slot{sl}": float(tau)}
                    tot = 0.0
                    for vw in video_windows:
                        for w in vw["windows"]:
                            for m_idx, m in enumerate(MASKS_4):
                                if probs[m_idx] > 0:
                                    tot += probs[m_idx] * simulate_window_loss(w, m, "channel_causal", ch_name, cand)
                    if tot < best_l:
                        best_l, best_tau = tot, float(tau)
                params[f"{ch_name}_slot{sl}"] = best_tau

        frozen_params = params
        (out_dir / "frozen_dev_params.json").write_text(json.dumps(frozen_params, indent=2))
    else:
        assert args.frozen_params
        frozen_params = json.loads(Path(args.frozen_params).read_text())

    # Final evaluation aggregated strictly by independent video sequence
    rows_csv = []
    flip_count, total_slot01_events = 0, 0

    for vw in video_windows:
        sid = vw["seq_id"]
        acc = {k: [] for k in [
            "cheap_nogen", "first_loss", "second_loss", "fixed_causal",
            "channel_causal", "shuffle_channel", "equal_split_strict",
            "equal_split_generous", "oracle_1shot",
        ]}
        for w in vw["windows"]:
            # Check how often t_first in {0,1} flips decision between C1 and C2
            for t_first in [0, 1]:
                r_hat_f = frozen_params["slope"] * w["proxy"][t_first] + frozen_params["intercept"]
                act_c1 = r_hat_f >= frozen_params[f"C1_slot{t_first}"]
                act_c2 = r_hat_f >= frozen_params[f"C2_slot{t_first}"]
                total_slot01_events += 1
                if act_c1 != act_c2:
                    flip_count += 1

            for ch_name, probs in [("C1", PROBS_C1), ("C2", PROBS_C2)]:
                other_ch = "C2" if ch_name == "C1" else "C1"
                for pol in acc:
                    val = 0.0
                    for m_idx, m in enumerate(MASKS_4):
                        if pol == "shuffle_channel":
                            l_m = simulate_window_loss(w, m, "channel_causal", other_ch, frozen_params)
                        else:
                            l_m = simulate_window_loss(w, m, pol, ch_name, frozen_params)
                        val += 0.5 * probs[m_idx] * l_m
                    acc[pol].append(val)

        # Sum across C1+C2 weighted 0.5 each per window, then mean across windows in video
        n_w = len(vw["windows"])
        row = {"seq_id": sid, "num_windows": n_w}
        for pol, vals in acc.items():
            # Each window appended twice (0.5*C1 and 0.5*C2), so sum/n_w is exact expected window loss!
            row[pol] = float(np.sum(vals) / n_w)
        rows_csv.append(row)

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)

    def col(k: str) -> np.ndarray:
        return np.array([r[k] for r in rows_csv], dtype=np.float64)

    summary = {
        "experiment_id": "EXP-R1-03",
        "split": args.split,
        "n_independent_videos": len(rows_csv),
        "elapsed_sec": time.time() - t0_wall,
        "proxy_spearman_rho": float(rho_spearman),
        "proxy_spearman_pval": float(p_spearman),
        "decision_flip_rate_between_C1_and_C2": float(flip_count / max(total_slot01_events, 1)),
        "frozen_params_used": frozen_params,
        "window_loss_4frame_lower_is_better": {
            k: paired_bootstrap_ci(col(k))
            for k in [
                "cheap_nogen", "first_loss", "second_loss", "fixed_causal",
                "channel_causal", "shuffle_channel", "equal_split_strict",
                "equal_split_generous", "oracle_1shot",
            ]
        },
        "paired_loss_reductions_positive_means_better": {
            "channel_causal_saved_vs_fixed_causal": paired_bootstrap_ci(col("fixed_causal") - col("channel_causal")),
            "channel_causal_saved_vs_shuffle": paired_bootstrap_ci(col("shuffle_channel") - col("channel_causal")),
            "equal_split_strict_saved_vs_channel_causal": paired_bootstrap_ci(col("channel_causal") - col("equal_split_strict")),
            "equal_split_strict_saved_vs_oracle_1shot": paired_bootstrap_ci(col("oracle_1shot") - col("equal_split_strict")),
            "oracle_1shot_saved_vs_fixed_causal": paired_bootstrap_ci(col("fixed_causal") - col("oracle_1shot")),
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
