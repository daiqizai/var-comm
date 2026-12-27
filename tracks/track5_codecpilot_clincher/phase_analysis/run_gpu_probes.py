#!/usr/bin/env python3
"""Execute the decisive GPU experiments proposed in tracks/track5_codecpilot_clincher/phase_analysis/README.md:
1. Experiment 2: Cyclic search orders (0123, 1230, 2301, 3012, 3210) + Reverse Revisit (0123->210, 50 evals)
   + Sign-Flip-2 + Reverse Revisit followed by 12-step Adam across ALL 1,122 transmissions!
2. Experiment 3: Exact 8^4 = 4,096 full-grid score table on ALL 56 coarse-failed frames (plus 24 matched good frames)
   using phase_analysis/order_probe.py's exact `report()` function to separate Search Failure (Delta > 0)
   from Scoring Failure (Delta < 0) and measure V_pair / V!
3. Section 5.2 & Section 9 Causal Mechanism Ablations at True Phase across all 1,122 frames:
   Compare single-block pi-flip margin J(T_b u) - J(u) under:
   - Original SwinJSCC (RGB clamp [0,1] + per-image RMS)
   - No RGB Clamp (testing whether [0,1] clipping causes sign identifiability)
   - Fixed Constant Training-Mean RMS (eliminating per-image scalar RMS side-info + recomputing K2 vs stratified/fixed template power!)
   - Mean-Removed Latents (subtracting train3500 mean template mu_train at TX and adding back before decode!)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab")
sys.path[:0] = [
    str(LAB / "tracks" / "track5_codecpilot_clincher" / "phase_analysis"),
    str(LAB / "tracks" / "track5_codecpilot_clincher"),
    str(LAB / "tracks" / "track3_copulapilot"),
    str(LAB / "src"),
]

from tier12_common import atomic_json_dump
from tier12_common.backbones import _swin_mod
from protocol import SWIN_DATA, inputs, load, equalize, unpack, Q
from optimize import Projection
import order_probe

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def wrap_err(est: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(est - truth), torch.cos(est - truth))


@torch.no_grad()
def coarse_order(project: Projection, r: torch.Tensor, rms: torch.Tensor, db: int, order: tuple[int, ...], revisit: bool = False, flip2_first: bool = False) -> torch.Tensor:
    a = r.real.new_zeros(len(r), 4)
    lg = torch.zeros_like(a)
    best = project.loss(r, rms, db, a, lg)
    for b in order:
        losses = [best]
        base_val = a[:, b].clone()
        for j in range(1, 8):
            a[:, b] = (base_val + j * Q / 2) % (2 * math.pi)
            losses.append(project.loss(r, rms, db, a, lg))
        best, k = torch.stack(losses).min(0)
        a[:, b] = (base_val + k * Q / 2) % (2 * math.pi)

    if flip2_first:
        # 3 extra evaluations flipping first two searched blocks by 0 or pi
        b0, b1 = order[0], order[1]
        cands = [a.clone()]
        costs = [best]
        for f0, f1 in ((1, 0), (0, 1), (1, 1)):
            c = a.clone()
            if f0:
                c[:, b0] = (c[:, b0] + math.pi) % (2 * math.pi)
            if f1:
                c[:, b1] = (c[:, b1] + math.pi) % (2 * math.pi)
            cands.append(c)
            costs.append(project.loss(r, rms, db, c, lg))
        best, idx = torch.stack(costs).min(0)
        stacked = torch.stack(cands, dim=0)
        a = stacked[idx, torch.arange(len(r), device=r.device)]

    if revisit:
        # Revisit earlier 3 blocks in reverse order (21 extra evaluations)
        for b in reversed(order[:-1]):
            base_val = a[:, b].clone()
            losses = [best]
            for j in range(1, 8):
                a[:, b] = (base_val + j * Q / 2) % (2 * math.pi)
                losses.append(project.loss(r, rms, db, a, lg))
            best, k = torch.stack(losses).min(0)
            a[:, b] = (base_val + k * Q / 2) % (2 * math.pi)
    return a


def refine_12steps(project: Projection, r: torch.Tensor, rms: torch.Tensor, db: int, a_init: torch.Tensor) -> torch.Tensor:
    a = a_init.clone()
    lg = torch.zeros_like(a)
    m = torch.zeros_like(a)
    v = torch.zeros_like(a)
    for i in range(12):
        with torch.enable_grad():
            a.requires_grad_(True)
            loss = project.loss(r, rms, db, a, lg)
            (grad,) = torch.autograd.grad(loss.sum() * 128.0, [a])
        a.requires_grad_(False)
        factor = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * i / 11.0))
        g = grad / 128.0
        m.lerp_(g, 0.1)
        v.lerp_(g.square(), 0.001)
        step = (m / (1.0 - 0.9 ** (i + 1))) / ((v / (1.0 - 0.999 ** (i + 1))).sqrt() + 1e-8)
        a.add_(step, alpha=-0.135 * factor)
    return a


@torch.no_grad()
def forward_custom(project: Projection, y: torch.Tensor, rms: torch.Tensor, db: int, clamp_rgb: bool = True, mu_offset: torch.Tensor | None = None) -> torch.Tensor:
    e, d = project.net.encoder, project.net.decoder
    b = len(y)
    snr = y.new_full((b, 1), db)
    y_in = y + mu_offset if mu_offset is not None else y
    z = (y_in * math.sqrt(2.0) * rms[:, :, None, None]).half()
    z = z.new_zeros(b, 320, 16, 16).index_copy_(1, project.ids, z)
    z = _swin_mod(d, z.flatten(2).transpose(1, 2).contiguous(), snr)
    for layer in d.layers:
        z = layer(z)
    rgb = z.reshape(b, 256, 256, 3).permute(0, 3, 1, 2)
    if clamp_rgb:
        rgb = rgb.clamp(0.0, 1.0)
    z = e.patch_embed(rgb)
    for layer in e.layers:
        z = layer(z)
    z = _swin_mod(e, e.norm(z), snr, "1")
    z = _swin_mod(e, z, torch.full_like(snr, 32))
    z = z.transpose(1, 2).reshape(b, 320, 16, 16).index_select(1, project.ids).float()
    z_norm = z / (2.0 * z.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-8)).sqrt()
    if mu_offset is not None:
        z_norm = z_norm - mu_offset
    return z_norm


def main() -> None:
    t0 = time.monotonic()
    project = Projection()
    datasets = ["coco", "imagenet", "kodak"]
    dbs = [4, 7, 10]

    # Load train3500 to compute exact training mean template & mean scalar RMS per SNR
    train_cache = load(SWIN_DATA / "train.pt")
    mu_train_by_db = {}
    mean_rms_by_db = {}
    for db in dbs:
        x_tr, rms_tr = train_cache[db]
        mu_train_by_db[db] = x_tr.float().mean(dim=0, keepdim=True).cuda()  # [1, 32, 16, 16]
        mean_rms_by_db[db] = float(rms_tr.float().mean().item())

    # 1. Experiment 2: Cyclic Orders & Low-Cost Rescue Strategies across all 1,122 frames
    order_specs = {
        "ord_0123": ((0, 1, 2, 3), False, False),
        "ord_1230": ((1, 2, 3, 0), False, False),
        "ord_2301": ((2, 3, 0, 1), False, False),
        "ord_3012": ((3, 0, 1, 2), False, False),
        "ord_3210": ((3, 2, 1, 0), False, False),
        "ord_0123_flip2_32evals": ((0, 1, 2, 3), False, True),
        "ord_0123_revisit_50evals": ((0, 1, 2, 3), True, False),
        "ord_0123_flip2_revisit_53evals": ((0, 1, 2, 3), True, True),
    }
    errs_coarse = {k: [] for k in order_specs}
    errs_refined = {k: [] for k in ("ord_0123", "ord_0123_flip2_32evals", "ord_0123_revisit_50evals", "ord_0123_flip2_revisit_53evals")}
    errs_fixed_rms_refined = []

    # Also track mechanism ablation: J(T_b u) - J(u) at true phase u
    mech_margins = {k: [] for k in ("orig", "no_clamp", "fixed_rms", "mean_removed")}
    failed_56_records = []

    for name in datasets:
        data = load(SWIN_DATA / f"{name}.pt")
        for db in dbs:
            r, rms, truth, _ = inputs(name, db, data, False)
            bs = 32
            for k, (ord_t, rev, flp) in order_specs.items():
                cs = []
                refs = []
                for rb, sb in zip(r.split(bs), rms.split(bs)):
                    c = coarse_order(project, rb, sb, db, ord_t, revisit=rev, flip2_first=flp)
                    cs.append(c)
                    if k in errs_refined:
                        refs.append(refine_12steps(project, rb, sb, db, c))
                c_all = torch.cat(cs, dim=0)
                e_c = wrap_err(c_all, truth).cpu().numpy()
                errs_coarse[k].append((name, db, e_c))
                if k in errs_refined:
                    r_all = torch.cat(refs, dim=0)
                    errs_refined[k].append((name, db, wrap_err(r_all, truth).cpu().numpy()))

                if k == "ord_0123":
                    bad_mask = (np.abs(e_c) >= (math.pi / 4)).any(axis=1)
                    for idx_img in np.flatnonzero(bad_mask):
                        failed_56_records.append((name, db, int(idx_img)))

            # Fixed constant training-mean RMS run (no per-image RMS side info at receiver!)
            rms_const = torch.full_like(rms, mean_rms_by_db[db])
            cs_f, refs_f = [], []
            for rb, sb in zip(r.split(bs), rms_const.split(bs)):
                c = coarse_order(project, rb, sb, db, (0, 1, 2, 3), revisit=True, flip2_first=False)
                cs_f.append(c)
                refs_f.append(refine_12steps(project, rb, sb, db, c))
            errs_fixed_rms_refined.append((name, db, wrap_err(torch.cat(refs_f, dim=0), truth).cpu().numpy()))

            # Section 5.2 & 9 Mechanism margins at true aligned observation u = equalize(r, truth, 1)
            u_true = unpack(equalize(r, truth, torch.ones_like(truth)))  # [N, 32, 16, 16]
            mu_tr = mu_train_by_db[db]
            u_zero_mean = u_true - mu_tr
            for mode in mech_margins:
                # Base cost at true phase
                if mode == "orig":
                    f0 = forward_custom(project, u_true, rms, db, clamp_rgb=True)
                    u_ref = u_true
                elif mode == "no_clamp":
                    f0 = forward_custom(project, u_true, rms, db, clamp_rgb=False)
                    u_ref = u_true
                elif mode == "fixed_rms":
                    f0 = forward_custom(project, u_true, rms_const, db, clamp_rgb=True)
                    u_ref = u_true
                elif mode == "mean_removed":
                    f0 = forward_custom(project, u_zero_mean, rms, db, clamp_rgb=True, mu_offset=mu_tr)
                    u_ref = u_zero_mean
                j0 = (f0 - u_ref).square().mean((1, 2, 3))  # [N]
                block_diffs = []
                for b_idx in range(4):
                    r_slice = slice(0, 8) if b_idx < 2 else slice(8, 16)
                    c_slice = slice(0, 8) if (b_idx % 2 == 0) else slice(8, 16)
                    u_flip = u_ref.clone()
                    u_flip[:, :, r_slice, c_slice] *= -1.0
                    if mode == "orig":
                        fb = forward_custom(project, u_flip, rms, db, clamp_rgb=True)
                    elif mode == "no_clamp":
                        fb = forward_custom(project, u_flip, rms, db, clamp_rgb=False)
                    elif mode == "fixed_rms":
                        fb = forward_custom(project, u_flip, rms_const, db, clamp_rgb=True)
                    elif mode == "mean_removed":
                        fb = forward_custom(project, u_flip, rms, db, clamp_rgb=True, mu_offset=mu_tr)
                    jb = (fb - u_flip).square().mean((1, 2, 3))
                    block_diffs.append((jb - j0).cpu().numpy())
                mech_margins[mode].append(np.stack(block_diffs, axis=1))  # [N, 4]

    print(f"Stage 1 & 2 finished in {time.monotonic() - t0:.1f}s; failed_56 count = {len(failed_56_records)}", flush=True)

    # Summarize Order & Rescue tables
    def summarize_err_list(lst):
        e = np.concatenate([x[2] for x in lst], axis=0)  # [1122, 4]
        bad45 = np.abs(e) >= (math.pi / 4)
        bad10 = np.abs(e) >= math.radians(10.0)
        ht = np.abs(e) >= math.radians(135.0)
        return {
            "n_frames": int(len(e)),
            "failed_frames_45": int(bad45.any(axis=1).sum()),
            "all4_lt45": float((~bad45.any(axis=1)).mean()),
            "all4_lt10": float((~bad10.any(axis=1)).mean()),
            "block_lt45": float((~bad45).mean()),
            "bad_by_physical_quadrant_TL_TR_BL_BR": bad45.sum(axis=0).astype(int).tolist(),
            "half_turn_by_physical_quadrant": ht.sum(axis=0).astype(int).tolist(),
        }

    summary_orders = {}
    for k, lst in errs_coarse.items():
        s = summarize_err_list(lst)
        ord_t = order_specs[k][0]
        # Map physical quadrant counts into search-step order (step 0, 1, 2, 3)
        phys = s["bad_by_physical_quadrant_TL_TR_BL_BR"]
        s["bad_by_search_step_0_1_2_3"] = [phys[b] for b in ord_t]
        summary_orders[k] = s

    summary_refined = {k: summarize_err_list(lst) for k, lst in errs_refined.items()}
    summary_refined["fixed_constant_rms_revisit_refined"] = summarize_err_list(errs_fixed_rms_refined)

    # Also compute exact R (rescued) and H (harmed) relative to ord_0123
    e_base_c = np.concatenate([x[2] for x in errs_coarse["ord_0123"]], axis=0)
    bad_base_c = (np.abs(e_base_c) >= (math.pi / 4)).any(axis=1)
    e_base_r = np.concatenate([x[2] for x in errs_refined["ord_0123"]], axis=0)
    bad_base_r = (np.abs(e_base_r) >= (math.pi / 4)).any(axis=1)

    rescue_vs_base = {}
    for k in ("ord_0123_flip2_32evals", "ord_0123_revisit_50evals", "ord_0123_flip2_revisit_53evals"):
        ec = np.concatenate([x[2] for x in errs_coarse[k]], axis=0)
        bc = (np.abs(ec) >= (math.pi / 4)).any(axis=1)
        er = np.concatenate([x[2] for x in errs_refined[k]], axis=0)
        br = (np.abs(er) >= (math.pi / 4)).any(axis=1)
        rescue_vs_base[k] = {
            "coarse": {
                "before_failed": int(bad_base_c.sum()),
                "after_failed": int(bc.sum()),
                "rescued_R": int((bad_base_c & ~bc).sum()),
                "harmed_H": int((~bad_base_c & bc).sum()),
                "net_reduction_R_minus_H": int((bad_base_c & ~bc).sum() - (~bad_base_c & bc).sum()),
            },
            "after_12step_adam": {
                "before_failed": int(bad_base_r.sum()),
                "after_failed": int(br.sum()),
                "rescued_R": int((bad_base_r & ~br).sum()),
                "harmed_H": int((~bad_base_r & br).sum()),
                "net_reduction_R_minus_H": int((bad_base_r & ~br).sum() - (~bad_base_r & br).sum()),
            },
        }

    # Summarize Mechanism Ablations
    summary_mech = {}
    for mode, arrs in mech_margins.items():
        m = np.concatenate(arrs, axis=0)  # [1122, 4]
        summary_mech[mode] = {
            "positive_margin_rate_overall": float((m > 0).mean()),
            "positive_margin_rate_by_quadrant": (m > 0).mean(axis=0).tolist(),
            "mean_margin": float(m.mean()),
            "median_margin": float(np.median(m)),
        }

    # 2. Experiment 3: Exact 8^4 = 4,096 Full-Grid Evaluation on ALL 56 Failed Frames!
    t_grid = time.monotonic()
    # Group failed_56_records by (name, db) so we load each dataset once
    by_ds_db: dict[tuple[str, int], list[int]] = {}
    for name, db, idx_img in failed_56_records:
        by_ds_db.setdefault((name, db), []).append(idx_img)

    all_pts = torch.as_tensor(order_probe.GRID[order_probe.ALL], device="cuda", dtype=torch.float32)  # [4096, 4]
    zeros_lg = torch.zeros_like(all_pts)
    grid_reports_failed = []
    for (name, db), idxs in by_ds_db.items():
        data = load(SWIN_DATA / f"{name}.pt")
        r, rms, truth, _ = inputs(name, db, data, False)
        for idx_img in idxs:
            vals = []
            for st in range(0, 4096, 128):
                pts = all_pts[st : st + 128]
                n_p = len(pts)
                loss = project.loss(
                    r[idx_img : idx_img + 1].expand(n_p, *r.shape[1:]).contiguous(),
                    rms[idx_img : idx_img + 1].expand(n_p, *rms.shape[1:]).contiguous(),
                    db,
                    pts,
                    zeros_lg[st : st + 128],
                )
                vals.append(loss.cpu().numpy())
            scores_4d = np.concatenate(vals).reshape((8, 8, 8, 8))
            rep = order_probe.report(scores_4d, truth[idx_img].cpu().numpy())
            grid_reports_failed.append({
                "dataset": name,
                "db": db,
                "index": idx_img,
                "grid_margin_Delta": rep["grid_margin"],
                "global_min_bad": rep["minimum"]["bad"],
                "n_bad_orders_of_24": rep["n_bad_orders"],
                "ord0123_regret": rep["orders"]["0123"]["regret"],
                "reverse_revisit_bad": any(rep["reverse_revisit"]["bad"]),
                "paired_bad_of_64": rep["paired"]["bad_frames_of_64"],
                "independent_bad_of_64": rep["independent"]["bad_frames_of_64"],
                "first_coord_Vpair_over_V": [fc["ratio"] for fc in rep["first_coordinate"]],
                "first_coord_margin_d": [fc["margin"] for fc in rep["first_coordinate"]],
            })

    deltas = np.array([g["grid_margin_Delta"] for g in grid_reports_failed])
    vp_ratios = np.array([g["first_coord_Vpair_over_V"] for g in grid_reports_failed])
    d_margins = np.array([g["first_coord_margin_d"] for g in grid_reports_failed])

    grid_summary = {
        "n_failed_frames_audited_4096grid": len(grid_reports_failed),
        "elapsed_seconds": round(time.monotonic() - t_grid, 2),
        "search_failure_Delta_gt_0_count": int((deltas > 1e-7).sum()),
        "scoring_failure_Delta_lt_0_count": int((deltas < -1e-7).sum()),
        "tie_abs_Delta_le_1e7_count": int((np.abs(deltas) <= 1e-7).sum()),
        "search_failure_fraction": float((deltas > 1e-7).mean()),
        "reverse_revisit_rescued_on_grid_count": int(sum(not g["reverse_revisit_bad"] for g in grid_reports_failed)),
        "mean_bad_orders_of_24": float(np.mean([g["n_bad_orders_of_24"] for g in grid_reports_failed])),
        "frames_where_some_order_succeeds": int(sum(g["n_bad_orders_of_24"] < 24 for g in grid_reports_failed)),
        "mean_first_step_Vpair_over_V": float(np.nanmean(vp_ratios)),
        "fraction_first_step_d_gt_0": float((d_margins > 0).mean()),
    }

    out = {
        "cyclic_orders_coarse": summary_orders,
        "refined_12step_adam": summary_refined,
        "rescue_vs_ord0123": rescue_vs_base,
        "mechanism_true_phase_pi_flip_margins": summary_mech,
        "full_4096_grid_audit_on_56_failed_frames": {
            "summary": grid_summary,
            "per_frame": grid_reports_failed,
        },
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_json_dump(out, LAB / "runtime" / "phase_analysis_gpu_answers.json")
    print(json.dumps({k: v for k, v in out.items() if k != "full_4096_grid_audit_on_56_failed_frames"}, indent=2))
    print("FULL 4096 GRID SUMMARY:", json.dumps(grid_summary, indent=2))


if __name__ == "__main__":
    main()
