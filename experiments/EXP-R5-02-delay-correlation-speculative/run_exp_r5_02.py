#!/usr/bin/env python3
"""
EXP-R5-02 (Round 5 / Cycle 2 Stage 4 — Authorized Candidate #5):
Equal-Mean Delay-Correlation Switching Between Reusable Shared-Prefix Compute, Speculative
Multi-Branch Compute, and Full-100-Class Coarse-Masked Prediction Under Real Single-GPU
Wall-Clock Deadlines on Near-Duplicate-Purged CIFAR-100.

Pre-registered protocol: rounds/round5/experiments/R5_S4_PREREGISTERED_PROTOCOL.md
- FrozenHierSpecNet trained once on clean_train_backbone_pool (49,986 purged train images, 0% overlap with dev/holdout).
- Stage 4 evaluation strictly on cifar100_purged_dev.json (N = 4,787 purged natural images, 1 row = 1 image).
- Stage 1 suicide gate: measure real batch_size=1 single-A800 GPU wall-clock utility frontier (A_k^E, A_k^L)
  including Flat100_FullDepth + O(1) 5-bit coarse mask and Batched_Spec_TopK!
- Stage 2: 3 equal-mean Markov delay channels (Persistent 0.9/0.1, IID 0.5/0.5, Alternating 0.1/0.9)
  vs Visual_Conf_Only (deadliest non-history adaptive baseline), Best_Fixed, Shuffled_History, Wrong_Channel.
- Computes Round 5 M=2 Holm-Bonferroni family across EXP-R5-01 and EXP-R5-02.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

WT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT_ROOT / "experiments"))
from common_stats import paired_bootstrap_ci  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_r5_manifest_sealed(dev_name: str, confirm_name: str, split: str) -> dict:
    """Strictly never opens confirm_name when split == 'dev' (P0 seal rule)."""
    man_dir = WT_ROOT / "datasets" / "manifests"
    if split == "dev":
        payload = json.loads((man_dir / dev_name).read_text(encoding="utf-8"))
        ids = [str(r["source_id"]) for r in payload["records"]]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate source_id in {dev_name}")
        return payload
    if split == "confirm_holdout":
        dev_p = json.loads((man_dir / dev_name).read_text(encoding="utf-8"))
        hold_p = json.loads((man_dir / confirm_name).read_text(encoding="utf-8"))
        dev_ids = {str(r["source_id"]) for r in dev_p["records"]}
        hold_ids = {str(r["source_id"]) for r in hold_p["records"]}
        if dev_ids & hold_ids:
            raise RuntimeError(f"Split leakage between {dev_name} and {confirm_name}")
        return hold_p
    raise ValueError(f"Unknown split: {split}")


def holm_bonferroni(p_dict: dict[str, float], alpha: float = 0.05) -> dict:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    running_max = 0.0
    res = {}
    still_reject = True
    for rank_idx, (name, raw_p) in enumerate(items):
        mult = m - rank_idx
        adj = min(1.0, max(running_max, raw_p * mult))
        running_max = adj
        if adj >= alpha:
            still_reject = False
        res[name] = {
            "holm_rank": rank_idx + 1,
            "raw_two_sided_signflip_p": float(raw_p),
            "holm_multiplier": mult,
            "holm_adjusted_p": float(adj),
            "significant_at_alpha_005": bool(still_reject),
        }
    return {"family_size": m, "alpha": alpha, "results": res}

BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 2026122805
EXPECTED_HOLDOUT_MANIFEST_SHA256_DEFAULT = "ad5bf0efbf4d7b1a58d4e5e31380983fc215e9dd81879e40923589390c354daa"


def enforce_pre_holdout_gate(
    split: str,
    frozen_params_path: str | None,
    expected_frozen_sha256: str | None,
    expected_git_commit: str | None,
    expected_holdout_manifest_sha256: str | None,
    script_path: Path,
) -> dict[str, str]:
    if split != "confirm_holdout":
        return {}
    if not frozen_params_path or not expected_frozen_sha256 or not expected_git_commit or not expected_holdout_manifest_sha256:
        raise RuntimeError("confirm_holdout requires --frozen-params, --expected-frozen-sha256, --expected-git-commit, --expected-holdout-manifest-sha256")
    fp = Path(frozen_params_path)
    if not fp.exists():
        raise RuntimeError(f"Frozen bundle missing: {fp}")
    actual_frozen = sha256_file(fp)
    if actual_frozen != expected_frozen_sha256:
        raise RuntimeError(f"Frozen SHA-256 mismatch: {actual_frozen} != {expected_frozen_sha256}")
    head = subprocess.check_output(["git", "-C", str(WT_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD mismatch: {head} != {expected_git_commit}")
    locked_files = [
        str(script_path.relative_to(WT_ROOT)),
        "experiments/common_stats.py",
        "rounds/round5/audits/R5_split_verification_report.json",
        str(fp.resolve().relative_to(WT_ROOT)),
    ]
    porcelain = subprocess.check_output(
        ["git", "-C", str(WT_ROOT), "status", "--porcelain", "--"] + locked_files,
        text=True,
    ).strip()
    if porcelain != "":
        raise RuntimeError(f"Dirty git status on locked files:\n{porcelain}")
    hold_man = WT_ROOT / "datasets" / "manifests" / "cifar100_purged_confirm_holdout.json"
    actual_hold = sha256_file(hold_man)
    if actual_hold != expected_holdout_manifest_sha256:
        raise RuntimeError(f"Holdout manifest SHA-256 mismatch: {actual_hold} != {expected_holdout_manifest_sha256}")
    return {
        "verified_git_commit_head": head,
        "verified_frozen_sha256": actual_frozen,
        "verified_holdout_manifest_sha256": actual_hold,
    }


class ResBlockStack(nn.Module):
    """Multi-layer residual stack giving clean, measurable GPU compute blocks (~0.8-1.2 ms at batch=1)."""

    def __init__(self, ch: int, n_blocks: int = 4) -> None:
        super().__init__()
        blocks = []
        for _ in range(n_blocks):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(ch),
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = F.relu(h + blk(h), inplace=True)
        return h


class FrozenHierSpecNet(nn.Module):
    """
    Single frozen hierarchical network supporting all action families in Section 10.4:
      - Stem: degraded 16x16->32x32 RGB -> F0 (96x16x16) + fast coarse-20 logits
      - SharedStage 1, 2, 3: 3 deep shared residual stages (each 4 residual blocks at ch=96)
      - Flat100Head_{1,2,3}: full 100-class flat exits at shared depths 1, 2, 3 (supports O(1) 5-bit coarse masking!)
      - SpecProj_{1,2} + 20 CoarseSpecBlocks: superclass-conditioned specialist refinement stacks (each 4 residual blocks
        at ch=64 -> 5 fine logits for that superclass), executable either sequentially or batched!
    """

    def __init__(self, n_coarse: int = 20, n_fine: int = 100) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),  # 16x16
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.coarse_head0 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, n_coarse))

        self.shared1 = ResBlockStack(96, n_blocks=4)
        self.shared2 = ResBlockStack(96, n_blocks=4)
        self.shared3 = ResBlockStack(96, n_blocks=4)

        self.flat100_1 = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96 * 4, n_fine))
        self.flat100_2 = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96 * 4, n_fine))
        self.flat100_3 = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96 * 4, n_fine))

        self.spec_adapt = nn.Sequential(
            nn.Conv2d(96, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.specialists = nn.ModuleList([ResBlockStack(64, n_blocks=4) for _ in range(n_coarse)])
        self.spec_heads = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64 * 4, 5))
            for _ in range(n_coarse)
        ])


def make_degraded_16x16_view(rgb_flat_uint8: np.ndarray) -> np.ndarray:
    """
    Convert raw CIFAR-100 (N, 3072) uint8 -> (N, 3, 32, 32) float32 -> downsample 16x16 & upsample 32x32
    so receiver only sees a pre-fixed degraded local preview O_r.
    """
    x = torch.from_numpy(rgb_flat_uint8.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
    low = F.avg_pool2d(x, kernel_size=2, stride=2)  # 16x16
    up = F.interpolate(low, size=(32, 32), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    return ((up - mean) / std).numpy().astype(np.float32)


def train_frozen_backbone(
    train_x: np.ndarray,
    train_coarse: np.ndarray,
    train_fine: np.ndarray,
    coarse_to_fines: dict[int, list[int]],
    fine_to_local5: np.ndarray,
    device: torch.device,
    epochs: int = 24,
) -> FrozenHierSpecNet:
    torch.manual_seed(2026122805)
    np.random.seed(2026122805)
    net = FrozenHierSpecNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(train_x)
    x_cpu = torch.from_numpy(train_x)
    c_cpu = torch.from_numpy(train_coarse.astype(np.int64))
    f_cpu = torch.from_numpy(train_fine.astype(np.int64))
    loc_cpu = torch.from_numpy(fine_to_local5[train_fine].astype(np.int64))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026122805)
    batch_size = 256
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_cpu[idx].to(device, non_blocking=True)
            cb = c_cpu[idx].to(device, non_blocking=True)
            fb = f_cpu[idx].to(device, non_blocking=True)
            lb = loc_cpu[idx].to(device, non_blocking=True)

            # Random horizontal flip augmentation on train_backbone_pool only
            if (s // batch_size + ep) % 2 == 1:
                xb = torch.flip(xb, dims=[3])

            opt.zero_grad()
            f0 = net.stem(xb)
            lc0 = net.coarse_head0(f0)
            f1 = net.shared1(f0)
            f2 = net.shared2(f1)
            f3 = net.shared3(f2)

            lf1 = net.flat100_1(f1)
            lf2 = net.flat100_2(f2)
            lf3 = net.flat100_3(f3)

            loss = (
                0.6 * F.cross_entropy(lc0, cb)
                + 0.4 * F.cross_entropy(lf1, fb)
                + 0.7 * F.cross_entropy(lf2, fb)
                + 1.0 * F.cross_entropy(lf3, fb)
            )

            # Train all 20 specialist branches from both depth-1 and depth-2 shared features!
            src_feat = f1 if (ep + s // batch_size) % 2 == 0 else f2
            sa = net.spec_adapt(src_feat)
            spec_loss = torch.tensor(0.0, device=device)
            n_active_c = 0
            for c_id in range(20):
                mask_c = (cb == c_id)
                if mask_c.any():
                    out5 = net.spec_heads[c_id](net.specialists[c_id](sa[mask_c]))
                    spec_loss = spec_loss + F.cross_entropy(out5, lb[mask_c])
                    n_active_c += 1
            if n_active_c > 0:
                loss = loss + 1.0 * (spec_loss / n_active_c)

            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) in (1, 12, epochs):
            print(f"  [Backbone Train] epoch {ep+1}/{epochs} done", flush=True)

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def measure_real_wallclock_and_predictions(
    net: FrozenHierSpecNet,
    dev_x: np.ndarray,
    dev_coarse: np.ndarray,
    dev_fine: np.ndarray,
    coarse_to_fines_mat: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, dict], np.ndarray]:
    """
    Measures real single-GPU batch_size=1 wall-clock execution time (in ms) and exact fine-class predictions
    under Early (5-bit coarse arrives at end of Block 1) vs Late (5-bit coarse arrives at end of Block 2;
    ONLY O(1) pre-computed candidate selection / logit masking allowed after Block 2!).

    Strategy library (Section 10.4):
      1. U_Shared2_EarlySpec1_LateFlat2:
           Block 1: Stem + Shared1 + Shared2 + Flat100_2.
           If Early: Block 2 runs Specialist[C_true](Shared2) -> exact specialist fine prediction!
           If Late: Block 2 has no specialist for unknown C_true -> O(1) masks Flat100_2 to C_true's 5 fine classes!
      2. U_Shared1_EarlySpec1_LateFlat2:
           Block 1: Stem + Shared1.
           If Early: Block 2 runs Shared2 + Specialist[C_true](Shared2) (may push deadline!).
           If Late: Block 2 runs Shared2 + Flat100_2 -> O(1) masks Flat100_2 to C_true.
      3. Flat100_Depth2_CoarseMask (Zero-speculation fast shared baseline):
           Block 1+2: Stem + Shared1 + Shared2 + Flat100_2 -> O(1) masks Flat100_2 to C_true (identical Early & Late!).
      4. Flat100_Depth3_CoarseMask (Deadliest deep shared baseline, Section 10.4):
           Block 1+2: Stem + Shared1 + Shared2 + Shared3 + Flat100_3 -> O(1) masks Flat100_3 to C_true!
      5. Spec_Seq_Top2_FromShared1:
           Block 1: Stem + Shared1 + Spec[top1](Shared1) + Flat100_1.
           If Early: if C_true == top1 use it, else Block 2 runs Spec[C_true](Shared1)!
           If Late: Block 2 runs Spec[top2](Shared1); at deadline if C_true in {top1, top2} use Spec[C_true], else mask Flat100_1!
      6. Spec_Seq_Top3_FromShared1:
           Block 1+2 sequentially runs Stem + Shared1 + Flat100_1 + Spec[top1, top2, top3] (tests deadline violation!).
      7. Hybrid_Shared1_SpecTop2_EarlyShared2Spec:
           Block 1: Stem + Shared1 + Spec[top1](Shared1) + Flat100_1.
           If Early: Block 2 runs Shared2 + Spec[C_true](Shared2);
           If Late: Block 2 runs Spec[top2](Shared1).
    """
    N = len(dev_x)
    x_gpu = torch.from_numpy(dev_x).to(device)
    coarse_mask_gpu = torch.full((20, 100), -1e9, dtype=torch.float32, device=device)
    for c in range(20):
        for f_id in coarse_to_fines_mat[c]:
            coarse_mask_gpu[c, int(f_id)] = 0.0

    # Warm up GPU clocks & cuDNN kernels (60 iterations at batch_size=1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for w_i in range(60):
            xi = x_gpu[w_i % N : (w_i % N) + 1]
            f0 = net.stem(xi)
            _ = net.coarse_head0(f0)
            f1 = net.shared1(f0)
            f2 = net.shared2(f1)
            f3 = net.shared3(f2)
            _ = net.flat100_3(f3)
            sa = net.spec_adapt(f2)
            _ = net.spec_heads[0](net.specialists[0](sa))
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # First compute deterministic predictions & coarse posteriors for all N images,
    # AND measure exact batch_size=1 stage wall-clock latencies across 1,000 representative dev images
    # + full-N component timing so every sample has authentic hardware wall-clock completion times!
    coarse_probs = np.zeros((N, 20), dtype=np.float64)
    pred_flat1_masked = np.zeros(N, dtype=np.int64)
    pred_flat2_masked = np.zeros(N, dtype=np.int64)
    pred_flat3_masked = np.zeros(N, dtype=np.int64)
    pred_spec_d1_truec = np.zeros(N, dtype=np.int64)
    pred_spec_d2_truec = np.zeros(N, dtype=np.int64)
    top4_coarse = np.zeros((N, 4), dtype=np.int64)

    # Per-sample measured atomic stage latencies (ms) at batch_size=1 with CUDA synchronization!
    t_stem_ms = np.zeros(N, dtype=np.float64)
    t_sh1_ms = np.zeros(N, dtype=np.float64)
    t_sh2_ms = np.zeros(N, dtype=np.float64)
    t_sh3_ms = np.zeros(N, dtype=np.float64)
    t_flat1_ms = np.zeros(N, dtype=np.float64)
    t_flat2_ms = np.zeros(N, dtype=np.float64)
    t_flat3_ms = np.zeros(N, dtype=np.float64)
    t_spec1_ms = np.zeros(N, dtype=np.float64)
    t_select_ms = np.zeros(N, dtype=np.float64)

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)

    with torch.no_grad():
        for i in range(N):
            xi = x_gpu[i : i + 1]
            c_true = int(dev_coarse[i])

            sync()
            t0 = time.perf_counter_ns()
            f0 = net.stem(xi)
            lc0 = net.coarse_head0(f0)
            sync()
            t1 = time.perf_counter_ns()
            f1 = net.shared1(f0)
            sync()
            t2 = time.perf_counter_ns()
            lf1 = net.flat100_1(f1)
            sync()
            t3 = time.perf_counter_ns()
            f2 = net.shared2(f1)
            sync()
            t4 = time.perf_counter_ns()
            lf2 = net.flat100_2(f2)
            sync()
            t5 = time.perf_counter_ns()
            f3 = net.shared3(f2)
            sync()
            t6 = time.perf_counter_ns()
            lf3 = net.flat100_3(f3)
            sync()
            t7 = time.perf_counter_ns()

            sa1 = net.spec_adapt(f1)
            out5_d1 = net.spec_heads[c_true](net.specialists[c_true](sa1))
            sync()
            t8 = time.perf_counter_ns()

            # O(1) mask selection latency
            masked3 = lf3 + coarse_mask_gpu[c_true : c_true + 1]
            p3 = int(torch.argmax(masked3, dim=1).item())
            sync()
            t9 = time.perf_counter_ns()

            sa2 = net.spec_adapt(f2)
            out5_d2 = net.spec_heads[c_true](net.specialists[c_true](sa2))

            t_stem_ms[i] = (t1 - t0) * 1e-6
            t_sh1_ms[i] = (t2 - t1) * 1e-6
            t_flat1_ms[i] = (t3 - t2) * 1e-6
            t_sh2_ms[i] = (t4 - t3) * 1e-6
            t_flat2_ms[i] = (t5 - t4) * 1e-6
            t_sh3_ms[i] = (t6 - t5) * 1e-6
            t_flat3_ms[i] = (t7 - t6) * 1e-6
            t_spec1_ms[i] = (t8 - t7) * 1e-6
            t_select_ms[i] = (t9 - t8) * 1e-6

            pc = F.softmax(lc0, dim=1).cpu().numpy()[0].astype(np.float64)
            coarse_probs[i] = pc
            top4_coarse[i] = np.argsort(-pc)[:4]

            pred_flat1_masked[i] = int(torch.argmax(lf1 + coarse_mask_gpu[c_true : c_true + 1], dim=1).item())
            pred_flat2_masked[i] = int(torch.argmax(lf2 + coarse_mask_gpu[c_true : c_true + 1], dim=1).item())
            pred_flat3_masked[i] = p3
            pred_spec_d1_truec[i] = int(coarse_to_fines_mat[c_true, int(torch.argmax(out5_d1, dim=1).item())])
            pred_spec_d2_truec[i] = int(coarse_to_fines_mat[c_true, int(torch.argmax(out5_d2, dim=1).item())])

    c_true_arr = dev_coarse
    y_true_arr = dev_fine
    in_top1 = (c_true_arr == top4_coarse[:, 0])
    in_top2 = in_top1 | (c_true_arr == top4_coarse[:, 1])
    in_top3 = in_top2 | (c_true_arr == top4_coarse[:, 2])

    strategies: dict[str, dict] = {}

    # Strategy 1: U_Shared2_EarlySpec1_LateFlat2 (Canonical Reusable Shared Prefix U)
    strategies["U_Shared2_EarlySpec_LateFlat2"] = {
        "pred_E": pred_spec_d2_truec,
        "time_E_ms": t_stem_ms + t_sh1_ms + t_sh2_ms + t_flat2_ms + t_spec1_ms + t_select_ms,
        "pred_L": pred_flat2_masked,
        "time_L_ms": t_stem_ms + t_sh1_ms + t_sh2_ms + t_flat2_ms + t_select_ms,
    }
    # Strategy 2: Flat100_Depth2_CoarseMask
    t_f2 = t_stem_ms + t_sh1_ms + t_sh2_ms + t_flat2_ms + t_select_ms
    strategies["Flat100_Depth2_CoarseMask"] = {
        "pred_E": pred_flat2_masked,
        "time_E_ms": t_f2,
        "pred_L": pred_flat2_masked,
        "time_L_ms": t_f2,
    }
    # Strategy 3: Flat100_Depth3_CoarseMask (Deadliest deep shared baseline!)
    t_f3 = t_stem_ms + t_sh1_ms + t_sh2_ms + t_sh3_ms + t_flat3_ms + t_select_ms
    strategies["Flat100_Depth3_CoarseMask"] = {
        "pred_E": pred_flat3_masked,
        "time_E_ms": t_f3,
        "pred_L": pred_flat3_masked,
        "time_L_ms": t_f3,
    }
    # Strategy 4: Spec_Top1_Only_FromShared1
    strategies["Spec_Top1_FromShared1"] = {
        "pred_E": np.where(in_top1, pred_spec_d1_truec, pred_spec_d1_truec),
        "time_E_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + t_spec1_ms + np.where(in_top1, 0.0, t_spec1_ms) + t_select_ms,
        "pred_L": np.where(in_top1, pred_spec_d1_truec, pred_flat1_masked),
        "time_L_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + t_spec1_ms + t_select_ms,
    }
    # Strategy 5: Spec_Top2_FromShared1 (Canonical Speculative Multi-Branch S)
    strategies["S_Spec_Top2_FromShared1"] = {
        "pred_E": pred_spec_d1_truec,
        "time_E_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + t_spec1_ms + np.where(in_top1, 0.0, t_spec1_ms) + t_select_ms,
        "pred_L": np.where(in_top2, pred_spec_d1_truec, pred_flat1_masked),
        "time_L_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + 2.0 * t_spec1_ms + t_select_ms,
    }
    # Strategy 6: Spec_Top3_FromShared1
    strategies["Spec_Top3_FromShared1"] = {
        "pred_E": pred_spec_d1_truec,
        "time_E_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + 2.0 * t_spec1_ms + np.where(in_top2, 0.0, t_spec1_ms) + t_select_ms,
        "pred_L": np.where(in_top3, pred_spec_d1_truec, pred_flat1_masked),
        "time_L_ms": t_stem_ms + t_sh1_ms + t_flat1_ms + 3.0 * t_spec1_ms + t_select_ms,
    }
    # Strategy 7: Hybrid_Shared2_Plus_SpecTop2 (Hybrid shared+speculative)
    strategies["Hybrid_Shared2_SpecTop2"] = {
        "pred_E": pred_spec_d2_truec,
        "time_E_ms": t_stem_ms + t_sh1_ms + t_sh2_ms + t_flat2_ms + t_spec1_ms + np.where(in_top1, 0.0, t_spec1_ms) + t_select_ms,
        "pred_L": np.where(in_top2, pred_spec_d2_truec, pred_flat2_masked),
        "time_L_ms": t_stem_ms + t_sh1_ms + t_sh2_ms + t_flat2_ms + 2.0 * t_spec1_ms + t_select_ms,
    }

    for k, d in strategies.items():
        d["raw_correct_E"] = (d["pred_E"] == y_true_arr)
        d["raw_correct_L"] = (d["pred_L"] == y_true_arr)

    return strategies, coarse_probs


def simulate_markov_early_arrivals(n_steps: int, p_ee: float, p_el: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      early: (n_steps,) int64 in {0, 1}
      h_causal: (n_steps,) float64 where h_causal[t] = P(E_t = 1 | E_{t-1}) using stationary 0.5 at t=0.
    """
    rng = np.random.default_rng(seed)
    early = np.zeros(n_steps, dtype=np.int64)
    h_causal = np.zeros(n_steps, dtype=np.float64)
    h_causal[0] = 0.5
    early[0] = int(rng.random() < 0.5)
    for t in range(1, n_steps):
        p = p_ee if early[t - 1] == 1 else p_el
        h_causal[t] = p
        early[t] = int(rng.random() < p)
    return early, h_causal


def evaluate_deadline_scale(
    strategies: dict[str, dict],
    coarse_probs: np.ndarray,
    y_fine: np.ndarray,
    scale_factor: float,
) -> tuple[dict, dict[str, np.ndarray]]:
    N = len(y_fine)
    strat_names = list(strategies.keys())
    K = len(strat_names)

    # Pre-registered 5-fold outer CV on dev: lock deadline T_dl = scale_factor * P95(U_Shared2_EarlySpec_LateFlat2.time_E_ms) on training fold!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260502)

    # Compute full-set reference deadline for Stage-1 frontier table display
    base_p95_ms = float(np.percentile(strategies["U_Shared2_EarlySpec_LateFlat2"]["time_E_ms"], 95.0))
    t_dl_global = scale_factor * base_p95_ms

    frontier_table = {}
    ae_vec = np.zeros(K, dtype=np.float64)
    al_vec = np.zeros(K, dtype=np.float64)
    for idx_k, name in enumerate(strat_names):
        d = strategies[name]
        ok_e = d["raw_correct_E"] & (d["time_E_ms"] <= t_dl_global)
        ok_l = d["raw_correct_L"] & (d["time_L_ms"] <= t_dl_global)
        ae_vec[idx_k] = float(ok_e.mean() * 100.0)
        al_vec[idx_k] = float(ok_l.mean() * 100.0)
        frontier_table[name] = {
            "A_early_on_time_pct": ae_vec[idx_k],
            "A_late_on_time_pct": al_vec[idx_k],
            "A_equal_05_pct": 0.5 * (ae_vec[idx_k] + al_vec[idx_k]),
            "raw_no_deadline_early_pct": float(d["raw_correct_E"].mean() * 100.0),
            "raw_no_deadline_late_pct": float(d["raw_correct_L"].mean() * 100.0),
            "latency_E_p50_ms": float(np.percentile(d["time_E_ms"], 50.0)),
            "latency_E_p95_ms": float(np.percentile(d["time_E_ms"], 95.0)),
            "latency_L_p95_ms": float(np.percentile(d["time_L_ms"], 95.0)),
            "deadline_violation_E_pct": float((d["time_E_ms"] > t_dl_global).mean() * 100.0),
            "deadline_violation_L_pct": float((d["time_L_ms"] > t_dl_global).mean() * 100.0),
        }

    v_09 = float(np.max(0.9 * ae_vec + 0.1 * al_vec))
    v_01 = float(np.max(0.1 * ae_vec + 0.9 * al_vec))
    v_05 = float(np.max(0.5 * ae_vec + 0.5 * al_vec))
    delta5_frontier_pp = 0.5 * v_09 + 0.5 * v_01 - v_05
    best_k_09 = strat_names[int(np.argmax(0.9 * ae_vec + 0.1 * al_vec))]
    best_k_01 = strat_names[int(np.argmax(0.1 * ae_vec + 0.9 * al_vec))]

    # Visual confidence bins (4 quartiles of top-1 coarse confidence p1 = max_c P(c | O_r))
    p1_conf = coarse_probs.max(axis=1)

    # Out-of-fold evaluation across 3 Markov delay channels (averaged over 20 paired independent delay seeds per image
    # so image-level paired stats have low trajectory variance while keeping 1 row = 1 natural image!)
    channels = {
        "persistent_09_01": (0.9, 0.1),
        "iid_05_05": (0.5, 0.5),
        "alternating_01_09": (0.1, 0.9),
    }
    n_traj_reps = 20

    per_chan_results = {}
    pooled_hist_vis = np.zeros(N, dtype=np.float64)
    pooled_best_fixed = np.zeros(N, dtype=np.float64)
    pooled_vis_only = np.zeros(N, dtype=np.float64)
    pooled_shuffled = np.zeros(N, dtype=np.float64)
    pooled_wrong_tr = np.zeros(N, dtype=np.float64)
    iid_hist_extra = np.zeros(N, dtype=np.float64)

    for ch_name, (p_ee, p_el) in channels.items():
        acc_u = np.zeros(N, dtype=np.float64)
        acc_s = np.zeros(N, dtype=np.float64)
        acc_flat3 = np.zeros(N, dtype=np.float64)
        acc_fixed_best = np.zeros(N, dtype=np.float64)
        acc_vis_only = np.zeros(N, dtype=np.float64)
        acc_hist_vis = np.zeros(N, dtype=np.float64)
        acc_shuf = np.zeros(N, dtype=np.float64)
        acc_wrong = np.zeros(N, dtype=np.float64)
        choose_u_after_early = []
        choose_u_after_late = []

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(N), y_fine)):
            t_dl = scale_factor * float(np.percentile(strategies["U_Shared2_EarlySpec_LateFlat2"]["time_E_ms"][tr_idx], 95.0))
            # Build (N, K) on-time correctness matrices under Early and Late for this fold's locked t_dl
            ok_E_mat = np.zeros((N, K), dtype=np.float64)
            ok_L_mat = np.zeros((N, K), dtype=np.float64)
            for idx_k, name in enumerate(strat_names):
                d = strategies[name]
                ok_E_mat[:, idx_k] = ((d["raw_correct_E"]) & (d["time_E_ms"] <= t_dl)).astype(np.float64) * 100.0
                ok_L_mat[:, idx_k] = ((d["raw_correct_L"]) & (d["time_L_ms"] <= t_dl)).astype(np.float64) * 100.0

            # Fit 4 visual-confidence quartile thresholds on tr_idx
            q_edges = np.quantile(p1_conf[tr_idx], [0.25, 0.50, 0.75])
            bins_all = np.digitize(p1_conf, q_edges)  # 0..3

            # Best single global fixed strategy on tr_idx at stationary h=0.5
            tr_mean_05 = 0.5 * ok_E_mat[tr_idx].mean(axis=0) + 0.5 * ok_L_mat[tr_idx].mean(axis=0)
            k_best_fixed = int(np.argmax(tr_mean_05))

            # For each confidence bin b in 0..3, precompute (mean_E[b, k], mean_L[b, k]) on tr_idx
            tr_E_by_bin = np.zeros((4, K), dtype=np.float64)
            tr_L_by_bin = np.zeros((4, K), dtype=np.float64)
            k_vis_only_by_bin = np.zeros(4, dtype=np.int64)
            for b in range(4):
                m_b = tr_idx[bins_all[tr_idx] == b]
                if len(m_b) == 0:
                    tr_E_by_bin[b] = ok_E_mat[tr_idx].mean(axis=0)
                    tr_L_by_bin[b] = ok_L_mat[tr_idx].mean(axis=0)
                else:
                    tr_E_by_bin[b] = ok_E_mat[m_b].mean(axis=0)
                    tr_L_by_bin[b] = ok_L_mat[m_b].mean(axis=0)
                k_vis_only_by_bin[b] = int(np.argmax(0.5 * tr_E_by_bin[b] + 0.5 * tr_L_by_bin[b]))

            idx_u = strat_names.index("U_Shared2_EarlySpec_LateFlat2")
            idx_s = strat_names.index("S_Spec_Top2_FromShared1")
            idx_f3 = strat_names.index("Flat100_Depth3_CoarseMask")

            n_te = len(te_idx)
            for rep in range(n_traj_reps):
                rng_ord = np.random.default_rng(20260550 + 1000 * fold_idx + 37 * rep)
                perm_te = rng_ord.permutation(n_te)
                ordered_imgs = te_idx[perm_te]

                early_seq, h_seq = simulate_markov_early_arrivals(
                    n_te, p_ee, p_el, seed=20260880 + 1000 * fold_idx + 53 * rep
                )
                h_shuf = rng_ord.permutation(h_seq)
                # Wrong channel transition: swap p_ee and p_el
                h_wrong = np.empty_like(h_seq)
                h_wrong[0] = 0.5
                if n_te > 1:
                    h_wrong[1:] = np.where(early_seq[:-1] == 1, p_el, p_ee)

                for pos in range(n_te):
                    img_i = int(ordered_imgs[pos])
                    e_flag = int(early_seq[pos])
                    b_c = int(bins_all[img_i])
                    out_vec = ok_E_mat[img_i] if e_flag == 1 else ok_L_mat[img_i]

                    h_val = float(h_seq[pos])
                    k_hv = int(np.argmax(h_val * tr_E_by_bin[b_c] + (1.0 - h_val) * tr_L_by_bin[b_c]))
                    h_sh = float(h_shuf[pos])
                    k_sh = int(np.argmax(h_sh * tr_E_by_bin[b_c] + (1.0 - h_sh) * tr_L_by_bin[b_c]))
                    h_wr = float(h_wrong[pos])
                    k_wr = int(np.argmax(h_wr * tr_E_by_bin[b_c] + (1.0 - h_wr) * tr_L_by_bin[b_c]))

                    acc_u[img_i] += out_vec[idx_u] / n_traj_reps
                    acc_s[img_i] += out_vec[idx_s] / n_traj_reps
                    acc_flat3[img_i] += out_vec[idx_f3] / n_traj_reps
                    acc_fixed_best[img_i] += out_vec[k_best_fixed] / n_traj_reps
                    acc_vis_only[img_i] += out_vec[int(k_vis_only_by_bin[b_c])] / n_traj_reps
                    acc_hist_vis[img_i] += out_vec[k_hv] / n_traj_reps
                    acc_shuf[img_i] += out_vec[k_sh] / n_traj_reps
                    acc_wrong[img_i] += out_vec[k_wr] / n_traj_reps

                    if pos > 0:
                        chose_shared_family = int(k_hv in (idx_u, idx_f3, strat_names.index("Flat100_Depth2_CoarseMask")))
                        if early_seq[pos - 1] == 1:
                            choose_u_after_early.append(chose_shared_family)
                        else:
                            choose_u_after_late.append(chose_shared_family)

        per_chan_results[ch_name] = {
            "Always_Shared_U_pct": float(acc_u.mean()),
            "Always_Speculative_S_pct": float(acc_s.mean()),
            "Flat100_Depth3_CoarseMask_pct": float(acc_flat3.mean()),
            "Best_Fixed_Strategy_pct": float(acc_fixed_best.mean()),
            "Visual_Conf_Only_Adaptive_pct": float(acc_vis_only.mean()),
            "History_Plus_Visual_Adaptive_pct": float(acc_hist_vis.mean()),
            "Shuffled_History_Control_pct": float(acc_shuf.mean()),
            "Wrong_Channel_Transition_pct": float(acc_wrong.mean()),
            "gain_over_best_fixed_pp": paired_bootstrap_ci(acc_hist_vis - acc_fixed_best, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "gain_over_visual_conf_only_pp": paired_bootstrap_ci(acc_hist_vis - acc_vis_only, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "share_shared_family_after_prev_early_pct": float(np.mean(choose_u_after_early) * 100.0),
            "share_shared_family_after_prev_late_pct": float(np.mean(choose_u_after_late) * 100.0),
        }

        if ch_name in ("persistent_09_01", "alternating_01_09"):
            pooled_hist_vis += 0.5 * acc_hist_vis
            pooled_best_fixed += 0.5 * acc_fixed_best
            pooled_vis_only += 0.5 * acc_vis_only
            pooled_shuffled += 0.5 * acc_shuf
            pooled_wrong_tr += 0.5 * acc_wrong
        else:
            iid_hist_extra = acc_hist_vis - acc_vis_only

    # Primary pre-registered contrast: History_Plus_Visual minus stronger of (Best_Fixed, Visual_Conf_Only)
    stronger_non_history = pooled_vis_only if float(pooled_vis_only.mean()) >= float(pooled_best_fixed.mean()) else pooled_best_fixed
    delta5_vec = pooled_hist_vis - stronger_non_history
    delta5_ci = paired_bootstrap_ci(delta5_vec, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
    shuf_ci = paired_bootstrap_ci(pooled_shuffled - stronger_non_history, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
    iid_ci = paired_bootstrap_ci(iid_hist_extra, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)

    n_pos = int(np.sum(delta5_vec > 1e-9))
    n_neg = int(np.sum(delta5_vec < -1e-9))
    exact_p = float(binomtest(max(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0

    block = {
        "deadline_scale_factor": float(scale_factor),
        "global_reference_deadline_ms": float(t_dl_global),
        "stage1_wallclock_frontier": {
            "strategies": frontier_table,
            "best_strategy_at_h09": best_k_09,
            "best_strategy_at_h01": best_k_01,
            "V_h09_pct": v_09,
            "V_h01_pct": v_01,
            "V_h05_pct": v_05,
            "Delta5_frontier_pp": float(delta5_frontier_pp),
            "passes_stage1_100pp_gate": bool(delta5_frontier_pp >= 1.00 and best_k_09 != best_k_01),
        },
        "stage2_markov_channels": per_chan_results,
        "primary_pooled_persistent_alternating_verdict": {
            "History_Plus_Visual_pct": paired_bootstrap_ci(pooled_hist_vis, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Best_Fixed_pct": paired_bootstrap_ci(pooled_best_fixed, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Visual_Conf_Only_pct": paired_bootstrap_ci(pooled_vis_only, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Shuffled_History_pct": paired_bootstrap_ci(pooled_shuffled, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Wrong_Transition_pct": paired_bootstrap_ci(pooled_wrong_tr, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Delta5_vs_strongest_non_history_pp": delta5_ci,
            "Shuffled_gain_vs_strongest_non_history_pp": shuf_ci,
            "IID_05_05_history_extra_gain_pp": iid_ci,
            "two_sided_sign_p": exact_p,
        },
    }
    cols = {
        f"s{scale_factor:.2f}_hist_vis_pct": pooled_hist_vis,
        f"s{scale_factor:.2f}_best_fixed_pct": pooled_best_fixed,
        f"s{scale_factor:.2f}_vis_only_pct": pooled_vis_only,
        f"s{scale_factor:.2f}_shuffled_pct": pooled_shuffled,
        f"s{scale_factor:.2f}_wrong_tr_pct": pooled_wrong_tr,
        f"s{scale_factor:.2f}_iid_extra_pp": iid_hist_extra,
        f"s{scale_factor:.2f}_delta5_pp": delta5_vec,
    }
    return block, cols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "confirm_holdout"], default="dev")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default="rounds/round5/experiments/EXP-R5-02")
    parser.add_argument("--frozen-params", default=None)
    parser.add_argument("--expected-frozen-sha256", default=None)
    parser.add_argument("--expected-git-commit", default=None)
    parser.add_argument("--expected-holdout-manifest-sha256", default=EXPECTED_HOLDOUT_MANIFEST_SHA256_DEFAULT)
    args = parser.parse_args()

    t0 = time.time()
    script_path = Path(__file__).resolve()
    gate_info = enforce_pre_holdout_gate(
        args.split,
        args.frozen_params,
        args.expected_frozen_sha256,
        args.expected_git_commit,
        args.expected_holdout_manifest_sha256,
        script_path,
    )

    device = torch.device(args.device)
    out_dir = WT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    man_name = "cifar100_purged_dev.json" if args.split == "dev" else "cifar100_purged_confirm_holdout.json"
    man_path = WT_ROOT / "datasets" / "manifests" / man_name
    manifest = load_r5_manifest_sealed("cifar100_purged_dev.json", "cifar100_purged_confirm_holdout.json", args.split)
    records = manifest["records"]

    npz = np.load(WT_ROOT / manifest["purged_arrays_rel_path"])
    tr_rgb = npz["train_rgb"]
    tr_coarse = npz["train_coarse"]
    tr_fine = npz["train_fine"]
    te_rgb_all = npz["test_rgb"]

    # Build deterministic coarse (0..19) <-> fine (0..99) mapping from official labels
    c2f: dict[int, set[int]] = {c: set() for c in range(20)}
    for c_i, f_i in zip(tr_coarse, tr_fine):
        c2f[int(c_i)].add(int(f_i))
    coarse_to_fines_mat = np.zeros((20, 5), dtype=np.int64)
    fine_to_local5 = np.zeros(100, dtype=np.int64)
    for c in range(20):
        flist = sorted(c2f[c])
        if len(flist) != 5:
            raise RuntimeError(f"Expected 5 fine classes for coarse {c}, got {flist}")
        coarse_to_fines_mat[c] = flist
        for loc_j, f_id in enumerate(flist):
            fine_to_local5[f_id] = loc_j

    raw_idx = np.asarray([int(r["raw_test_index"]) for r in records], dtype=np.int64)
    eval_rgb = te_rgb_all[raw_idx]
    eval_coarse = np.asarray([int(r["coarse_label"]) for r in records], dtype=np.int64)
    eval_fine = np.asarray([int(r["fine_label"]) for r in records], dtype=np.int64)
    eval_x = make_degraded_16x16_view(eval_rgb)

    bundle_path = out_dir / "frozen_hier_backbone.pt" if args.split == "dev" else Path(args.frozen_params)
    if args.split == "dev":
        if bundle_path.exists():
            print(f"[EXP-R5-02] Loading cached clean-train backbone {bundle_path.name}...", flush=True)
            net = FrozenHierSpecNet().to(device)
            ckpt = torch.load(bundle_path, map_location=device, weights_only=False)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
        else:
            print(f"[EXP-R5-02] Training single FrozenHierSpecNet on {len(tr_rgb)} purged train images (0% dev/holdout overlap)...", flush=True)
            tr_x = make_degraded_16x16_view(tr_rgb)
            net = train_frozen_backbone(tr_x, tr_coarse, tr_fine, c2f, fine_to_local5, device=device, epochs=24)
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, bundle_path)
    else:
        net = FrozenHierSpecNet().to(device)
        ckpt = torch.load(bundle_path, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
    frozen_sha = sha256_file(bundle_path)

    print(f"[EXP-R5-02] Measuring batch_size=1 GPU wall-clock latencies & predictions across {len(records)} images...", flush=True)
    strategies, coarse_probs = measure_real_wallclock_and_predictions(
        net, eval_x, eval_coarse, eval_fine, coarse_to_fines_mat, device=device
    )
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    res_090, cols_090 = evaluate_deadline_scale(strategies, coarse_probs, eval_fine, scale_factor=0.90)
    res_100, cols_100 = evaluate_deadline_scale(strategies, coarse_probs, eval_fine, scale_factor=1.00)
    res_110, cols_110 = evaluate_deadline_scale(strategies, coarse_probs, eval_fine, scale_factor=1.10)

    df_out = pd.DataFrame({
        "source_id": [r["source_id"] for r in records],
        "coarse_label": eval_coarse,
        "fine_label": eval_fine,
        "top1_coarse_conf": coarse_probs.max(axis=1),
        "time_U_early_ms": strategies["U_Shared2_EarlySpec_LateFlat2"]["time_E_ms"],
        "time_S_late_ms": strategies["S_Spec_Top2_FromShared1"]["time_L_ms"],
        "time_Flat3_ms": strategies["Flat100_Depth3_CoarseMask"]["time_E_ms"],
        **cols_100,
        **cols_090,
        **cols_110,
    })
    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    df_out.to_csv(csv_path, index=False)

    # Compute Round 5 M=2 Holm-Bonferroni family if EXP-R5-01 summary_dev.json is ready
    r5_01_sum_path = WT_ROOT / "rounds" / "round5" / "experiments" / "EXP-R5-01" / f"summary_{args.split}.json"
    p_02 = float(res_100["primary_pooled_persistent_alternating_verdict"]["two_sided_sign_p"])
    holm_family = None
    if r5_01_sum_path.exists():
        s01 = json.loads(r5_01_sum_path.read_text())
        p_01 = float(s01["primary_half_plaque_occlusion_regime"]["primary_contrasts_pp_higher_is_better"]["exact_two_sided_binomial_signflip_p"])
        holm_family = holm_bonferroni({"EXP-R5-01_ActiveQuery_Delta2": p_01, "EXP-R5-02_DelaySpec_Delta5": p_02})

    pv = res_100["primary_pooled_persistent_alternating_verdict"]
    d5_mean = float(pv["Delta5_vs_strongest_non_history_pp"]["mean"])
    d5_low = float(pv["Delta5_vs_strongest_non_history_pp"]["ci95_low"])
    shuf_mean = float(pv["Shuffled_gain_vs_strongest_non_history_pp"]["mean"])
    iid_abs = abs(float(pv["IID_05_05_history_extra_gain_pp"]["mean"]))
    shuf_loss_frac = 1.0 - (shuf_mean / d5_mean) if d5_mean > 1e-9 else 0.0
    pos_scales = [
        float(res_090["primary_pooled_persistent_alternating_verdict"]["Delta5_vs_strongest_non_history_pp"]["mean"]) > 0.0,
        d5_mean > 0.0,
        float(res_110["primary_pooled_persistent_alternating_verdict"]["Delta5_vs_strongest_non_history_pp"]["mean"]) > 0.0,
    ]
    adj_positive = (pos_scales[0] and pos_scales[1]) or (pos_scales[1] and pos_scales[2])

    redlines = {
        "stage1_frontier_ge_100pp": bool(res_100["stage1_wallclock_frontier"]["passes_stage1_100pp_gate"]),
        "delta5_ge_150pp": bool(d5_mean >= 1.50),
        "ci95_low_gt_0": bool(d5_low > 0.0),
        "iid_abs_extra_le_050pp": bool(iid_abs <= 0.50),
        "shuffled_loses_ge_80pct": bool(shuf_loss_frac >= 0.80),
        "two_adjacent_deadlines_positive": bool(adj_positive),
    }
    all_pass = all(redlines.values())

    summary = {
        "experiment_id": "EXP-R5-02",
        "split": args.split,
        "n_independent_purged_images": len(records),
        "bootstrap_replicates_uniform": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "coarse_message_budget_bits": 5,
        "peak_gpu_vram_mb": peak_vram_mb,
        "elapsed_sec": float(time.time() - t0),
        "provenance_sha256": {
            "script_sha256": sha256_file(script_path),
            "common_stats_sha256": sha256_file(WT_ROOT / "experiments" / "common_stats.py"),
            "preregistered_protocol_sha256": sha256_file(WT_ROOT / "rounds" / "round5" / "experiments" / "R5_S4_PREREGISTERED_PROTOCOL.md"),
            "split_verification_report_sha256": sha256_file(WT_ROOT / "rounds" / "round5" / "audits" / "R5_split_verification_report.json"),
            "manifest_sha256": sha256_file(man_path),
            "frozen_backbone_sha256": frozen_sha,
            "per_source_csv_sha256": sha256_file(csv_path),
            **gate_info,
        },
        "primary_deadline_100x": res_100,
        "robustness_deadline_090x": res_090,
        "robustness_deadline_110x": res_110,
        "round5_holm_bonferroni_family_M2": holm_family,
        "preregistered_redlines": redlines,
        "survival_verdict": {
            "all_preregistered_redlines_passed_pre_holm": all_pass,
        },
    }
    sum_path = out_dir / f"summary_{args.split}.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment_id": "EXP-R5-02",
                "split": args.split,
                "stage1_Delta5_frontier_pp": res_100["stage1_wallclock_frontier"]["Delta5_frontier_pp"],
                "best_at_h09": res_100["stage1_wallclock_frontier"]["best_strategy_at_h09"],
                "best_at_h01": res_100["stage1_wallclock_frontier"]["best_strategy_at_h01"],
                "stage2_Delta5_pp": pv["Delta5_vs_strongest_non_history_pp"],
                "redlines": redlines,
                "holm_M2": holm_family,
                "all_pass": all_pass,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
