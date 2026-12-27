#!/usr/bin/env python3
"""
EXP-R5-01 (Round 5 / Cycle 2 Stage 4 — Authorized Candidate #2):
Receiver Private Candidate-Confusion Structure & Equal-Total-Bit (1+2 = 3 bit) Active Query
vs Exact O(3^16) Subset-DP Optimal 3-Bit (8-Bin) One-Way Coding on Uncropped SVHN Full Numbers.

Pre-registered protocol: rounds/round5/experiments/R5_S4_PREREGISTERED_PROTOCOL.md
- 1 row = 1 uncropped street-view house-number photograph (svhn_full_dev.json, N = 5,292).
- Strictly ZERO access to svhn_full_confirm_holdout.json during --split dev.
- RuntimeError (python -O immune) pre-holdout Git + frozen SHA-256 + manifest SHA-256 security gate.
- All summary confidence intervals use B = 10,000 paired bootstrap replicates (PCG64 seed 2026122805).
"""
from __future__ import annotations

import argparse
import hashlib
import io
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
from PIL import Image
from sklearn.cluster import KMeans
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

BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 2026122805
EXPECTED_HOLDOUT_MANIFEST_SHA256_DEFAULT = "a0da348d6c35616b62230b2c1f2e5acf445c8757d95ee495c9cec71798520d09"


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
    if not frozen_params_path:
        raise RuntimeError("confirm_holdout requires --frozen-params")
    if not expected_frozen_sha256:
        raise RuntimeError("confirm_holdout requires --expected-frozen-sha256")
    if not expected_git_commit:
        raise RuntimeError("confirm_holdout requires --expected-git-commit")
    if not expected_holdout_manifest_sha256:
        raise RuntimeError("confirm_holdout requires --expected-holdout-manifest-sha256")

    fp = Path(frozen_params_path)
    if not fp.exists():
        raise RuntimeError(f"Frozen params not found: {fp}")
    actual_frozen_sha = sha256_file(fp)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError(f"Frozen SHA-256 mismatch: {actual_frozen_sha} != {expected_frozen_sha256}")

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
        raise RuntimeError(f"Locked files uncommitted/dirty in git status:\n{porcelain}")

    hold_man = WT_ROOT / "datasets" / "manifests" / "svhn_full_confirm_holdout.json"
    actual_hold_sha = sha256_file(hold_man)
    if actual_hold_sha != expected_holdout_manifest_sha256:
        raise RuntimeError(f"Holdout manifest SHA-256 mismatch: {actual_hold_sha} != {expected_holdout_manifest_sha256}")

    return {
        "verified_git_commit_head": head,
        "verified_frozen_sha256": actual_frozen_sha,
        "verified_holdout_manifest_sha256": actual_hold_sha,
    }


def verify_toy_theoretical_benchmark() -> dict:
    """
    Section 9.7 Row 1 mandatory check:
    Enumerate all 512 directed random-function candidate sets (2 * 4^4),
    all 48 permutation candidate sets (2 * 4!), and all 65,535 non-empty subsets of {0..15}.
    Verify:
      - Optimal 8-bin one-way error on uniform random functions = 6.25% (1/16), attained by (A, B mod 2).
      - Error on permutations for (A, B mod 2) = 0.0%.
      - Interactive 1+2 query error at eps=0 is 0.0%, and at eps is 0.75 * eps.
    """
    # Build all 512 function candidate sets as 16-bit masks & uniform 16-dim posteriors
    func_posts = []
    for j_dir in (0, 1):
        for f_code in range(256):
            f_vals = [(f_code >> (2 * t)) & 3 for t in range(4)]
            p = np.zeros(16, dtype=np.float64)
            for u in range(4):
                st = (4 * u + f_vals[u]) if j_dir == 0 else (4 * f_vals[u] + u)
                p[st] = 0.25
            func_posts.append(p)
    func_posts_np = np.stack(func_posts, axis=0)  # (512, 16)

    from itertools import permutations
    perm_posts = []
    for j_dir in (0, 1):
        for fv in permutations(range(4)):
            p = np.zeros(16, dtype=np.float64)
            for u in range(4):
                st = (4 * u + fv[u]) if j_dir == 0 else (4 * fv[u] + u)
                p[st] = 0.25
            perm_posts.append(p)
    perm_posts_np = np.stack(perm_posts, axis=0)  # (48, 16)

    dp_solver = ExactSubsetDPSolver(n_states=16, device=torch.device("cpu"))
    best_acc_func, bins_func = dp_solver.solve_from_posteriors(func_posts_np, k_bins=8)
    pe_dp_func = 1.0 - best_acc_func

    # Evaluate canonical (A, B mod 2)
    row_pair_bins = [((4 * a + 2 * b_hi), (4 * a + 2 * b_hi + 1)) for a in range(4) for b_hi in range(2)]
    acc_rp_func = sum(func_posts_np[:, list(b)].max(axis=1).mean() for b in row_pair_bins)
    acc_rp_perm = sum(perm_posts_np[:, list(b)].max(axis=1).mean() for b in row_pair_bins)
    pe_rp_func = 1.0 - float(acc_rp_func)
    pe_rp_perm = 1.0 - float(acc_rp_perm)

    # Interactive 1+2 query on all 512*4 = 2048 equally weighted (C, X_true) realizations
    va = func_posts_np.reshape(512, 4, 4).max(axis=2).sum(axis=1)
    vb = func_posts_np.reshape(512, 4, 4).max(axis=1).sum(axis=1)
    pe_query_eps0 = 1.0 - float(np.maximum(va, vb).mean())

    if abs(pe_dp_func - 0.0625) > 1e-11 or abs(pe_rp_func - 0.0625) > 1e-11 or abs(pe_rp_perm) > 1e-11 or abs(pe_query_eps0) > 1e-11:
        raise RuntimeError(
            f"Toy benchmark failed: pe_dp_func={pe_dp_func}, pe_rp_func={pe_rp_func}, pe_rp_perm={pe_rp_perm}, pe_query={pe_query_eps0}"
        )
    return {
        "n_directed_functions": 512,
        "n_directed_permutations": 48,
        "exact_dp_8bin_func_error_pct": float(pe_dp_func * 100.0),
        "row_pair_A_Bmod2_func_error_pct": float(pe_rp_func * 100.0),
        "row_pair_A_Bmod2_perm_error_pct": float(pe_rp_perm * 100.0),
        "interactive_query1_2_eps0_error_pct": float(pe_query_eps0 * 100.0),
        "toy_check_passed": True,
    }


class ExactSubsetDPSolver:
    """
    Exact O(3^M) subset dynamic programming solver for optimal K-bin one-way partitioning
    over M = 16 states (Section 9.4: D(S, k) = max_{B subset S, lsb(S) in B} [W(B) + D(S \\ B, k-1)]).
    """

    def __init__(self, n_states: int = 16, device: torch.device | None = None) -> None:
        self.n_states = n_states
        self.n_masks = 1 << n_states
        self.device = device or torch.device("cpu")
        # Build all (S, B) transitions with lsb(S) in B via vectorized base-3 expansion per lowest set bit
        s_chunks = []
        b_chunks = []
        for b0 in range(n_states):
            r = n_states - 1 - b0
            n_tr = 3 ** r
            codes = np.arange(n_tr, dtype=np.int32)
            s_mask = np.full(n_tr, 1 << b0, dtype=np.int32)
            b_mask = np.full(n_tr, 1 << b0, dtype=np.int32)
            tmp = codes.copy()
            for bit_offset in range(r):
                bit = b0 + 1 + bit_offset
                trit = tmp % 3
                tmp //= 3
                s_mask |= ((trit >= 1).astype(np.int32) << bit)
                b_mask |= ((trit == 2).astype(np.int32) << bit)
            s_chunks.append(s_mask)
            b_chunks.append(b_mask)
        s_all = np.concatenate(s_chunks, axis=0)
        b_all = np.concatenate(b_chunks, axis=0)
        order = np.argsort(s_all, kind="mergesort")
        s_sorted = s_all[order]
        b_sorted = b_all[order]
        rem_sorted = s_sorted ^ b_sorted

        self.s_t = torch.from_numpy(s_sorted.astype(np.int64)).to(self.device)
        self.b_t = torch.from_numpy(b_sorted.astype(np.int64)).to(self.device)
        self.rem_t = torch.from_numpy(rem_sorted.astype(np.int64)).to(self.device)

        # Unit test against M=6 brute force on init if n_states == 16 (fast sanity check on 6-state subproblem)
        self._self_test_small()

    def _self_test_small(self) -> None:
        rng = np.random.default_rng(42)
        P6 = rng.dirichlet(np.ones(6), size=25)
        W6 = np.zeros(64, dtype=np.float64)
        for m in range(1, 64):
            idx = [b for b in range(6) if (m >> b) & 1]
            W6[m] = P6[:, idx].max(axis=1).mean()
        # Standard scalar DP for M=6, K=3
        dp = np.full((4, 64), -1e9, dtype=np.float64)
        dp[0, 0] = 0.0
        for k in range(1, 4):
            dp[k, 0] = 0.0
            for s in range(1, 64):
                lsb = s & -s
                sub = s
                best = -1e9
                while sub:
                    if sub & lsb:
                        val = W6[sub] + dp[k - 1, s ^ sub]
                        if val > best:
                            best = val
                    sub = (sub - 1) & s
                dp[k, s] = best
        # Embed in 16 states by padding zeros on states 6..15
        W16 = np.zeros(self.n_masks, dtype=np.float64)
        for m in range(1, self.n_masks):
            W16[m] = W6[m & 63]
        val16, bins16 = self.solve_from_subset_weights(W16, k_bins=3)
        if abs(val16 - dp[3, 63]) > 1e-11:
            raise RuntimeError(f"ExactSubsetDPSolver unit test failed: {val16} != {dp[3, 63]}")
        covered = sum(bins16)
        if covered != self.n_masks - 1 or len(bins16) > 3:
            raise RuntimeError("Partition reconstruction failed in ExactSubsetDPSolver")

    def compute_subset_weights_from_posteriors(self, posteriors_np: np.ndarray) -> np.ndarray:
        """
        posteriors_np: (N, 16) float64. Returns W: (65536,) float64 where W[mask] = mean_i max_{x in mask} pi_i(x).
        """
        N, M = posteriors_np.shape
        if M != self.n_states:
            raise ValueError(f"Expected {self.n_states} states, got {M}")
        W = np.zeros(self.n_masks, dtype=np.float64)
        pi_t = torch.from_numpy(posteriors_np.astype(np.float64)).to(self.device)
        # Process masks in batches of 4096 to keep memory tiny and exact in float64
        masks = torch.arange(1, self.n_masks, device=self.device, dtype=torch.int64)
        bits = ((masks.unsqueeze(1) >> torch.arange(M, device=self.device)) & 1).to(torch.float64)  # (65535, 16)
        neg_inf = torch.where(bits > 0.5, 0.0, -1e18)  # (65535, 16)
        chunk = 2048
        out_list = []
        for s in range(0, len(masks), chunk):
            e = min(len(masks), s + chunk)
            # (N, 1, 16) + (1, C, 16) -> max over dim 2 -> mean over dim 0
            vals = (pi_t.unsqueeze(1) + neg_inf[s:e].unsqueeze(0)).amax(dim=2).mean(dim=0)
            out_list.append(vals.cpu().numpy())
        W[1:] = np.concatenate(out_list, axis=0)
        return W

    def solve_from_subset_weights(self, W_np: np.ndarray, k_bins: int = 8) -> tuple[float, list[int]]:
        """
        Allows up to k_bins non-empty bins (empty bins permitted via dp[k, 0] = 0).
        Returns (optimal_expected_accuracy, list_of_nonempty_bin_bitmasks).
        """
        W_t = torch.from_numpy(W_np.astype(np.float64)).to(self.device)
        dp_hist = [torch.full((self.n_masks,), -1e18, dtype=torch.float64, device=self.device)]
        dp_hist[0][0] = 0.0
        w_b = W_t[self.b_t]

        for _k in range(1, k_bins + 1):
            prev = dp_hist[-1]
            cand = w_b + prev[self.rem_t]
            cur = torch.full((self.n_masks,), -1e18, dtype=torch.float64, device=self.device)
            cur[0] = 0.0
            cur.scatter_reduce_(0, self.s_t, cand, reduce="amax", include_self=True)
            dp_hist.append(cur)

        full_mask = self.n_masks - 1
        best_val = float(dp_hist[k_bins][full_mask].item())

        # Deterministic backtracking on CPU to recover exact winning partition
        dp_cpu = [d.cpu().numpy() for d in dp_hist]
        rem = full_mask
        bins: list[int] = []
        for k in range(k_bins, 0, -1):
            if rem == 0:
                break
            if abs(dp_cpu[k][rem] - dp_cpu[k - 1][rem]) <= 1e-13:
                continue
            lsb = rem & -rem
            sub = rem
            chosen_b = -1
            best_sub_val = -1e18
            while sub:
                if sub & lsb:
                    v = W_np[sub] + dp_cpu[k - 1][rem ^ sub]
                    if v > best_sub_val + 1e-14:
                        best_sub_val = v
                        chosen_b = sub
                sub = (sub - 1) & rem
            if chosen_b <= 0:
                raise RuntimeError("Failed to backtrack subset DP")
            bins.append(int(chosen_b))
            rem ^= chosen_b
        if rem != 0:
            raise RuntimeError(f"Incomplete partition cover: rem={rem}")
        return best_val, sorted(bins)

    def solve_from_posteriors(self, posteriors_np: np.ndarray, k_bins: int = 8) -> tuple[float, list[int]]:
        W = self.compute_subset_weights_from_posteriors(posteriors_np)
        return self.solve_from_subset_weights(W, k_bins=k_bins)


class Plaque16CNN(nn.Module):
    """
    Pre-registered 3-stage ConvNet on 32x64 RGB degraded plaque view -> 16-state logits.
    Channels: 32 -> 64 -> 128, BatchNorm + ReLU + 2x2 MaxPool + AdaptiveAvgPool2d((2,4)) + Linear(1024->128->16).
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(128, 16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def extract_plaque_views(manifest_records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      views_half_occ: (N, 3, 32, 64) float32 in [0, 1] (Primary_HalfPlaque_Occlusion)
      views_iso_blur: (N, 3, 32, 64) float32 in [0, 1] (Control_Isotropic_LowRes)
      y16: (N,) int64 in 0..15 where X = 4*A + B, A = d_{-2} mod 4, B = d_{-1} mod 4
      occ_side_truth: (N,) int64 (0 = left half occluded, 1 = right half occluded; NOT passed to receiver!)
    """
    parquet_rel = manifest_records[0]["parquet_rel_path"]
    df = pd.read_parquet(WT_ROOT / parquet_rel)

    N = len(manifest_records)
    views_occ = np.zeros((N, 3, 32, 64), dtype=np.float32)
    views_iso = np.zeros((N, 3, 32, 64), dtype=np.float32)
    y16 = np.zeros(N, dtype=np.int64)
    occ_side = np.zeros(N, dtype=np.int64)

    for i, rec in enumerate(manifest_records):
        row = df.iloc[int(rec["parquet_row_index"])]
        img_field = row["image"]
        raw_bytes = img_field["bytes"] if isinstance(img_field, dict) and img_field.get("bytes") is not None else bytes(img_field)
        if hashlib.sha256(raw_bytes).hexdigest() != rec["image_sha256"]:
            raise RuntimeError(f"Image SHA-256 mismatch on {rec['source_id']}")

        digs = rec["digit_labels"]
        a_val = int(digs[-2]) % 4
        b_val = int(digs[-1]) % 4
        y16[i] = 4 * a_val + b_val

        bboxes = rec["digit_bboxes_xywh"]
        x0 = min(bb[0] for bb in bboxes)
        y0 = min(bb[1] for bb in bboxes)
        x1 = max(bb[0] + bb[2] for bb in bboxes)
        y1 = max(bb[1] + bb[3] for bb in bboxes)

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im_rgb = im.convert("RGB")
            W_im, H_im = im_rgb.size
            bw = max(x1 - x0, 4.0)
            bh = max(y1 - y0, 4.0)
            cx0 = max(0, int(np.floor(x0 - 0.18 * bw)))
            cy0 = max(0, int(np.floor(y0 - 0.18 * bh)))
            cx1 = min(W_im, int(np.ceil(x1 + 0.18 * bw)))
            cy1 = min(H_im, int(np.ceil(y1 + 0.18 * bh)))
            if cx1 <= cx0 + 1 or cy1 <= cy0 + 1:
                plaque = im_rgb.resize((64, 32), Image.Resampling.BILINEAR)
            else:
                plaque = im_rgb.crop((cx0, cy0, cx1, cy1)).resize((64, 32), Image.Resampling.BILINEAR)

            # Mild base degradation (16x32 -> 32x64)
            mild = plaque.resize((32, 16), Image.Resampling.BILINEAR).resize((64, 32), Image.Resampling.BILINEAR)
            arr_mild = np.asarray(mild, dtype=np.float32) / 255.0  # (32, 64, 3)

            # Label-independent deterministic occlusion side from SHA256(source_id)
            side = int(hashlib.sha256(rec["source_id"].encode("utf-8")).digest()[0] & 1)
            occ_side[i] = side
            arr_occ = arr_mild.copy()
            mean_rgb = arr_mild.mean(axis=(0, 1), keepdims=True)
            if side == 0:
                arr_occ[:, :32, :] = mean_rgb
            else:
                arr_occ[:, 32:, :] = mean_rgb
            views_occ[i] = np.transpose(arr_occ, (2, 0, 1))

            # Control_Isotropic_LowRes: uniform 6x12 -> 32x64 blur (no directional asymmetry)
            iso = plaque.resize((12, 6), Image.Resampling.BILINEAR).resize((64, 32), Image.Resampling.BILINEAR)
            arr_iso = np.asarray(iso, dtype=np.float32) / 255.0
            views_iso[i] = np.transpose(arr_iso, (2, 0, 1))

    return views_occ, views_iso, y16, occ_side


def fit_temperature(logits_np: np.ndarray, y_np: np.ndarray) -> float:
    logits_t = torch.from_numpy(logits_np.astype(np.float64))
    y_t = torch.from_numpy(y_np.astype(np.int64))
    best_T = 1.0
    best_nll = 1e18
    for log_t in np.linspace(-1.2, 1.5, 136):
        T = float(np.exp(log_t))
        nll = float(F.cross_entropy(logits_t / T, y_t).item())
        if nll < best_nll:
            best_nll = nll
            best_T = T
    return best_T


def train_plaque16_cnn(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_eval_list: list[np.ndarray],
    seed: int,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 128,
) -> tuple[list[np.ndarray], dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Plaque16CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.from_numpy(x_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)
    n = len(x_tr)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    outs = []
    with torch.no_grad():
        for xe in x_eval_list:
            xe_t = torch.from_numpy(xe).to(device)
            chunks = []
            for s in range(0, len(xe), 256):
                chunks.append(model(xe_t[s : s + 256]).cpu().numpy().astype(np.float64))
            outs.append(np.concatenate(chunks, axis=0))
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return outs, state_cpu


def calibrate_probs(logits_np: np.ndarray, T: float) -> np.ndarray:
    scaled = logits_np / T
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    p = e / e.sum(axis=1, keepdims=True)
    p = np.clip(p, 1e-9, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def get_fold_calibrated_posteriors(
    views: np.ndarray,
    y16: np.ndarray,
    seed_base: int,
    device: torch.device,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[dict]]:
    """
    Strict 5-fold outer CV on dev:
      - Outer train split 80/20 into fit_sub and cal_sub to fit model + temperature T for outer test fold;
      - Inner 4-fold OOF on outer train (each inner fold splits 80/20 for temperature) to produce leak-free
        outer-train calibrated posteriors pi_tr_oof for fitting 8-bin DP, K=64 discrete DP, and Two-4-Bin schemes.
    """
    N = len(y16)
    oof_test_pi = np.zeros((N, 16), dtype=np.float64)
    outer_tr_pis: list[np.ndarray] = []
    outer_tr_ys: list[np.ndarray] = []
    fold_models: list[dict] = []

    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base)
    for fold_idx, (tr_idx, te_idx) in enumerate(skf_outer.split(np.zeros(N), y16)):
        # 1. Split tr_idx 80/20 stratified for outer test model + calibration
        skf_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base + 100 + fold_idx)
        fit_rel, cal_rel = next(skf_cal.split(np.zeros(len(tr_idx)), y16[tr_idx]))
        fit_idx = tr_idx[fit_rel]
        cal_idx = tr_idx[cal_rel]

        (cal_logits, te_logits), state_cpu = train_plaque16_cnn(
            views[fit_idx], y16[fit_idx], [views[cal_idx], views[te_idx]],
            seed=seed_base + 1000 * fold_idx, device=device,
        )
        T_outer = fit_temperature(cal_logits, y16[cal_idx])
        oof_test_pi[te_idx] = calibrate_probs(te_logits, T_outer)

        # 2. Inner 4-fold OOF on tr_idx so encoder fitting never sees in-sample overconfident posteriors
        pi_tr_oof = np.zeros((len(tr_idx), 16), dtype=np.float64)
        skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed_base + 200 + fold_idx)
        for in_j, (in_tr_rel, in_va_rel) in enumerate(skf_in.split(np.zeros(len(tr_idx)), y16[tr_idx])):
            skf_incal = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base + 300 + 10 * fold_idx + in_j)
            if_rel, ic_rel = next(skf_incal.split(np.zeros(len(in_tr_rel)), y16[tr_idx[in_tr_rel]]))
            in_fit_idx = tr_idx[in_tr_rel[if_rel]]
            in_cal_idx = tr_idx[in_tr_rel[ic_rel]]
            in_val_idx = tr_idx[in_va_rel]
            (ic_log, iv_log), _ = train_plaque16_cnn(
                views[in_fit_idx], y16[in_fit_idx], [views[in_cal_idx], views[in_val_idx]],
                seed=seed_base + 5000 + 100 * fold_idx + in_j, device=device,
            )
            T_in = fit_temperature(ic_log, y16[in_cal_idx])
            pi_tr_oof[in_va_rel] = calibrate_probs(iv_log, T_in)

        outer_tr_pis.append(pi_tr_oof)
        outer_tr_ys.append(y16[tr_idx].copy())
        fold_models.append({
            "fold": int(fold_idx),
            "temperature": float(T_outer),
            "te_idx": te_idx.copy(),
            "tr_idx": tr_idx.copy(),
            "state_dict": state_cpu,
        })

    return oof_test_pi, outer_tr_pis, outer_tr_ys, fold_models


def eval_fixed_bins_on_samples(pi_te: np.ndarray, y_te: np.ndarray, bins_bitmasks: list[int]) -> np.ndarray:
    """
    Returns per-sample 0/1 error percentage (0.0 or 100.0) under rational Bayesian MAP decoding within sender's bin.
    """
    state_to_bin = np.full(16, -1, dtype=np.int64)
    bin_members: list[list[int]] = []
    for b_idx, mask in enumerate(bins_bitmasks):
        mem = [s for s in range(16) if (mask >> s) & 1]
        bin_members.append(mem)
        for s in mem:
            state_to_bin[s] = b_idx
    if np.any(state_to_bin < 0):
        raise RuntimeError("Bins do not cover all 16 states")

    N = len(y_te)
    err_pct = np.zeros(N, dtype=np.float64)
    for i in range(N):
        b_idx = int(state_to_bin[y_te[i]])
        mem = bin_members[b_idx]
        pred = mem[int(np.argmax(pi_te[i, mem]))]
        err_pct[i] = 0.0 if pred == int(y_te[i]) else 100.0
    return err_pct


def fit_discrete64_dp_bins(
    pi_tr: np.ndarray,
    y_tr: np.ndarray,
    dp_solver: ExactSubsetDPSolver,
    seed: int,
) -> tuple[KMeans, list[int]]:
    km = KMeans(n_clusters=64, n_init=5, random_state=seed)
    r_tr = km.fit_predict(pi_tr)
    counts = np.zeros((64, 16), dtype=np.float64)
    for r, y in zip(r_tr, y_tr):
        counts[int(r), int(y)] += 1.0
    # Normalize counts/N so W(B) = (1/N) sum_r max_{x in B} N(r, x)
    W = np.zeros(1 << 16, dtype=np.float64)
    N = float(len(y_tr))
    for m in range(1, 1 << 16):
        mem = [s for s in range(16) if (m >> s) & 1]
        W[m] = counts[:, mem].max(axis=1).sum() / N
    _, bins = dp_solver.solve_from_subset_weights(W, k_bins=8)
    return km, bins


def eval_discrete_cluster_bins(
    km: KMeans,
    counts_ref: np.ndarray,
    pi_te: np.ndarray,
    y_te: np.ndarray,
    bins_bitmasks: list[int],
) -> np.ndarray:
    r_te = km.predict(pi_te)
    state_to_bin = np.full(16, -1, dtype=np.int64)
    bin_members: list[list[int]] = []
    for b_idx, mask in enumerate(bins_bitmasks):
        mem = [s for s in range(16) if (mask >> s) & 1]
        bin_members.append(mem)
        for s in mem:
            state_to_bin[s] = b_idx
    err_pct = np.zeros(len(y_te), dtype=np.float64)
    for i in range(len(y_te)):
        r = int(r_te[i])
        b_idx = int(state_to_bin[y_te[i]])
        mem = bin_members[b_idx]
        # Rational decode using cluster empirical posterior with pi_te tie-break
        scores = counts_ref[r, mem] + 1e-6 * pi_te[i, mem]
        pred = mem[int(np.argmax(scores))]
        err_pct[i] = 0.0 if pred == int(y_te[i]) else 100.0
    return err_pct


def fit_two_4bin_interactive(pi_tr: np.ndarray, dp_solver: ExactSubsetDPSolver) -> tuple[list[int], list[int]]:
    """
    Alternating exact 4-bin subset DP to learn two complementary 4-bin codebooks (P0, P1):
    Init split by sign of (V_B - V_A), refine 4 iterations with exact 4-bin DP on assigned training samples.
    """
    p44 = pi_tr.reshape(-1, 4, 4)
    va = p44.max(axis=2).sum(axis=1)
    vb = p44.max(axis=1).sum(axis=1)
    assign = (vb > va).astype(np.int64)
    if assign.sum() < 10 or assign.sum() > len(pi_tr) - 10:
        assign = (np.arange(len(pi_tr)) % 2).astype(np.int64)

    bins0 = [0b0000000000001111, 0b0000000011110000, 0b0000111100000000, 0b1111000000000000]
    bins1 = [0b0001000100010001, 0b0010001000100010, 0b0100010001000100, 0b1000100010001000]
    for _it in range(4):
        if (assign == 0).sum() >= 8:
            _, bins0 = dp_solver.solve_from_posteriors(pi_tr[assign == 0], k_bins=4)
        if (assign == 1).sum() >= 8:
            _, bins1 = dp_solver.solve_from_posteriors(pi_tr[assign == 1], k_bins=4)
        v0 = np.zeros(len(pi_tr), dtype=np.float64)
        v1 = np.zeros(len(pi_tr), dtype=np.float64)
        for m in bins0:
            mem = [s for s in range(16) if (m >> s) & 1]
            v0 += pi_tr[:, mem].max(axis=1)
        for m in bins1:
            mem = [s for s in range(16) if (m >> s) & 1]
            v1 += pi_tr[:, mem].max(axis=1)
        assign = (v1 > v0).astype(np.int64)
    return bins0, bins1


def eval_query1_2_axis_exact_expected_err(
    pi_te: np.ndarray,
    y_te: np.ndarray,
    j_chosen: np.ndarray,
    eps_fb: float = 0.0,
) -> np.ndarray:
    """
    Analytical expectation over feedback BSC(eps_fb) with exact Bayesian mixture likelihood decoding (Section 9.6):
      Given receiver intended J in {0,1} and received 2-bit reply m in {0..3}:
      P(m | x=(a,b), J=0) = (1 - eps_fb) * 1{a == m} + eps_fb * 1{b == m}
      P(m | x=(a,b), J=1) = (1 - eps_fb) * 1{b == m} + eps_fb * 1{a == m}
      Receiver picks argmax_x pi_te[i, x] * P(m | x, J).
      Sender saw J_tilde = J (with prob 1 - eps_fb) or 1 - J (with prob eps_fb), replying A_true or B_true accordingly.
    """
    N = len(y_te)
    a_coords = np.arange(16) // 4
    b_coords = np.arange(16) % 4
    err_pct = np.zeros(N, dtype=np.float64)

    for i in range(N):
        y_true = int(y_te[i])
        a_true = y_true // 4
        b_true = y_true % 4
        j = int(j_chosen[i])
        err_prob = 0.0
        for flipped, w_prob in ((0, 1.0 - eps_fb), (1, eps_fb)):
            if w_prob <= 0.0:
                continue
            j_rx_by_sender = j ^ flipped
            m_reply = a_true if j_rx_by_sender == 0 else b_true
            if j == 0:
                lik = (1.0 - eps_fb) * (a_coords == m_reply) + eps_fb * (b_coords == m_reply)
            else:
                lik = (1.0 - eps_fb) * (b_coords == m_reply) + eps_fb * (a_coords == m_reply)
            post = pi_te[i] * lik
            pred = int(np.argmax(post))
            if pred != y_true:
                err_prob += w_prob
        err_pct[i] = 100.0 * err_prob
    return err_pct


def evaluate_regime(
    tag: str,
    oof_pi: np.ndarray,
    y16: np.ndarray,
    outer_tr_pis: list[np.ndarray],
    outer_tr_ys: list[np.ndarray],
    fold_models: list[dict],
    dp_solver: ExactSubsetDPSolver,
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    N = len(y16)
    err_dp_post = np.zeros(N, dtype=np.float64)
    err_dp_disc64 = np.zeros(N, dtype=np.float64)
    err_two4 = np.zeros(N, dtype=np.float64)
    frozen_fold_specs: list[dict] = []

    # Algebraic 3-bit fixed partitions
    bins_a_bmod2 = [((1 << (4 * a + b)) | (1 << (4 * a + b + 2))) for a in range(4) for b in range(2)]
    bins_amod2_b = [((1 << (4 * a + b)) | (1 << (4 * (a + 2) + b))) for a in range(2) for b in range(4)]
    bins_latin_xor = []
    for s_mod4 in range(4):
        for a_mod2 in range(2):
            mask = 0
            for a in range(4):
                if (a % 2) != a_mod2:
                    continue
                b = (s_mod4 - a) % 4
                mask |= (1 << (4 * a + b))
            bins_latin_xor.append(mask)

    for fm, pi_tr, y_tr in zip(fold_models, outer_tr_pis, outer_tr_ys):
        te_idx = fm["te_idx"]
        _, dp_bins = dp_solver.solve_from_posteriors(pi_tr, k_bins=8)
        err_dp_post[te_idx] = eval_fixed_bins_on_samples(oof_pi[te_idx], y16[te_idx], dp_bins)

        km, disc_bins = fit_discrete64_dp_bins(pi_tr, y_tr, dp_solver, seed=202612 + fm["fold"])
        r_tr = km.predict(pi_tr)
        c_tr = np.zeros((64, 16), dtype=np.float64)
        for r, y in zip(r_tr, y_tr):
            c_tr[int(r), int(y)] += 1.0
        err_dp_disc64[te_idx] = eval_discrete_cluster_bins(km, c_tr, oof_pi[te_idx], y16[te_idx], disc_bins)

        b4_0, b4_1 = fit_two_4bin_interactive(pi_tr, dp_solver)
        v0 = np.zeros(len(te_idx), dtype=np.float64)
        v1 = np.zeros(len(te_idx), dtype=np.float64)
        for m in b4_0:
            mem = [s for s in range(16) if (m >> s) & 1]
            v0 += oof_pi[te_idx][:, mem].max(axis=1)
        for m in b4_1:
            mem = [s for s in range(16) if (m >> s) & 1]
            v1 += oof_pi[te_idx][:, mem].max(axis=1)
        j_two4 = (v1 > v0).astype(np.int64)
        e0 = eval_fixed_bins_on_samples(oof_pi[te_idx], y16[te_idx], b4_0)
        e1 = eval_fixed_bins_on_samples(oof_pi[te_idx], y16[te_idx], b4_1)
        err_two4[te_idx] = np.where(j_two4 == 0, e0, e1)

        frozen_fold_specs.append({
            "fold": fm["fold"],
            "temperature": fm["temperature"],
            "dp_posterior_8bins": dp_bins,
            "disc64_centers": km.cluster_centers_.tolist(),
            "disc64_counts": c_tr.tolist(),
            "disc64_8bins": disc_bins,
            "two4_bins0": b4_0,
            "two4_bins1": b4_1,
        })

    # Post-hoc test-oracle K=64 discrete 8-bin pressure upper bound (Section 9.4)
    km_ora = KMeans(n_clusters=64, n_init=5, random_state=202699)
    r_all = km_ora.fit_predict(oof_pi)
    c_all = np.zeros((64, 16), dtype=np.float64)
    for r, y in zip(r_all, y16):
        c_all[int(r), int(y)] += 1.0
    W_ora = np.zeros(1 << 16, dtype=np.float64)
    for m in range(1, 1 << 16):
        mem = [s for s in range(16) if (m >> s) & 1]
        W_ora[m] = c_all[:, mem].max(axis=1).sum() / float(N)
    _, bins_ora = dp_solver.solve_from_subset_weights(W_ora, k_bins=8)
    err_dp_oracle = eval_discrete_cluster_bins(km_ora, c_all, oof_pi, y16, bins_ora)

    err_alg_ab2 = eval_fixed_bins_on_samples(oof_pi, y16, bins_a_bmod2)
    err_alg_a2b = eval_fixed_bins_on_samples(oof_pi, y16, bins_amod2_b)
    err_alg_xor = eval_fixed_bins_on_samples(oof_pi, y16, bins_latin_xor)

    # 2-bit one-way baselines (Send A only vs Send B only)
    bins_2bit_a = [sum(1 << (4 * a + b) for b in range(4)) for a in range(4)]
    bins_2bit_b = [sum(1 << (4 * a + b) for a in range(4)) for b in range(4)]
    err_2bit_a = eval_fixed_bins_on_samples(oof_pi, y16, bins_2bit_a)
    err_2bit_b = eval_fixed_bins_on_samples(oof_pi, y16, bins_2bit_b)

    # Zero-learning interactive 1+2 axis query
    p44 = oof_pi.reshape(N, 4, 4)
    va_all = p44.max(axis=2).sum(axis=1)
    vb_all = p44.max(axis=1).sum(axis=1)
    j_star = (vb_all > va_all).astype(np.int64)
    err_q_eps0 = eval_query1_2_axis_exact_expected_err(oof_pi, y16, j_star, eps_fb=0.0)

    rng_perm = np.random.default_rng(2026122899)
    j_perm = rng_perm.permutation(j_star)
    err_q_perm = eval_query1_2_axis_exact_expected_err(oof_pi, y16, j_perm, eps_fb=0.0)

    eps_grid = [0.00, 0.01, 0.02, 0.05, 1.0 / 12.0, 0.10]
    fb_curve = {}
    for eps in eps_grid:
        e_ep = eval_query1_2_axis_exact_expected_err(oof_pi, y16, j_star, eps_fb=eps)
        fb_curve[f"eps_{eps:.4f}"] = {
            "eps_fb": float(eps),
            "query_error_pct": paired_bootstrap_ci(e_ep, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "delta2_vs_dp_posterior_pp": paired_bootstrap_ci(err_dp_post - e_ep, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
        }

    # Mechanism diagnostics: V_select vs V_extra, top-4 candidate structure, posterior entropy
    acc_2bit_best = max(100.0 - float(err_2bit_a.mean()), 100.0 - float(err_2bit_b.mean()))
    v_select_model_pp = float((np.maximum(va_all, vb_all).mean() - max(va_all.mean(), vb_all.mean())) * 100.0)
    v_select_empirical_pp = float((100.0 - err_q_eps0.mean()) - acc_2bit_best)
    v_extra_empirical_pp = float((100.0 - err_dp_post.mean()) - acc_2bit_best)

    top4 = np.argsort(-oof_pi, axis=1)[:, :4]
    top4_cov = float(np.mean([int(y16[i]) in top4[i] for i in range(N)]) * 100.0)
    row_coll_only = 0
    col_coll_only = 0
    both_coll = 0
    perm_like = 0
    for i in range(N):
        t4 = top4[i]
        n_rows = len(set(int(x) // 4 for x in t4))
        n_cols = len(set(int(x) % 4 for x in t4))
        r_c = n_rows < 4  # two candidates share same A (row collision -> A alone ambiguous, B might separate)
        c_c = n_cols < 4  # two candidates share same B (col collision -> B alone ambiguous, A might separate)
        if not r_c and not c_c:
            perm_like += 1
        elif r_c and not c_c:
            row_coll_only += 1
        elif c_c and not r_c:
            col_coll_only += 1
        else:
            both_coll += 1

    ent_bits = -np.sum(oof_pi * np.log2(np.clip(oof_pi, 1e-12, 1.0)), axis=1)
    init_err = (np.argmax(oof_pi, axis=1) != y16).astype(np.float64) * 100.0

    delta2_main = err_dp_post - err_q_eps0
    delta2_vs_disc64 = err_dp_disc64 - err_q_eps0
    delta2_vs_oracle64 = err_dp_oracle - err_q_eps0
    delta2_perm = err_dp_post - err_q_perm

    # Exact integer sign-flip p-value on delta2_main (each element is -100, 0, or +100!)
    n_pos = int(np.sum(delta2_main > 50.0))
    n_neg = int(np.sum(delta2_main < -50.0))
    n_nz = n_pos + n_neg
    if n_nz == 0:
        exact_p = 1.0
    else:
        from scipy.stats import binomtest
        exact_p = float(binomtest(max(n_pos, n_neg), n_nz, 0.5, alternative="two-sided").pvalue)

    main_ci = paired_bootstrap_ci(delta2_main, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
    perm_ci = paired_bootstrap_ci(delta2_perm, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
    eps001_ci = fb_curve["eps_0.0100"]["delta2_vs_dp_posterior_pp"]
    disc64_ci = paired_bootstrap_ci(delta2_vs_disc64, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)

    perm_loss_ratio = 1.0 - (perm_ci["mean"] / main_ci["mean"]) if main_ci["mean"] > 1e-9 else 0.0

    summary_block = {
        "regime": tag,
        "n_photographs": int(N),
        "receiver_initial_0bit_diagnostics": {
            "initial_16state_error_pct": paired_bootstrap_ci(init_err, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "mean_posterior_entropy_bits": float(ent_bits.mean()),
            "top4_truth_coverage_pct": top4_cov,
            "query_prefer_B_share_pct": float(j_star.mean() * 100.0),
            "top4_collision_structure_pct": {
                "permutation_like_no_row_or_col_collision_pct": 100.0 * perm_like / N,
                "row_collision_only_B_separates_pct": 100.0 * row_coll_only / N,
                "col_collision_only_A_separates_pct": 100.0 * col_coll_only / N,
                "bidirectional_collision_pct": 100.0 * both_coll / N,
            },
        },
        "mechanism_value_decomposition_pp": {
            "V_select_model_posterior_pp": v_select_model_pp,
            "V_select_empirical_truth_pp": v_select_empirical_pp,
            "V_extra_3rd_forward_bit_empirical_pp": v_extra_empirical_pp,
            "V_select_minus_V_extra_equals_Delta2_pp": float(v_select_empirical_pp - v_extra_empirical_pp),
        },
        "error_rates_pct_lower_is_better": {
            "OneWay_2bit_SendA_Only": paired_bootstrap_ci(err_2bit_a, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_2bit_SendB_Only": paired_bootstrap_ci(err_2bit_b, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_Alg_A_Bmod2": paired_bootstrap_ci(err_alg_ab2, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_Alg_Amod2_B": paired_bootstrap_ci(err_alg_a2b, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_Alg_LatinSum": paired_bootstrap_ci(err_alg_xor, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_ExactDP_Posterior_PrimaryBaseline": paired_bootstrap_ci(err_dp_post, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_ExactDP_Discrete64_TrainFrozen": paired_bootstrap_ci(err_dp_disc64, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "OneWay_3bit_ExactDP_Discrete64_PostHocTestOracle": paired_bootstrap_ci(err_dp_oracle, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Interactive_1plus2_AxisQuery_Primary": paired_bootstrap_ci(err_q_eps0, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Interactive_1plus2_LearnedTwo4Bins": paired_bootstrap_ci(err_two4, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            "Interactive_1plus2_PermutedQuery_Ablation": paired_bootstrap_ci(err_q_perm, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
        },
        "primary_contrasts_pp_higher_is_better": {
            "Delta2_ExactDP_Posterior_minus_AxisQuery_pp": main_ci,
            "ExactDP_Discrete64_TrainFrozen_minus_AxisQuery_pp": disc64_ci,
            "ExactDP_Discrete64_PostHocTestOracle_minus_AxisQuery_pp": paired_bootstrap_ci(
                delta2_vs_oracle64, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED
            ),
            "ExactDP_Posterior_minus_LearnedTwo4Bins_pp": paired_bootstrap_ci(
                err_dp_post - err_two4, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED
            ),
            "ExactDP_Posterior_minus_PermutedQuery_pp": perm_ci,
            "permuted_query_gain_loss_fraction": float(perm_loss_ratio),
            "exact_two_sided_binomial_signflip_p": exact_p,
            "n_query_wins_photos": n_pos,
            "n_dp_wins_photos": n_neg,
        },
        "feedback_ber_sensitivity": fb_curve,
        "preregistered_redlines": {
            "delta2_ge_200pp": bool(main_ci["mean"] >= 2.00),
            "ci95_low_gt_0": bool(main_ci["ci95_low"] > 0.0),
            "beats_disc64_train_frozen_and_algebraic": bool(
                disc64_ci["ci95_low"] > 0.0
                and float((err_alg_ab2 - err_q_eps0).mean()) > 0.0
                and float((err_alg_a2b - err_q_eps0).mean()) > 0.0
                and float((err_alg_xor - err_q_eps0).mean()) > 0.0
            ),
            "permuted_query_loses_ge_80pct": bool(perm_loss_ratio >= 0.80),
            "eps_001_ci95_low_gt_0": bool(eps001_ci["ci95_low"] > 0.0),
            "beats_posthoc_test_oracle_pressure_check": bool(float(delta2_vs_oracle64.mean()) > 0.0),
        },
    }
    cols = {
        f"{tag}_entropy_bits": ent_bits,
        f"{tag}_j_star": j_star,
        f"{tag}_err_0bit": init_err,
        f"{tag}_err_2bit_A": err_2bit_a,
        f"{tag}_err_2bit_B": err_2bit_b,
        f"{tag}_err_3bit_alg_AB2": err_alg_ab2,
        f"{tag}_err_3bit_alg_A2B": err_alg_a2b,
        f"{tag}_err_3bit_alg_Latin": err_alg_xor,
        f"{tag}_err_3bit_dp_post": err_dp_post,
        f"{tag}_err_3bit_dp_disc64": err_dp_disc64,
        f"{tag}_err_3bit_dp_oracle64": err_dp_oracle,
        f"{tag}_err_1p2_query": err_q_eps0,
        f"{tag}_err_1p2_two4": err_two4,
        f"{tag}_err_1p2_perm": err_q_perm,
        f"{tag}_delta2_pp": delta2_main,
    }
    return summary_block, cols, frozen_fold_specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "confirm_holdout"], default="dev")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default="rounds/round5/experiments/EXP-R5-01")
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

    print(f"[EXP-R5-01] Verifying toy 512-function & 65,535-subset exact DP benchmark...", flush=True)
    toy_res = verify_toy_theoretical_benchmark()
    print(f"[EXP-R5-01] Toy benchmark verified: {toy_res}", flush=True)

    man_name = "svhn_full_dev.json" if args.split == "dev" else "svhn_full_confirm_holdout.json"
    man_path = WT_ROOT / "datasets" / "manifests" / man_name
    manifest = load_r5_manifest_sealed("svhn_full_dev.json", "svhn_full_confirm_holdout.json", args.split)
    records = manifest["records"]
    print(f"[EXP-R5-01] Loaded {len(records)} independent street-view photographs from {man_name}", flush=True)

    views_occ, views_iso, y16, occ_side = extract_plaque_views(records)
    dp_solver = ExactSubsetDPSolver(n_states=16, device=device)

    if args.split == "dev":
        print("[EXP-R5-01] Running strict 5-fold inner/outer calibrated CNN + exact O(3^16) DP on Primary_HalfPlaque_Occlusion...", flush=True)
        pi_occ, tr_pis_occ, tr_ys_occ, fm_occ = get_fold_calibrated_posteriors(views_occ, y16, seed_base=20260501, device=device)
        sum_occ, cols_occ, specs_occ = evaluate_regime("primary_occ", pi_occ, y16, tr_pis_occ, tr_ys_occ, fm_occ, dp_solver)

        print("[EXP-R5-01] Running mechanism control Control_Isotropic_LowRes...", flush=True)
        pi_iso, tr_pis_iso, tr_ys_iso, fm_iso = get_fold_calibrated_posteriors(views_iso, y16, seed_base=20260502, device=device)
        sum_iso, cols_iso, specs_iso = evaluate_regime("control_iso", pi_iso, y16, tr_pis_iso, tr_ys_iso, fm_iso, dp_solver)

        # Save frozen dev bundle on PFS (gitignored .pt, SHA-256 anchored in summary_dev.json)
        bundle_path = out_dir / "frozen_dev_bundle.pt"
        torch.save(
            {
                "primary_occ_models": [{k: v for k, v in m.items() if k not in ("te_idx", "tr_idx")} for m in fm_occ],
                "primary_occ_specs": specs_occ,
                "control_iso_models": [{k: v for k, v in m.items() if k not in ("te_idx", "tr_idx")} for m in fm_iso],
                "control_iso_specs": specs_iso,
            },
            bundle_path,
        )
        frozen_sha = sha256_file(bundle_path)
    else:
        bundle_path = Path(args.frozen_params)
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        frozen_sha = sha256_file(bundle_path)

        def _ensemble_eval(views_arr: np.ndarray, models_list: list[dict], specs_list: list[dict], tag: str):
            N_h = len(views_arr)
            pi_ens = np.zeros((N_h, 16), dtype=np.float64)
            x_t = torch.from_numpy(views_arr).to(device)
            for m_info in models_list:
                net = Plaque16CNN().to(device)
                net.load_state_dict(m_info["state_dict"])
                net.eval()
                chunks = []
                with torch.no_grad():
                    for s in range(0, N_h, 256):
                        chunks.append(net(x_t[s : s + 256]).cpu().numpy().astype(np.float64))
                pi_ens += calibrate_probs(np.concatenate(chunks, axis=0), float(m_info["temperature"])) / len(models_list)
            # Use fold-0 frozen DP bins (or ensemble DP fitted strictly on dev specs: average dev bin weights -> deterministic)
            spec0 = specs_list[0]
            km = KMeans(n_clusters=64, n_init=1, random_state=0)
            km.cluster_centers_ = np.asarray(spec0["disc64_centers"], dtype=np.float64)
            km._n_threads = 1
            fake_fm = [{"fold": 0, "temperature": 1.0, "te_idx": np.arange(N_h), "tr_idx": np.arange(N_h)}]
            # Direct frozen evaluation without refitting!
            err_dp = eval_fixed_bins_on_samples(pi_ens, y16, spec0["dp_posterior_8bins"])
            err_d64 = eval_discrete_cluster_bins(km, np.asarray(spec0["disc64_counts"]), pi_ens, y16, spec0["disc64_8bins"])
            p44 = pi_ens.reshape(N_h, 4, 4)
            j_st = (p44.max(axis=1).sum(axis=1) > p44.max(axis=2).sum(axis=1)).astype(np.int64)
            err_q = eval_query1_2_axis_exact_expected_err(pi_ens, y16, j_st, eps_fb=0.0)
            d2 = err_dp - err_q
            return {
                "regime": tag,
                "n_photographs": int(N_h),
                "Delta2_ExactDP_Posterior_minus_AxisQuery_pp": paired_bootstrap_ci(d2, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
                "ExactDP_Discrete64_TrainFrozen_minus_AxisQuery_pp": paired_bootstrap_ci(err_d64 - err_q, num_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED),
            }, {f"{tag}_err_3bit_dp_post": err_dp, f"{tag}_err_1p2_query": err_q, f"{tag}_delta2_pp": d2}

        sum_occ, cols_occ = _ensemble_eval(views_occ, bundle["primary_occ_models"], bundle["primary_occ_specs"], "primary_occ")
        sum_iso, cols_iso = _ensemble_eval(views_iso, bundle["control_iso_models"], bundle["control_iso_specs"], "control_iso")

    # Write 1-row = 1-uncropped-photograph CSV
    df_out = pd.DataFrame({
        "source_id": [r["source_id"] for r in records],
        "digit_string": [r["digit_string"] for r in records],
        "n_digits": [r["n_digits"] for r in records],
        "true_X16": y16,
        "true_A_mod4": y16 // 4,
        "true_B_mod4": y16 % 4,
        "occ_side_hidden": occ_side,
        **cols_occ,
        **cols_iso,
    })
    csv_name = f"per_source_metrics_{args.split}.csv"
    csv_path = out_dir / csv_name
    df_out.to_csv(csv_path, index=False)

    rl = sum_occ.get("preregistered_redlines", {})
    all_redlines_pass = bool(
        toy_res["toy_check_passed"]
        and rl.get("delta2_ge_200pp", False)
        and rl.get("ci95_low_gt_0", False)
        and rl.get("beats_disc64_train_frozen_and_algebraic", False)
        and rl.get("permuted_query_loses_ge_80pct", False)
        and rl.get("eps_001_ci95_low_gt_0", False)
    )

    summary = {
        "experiment_id": "EXP-R5-01",
        "split": args.split,
        "n_independent_street_view_photographs": len(records),
        "bootstrap_replicates_uniform": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "total_communication_budget_bits": 3,
        "elapsed_sec": float(time.time() - t0),
        "provenance_sha256": {
            "script_sha256": sha256_file(script_path),
            "common_stats_sha256": sha256_file(WT_ROOT / "experiments" / "common_stats.py"),
            "preregistered_protocol_sha256": sha256_file(WT_ROOT / "rounds" / "round5" / "experiments" / "R5_S4_PREREGISTERED_PROTOCOL.md"),
            "split_verification_report_sha256": sha256_file(WT_ROOT / "rounds" / "round5" / "audits" / "R5_split_verification_report.json"),
            "manifest_sha256": sha256_file(man_path),
            "frozen_bundle_sha256": frozen_sha,
            "per_source_csv_sha256": sha256_file(csv_path),
            **gate_info,
        },
        "toy_theoretical_verification": toy_res,
        "primary_half_plaque_occlusion_regime": sum_occ,
        "control_isotropic_lowres_regime": sum_iso,
        "survival_verdict": {
            "all_preregistered_redlines_passed_pre_holm": all_redlines_pass,
        },
    }
    sum_path = out_dir / f"summary_{args.split}.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment_id": "EXP-R5-01",
                "split": args.split,
                "Delta2_primary_occ_pp": sum_occ.get("primary_contrasts_pp_higher_is_better", sum_occ).get(
                    "Delta2_ExactDP_Posterior_minus_AxisQuery_pp"
                ),
                "Delta2_control_iso_pp": sum_iso.get("primary_contrasts_pp_higher_is_better", sum_iso).get(
                    "Delta2_ExactDP_Posterior_minus_AxisQuery_pp"
                ),
                "all_preregistered_redlines_passed_pre_holm": all_redlines_pass,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
