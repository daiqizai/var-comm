#!/usr/bin/env python3
r"""Process-Isolated Independent Whole-Plate Blind Pixel Evaluator (`isolated_eval_blind_reader.py`).

Enforces Stage-3 Adversarial Audit Section 4 (`P0` Physical & Process Isolation):
  1. `--mode train_freeze`:
     - Trains a heterogeneous Depthwise-Separable + Spatial-Pyramid 2D CNN (`IsolatedSepPyramidWholePlateReader`)
       strictly on clean `dev_train_wp32x64.npz` (`2,399` `L in {2,3,4}` plates) with fixed seed `2026123077`
       and fixed `36` epochs (`0` early-stopping / checkpoint cherry-picking, `0` interaction with any codec!).
     - Freezes weights to `$LOCAL/raw_outputs/R022_exp1/isolated_eval_blind_reader.pt`, records the exact
       weight file `SHA-256`, and exports clean-image accuracy & 10-bin ECE calibration on `dev_cal` and `dev_eval`
       to `rounds/R022/results/isolated_eval_blind_reader_cert.json` BEFORE `run_exp1.py` executes.
  2. `--mode score_npz --recon_npz <path> --out_json <path>`:
     - Runs in a SEPARATE OS PROCESS after `run_exp1.py` finishes writing immutable reconstructed `32x64` plates.
     - Cryptographically verifies `SHA-256(isolated_eval_blind_reader.pt)` against `isolated_eval_blind_reader_cert.json`
       before scoring a single reconstructed pixel!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import log_softmax, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(32)

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_SLOT_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"
CKPT_OUT_DIR = LOCAL_DIR / "raw_outputs" / "R022_exp1"
CKPT_PATH = CKPT_OUT_DIR / "isolated_eval_blind_reader.pt"
CERT_PATH = ROUND_DIR / "results" / "isolated_eval_blind_reader_cert.json"

SEED_ISOLATED_BLIND = 2026123077
FIXED_EPOCHS = 36
TAU_HALLUC_SLOT = 0.85


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_holdout_sealed() -> str:
    hp = STAGED_SLOT_DIR / "holdout_locked.npz"
    mode = stat.S_IMODE(hp.stat().st_mode)
    if mode != 0o400:
        raise PermissionError(f"holdout_locked.npz must be 0o400, got {oct(mode)}")
    return oct(mode)


class DepthwiseSepBlock(nn.Module):
    """Heterogeneous depthwise-separable inverted-bottleneck block (architecturally disjoint from R001/AuxTeacher)."""

    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=c, bias=False)
        self.gn = nn.GroupNorm(8, c)
        self.pw1 = nn.Conv2d(c, c * 2, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(c * 2, c, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.gn(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


class IsolatedSepPyramidWholePlateReader(nn.Module):
    """Standalone `32x64` whole-plate sequence reader using GroupNorm + 5x5 Depthwise-Separable blocks +
    Horizontal 8-Column Spatial Pyramid Pooling (`0` shared modules or seeds with `WholePlateSeqReader` or `AuxTeacher`).
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            DepthwiseSepBlock(48, dilation=1),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),  # 16 x 32
            nn.GroupNorm(8, 96),
            nn.GELU(),
            DepthwiseSepBlock(96, dilation=1),
            nn.Conv2d(96, 160, kernel_size=3, stride=2, padding=1, bias=False),  # 8 x 16
            nn.GroupNorm(8, 160),
            nn.GELU(),
            DepthwiseSepBlock(160, dilation=1),
            DepthwiseSepBlock(160, dilation=2),
        )
        # Dual-scale horizontal pooling: 1x8 column strip + 2x4 spatial pyramid -> (160*8 + 160*8 = 2560)
        self.proj = nn.Sequential(
            nn.Linear(160 * 8 + 160 * 8, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.len_head = nn.Linear(256, 3)
        self.pos_heads = nn.ModuleList([nn.Linear(256, 11) for _ in range(4)])

    def forward(self, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (x01 - 0.5) * 2.0
        f = self.stem(z)  # (B, 160, 8, 16)
        p_col = F.adaptive_avg_pool2d(f, (1, 8)).flatten(1)
        p_pyr = F.adaptive_max_pool2d(f, (2, 4)).flatten(1)
        h = self.proj(torch.cat([p_col, p_pyr], dim=1))
        return self.len_head(h), torch.stack([ph(h) for ph in self.pos_heads], dim=1)


def compute_ece10_flat(probs: np.ndarray, targets: np.ndarray) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(targets)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf >= b0) & (conf <= b1 if b1 == 1.0 else conf < b1)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return 100.0 * ece


@torch.inference_mode()
def evaluate_clean_pool(model: nn.Module, npz_path: Path) -> Dict[str, float]:
    with np.load(npz_path, allow_pickle=False) as z:
        rgb = z["wholeplate_rgb32x64"]
        lens = z["plate_lens"]
        pad = z["plate_digits_padded"][:, :4]
    m_ok = (lens >= 2) & (lens <= 4)
    rgb, lens, pad = rgb[m_ok], lens[m_ok], pad[m_ok]
    xt = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0

    ll_l, pl_l = [], []
    for xb in xt.split(512):
        ll, pl = model(xb)
        ll_l.append(ll.numpy().astype(np.float64))
        pl_l.append(pl.numpy().astype(np.float64))
    ll_np = np.concatenate(ll_l, axis=0)
    pl_np = np.concatenate(pl_l, axis=0)

    pred_L = ll_np.argmax(axis=1) + 2
    p_pos10 = softmax(pl_np[:, :, :10], axis=2)  # conditioned on active digit 0..9

    em_hits = 0
    len_hits = int(np.sum(pred_L == lens))
    slot_hits = 0
    slot_tot = int(lens.sum())
    active_probs = []
    active_targets = []
    for m in range(len(lens)):
        Lt = int(lens[m])
        Lp = int(pred_L[m])
        all_ok = (Lp == Lt)
        for k in range(Lt):
            dt = int(pad[m, k])
            dp = int(p_pos10[m, k].argmax()) if k < Lp else -1
            if dp == dt:
                slot_hits += 1
            else:
                all_ok = False
            active_probs.append(p_pos10[m, k])
            active_targets.append(dt)
        if all_ok:
            em_hits += 1

    ap = np.stack(active_probs, axis=0)
    at = np.array(active_targets, dtype=np.int32)
    ece = compute_ece10_flat(ap, at)
    conf = ap.max(axis=1)
    pred = ap.argmax(axis=1)
    halluc85 = 100.0 * float(np.mean((pred != at) & (conf >= TAU_HALLUC_SLOT)))
    conf_ok85 = 100.0 * float(np.mean((pred == at) & (conf >= TAU_HALLUC_SLOT)))
    return {
        "n_plates": int(len(lens)),
        "n_active_slots": slot_tot,
        "exact_match_pct": 100.0 * em_hits / len(lens),
        "length_acc_pct": 100.0 * len_hits / len(lens),
        "slot_top1_pct": 100.0 * slot_hits / slot_tot,
        "active_slot_ece10_pct": ece,
        "clean_slot_halluc_tau85_pct": halluc85,
        "clean_slot_conf_ok_tau85_pct": conf_ok85,
    }


def train_and_freeze() -> None:
    t0 = time.time()
    hold_mode = verify_holdout_sealed()
    CKPT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CERT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with np.load(WP_DIR / "dev_train_wp32x64.npz", allow_pickle=False) as z:
        rgb = z["wholeplate_rgb32x64"]
        lens = z["plate_lens"]
        pad = z["plate_digits_padded"][:, :4]
    m_l24 = (lens >= 2) & (lens <= 4)
    x_tr = torch.from_numpy(rgb[m_l24]).permute(0, 3, 1, 2).float() / 255.0
    L_tr = torch.from_numpy(lens[m_l24] - 2).long()
    Y_tr = torch.from_numpy(pad[m_l24]).long()

    torch.manual_seed(SEED_ISOLATED_BLIND)
    gen = torch.Generator().manual_seed(SEED_ISOLATED_BLIND)
    model = IsolatedSepPyramidWholePlateReader()
    ema = copy.deepcopy(model)
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.2e-3, epochs=FIXED_EPOCHS, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.15
    )

    for _ in range(FIXED_EPOCHS):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            xb = x_tr[idx]
            # Photometric + mild 1-px vertical/horizontal jitter (preserve horizontal digit order!)
            c_scale = 0.85 + 0.30 * torch.rand((len(xb), 1, 1, 1), generator=gen)
            c_bias = -0.06 + 0.12 * torch.rand((len(xb), 1, 1, 1), generator=gen)
            xb = (xb * c_scale + c_bias + 0.025 * torch.randn(xb.shape, generator=gen)).clamp(0.0, 1.0)
            dy = int(torch.randint(-1, 2, (1,), generator=gen).item())
            dx = int(torch.randint(-1, 2, (1,), generator=gen).item())
            if dy != 0 or dx != 0:
                xb = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))

            opt.zero_grad(set_to_none=True)
            ll, pl = model(xb)
            loss = 1.2 * F.cross_entropy(ll, L_tr[idx], label_smoothing=0.03) + sum(
                F.cross_entropy(pl[:, i], Y_tr[idx, i], label_smoothing=0.03) for i in range(4)
            )
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.08)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

    ema.eval().requires_grad_(False)
    torch.save({"seed": SEED_ISOLATED_BLIND, "epochs": FIXED_EPOCHS, "state_dict": ema.state_dict()}, CKPT_PATH)
    ckpt_sha = sha256_file(CKPT_PATH)

    cal_metrics = evaluate_clean_pool(ema, WP_DIR / "dev_cal_wp32x64.npz")
    eval_metrics = evaluate_clean_pool(ema, WP_DIR / "dev_eval_wp32x64.npz")
    hold_mode_after = verify_holdout_sealed()

    cert = {
        "round": "R022",
        "component": "EvalIndependentWholePlateReader",
        "architecture": "IsolatedSepPyramidWholePlateReader (5x5 Depthwise-Separable + GroupNorm + 1x8/2x4 Spatial Pyramid)",
        "training_pool": "DS-057 dev_train_wp32x64 (2,399 L in {2,3,4} clean plates; same dev_train pool, 100% objective/process decoupled)",
        "seed": SEED_ISOLATED_BLIND,
        "fixed_epochs_no_early_stopping": FIXED_EPOCHS,
        "frozen_ckpt_sha256": ckpt_sha,
        "tau_slot_hallucination": TAU_HALLUC_SLOT,
        "holdout_mode_before_and_after": [hold_mode, hold_mode_after],
        "clean_dev_cal_performance": cal_metrics,
        "clean_dev_eval_performance": eval_metrics,
        "elapsed_seconds": time.time() - t0,
    }
    CERT_PATH.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[ISOLATED BLIND READER FROZEN] sha256={ckpt_sha[:16]}... | "
        f"Clean dev_eval EM={eval_metrics['exact_match_pct']:.2f}% Len={eval_metrics['length_acc_pct']:.2f}% "
        f"Slot={eval_metrics['slot_top1_pct']:.2f}% ECE={eval_metrics['active_slot_ece10_pct']:.2f}%",
        flush=True,
    )


@torch.inference_mode()
def score_reconstructed_npz(recon_npz: Path, out_json: Path) -> None:
    verify_holdout_sealed()
    recon_mode = stat.S_IMODE(recon_npz.stat().st_mode)
    if recon_mode != 0o400:
        raise PermissionError(f"reconstructed_rgb_dev_eval.npz must be read-only 0o400 before blind scoring, got {oct(recon_mode)}")
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    actual_sha = sha256_file(CKPT_PATH)
    if actual_sha != cert["frozen_ckpt_sha256"]:
        raise RuntimeError(f"Isolated blind reader SHA-256 mismatch: {actual_sha} != {cert['frozen_ckpt_sha256']}")

    model = IsolatedSepPyramidWholePlateReader().eval().requires_grad_(False)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])

    with np.load(WP_DIR / "dev_eval_wp32x64.npz", allow_pickle=False) as z:
        true_lens = z["plate_lens"].astype(np.int32)
        true_pad = z["plate_digits_padded"][:, :4].astype(np.int32)

    results_out: Dict[str, object] = {
        "verified_ckpt_sha256": actual_sha,
        "tau_slot_hallucination": TAU_HALLUC_SLOT,
        "keys": {},
    }
    with np.load(recon_npz, allow_pickle=False) as rz:
        for key in sorted(rz.files):
            # Each entry is uint8 `(1000, 32, 64, 3)` or float16 `(1000, 3, 32, 64)` in [0, 1]
            arr = rz[key]
            if arr.dtype == np.uint8:
                xt = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            else:
                xt = torch.from_numpy(arr.astype(np.float32)).clamp(0.0, 1.0)

            ll_l, pl_l = [], []
            for xb in xt.split(512):
                ll, pl = model(xb)
                ll_l.append(ll.numpy().astype(np.float64))
                pl_l.append(pl.numpy().astype(np.float64))
            ll_np = np.concatenate(ll_l, axis=0)
            pl_np = np.concatenate(pl_l, axis=0)

            pred_L = ll_np.argmax(axis=1) + 2
            p_pos10 = softmax(pl_np[:, :, :10], axis=2)

            M = len(true_lens)
            plate_em = np.zeros(M, dtype=np.int32)
            plate_slot_ok = np.zeros(M, dtype=np.int32)
            plate_halluc85 = np.zeros(M, dtype=np.int32)
            plate_conf_ok85 = np.zeros(M, dtype=np.int32)
            plate_pred_strings: List[str] = []

            for m in range(M):
                Lt = int(true_lens[m])
                Lp = int(pred_L[m])
                s_pred_chars = [str(int(p_pos10[m, k].argmax())) for k in range(Lp)]
                plate_pred_strings.append("".join(s_pred_chars))
                all_ok = (Lp == Lt)
                for k in range(Lt):
                    dt = int(true_pad[m, k])
                    if k < Lp:
                        dp = int(p_pos10[m, k].argmax())
                        cf = float(p_pos10[m, k].max())
                    else:
                        dp = -1
                        cf = float(softmax(pl_np[m, k], axis=0)[10])  # confidence assigned to premature EOS!
                    if dp == dt:
                        plate_slot_ok[m] += 1
                        if cf >= TAU_HALLUC_SLOT:
                            plate_conf_ok85[m] += 1
                    else:
                        all_ok = False
                        if cf >= TAU_HALLUC_SLOT:
                            plate_halluc85[m] += 1
                plate_em[m] = int(all_ok)

            results_out["keys"][key] = {
                "plate_em": plate_em.tolist(),
                "plate_slot_ok": plate_slot_ok.tolist(),
                "plate_halluc85": plate_halluc85.tolist(),
                "plate_conf_ok85": plate_conf_ok85.tolist(),
                "plate_pred_strings": plate_pred_strings,
            }

    results_out["verified_recon_npz_mode_octal"] = oct(recon_mode)
    results_out["premature_eos_confidence_rule"] = (
        "For k < Lp (active predicted slot), confidence is max_{d in 0..9} P(Y_k=d | Y_k!=EOS, img); "
        "for k >= Lp (premature EOS truncation on a true active slot k < Lt), dp=-1 (wrong) and confidence is "
        "full-11-way P(Y_k=EOS | img). Note: clean_dev_eval_performance in cert evaluates active-digit softmax "
        "across all k < Lt directly without premature-EOS substitution."
    )
    out_json.write_text(json.dumps(results_out, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ISOLATED BLIND READER SCORED] {len(results_out['keys'])} reconstruction sets -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train_freeze", "score_npz"], required=True)
    ap.add_argument("--recon_npz", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "train_freeze":
        train_and_freeze()
    else:
        assert args.recon_npz is not None and args.out_json is not None
        score_reconstructed_npz(args.recon_npz, args.out_json)


if __name__ == "__main__":
    main()
