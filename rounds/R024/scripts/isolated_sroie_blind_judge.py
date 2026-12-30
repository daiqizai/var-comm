#!/usr/bin/env python3
r"""Process-Isolated Independent Receipt Amount Blind Pixel Judge (`isolated_sroie_blind_judge.py`).

Enforces Stage-3 Blind Adversarial Review (`--effort xhigh`, Section 3.1) for `R024-EXP2` (`DS-058` `ICDAR2019-SROIE`):
  1. `--mode train_freeze`:
     - Verifies `DS-058 holdout_locked.npz` is `0o400` sealed.
     - Loads ONLY `dev_train.npz` and `dev_cal.npz` (`0` bytes of `dev_eval.npz` touched during training or certification!).
     - Trains two standalone `IsolatedSepPyramidReceiptJudge` checkpoints (`GroupNorm` + `5x5 Depthwise-Separable` +
       `Horizontal 8-Column Spatial Pyramid Pooling`, fixed seed `2026123099`, fixed `38` epochs, `0` early stopping,
       `0` shared weights/seeds with `CommFrontend`, `AuxTeacherA`, or `ReceiptOCRScorerB`):
         * `scrubbed` judge (trained on `dev_train["scrubbed_rgb32x64"]`)
         * `native` judge (trained on `dev_train["native_rgb32x64"]`)
     - Freezes weights to `$LOCAL/raw_outputs/R024_exp2/isolated_sroie_judge_{scrubbed,native}.pt`, records cryptographic
       `SHA-256` digests and `dev_cal` clean accuracy/ECE in `rounds/R024/results/isolated_sroie_blind_judge_cert.json`.
  2. `--mode score_npz --recon_npz <path> --view {scrubbed,native} --out_json <path>`:
     - Runs in a separate OS subprocess AFTER `run_exp2.py` finishes Phase A lock and writes `0o400` sealed rendered pixels.
     - Verifies `0o400` on `recon_npz` and `DS-058 holdout_locked.npz`, verifies weight `SHA-256` against
       `isolated_sroie_blind_judge_cert.json`, and outputs exact predicted digit strings over `S_3 U S_4` (`9,900` strings).
"""

from __future__ import annotations

import argparse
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
from scipy.special import logsumexp, softmax
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
STAGED_DIR = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie" / "staged"
CKPT_DIR = LOCAL_DIR / "raw_outputs" / "R024_exp2"
CERT_PATH = ROUND_DIR / "results" / "isolated_sroie_blind_judge_cert.json"

SEED_JUDGE = 2026123099
FIXED_EPOCHS = 38


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_ds058_holdout_sealed() -> str:
    hp = STAGED_DIR / "holdout_locked.npz"
    mode = stat.S_IMODE(hp.stat().st_mode)
    if mode != 0o400:
        raise PermissionError(f"DS-058 holdout_locked.npz must be 0o400, got {oct(mode)}")
    return oct(mode)


def build_s34_vocab() -> Tuple[List[str], Dict[str, int]]:
    strs = [f"{v:03d}" for v in range(100, 1000)] + [f"{v:04d}" for v in range(1000, 10000)]
    return strs, {s: i for i, s in enumerate(strs)}


class DepthwiseSepBlock(nn.Module):
    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=c, bias=False)
        self.gn = nn.GroupNorm(8, c)
        self.pw1 = nn.Conv2d(c, c * 2, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(c * 2, c, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.gn(self.dw(x)))))


class IsolatedSepPyramidReceiptJudge(nn.Module):
    """Standalone `32x64` sequence judge for `L in {3, 4}` (`len_head` 2 classes, `pos_heads` 4 slots x 11 classes)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            DepthwiseSepBlock(48, dilation=1),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            DepthwiseSepBlock(96, dilation=1),
            nn.Conv2d(96, 160, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 160),
            nn.GELU(),
            DepthwiseSepBlock(160, dilation=1),
            DepthwiseSepBlock(160, dilation=2),
        )
        self.proj = nn.Sequential(
            nn.Linear(160 * 8 + 160 * 8, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.len_head = nn.Linear(256, 2)  # L=3 -> 0, L=4 -> 1
        self.pos_heads = nn.ModuleList([nn.Linear(256, 11) for _ in range(4)])

    def forward(self, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (x01 - 0.5) * 2.0
        f = self.stem(z)
        p_col = F.adaptive_avg_pool2d(f, (1, 8)).flatten(1)
        p_pyr = F.adaptive_max_pool2d(f, (2, 4)).flatten(1)
        h = self.proj(torch.cat([p_col, p_pyr], dim=1))
        return self.len_head(h), torch.stack([ph(h) for ph in self.pos_heads], dim=1)


def decode_valid_s34_strings(ll_len2: np.ndarray, pl_slots4: np.ndarray, s34_strs: List[str]) -> Tuple[List[str], np.ndarray]:
    """Exhaustive normalized scoring over all `9,900` valid `L in {3, 4}` strings without leading zero (`d_0 in 1..9`)."""
    log_p_len = ll_len2 - logsumexp(ll_len2, axis=1, keepdims=True)  # (N, 2)
    dig10 = pl_slots4[:, :, :10]
    log_p_dig = dig10 - logsumexp(dig10, axis=2, keepdims=True)  # (N, 4, 10)

    lens_arr = np.array([len(s) for s in s34_strs], dtype=np.int32)
    d0 = np.array([int(s[0]) for s in s34_strs], dtype=np.int32)
    d1 = np.array([int(s[1]) for s in s34_strs], dtype=np.int32)
    d2 = np.array([int(s[2]) for s in s34_strs], dtype=np.int32)
    d3 = np.array([int(s[3]) if len(s) == 4 else 0 for s in s34_strs], dtype=np.int32)
    m_l4 = (lens_arr == 4).astype(np.float64)[None, :]

    lp = (
        log_p_len[:, lens_arr - 3]
        + log_p_dig[:, 0, d0]
        + log_p_dig[:, 1, d1]
        + log_p_dig[:, 2, d2]
        + m_l4 * log_p_dig[:, 3, d3]
    )
    lp -= logsumexp(lp, axis=1, keepdims=True)
    probs = np.exp(lp)
    best_idx = np.argmax(probs, axis=1)
    best_conf = probs[np.arange(len(ll_len2)), best_idx]
    return [s34_strs[int(i)] for i in best_idx.tolist()], best_conf


def train_one_view(view: str, seed: int) -> Tuple[nn.Module, Path, str]:
    key_img = "scrubbed_rgb32x64" if view == "scrubbed" else "native_rgb32x64"
    with np.load(STAGED_DIR / "dev_train.npz", allow_pickle=False) as z:
        x_tr = torch.from_numpy(z[key_img]).permute(0, 3, 1, 2).float() / 255.0
        L_tr = torch.from_numpy(z["amount_lens"] - 3).long()
        Y_tr = torch.from_numpy(z["amount_digits_padded4"]).long()

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = IsolatedSepPyramidReceiptJudge()
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.4e-3, epochs=FIXED_EPOCHS, steps_per_epoch=math.ceil(len(x_tr) / bs), pct_start=0.14
    )

    for _ in range(FIXED_EPOCHS):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            xb = x_tr[idx]
            # Mild brightness/contrast jitter for physical scanner invariance (`0` label change)
            gain = 0.90 + 0.20 * torch.rand((len(idx), 1, 1, 1), generator=gen)
            bias = -0.04 + 0.08 * torch.rand((len(idx), 1, 1, 1), generator=gen)
            xb_aug = (xb * gain + bias).clamp(0.0, 1.0)
            ll, pl = model(xb_aug)
            loss = F.cross_entropy(ll, L_tr[idx]) + sum(F.cross_entropy(pl[:, j], Y_tr[idx, j]) for j in range(4))
            loss.backward()
            opt.step()
            sched.step()

    model.eval().requires_grad_(False)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = CKPT_DIR / f"isolated_sroie_judge_{view}.pt"
    torch.save({"view": view, "seed": seed, "epochs": FIXED_EPOCHS, "state_dict": model.state_dict()}, ckpt_p)
    return model, ckpt_p, sha256_file(ckpt_p)


@torch.inference_mode()
def eval_model_on_u8(model: nn.Module, rgb_u8: np.ndarray, s34_strs: List[str]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    x = torch.from_numpy(rgb_u8).permute(0, 3, 1, 2).float() / 255.0
    lls, pls = [], []
    for xb in x.split(256):
        ll, pl = model(xb)
        lls.append(ll.numpy().astype(np.float64))
        pls.append(pl.numpy().astype(np.float64))
    ll_all = np.concatenate(lls, axis=0)
    pl_all = np.concatenate(pls, axis=0)
    pred_strs, confs = decode_valid_s34_strings(ll_all, pl_all, s34_strs)
    pred_lens = np.argmax(ll_all, axis=1) + 3
    return pred_strs, confs, pred_lens


def run_train_freeze() -> None:
    t0 = time.time()
    fw_mode = verify_ds058_holdout_sealed()
    s34_strs, _ = build_s34_vocab()
    CERT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with np.load(STAGED_DIR / "dev_cal.npz", allow_pickle=False) as zca:
        ca_nat = zca["native_rgb32x64"]
        ca_scr = zca["scrubbed_rgb32x64"]
        ca_lens = zca["amount_lens"]
        ca_pad4 = zca["amount_digits_padded4"]
    ca_true = ["".join(str(ca_pad4[i, j]) for j in range(int(ca_lens[i]))) for i in range(len(ca_lens))]

    views_cert = {}
    for v_idx, (view, ca_img) in enumerate((("scrubbed", ca_scr), ("native", ca_nat))):
        model, ckpt_p, sha = train_one_view(view, SEED_JUDGE + v_idx * 17)
        preds, confs, plens = eval_model_on_u8(model, ca_img, s34_strs)
        em = 100.0 * float(np.mean([preds[i] == ca_true[i] for i in range(len(ca_true))]))
        l_acc = 100.0 * float(np.mean(plens == ca_lens))
        slot_ok, slot_tot = 0, 0
        for i, ts in enumerate(ca_true):
            ps = preds[i]
            for j, ch in enumerate(ts):
                slot_tot += 1
                if j < len(ps) and ps[j] == ch:
                    slot_ok += 1
        views_cert[view] = {
            "checkpoint_filename": ckpt_p.name,
            "checkpoint_sha256": sha,
            "seed": SEED_JUDGE + v_idx * 17,
            "fixed_epochs": FIXED_EPOCHS,
            "dev_eval_touched_during_train_or_cert": False,
            "dev_cal_clean_exact_match_pct": em,
            "dev_cal_clean_length_acc_pct": l_acc,
            "dev_cal_clean_slot_acc_pct": 100.0 * slot_ok / max(slot_tot, 1),
            "dev_cal_mean_top1_confidence_pct": 100.0 * float(np.mean(confs)),
        }

    cert = {
        "round": "R024",
        "certificate_id": "R024-EXP2-ISOLATED-SROIE-BLIND-JUDGE-CERT",
        "architecture": "IsolatedSepPyramidReceiptJudge (GroupNorm + 5x5 DepthwiseSep + 1x8/2x4 SpatialPyramid)",
        "holdout_locked_mode_octal": fw_mode,
        "dev_eval_touched_during_train_freeze": False,
        "views": views_cert,
        "elapsed_seconds": time.time() - t0,
    }
    CERT_PATH.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[ISOLATED SROIE JUDGE FROZEN] scrubbed_cal_EM={views_cert['scrubbed']['dev_cal_clean_exact_match_pct']:.2f}% | "
        f"native_cal_EM={views_cert['native']['dev_cal_clean_exact_match_pct']:.2f}% | 0 dev_eval bytes touched.",
        flush=True,
    )


def run_score_npz(recon_npz: Path, view: str, out_json: Path) -> None:
    fw_mode = verify_ds058_holdout_sealed()
    resolved_p = recon_npz.resolve()
    allowed_recon_p = (CKPT_DIR / "reconstructed_rgb_exp2_dev_eval.npz").resolve()
    if (
        "holdout" in resolved_p.name.lower()
        or "datasets" in resolved_p.parts
        or resolved_p != allowed_recon_p
    ):
        raise PermissionError(
            f"Forbidden reconstruction archive path (only authorized dev_eval recon archive allowed): {recon_npz}"
        )
    rmode = stat.S_IMODE(resolved_p.stat().st_mode)
    if rmode != 0o400:
        raise PermissionError(f"recon_npz must be sealed 0o400 before blind scoring, got {oct(rmode)}")

    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    v_cert = cert["views"][view]
    ckpt_p = CKPT_DIR / v_cert["checkpoint_filename"]
    actual_sha = sha256_file(ckpt_p)
    if actual_sha != v_cert["checkpoint_sha256"]:
        raise RuntimeError(f"Judge SHA-256 mismatch for {view}: {actual_sha} != {v_cert['checkpoint_sha256']}")

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    model = IsolatedSepPyramidReceiptJudge().eval().requires_grad_(False)
    model.load_state_dict(ckpt["state_dict"])
    s34_strs, _ = build_s34_vocab()

    scored_keys = {}
    with np.load(recon_npz, allow_pickle=False) as z:
        for k in sorted(z.files):
            arr = z[k]
            preds, confs, _ = eval_model_on_u8(model, arr, s34_strs)
            scored_keys[k] = {
                "n_items": int(len(preds)),
                "pred_strings": preds,
                "pred_confs": [round(float(c), 6) for c in confs.tolist()],
            }

    out_payload = {
        "view": view,
        "verified_checkpoint_sha256": actual_sha,
        "verified_recon_npz_sha256": sha256_file(recon_npz),
        "verified_holdout_mode_octal": fw_mode,
        "keys": scored_keys,
    }
    out_json.write_text(json.dumps(out_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train_freeze", "score_npz"], required=True)
    ap.add_argument("--recon_npz", type=Path, default=None)
    ap.add_argument("--view", choices=["scrubbed", "native"], default="scrubbed")
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "train_freeze":
        run_train_freeze()
    else:
        assert args.recon_npz is not None and args.out_json is not None
        run_score_npz(args.recon_npz, args.view, args.out_json)


if __name__ == "__main__":
    main()
