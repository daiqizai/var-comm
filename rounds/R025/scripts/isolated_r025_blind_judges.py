#!/usr/bin/env python3
r"""Process-Isolated Dual-Architecture Blind Pixel Evaluator (`isolated_r025_blind_judges.py`).

Enforces `R025` Stage-3 Blind Adversarial Review (`--effort xhigh`, Section 2.5 `Gate I-5`) and Stage-5 `G02`:
  1. Triple `0o400` Holdout Firewall Verification (`os.stat()` ONLY — `0` opens/reads):
     - Asserts `DS-057`, `DS-058`, and `DS-059` `holdout_locked.npz` remain `0o400` at entry and exit.
  2. `--mode train_freeze` (`0` bytes of `dev_eval` touched during training or certification!):
     - Cryptographically verifies the existing frozen Primary blind judges:
         * `DS-057` Primary: `R022` `IsolatedSepPyramidWholePlateReader` (`isolated_eval_blind_reader.pt`)
         * `DS-058 Native` Primary: `R024` `IsolatedSepPyramidReceiptJudge` (`isolated_sroie_judge_native.pt`)
     - Trains and freezes two architecturally heterogeneous Secondary Held-Out Blind OCR Judges
       (`SecondaryResNetBiGRUJudge`: `3x3` Residual Conv + `GroupNorm` + `SiLU` + `16`-Column Horizontal
       Bidirectional `GRU` + Multi-Query Slot Attention, fixed seed `2026123155`, fixed `38` epochs, `0` early
       stopping, `0` renderer/codec interaction, `0` `dev_eval` touch!) strictly on clean `dev_train`:
         * `secondary_bigru_judge_ds057.pt` (trained on clean `DS-057 dev_train_wp32x64.npz`, `L in {2,3,4}`)
         * `secondary_bigru_judge_ds058_native.pt` (trained on clean `DS-058 dev_train.npz["native_rgb32x64"]`, `L in {3,4}`)
     - Evaluates clean `dev_cal` performance for both Primary and Secondary judges and writes cryptographic
       `SHA-256` certificates to `rounds/R025/results/isolated_r025_blind_judges_cert.json`.
  3. `--mode score_ds057` / `--mode score_ds058_native`:
     - Runs in a SEPARATE OS SUBPROCESS after `run_exp1.py` finishes Phase A lock and seals reconstructed
       `uint8` pixels (`0o400`).
     - Enforces an explicit resolved-path allowlist (`$LOCAL/raw_outputs/R025_exp1/reconstructed_rgb_ds057_dev_eval.npz`
       or `reconstructed_rgb_ds058_native_dev_eval.npz`), rejecting any `"holdout"` or `"datasets"` path and any
       non-`0o400` file, without loading ANY `dev_eval` ground-truth labels!
     - Verifies all 4 checkpoint `SHA-256` digests against `isolated_r025_blind_judges_cert.json` and outputs
       label-free predicted digit strings & top-1 confidences from BOTH Primary and Secondary judges.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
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
WORKTREE = ROUND_DIR.parents[1]
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"

DS057_STAGED = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
DS057_WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"
DS058_STAGED = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie" / "staged"
DS059_STAGED = LOCAL_DIR / "datasets" / "ds059_icdar2019_sroie_l3to5" / "staged"

R022_CERT_PATH = WORKTREE / "rounds" / "R022" / "results" / "isolated_eval_blind_reader_cert.json"
R022_CKPT_PATH = LOCAL_DIR / "raw_outputs" / "R022_exp1" / "isolated_eval_blind_reader.pt"
R024_CERT_PATH = WORKTREE / "rounds" / "R024" / "results" / "isolated_sroie_blind_judge_cert.json"
R024_NATIVE_CKPT_PATH = LOCAL_DIR / "raw_outputs" / "R024_exp2" / "isolated_sroie_judge_native.pt"

R025_RAW_EXP1 = LOCAL_DIR / "raw_outputs" / "R025_exp1"
SEC_DS057_CKPT = R025_RAW_EXP1 / "secondary_bigru_judge_ds057.pt"
SEC_DS058_NATIVE_CKPT = R025_RAW_EXP1 / "secondary_bigru_judge_ds058_native.pt"
CERT_PATH = ROUND_DIR / "results" / "isolated_r025_blind_judges_cert.json"

ALLOWED_DS057_RECON = R025_RAW_EXP1 / "reconstructed_rgb_ds057_dev_eval.npz"
ALLOWED_DS058_NATIVE_RECON = R025_RAW_EXP1 / "reconstructed_rgb_ds058_native_dev_eval.npz"

SEED_SECONDARY_BIGRU = 2026123155
FIXED_EPOCHS_SECONDARY = 38


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r022_reader_mod = _load_module_by_path(
    "r022_iso_reader",
    WORKTREE / "rounds" / "R022" / "scripts" / "isolated_eval_blind_reader.py",
)
r024_judge_mod = _load_module_by_path(
    "r024_iso_judge",
    WORKTREE / "rounds" / "R024" / "scripts" / "isolated_sroie_blind_judge.py",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_triple_holdouts_stat_only() -> Dict[str, str]:
    paths = {
        "ds057_holdout_mode": DS057_STAGED / "holdout_locked.npz",
        "ds058_holdout_mode": DS058_STAGED / "holdout_locked.npz",
        "ds059_holdout_mode": DS059_STAGED / "holdout_locked.npz",
    }
    out: Dict[str, str] = {}
    for k, hp in paths.items():
        mode = stat.S_IMODE(hp.stat().st_mode)
        if mode != 0o400:
            raise PermissionError(f"Holdout firewall violation on {k} ({hp}): expected 0o400, observed {oct(mode)}")
        out[k] = oct(mode)
    return out


class ResConv3x3Block(nn.Module):
    """Standard 3x3 Residual Conv + GroupNorm + SiLU block (disjoint from 5x5 DepthwiseSep & Teacher_A/B)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)))
        return F.silu(x + self.g2(self.c2(h)))


class SecondaryResNetBiGRUJudge(nn.Module):
    """Held-out secondary sequence OCR architecture (`Gate I-5`):
    `3x3` Residual Conv2d backbone -> `16`-column vertical strip -> `2`-layer Bidirectional `GRU` contextualizer
    -> Learned horizontal slot attention queries -> Length head + `4` positional digit heads.
    Zero shared modules, layers, or training seeds with any renderer, `Teacher_A`, `Teacher_B`, or `IsolatedSepPyramid*`.
    """

    def __init__(self, n_len_classes: int) -> None:
        super().__init__()
        self.n_len_classes = n_len_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 40),
            nn.SiLU(),
            ResConv3x3Block(40),
            nn.Conv2d(40, 80, kernel_size=3, stride=2, padding=1, bias=False),   # 16 x 32
            nn.GroupNorm(8, 80),
            nn.SiLU(),
            ResConv3x3Block(80),
            nn.Conv2d(80, 144, kernel_size=3, stride=2, padding=1, bias=False),  # 8 x 16
            nn.GroupNorm(8, 144),
            nn.SiLU(),
            ResConv3x3Block(144),
            nn.Conv2d(144, 160, kernel_size=(2, 1), stride=(2, 1), bias=False),  # 4 x 16
            nn.GroupNorm(8, 160),
            nn.SiLU(),
        )
        self.col_collapse = nn.Sequential(
            nn.Conv2d(160, 160, kernel_size=(4, 1), bias=False),  # 1 x 16
            nn.GroupNorm(8, 160),
            nn.SiLU(),
        )
        self.bigru = nn.GRU(
            input_size=160,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.10,
        )
        self.slot_queries = nn.Linear(256, 5)  # 1 length summary query + 4 ordered slot queries
        self.len_head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(0.10),
            nn.Linear(512, n_len_classes),
        )
        self.pos_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.10), nn.Linear(256, 11))
            for _ in range(4)
        ])

    def forward(self, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (x01 - 0.5) * 2.0
        col = self.col_collapse(self.backbone(z)).squeeze(2).transpose(1, 2)  # (B, 16, 160)
        seq_out, _ = self.bigru(col)  # (B, 16, 256)
        attn_w = F.softmax(self.slot_queries(seq_out).transpose(1, 2), dim=-1)  # (B, 5, 16)
        pooled = torch.bmm(attn_w, seq_out)  # (B, 5, 256)
        ll = self.len_head(torch.cat([pooled[:, 0], seq_out.mean(dim=1)], dim=-1))
        pl = torch.stack([self.pos_heads[j](pooled[:, j + 1]) for j in range(4)], dim=1)
        return ll, pl


@torch.inference_mode()
def forward_unique_u8(model: nn.Module, rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates `model` deterministically on deduplicated `uint8` rows (`0` batch-offset float32 jitter)."""
    flat = rgb_u8.reshape(len(rgb_u8), -1)
    uniq_flat, inv = np.unique(flat, axis=0, return_inverse=True)
    uniq_rgb = uniq_flat.reshape(len(uniq_flat), 32, 64, 3)
    xt = torch.from_numpy(uniq_rgb).permute(0, 3, 1, 2).float() / 255.0
    lls, pls = [], []
    for xb in xt.split(256):
        ll, pl = model(xb)
        lls.append(ll.numpy().astype(np.float64))
        pls.append(pl.numpy().astype(np.float64))
    ll_u = np.concatenate(lls, axis=0)
    pl_u = np.concatenate(pls, axis=0)
    return ll_u[inv], pl_u[inv]


def decode_ds057_l2to4_strings(ll_len3: np.ndarray, pl_slots4: np.ndarray) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Exact greedy active-prefix decoder matching `R022` `isolated_eval_blind_reader.py` (`11,100` strings `L in {2,3,4}`)."""
    p_len = softmax(ll_len3, axis=1)
    pred_L = np.argmax(ll_len3, axis=1) + 2
    p_pos10 = softmax(pl_slots4[:, :, :10], axis=2)
    preds: List[str] = []
    confs = np.zeros(len(ll_len3), dtype=np.float64)
    for i in range(len(ll_len3)):
        Lp = int(pred_L[i])
        pr = float(p_len[i, Lp - 2])
        chars = []
        for k in range(Lp):
            d_k = int(np.argmax(p_pos10[i, k]))
            pr *= float(p_pos10[i, k, d_k])
            chars.append(str(d_k))
        preds.append("".join(chars))
        confs[i] = pr
    return preds, confs, pred_L


def compute_clean_metrics(preds: List[str], confs: np.ndarray, pred_L: np.ndarray, true_strs: List[str]) -> Dict[str, float]:
    true_L = np.array([len(s) for s in true_strs], dtype=np.int32)
    em_vec = np.array([preds[i] == true_strs[i] for i in range(len(true_strs))], dtype=np.float64)
    slot_ok, slot_tot = 0, 0
    for ps, ts in zip(preds, true_strs):
        for j, ch in enumerate(ts):
            slot_tot += 1
            if j < len(ps) and ps[j] == ch:
                slot_ok += 1
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (confs >= b0) & (confs <= b1 if b1 == 1.0 else confs < b1)
        if np.any(m):
            ece += (float(np.sum(m)) / len(true_strs)) * abs(float(np.mean(em_vec[m])) - float(np.mean(confs[m])))
    return {
        "n_items": int(len(true_strs)),
        "n_active_slots": int(slot_tot),
        "exact_match_pct": 100.0 * float(np.mean(em_vec)),
        "length_acc_pct": 100.0 * float(np.mean(pred_L == true_L)),
        "slot_acc_pct": 100.0 * slot_ok / max(slot_tot, 1),
        "string_ece10_pct": 100.0 * ece,
        "mean_top1_confidence_pct": 100.0 * float(np.mean(confs)),
    }


def train_secondary_bigru(
    rgb_tr_u8: np.ndarray,
    len_zero_based: np.ndarray,
    pad4_digits: np.ndarray,
    n_len_classes: int,
    seed: int,
    ckpt_out: Path,
) -> Tuple[SecondaryResNetBiGRUJudge, str]:
    x_tr = torch.from_numpy(rgb_tr_u8).permute(0, 3, 1, 2).float() / 255.0
    L_tr = torch.from_numpy(len_zero_based).long()
    Y_tr = torch.from_numpy(pad4_digits).long()

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SecondaryResNetBiGRUJudge(n_len_classes=n_len_classes)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=2.3e-3, weight_decay=2.0e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=2.3e-3,
        epochs=FIXED_EPOCHS_SECONDARY,
        steps_per_epoch=math.ceil(len(x_tr) / bs),
        pct_start=0.15,
    )

    for _ in range(FIXED_EPOCHS_SECONDARY):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            xb = x_tr[idx]
            gain = 0.86 + 0.28 * torch.rand((len(xb), 1, 1, 1), generator=gen)
            bias = -0.05 + 0.10 * torch.rand((len(xb), 1, 1, 1), generator=gen)
            xb_aug = (xb * gain + bias + 0.02 * torch.randn(xb.shape, generator=gen)).clamp(0.0, 1.0)
            dy = int(torch.randint(-1, 2, (1,), generator=gen).item())
            dx = int(torch.randint(-1, 2, (1,), generator=gen).item())
            if dy != 0 or dx != 0:
                xb_aug = torch.roll(xb_aug, shifts=(dy, dx), dims=(2, 3))
            ll, pl = model(xb_aug)
            loss = 1.2 * F.cross_entropy(ll, L_tr[idx], label_smoothing=0.02) + sum(
                F.cross_entropy(pl[:, j], Y_tr[idx, j], label_smoothing=0.02) for j in range(4)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 0.08)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

    ema.eval().requires_grad_(False)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "SecondaryResNetBiGRUJudge",
            "n_len_classes": n_len_classes,
            "seed": seed,
            "fixed_epochs": FIXED_EPOCHS_SECONDARY,
            "state_dict": ema.state_dict(),
        },
        ckpt_out,
    )
    return ema, sha256_file(ckpt_out)


def run_train_freeze() -> None:
    t0 = time.time()
    fw_before = verify_triple_holdouts_stat_only()
    R025_RAW_EXP1.mkdir(parents=True, exist_ok=True)
    CERT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify existing frozen Primary judges (`R022` DS-057 & `R024` DS-058 Native)
    r22_cert = json.loads(R022_CERT_PATH.read_text(encoding="utf-8"))
    r22_sha = sha256_file(R022_CKPT_PATH)
    if r22_sha != r22_cert["frozen_ckpt_sha256"]:
        raise RuntimeError(f"Primary DS-057 R022 judge SHA mismatch: {r22_sha} != {r22_cert['frozen_ckpt_sha256']}")

    r24_cert = json.loads(R024_CERT_PATH.read_text(encoding="utf-8"))
    r24_nat_sha = sha256_file(R024_NATIVE_CKPT_PATH)
    if r24_nat_sha != r24_cert["views"]["native"]["checkpoint_sha256"]:
        raise RuntimeError(f"Primary DS-058 Native R024 judge SHA mismatch: {r24_nat_sha}")

    prim_57 = r022_reader_mod.IsolatedSepPyramidWholePlateReader().eval().requires_grad_(False)
    prim_57.load_state_dict(torch.load(R022_CKPT_PATH, map_location="cpu", weights_only=True)["state_dict"])

    prim_58 = r024_judge_mod.IsolatedSepPyramidReceiptJudge().eval().requires_grad_(False)
    prim_58.load_state_dict(torch.load(R024_NATIVE_CKPT_PATH, map_location="cpu", weights_only=True)["state_dict"])

    # 2. Train Secondary BiGRU Judge on clean `DS-057 dev_train_wp32x64.npz` (`0` `dev_eval` touch!)
    with np.load(DS057_WP_DIR / "dev_train_wp32x64.npz", allow_pickle=False) as ztr57:
        m57 = (ztr57["plate_lens"] >= 2) & (ztr57["plate_lens"] <= 4)
        rgb57_tr = ztr57["wholeplate_rgb32x64"][m57]
        len57_tr = (ztr57["plate_lens"][m57] - 2).astype(np.int64)
        pad57_tr = ztr57["plate_digits_padded"][m57, :4].astype(np.int64)
    sec_57, sec_57_sha = train_secondary_bigru(
        rgb57_tr, len57_tr, pad57_tr, n_len_classes=3, seed=SEED_SECONDARY_BIGRU, ckpt_out=SEC_DS057_CKPT
    )

    with np.load(DS057_WP_DIR / "dev_cal_wp32x64.npz", allow_pickle=False) as zca57:
        mca57 = (zca57["plate_lens"] >= 2) & (zca57["plate_lens"] <= 4)
        rgb57_ca = zca57["wholeplate_rgb32x64"][mca57]
        lens57_ca = zca57["plate_lens"][mca57]
        pad57_ca = zca57["plate_digits_padded"][mca57, :4]
    true57_ca = ["".join(str(pad57_ca[i, j]) for j in range(int(lens57_ca[i]))) for i in range(len(lens57_ca))]

    ll_p57, pl_p57 = forward_unique_u8(prim_57, rgb57_ca)
    pr_p57, cf_p57, pln_p57 = decode_ds057_l2to4_strings(ll_p57, pl_p57)
    ll_s57, pl_s57 = forward_unique_u8(sec_57, rgb57_ca)
    pr_s57, cf_s57, pln_s57 = decode_ds057_l2to4_strings(ll_s57, pl_s57)

    # 3. Train Secondary BiGRU Judge on clean `DS-058 dev_train.npz["native_rgb32x64"]` (`0` `dev_eval` touch!)
    with np.load(DS058_STAGED / "dev_train.npz", allow_pickle=False) as ztr58:
        rgb58_tr = ztr58["native_rgb32x64"]
        len58_tr = (ztr58["amount_lens"] - 3).astype(np.int64)
        pad58_tr = ztr58["amount_digits_padded4"].astype(np.int64)
    sec_58, sec_58_sha = train_secondary_bigru(
        rgb58_tr, len58_tr, pad58_tr, n_len_classes=2, seed=SEED_SECONDARY_BIGRU + 17, ckpt_out=SEC_DS058_NATIVE_CKPT
    )

    s34_strs, _ = r024_judge_mod.build_s34_vocab()
    with np.load(DS058_STAGED / "dev_cal.npz", allow_pickle=False) as zca58:
        rgb58_ca = zca58["native_rgb32x64"]
        lens58_ca = zca58["amount_lens"]
        pad58_ca = zca58["amount_digits_padded4"]
    true58_ca = ["".join(str(pad58_ca[i, j]) for j in range(int(lens58_ca[i]))) for i in range(len(lens58_ca))]

    ll_p58, pl_p58 = forward_unique_u8(prim_58, rgb58_ca)
    pr_p58, cf_p58 = r024_judge_mod.decode_valid_s34_strings(ll_p58, pl_p58, s34_strs)
    ll_s58, pl_s58 = forward_unique_u8(sec_58, rgb58_ca)
    pr_s58, cf_s58 = r024_judge_mod.decode_valid_s34_strings(ll_s58, pl_s58, s34_strs)

    fw_after = verify_triple_holdouts_stat_only()
    cert = {
        "round": "R025",
        "certificate_id": "R025-EXP1-DUAL-ARCHITECTURE-ISOLATED-BLIND-JUDGES-CERT",
        "dev_eval_touched_during_train_or_cert": False,
        "triple_holdout_firewalls_before": fw_before,
        "triple_holdout_firewalls_after": fw_after,
        "allowed_recon_archives_for_subprocess_scoring": {
            "score_ds057": ALLOWED_DS057_RECON.name,
            "score_ds058_native": ALLOWED_DS058_NATIVE_RECON.name,
        },
        "ds057_wholeplate_l2to4": {
            "primary_judge": {
                "architecture": "IsolatedSepPyramidWholePlateReader (R022 frozen 5x5 DepthwiseSep + SpatialPyramid)",
                "checkpoint_filename": R022_CKPT_PATH.name,
                "checkpoint_sha256": r22_sha,
                "n_parameters": int(sum(p.numel() for p in prim_57.parameters())),
                "clean_dev_cal_metrics": compute_clean_metrics(pr_p57, cf_p57, pln_p57, true57_ca),
            },
            "secondary_judge": {
                "architecture": "SecondaryResNetBiGRUJudge (3x3 ResConv + GroupNorm + 2-Layer BiGRU + SlotAttention)",
                "checkpoint_filename": SEC_DS057_CKPT.name,
                "checkpoint_sha256": sec_57_sha,
                "seed": SEED_SECONDARY_BIGRU,
                "fixed_epochs_no_early_stopping": FIXED_EPOCHS_SECONDARY,
                "n_parameters": int(sum(p.numel() for p in sec_57.parameters())),
                "clean_dev_cal_metrics": compute_clean_metrics(pr_s57, cf_s57, pln_s57, true57_ca),
            },
            "clean_dev_cal_inter_judge_exact_agreement_pct": 100.0 * float(np.mean([a == b for a, b in zip(pr_p57, pr_s57)])),
        },
        "ds058_sroie_native_l3to4": {
            "primary_judge": {
                "architecture": "IsolatedSepPyramidReceiptJudge (R024 frozen Native 5x5 DepthwiseSep + SpatialPyramid)",
                "checkpoint_filename": R024_NATIVE_CKPT_PATH.name,
                "checkpoint_sha256": r24_nat_sha,
                "n_parameters": int(sum(p.numel() for p in prim_58.parameters())),
                "clean_dev_cal_metrics": compute_clean_metrics(pr_p58, cf_p58, np.argmax(ll_p58, axis=1) + 3, true58_ca),
            },
            "secondary_judge": {
                "architecture": "SecondaryResNetBiGRUJudge (3x3 ResConv + GroupNorm + 2-Layer BiGRU + SlotAttention)",
                "checkpoint_filename": SEC_DS058_NATIVE_CKPT.name,
                "checkpoint_sha256": sec_58_sha,
                "seed": SEED_SECONDARY_BIGRU + 17,
                "fixed_epochs_no_early_stopping": FIXED_EPOCHS_SECONDARY,
                "n_parameters": int(sum(p.numel() for p in sec_58.parameters())),
                "clean_dev_cal_metrics": compute_clean_metrics(pr_s58, cf_s58, np.argmax(ll_s58, axis=1) + 3, true58_ca),
            },
            "clean_dev_cal_inter_judge_exact_agreement_pct": 100.0 * float(np.mean([a == b for a, b in zip(pr_p58, pr_s58)])),
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    CERT_PATH.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[R025 DUAL BLIND JUDGES FROZEN] "
        f"DS057_cal(Prim={cert['ds057_wholeplate_l2to4']['primary_judge']['clean_dev_cal_metrics']['exact_match_pct']:.2f}%, "
        f"SecBiGRU={cert['ds057_wholeplate_l2to4']['secondary_judge']['clean_dev_cal_metrics']['exact_match_pct']:.2f}%) | "
        f"DS058_nat_cal(Prim={cert['ds058_sroie_native_l3to4']['primary_judge']['clean_dev_cal_metrics']['exact_match_pct']:.2f}%, "
        f"SecBiGRU={cert['ds058_sroie_native_l3to4']['secondary_judge']['clean_dev_cal_metrics']['exact_match_pct']:.2f}%) | "
        f"0 dev_eval bytes touched.",
        flush=True,
    )


@torch.inference_mode()
def run_score_allowlisted(mode: str, recon_npz: Path, out_json: Path) -> None:
    fw_before = verify_triple_holdouts_stat_only()
    resolved_p = recon_npz.resolve()
    allowed_p = (ALLOWED_DS057_RECON if mode == "score_ds057" else ALLOWED_DS058_NATIVE_RECON).resolve()
    if (
        "holdout" in resolved_p.name.lower()
        or "datasets" in resolved_p.parts
        or resolved_p != allowed_p
    ):
        raise PermissionError(
            f"Forbidden reconstruction archive path for {mode} (strict allowlist violation): {recon_npz}"
        )
    rmode = stat.S_IMODE(resolved_p.stat().st_mode)
    if rmode != 0o400:
        raise PermissionError(f"recon_npz must be sealed 0o400 before blind scoring, got {oct(rmode)}")

    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    if mode == "score_ds057":
        b_cert = cert["ds057_wholeplate_l2to4"]
        p_sha = sha256_file(R022_CKPT_PATH)
        s_sha = sha256_file(SEC_DS057_CKPT)
        if p_sha != b_cert["primary_judge"]["checkpoint_sha256"] or s_sha != b_cert["secondary_judge"]["checkpoint_sha256"]:
            raise RuntimeError("DS-057 dual judge checkpoint SHA-256 mismatch!")
        prim_m = r022_reader_mod.IsolatedSepPyramidWholePlateReader().eval().requires_grad_(False)
        prim_m.load_state_dict(torch.load(R022_CKPT_PATH, map_location="cpu", weights_only=True)["state_dict"])
        sec_m = SecondaryResNetBiGRUJudge(n_len_classes=3).eval().requires_grad_(False)
        sec_m.load_state_dict(torch.load(SEC_DS057_CKPT, map_location="cpu", weights_only=True)["state_dict"])
    else:
        b_cert = cert["ds058_sroie_native_l3to4"]
        p_sha = sha256_file(R024_NATIVE_CKPT_PATH)
        s_sha = sha256_file(SEC_DS058_NATIVE_CKPT)
        if p_sha != b_cert["primary_judge"]["checkpoint_sha256"] or s_sha != b_cert["secondary_judge"]["checkpoint_sha256"]:
            raise RuntimeError("DS-058 Native dual judge checkpoint SHA-256 mismatch!")
        prim_m = r024_judge_mod.IsolatedSepPyramidReceiptJudge().eval().requires_grad_(False)
        prim_m.load_state_dict(torch.load(R024_NATIVE_CKPT_PATH, map_location="cpu", weights_only=True)["state_dict"])
        sec_m = SecondaryResNetBiGRUJudge(n_len_classes=2).eval().requires_grad_(False)
        sec_m.load_state_dict(torch.load(SEC_DS058_NATIVE_CKPT, map_location="cpu", weights_only=True)["state_dict"])
        s34_strs, _ = r024_judge_mod.build_s34_vocab()

    scored_keys: Dict[str, object] = {}
    with np.load(resolved_p, allow_pickle=False) as rz:
        for k in sorted(rz.files):
            arr = rz[k]
            assert arr.dtype == np.uint8 and arr.ndim == 4 and arr.shape[1:] == (32, 64, 3), f"Invalid array shape for {k}: {arr.shape}"
            ll_p, pl_p = forward_unique_u8(prim_m, arr)
            ll_s, pl_s = forward_unique_u8(sec_m, arr)
            if mode == "score_ds057":
                pr_p, cf_p, _ = decode_ds057_l2to4_strings(ll_p, pl_p)
                pr_s, cf_s, _ = decode_ds057_l2to4_strings(ll_s, pl_s)
            else:
                pr_p, cf_p = r024_judge_mod.decode_valid_s34_strings(ll_p, pl_p, s34_strs)
                pr_s, cf_s = r024_judge_mod.decode_valid_s34_strings(ll_s, pl_s, s34_strs)
            scored_keys[k] = {
                "n_items": int(len(pr_p)),
                "primary_pred_strings": pr_p,
                "primary_pred_confs": [round(float(c), 6) for c in cf_p.tolist()],
                "secondary_pred_strings": pr_s,
                "secondary_pred_confs": [round(float(c), 6) for c in cf_s.tolist()],
            }

    fw_after = verify_triple_holdouts_stat_only()
    payload = {
        "mode": mode,
        "verified_primary_checkpoint_sha256": p_sha,
        "verified_secondary_checkpoint_sha256": s_sha,
        "verified_recon_npz_sha256": sha256_file(resolved_p),
        "verified_recon_npz_mode_octal": oct(rmode),
        "triple_holdout_firewalls_before": fw_before,
        "triple_holdout_firewalls_after": fw_after,
        "dev_eval_labels_loaded_in_scorer": False,
        "keys": scored_keys,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[R025 DUAL BLIND JUDGES SCORED] {mode}: {len(scored_keys)} keys -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train_freeze", "score_ds057", "score_ds058_native"], required=True)
    ap.add_argument("--recon_npz", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "train_freeze":
        run_train_freeze()
    else:
        assert args.recon_npz is not None and args.out_json is not None
        run_score_allowlisted(args.mode, args.recon_npz, args.out_json)


if __name__ == "__main__":
    main()
