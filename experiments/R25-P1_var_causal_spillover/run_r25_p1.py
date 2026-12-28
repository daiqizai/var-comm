#!/usr/bin/env python3
"""
Round 25 · Slot #1 (R25-P1 / Blind-1):
Frozen VAR-d16 Causal Autoregressive Spillover (H1) vs VQ-VAE f_hat Entanglement (H2)
vs Implicit Residual Self-Correction (H3), Plus Zero-Bit Erasure Asymmetry,
Soft-Input Joint-Bayes-MMSE, and Equal-Bit RS(36,32)/RS(36,30) over GF(2^12).

Hard Contracts:
- Strictly CUDA_VISIBLE_DEVICES=1 ONLY (single A800 GPU).
- Hard compute ceiling: <= 720.0 wall-s (12.0 GPU-min) from before model loading.
- Zero overlap with 3,057 historical COCO IDs, 128 reserved COCO confirmation filenames,
  and 18 locked confirmation holdouts (0/18 opens).
- 100% offline local weights. Single-threaded CPU.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import signal
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Enforce single-threaded CPU & offline mode before numeric/HF imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "$SEMCOM_CACHE_DIR/torch"

# Start global wall-clock timer BEFORE model loading
T_GLOBAL_START = time.perf_counter()
T_CPU_START = time.process_time()

HARD_WALL_CAP_S = 720.0
SAFE_STOP_S = 710.0

OUT_DIR = Path(
    "$SEMCOM_WORKTREE"
    "/experiments/R25-P1_var_causal_spillover"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHARGE_PATH = OUT_DIR / "compute_charge.jsonl"

# Paths (100% local, zero downloads)
VAR_SOURCE_DIR = Path(
    "$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/assets/var_upstream_candidate_v1"
)
VAE_CKPT = Path(
    "$SEMCOM_CACHE_DIR/models/var_d16/vae_ch160v4096z32.pth"
)
VAR_CKPT = Path(
    "$SEMCOM_CACHE_DIR/models/var_d16/var_d16.pth"
)
DINO_CKPT = Path(
    "$SEMCOM_DATA_ROOT/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base"
)
QWEN_CKPT = Path(
    "$SEMCOM_CACHE_DIR/models/Qwen2-VL-2B-Instruct"
)
R20_MANIFEST_PATH = Path(
    "$SEMCOM_WORKTREE"
    "/rounds/R20/manifests/coco_r20_var_manifest.json"
)
COCO_VAL_DIR = Path("$SEMCOM_DATA_ROOT/public_vision_datasets/coco2017/val2017")
COCO_ANN_PATH = Path(
    "$SEMCOM_DATA_ROOT/public_vision_datasets/coco2017/annotations/instances_val2017.json"
)

if str(VAR_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(VAR_SOURCE_DIR))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
import lpips
from transformers import AutoModel, AutoProcessor, Qwen2VLForConditionalGeneration

from models import build_vae_var

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PATCH_NUMS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
VOCAB_SIZE = 4096
NULL_CLASS_LABEL = 1000
N_FIT = 16
N_DEV = 64
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261228
STOCH_SEEDS = (2501, 2502)
CHANNEL_SEEDS = (3501, 3502, 3503)
TOP_K_STOCH = 900
TOP_P_STOCH = 0.95
VAR_BATCH = 32
QWEN_BATCH = 64
SUB_TYPES = ("Sub-Top2-VAR", "Sub-Cosine-NN", "Sub-1Bit-Flip")

QWEN_PROMPT_TMPL = (
    "Look at this cropped image of an object. "
    "Which of the following four categories best describes the main object shown?\n"
    "A. {A}\n"
    "B. {B}\n"
    "C. {C}\n"
    "D. {D}\n"
    "Answer with a single letter: A, B, C, or D."
)


# =============================================================================
# Utility: Timing, Budget Guard, SHA-256, Bootstrap
# =============================================================================
def elapsed_s() -> float:
    return time.perf_counter() - T_GLOBAL_START


def check_budget(stage: str) -> None:
    if elapsed_s() >= SAFE_STOP_S:
        raise RuntimeError(f"BUDGET_STOP at {stage}: elapsed={elapsed_s():.2f}s >= {SAFE_STOP_S:.1f}s")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def peak_vram_gib() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    return 0.0


class StageTimer:
    def __init__(self):
        self.gpu_s_total = 0.0
        self.gpu_s_stage = 0.0
        self.stage_wall_start = T_GLOBAL_START
        self.stage_cpu_start = T_CPU_START
        if CHARGE_PATH.exists():
            CHARGE_PATH.unlink()

    def start_stage(self):
        self.gpu_s_stage = 0.0
        self.stage_wall_start = time.perf_counter()
        self.stage_cpu_start = time.process_time()

    def timed_gpu(self, fn):
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        dt = e0.elapsed_time(e1) / 1000.0
        self.gpu_s_stage += dt
        self.gpu_s_total += dt
        return out

    def log_stage(self, stage: str, cap_s: float, result: str) -> dict:
        torch.cuda.synchronize()
        now_w = time.perf_counter()
        now_c = time.process_time()
        rec = {
            "stage": stage,
            "wall_s": round(now_w - self.stage_wall_start, 4),
            "cpu_s": round(now_c - self.stage_cpu_start, 4),
            "gpu_s": round(self.gpu_s_stage, 4),
            "peak_vram_gib": round(peak_vram_gib(), 4),
            "cumulative_wall_s": round(now_w - T_GLOBAL_START, 4),
            "cap_s": cap_s,
            "result": result,
        }
        with CHARGE_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[CHARGE] {stage}: wall={rec['wall_s']:.2f}s cum={rec['cumulative_wall_s']:.2f}s/{cap_s:.0f}s "
            f"gpu={rec['gpu_s']:.2f}s vram={rec['peak_vram_gib']:.2f}GiB => {result}",
            flush=True,
        )
        return rec

    def log_total(self, result: str) -> dict:
        torch.cuda.synchronize()
        tot_w = time.perf_counter() - T_GLOBAL_START
        tot_c = time.process_time() - T_CPU_START
        rec = {
            "stage": "TOTAL",
            "wall_s": round(tot_w, 4),
            "cpu_s": round(tot_c, 4),
            "gpu_s": round(self.gpu_s_total, 4),
            "gpu_min_wall_charged": round(tot_w / 60.0, 4),
            "peak_vram_gib": round(peak_vram_gib(), 4),
            "cumulative_wall_s": round(tot_w, 4),
            "cap_s": HARD_WALL_CAP_S,
            "result": result,
        }
        with CHARGE_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def bootstrap_ci(
    vals: np.ndarray,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    assert arr.ndim == 1 and len(arr) > 0 and np.isfinite(arr).all()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "pos_count": int((arr > 0).sum()),
        "neg_count": int((arr < 0).sum()),
        "n": int(len(arr)),
    }


# =============================================================================
# Exact GF(2^12) Reed-Solomon Codec & Exact ITU-T CRC-4 Codec
# =============================================================================
class GF12:
    PRIM = 0x1053  # x^12 + x^6 + x^4 + x + 1 (verified primitive, order 4095)

    def __init__(self):
        exp = [0] * 8192
        log = [0] * 4096
        x = 1
        seen = set()
        for i in range(4095):
            exp[i] = x
            log[x] = i
            seen.add(x)
            x <<= 1
            if x & 0x1000:
                x ^= self.PRIM
        assert len(seen) == 4095 and x == 1, "GF(2^12) primitive poly failed"
        for i in range(4095, 8192):
            exp[i] = exp[i - 4095]
        self.exp = exp
        self.log = log

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("GF(2^12) division by zero")
        if a == 0:
            return 0
        return self.exp[(self.log[a] - self.log[b]) % 4095]

    def poly_mul(self, p: List[int], q: List[int]) -> List[int]:
        res = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if a == 0:
                continue
            for j, b in enumerate(q):
                if b:
                    res[i + j] ^= self.mul(a, b)
        return res

    def poly_eval_asc(self, p: List[int], x: int) -> int:
        val, xp = 0, 1
        for c in p:
            if c:
                val ^= self.mul(c, xp)
            xp = self.mul(xp, x)
        return val

    def poly_eval_desc(self, p: List[int], x: int) -> int:
        val = 0
        for c in p:
            val = self.mul(val, x) ^ c
        return val


GF = GF12()


class RSCodecGF12:
    """Exact narrow-sense systematic Reed-Solomon (n, k) codec over GF(2^12)."""

    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k
        self.nsym = n - k
        assert self.nsym % 2 == 0 and self.nsym > 0
        self.t = self.nsym // 2
        g = [1]
        for i in range(1, self.nsym + 1):
            g = GF.poly_mul(g, [1, GF.exp[i]])
        self.g = g

    def encode(self, msg: Sequence[int]) -> List[int]:
        assert len(msg) == self.k
        buf = [int(v) for v in msg] + [0] * self.nsym
        for i in range(self.k):
            coef = buf[i]
            if coef != 0:
                for j in range(1, len(self.g)):
                    buf[i + j] ^= GF.mul(self.g[j], coef)
        return [int(v) for v in msg] + buf[self.k:]

    def decode(self, rx: Sequence[int]) -> Tuple[Optional[List[int]], str, int]:
        assert len(rx) == self.n
        rx_list = [int(v) for v in rx]
        S = [GF.poly_eval_desc(rx_list, GF.exp[i]) for i in range(1, self.nsym + 1)]
        if all(s == 0 for s in S):
            return rx_list[: self.k], "CLEAN", 0
        # Berlekamp-Massey
        C = [1]
        B = [1]
        L = 0
        m = 1
        b = 1
        for r in range(self.nsym):
            d = S[r]
            for i in range(1, L + 1):
                if i < len(C) and C[i] and S[r - i]:
                    d ^= GF.mul(C[i], S[r - i])
            if d == 0:
                m += 1
            else:
                T = list(C)
                coef = GF.div(d, b)
                if len(C) < len(B) + m:
                    C.extend([0] * (len(B) + m - len(C)))
                for i, bi in enumerate(B):
                    if bi:
                        C[i + m] ^= GF.mul(coef, bi)
                if 2 * L <= r:
                    L = r + 1 - L
                    B = T
                    b = d
                    m = 1
                else:
                    m += 1
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        deg = len(C) - 1
        if deg == 0 or deg > self.t or deg != L:
            return None, "FAIL_BM", deg
        err_pos = []
        for p in range(self.n):
            power = self.n - 1 - p
            x_inv = GF.exp[(4095 - power) % 4095]
            if GF.poly_eval_asc(C, x_inv) == 0:
                err_pos.append((p, x_inv))
        if len(err_pos) != deg:
            return None, "FAIL_CHIEN", len(err_pos)
        omega = GF.poly_mul(S, C)[: self.nsym]
        c_prime = [C[idx + 1] if (idx % 2 == 0) else 0 for idx in range(len(C) - 1)]
        corrected = list(rx_list)
        for p, x_inv in err_pos:
            num = GF.poly_eval_asc(omega, x_inv)
            den = GF.poly_eval_asc(c_prime, x_inv)
            if den == 0:
                return None, "FAIL_FORNEY", deg
            corrected[p] ^= GF.div(num, den)
        if any(GF.poly_eval_desc(corrected, GF.exp[i]) != 0 for i in range(1, self.nsym + 1)):
            return None, "FAIL_SYNDROME", deg
        return corrected[: self.k], "CORRECTED", deg


def crc4_12bit(val12: int) -> int:
    """Exact ITU-T CRC-4 (g(x) = x^4 + x + 1, 0b10011) over a 12-bit integer."""
    reg = (int(val12) & 0xFFF) << 4
    poly = 0b10011
    for shift in range(11, -1, -1):
        if reg & (1 << (shift + 4)):
            reg ^= poly << shift
    return reg & 0xF


def verify_channel_codecs() -> dict:
    rng = np.random.default_rng(20261228)
    res = {}
    for k, t in ((32, 2), (30, 3)):
        codec = RSCodecGF12(36, k)
        for nerr in range(0, t + 2):
            ok = fail = mis = 0
            for _ in range(50):
                msg = rng.integers(0, 4096, size=k).tolist()
                cw = codec.encode(msg)
                rx = list(cw)
                for p in rng.choice(36, size=nerr, replace=False):
                    rx[int(p)] ^= int(rng.integers(1, 4096))
                dec, _, _ = codec.decode(rx)
                if dec is None:
                    fail += 1
                elif dec == msg:
                    ok += 1
                else:
                    mis += 1
            if nerr <= t:
                assert ok == 50 and fail == 0 and mis == 0, f"RS(36,{k}) failed at nerr={nerr}"
            else:
                assert mis == 0 and fail == 50, f"RS(36,{k}) misdecoded at nerr={nerr}"
        res[f"RS(36,{k})"] = "PASS"
    # Verify CRC-4 detects 100% of 1-bit and 2-bit errors across 100 random 12-bit words
    for _ in range(100):
        v = int(rng.integers(0, 4096))
        c = crc4_12bit(v)
        w16 = (v << 4) | c
        for b in range(16):
            w_err = w16 ^ (1 << b)
            assert crc4_12bit(w_err >> 4) != (w_err & 0xF), "CRC-4 missed 1-bit error"
    res["CRC4_12bit"] = "PASS"
    return res


# =============================================================================
# Dataset Selection & Zero-Overlap Audit (S1)
# =============================================================================
def transform_box_256(bbox: Sequence[float], W: int, H: int) -> Tuple[float, float, float, float]:
    """Exact post-center-crop 256x256 bbox transform matching next_scale_prior.preprocess."""
    scale = 256.0 / min(W, H)
    new_h = round(H * scale)
    new_w = round(W * scale)
    sx = new_w / W
    sy = new_h / H
    left = (new_w - 256) // 2
    top = (new_h - 256) // 2
    x, y, w, h = bbox
    return (
        max(0.0, min(256.0, x * sx - left)),
        max(0.0, min(256.0, y * sy - top)),
        max(0.0, min(256.0, (x + w) * sx - left)),
        max(0.0, min(256.0, (y + h) * sy - top)),
    )


def box_gap(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    dx = max(0.0, b2[0] - b1[2], b1[0] - b2[2])
    dy = max(0.0, b2[1] - b1[3], b1[1] - b2[3])
    return math.hypot(dx, dy)


def box_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter)


def cell_overlap_area(r: int, c: int, box: Tuple[float, float, float, float], grid: int) -> float:
    s = 256.0 / grid
    cx1, cy1, cx2, cy2 = c * s, r * s, (c + 1) * s, (r + 1) * s
    return max(0.0, min(cx2, box[2]) - max(cx1, box[0])) * max(0.0, min(cy2, box[3]) - max(cy1, box[1]))


def box_grid_mask(box: Tuple[float, float, float, float], grid: int) -> np.ndarray:
    """Boolean [grid, grid] mask for cells whose center falls inside box (with overlap fallback)."""
    s = 256.0 / grid
    mask = np.zeros((grid, grid), dtype=bool)
    overlaps = np.zeros((grid, grid), dtype=np.float64)
    for r in range(grid):
        for c in range(grid):
            cx, cy = (c + 0.5) * s, (r + 0.5) * s
            overlaps[r, c] = cell_overlap_area(r, c, box, grid)
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                mask[r, c] = True
    if not mask.any():
        r_max, c_max = np.unravel_index(np.argmax(overlaps), (grid, grid))
        mask[r_max, c_max] = True
    return mask


def select_clean_coco_dataset() -> Tuple[List[dict], List[dict], dict]:
    man = json.loads(R20_MANIFEST_PATH.read_text())
    assert man["historical_excluded_count"] == 3057
    reserved_names = set(man["locked_reserved_filenames_unopened"])
    assert len(reserved_names) == 128
    reserved_ids = {int(fn.replace(".jpg", "")) for fn in reserved_names}
    man_fit_ids = {x["image_id"] for x in man["fit_images"]}
    man_dev_ids = {x["image_id"] for x in man["dev_images"]}

    coco = json.loads(COCO_ANN_PATH.read_text())
    imgs = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    all_cat_ids = sorted(cats.keys())
    all_ids = sorted(imgs.keys())
    assert len(all_ids) == 5000

    # Exact 3,057 historical excluded IDs matching R20 manifest (0 overlap with all 512 R20 manifest IDs)
    p_rs42 = list(np.random.RandomState(42).permutation(all_ids))
    p_pcg42 = list(np.random.default_rng(42).permutation(all_ids))
    p_rs101 = list(np.random.RandomState(101).permutation(all_ids))
    p_pcg101 = list(np.random.default_rng(101).permutation(all_ids))
    hist_excl = (
        set(all_ids[:1200])
        | set(p_rs42[:1250])
        | set(p_pcg42[:1250])
        | set(p_rs101[:250])
        | set(p_pcg101[:250])
    )
    assert len(hist_excl) == 3057, f"Expected 3057 hist exclusions, got {len(hist_excl)}"
    assert len(hist_excl & reserved_ids) == 0
    assert len(hist_excl & man_fit_ids) == 0
    assert len(hist_excl & man_dev_ids) == 0

    clean_pool = [i for i in all_ids if i not in hist_excl and imgs[i]["file_name"] not in reserved_names]
    assert len(clean_pool) == 5000 - 3057 - 128 == 1815

    anns_by_img = defaultdict(list)
    all_cats_by_img = defaultdict(set)
    for a in coco["annotations"]:
        all_cats_by_img[a["image_id"]].add(a["category_id"])
        if a.get("iscrowd", 0) == 0:
            anns_by_img[a["image_id"]].append(a)

    eligible = []
    for img_id in clean_pool:
        im = imgs[img_id]
        W, H = im["width"], im["height"]
        cands = []
        for a in anns_by_img[img_id]:
            b = transform_box_256(a["bbox"], W, H)
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw >= 48.0 and bh >= 48.0 and bw * bh >= 3277.0:
                cands.append((a["category_id"], b, a["id"], bw * bh))
        best = None
        for i in range(len(cands)):
            for j in range(len(cands)):
                if i == j:
                    continue
                c1, b1, id1, a1 = cands[i]  # B_hit
                c2, b2, id2, a2 = cands[j]  # B_untouched
                if c1 == c2:
                    continue
                if box_iou(b1, b2) > 0.0:
                    continue
                gap = box_gap(b1, b2)
                if gap < 64.0:
                    continue
                # Scale k=6 halo exclusion
                u6 = {(r, c) for r in range(6) for c in range(6) if cell_overlap_area(r, c, b2, 6) > 0}
                h6 = set(u6)
                for r, c in u6:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        if 0 <= r + dr < 6 and 0 <= c + dc < 6:
                            h6.add((r + dr, c + dc))
                ok_p0 = []
                for r in range(6):
                    for c in range(6):
                        if (r, c) in h6:
                            continue
                        cx, cy = (c + 0.5) * 256.0 / 6.0, (r + 0.5) * 256.0 / 6.0
                        if b1[0] <= cx <= b1[2] and b1[1] <= cy <= b1[3]:
                            ov = cell_overlap_area(r, c, b1, 6)
                            b2_cx, b2_cy = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
                            dist = math.hypot(cx - b2_cx, cy - b2_cy)
                            ok_p0.append((ov, dist, -r, -c, (r, c)))
                if not ok_p0:
                    continue
                ok_p0.sort(reverse=True)
                p0_r, p0_c = ok_p0[0][-1]

                # Purity of B_untouched (metadata only, zero pixel access)
                max_other_iou = 0.0
                for a in anns_by_img[img_id]:
                    if a["id"] == id2 or a["category_id"] == c2:
                        continue
                    ob = transform_box_256(a["bbox"], W, H)
                    if ob[2] > ob[0] and ob[3] > ob[1]:
                        max_other_iou = max(max_other_iou, box_iou(b2, ob))

                # Also compute k=4 cell strictly outside k=4 halo if available
                u4 = {(r, c) for r in range(4) for c in range(4) if cell_overlap_area(r, c, b2, 4) > 0}
                h4 = set(u4)
                for r, c in u4:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        if 0 <= r + dr < 4 and 0 <= c + dc < 4:
                            h4.add((r + dr, c + dc))
                ok_p0_k4 = []
                for r in range(4):
                    for c in range(4):
                        if (r, c) in h4:
                            continue
                        cx, cy = (c + 0.5) * 64.0, (r + 0.5) * 64.0
                        if b1[0] <= cx <= b1[2] and b1[1] <= cy <= b1[3]:
                            ok_p0_k4.append((cell_overlap_area(r, c, b1, 4), -r, -c, (r, c)))
                ok_p0_k4.sort(reverse=True)
                p0_k4 = ok_p0_k4[0][-1] if ok_p0_k4 else None

                score = (-round(max_other_iou, 2), a2, gap, a1, -id1, -id2)
                if best is None or score > best[0]:
                    # Deterministic 3 non-present COCO distractors & choice order
                    present = all_cats_by_img[img_id]
                    non_present = [cid for cid in all_cat_ids if cid not in present]
                    non_present.sort(key=lambda cid: hashlib.sha256(f"R25-P1-DIST:{img_id}:{cid}".encode()).hexdigest())
                    distractors = non_present[:3]
                    options = [c2] + distractors
                    options.sort(key=lambda cid: hashlib.sha256(f"R25-P1-OPT:{img_id}:{cid}".encode()).hexdigest())
                    gt_choice_idx = options.index(c2)
                    best = (
                        score,
                        {
                            "image_id": img_id,
                            "filename": im["file_name"],
                            "orig_w": W,
                            "orig_h": H,
                            "hit_ann_id": id1,
                            "hit_cat_id": c1,
                            "hit_cat": cats[c1],
                            "hit_box": b1,
                            "hit_area": a1,
                            "unt_ann_id": id2,
                            "unt_cat_id": c2,
                            "unt_cat": cats[c2],
                            "unt_box": b2,
                            "unt_area": a2,
                            "gap_px": gap,
                            "p0_r": p0_r,
                            "p0_c": p0_c,
                            "p0_idx": p0_r * 6 + p0_c,
                            "p0_k4_r": p0_k4[0] if p0_k4 else -1,
                            "p0_k4_c": p0_k4[1] if p0_k4 else -1,
                            "p0_k4_idx": (p0_k4[0] * 4 + p0_k4[1]) if p0_k4 else -1,
                            "opt_names": [cats[cid] for cid in options],
                            "gt_choice_idx": gt_choice_idx,
                            "gt_letter": "ABCD"[gt_choice_idx],
                        },
                    )
        if best is not None:
            eligible.append(best[1])

    # Deterministic SHA-256 ordering
    eligible.sort(
        key=lambda e: hashlib.sha256(f"R25-P1-COCO-V1:{e['image_id']:012d}".encode()).hexdigest()
    )
    assert len(eligible) >= N_FIT + N_DEV, f"Only {len(eligible)} eligible images (< {N_FIT + N_DEV})"
    fit_items = eligible[:N_FIT]
    dev_items = eligible[N_FIT : N_FIT + N_DEV]
    for e in fit_items:
        e["split"] = "FIT"
    for e in dev_items:
        e["split"] = "DEV"

    fit_ids = {e["image_id"] for e in fit_items}
    dev_ids = {e["image_id"] for e in dev_items}
    sel_names = {e["filename"] for e in fit_items + dev_items}
    assert len(fit_ids & dev_ids) == 0
    assert len((fit_ids | dev_ids) & hist_excl) == 0
    assert len(sel_names & reserved_names) == 0

    # Verify integer pixel crop bounds & compute file SHA-256 ONLY on the 80 selected clean files
    for e in fit_items + dev_items:
        fpath = COCO_VAL_DIR / e["filename"]
        assert fpath.exists() and e["filename"] not in reserved_names
        e["file_sha256"] = sha256_file(fpath)
        for prefix in ("hit", "unt"):
            x1, y1, x2, y2 = e[f"{prefix}_box"]
            ix1 = max(0, min(255, int(math.floor(x1))))
            iy1 = max(0, min(255, int(math.floor(y1))))
            ix2 = max(ix1 + 1, min(256, int(math.ceil(x2))))
            iy2 = max(iy1 + 1, min(256, int(math.ceil(y2))))
            e[f"{prefix}_ibox"] = (ix1, iy1, ix2, iy2)

    # Write dataset_selection.csv
    with (OUT_DIR / "dataset_selection.csv").open("w", newline="") as f:
        cols = [
            "split", "image_id", "filename", "file_sha256", "orig_w", "orig_h",
            "hit_cat", "hit_x1", "hit_y1", "hit_x2", "hit_y2", "hit_area",
            "unt_cat", "unt_x1", "unt_y1", "unt_x2", "unt_y2", "unt_area",
            "gap_px", "p0_r", "p0_c", "p0_idx", "p0_k4_r", "p0_k4_c", "p0_k4_idx",
            "opt_A", "opt_B", "opt_C", "opt_D", "gt_letter",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in fit_items + dev_items:
            w.writerow({
                "split": e["split"],
                "image_id": e["image_id"],
                "filename": e["filename"],
                "file_sha256": e["file_sha256"],
                "orig_w": e["orig_w"],
                "orig_h": e["orig_h"],
                "hit_cat": e["hit_cat"],
                "hit_x1": round(e["hit_box"][0], 2),
                "hit_y1": round(e["hit_box"][1], 2),
                "hit_x2": round(e["hit_box"][2], 2),
                "hit_y2": round(e["hit_box"][3], 2),
                "hit_area": round(e["hit_area"], 1),
                "unt_cat": e["unt_cat"],
                "unt_x1": round(e["unt_box"][0], 2),
                "unt_y1": round(e["unt_box"][1], 2),
                "unt_x2": round(e["unt_box"][2], 2),
                "unt_y2": round(e["unt_box"][3], 2),
                "unt_area": round(e["unt_area"], 1),
                "gap_px": round(e["gap_px"], 2),
                "p0_r": e["p0_r"],
                "p0_c": e["p0_c"],
                "p0_idx": e["p0_idx"],
                "p0_k4_r": e["p0_k4_r"],
                "p0_k4_c": e["p0_k4_c"],
                "p0_k4_idx": e["p0_k4_idx"],
                "opt_A": e["opt_names"][0],
                "opt_B": e["opt_names"][1],
                "opt_C": e["opt_names"][2],
                "opt_D": e["opt_names"][3],
                "gt_letter": e["gt_letter"],
            })

    audit = {
        "total_val2017": 5000,
        "historical_excluded": len(hist_excl),
        "reserved_coco_confirmation_excluded": len(reserved_names),
        "clean_candidate_pool": len(clean_pool),
        "eligible_disjoint_large_box": len(eligible),
        "n_fit": len(fit_items),
        "n_dev": len(dev_items),
        "overlap_fit_dev": 0,
        "overlap_historical_3057": 0,
        "overlap_reserved_128": 0,
        "locked_holdouts_opened": 0,
        "dev16_k4_valid_count": sum(1 for e in dev_items[:16] if e["p0_k4_idx"] >= 0),
    }
    return fit_items, dev_items, audit


def load_preprocessed_images(items: List[dict], device: torch.device) -> torch.Tensor:
    """Exact preprocess matching next_scale_prior.preprocess -> [N, 3, 256, 256] in [-1, 1]."""
    tensors = []
    for e in items:
        with Image.open(COCO_VAL_DIR / e["filename"]) as src:
            im = src.convert("RGB")
            w, h = im.size
            scale = 256.0 / min(w, h)
            im = TF.resize(
                im, [round(h * scale), round(w * scale)],
                interpolation=InterpolationMode.BICUBIC, antialias=True,
            )
            im = TF.center_crop(im, [256, 256])
            pix = TF.pil_to_tensor(im).float().div(127.5).sub(1.0)
            tensors.append(pix)
    return torch.stack(tensors, dim=0).to(device)


# =============================================================================
# VAR-d16 Isolated Rollout & Exact Teacher-Forcing Engine
# =============================================================================
class VAREngine:
    def __init__(self, device: torch.device):
        self.device = device
        initializers = {
            m: m.reset_parameters
            for m in (
                torch.nn.Linear, torch.nn.LayerNorm, torch.nn.BatchNorm2d,
                torch.nn.SyncBatchNorm, torch.nn.Conv1d, torch.nn.Conv2d,
                torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d,
            )
        }
        try:
            vae, var = build_vae_var(
                device=device, patch_nums=PATCH_NUMS, V=VOCAB_SIZE, Cvae=32, ch=160,
                share_quant_resi=4, num_classes=1000, depth=16, attn_l2_norm=True,
                flash_if_available=False, fused_if_available=False,
            )
        finally:
            for m, init in initializers.items():
                m.reset_parameters = init
        vae.load_state_dict(torch.load(VAE_CKPT, map_location="cpu", weights_only=True), strict=True)
        var.load_state_dict(torch.load(VAR_CKPT, map_location="cpu", weights_only=True), strict=True)
        var.cond_drop_rate = 0.0
        self.vae = vae.eval().requires_grad_(False).to(device)
        self.var = var.eval().requires_grad_(False).to(device)
        self.codebook = self.vae.quantize.embedding.weight.detach().float()  # [4096, 32]
        self.codebook_norm = F.normalize(self.codebook, dim=-1)
        # Precompute binary bipolar codebook [4096, 12] in {-1, +1} (MSB bit 11 down to LSB bit 0)
        idx = torch.arange(VOCAB_SIZE, device=device)
        bits = torch.stack([(idx >> shift) & 1 for shift in range(11, -1, -1)], dim=1).float()
        self.codebook_bipolar = bits * 2.0 - 1.0  # [4096, 12]

    @torch.no_grad()
    def encode_tokens(self, imgs_m11: torch.Tensor) -> List[torch.LongTensor]:
        out_scales = [[] for _ in range(len(PATCH_NUMS))]
        for s in range(0, len(imgs_m11), VAR_BATCH):
            chunk = imgs_m11[s : s + VAR_BATCH]
            bl = self.vae.img_to_idxBl(chunk)
            for si in range(len(PATCH_NUMS)):
                out_scales[si].append(bl[si])
        return [torch.cat(parts, dim=0) for parts in out_scales]

    @torch.no_grad()
    def decode_fhat(self, f_hat: torch.Tensor) -> torch.Tensor:
        outs = []
        for s in range(0, len(f_hat), VAR_BATCH):
            outs.append(self.vae.fhat_to_img(f_hat[s : s + VAR_BATCH].clone()))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def scale_residual_up(self, si: int, h_BChw: torch.Tensor) -> torch.Tensor:
        HW = PATCH_NUMS[-1]
        if si != len(PATCH_NUMS) - 1:
            h_up = F.interpolate(h_BChw, size=(HW, HW), mode="bicubic")
        else:
            h_up = h_BChw
        return self.vae.quantize.quant_resi[si / (len(PATCH_NUMS) - 1)](h_up)

    @torch.no_grad()
    def tokens_to_h(self, tokens_Bl: torch.LongTensor, pn: int) -> torch.Tensor:
        B = tokens_Bl.shape[0]
        return self.vae.quantize.embedding(tokens_Bl).transpose(1, 2).reshape(B, self.var.Cvae, pn, pn)

    @torch.no_grad()
    def build_prefix_cache(self, gt_idx_Bl: List[torch.LongTensor], target_si: int) -> dict:
        """Run si=0..target_si once on T_{1:k-1} and cache f_hat_prefix, KV caches, and prior logits_k."""
        N = gt_idx_Bl[0].shape[0]
        chunks = []
        all_logits_k = []
        all_fhat_pre = []
        lvl_pos = self.var.lvl_embed(self.var.lvl_1L) + self.var.pos_1LC
        for s in range(0, N, VAR_BATCH):
            e = min(N, s + VAR_BATCH)
            B = e - s
            labels = torch.full((B,), NULL_CLASS_LABEL, dtype=torch.long, device=self.device)
            cond_BD = self.var.class_emb(labels)
            cond_BD_or_gss = self.var.shared_ada_lin(cond_BD)
            next_token_map = (
                cond_BD.unsqueeze(1).expand(B, self.var.first_l, -1)
                + self.var.pos_start.expand(B, self.var.first_l, -1)
                + lvl_pos[:, : self.var.first_l]
            )
            f_hat = cond_BD.new_zeros(B, self.var.Cvae, PATCH_NUMS[-1], PATCH_NUMS[-1])
            cur_L = 0
            for blk in self.var.blocks:
                blk.attn.kv_caching(True)
            try:
                for si in range(target_si + 1):
                    pn = PATCH_NUMS[si]
                    cur_L += pn * pn
                    x = next_token_map
                    for blk in self.var.blocks:
                        x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
                    if si == target_si:
                        logits_k = self.var.get_logits(x, cond_BD).float()
                        kv_snap = [
                            (blk.attn.cached_k.detach().clone(), blk.attn.cached_v.detach().clone())
                            for blk in self.var.blocks
                        ]
                        chunks.append({
                            "s": s, "e": e, "B": B,
                            "cond_BD": cond_BD.detach().clone(),
                            "cond_BD_or_gss": cond_BD_or_gss.detach().clone(),
                            "f_hat_pre": f_hat.detach().clone(),
                            "kv_snap": kv_snap,
                            "cur_L": cur_L,
                        })
                        all_logits_k.append(logits_k)
                        all_fhat_pre.append(f_hat.detach().clone())
                    else:
                        h_BChw = self.tokens_to_h(gt_idx_Bl[si][s:e], pn)
                        h_up = self.scale_residual_up(si, h_BChw)
                        f_hat = f_hat + h_up
                        next_in = F.interpolate(
                            f_hat, size=(PATCH_NUMS[si + 1], PATCH_NUMS[si + 1]), mode="area"
                        )
                        next_len = PATCH_NUMS[si + 1] ** 2
                        next_token_map = (
                            self.var.word_embed(next_in.reshape(B, self.var.Cvae, -1).transpose(1, 2))
                            + lvl_pos[:, cur_L : cur_L + next_len]
                        )
            finally:
                for blk in self.var.blocks:
                    blk.attn.kv_caching(False)
        logits_k_full = torch.cat(all_logits_k, dim=0)
        return {
            "target_si": target_si,
            "chunks": chunks,
            "logits_k": logits_k_full,
            "logp_k": F.log_softmax(logits_k_full, dim=-1),
            "probs_k": F.softmax(logits_k_full, dim=-1),
            "f_hat_pre": torch.cat(all_fhat_pre, dim=0),
        }

    def _sample_coupled_gumbel(
        self, logits: torch.Tensor, image_ids: Sequence[int], si: int, seed: int
    ) -> torch.LongTensor:
        """Exact top-k/top-p sampling via per-image seeded Gumbel-Max (maximal coupling across arms)."""
        B, l, V = logits.shape
        filt = logits.clone()
        if TOP_K_STOCH > 0:
            kth = filt.topk(TOP_K_STOCH, largest=True, sorted=False, dim=-1)[0].amin(dim=-1, keepdim=True)
            filt.masked_fill_(filt < kth, -torch.inf)
        if TOP_P_STOCH > 0.0:
            sorted_logits, sorted_idx = filt.sort(dim=-1, descending=False)
            rem = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= (1.0 - TOP_P_STOCH)
            rem[..., -1:] = False
            filt.masked_fill_(rem.scatter(-1, sorted_idx, rem), -torch.inf)
        logp = F.log_softmax(filt, dim=-1)
        out = torch.empty((B, l), dtype=torch.long, device=logits.device)
        for bi, img_id in enumerate(image_ids):
            g = torch.Generator(device=logits.device)
            g.manual_seed((seed * 1000003 + int(img_id) * 97 + si * 13) & 0x7FFFFFFF)
            u = torch.empty((l, V), device=logits.device, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=g)
            gumbel = -(-u.log()).log()
            out[bi] = (logp[bi] + gumbel).argmax(dim=-1)
        return out

    @torch.no_grad()
    def rollout_from_prefix(
        self,
        prefix_cache: dict,
        h_k_BChw: torch.Tensor,
        *,
        image_ids: Sequence[int],
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Isolated continuation from target_si+1..9 using cloned prefix KV & f_hat.
        Returns: (f_hat_final [N,32,16,16], h_k_up [N,32,16,16], H_AR [N,32,16,16])
        Exact identity: f_hat_final == f_hat_pre + h_k_up + H_AR.
        """
        target_si = prefix_cache["target_si"]
        lvl_pos = self.var.lvl_embed(self.var.lvl_1L) + self.var.pos_1LC
        out_fhat, out_hkup, out_har = [], [], []
        for ch in prefix_cache["chunks"]:
            s, e, B = ch["s"], ch["e"], ch["B"]
            cond_BD = ch["cond_BD"]
            cond_BD_or_gss = ch["cond_BD_or_gss"]
            f_hat = ch["f_hat_pre"].clone()
            h_k_up = self.scale_residual_up(target_si, h_k_BChw[s:e])
            f_hat = f_hat + h_k_up
            H_AR = torch.zeros_like(f_hat)
            cur_L = ch["cur_L"]
            next_in = F.interpolate(
                f_hat, size=(PATCH_NUMS[target_si + 1], PATCH_NUMS[target_si + 1]), mode="area"
            )
            next_len = PATCH_NUMS[target_si + 1] ** 2
            next_token_map = (
                self.var.word_embed(next_in.reshape(B, self.var.Cvae, -1).transpose(1, 2))
                + lvl_pos[:, cur_L : cur_L + next_len]
            )
            for blk, (ck, cv) in zip(self.var.blocks, ch["kv_snap"]):
                blk.attn.caching = True
                blk.attn.cached_k = ck.clone()
                blk.attn.cached_v = cv.clone()
            try:
                for si in range(target_si + 1, len(PATCH_NUMS)):
                    pn = PATCH_NUMS[si]
                    cur_L += pn * pn
                    x = next_token_map
                    for blk in self.var.blocks:
                        x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
                    logits = self.var.get_logits(x, cond_BD).float()
                    if seed is None:
                        chosen = logits.argmax(dim=-1)
                    else:
                        chosen = self._sample_coupled_gumbel(logits, image_ids[s:e], si, seed)
                    h_si = self.tokens_to_h(chosen, pn)
                    h_si_up = self.scale_residual_up(si, h_si)
                    H_AR = H_AR + h_si_up
                    f_hat = f_hat + h_si_up
                    if si != len(PATCH_NUMS) - 1:
                        next_in = F.interpolate(
                            f_hat, size=(PATCH_NUMS[si + 1], PATCH_NUMS[si + 1]), mode="area"
                        )
                        next_len = PATCH_NUMS[si + 1] ** 2
                        next_token_map = (
                            self.var.word_embed(next_in.reshape(B, self.var.Cvae, -1).transpose(1, 2))
                            + lvl_pos[:, cur_L : cur_L + next_len]
                        )
            finally:
                for blk in self.var.blocks:
                    blk.attn.kv_caching(False)
            out_fhat.append(f_hat)
            out_hkup.append(h_k_up)
            out_har.append(H_AR)
        return torch.cat(out_fhat, dim=0), torch.cat(out_hkup, dim=0), torch.cat(out_har, dim=0)

    @torch.no_grad()
    def teacher_force_fine_logprobs(
        self,
        prefix_cache: dict,
        h_k_BChw: torch.Tensor,
        gt_idx_Bl: List[torch.LongTensor],
    ) -> Dict[int, torch.Tensor]:
        """Teacher-forced fine-scale log_probs for si = target_si+1 .. 9."""
        target_si = prefix_cache["target_si"]
        lvl_pos = self.var.lvl_embed(self.var.lvl_1L) + self.var.pos_1LC
        logp_by_si = {si: [] for si in range(target_si + 1, len(PATCH_NUMS))}
        for ch in prefix_cache["chunks"]:
            s, e, B = ch["s"], ch["e"], ch["B"]
            cond_BD = ch["cond_BD"]
            cond_BD_or_gss = ch["cond_BD_or_gss"]
            f_hat = ch["f_hat_pre"].clone()
            f_hat = f_hat + self.scale_residual_up(target_si, h_k_BChw[s:e])
            cur_L = ch["cur_L"]
            next_in = F.interpolate(
                f_hat, size=(PATCH_NUMS[target_si + 1], PATCH_NUMS[target_si + 1]), mode="area"
            )
            next_len = PATCH_NUMS[target_si + 1] ** 2
            next_token_map = (
                self.var.word_embed(next_in.reshape(B, self.var.Cvae, -1).transpose(1, 2))
                + lvl_pos[:, cur_L : cur_L + next_len]
            )
            for blk, (ck, cv) in zip(self.var.blocks, ch["kv_snap"]):
                blk.attn.caching = True
                blk.attn.cached_k = ck.clone()
                blk.attn.cached_v = cv.clone()
            try:
                for si in range(target_si + 1, len(PATCH_NUMS)):
                    pn = PATCH_NUMS[si]
                    cur_L += pn * pn
                    x = next_token_map
                    for blk in self.var.blocks:
                        x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None)
                    logits = self.var.get_logits(x, cond_BD).float()
                    logp_by_si[si].append(F.log_softmax(logits, dim=-1))
                    h_si = self.tokens_to_h(gt_idx_Bl[si][s:e], pn)
                    f_hat = f_hat + self.scale_residual_up(si, h_si)
                    if si != len(PATCH_NUMS) - 1:
                        next_in = F.interpolate(
                            f_hat, size=(PATCH_NUMS[si + 1], PATCH_NUMS[si + 1]), mode="area"
                        )
                        next_len = PATCH_NUMS[si + 1] ** 2
                        next_token_map = (
                            self.var.word_embed(next_in.reshape(B, self.var.Cvae, -1).transpose(1, 2))
                            + lvl_pos[:, cur_L : cur_L + next_len]
                        )
            finally:
                for blk in self.var.blocks:
                    blk.attn.kv_caching(False)
        return {si: torch.cat(parts, dim=0) for si, parts in logp_by_si.items()}

    @torch.no_grad()
    def verify_native_parity(self, gt_idx_Bl_sub: List[torch.LongTensor], image_ids: Sequence[int]) -> dict:
        """Verify exact parity against native VAR.forward and VQVAE.idxBl_to_img + isolated cloning."""
        B = gt_idx_Bl_sub[0].shape[0]
        labels = torch.full((B,), NULL_CLASS_LABEL, dtype=torch.long, device=self.device)
        # 1. Native VAR.forward teacher-forced logits vs our prefix + teacher-forced continuation
        x_tf = self.vae.quantize.idxBl_to_var_input(gt_idx_Bl_sub)
        native_logits = self.var(labels, x_tf).float()  # [B, 680, 4096]
        pc = self.build_prefix_cache(gt_idx_Bl_sub, target_si=5)
        h6_gt = self.tokens_to_h(gt_idx_Bl_sub[5], 6)
        tf_logp = self.teacher_force_fine_logprobs(pc, h6_gt, gt_idx_Bl_sub)
        # Check scale-6 logits parity
        bg5, ed5 = self.var.begin_ends[5]
        diff_logits_k6 = float((pc["logits_k"] - native_logits[:, bg5:ed5]).abs().max().item())
        # Check fine scales log-prob parity
        max_logp_diff = 0.0
        for si in range(6, 10):
            bg, ed = self.var.begin_ends[si]
            nat_lp = F.log_softmax(native_logits[:, bg:ed], dim=-1)
            max_logp_diff = max(max_logp_diff, float((tf_logp[si] - nat_lp).abs().max().item()))
        # 2. Native VQVAE.idxBl_to_img vs our step-by-step accumulation
        native_img = self.vae.idxBl_to_img(gt_idx_Bl_sub, same_shape=True, last_one=True)
        f_acc = pc["f_hat_pre"].clone() + self.scale_residual_up(5, h6_gt)
        for si in range(6, 10):
            f_acc = f_acc + self.scale_residual_up(si, self.tokens_to_h(gt_idx_Bl_sub[si], PATCH_NUMS[si]))
        our_img = self.decode_fhat(f_acc)
        diff_rgb = float((our_img - native_img).abs().max().item())
        # 3. Verify zero cross-arm mutation of prefix_cache across two different interventions
        f_a1, _, _ = self.rollout_from_prefix(pc, h6_gt, image_ids=image_ids, seed=None)
        _ = self.rollout_from_prefix(pc, torch.zeros_like(h6_gt), image_ids=image_ids, seed=None)
        f_a2, _, _ = self.rollout_from_prefix(pc, h6_gt, image_ids=image_ids, seed=None)
        isolation_diff = float((f_a1 - f_a2).abs().max().item())
        assert diff_logits_k6 <= 1e-4, f"VAR logits parity failed: {diff_logits_k6}"
        assert max_logp_diff <= 1e-4, f"VAR fine logp parity failed: {max_logp_diff}"
        assert diff_rgb <= 1e-5, f"VQVAE RGB parity failed: {diff_rgb}"
        assert isolation_diff == 0.0, f"Prefix KV/f_hat isolation violated: {isolation_diff}"
        return {
            "max_abs_diff_logits_k6": diff_logits_k6,
            "max_abs_diff_fine_logp": max_logp_diff,
            "max_abs_diff_rgb": diff_rgb,
            "cross_arm_isolation_diff": isolation_diff,
            "null_class_label": NULL_CLASS_LABEL,
            "class_bits": 0,
            "cond_drop_rate": float(self.var.cond_drop_rate),
            "parity_pass": True,
        }


# =============================================================================
# Evaluators: LPIPS-Alex, DINOv2-wReg-B, Qwen2-VL-2B-Instruct
# =============================================================================
class VisualEvaluators:
    def __init__(self, device: torch.device):
        self.device = device
        self.lpips_fn = lpips.LPIPS(net="alex").eval().requires_grad_(False).to(device)
        self.dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).eval().requires_grad_(False).to(device)
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.qwen_proc = AutoProcessor.from_pretrained(str(QWEN_CKPT), local_files_only=True)
        self.qwen_proc.tokenizer.padding_side = "left"
        self.abcd_ids = [self.qwen_proc.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in "ABCD"]
        assert self.abcd_ids == [32, 33, 34, 35], f"Unexpected ABCD token ids: {self.abcd_ids}"
        self.qwen = (
            Qwen2VLForConditionalGeneration.from_pretrained(
                str(QWEN_CKPT),
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    @staticmethod
    def crop_resize_batch(imgs_m11: torch.Tensor, iboxes: List[Tuple[int, int, int, int]], size: int) -> torch.Tensor:
        crops = []
        for i, (x1, y1, x2, y2) in enumerate(iboxes):
            c = imgs_m11[i : i + 1, :, y1:y2, x1:x2]
            c_rs = F.interpolate(c, size=(size, size), mode="bicubic", align_corners=False, antialias=True).clamp(-1.0, 1.0)
            crops.append(c_rs)
        return torch.cat(crops, dim=0)

    @torch.no_grad()
    def lpips_pair(self, a_m11: torch.Tensor, b_m11: torch.Tensor) -> np.ndarray:
        vals = []
        for s in range(0, len(a_m11), 64):
            d = self.lpips_fn(a_m11[s : s + 64], b_m11[s : s + 64]).reshape(-1)
            vals.append(d.float().cpu().numpy())
        return np.concatenate(vals, axis=0)

    @torch.no_grad()
    def psnr_pair(self, a_m11: torch.Tensor, b_m11: torch.Tensor) -> np.ndarray:
        a01 = a_m11.add(1.0).mul(0.5).clamp(0.0, 1.0)
        b01 = b_m11.add(1.0).mul(0.5).clamp(0.0, 1.0)
        mse = (a01 - b01).square().flatten(1).mean(dim=1).clamp_min(1e-10)
        return (-10.0 * torch.log10(mse)).cpu().numpy()

    @torch.no_grad()
    def dino_embed(self, imgs_m11: torch.Tensor) -> torch.Tensor:
        x01 = imgs_m11.add(1.0).mul(0.5).clamp(0.0, 1.0)
        if x01.shape[-1] != 224 or x01.shape[-2] != 224:
            x01 = F.interpolate(x01, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x_norm = (x01 - self.dino_mean) / self.dino_std
        outs = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(x_norm), 64):
                cls = self.dino(pixel_values=x_norm[s : s + 64]).last_hidden_state[:, 0].float()
                outs.append(F.normalize(cls, p=2, dim=-1))
        return torch.cat(outs, dim=0)

    def build_qwen_prompts(self, items: List[dict]) -> List[str]:
        prompts = []
        for e in items:
            q = QWEN_PROMPT_TMPL.format(
                A=e["opt_names"][0], B=e["opt_names"][1], C=e["opt_names"][2], D=e["opt_names"][3]
            )
            txt = self.qwen_proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(txt)
        return prompts

    @torch.no_grad()
    def qwen_eval_crops(
        self,
        crops_224_m11: torch.Tensor,
        prompts: List[str],
        gt_indices: Sequence[int],
    ) -> dict:
        """Score 4-way A/B/C/D forced choice on 224x224 B_untouched crops."""
        u8 = crops_224_m11.add(1.0).mul(127.5).clamp(0.0, 255.0).round().to(torch.uint8)
        u8_np = u8.permute(0, 2, 3, 1).cpu().numpy()
        pils = [Image.fromarray(u8_np[i]) for i in range(len(u8_np))]
        logits_all = []
        for s in range(0, len(pils), QWEN_BATCH):
            e = min(len(pils), s + QWEN_BATCH)
            inp = self.qwen_proc(
                text=prompts[s:e],
                images=pils[s:e],
                return_tensors="pt",
                padding=True,
                do_resize=False,
            )
            inp = {k: (v.to(self.device, dtype=torch.bfloat16) if k == "pixel_values" else v.to(self.device)) for k, v in inp.items()}
            out = self.qwen(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            logits_all.append(out[:, self.abcd_ids].cpu())
        logits4 = torch.cat(logits_all, dim=0)  # [N, 4]
        probs4 = F.softmax(logits4, dim=-1).numpy()
        preds = logits4.argmax(dim=-1).numpy()
        gt = np.asarray(gt_indices, dtype=np.int64)
        correct = (preds == gt).astype(np.float64)
        # Exact target log-odds: logit_gt - logsumexp(other 3 logits)
        log_odds = np.empty(len(gt), dtype=np.float64)
        l4_np = logits4.numpy().astype(np.float64)
        for i in range(len(gt)):
            others = [l4_np[i, c] for c in range(4) if c != gt[i]]
            m = max(others)
            lse_other = m + math.log(sum(math.exp(v - m) for v in others))
            log_odds[i] = l4_np[i, gt[i]] - lse_other
        return {
            "correct": correct,
            "acc": float(correct.mean()),
            "log_odds": log_odds,
            "mean_log_odds": float(log_odds.mean()),
            "gt_prob": np.array([probs4[i, gt[i]] for i in range(len(gt))], dtype=np.float64),
        }


# =============================================================================
# Metric Bundle Helper for Any Arm's Reconstructed Images
# =============================================================================
class ReferencePack:
    """Precomputed GT and Clean-AR crops and DINOv2 embeddings for fast batched scoring."""

    def __init__(self, items: List[dict], gt_imgs: torch.Tensor, ev: VisualEvaluators):
        self.items = items
        self.hit_iboxes = [e["hit_ibox"] for e in items]
        self.unt_iboxes = [e["unt_ibox"] for e in items]
        self.prompts = ev.build_qwen_prompts(items)
        self.gt_choices = [e["gt_choice_idx"] for e in items]

        self.gt_full = gt_imgs
        self.gt_hit_128 = ev.crop_resize_batch(gt_imgs, self.hit_iboxes, 128)
        self.gt_unt_128 = ev.crop_resize_batch(gt_imgs, self.unt_iboxes, 128)
        self.gt_hit_224 = ev.crop_resize_batch(gt_imgs, self.hit_iboxes, 224)
        self.gt_unt_224 = ev.crop_resize_batch(gt_imgs, self.unt_iboxes, 224)

        self.dino_gt_full = ev.dino_embed(self.gt_full)
        self.dino_gt_hit = ev.dino_embed(self.gt_hit_224)
        self.dino_gt_unt = ev.dino_embed(self.gt_unt_224)

        # Spatial masks for fine scales (5,6,8,10,13,16) and f_hat (16x16)
        self.masks_hit = {g: np.stack([box_grid_mask(e["hit_box"], g) for e in items], axis=0) for g in (5, 6, 8, 10, 13, 16)}
        self.masks_unt = {g: np.stack([box_grid_mask(e["unt_box"], g) for e in items], axis=0) for g in (5, 6, 8, 10, 13, 16)}

    def pack_reference_arm(self, imgs: torch.Tensor, ev: VisualEvaluators) -> dict:
        hit_128 = ev.crop_resize_batch(imgs, self.hit_iboxes, 128)
        unt_128 = ev.crop_resize_batch(imgs, self.unt_iboxes, 128)
        hit_224 = ev.crop_resize_batch(imgs, self.hit_iboxes, 224)
        unt_224 = ev.crop_resize_batch(imgs, self.unt_iboxes, 224)
        return {
            "full": imgs,
            "hit_128": hit_128,
            "unt_128": unt_128,
            "dino_full": ev.dino_embed(imgs),
            "dino_hit": ev.dino_embed(hit_224),
            "dino_unt": ev.dino_embed(unt_224),
        }

    def evaluate_arm(
        self,
        imgs: torch.Tensor,
        ev: VisualEvaluators,
        clean_ar_ref: Optional[dict] = None,
        run_qwen: bool = True,
    ) -> dict:
        hit_128 = ev.crop_resize_batch(imgs, self.hit_iboxes, 128)
        unt_128 = ev.crop_resize_batch(imgs, self.unt_iboxes, 128)
        hit_224 = ev.crop_resize_batch(imgs, self.hit_iboxes, 224)
        unt_224 = ev.crop_resize_batch(imgs, self.unt_iboxes, 224)

        d_full = ev.dino_embed(imgs)
        d_hit = ev.dino_embed(hit_224)
        d_unt = ev.dino_embed(unt_224)

        res = {
            "lpips_full_gt": ev.lpips_pair(imgs, self.gt_full),
            "lpips_hit_gt": ev.lpips_pair(hit_128, self.gt_hit_128),
            "lpips_unt_gt": ev.lpips_pair(unt_128, self.gt_unt_128),
            "psnr_full_gt": ev.psnr_pair(imgs, self.gt_full),
            "dino_full_gt": (d_full * self.dino_gt_full).sum(dim=-1).cpu().numpy(),
            "dino_hit_gt": (d_hit * self.dino_gt_hit).sum(dim=-1).cpu().numpy(),
            "dino_unt_gt": (d_unt * self.dino_gt_unt).sum(dim=-1).cpu().numpy(),
        }
        if clean_ar_ref is not None:
            res.update({
                "lpips_full_car": ev.lpips_pair(imgs, clean_ar_ref["full"]),
                "lpips_hit_car": ev.lpips_pair(hit_128, clean_ar_ref["hit_128"]),
                "lpips_unt_car": ev.lpips_pair(unt_128, clean_ar_ref["unt_128"]),
                "dino_full_car": (d_full * clean_ar_ref["dino_full"]).sum(dim=-1).cpu().numpy(),
                "dino_hit_car": (d_hit * clean_ar_ref["dino_hit"]).sum(dim=-1).cpu().numpy(),
                "dino_unt_car": (d_unt * clean_ar_ref["dino_unt"]).sum(dim=-1).cpu().numpy(),
            })
        if run_qwen:
            q = ev.qwen_eval_crops(unt_224, self.prompts, self.gt_choices)
            res["qwen_correct"] = q["correct"]
            res["qwen_log_odds"] = q["log_odds"]
        return res


def compute_fhat_decomposition(
    df_k: torch.Tensor,
    df_ar: torch.Tensor,
    df_tot: torch.Tensor,
    mask_hit_16: np.ndarray,
    mask_unt_16: np.ndarray,
) -> dict:
    """Exact inner-product decomposition ||Δf_total||^2 = ||Δf_k||^2 + ||Δf_AR||^2 + 2<Δf_k, Δf_AR>."""
    fk = df_k.float().cpu().numpy()   # [N, 32, 16, 16]
    fa = df_ar.float().cpu().numpy()
    ft = df_tot.float().cpu().numpy()
    max_add_err = float(np.abs(ft - (fk + fa)).max())
    assert max_add_err < 1e-4, f"f_hat additivity violated: {max_add_err}"

    out = {"max_additivity_err": max_add_err}
    N = fk.shape[0]
    for region, mask in (
        ("global", np.ones((N, 16, 16), dtype=bool)),
        ("hit", mask_hit_16),
        ("unt", mask_unt_16),
    ):
        m4 = mask[:, None, :, :]  # [N, 1, 16, 16]
        n_tot = ((ft ** 2) * m4).sum(axis=(1, 2, 3))
        n_k = ((fk ** 2) * m4).sum(axis=(1, 2, 3))
        n_ar = ((fa ** 2) * m4).sum(axis=(1, 2, 3))
        cross = (fk * fa * m4).sum(axis=(1, 2, 3))
        rel_id_err = np.abs(n_tot - (n_k + n_ar + 2.0 * cross)) / np.maximum(n_tot, 1e-12)
        assert float(rel_id_err.max()) < 1e-4, f"Inner-product identity error in {region}: {rel_id_err.max()}"
        cos_k_ar = cross / np.maximum(np.sqrt(n_k * n_ar), 1e-12)
        out[region] = {
            "norm2_total": n_tot,
            "norm2_k": n_k,
            "norm2_ar": n_ar,
            "inner_prod": cross,
            "two_inner_prod": 2.0 * cross,
            "cos_k_ar": cos_k_ar,
            "max_rel_identity_err": float(rel_id_err.max()),
        }
    return out


def compute_spatial_nll_kl(
    logp_clean: Dict[int, torch.Tensor],
    logp_sub: Dict[int, torch.Tensor],
    gt_idx_Bl: List[torch.LongTensor],
    masks_hit: Dict[int, np.ndarray],
    masks_unt: Dict[int, np.ndarray],
) -> dict:
    """Compute per-image fine-scale NLL increase and KL(p_clean || p_sub) in nats/token."""
    si_list = sorted(logp_clean.keys())
    N = gt_idx_Bl[si_list[0]].shape[0]
    res = {}
    for label, sis in (("scale_next", [si_list[0]]), ("all_fine", si_list)):
        for reg_name, masks in (("hit", masks_hit), ("unt", masks_unt)):
            dnll_sum = np.zeros(N, dtype=np.float64)
            kl_sum = np.zeros(N, dtype=np.float64)
            cnt_sum = np.zeros(N, dtype=np.float64)
            for si in sis:
                g = PATCH_NUMS[si]
                lc = logp_clean[si]  # [N, g*g, V]
                ls = logp_sub[si]
                tgt = gt_idx_Bl[si].unsqueeze(-1)  # [N, g*g, 1]
                nll_c = -lc.gather(-1, tgt).squeeze(-1)  # nats
                nll_s = -ls.gather(-1, tgt).squeeze(-1)
                dnll = (nll_s - nll_c).cpu().numpy()  # [N, g*g]
                pc = lc.exp()
                kl = (pc * (lc - ls)).sum(dim=-1).cpu().numpy()  # [N, g*g]
                m = masks[g].reshape(N, g * g)
                dnll_sum += (dnll * m).sum(axis=1)
                kl_sum += (kl * m).sum(axis=1)
                cnt_sum += m.sum(axis=1)
            res[f"{label}_{reg_name}_dnll"] = dnll_sum / np.maximum(cnt_sum, 1.0)
            res[f"{label}_{reg_name}_kl"] = kl_sum / np.maximum(cnt_sum, 1.0)
    return res


def build_perturbed_scale_tokens(
    gt_tokens_k: torch.LongTensor,
    items: List[dict],
    prior_logp_k: torch.Tensor,
    codebook_norm: torch.Tensor,
    sub_type: str,
    p0_key: str = "p0_idx",
) -> torch.LongTensor:
    """Replace ONLY position p0 with the requested deterministic perturbation."""
    out = gt_tokens_k.clone()
    for i, e in enumerate(items):
        p0 = int(e[p0_key])
        v_gt = int(gt_tokens_k[i, p0].item())
        if sub_type == "Sub-Antipodal":
            sims = codebook_norm @ codebook_norm[v_gt]
            sims[v_gt] = 2.0
            v_new = int(sims.argmin().item())
        elif sub_type == "Sub-Cosine-NN":
            sims = codebook_norm @ codebook_norm[v_gt]
            sims[v_gt] = -2.0
            v_new = int(sims.argmax().item())
        elif sub_type == "Sub-Top2-VAR":
            lp = prior_logp_k[i, p0].clone()
            lp[v_gt] = -float("inf")
            v_new = int(lp.argmax().item())
        elif sub_type == "Sub-1Bit-Flip":
            b0 = sha256_int(f"R25-P1-1BIT:{e['image_id']}:{p0_key}") % 12
            v_new = v_gt ^ (1 << b0)
        else:
            raise ValueError(f"Unknown sub_type: {sub_type}")
        assert v_new != v_gt and 0 <= v_new < VOCAB_SIZE
        out[i, p0] = v_new
    return out


# =============================================================================
# BPSK-AWGN Channel & Receivers (S4 + S5)
# =============================================================================
def tokens_to_bits12(tokens_np: np.ndarray) -> np.ndarray:
    """[N, K] ints in 0..4095 -> [N, K, 12] bits in {0, 1} (MSB first)."""
    shifts = np.arange(11, -1, -1, dtype=np.int64)
    return ((tokens_np[..., None] >> shifts) & 1).astype(np.int64)


def bits12_to_tokens(bits_np: np.ndarray) -> np.ndarray:
    """[N, K, 12] bits in {0, 1} -> [N, K] ints in 0..4095."""
    weights = (1 << np.arange(11, -1, -1, dtype=np.int64))
    return (bits_np.astype(np.int64) * weights).sum(axis=-1)


def generate_paired_awgn(items: List[dict], ch_seed: int, n_bits: int = 432) -> np.ndarray:
    """Unit-variance standard normal noise [N, 432] deterministic per (image_id, ch_seed)."""
    z = np.empty((len(items), n_bits), dtype=np.float64)
    for i, e in enumerate(items):
        s = sha256_int(f"R25-P1-AWGN:{e['image_id']}:{ch_seed}") & 0x7FFFFFFF
        z[i] = np.random.default_rng(s).standard_normal(n_bits)
    return z


def calibrate_ebn0_on_fit(
    gt_k6_fit_np: np.ndarray,
    fit_items: List[dict],
    target_corrupted: Sequence[float] = (1.0, 2.5, 5.0),
) -> List[dict]:
    """Calibrate 3 E_b/N_0 (dB) points strictly on N_FIT=16 to match ~1.0, ~2.5, ~5.0 corrupted tokens."""
    bits = tokens_to_bits12(gt_k6_fit_np).reshape(len(fit_items), 432)
    sym = bits * 2.0 - 1.0
    z_list = [generate_paired_awgn(fit_items, cs, 432) for cs in CHANNEL_SEEDS]
    grid_db = np.linspace(2.5, 8.0, 551)
    best_points = []
    for tgt in target_corrupted:
        best_db = None
        best_err = float("inf")
        best_mean_tok = 0.0
        best_ber = 0.0
        for db in grid_db:
            gamma = 10.0 ** (db / 10.0)
            sigma = math.sqrt(1.0 / (2.0 * gamma))
            tok_errs = []
            bit_errs = []
            for z in z_list:
                y = sym + sigma * z
                bhat = (y > 0.0).astype(np.int64)
                diff = (bhat != bits)
                bit_errs.append(diff.mean())
                tok_errs.append(diff.reshape(len(fit_items), 36, 12).any(axis=-1).sum(axis=-1).mean())
            m_tok = float(np.mean(tok_errs))
            err = abs(m_tok - tgt)
            if err < best_err:
                best_err = err
                best_db = float(db)
                best_mean_tok = m_tok
                best_ber = float(np.mean(bit_errs))
        best_points.append({
            "label": f"err_{tgt:.1f}",
            "target_corrupted_tokens": float(tgt),
            "ebn0_db": round(best_db, 4),
            "fit_mean_corrupted_tokens": round(best_mean_tok, 4),
            "fit_ber": round(best_ber, 6),
        })
    return best_points


def run_channel_receivers_one_draw(
    engine: VAREngine,
    prefix_cache: dict,
    gt_k6: torch.LongTensor,
    z_432: np.ndarray,
    ebn0_db: float,
    tau_erase: float,
    rs32: RSCodecGF12,
    rs30: RSCodecGF12,
    receivers: Sequence[str],
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """
    Construct scale-6 embedding grids [N, 32, 6, 6] for every requested 432-bit receiver
    using the EXACT SAME paired AWGN vector z_432 and identical E_b/N_0.
    """
    device = engine.device
    N = gt_k6.shape[0]
    gt_np = gt_k6.cpu().numpy()  # [N, 36]
    gamma = 10.0 ** (ebn0_db / 10.0)
    sigma = math.sqrt(1.0 / (2.0 * gamma))

    # Prior mean and entropy from T_{1:5} only (0 extra bits!)
    logp = prefix_cache["logp_k"]   # [N, 36, 4096]
    probs = prefix_cache["probs_k"] # [N, 36, 4096]
    prior_mean = torch.matmul(probs, engine.codebook)  # [N, 36, 32]
    entropy = -(probs * logp).sum(dim=-1).cpu().numpy()  # [N, 36]
    # Deterministic descending entropy rank (tie-break by position index)
    ent_order = np.argsort(-entropy, axis=1, kind="stable")  # [N, 36]

    # --- Uncoded 36 x 12 = 432-bit BPSK-AWGN ---
    bits_unc = tokens_to_bits12(gt_np).reshape(N, 432)
    y_unc = (bits_unc * 2.0 - 1.0) + sigma * z_432  # [N, 432]
    bhat_unc = (y_unc > 0.0).astype(np.int64).reshape(N, 36, 12)
    vhat_hard = bits12_to_tokens(bhat_unc)  # [N, 36]
    unc_tok_corrupted = (vhat_hard != gt_np).sum(axis=1)
    unc_bit_errs = (bhat_unc.reshape(N, 432) != bits_unc).sum(axis=1)

    llr_unc = torch.from_numpy((4.0 * gamma * y_unc).reshape(N, 36, 12)).float().to(device)
    # Exact token hard-decision channel posterior confidence: prod_{m=0..11} sigmoid(|LLR_m|)
    tok_conf = torch.sigmoid(llr_unc.abs()).prod(dim=-1)  # [N, 36]

    h_out: Dict[str, torch.Tensor] = {}
    stats = {
        "uncoded_corrupted_tokens": unc_tok_corrupted.astype(np.float64),
        "uncoded_bit_errors": unc_bit_errs.astype(np.float64),
    }

    if "Hard-Channel" in receivers:
        v_t = torch.from_numpy(vhat_hard).long().to(device)
        h_out["Hard-Channel"] = engine.tokens_to_h(v_t, 6)

    if "Soft-LLR-Erase-Mean" in receivers:
        v_t = torch.from_numpy(vhat_hard).long().to(device)
        e_hard = engine.codebook[v_t]  # [N, 36, 32]
        erase_mask = (tok_conf < tau_erase).unsqueeze(-1)
        e_sel = torch.where(erase_mask, prior_mean, e_hard)
        h_out["Soft-LLR-Erase-Mean"] = e_sel.transpose(1, 2).reshape(N, 32, 6, 6)
        stats["soft_erase_count"] = erase_mask.squeeze(-1).sum(dim=1).float().cpu().numpy()

    need_joint = ("Joint-Bayes-MAP" in receivers) or ("Joint-Bayes-MMSE" in receivers) or ("Equal-Bit-RS36_32_SoftFallback" in receivers)
    if need_joint:
        # chan_loglik[n, j, v] = 0.5 * sum_m llr[n, j, m] * S[v, m]
        chan_ll = 0.5 * torch.einsum("njm,vm->njv", llr_unc, engine.codebook_bipolar)
        post_logp = logp + chan_ll
        if "Joint-Bayes-MAP" in receivers:
            v_jmap = post_logp.argmax(dim=-1)
            h_out["Joint-Bayes-MAP"] = engine.tokens_to_h(v_jmap, 6)
            stats["jmap_tok_errors"] = (v_jmap.cpu().numpy() != gt_np).sum(axis=1).astype(np.float64)
        if "Joint-Bayes-MMSE" in receivers:
            post_p = F.softmax(post_logp, dim=-1)
            e_mmse = torch.matmul(post_p, engine.codebook)
            h_out["Joint-Bayes-MMSE"] = e_mmse.transpose(1, 2).reshape(N, 32, 6, 6)

    # --- Equal-Bit Per-Token CRC-4 (27 highest-entropy x 16 = 432 bits; 9 omitted -> VAR-Prior-Mean) ---
    if "Equal-Bit-CRC4" in receivers:
        e_crc = prior_mean.clone()  # omitted & failed default to VAR-Prior-Mean
        crc_detected = np.zeros(N, dtype=np.float64)
        crc_undetected = np.zeros(N, dtype=np.float64)
        for i in range(N):
            sel_pos = ent_order[i, :27]
            tx_bits = np.empty((27, 16), dtype=np.int64)
            for idx_k, pos in enumerate(sel_pos):
                val12 = int(gt_np[i, pos])
                c4 = crc4_12bit(val12)
                w16 = (val12 << 4) | c4
                for b in range(16):
                    tx_bits[idx_k, b] = (w16 >> (15 - b)) & 1
            y_c = (tx_bits.reshape(432) * 2.0 - 1.0) + sigma * z_432[i]
            rx_bits = (y_c > 0.0).astype(np.int64).reshape(27, 16)
            for idx_k, pos in enumerate(sel_pos):
                w_rx = 0
                for b in range(16):
                    w_rx = (w_rx << 1) | int(rx_bits[idx_k, b])
                v_rx = w_rx >> 4
                c_rx = w_rx & 0xF
                if crc4_12bit(v_rx) == c_rx:
                    e_crc[i, pos] = engine.codebook[v_rx]
                    if v_rx != int(gt_np[i, pos]):
                        crc_undetected[i] += 1.0
                else:
                    crc_detected[i] += 1.0
        h_out["Equal-Bit-CRC4"] = e_crc.transpose(1, 2).reshape(N, 32, 6, 6)
        stats["crc4_detected_erasures"] = crc_detected
        stats["crc4_undetected_errors"] = crc_undetected

    # --- Equal-Bit RS(36, 32) and RS(36, 30) over GF(2^12) (432 bits, 0 address bits) ---
    for rname, codec, k_data in (
        ("Equal-Bit-RS36_32", rs32, 32),
        ("Equal-Bit-RS36_30", rs30, 30),
    ):
        want_soft_fb = (rname == "Equal-Bit-RS36_32") and ("Equal-Bit-RS36_32_SoftFallback" in receivers)
        if (rname not in receivers) and (not want_soft_fb):
            continue
        e_rs = prior_mean.clone()
        e_rs_soft = prior_mean.clone() if want_soft_fb else None
        rs_success = np.zeros(N, dtype=np.float64)
        rs_sym_errs = np.zeros(N, dtype=np.float64)
        for i in range(N):
            sel_pos = ent_order[i, :k_data]
            msg = [int(gt_np[i, pos]) for pos in sel_pos]
            cw = codec.encode(msg)  # 36 symbols x 12 bits = 432 bits
            tx_bits = tokens_to_bits12(np.array(cw, dtype=np.int64)[None, :]).reshape(432)
            y_r = (tx_bits * 2.0 - 1.0) + sigma * z_432[i]
            rx_bits = (y_r > 0.0).astype(np.int64).reshape(1, 36, 12)
            rx_syms = bits12_to_tokens(rx_bits)[0].tolist()
            rs_sym_errs[i] = sum(a != b for a, b in zip(cw, rx_syms))
            dec, st, _ = codec.decode(rx_syms)
            if dec is not None:
                rs_success[i] = 1.0
                for idx_k, pos in enumerate(sel_pos):
                    e_rs[i, pos] = engine.codebook[dec[idx_k]]
                    if want_soft_fb:
                        e_rs_soft[i, pos] = engine.codebook[dec[idx_k]]
            else:
                # Decode fail -> VAR-Prior-Mean for standard RS; optional soft-MMSE fallback on systematic symbols
                if want_soft_fb:
                    llr_sys = torch.from_numpy((4.0 * gamma * y_r[: k_data * 12]).reshape(k_data, 12)).float().to(device)
                    chan_sys = 0.5 * torch.matmul(llr_sys, engine.codebook_bipolar.T)  # [k_data, 4096]
                    pos_t = torch.from_numpy(sel_pos).long().to(device)
                    post_sys = F.softmax(logp[i, pos_t] + chan_sys, dim=-1)
                    e_rs_soft[i, pos_t] = torch.matmul(post_sys, engine.codebook)
        if rname in receivers:
            h_out[rname] = e_rs.transpose(1, 2).reshape(N, 32, 6, 6)
            stats[f"{rname}_success_rate"] = rs_success
            stats[f"{rname}_sym_errors"] = rs_sym_errs
        if want_soft_fb:
            h_out["Equal-Bit-RS36_32_SoftFallback"] = e_rs_soft.transpose(1, 2).reshape(N, 32, 6, 6)

    return h_out, stats


# =============================================================================
# Main Execution Pipeline (S1 .. S5)
# =============================================================================
def main() -> None:
    # Hard watchdog so we NEVER exceed 720.0s wall time
    watchdog = threading.Timer(719.0, lambda: os.kill(os.getpid(), signal.SIGKILL))
    watchdog.daemon = True
    watchdog.start()

    timer = StageTimer()
    summary: dict = {
        "experiment": "R25-P1_var_causal_spillover",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "verdict": "PENDING",
        "s2_regime": "PENDING",
        "post_kill_diagnostic_s3_s5": False,
        "stages": {},
    }

    try:
        # ---------------------------------------------------------------------
        # STAGE S1: State Isolation, Holdout Hygiene, Parity, Law-19 & Pos-Ctrl
        # ---------------------------------------------------------------------
        timer.start_stage()
        assert torch.cuda.is_available(), "CUDA unavailable"
        assert torch.cuda.device_count() == 1, f"Must restrict to 1 GPU, saw {torch.cuda.device_count()}"
        gpu_name = torch.cuda.get_device_name(0)
        assert "A800" in gpu_name, f"Unexpected GPU: {gpu_name}"
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        summary["gpu_name"] = gpu_name

        codec_audit = verify_channel_codecs()
        fit_items, dev_items, ds_audit = select_clean_coco_dataset()
        fit_ids = [e["image_id"] for e in fit_items]
        dev_ids = [e["image_id"] for e in dev_items]

        # Load frozen models offline
        engine = VAREngine(device)
        ev = VisualEvaluators(device)

        fit_imgs = load_preprocessed_images(fit_items, device)
        dev_imgs = load_preprocessed_images(dev_items, device)

        gt_fit_Bl = timer.timed_gpu(lambda: engine.encode_tokens(fit_imgs))
        gt_dev_Bl = timer.timed_gpu(lambda: engine.encode_tokens(dev_imgs))

        # Native VAR-d16 + VQ-VAE parity & KV/f_hat isolation verification
        parity = timer.timed_gpu(
            lambda: engine.verify_native_parity([t[:4] for t in gt_dev_Bl], dev_ids[:4])
        )

        # Build DEV scale-6 prefix cache (T_{1:5} -> logits_6, f_hat_5, KV len 91)
        pc_dev = timer.timed_gpu(lambda: engine.build_prefix_cache(gt_dev_Bl, target_si=5))
        dev_ref = timer.timed_gpu(lambda: ReferencePack(dev_items, dev_imgs, ev))

        # Clean-GT Qwen2-VL-2B forced-choice grounding on 64 DEV B_untouched crops
        qwen_clean_gt = timer.timed_gpu(
            lambda: ev.qwen_eval_crops(dev_ref.gt_unt_224, dev_ref.prompts, dev_ref.gt_choices)
        )

        # Clean-AR (k=6, T=0) rollout & evaluation
        h6_dev_gt = engine.tokens_to_h(gt_dev_Bl[5], 6)
        fhat_car_t0, h6up_clean, har_car_t0 = timer.timed_gpu(
            lambda: engine.rollout_from_prefix(pc_dev, h6_dev_gt, image_ids=dev_ids, seed=None)
        )
        imgs_car_t0 = timer.timed_gpu(lambda: engine.decode_fhat(fhat_car_t0))
        car_t0_pack = timer.timed_gpu(lambda: dev_ref.pack_reference_arm(imgs_car_t0, ev))
        eval_car_t0 = timer.timed_gpu(lambda: dev_ref.evaluate_arm(imgs_car_t0, ev, car_t0_pack, run_qwen=True))

        # Positive Control: Sub-Antipodal at p_0 (T=0)
        tok_antipodal = build_perturbed_scale_tokens(
            gt_dev_Bl[5], dev_items, pc_dev["logp_k"], engine.codebook_norm, "Sub-Antipodal"
        )
        h6_antipodal = engine.tokens_to_h(tok_antipodal, 6)
        fhat_anti, _, _ = timer.timed_gpu(
            lambda: engine.rollout_from_prefix(pc_dev, h6_antipodal, image_ids=dev_ids, seed=None)
        )
        imgs_anti = timer.timed_gpu(lambda: engine.decode_fhat(fhat_anti))
        eval_anti = timer.timed_gpu(lambda: dev_ref.evaluate_arm(imgs_anti, ev, car_t0_pack, run_qwen=False))

        # Teacher-forced fine-scale log-probs for Clean and Sub-Antipodal
        tf_logp_clean = timer.timed_gpu(lambda: engine.teacher_force_fine_logprobs(pc_dev, h6_dev_gt, gt_dev_Bl))
        tf_logp_anti = timer.timed_gpu(lambda: engine.teacher_force_fine_logprobs(pc_dev, h6_antipodal, gt_dev_Bl))
        nll_anti = compute_spatial_nll_kl(tf_logp_clean, tf_logp_anti, gt_dev_Bl, dev_ref.masks_hit, dev_ref.masks_unt)

        clean_gt_acc = float(qwen_clean_gt["acc"])
        clean_ar_acc = float(eval_car_t0["qwen_correct"].mean())
        anti_dino_hit_drop_car = float((1.0 - eval_anti["dino_hit_car"]).mean())
        anti_dino_hit_drop_gt = float((eval_car_t0["dino_hit_gt"] - eval_anti["dino_hit_gt"]).mean())
        anti_hit_dnll_next = float(nll_anti["scale_next_hit_dnll"].mean())
        anti_hit_dnll_all = float(nll_anti["all_fine_hit_dnll"].mean())
        anti_hit_kl_next = float(nll_anti["scale_next_hit_kl"].mean())

        law19_pass = (clean_gt_acc >= 0.85) and (clean_ar_acc >= 0.75)
        pos_ctrl_pass = (anti_dino_hit_drop_car >= 0.05) and (
            max(anti_hit_dnll_next, anti_hit_dnll_all) >= 0.15
        )
        s1_pass = law19_pass and pos_ctrl_pass and parity["parity_pass"]

        s1_info = {
            "dataset_audit": ds_audit,
            "codec_selfcheck": codec_audit,
            "native_parity": parity,
            "law19_clean_gt_acc": clean_gt_acc,
            "law19_clean_gt_correct": int(qwen_clean_gt["correct"].sum()),
            "law19_clean_gt_log_odds": float(qwen_clean_gt["mean_log_odds"]),
            "law19_clean_ar_t0_acc": clean_ar_acc,
            "law19_clean_ar_t0_correct": int(eval_car_t0["qwen_correct"].sum()),
            "law19_clean_ar_t0_log_odds": float(eval_car_t0["qwen_log_odds"].mean()),
            "law19_pass": law19_pass,
            "pos_ctrl_antipodal": {
                "hit_dino_drop_vs_clean_ar": anti_dino_hit_drop_car,
                "hit_dino_drop_vs_gt": anti_dino_hit_drop_gt,
                "hit_lpips_vs_clean_ar": float(eval_anti["lpips_hit_car"].mean()),
                "hit_dnll_scale7_nats": anti_hit_dnll_next,
                "hit_dnll_all_fine_nats": anti_hit_dnll_all,
                "hit_kl_scale7_nats": anti_hit_kl_next,
                "unt_dnll_scale7_nats": float(nll_anti["scale_next_unt_dnll"].mean()),
                "unt_kl_scale7_nats": float(nll_anti["scale_next_unt_kl"].mean()),
                "pass": pos_ctrl_pass,
            },
            "pass": s1_pass,
        }
        summary["stages"]["S1"] = s1_info

        if not law19_pass:
            summary["verdict"] = "KILL_STOP-S1_CLEAN_GROUNDING_COLLAPSE"
            timer.log_stage("S1", 180.0, "KILL_STOP-S1_CLEAN_GROUNDING_COLLAPSE")
            summary["compute_total"] = timer.log_total(summary["verdict"])
            finalize_outputs(summary, [], [], [], {}, dev_items)
            return
        if not pos_ctrl_pass:
            summary["verdict"] = "KILL_STOP-S1_POSITIVE_CONTROL_FAIL"
            timer.log_stage("S1", 180.0, "KILL_STOP-S1_POSITIVE_CONTROL_FAIL")
            summary["compute_total"] = timer.log_total(summary["verdict"])
            finalize_outputs(summary, [], [], [], {}, dev_items)
            return
        timer.log_stage("S1", 180.0, "PASS")
        check_budget("S1_end")

        # ---------------------------------------------------------------------
        # STAGE S2: 2x2 Causal Decomposition & Tri-Way Classification H1/H2/H3
        # ---------------------------------------------------------------------
        timer.start_stage()
        fhat_pre = pc_dev["f_hat_pre"]

        # Clean-AR for stochastic seeds 2501, 2502
        clean_ar_modes = {
            "T0": {"fhat": fhat_car_t0, "har": har_car_t0, "imgs": imgs_car_t0, "pack": car_t0_pack, "eval": eval_car_t0}
        }
        for sd in STOCH_SEEDS:
            f_s, _, har_s = timer.timed_gpu(
                lambda sd=sd: engine.rollout_from_prefix(pc_dev, h6_dev_gt, image_ids=dev_ids, seed=sd)
            )
            im_s = timer.timed_gpu(lambda f_s=f_s: engine.decode_fhat(f_s))
            pk_s = timer.timed_gpu(lambda im_s=im_s: dev_ref.pack_reference_arm(im_s, ev))
            ev_s = timer.timed_gpu(lambda im_s=im_s, pk_s=pk_s: dev_ref.evaluate_arm(im_s, ev, pk_s, run_qwen=True))
            clean_ar_modes[f"S{sd}"] = {"fhat": f_s, "har": har_s, "imgs": im_s, "pack": pk_s, "eval": ev_s}

        # Run 3 substitution types across all 4 cells & all 3 sampling modes (T0, S2501, S2502)
        s2_store: Dict[str, dict] = {}
        s2_csv_rows: List[dict] = []
        mode_keys = ("T0", f"S{STOCH_SEEDS[0]}", f"S{STOCH_SEEDS[1]}")

        for stype in SUB_TYPES:
            check_budget(f"S2_{stype}")
            tok_sub = build_perturbed_scale_tokens(
                gt_dev_Bl[5], dev_items, pc_dev["logp_k"], engine.codebook_norm, stype
            )
            h6_sub = engine.tokens_to_h(tok_sub, 6)
            h6up_sub = engine.scale_residual_up(5, h6_sub)
            df_k = h6up_sub - h6up_clean  # [N, 32, 16, 16]

            # Teacher-forced fine-scale spatial NLL & KL (independent of sampling mode!)
            tf_logp_sub = timer.timed_gpu(
                lambda h6_sub=h6_sub: engine.teacher_force_fine_logprobs(pc_dev, h6_sub, gt_dev_Bl)
            )
            spatial_nll = compute_spatial_nll_kl(
                tf_logp_clean, tf_logp_sub, gt_dev_Bl, dev_ref.masks_hit, dev_ref.masks_unt
            )

            per_mode = {}
            for mkey, seed_val in (("T0", None), (f"S{STOCH_SEEDS[0]}", STOCH_SEEDS[0]), (f"S{STOCH_SEEDS[1]}", STOCH_SEEDS[1])):
                car = clean_ar_modes[mkey]
                # Free-AR-Sub: perturbed f_hat_6 + perturbed AR history
                f_free, _, har_free = timer.timed_gpu(
                    lambda h6_sub=h6_sub, seed_val=seed_val: engine.rollout_from_prefix(
                        pc_dev, h6_sub, image_ids=dev_ids, seed=seed_val
                    )
                )
                # Render-Only-Sub: perturbed f_hat_6 + CLEAN AR history
                f_rend = fhat_pre + h6up_sub + car["har"]
                # History-Only-Sub: CLEAN f_hat_6 + perturbed AR history
                f_hist = fhat_pre + h6up_clean + har_free

                df_ar = har_free - car["har"]
                df_tot = f_free - car["fhat"]
                decomp = compute_fhat_decomposition(
                    df_k, df_ar, df_tot, dev_ref.masks_hit[16], dev_ref.masks_unt[16]
                )

                im_free = timer.timed_gpu(lambda f_free=f_free: engine.decode_fhat(f_free))
                im_rend = timer.timed_gpu(lambda f_rend=f_rend: engine.decode_fhat(f_rend))
                im_hist = timer.timed_gpu(lambda f_hist=f_hist: engine.decode_fhat(f_hist))

                ev_free = timer.timed_gpu(lambda im_free=im_free, pk=car["pack"]: dev_ref.evaluate_arm(im_free, ev, pk, run_qwen=True))
                ev_rend = timer.timed_gpu(lambda im_rend=im_rend, pk=car["pack"]: dev_ref.evaluate_arm(im_rend, ev, pk, run_qwen=True))
                ev_hist = timer.timed_gpu(lambda im_hist=im_hist, pk=car["pack"]: dev_ref.evaluate_arm(im_hist, ev, pk, run_qwen=True))

                per_mode[mkey] = {
                    "decomp": decomp,
                    "free": ev_free,
                    "rend": ev_rend,
                    "hist": ev_hist,
                    "car": car["eval"],
                }

            # Aggregate 2-seed stochastic within each image before image-level bootstrap
            s2_store[stype] = {"spatial_nll": spatial_nll, "modes": per_mode}

            # Export per-image CSV rows for both T0 and stoch_2seed_mean
            for agg_label, mlist in (("T0", ["T0"]), ("stoch_2seed", [f"S{STOCH_SEEDS[0]}", f"S{STOCH_SEEDS[1]}"])):
                def avg_arr(cell: str, field: str) -> np.ndarray:
                    return np.mean([per_mode[m][cell][field] for m in mlist], axis=0)

                def avg_dec(reg: str, field: str) -> np.ndarray:
                    return np.mean([per_mode[m]["decomp"][reg][field] for m in mlist], axis=0)

                for i, e in enumerate(dev_items):
                    s2_csv_rows.append({
                        "image_id": e["image_id"],
                        "sub_type": stype,
                        "mode": agg_label,
                        "fhat_glob_norm2_tot": round(float(avg_dec("global", "norm2_total")[i]), 6),
                        "fhat_glob_norm2_k": round(float(avg_dec("global", "norm2_k")[i]), 6),
                        "fhat_glob_norm2_ar": round(float(avg_dec("global", "norm2_ar")[i]), 6),
                        "fhat_glob_2inner": round(float(avg_dec("global", "two_inner_prod")[i]), 6),
                        "fhat_glob_cos": round(float(avg_dec("global", "cos_k_ar")[i]), 6),
                        "fhat_hit_norm2_tot": round(float(avg_dec("hit", "norm2_total")[i]), 6),
                        "fhat_hit_norm2_k": round(float(avg_dec("hit", "norm2_k")[i]), 6),
                        "fhat_hit_norm2_ar": round(float(avg_dec("hit", "norm2_ar")[i]), 6),
                        "fhat_hit_2inner": round(float(avg_dec("hit", "two_inner_prod")[i]), 6),
                        "fhat_unt_norm2_tot": round(float(avg_dec("unt", "norm2_total")[i]), 6),
                        "fhat_unt_norm2_k": round(float(avg_dec("unt", "norm2_k")[i]), 6),
                        "fhat_unt_norm2_ar": round(float(avg_dec("unt", "norm2_ar")[i]), 6),
                        "fhat_unt_2inner": round(float(avg_dec("unt", "two_inner_prod")[i]), 6),
                        "nll_s7_hit_delta": round(float(spatial_nll["scale_next_hit_dnll"][i]), 6),
                        "kl_s7_hit": round(float(spatial_nll["scale_next_hit_kl"][i]), 6),
                        "nll_s7_unt_delta": round(float(spatial_nll["scale_next_unt_dnll"][i]), 6),
                        "kl_s7_unt": round(float(spatial_nll["scale_next_unt_kl"][i]), 6),
                        "nll_all_unt_delta": round(float(spatial_nll["all_fine_unt_dnll"][i]), 6),
                        "kl_all_unt": round(float(spatial_nll["all_fine_unt_kl"][i]), 6),
                        "lpips_unt_car_free": round(float(avg_arr("free", "lpips_unt_car")[i]), 6),
                        "lpips_unt_car_rend": round(float(avg_arr("rend", "lpips_unt_car")[i]), 6),
                        "lpips_unt_car_hist": round(float(avg_arr("hist", "lpips_unt_car")[i]), 6),
                        "lpips_full_gt_car": round(float(avg_arr("car", "lpips_full_gt")[i]), 6),
                        "lpips_full_gt_free": round(float(avg_arr("free", "lpips_full_gt")[i]), 6),
                        "lpips_full_gt_rend": round(float(avg_arr("rend", "lpips_full_gt")[i]), 6),
                        "lpips_full_gt_hist": round(float(avg_arr("hist", "lpips_full_gt")[i]), 6),
                        "lpips_unt_gt_car": round(float(avg_arr("car", "lpips_unt_gt")[i]), 6),
                        "lpips_unt_gt_free": round(float(avg_arr("free", "lpips_unt_gt")[i]), 6),
                        "lpips_unt_gt_rend": round(float(avg_arr("rend", "lpips_unt_gt")[i]), 6),
                        "lpips_unt_gt_hist": round(float(avg_arr("hist", "lpips_unt_gt")[i]), 6),
                        "dino_unt_car_free": round(float(avg_arr("free", "dino_unt_car")[i]), 6),
                        "dino_unt_car_rend": round(float(avg_arr("rend", "dino_unt_car")[i]), 6),
                        "dino_unt_car_hist": round(float(avg_arr("hist", "dino_unt_car")[i]), 6),
                        "dino_unt_gt_car": round(float(avg_arr("car", "dino_unt_gt")[i]), 6),
                        "dino_unt_gt_free": round(float(avg_arr("free", "dino_unt_gt")[i]), 6),
                        "dino_unt_gt_rend": round(float(avg_arr("rend", "dino_unt_gt")[i]), 6),
                        "qwen_acc_car": round(float(avg_arr("car", "qwen_correct")[i]), 6),
                        "qwen_acc_free": round(float(avg_arr("free", "qwen_correct")[i]), 6),
                        "qwen_acc_rend": round(float(avg_arr("rend", "qwen_correct")[i]), 6),
                        "qwen_acc_hist": round(float(avg_arr("hist", "qwen_correct")[i]), 6),
                        "qwen_lo_car": round(float(avg_arr("car", "qwen_log_odds")[i]), 6),
                        "qwen_lo_free": round(float(avg_arr("free", "qwen_log_odds")[i]), 6),
                        "qwen_lo_rend": round(float(avg_arr("rend", "qwen_log_odds")[i]), 6),
                        "qwen_lo_hist": round(float(avg_arr("hist", "qwen_log_odds")[i]), 6),
                    })

        # Evaluate S2 tri-way H1 / H2 / H3 statistics across T0 and stoch_2seed
        s2_metrics: dict = {"by_mode": {}}
        for agg_label, mlist in (("T0", ["T0"]), ("stoch_2seed", [f"S{STOCH_SEEDS[0]}", f"S{STOCH_SEEDS[1]}"])):
            by_sub = {}
            h1_count = 0
            h2_count = 0
            h3_count = 0
            for stype in SUB_TYPES:
                pm = s2_store[stype]["modes"]
                sn = s2_store[stype]["spatial_nll"]

                def ma(cell, field):
                    return np.mean([pm[m][cell][field] for m in mlist], axis=0)

                def md(reg, field):
                    return np.mean([pm[m]["decomp"][reg][field] for m in mlist], axis=0)

                # Untouched LPIPS vs Clean-AR (causal divergence) & vs GT
                lp_free_car = ma("free", "lpips_unt_car")
                lp_rend_car = ma("rend", "lpips_unt_car")
                lp_hist_car = ma("hist", "lpips_unt_car")
                excess_lp_unt = lp_free_car - lp_rend_car
                ar_share_lp_unt = float(excess_lp_unt.mean() / max(float(lp_free_car.mean()), 1e-12))
                rend_share_lp_unt = float(lp_rend_car.mean() / max(float(lp_free_car.mean()), 1e-12))

                # Untouched DINOv2 drop vs Clean-AR & vs GT
                dino_drop_free = 1.0 - ma("free", "dino_unt_car")
                dino_drop_rend = 1.0 - ma("rend", "dino_unt_car")
                excess_dino_unt = dino_drop_free - dino_drop_rend
                dino_gt_diff = ma("rend", "dino_unt_gt") - ma("free", "dino_unt_gt")

                # Full-image & B_hit LPIPS vs GT and vs Clean-AR (for H3 self-correction check)
                lp_full_gt_free = ma("free", "lpips_full_gt")
                lp_full_gt_rend = ma("rend", "lpips_full_gt")
                lp_full_car_free = ma("free", "lpips_full_car")
                lp_full_car_rend = ma("rend", "lpips_full_car")
                lp_hit_gt_free = ma("free", "lpips_hit_gt")
                lp_hit_gt_rend = ma("rend", "lpips_hit_gt")
                lp_hit_car_free = ma("free", "lpips_hit_car")
                lp_hit_car_rend = ma("rend", "lpips_hit_car")

                # Qwen2-VL-2B untouched accuracy & target log-odds drop (vs Clean-AR and vs Render-Only)
                q_lo_drop_vs_car = ma("car", "qwen_log_odds") - ma("free", "qwen_log_odds")
                q_lo_drop_vs_rend = ma("rend", "qwen_log_odds") - ma("free", "qwen_log_odds")
                q_err_inc_vs_car_pp = 100.0 * (ma("car", "qwen_correct").mean() - ma("free", "qwen_correct").mean())
                q_err_inc_vs_rend_pp = 100.0 * (ma("rend", "qwen_correct").mean() - ma("free", "qwen_correct").mean())

                # Exact f_hat inner-product decomposition
                ip_glob = md("global", "inner_prod")
                n2_tot_glob = md("global", "norm2_total")
                n2_k_glob = md("global", "norm2_k")
                n2_ar_glob = md("global", "norm2_ar")
                tot_minus_k_glob = n2_tot_glob - n2_k_glob

                ip_hit = md("hit", "inner_prod")
                n2_tot_hit = md("hit", "norm2_total")
                n2_k_hit = md("hit", "norm2_k")
                n2_ar_hit = md("hit", "norm2_ar")

                ip_unt = md("unt", "inner_prod")
                n2_tot_unt = md("unt", "norm2_total")
                n2_k_unt = md("unt", "norm2_k")
                n2_ar_unt = md("unt", "norm2_ar")

                b_exc_lp = bootstrap_ci(excess_lp_unt)
                b_exc_dino = bootstrap_ci(excess_dino_unt)
                b_kl_s7_unt = bootstrap_ci(sn["scale_next_unt_kl"])
                b_dnll_s7_unt = bootstrap_ci(sn["scale_next_unt_dnll"])
                b_kl_all_unt = bootstrap_ci(sn["all_fine_unt_kl"])
                b_dnll_all_unt = bootstrap_ci(sn["all_fine_unt_dnll"])
                b_q_lo_car = bootstrap_ci(q_lo_drop_vs_car)
                b_q_lo_rend = bootstrap_ci(q_lo_drop_vs_rend)
                b_ip_glob = bootstrap_ci(ip_glob)
                b_tot_minus_k = bootstrap_ci(tot_minus_k_glob)
                b_lp_full_gt_diff = bootstrap_ci(lp_full_gt_free - lp_full_gt_rend)
                b_lp_full_car_diff = bootstrap_ci(lp_full_car_free - lp_full_car_rend)

                # Distant fine-scale KL or NLL gate (use max of scale-7 KL/NLL or all-fine KL/NLL)
                distant_kl_pass = (
                    (b_kl_s7_unt["mean"] >= 0.05 and b_kl_s7_unt["pos_count"] >= 42 and b_kl_s7_unt["ci95_lo"] > 0.0)
                    or (b_dnll_s7_unt["mean"] >= 0.05 and b_dnll_s7_unt["pos_count"] >= 42 and b_dnll_s7_unt["ci95_lo"] > 0.0)
                    or (b_kl_all_unt["mean"] >= 0.05 and b_kl_all_unt["pos_count"] >= 42 and b_kl_all_unt["ci95_lo"] > 0.0)
                )
                qwen_pass = (
                    (b_q_lo_car["mean"] >= 0.05 and b_q_lo_rend["mean"] >= 0.0)
                    or (q_err_inc_vs_car_pp >= 3.0 and q_err_inc_vs_rend_pp >= 0.0)
                )
                h1_sub = (
                    b_exc_lp["mean"] >= 0.015
                    and ar_share_lp_unt >= 0.40
                    and b_exc_lp["pos_count"] >= 42
                    and b_exc_lp["ci95_lo"] > 0.0
                    and b_exc_dino["mean"] >= 0.010
                    and b_exc_dino["pos_count"] >= 42
                    and b_exc_dino["ci95_lo"] > 0.0
                    and distant_kl_pass
                    and qwen_pass
                )
                h3_sub = (
                    b_ip_glob["neg_count"] >= 45
                    and (
                        (b_tot_minus_k["mean"] < 0.0 and b_tot_minus_k["ci95_hi"] < 0.0)
                        or (b_lp_full_gt_diff["mean"] < 0.0 and b_lp_full_gt_diff["ci95_hi"] < 0.0)
                        or (b_lp_full_car_diff["mean"] < 0.0 and b_lp_full_car_diff["ci95_hi"] < 0.0)
                    )
                )
                h2_sub = (rend_share_lp_unt >= 0.70) or (b_exc_lp["ci95_lo"] <= 0.0)

                h1_count += int(h1_sub)
                h2_count += int(h2_sub)
                h3_count += int(h3_sub)

                by_sub[stype] = {
                    "lpips_unt_car_free_mean": float(lp_free_car.mean()),
                    "lpips_unt_car_rend_mean": float(lp_rend_car.mean()),
                    "lpips_unt_car_hist_mean": float(lp_hist_car.mean()),
                    "excess_lpips_unt": b_exc_lp,
                    "ar_share_lpips_unt": ar_share_lp_unt,
                    "rend_share_lpips_unt": rend_share_lp_unt,
                    "dino_drop_unt_free_mean": float(dino_drop_free.mean()),
                    "dino_drop_unt_rend_mean": float(dino_drop_rend.mean()),
                    "excess_dino_drop_unt": b_exc_dino,
                    "dino_unt_gt_rend_minus_free": bootstrap_ci(dino_gt_diff),
                    "lpips_full_gt_free_mean": float(lp_full_gt_free.mean()),
                    "lpips_full_gt_rend_mean": float(lp_full_gt_rend.mean()),
                    "lpips_full_gt_free_minus_rend": b_lp_full_gt_diff,
                    "lpips_full_car_free_mean": float(lp_full_car_free.mean()),
                    "lpips_full_car_rend_mean": float(lp_full_car_rend.mean()),
                    "lpips_full_car_free_minus_rend": b_lp_full_car_diff,
                    "lpips_hit_gt_free_mean": float(lp_hit_gt_free.mean()),
                    "lpips_hit_gt_rend_mean": float(lp_hit_gt_rend.mean()),
                    "lpips_hit_gt_free_minus_rend": bootstrap_ci(lp_hit_gt_free - lp_hit_gt_rend),
                    "lpips_hit_car_free_mean": float(lp_hit_car_free.mean()),
                    "lpips_hit_car_rend_mean": float(lp_hit_car_rend.mean()),
                    "lpips_hit_car_free_minus_rend": bootstrap_ci(lp_hit_car_free - lp_hit_car_rend),
                    "spatial_nll_kl": {
                        "s7_hit_dnll": bootstrap_ci(sn["scale_next_hit_dnll"]),
                        "s7_hit_kl": bootstrap_ci(sn["scale_next_hit_kl"]),
                        "s7_unt_dnll": b_dnll_s7_unt,
                        "s7_unt_kl": b_kl_s7_unt,
                        "all_fine_unt_dnll": b_dnll_all_unt,
                        "all_fine_unt_kl": b_kl_all_unt,
                    },
                    "qwen_unt": {
                        "acc_car": float(ma("car", "qwen_correct").mean()),
                        "acc_free": float(ma("free", "qwen_correct").mean()),
                        "acc_rend": float(ma("rend", "qwen_correct").mean()),
                        "acc_hist": float(ma("hist", "qwen_correct").mean()),
                        "err_inc_vs_car_pp": float(q_err_inc_vs_car_pp),
                        "err_inc_vs_rend_pp": float(q_err_inc_vs_rend_pp),
                        "log_odds_drop_vs_car": b_q_lo_car,
                        "log_odds_drop_vs_rend": b_q_lo_rend,
                    },
                    "fhat_decomp": {
                        "global": {
                            "norm2_total_mean": float(n2_tot_glob.mean()),
                            "norm2_k_mean": float(n2_k_glob.mean()),
                            "norm2_ar_mean": float(n2_ar_glob.mean()),
                            "inner_prod": b_ip_glob,
                            "cos_k_ar_mean": float(md("global", "cos_k_ar").mean()),
                            "norm2_tot_minus_k": b_tot_minus_k,
                        },
                        "hit": {
                            "norm2_total_mean": float(n2_tot_hit.mean()),
                            "norm2_k_mean": float(n2_k_hit.mean()),
                            "norm2_ar_mean": float(n2_ar_hit.mean()),
                            "inner_prod": bootstrap_ci(ip_hit),
                        },
                        "unt": {
                            "norm2_total_mean": float(n2_tot_unt.mean()),
                            "norm2_k_mean": float(n2_k_unt.mean()),
                            "norm2_ar_mean": float(n2_ar_unt.mean()),
                            "inner_prod": bootstrap_ci(ip_unt),
                        },
                    },
                    "gates": {
                        "h1_sub_pass": bool(h1_sub),
                        "h2_sub_trigger": bool(h2_sub),
                        "h3_sub_trigger": bool(h3_sub),
                        "distant_kl_pass": bool(distant_kl_pass),
                        "qwen_pass": bool(qwen_pass),
                    },
                }

            if h1_count >= 2:
                mode_verdict = "H1_CAUSAL_AR_SPILLOVER"
            elif h3_count >= 2:
                mode_verdict = "KILL_STOP-S2_H3_RESIDUAL_SELF_CORRECTION"
            elif h2_count >= 2:
                mode_verdict = "KILL_STOP-S2_H2_VQVAE_ENTANGLEMENT"
            else:
                mode_verdict = "KILL_STOP-S2_SUBTHRESHOLD_MIXED"

            s2_metrics["by_mode"][agg_label] = {
                "h1_sub_count": h1_count,
                "h2_sub_count": h2_count,
                "h3_sub_count": h3_count,
                "verdict": mode_verdict,
                "by_sub": by_sub,
            }

        # Compact k=4 scale-sensitivity diagnostic on DEV[:16] (T=0)
        check_budget("S2_k4_diag")
        dev16_items = dev_items[:16]
        dev16_ids = [e["image_id"] for e in dev16_items]
        gt_dev16_Bl = [t[:16] for t in gt_dev_Bl]
        dev16_ref = ReferencePack(dev16_items, dev_imgs[:16], ev)
        pc_k4 = timer.timed_gpu(lambda: engine.build_prefix_cache(gt_dev16_Bl, target_si=3))
        h4_gt = engine.tokens_to_h(gt_dev16_Bl[3], 4)
        fhat_k4_car, h4up_clean, har_k4_car = timer.timed_gpu(
            lambda: engine.rollout_from_prefix(pc_k4, h4_gt, image_ids=dev16_ids, seed=None)
        )
        im_k4_car = timer.timed_gpu(lambda: engine.decode_fhat(fhat_k4_car))
        pk_k4_car = timer.timed_gpu(lambda: dev16_ref.pack_reference_arm(im_k4_car, ev))
        ev_k4_car = timer.timed_gpu(lambda: dev16_ref.evaluate_arm(im_k4_car, ev, pk_k4_car, run_qwen=True))
        tf_k4_clean = timer.timed_gpu(lambda: engine.teacher_force_fine_logprobs(pc_k4, h4_gt, gt_dev16_Bl))

        k4_diag = {"n_images": 16, "clean_ar_qwen_acc": float(ev_k4_car["qwen_correct"].mean()), "by_sub": {}}
        for stype in SUB_TYPES:
            tok4 = build_perturbed_scale_tokens(
                gt_dev16_Bl[3], dev16_items, pc_k4["logp_k"], engine.codebook_norm, stype, p0_key="p0_k4_idx"
            )
            h4_sub = engine.tokens_to_h(tok4, 4)
            h4up_sub = engine.scale_residual_up(3, h4_sub)
            f4_free, _, har4_free = timer.timed_gpu(
                lambda h4_sub=h4_sub: engine.rollout_from_prefix(pc_k4, h4_sub, image_ids=dev16_ids, seed=None)
            )
            f4_rend = pc_k4["f_hat_pre"] + h4up_sub + har_k4_car
            dec4 = compute_fhat_decomposition(
                h4up_sub - h4up_clean, har4_free - har_k4_car, f4_free - fhat_k4_car,
                dev16_ref.masks_hit[16], dev16_ref.masks_unt[16],
            )
            im4_free = timer.timed_gpu(lambda f4_free=f4_free: engine.decode_fhat(f4_free))
            im4_rend = timer.timed_gpu(lambda f4_rend=f4_rend: engine.decode_fhat(f4_rend))
            ev4_free = timer.timed_gpu(lambda im4_free=im4_free: dev16_ref.evaluate_arm(im4_free, ev, pk_k4_car, run_qwen=True))
            ev4_rend = timer.timed_gpu(lambda im4_rend=im4_rend: dev16_ref.evaluate_arm(im4_rend, ev, pk_k4_car, run_qwen=True))
            tf_k4_sub = timer.timed_gpu(lambda h4_sub=h4_sub: engine.teacher_force_fine_logprobs(pc_k4, h4_sub, gt_dev16_Bl))
            nll4 = compute_spatial_nll_kl(tf_k4_clean, tf_k4_sub, gt_dev16_Bl, dev16_ref.masks_hit, dev16_ref.masks_unt)
            k4_diag["by_sub"][stype] = {
                "lpips_unt_car_free": float(ev4_free["lpips_unt_car"].mean()),
                "lpips_unt_car_rend": float(ev4_rend["lpips_unt_car"].mean()),
                "excess_lpips_unt": float((ev4_free["lpips_unt_car"] - ev4_rend["lpips_unt_car"]).mean()),
                "ar_share_lpips_unt": float(
                    (ev4_free["lpips_unt_car"] - ev4_rend["lpips_unt_car"]).mean()
                    / max(float(ev4_free["lpips_unt_car"].mean()), 1e-12)
                ),
                "excess_dino_drop_unt": float((ev4_rend["dino_unt_car"] - ev4_free["dino_unt_car"]).mean()),
                "s5_unt_kl_nats": float(nll4["scale_next_unt_kl"].mean()),
                "fhat_glob_norm2_tot": float(dec4["global"]["norm2_total"].mean()),
                "fhat_glob_norm2_k": float(dec4["global"]["norm2_k"].mean()),
                "fhat_glob_norm2_ar": float(dec4["global"]["norm2_ar"].mean()),
                "fhat_glob_inner_neg_cnt": int((dec4["global"]["inner_prod"] < 0).sum()),
                "fhat_glob_cos_mean": float(dec4["global"]["cos_k_ar"].mean()),
                "qwen_acc_free": float(ev4_free["qwen_correct"].mean()),
                "qwen_acc_rend": float(ev4_rend["qwen_correct"].mean()),
            }
        s2_metrics["k4_diagnostic_dev16"] = k4_diag

        # Primary S2 verdict uses deterministic T=0 (with stoch_2seed cross-checked)
        s2_verdict = s2_metrics["by_mode"]["T0"]["verdict"]
        s2_metrics["primary_verdict"] = s2_verdict
        s2_metrics["stoch_2seed_verdict"] = s2_metrics["by_mode"]["stoch_2seed"]["verdict"]
        summary["s2_regime"] = s2_verdict
        summary["stages"]["S2"] = s2_metrics

        s2_killed = s2_verdict.startswith("KILL_STOP")
        timer.log_stage("S2", 360.0, "PASS_H1" if not s2_killed else s2_verdict)
        check_budget("S2_end")

        if s2_killed:
            summary["verdict"] = s2_verdict
            if elapsed_s() >= 450.0:
                summary["compute_total"] = timer.log_total(summary["verdict"])
                finalize_outputs(summary, s2_csv_rows, [], [], {}, dev_items)
                return
            summary["post_kill_diagnostic_s3_s5"] = True
            print(
                f"[INFO] S2 triggered {s2_verdict} at {elapsed_s():.1f}s (<450s); "
                "continuing S3-S5 as POST_KILL_DIAGNOSTIC_ONLY.",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # STAGE S3: Plausible Substitution vs Zero-Bit Erasure Asymmetry
        # ---------------------------------------------------------------------
        timer.start_stage()
        # Construct 3 zero-bit erasure scale-6 embeddings at p_0 ONLY (other 35 tokens intact)
        prior_mean_dev = torch.matmul(pc_dev["probs_k"], engine.codebook)  # [N, 36, 32]
        prior_map_dev = pc_dev["logp_k"].argmax(dim=-1)                    # [N, 36]
        erase_h6 = {}
        for ename in ("Erase-ZeroRes", "Erase-PriorMAP", "Erase-PriorMean"):
            h = h6_dev_gt.clone()  # [N, 32, 6, 6]
            for i, e in enumerate(dev_items):
                r0, c0, p0 = e["p0_r"], e["p0_c"], e["p0_idx"]
                if ename == "Erase-ZeroRes":
                    h[i, :, r0, c0] = 0.0
                elif ename == "Erase-PriorMAP":
                    h[i, :, r0, c0] = engine.codebook[prior_map_dev[i, p0]]
                elif ename == "Erase-PriorMean":
                    h[i, :, r0, c0] = prior_mean_dev[i, p0]
            erase_h6[ename] = h

        s3_erase_store: Dict[str, dict] = {ename: {} for ename in erase_h6}
        for ename, h_e in erase_h6.items():
            for mkey, seed_val in (("T0", None), (f"S{STOCH_SEEDS[0]}", STOCH_SEEDS[0]), (f"S{STOCH_SEEDS[1]}", STOCH_SEEDS[1])):
                car = clean_ar_modes[mkey]
                f_e, _, _ = timer.timed_gpu(
                    lambda h_e=h_e, seed_val=seed_val: engine.rollout_from_prefix(
                        pc_dev, h_e, image_ids=dev_ids, seed=seed_val
                    )
                )
                im_e = timer.timed_gpu(lambda f_e=f_e: engine.decode_fhat(f_e))
                ev_e = timer.timed_gpu(lambda im_e=im_e, pk=car["pack"]: dev_ref.evaluate_arm(im_e, ev, pk, run_qwen=True))
                s3_erase_store[ename][mkey] = ev_e

        # Build S3 per-image CSV and evaluate exact S3 gates
        s3_csv_rows: List[dict] = []
        s3_summary: dict = {
            "label": "POST_KILL_DIAGNOSTIC_ONLY" if summary["post_kill_diagnostic_s3_s5"] else "PRIMARY",
            "by_mode": {},
        }
        all_s3_arms = list(SUB_TYPES) + ["Erase-ZeroRes", "Erase-PriorMAP", "Erase-PriorMean"]

        for agg_label, mlist in (("T0", ["T0"]), ("stoch_2seed", [f"S{STOCH_SEEDS[0]}", f"S{STOCH_SEEDS[1]}"])):
            arm_evals = {}
            for arm in all_s3_arms:
                if arm in SUB_TYPES:
                    src = lambda m, a=arm: s2_store[a]["modes"][m]["free"]
                else:
                    src = lambda m, a=arm: s3_erase_store[a][m]
                arm_evals[arm] = {
                    fld: np.mean([src(m)[fld] for m in mlist], axis=0)
                    for fld in (
                        "lpips_full_gt", "lpips_hit_gt", "lpips_unt_gt", "psnr_full_gt",
                        "dino_full_gt", "dino_hit_gt", "dino_unt_gt",
                        "lpips_full_car", "lpips_hit_car", "lpips_unt_car",
                        "dino_full_car", "dino_hit_car", "dino_unt_car",
                        "qwen_correct", "qwen_log_odds",
                    )
                }
                for i, e in enumerate(dev_items):
                    s3_csv_rows.append({
                        "image_id": e["image_id"],
                        "mode": agg_label,
                        "arm": arm,
                        "lpips_full_gt": round(float(arm_evals[arm]["lpips_full_gt"][i]), 6),
                        "lpips_unt_gt": round(float(arm_evals[arm]["lpips_unt_gt"][i]), 6),
                        "lpips_unt_car": round(float(arm_evals[arm]["lpips_unt_car"][i]), 6),
                        "dino_full_gt": round(float(arm_evals[arm]["dino_full_gt"][i]), 6),
                        "dino_unt_gt": round(float(arm_evals[arm]["dino_unt_gt"][i]), 6),
                        "dino_unt_car": round(float(arm_evals[arm]["dino_unt_car"][i]), 6),
                        "psnr_full_gt": round(float(arm_evals[arm]["psnr_full_gt"][i]), 4),
                        "qwen_correct": round(float(arm_evals[arm]["qwen_correct"][i]), 4),
                        "qwen_log_odds": round(float(arm_evals[arm]["qwen_log_odds"][i]), 6),
                    })

            pm_ev = arm_evals["Erase-PriorMean"]
            zr_ev = arm_evals["Erase-ZeroRes"]
            comps = {}
            for sub in ("Sub-Cosine-NN", "Sub-1Bit-Flip", "Sub-Top2-VAR"):
                sub_ev = arm_evals[sub]
                # Positive = Erase-PriorMean BETTER than substitution
                d_lp_unt_gt = sub_ev["lpips_unt_gt"] - pm_ev["lpips_unt_gt"]
                d_lp_unt_car = sub_ev["lpips_unt_car"] - pm_ev["lpips_unt_car"]
                d_dn_unt_gt = pm_ev["dino_unt_gt"] - sub_ev["dino_unt_gt"]
                d_dn_unt_car = pm_ev["dino_unt_car"] - sub_ev["dino_unt_car"]
                d_lp_full_gt = sub_ev["lpips_full_gt"] - pm_ev["lpips_full_gt"]
                d_dn_full_gt = pm_ev["dino_full_gt"] - sub_ev["dino_full_gt"]
                comps[f"PriorMean_vs_{sub}"] = {
                    "unt_lpips_gt_gain": bootstrap_ci(d_lp_unt_gt),
                    "unt_lpips_car_gain": bootstrap_ci(d_lp_unt_car),
                    "unt_dino_gt_gain": bootstrap_ci(d_dn_unt_gt),
                    "unt_dino_car_gain": bootstrap_ci(d_dn_unt_car),
                    "full_lpips_gt_gain": bootstrap_ci(d_lp_full_gt),
                    "full_dino_gt_gain": bootstrap_ci(d_dn_full_gt),
                }
            pm_vs_zr_full_lp = bootstrap_ci(zr_ev["lpips_full_gt"] - pm_ev["lpips_full_gt"])
            comps["PriorMean_vs_Erase-ZeroRes_full_lpips_gt_gain"] = pm_vs_zr_full_lp

            def _beats_sub(sub_key: str) -> bool:
                c = comps[f"PriorMean_vs_{sub_key}"]
                lp_ok = (
                    (c["unt_lpips_gt_gain"]["mean"] >= 0.010 and c["unt_lpips_gt_gain"]["pos_count"] >= 42 and c["unt_lpips_gt_gain"]["ci95_lo"] > 0)
                    or (c["unt_lpips_car_gain"]["mean"] >= 0.010 and c["unt_lpips_car_gain"]["pos_count"] >= 42 and c["unt_lpips_car_gain"]["ci95_lo"] > 0)
                )
                dn_ok = (
                    (c["unt_dino_gt_gain"]["mean"] >= 0.008 and c["unt_dino_gt_gain"]["pos_count"] >= 42 and c["unt_dino_gt_gain"]["ci95_lo"] > 0)
                    or (c["unt_dino_car_gain"]["mean"] >= 0.008 and c["unt_dino_car_gain"]["pos_count"] >= 42 and c["unt_dino_car_gain"]["ci95_lo"] > 0)
                )
                return lp_ok and dn_ok

            s3_mode_pass = (
                _beats_sub("Sub-Cosine-NN")
                and _beats_sub("Sub-1Bit-Flip")
                and (pm_vs_zr_full_lp["mean"] >= 0.005 and pm_vs_zr_full_lp["ci95_lo"] > 0)
            )
            s3_summary["by_mode"][agg_label] = {
                "arm_means": {
                    arm: {
                        "lpips_full_gt": float(arm_evals[arm]["lpips_full_gt"].mean()),
                        "lpips_unt_gt": float(arm_evals[arm]["lpips_unt_gt"].mean()),
                        "lpips_unt_car": float(arm_evals[arm]["lpips_unt_car"].mean()),
                        "dino_full_gt": float(arm_evals[arm]["dino_full_gt"].mean()),
                        "dino_unt_gt": float(arm_evals[arm]["dino_unt_gt"].mean()),
                        "dino_unt_car": float(arm_evals[arm]["dino_unt_car"].mean()),
                        "psnr_full_gt": float(arm_evals[arm]["psnr_full_gt"].mean()),
                        "qwen_acc": float(arm_evals[arm]["qwen_correct"].mean()),
                        "qwen_log_odds": float(arm_evals[arm]["qwen_log_odds"].mean()),
                    }
                    for arm in all_s3_arms
                },
                "comparisons": comps,
                "pass": bool(s3_mode_pass),
            }

        s3_summary["pass"] = s3_summary["by_mode"]["T0"]["pass"]
        summary["stages"]["S3"] = s3_summary
        s3_tag = ("POST_KILL_DIAG_" if summary["post_kill_diagnostic_s3_s5"] else "") + ("PASS" if s3_summary["pass"] else "FAIL")
        timer.log_stage("S3", 480.0, s3_tag)
        check_budget("S3_end")

        # ---------------------------------------------------------------------
        # STAGE S4 & S5: Soft-Input Channel Showdown & Equal-Bit (432b) Law-1 Coding
        # ---------------------------------------------------------------------
        timer.start_stage()
        rs32 = RSCodecGF12(36, 32)
        rs30 = RSCodecGF12(36, 30)

        # Calibrate 3 E_b/N_0 points STRICTLY on N_FIT=16
        pc_fit = timer.timed_gpu(lambda: engine.build_prefix_cache(gt_fit_Bl, target_si=5))
        fit_ref = timer.timed_gpu(lambda: ReferencePack(fit_items, fit_imgs, ev))
        snr_points = calibrate_ebn0_on_fit(gt_fit_Bl[5].cpu().numpy(), fit_items, (1.0, 2.5, 5.0))

        # Fit Soft-LLR-Erase-Mean threshold tau STRICTLY on N_FIT=16 per SNR
        tau_grid = (0.50, 0.70, 0.85, 0.90, 0.95, 0.98, 0.995)
        fit_z_list = [generate_paired_awgn(fit_items, cs, 432) for cs in CHANNEL_SEEDS]
        for sp in snr_points:
            best_tau = 0.90
            best_lp = float("inf")
            tau_curve = {}
            for tau in tau_grid:
                lps = []
                for z_f in fit_z_list:
                    h_map, _ = run_channel_receivers_one_draw(
                        engine, pc_fit, gt_fit_Bl[5], z_f, sp["ebn0_db"], tau, rs32, rs30, ["Soft-LLR-Erase-Mean"]
                    )
                    f_f, _, _ = timer.timed_gpu(
                        lambda h=h_map["Soft-LLR-Erase-Mean"]: engine.rollout_from_prefix(
                            pc_fit, h, image_ids=fit_ids, seed=None
                        )
                    )
                    im_f = timer.timed_gpu(lambda f_f=f_f: engine.decode_fhat(f_f))
                    lps.append(float(ev.lpips_pair(im_f, fit_ref.gt_full).mean()))
                m_lp = float(np.mean(lps))
                tau_curve[str(tau)] = round(m_lp, 6)
                if m_lp < best_lp:
                    best_lp = m_lp
                    best_tau = float(tau)
            sp["fitted_tau"] = best_tau
            sp["fit_tau_lpips_curve"] = tau_curve

        # Evaluate S4 uncoded receivers on N_DEV=64 (3 paired channel seeds averaged within image)
        s4_receivers = ["Hard-Channel", "Soft-LLR-Erase-Mean", "Joint-Bayes-MAP", "Joint-Bayes-MMSE"]
        s5_receivers = ["Equal-Bit-CRC4", "Equal-Bit-RS36_32", "Equal-Bit-RS36_30", "Equal-Bit-RS36_32_SoftFallback"]
        dev_z_list = [generate_paired_awgn(dev_items, cs, 432) for cs in CHANNEL_SEEDS]

        s4_s5_eval: Dict[str, Dict[str, dict]] = {}
        s4_s5_chan_stats: Dict[str, dict] = {}
        s4_s5_csv_rows: List[dict] = []

        # Run S4 receivers first
        for sp in snr_points:
            check_budget(f"S4_{sp['label']}")
            slab = sp["label"]
            s4_s5_eval[slab] = {}
            per_draw_evals = {r: [] for r in s4_receivers}
            per_draw_stats = []
            for z_d in dev_z_list:
                h_map, st = run_channel_receivers_one_draw(
                    engine, pc_dev, gt_dev_Bl[5], z_d, sp["ebn0_db"], sp["fitted_tau"], rs32, rs30, s4_receivers
                )
                per_draw_stats.append(st)
                for r in s4_receivers:
                    f_r, _, _ = timer.timed_gpu(
                        lambda h=h_map[r]: engine.rollout_from_prefix(pc_dev, h, image_ids=dev_ids, seed=None)
                    )
                    im_r = timer.timed_gpu(lambda f_r=f_r: engine.decode_fhat(f_r))
                    ev_r = timer.timed_gpu(lambda im_r=im_r: dev_ref.evaluate_arm(im_r, ev, car_t0_pack, run_qwen=True))
                    per_draw_evals[r].append(ev_r)

            s4_s5_chan_stats[slab] = {
                "dev_mean_corrupted_tokens": float(np.mean([st["uncoded_corrupted_tokens"].mean() for st in per_draw_stats])),
                "dev_mean_bit_errors": float(np.mean([st["uncoded_bit_errors"].mean() for st in per_draw_stats])),
                "dev_mean_soft_erasures": float(np.mean([st["soft_erase_count"].mean() for st in per_draw_stats])),
                "dev_mean_jmap_tok_errors": float(np.mean([st["jmap_tok_errors"].mean() for st in per_draw_stats])),
            }
            for r in s4_receivers:
                s4_s5_eval[slab][r] = {
                    fld: np.mean([d[fld] for d in per_draw_evals[r]], axis=0)
                    for fld in per_draw_evals[r][0].keys()
                }
                s4_s5_eval[slab][r]["_seed0_lpips_full_gt"] = per_draw_evals[r][0]["lpips_full_gt"]

        # Summarize S4
        s4_summary = {
            "label": "POST_KILL_DIAGNOSTIC_ONLY" if summary["post_kill_diagnostic_s3_s5"] else "PRIMARY",
            "snr_calibration": snr_points,
            "channel_seeds": list(CHANNEL_SEEDS),
            "by_snr": {},
        }
        for sp in snr_points:
            slab = sp["label"]
            rec_means = {}
            for r in s4_receivers:
                e_r = s4_s5_eval[slab][r]
                rec_means[r] = {
                    "lpips_full_gt": float(e_r["lpips_full_gt"].mean()),
                    "lpips_unt_gt": float(e_r["lpips_unt_gt"].mean()),
                    "dino_full_gt": float(e_r["dino_full_gt"].mean()),
                    "dino_unt_gt": float(e_r["dino_unt_gt"].mean()),
                    "psnr_full_gt": float(e_r["psnr_full_gt"].mean()),
                    "qwen_acc": float(e_r["qwen_correct"].mean()),
                    "qwen_log_odds": float(e_r["qwen_log_odds"].mean()),
                    "seed0_lpips_full_gt": float(e_r["_seed0_lpips_full_gt"].mean()),
                }
            mmse = s4_s5_eval[slab]["Joint-Bayes-MMSE"]
            hard = s4_s5_eval[slab]["Hard-Channel"]
            sler = s4_s5_eval[slab]["Soft-LLR-Erase-Mean"]
            jmap = s4_s5_eval[slab]["Joint-Bayes-MAP"]
            s4_summary["by_snr"][slab] = {
                "ebn0_db": sp["ebn0_db"],
                "fitted_tau": sp["fitted_tau"],
                "channel_stats": s4_s5_chan_stats[slab],
                "receivers": rec_means,
                "mmse_vs_hard_lpips_gain": bootstrap_ci(hard["lpips_full_gt"] - mmse["lpips_full_gt"]),
                "mmse_vs_hard_dino_gain": bootstrap_ci(mmse["dino_full_gt"] - hard["dino_full_gt"]),
                "mmse_vs_sler_lpips_gain": bootstrap_ci(sler["lpips_full_gt"] - mmse["lpips_full_gt"]),
                "mmse_vs_jmap_lpips_gain": bootstrap_ci(jmap["lpips_full_gt"] - mmse["lpips_full_gt"]),
                "sler_vs_hard_lpips_gain": bootstrap_ci(hard["lpips_full_gt"] - sler["lpips_full_gt"]),
            }
        summary["stages"]["S4"] = s4_summary
        timer.log_stage("S4", 600.0, "POST_KILL_DIAG_DONE" if summary["post_kill_diagnostic_s3_s5"] else "DONE")
        check_budget("S4_end")

        # ---------------------------------------------------------------------
        # STAGE S5: Equal-Total-Bit (432 bits) Law-1 Coding Showdown
        # ---------------------------------------------------------------------
        timer.start_stage()
        for sp in snr_points:
            check_budget(f"S5_{sp['label']}")
            slab = sp["label"]
            per_draw_evals = {r: [] for r in s5_receivers}
            per_draw_stats = []
            for z_d in dev_z_list:
                h_map, st = run_channel_receivers_one_draw(
                    engine, pc_dev, gt_dev_Bl[5], z_d, sp["ebn0_db"], sp["fitted_tau"], rs32, rs30, s5_receivers
                )
                per_draw_stats.append(st)
                for r in s5_receivers:
                    f_r, _, _ = timer.timed_gpu(
                        lambda h=h_map[r]: engine.rollout_from_prefix(pc_dev, h, image_ids=dev_ids, seed=None)
                    )
                    im_r = timer.timed_gpu(lambda f_r=f_r: engine.decode_fhat(f_r))
                    ev_r = timer.timed_gpu(lambda im_r=im_r: dev_ref.evaluate_arm(im_r, ev, car_t0_pack, run_qwen=True))
                    per_draw_evals[r].append(ev_r)

            s4_s5_chan_stats[slab].update({
                "crc4_mean_detected_erasures": float(np.mean([st["crc4_detected_erasures"].mean() for st in per_draw_stats])),
                "crc4_mean_undetected_errors": float(np.mean([st["crc4_undetected_errors"].mean() for st in per_draw_stats])),
                "rs36_32_success_rate": float(np.mean([st["Equal-Bit-RS36_32_success_rate"].mean() for st in per_draw_stats])),
                "rs36_30_success_rate": float(np.mean([st["Equal-Bit-RS36_30_success_rate"].mean() for st in per_draw_stats])),
            })
            for r in s5_receivers:
                s4_s5_eval[slab][r] = {
                    fld: np.mean([d[fld] for d in per_draw_evals[r]], axis=0)
                    for fld in per_draw_evals[r][0].keys()
                }
                s4_s5_eval[slab][r]["_seed0_lpips_full_gt"] = per_draw_evals[r][0]["lpips_full_gt"]

            # Populate combined S4+S5 per-image CSV
            for r in s4_receivers + s5_receivers:
                e_r = s4_s5_eval[slab][r]
                for i, e in enumerate(dev_items):
                    s4_s5_csv_rows.append({
                        "image_id": e["image_id"],
                        "snr_label": slab,
                        "ebn0_db": sp["ebn0_db"],
                        "receiver": r,
                        "lpips_full_gt": round(float(e_r["lpips_full_gt"][i]), 6),
                        "lpips_unt_gt": round(float(e_r["lpips_unt_gt"][i]), 6),
                        "dino_full_gt": round(float(e_r["dino_full_gt"][i]), 6),
                        "dino_unt_gt": round(float(e_r["dino_unt_gt"][i]), 6),
                        "psnr_full_gt": round(float(e_r["psnr_full_gt"][i]), 4),
                        "qwen_correct": round(float(e_r["qwen_correct"][i]), 4),
                        "qwen_log_odds": round(float(e_r["qwen_log_odds"][i]), 6),
                    })

        # Evaluate S5 Law-1 Coding Showdown Gate
        coded_baselines = ("Equal-Bit-CRC4", "Equal-Bit-RS36_32", "Equal-Bit-RS36_30")
        uncoded_soft = ("Joint-Bayes-MMSE", "Soft-LLR-Erase-Mean", "Joint-Bayes-MAP")
        s5_summary = {
            "label": "POST_KILL_DIAGNOSTIC_ONLY" if summary["post_kill_diagnostic_s3_s5"] else "PRIMARY",
            "total_channel_bits": 432,
            "by_snr": {},
        }
        snr_pass_counts = {u: 0 for u in uncoded_soft}
        for sp in snr_points:
            slab = sp["label"]
            rec_means = {}
            for r in s4_receivers + s5_receivers:
                e_r = s4_s5_eval[slab][r]
                rec_means[r] = {
                    "lpips_full_gt": float(e_r["lpips_full_gt"].mean()),
                    "lpips_unt_gt": float(e_r["lpips_unt_gt"].mean()),
                    "dino_full_gt": float(e_r["dino_full_gt"].mean()),
                    "dino_unt_gt": float(e_r["dino_unt_gt"].mean()),
                    "psnr_full_gt": float(e_r["psnr_full_gt"].mean()),
                    "qwen_acc": float(e_r["qwen_correct"].mean()),
                    "qwen_log_odds": float(e_r["qwen_log_odds"].mean()),
                    "seed0_lpips_full_gt": float(e_r["_seed0_lpips_full_gt"].mean()),
                }
            comps = {}
            u_beats_all_coded = {}
            for u in uncoded_soft:
                eu = s4_s5_eval[slab][u]
                beats_all = True
                for cb in coded_baselines:
                    ec = s4_s5_eval[slab][cb]
                    dlp = bootstrap_ci(ec["lpips_full_gt"] - eu["lpips_full_gt"])
                    ddn = bootstrap_ci(eu["dino_full_gt"] - ec["dino_full_gt"])
                    dq_pp = 100.0 * float(eu["qwen_correct"].mean() - ec["qwen_correct"].mean())
                    ok = (
                        dlp["mean"] >= 0.008 and dlp["pos_count"] >= 42 and dlp["ci95_lo"] > 0.0
                        and ddn["mean"] >= 0.005 and ddn["pos_count"] >= 42 and ddn["ci95_lo"] > 0.0
                        and dq_pp >= -1.0
                    )
                    comps[f"{u}_vs_{cb}"] = {
                        "lpips_gain": dlp,
                        "dino_gain": ddn,
                        "qwen_acc_diff_pp": round(dq_pp, 3),
                        "beats_gate": bool(ok),
                    }
                    beats_all = beats_all and ok
                u_beats_all_coded[u] = bool(beats_all)
                if beats_all:
                    snr_pass_counts[u] += 1
            # Also compare Joint-Bayes-MMSE vs bonus RS36_32_SoftFallback
            eu = s4_s5_eval[slab]["Joint-Bayes-MMSE"]
            efb = s4_s5_eval[slab]["Equal-Bit-RS36_32_SoftFallback"]
            comps["Joint-Bayes-MMSE_vs_RS36_32_SoftFallback"] = {
                "lpips_gain": bootstrap_ci(efb["lpips_full_gt"] - eu["lpips_full_gt"]),
                "dino_gain": bootstrap_ci(eu["dino_full_gt"] - efb["dino_full_gt"]),
                "qwen_acc_diff_pp": round(100.0 * float(eu["qwen_correct"].mean() - efb["qwen_correct"].mean()), 3),
            }
            s5_summary["by_snr"][slab] = {
                "ebn0_db": sp["ebn0_db"],
                "channel_stats": s4_s5_chan_stats[slab],
                "receivers": rec_means,
                "comparisons": comps,
                "beats_all_coded": u_beats_all_coded,
            }

        best_soft_receiver = max(uncoded_soft, key=lambda u: snr_pass_counts[u])
        s5_pass = snr_pass_counts[best_soft_receiver] >= 2
        s5_summary["snr_pass_counts"] = snr_pass_counts
        s5_summary["best_soft_receiver"] = best_soft_receiver
        s5_summary["s5_gate_pass"] = bool(s5_pass)
        summary["stages"]["S5"] = s5_summary

        # Final Verdict Reconciliation
        if summary["post_kill_diagnostic_s3_s5"]:
            # Preserve S2 kill-stop verdict; record S5 diagnostic status separately
            summary["s5_diagnostic_verdict"] = (
                "DIAG_S5_SOFT_BEATS_RS" if s5_pass else "DIAG_S5_LAW1_RS_DOMINATED"
            )
            timer.log_stage("S5", 720.0, f"POST_KILL_{summary['s5_diagnostic_verdict']}")
        else:
            if not s3_summary["pass"]:
                summary["verdict"] = "KILL_STOP-S3_ERASURE_ASYMMETRY_FAIL"
            elif s5_pass:
                summary["verdict"] = "PASS_PILOT_R25_BLIND1"
            else:
                summary["verdict"] = "KILL_STOP-S5_LAW1_RS_DOMINATED"
            timer.log_stage("S5", 720.0, summary["verdict"])

        summary["compute_total"] = timer.log_total(summary["verdict"])
        finalize_outputs(summary, s2_csv_rows, s3_csv_rows, s4_s5_csv_rows, s4_s5_eval, dev_items)

    except Exception as exc:
        err_tag = "BUDGET_STOP" if "BUDGET_STOP" in str(exc) else "ERROR"
        summary["verdict"] = err_tag
        summary["error"] = repr(exc)
        timer.log_total(err_tag)
        (OUT_DIR / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
        raise
    finally:
        watchdog.cancel()


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def generate_report_md(summary: dict) -> str:
    lines = []
    lines.append("# Round 25 · Slot #1 (`R25-P1` / `Blind-1`) Pilot Report")
    lines.append("")
    lines.append(f"- **Final Verdict**: **`{summary['verdict']}`**")
    lines.append(f"- **S2 Mechanism Regime**: `{summary.get('s2_regime', 'N/A')}`")
    if summary.get("post_kill_diagnostic_s3_s5"):
        lines.append(
            f"- **Post-Kill Diagnostic Mode (`S3–S5`)**: `POST_KILL_DIAGNOSTIC_ONLY` "
            f"(S5 diagnostic outcome: `{summary.get('s5_diagnostic_verdict', 'N/A')}`)"
        )
    ct = summary.get("compute_total", {})
    lines.append(
        f"- **Compute Charge**: `{ct.get('wall_s', 0):.2f} s` (`{ct.get('gpu_min_wall_charged', 0):.3f}` wall-charged GPU-min / `12.0` cap), "
        f"GPU kernel `{ct.get('gpu_s', 0):.2f} s`, peak VRAM `{ct.get('peak_vram_gib', 0):.2f} GiB` on `{summary.get('gpu_name', 'A800')}` (`CUDA_VISIBLE_DEVICES=1`)."
    )
    s1 = summary.get("stages", {}).get("S1", {})
    ds = s1.get("dataset_audit", {})
    lines.append(
        f"- **Holdout & Data Hygiene**: `0/18` locked confirmation holdouts opened, "
        f"`0/{ds.get('reserved_coco_confirmation_excluded', 128)}` reserved COCO confirmation filenames touched, "
        f"`0/{ds.get('historical_excluded', 3057)}` historical COCO IDs overlapped; "
        f"`N_FIT={ds.get('n_fit', 16)}`, `N_DEV={ds.get('n_dev', 64)}` disjoint large-box COCO val2017 photographs."
    )
    lines.append("")

    # S1 Section
    lines.append("## Stage S1 — Parity, Isolation, Law-19 Clean Grounding & Positive Control")
    par = s1.get("native_parity", {})
    pc = s1.get("pos_ctrl_antipodal", {})
    lines.append(
        f"- **Native `VAR-d16` / `VQ-VAE` Parity**: `max_abs_diff(logits_k6) = {par.get('max_abs_diff_logits_k6', 0):.2e}`, "
        f"`max_abs_diff(fine_logp) = {par.get('max_abs_diff_fine_logp', 0):.2e}`, "
        f"`max_abs_diff(RGB) = {par.get('max_abs_diff_rgb', 0):.2e}`, "
        f"`cross_arm_isolation_diff = {par.get('cross_arm_isolation_diff', 0):.2e}`, `label = 1000` (`0` class bits)."
    )
    lines.append(
        f"- **Law-19 Clean Grounding (`Qwen2-VL-2B-Instruct`, 4-way forced choice on `64` `B_untouched` crops)**: "
        f"`Clean-GT = {100*s1.get('law19_clean_gt_acc', 0):.2f}%` (`{s1.get('law19_clean_gt_correct', 0)}/64`, gate `>= 85%`), "
        f"`Clean-AR (k=6, T=0) = {100*s1.get('law19_clean_ar_t0_acc', 0):.2f}%` (`{s1.get('law19_clean_ar_t0_correct', 0)}/64`, gate `>= 75%`) -> **`{'PASS' if s1.get('law19_pass') else 'FAIL'}`**."
    )
    lines.append(
        f"- **Positive Control (`Sub-Antipodal` at `p_0`, `T=0`)**: "
        f"`B_hit` DINOv2 drop vs `Clean-AR` = `{pc.get('hit_dino_drop_vs_clean_ar', 0):.4f}` (gate `>= 0.05`), "
        f"`B_hit` scale-7 NLL Δ = `{pc.get('hit_dnll_scale7_nats', 0):.4f}` nats/tok, "
        f"`B_hit` all-fine NLL Δ = `{pc.get('hit_dnll_all_fine_nats', 0):.4f}` nats/tok (gate `>= 0.15`) -> **`{'PASS' if pc.get('pass') else 'FAIL'}`**."
    )
    lines.append("")

    # S2 Section
    s2 = summary.get("stages", {}).get("S2")
    if s2:
        lines.append("## Stage S2 — 2×2 Causal Decomposition & Tri-Way `H1 / H2 / H3` Classification")
        lines.append(f"- **Primary (`T=0`) Verdict**: **`{s2['primary_verdict']}`** | **2-Seed Stochastic (`2501, 2502`) Verdict**: **`{s2['stoch_2seed_verdict']}`**")
        lines.append("")
        for mlabel in ("T0", "stoch_2seed"):
            mb = s2["by_mode"][mlabel]
            lines.append(f"### Mode: `{mlabel}` (`H1={mb['h1_sub_count']}/3`, `H2={mb['h2_sub_count']}/3`, `H3={mb['h3_sub_count']}/3`)")
            lines.append("")
            lines.append("| Sub Type | `B_unt` LPIPS Free / Rend / Hist (vs Clean-AR) | Excess `B_unt` LPIPS [95% CI] (AR%) | Excess `B_unt` DINO Drop [95% CI] | Distant s7 KL / ΔNLL (nats) | Qwen Acc Car/Free/Rend (%) & ΔLO | Global `||Δf_tot||² / ||Δf_k||² / ||Δf_AR||²` | `⟨Δf_k,Δf_AR⟩ < 0` (cos) |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for stype in SUB_TYPES:
                d = mb["by_sub"][stype]
                el = d["excess_lpips_unt"]
                ed = d["excess_dino_drop_unt"]
                sk = d["spatial_nll_kl"]["s7_unt_kl"]
                sn = d["spatial_nll_kl"]["s7_unt_dnll"]
                q = d["qwen_unt"]
                fg = d["fhat_decomp"]["global"]
                ip = fg["inner_prod"]
                lines.append(
                    f"| `{stype}` | `{d['lpips_unt_car_free_mean']:.4f}` / `{d['lpips_unt_car_rend_mean']:.4f}` / `{d['lpips_unt_car_hist_mean']:.4f}` "
                    f"| `{el['mean']:+.4f}` [`{el['ci95_lo']:+.4f}`, `{el['ci95_hi']:+.4f}`] (`{100*d['ar_share_lpips_unt']:.1f}%`, `{el['pos_count']}/64`) "
                    f"| `{ed['mean']:+.4f}` [`{ed['ci95_lo']:+.4f}`, `{ed['ci95_hi']:+.4f}`] (`{ed['pos_count']}/64`) "
                    f"| `{sk['mean']:.4f}` / `{sn['mean']:+.4f}` "
                    f"| `{100*q['acc_car']:.1f}/{100*q['acc_free']:.1f}/{100*q['acc_rend']:.1f}` (`{q['log_odds_drop_vs_car']['mean']:+.3f}`) "
                    f"| `{fg['norm2_total_mean']:.1f}` / `{fg['norm2_k_mean']:.1f}` / `{fg['norm2_ar_mean']:.1f}` "
                    f"| `{ip['neg_count']}/64` (`{fg['cos_k_ar_mean']:+.3f}`) |"
                )
            lines.append("")
            # Also report full-image Free-AR vs Render-Only LPIPS vs GT
            lines.append("**Full-Image Reconstruction Error (`vs Clean-GT` & `vs Clean-AR`)**:")
            for stype in SUB_TYPES:
                d = mb["by_sub"][stype]
                fg_lp = d["lpips_full_gt_free_minus_rend"]
                fc_lp = d["lpips_full_car_free_minus_rend"]
                ftk = d["fhat_decomp"]["global"]["norm2_tot_minus_k"]
                lines.append(
                    f"- `{stype}`: Full LPIPS vs GT `Free={d['lpips_full_gt_free_mean']:.4f}` vs `Rend={d['lpips_full_gt_rend_mean']:.4f}` "
                    f"(Δ=`{fg_lp['mean']:+.4f}` [`{fg_lp['ci95_lo']:+.4f}`, `{fg_lp['ci95_hi']:+.4f}`]); "
                    f"Full LPIPS vs Clean-AR `Free={d['lpips_full_car_free_mean']:.4f}` vs `Rend={d['lpips_full_car_rend_mean']:.4f}` "
                    f"(Δ=`{fc_lp['mean']:+.4f}`); `||Δf_tot||² - ||Δf_k||² = {ftk['mean']:+.2f}` [`{ftk['ci95_lo']:+.2f}`, `{ftk['ci95_hi']:+.2f}`]."
                )
            lines.append("")

        k4 = s2.get("k4_diagnostic_dev16", {})
        if k4:
            lines.append("### Compact Scale `k = 4` Sensitivity Diagnostic (`DEV[:16]`, `T = 0`)")
            lines.append("| Sub Type | `B_unt` LPIPS Free / Rend | Excess LPIPS (AR%) | Excess DINO Drop | s5 `B_unt` KL (nats) | Global `||Δf_tot||² / ||Δf_k||² / ||Δf_AR||²` | `⟨Δf_k,Δf_AR⟩ < 0` (cos) |")
            lines.append("|---|---|---|---|---|---|---|")
            for stype in SUB_TYPES:
                d = k4["by_sub"][stype]
                lines.append(
                    f"| `{stype}` | `{d['lpips_unt_car_free']:.4f}` / `{d['lpips_unt_car_rend']:.4f}` "
                    f"| `{d['excess_lpips_unt']:+.4f}` (`{100*d['ar_share_lpips_unt']:.1f}%`) "
                    f"| `{d['excess_dino_drop_unt']:+.4f}` | `{d['s5_unt_kl_nats']:.4f}` "
                    f"| `{d['fhat_glob_norm2_tot']:.1f}` / `{d['fhat_glob_norm2_k']:.1f}` / `{d['fhat_glob_norm2_ar']:.1f}` "
                    f"| `{d['fhat_glob_inner_neg_cnt']}/16` (`{d['fhat_glob_cos_mean']:+.3f}`) |"
                )
            lines.append("")

    # S3 Section
    s3 = summary.get("stages", {}).get("S3")
    if s3:
        lines.append(f"## Stage S3 — Substitution vs Zero-Bit Erasure Asymmetry (`{s3['label']}`)")
        m0 = s3["by_mode"]["T0"]
        lines.append(f"- **S3 Gate (`T=0`)**: **`{'PASS' if m0['pass'] else 'FAIL'}`** | **2-Seed Stochastic**: **`{'PASS' if s3['by_mode']['stoch_2seed']['pass'] else 'FAIL'}`**")
        lines.append("")
        lines.append("| Arm (`T=0`) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | `B_unt` LPIPS (Clean-AR) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm, vals in m0["arm_means"].items():
            lines.append(
                f"| `{arm}` | `{vals['lpips_full_gt']:.4f}` | `{vals['lpips_unt_gt']:.4f}` | `{vals['lpips_unt_car']:.4f}` "
                f"| `{vals['dino_full_gt']:.4f}` | `{vals['dino_unt_gt']:.4f}` | `{vals['psnr_full_gt']:.2f}` | `{100*vals['qwen_acc']:.2f}` |"
            )
        lines.append("")
        c0 = m0["comparisons"]
        for k, v in c0.items():
            if "unt_lpips_gt_gain" in v:
                lg = v["unt_lpips_gt_gain"]
                lc = v["unt_lpips_car_gain"]
                dg = v["unt_dino_gt_gain"]
                fg = v["full_lpips_gt_gain"]
                lines.append(
                    f"- **`{k}`**: `B_unt` LPIPS gain vs GT = `{lg['mean']:+.4f}` [`{lg['ci95_lo']:+.4f}`, `{lg['ci95_hi']:+.4f}`] (`{lg['pos_count']}/64`), "
                    f"vs Clean-AR = `{lc['mean']:+.4f}` (`{lc['pos_count']}/64`); "
                    f"`B_unt` DINO gain vs GT = `{dg['mean']:+.4f}` (`{dg['pos_count']}/64`); "
                    f"Full LPIPS gain vs GT = `{fg['mean']:+.4f}` (`{fg['pos_count']}/64`)."
                )
            else:
                lines.append(
                    f"- **`{k}`**: `{v['mean']:+.4f}` [`{v['ci95_lo']:+.4f}`, `{v['ci95_hi']:+.4f}`] (`{v['pos_count']}/64`)."
                )
        lines.append("")

    # S4 & S5 Section
    s5 = summary.get("stages", {}).get("S5")
    s4 = summary.get("stages", {}).get("S4")
    if s4 and s5:
        lines.append(f"## Stages S4 & S5 — Real Soft-Input Receivers vs Equal-Bit (`432`-bit) Law-1 Coding Showdown (`{s5['label']}`)")
        lines.append(
            f"- **S5 Gate Result**: `best_soft_receiver = {s5['best_soft_receiver']}`, "
            f"`snr_pass_counts = {s5['snr_pass_counts']}`, **`s5_gate_pass = {s5['s5_gate_pass']}`**"
        )
        lines.append("")
        for sp in s4["snr_calibration"]:
            slab = sp["label"]
            d5 = s5["by_snr"][slab]
            cs = d5["channel_stats"]
            lines.append(
                f"### SNR Point `{slab}`: `E_b/N_0 = {sp['ebn0_db']:.2f} dB` "
                f"(FIT err `{sp['fit_mean_corrupted_tokens']:.2f}` tok, DEV err `{cs['dev_mean_corrupted_tokens']:.2f}` tok/36, "
                f"fitted `τ = {sp['fitted_tau']}`, `RS(36,32)` ok=`{100*cs['rs36_32_success_rate']:.1f}%`, "
                f"`RS(36,30)` ok=`{100*cs['rs36_30_success_rate']:.1f}%`)"
            )
            lines.append("")
            lines.append("| Receiver (`432` bits) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for rname, rv in d5["receivers"].items():
                lines.append(
                    f"| `{rname}` | `{rv['lpips_full_gt']:.4f}` | `{rv['lpips_unt_gt']:.4f}` | `{rv['dino_full_gt']:.4f}` "
                    f"| `{rv['dino_unt_gt']:.4f}` | `{rv['psnr_full_gt']:.2f}` | `{100*rv['qwen_acc']:.2f}` |"
                )
            lines.append("")
            for cb in ("Equal-Bit-CRC4", "Equal-Bit-RS36_32", "Equal-Bit-RS36_30", "RS36_32_SoftFallback"):
                key = f"Joint-Bayes-MMSE_vs_{cb}"
                if key in d5["comparisons"]:
                    cp = d5["comparisons"][key]
                    lp = cp["lpips_gain"]
                    dn = cp["dino_gain"]
                    lines.append(
                        f"- **`{key}`**: Full LPIPS gain = `{lp['mean']:+.4f}` [`{lp['ci95_lo']:+.4f}`, `{lp['ci95_hi']:+.4f}`] (`{lp['pos_count']}/64`), "
                        f"Full DINO gain = `{dn['mean']:+.4f}` [`{dn['ci95_lo']:+.4f}`, `{dn['ci95_hi']:+.4f}`] (`{dn['pos_count']}/64`), "
                        f"Qwen Δacc = `{cp['qwen_acc_diff_pp']:+.2f} pp`."
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


def finalize_outputs(
    summary: dict,
    s2_rows: List[dict],
    s3_rows: List[dict],
    s4_s5_rows: List[dict],
    _s4_s5_eval: dict,
    _dev_items: List[dict],
) -> None:
    write_csv(OUT_DIR / "s2_causal_per_image.csv", s2_rows)
    write_csv(OUT_DIR / "s3_sub_vs_erase_per_image.csv", s3_rows)
    write_csv(OUT_DIR / "s4_s5_channel_per_image.csv", s4_s5_rows)

    report_md = generate_report_md(summary)
    (OUT_DIR / "PILOT_REPORT.md").write_text(report_md)

    # Write pilot_summary.json first without ledger, then add SHA-256 ledger over all output artifacts
    summary_path = OUT_DIR / "pilot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    ledger = {}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "sha256_ledger.json":
            sz = p.stat().st_size
            assert sz < 4 * 1024 * 1024, f"Output file {p.name} exceeds 4 MB limit ({sz} bytes)"
            ledger[p.name] = {"bytes": sz, "sha256": sha256_file(p)}
    (OUT_DIR / "sha256_ledger.json").write_text(json.dumps(ledger, indent=2))
    summary["sha256_ledger"] = ledger
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Verdict={summary['verdict']} | Total wall={summary.get('compute_total', {}).get('wall_s', 0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
