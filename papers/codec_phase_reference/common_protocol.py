"""Pre-registered disjoint blind-test datasets, frozen phase-information witnesses,
and shared evaluation helpers for 'When Can a Frozen Neural Codec Serve as a Phase Reference?'.

Strictly read-only shared module for parallel Round-2 & Round-3 workers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from tier12_common import (
    ImageEvaluator,
    atomic_json_dump,
    load_coco,
    load_imagenet300,
    load_kodak24,
    load_official_swinjscc,
    paired_bootstrap_ci,
    setup_offline_env,
    swinjscc_decode,
    swinjscc_encode,
)
from tier12_common.paths import LIULU_BASE

OPENIMAGES_POS = LIULU_BASE / "public_vision_datasets/openimages/pos"


def _crop_rgb256(path: Path) -> torch.Tensor:
    with Image.open(path) as src:
        im = src.convert("RGB")
        side = min(im.size)
        if side < 256:
            im = im.resize((max(im.width, 256), max(im.height, 256)), Image.Resampling.BICUBIC)
            side = min(im.size)
        x, y = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((x, y, x + side, y + side)).resize((256, 256), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)


def load_coco_blindtest(count: int = 200) -> torch.Tensor:
    """Strictly disjoint COCO val2017 slice (offset=1000 under seed=42; diagnostic set used offset=0..199)."""
    return load_coco("val2017", count=count, size=256, seed=42, offset=1000)


def load_openimages_blindtest(count: int = 100, seed: int = 20261227) -> torch.Tensor:
    """Strictly disjoint OpenImages natural photographs center-cropped & resized to 256x256."""
    files = sorted(OPENIMAGES_POS.glob("*.jpg"))
    assert len(files) >= 1000, f"Expected OpenImages pool >= 1000, got {len(files)}"
    idx = np.random.default_rng(seed).permutation(len(files))[: (count * 2)]
    chosen: list[torch.Tensor] = []
    for i in idx:
        try:
            t = _crop_rgb256(files[int(i)])
            if t.shape == (3, 256, 256):
                chosen.append(t)
                if len(chosen) == count:
                    break
        except Exception:
            continue
    assert len(chosen) == count
    return torch.stack(chosen).float() / 255.0


def wrap_angle_np(rad: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * np.asarray(rad, dtype=np.float64)))


def phase_witness_metrics(err_rad: np.ndarray, snr_db: float) -> dict[str, float]:
    """Plug-in phase ambiguity (TV lower bound) and local Fisher witness K_2 = L_2 / (2*rho)
    matching phase_analysis/phase_information.py on err_rad of shape [..., G].
    """
    e = wrap_angle_np(err_rad).reshape(-1)
    rho = 10.0 ** (float(snr_db) / 10.0)
    p_lt90 = float(np.mean(np.abs(e) < (math.pi / 2.0)))
    tv_lb = 2.0 * p_lt90 - 1.0
    out: dict[str, float] = {
        "half_turn_binary_acc_lt90": p_lt90,
        "tv_lower_bound": tv_lb,
        "block_lt45": float(np.mean(np.abs(e) < (math.pi / 4.0))),
        "block_lt10": float(np.mean(np.abs(e) < math.radians(10.0))),
        "block_ge135_halfturn": float(np.mean(np.abs(e) >= math.radians(135.0))),
    }
    for m in (1, 2, 4):
        num = m * float(np.mean(np.cos(m * e)))
        den = float(np.mean(np.sin(m * e) ** 2))
        l_m = (num * num / den) if den > 1e-14 else 0.0
        out[f"L_{m}"] = l_m
        out[f"K_{m}_unit_pilots"] = l_m / (2.0 * rho)
    if err_rad.ndim >= 2:
        eg = wrap_angle_np(err_rad)
        out["frame_all_lt45"] = float(np.mean(np.all(np.abs(eg) < (math.pi / 4.0), axis=-1)))
        out["frame_all_lt10"] = float(np.mean(np.all(np.abs(eg) < math.radians(10.0), axis=-1)))
        out["frame_fail_ge45"] = 1.0 - out["frame_all_lt45"]
    return out
