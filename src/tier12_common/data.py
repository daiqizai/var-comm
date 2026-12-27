"""Fast deterministic dataset loaders returning NCHW float32 tensors in [0, 1]."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .paths import ASSETS_ROUTEB, COCO_ROOT


def _crop_img(path: Path, size: int, resize: bool) -> torch.Tensor:
    with Image.open(path) as src:
        im = src.convert("RGB")
        side = min(im.size) if resize else size
        if side > min(im.size):
            im = im.resize((max(im.width, size), max(im.height, size)), Image.Resampling.BICUBIC)
            side = size
        x, y = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((x, y, x + side, y + side))
        if resize and side != size:
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)


def load_kodak24(size: int = 256) -> torch.Tensor:
    if size not in (256, 512):
        raise ValueError(f"Unsupported Kodak24 size: {size}")
    files = sorted((ASSETS_ROUTEB / "kodak24").glob("kodim*.png"))
    assert len(files) == 24, f"Expected 24 Kodak images, got {len(files)}"
    return torch.stack([_crop_img(p, size, resize=False) for p in files]).float() / 255.0


def load_imagenet300(split: str = "test") -> torch.Tensor:
    sl = {"dev": slice(0, 150), "test": slice(150, 300), "all": slice(0, 300)}[split]
    with np.load(ASSETS_ROUTEB / "imagenet_clean300.npz") as f:
        x = f["images_u8"]
        assert x.shape == (300, 3, 256, 256)
        return torch.from_numpy(x[sl].copy()).float() / 255.0


def load_coco(
    split: str = "val2017",
    count: int = 200,
    size: int = 256,
    seed: int = 42,
    offset: int = 0,
    uint8: bool = False,
) -> torch.Tensor:
    if split not in ("train2017", "val2017"):
        raise ValueError(f"Invalid split: {split}")
    files = sorted((COCO_ROOT / split).glob("*.jpg"))
    perm = np.random.default_rng(seed).permutation(len(files))
    idx = perm[offset : offset + count]
    assert len(idx) == count, f"Requested {count} images from offset {offset}, only got {len(idx)}"
    with ThreadPoolExecutor(max_workers=12) as pool:
        tensors = list(pool.map(lambda i: _crop_img(files[int(i)], size, resize=True), idx))
    x = torch.stack(tensors)
    return x if uint8 else x.float() / 255.0
