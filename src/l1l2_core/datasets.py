"""All dataset functions return NCHW in [0,1], unless uint8 is requested."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
ASSETS = BASE / "liberai-checkpoint/liulu/var_comm/routeB_swin_nq_uclr_20261221/assets"
COCO = BASE / "code/liulu/public_vision_datasets/coco2017"
WEIGHTS = BASE / "code/liulu/external_l1_l2_parallel_verify_20261226/checkpoints"


def _crop(path, size, resize):
    with Image.open(path) as src:
        im = src.convert("RGB")
        side = min(im.size) if resize else size
        if side > min(im.size):
            raise ValueError(path)
        x, y = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((x, y, x + side, y + side))
        if resize:
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(im)).permute(2, 0, 1)


def kodak24(size=256):
    if size not in (256, 512):
        raise ValueError(size)
    files = sorted((ASSETS / "kodak24").glob("kodim*.png"))
    assert len(files) == 24
    return torch.stack([_crop(p, size, False) for p in files]).float() / 255


def imagenet300(split="test"):
    sl = {"dev": slice(150), "test": slice(150, 300)}[split]
    with np.load(ASSETS / "imagenet_clean300.npz") as f:
        x = f["images_u8"]
        assert x.shape == (300, 3, 256, 256)
        return torch.from_numpy(x[sl]).float() / 255


def coco(split="val2017", count=120, size=256, seed=42, offset=0, uint8=False):
    if split not in ("train2017", "val2017"):
        raise ValueError(split)
    files = sorted((COCO / split).glob("*.jpg"))
    idx = np.random.default_rng(seed).permutation(len(files))[offset : offset + count]
    assert len(idx) == count
    with ThreadPoolExecutor(12) as pool:
        x = torch.stack(list(pool.map(lambda i: _crop(files[i], size, True), idx)))
    return x if uint8 else x.float() / 255
