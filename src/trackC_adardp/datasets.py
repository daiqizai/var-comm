"""Fixed train, calibration and transfer populations. All images stay on CPU."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from l1l2_core import datasets

OPEN = datasets.BASE / "code/liulu/public_vision_datasets/openimages/pos"


def coco_fit240(count=240):
    assert 0 < count <= 240
    return datasets.coco("train2017", count=count, size=256, seed=42, offset=4000)


def coco_train800(count=800):
    assert 0 < count <= 800
    return datasets.coco("train2017", count=count, size=256, seed=42, offset=4240)


def coco120(count=120):
    return datasets.coco("val2017", count=count, size=256, seed=42, offset=0)


def test150(count=150):
    return datasets.imagenet300("test")[:count]


def kodak512(count=24):
    return datasets.kodak24(512)[:count]


def openimages512(count=60, root=OPEN):
    if count <= 0:
        raise ValueError("count must be positive")
    files = sorted(Path(root).glob("*.jpg"))
    names, images = [], []
    for i in np.random.default_rng(20261227).permutation(len(files)):
        try:
            with Image.open(files[i]) as im:
                s = min(im.size)
                if s < 512 or im.mode != "RGB":
                    continue
                x, y = (im.width - s) // 2, (im.height - s) // 2
                crop = im.crop((x, y, x+s, y+s)).resize((512, 512), Image.Resampling.BICUBIC)
                images.append(torch.from_numpy(np.array(crop)))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        names.append(files[i].name)
        if len(names) == count:
            return torch.stack(images).permute(0, 3, 1, 2).float().div_(255), names
    raise ValueError(f"Only {len(names)} eligible images in {root}")


def split(name, smoke=False):
    loaders = dict(coco_fit240=coco_fit240, coco_train800=coco_train800, coco120=coco120,
                   kodak512=kodak512, test150=test150, openimages512=openimages512)
    n = dict(coco_fit240=8, coco_train800=4, kodak512=1, openimages512=1).get(name, 2)
    batch = loaders[name](n) if smoke else loaders[name]()
    return batch if name == "openimages512" else (batch, [])
