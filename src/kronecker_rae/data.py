"""ImageNet, Kodak and COCO cohort loading for the 256-pixel experiments."""
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .env import DATA_ROOT


def rgb(array, dev):
    if array.shape[1] != 3:
        array = array.transpose(0, 3, 1, 2)
    return torch.from_numpy(array.copy(order="C")).to(dev, dtype=torch.float32) / 255.


def load_ext400_with_labels():
    """Use the original cohort order and map ImageNet synsets to zero-based labels."""
    from importlib.resources import files

    ext = DATA_ROOT / "ext400"
    images = np.load(ext / "original_u8.npy", mmap_mode="r")
    manifest = json.loads((ext / "cohort.json").read_text())
    ids = [entry["id"] for entry in manifest["cohort"]["selected"]]
    if len(images) != 400 or len(ids) != len(images):
        raise ValueError("Ext400 must contain exactly 400 aligned images and IDs")
    synsets = files("timm").joinpath("data/_info/imagenet_synsets.txt").read_text().splitlines()
    mapping = {s: i for i, s in enumerate(synsets)}
    return images, np.array([mapping[name.split("/")[0]] for name in ids]), ids


def load_kodak24_256(device: torch.device | str = "cpu") -> torch.Tensor:
    """Center-crop Kodak24 PNGs to square and resize cleanly to 256x256 in [0,1]."""
    imgs = []
    for p in sorted((DATA_ROOT / "kodak").glob("kodim*.png")):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = min(w, h)
        left = (w - s) // 2
        top = (h - s) // 2
        im_c = im.crop((left, top, left + s, top + s)).resize((256, 256), Image.BICUBIC)
        arr = np.asarray(im_c, dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    if len(imgs) != 24:
        raise ValueError("Expected 24 Kodak PNGs")
    return torch.stack(imgs, dim=0).to(device)


def load_coco100_512_with_captions(device: torch.device) -> tuple[torch.Tensor, list[str], list[str]]:
    """Load 100 native high-resolution (short side ≥ 420) COCO2017 val images center-cropped cleanly to 512x512 + human captions."""
    ann = json.loads((DATA_ROOT / "coco/annotations/captions_val2017.json").read_text())
    cap_by_id: dict[int, str] = {}
    for a in ann["annotations"]:
        iid = int(a["image_id"])
        if iid not in cap_by_id and isinstance(a.get("caption"), str) and len(a["caption"].strip()) > 6:
            cap_by_id[iid] = a["caption"].strip()

    imgs_meta = sorted(ann["images"], key=lambda d: int(d["id"]))
    tensors, caps, fnames = [], [], []
    for im in imgs_meta:
        iid = int(im["id"])
        if iid not in cap_by_id:
            continue
        fp = DATA_ROOT / "coco/val2017" / im["file_name"]
        if not fp.exists():
            continue
        pil = Image.open(fp).convert("RGB")
        w, h = pil.size
        if min(w, h) < 420:
            continue
        scale = 512.0 / float(min(w, h))
        nw, nh = max(512, int(round(w * scale))), max(512, int(round(h * scale)))
        pil = pil.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - 512) // 2, (nh - 512) // 2
        pil = pil.crop((left, top, left + 512, top + 512))
        arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensors.append(torch.from_numpy(arr))
        caps.append(cap_by_id[iid])
        fnames.append(im["file_name"])
        if len(tensors) >= 100:
            break
    if len(tensors) != 100:
        raise ValueError(f"Expected 100 HR COCO images, got {len(tensors)}")
    return torch.stack(tensors, dim=0).to(device), caps, fnames


def atomic_json_dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as output:
        output.write(content)
    Path(output.name).replace(path)
