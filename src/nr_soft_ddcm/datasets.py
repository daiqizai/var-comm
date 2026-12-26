"""Dataset conventions and deterministic image selection for the manuscript."""

import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .env import DATA_DIR, VAL500_PATH

KODAK24_DIR = DATA_DIR / "kodak"
COCO_VAL_DIR = DATA_DIR / "coco2017/val2017"
COCO_CAPTIONS_JSON = DATA_DIR / "coco2017/annotations/captions_val2017.json"


def load_cal16(device):
    images = np.load(VAL500_PATH, mmap_mode="r")[:16]
    if images.shape != (16, 3, 256, 256):
        raise ValueError("Cal16 requires 16 CHW images of size 256 x 256")
    small = torch.tensor(images, device=device, dtype=torch.float32) / 255
    return small, F.interpolate(small, 512, mode="bicubic", align_corners=False).clamp(0, 1)


def load_ext_cohort():
    """Preserve the order of the supplied ImageNet cohort. Only the first 100 are evaluated."""
    images = np.load(DATA_DIR / "ext100/images.npy", mmap_mode="r")
    labels = np.load(DATA_DIR / "ext100/labels.npy")
    if (
        len(images) < 100
        or len(labels) < 100
        or labels.ndim != 1
        or not ((labels >= 0) & (labels < 1000)).all()
    ):
        raise ValueError("Expected at least 100 images and corresponding ImageNet class indices")
    if images.shape[1] != 3:
        images = images.transpose(0, 3, 1, 2)
    return images[:100].copy(), labels[:100]


def load_ext100(device):
    images, labels = load_ext_cohort()
    x = torch.from_numpy(np.ascontiguousarray(images[:100])).to(device).float() / 255
    return F.interpolate(x, 512, mode="bicubic", align_corners=False).clamp(0, 1), labels[:100]


def load_kodak24_512(device: torch.device | str = "cpu") -> torch.Tensor:
    """Center-crop Kodak24 PNGs (768x512 or 512x768) to exact 512x512 lossless crops in [0,1] (zero resize blur)."""
    imgs = []
    for p in sorted(KODAK24_DIR.glob("kodim*.png")):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = min(w, h)  # 512 for Kodak24
        left = (w - s) // 2
        top = (h - s) // 2
        im_c = im.crop((left, top, left + s, top + s))
        if s != 512:
            im_c = im_c.resize((512, 512), Image.BICUBIC)
        arr = np.asarray(im_c, dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    if len(imgs) != 24:
        raise ValueError(f"Expected 24 Kodak images in {KODAK24_DIR}")
    return torch.stack(imgs, dim=0).to(device)


def load_coco100_512_with_captions(
    device: torch.device,
) -> tuple[torch.Tensor, list[str], list[str]]:
    """Load 100 native high-resolution (short edge >= 420) COCO2017 val images center-cropped cleanly to 512x512 + human captions."""
    ann = json.loads(COCO_CAPTIONS_JSON.read_text())
    cap_by_id: dict[int, str] = {}
    for a in ann["annotations"]:
        iid = int(a["image_id"])
        if (
            iid not in cap_by_id
            and isinstance(a.get("caption"), str)
            and len(a["caption"].strip()) > 6
        ):
            cap_by_id[iid] = a["caption"].strip()

    imgs_meta = sorted(ann["images"], key=lambda d: int(d["id"]))
    tensors, caps, fnames = [], [], []
    for im in imgs_meta:
        iid = int(im["id"])
        if iid not in cap_by_id:
            continue
        fp = COCO_VAL_DIR / im["file_name"]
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
    assert len(tensors) == 100, f"Expected 100 HR COCO images, got {len(tensors)}"
    return torch.stack(tensors, dim=0).to(device), caps, fnames
