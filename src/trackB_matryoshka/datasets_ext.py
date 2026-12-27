import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image

from l1l2_core.datasets import ASSETS, BASE, COCO, _crop
from l1l2_core.wave import images as wave_images

from .config import CACHE, DATASETS

OPENIMAGES_POS = BASE / "code/liulu/public_vision_datasets/openimages/pos"
MANIFEST = CACHE / "openimages100_manifest.json"
EXPECTED_TRAIN_SHA256 = "e30492093c3b4f58f154ae8dbabe3b839f96ff197a843293e56486d2d174e0bf"
EXPECTED_DATASET_SHA256 = {
    "coco120": "0737261fb21b5400cf2031caa11540b65e4e87c08f721cebd0f525ed11b950d0",
    "test150": "e023a43cd8a3d476c40ce4883e82f58994b273be523f840beb508c4e3548c52e",
    "kodak256": "a31f19689cf097a60af8c7ff44fd6a9c00220fe536b0498cb2b66df888c99133",
    "openimages100": "c1e1d8027a792520378c6c30eb71835573ce9dd860dbe58776bce46da37c00c4",
}


def ensure_manifest():
    """Return the validated 100-file Open Images list, rebuilding atomically if corrupted."""
    selected = None
    if MANIFEST.is_file():
        try:
            candidate = json.loads(MANIFEST.read_text())
            if (isinstance(candidate, list) and len(candidate) == 100
                    and len(set(candidate)) == 100
                    and all(isinstance(s, str) and (OPENIMAGES_POS / s).is_file()
                            for s in candidate)):
                selected = candidate
        except (OSError, ValueError, TypeError):
            selected = None
    if selected is None:
        names = sorted(e.name for e in os.scandir(OPENIMAGES_POS) if e.name.endswith(".jpg"))
        selected = []
        for idx in np.random.default_rng(42).permutation(len(names)):
            with Image.open(OPENIMAGES_POS / names[idx]) as im:
                if min(im.size) >= 256:
                    selected.append(names[idx])
            if len(selected) == 100:
                break
        if len(selected) != 100:
            raise ValueError("Insufficient eligible Open Images files")
        CACHE.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(selected, indent=2) + "\n"
        f = NamedTemporaryFile("w", dir=MANIFEST.parent, prefix="openimages100_",
                               suffix=".tmp", delete=False)
        pending = Path(f.name)
        try:
            with f:
                f.write(payload)
            pending.replace(MANIFEST)
        finally:
            pending.unlink(missing_ok=True)
    return selected


def manifest_sha256():
    ensure_manifest()
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def dataset_fingerprints():
    """Compute ordered byte-level SHA256 digests across all four evaluation sets."""
    coco_files = sorted((COCO / "val2017").glob("*.jpg"))
    if len(coco_files) < 120:
        raise ValueError("Incomplete COCO val2017 directory")
    coco_idx = np.random.default_rng(42).permutation(len(coco_files))[:120]
    h_coco = hashlib.sha256()
    for i in coco_idx:
        p = coco_files[i]
        h_coco.update(p.name.encode() + b"\0" + p.read_bytes())

    with np.load(ASSETS / "imagenet_clean300.npz") as f:
        x = f["images_u8"][150:300]
        if x.shape != (150, 3, 256, 256):
            raise ValueError(x.shape)
        h_imnet = hashlib.sha256(np.ascontiguousarray(x).tobytes())

    kodak_files = sorted((ASSETS / "kodak24").glob("kodim*.png"))
    if len(kodak_files) != 24:
        raise ValueError(len(kodak_files))
    h_kodak = hashlib.sha256()
    for p in kodak_files:
        h_kodak.update(p.name.encode() + b"\0" + p.read_bytes())

    h_oi = hashlib.sha256()
    for name in ensure_manifest():
        p = OPENIMAGES_POS / name
        h_oi.update(name.encode() + b"\0" + p.read_bytes())

    return {
        "coco120": h_coco.hexdigest(),
        "test150": h_imnet.hexdigest(),
        "kodak256": h_kodak.hexdigest(),
        "openimages100": h_oi.hexdigest(),
    }


def verify_train_fingerprint():
    train_dir = COCO / "train2017"
    names = sorted(e.name for e in os.scandir(train_dir) if e.name.endswith(".jpg"))
    if len(names) < 4000:
        return False
    idx = np.random.default_rng(42).permutation(len(names))[:4000]
    h = hashlib.sha256()
    for i in idx:
        name = names[i]
        sz = (train_dir / name).stat().st_size
        h.update(f"{name}:{sz}\n".encode())
    return h.hexdigest() == EXPECTED_TRAIN_SHA256


def verify_dataset_fingerprints():
    return dataset_fingerprints() == EXPECTED_DATASET_SHA256


def images(name):
    if name not in DATASETS:
        raise ValueError(name)
    if name != "openimages100":
        return wave_images(name)
    selected = ensure_manifest()
    with ThreadPoolExecutor(12) as pool:
        crops = pool.map(lambda f: _crop(OPENIMAGES_POS / f, 256, resize=True), selected)
        return torch.stack(list(crops)).float() / 255
