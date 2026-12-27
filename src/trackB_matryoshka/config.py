import os
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[2] / "results"
CACHE = OUT / "cache" / "trackB"
CKPT = OUT / "checkpoints"
RESULT = OUT / "trackB_b1_kappa_matryoshka_3seed.json"
SEEDS = [4412, 5513, 6614]
METHODS = [
    "Standard-MIMO",
    "SpecMatched-RandomDropout",
    "WeakOnly-RandomDropout",
    "ZeroFeedback-EqualPrefix",
    "2Bit-Kappa-Matryoshka",
    "Continuous-Kappa-Matryoshka",
]
METRICS = [
    "psnr", "ms_ssim", "lpips_alex", "dinov2_cos",
    "shuffle_psnr", "weak_shuffle_psnr", "order_db", "weak_order_db",
]
DATASETS = ["coco120", "test150", "kodak256", "openimages100"]
SNRS = [5, 12, 20]
STEPS, BATCH = 2500, 24


def setup_trackB():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3"
    assert torch.cuda.device_count() == 1
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 16_000_000_000 / total))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(2107)
    for path in (CACHE, CKPT):
        path.mkdir(parents=True, exist_ok=True)
