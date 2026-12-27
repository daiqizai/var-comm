"""Track C experiment conventions and atomic, smoke-isolated artifact storage."""
import json
import os
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[2] / "results"
CACHE = OUT / "cache"
CKPT = OUT / "checkpoints"
DOMAINS = ["Pixel-Blend", "Latent-Blend"]
LAMBDAS = [0.02, 0.05, 0.15, 0.35, 0.75, 1.5, 3.0]
SEEDS = [101, 202, 303]
METHODS = [
    "Endpoint-Fidelity", "Endpoint-Generative", "Global-Scalar", "ImageOnly-UNet",
    "ChannelOnly-UNet", "EffSINR-Fusion-UNet", "Full-DecoupledCSI-UNet",
    "Wave2-PatchMLP-Nearest", "Oracle-SmoothPatch",
]
METRICS = ["psnr", "grad_rmse", "lpips_alex", "dinov2_cos", "mse", "alpha"]


def setup():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "2"
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        13_000_000_000 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(4)
    torch.manual_seed(2107)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for folder in CACHE, CKPT:
        folder.mkdir(exist_ok=True)


def atomic(path, write):
    tmp = CACHE / f"trackC_{os.getpid()}_{path.name}.tmp"
    with tmp.open("wb") as f:
        write(f)
    tmp.replace(path)


def save_pt(path, data):
    atomic(path, lambda f: torch.save(data, f))


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_npz(path, **arrays):
    for key, a in arrays.items():
        if np.asarray(a).dtype.kind in "fc" and not np.isfinite(a).all():
            raise FloatingPointError(f"{path} {key}")
    atomic(path, lambda f: np.savez(f, **arrays))


class Run:
    def __init__(self, smoke):
        self.smoke = smoke
        self.prefix = "trackC_smoke_" if smoke else "trackC_"
        self.seeds = SEEDS[:2] if smoke else SEEDS
        self.lams = [0.05, 0.75] if smoke else LAMBDAS
        self.grid = 2 if smoke else 20
        self._peaks = {}

    def cache(self, key, ext="pt"):
        return CACHE / f"{self.prefix}{key}.{ext}"

    def checkpoint(self, key):
        return CKPT / f"{self.prefix}{key}.pt"

    def _publish(self, study, data, path):
        # Only an unfinished run has a progress file. A published study may
        # belong to an entirely different run, even with the same prefix.
        progress = self.cache("progress_"+study, "json")
        if study not in self._peaks and progress.exists():
            self._peaks[study] = json.loads(progress.read_text())["peak_reserved_bytes"]
        peak = max(self._peaks.get(study, 0), torch.cuda.max_memory_reserved())
        assert peak <= 14_000_000_000
        self._peaks[study] = peak
        data.update(seeds=self.seeds, lambdas=self.lams, grid=self.grid, methods=METHODS,
                    metrics=METRICS, peak_reserved_bytes=peak, smoke=self.smoke)
        atomic(path, lambda f: f.write(json.dumps(data, allow_nan=False, indent=1).encode()))
        print(path, "peak_reserved_bytes", peak, flush=True)

    def progress(self, study, data):
        self._publish(study, data, self.cache("progress_"+study, "json"))

    def finish(self, study, data):
        name = {"c1": "c1_context_gates_pareto", "c2": "c2_natural_isosinr_and_hallucination"}
        path = self.cache(study, "json") if self.smoke else OUT / f"trackC_{name[study]}.json"
        self._publish(study, data, path)
        self.cache("progress_"+study, "json").unlink(missing_ok=True)
        del self._peaks[study]
