"""Unified pixel-fidelity, perceptual (LPIPS-Alex), and semantic (DINOv2-wReg-B) evaluation
with paired bootstrap confidence intervals.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .paths import WEIGHTS_ROOT, setup_offline_env


def paired_bootstrap_ci(diffs: np.ndarray | list[float], n_boot: int = 3000, seed: int = 42) -> tuple[float, float]:
    x = np.asarray(diffs, dtype=np.float64).reshape(-1)
    idx = np.random.default_rng(seed).integers(len(x), size=(n_boot, len(x)))
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def atomic_json_dump(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def _ssim_msssim(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.arange(-5, 6, device=x.device, dtype=torch.float32)
    k = torch.softmax(-t.square() / 4.5, dim=0)
    kernel = (k[:, None] * k)[None, None]
    terms = []
    ssim_val = None
    for i in range(5):
        n, c, h, w = x.shape
        moments = torch.cat((x, y, x * x, y * y, x * y), dim=0).reshape(-1, 1, h, w)
        m = F.conv2d(moments, kernel).reshape(5, n, c, h - 10, w - 10)
        a, b, aa, bb, ab = m.unbind()
        cs = (2.0 * (ab - a * b) + 0.03**2) / (aa + bb - a * a - b * b + 0.03**2)
        if i in (0, 4):
            score = (cs * ((2.0 * a * b + 0.01**2) / (a * a + b * b + 0.01**2))).mean((-1, -2))
            if i == 0:
                ssim_val = score.mean(1)
        terms.append(score if i == 4 else cs.mean((-1, -2)))
        if i < 4:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    weights = x.new_tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    ms = (torch.stack(terms, dim=-1).clamp_min(0.0) ** weights).prod(dim=-1).mean(1)
    assert ssim_val is not None
    return ssim_val, ms


@torch.no_grad()
def basic_metrics(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    xf, yf = x.float().clamp(0.0, 1.0), y.float().clamp(0.0, 1.0)
    d = xf - yf
    psnr = -10.0 * d.square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    s, ms = _ssim_msssim(xf, yf)
    return {"psnr": psnr, "ssim": s, "ms_ssim": ms}


class ImageEvaluator:
    """Offline GPU evaluator for PSNR, SSIM, MS-SSIM, LPIPS-Alex, and DINOv2-wReg-B cosine."""

    def __init__(self, device: str | torch.device = "cuda:0") -> None:
        setup_offline_env()
        import lpips
        from transformers import AutoModel

        self.dev = torch.device(device)
        self.lpips_fn = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).to(self.dev)
        self.dino = (
            AutoModel.from_pretrained(str(WEIGHTS_ROOT / "dinov2_wreg_base"), local_files_only=True)
            .eval()
            .requires_grad_(False)
            .to(self.dev)
            .half()
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev)[None, :, None, None]

    @torch.no_grad()
    def dino_features(self, x: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        outs = []
        for xb in x.split(batch_size):
            xb = xb.to(self.dev).float().clamp(0.0, 1.0)
            xr = F.interpolate(xb, (224, 224), mode="bicubic", align_corners=False, antialias=True)
            feat = self.dino(pixel_values=((xr - self.mean) / self.std).half()).last_hidden_state[:, 0]
            outs.append(F.normalize(feat.float(), dim=1))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def evaluate(
        self,
        ref: torch.Tensor,
        rec: torch.Tensor,
        ref_dino: torch.Tensor | None = None,
        batch_size: int = 32,
    ) -> dict[str, np.ndarray]:
        psnrs, ssims, msssims, lpipss = [], [], [], []
        for xb, yb in zip(ref.split(batch_size), rec.split(batch_size)):
            xb_d = xb.to(self.dev).float().clamp(0.0, 1.0)
            yb_d = yb.to(self.dev).float().clamp(0.0, 1.0)
            bm = basic_metrics(xb_d, yb_d)
            psnrs.append(bm["psnr"].cpu())
            ssims.append(bm["ssim"].cpu())
            msssims.append(bm["ms_ssim"].cpu())
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lp = self.lpips_fn(xb_d, yb_d, normalize=True).float().flatten()
            lpipss.append(lp.cpu())
        f_ref = self.dino_features(ref, batch_size=batch_size) if ref_dino is None else ref_dino.to(self.dev)
        f_rec = self.dino_features(rec, batch_size=batch_size)
        dcos = (f_ref * f_rec).sum(dim=1).cpu().numpy()
        return {
            "psnr": torch.cat(psnrs).numpy(),
            "ssim": torch.cat(ssims).numpy(),
            "ms_ssim": torch.cat(msssims).numpy(),
            "lpips_alex": torch.cat(lpipss).numpy(),
            "dinov2_cos": dcos,
        }
