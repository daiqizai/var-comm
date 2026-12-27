"""Per-image fidelity, perceptual and semantic scores, with paired inference."""

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import WEIGHTS


def paired_bootstrap_ci(diffs, n_boot=2000, seed=42):
    x = np.asarray(diffs, dtype=float)
    indices = np.random.default_rng(seed).integers(len(x), size=(n_boot, len(x)))
    return np.quantile(x[indices].mean(1), [0.025, 0.975], axis=0)


def similarities(x, y):
    """Valid 11x11 Gaussian windows. Combine CS at scales 1-4 with SSIM at 5."""
    t = torch.arange(-5, 6, device=x.device, dtype=torch.float32)
    k = torch.softmax(-t.square() / 4.5, 0)
    kernel = (k[:, None] * k)[None, None]
    terms = []
    for i in range(5):
        n, c, h, w = x.shape
        moments = torch.cat((x, y, x * x, y * y, x * y), 0).reshape(-1, 1, h, w)
        m = F.conv2d(moments, kernel).reshape(5, n, c, h - 10, w - 10)
        a, b, aa, bb, ab = m.unbind()
        cs = (2 * (ab - a * b) + 0.03**2) / (aa + bb - a * a - b * b + 0.03**2)
        if i in (0, 4):
            score = (cs * ((2 * a * b + 0.01**2) / (a * a + b * b + 0.01**2))).mean((-1, -2))
            if i == 0:
                ssim = score.mean(1)
        terms.append(score if i == 4 else cs.mean((-1, -2)))
        if i < 4:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    weights = x.new_tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    ms = (torch.stack(terms, -1).clamp_min(0) ** weights).prod(-1).mean(1)
    return ssim, ms


def basic(x, y):
    d = x.float() - y.float()
    s, ms = similarities(x.float(), y.float())
    k = d.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    grad = F.conv2d(d.reshape(-1, 1, *d.shape[-2:]), torch.stack((k, k.T))[:, None])
    return {
        "psnr": -10 * d.square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
        "ssim": s,
        "ms_ssim": ms,
        "grad_rmse": grad.reshape(len(d), -1).square().mean(1).sqrt(),
    }


class Evaluator:
    def __init__(self):
        import lpips
        from transformers import AutoModel

        self.lp = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).cuda()
        self.dino = (
            AutoModel.from_pretrained(str(WEIGHTS / "dinov2_wreg_base"), local_files_only=True)
            .eval()
            .requires_grad_(False)
            .cuda()
            .half()
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    def features(self, x):
        x = F.interpolate(x, (224, 224), mode="bicubic", align_corners=False, antialias=True)
        f = self.dino(pixel_values=((x - self.mean) / self.std).half()).last_hidden_state[:, 0]
        return F.normalize(f.float(), dim=1)

    @torch.no_grad()
    def __call__(self, x, y, ref=None, full=True):
        if full:
            result = basic(x, y)
        else:
            d = x - y
            k = d.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
            g = F.conv2d(d.reshape(-1, 1, *d.shape[-2:]), torch.stack((k, k.T))[:, None])
            result = {
                "psnr": -10 * d.square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
                "grad_rmse": g.reshape(len(x), -1).square().mean(1).sqrt(),
            }
        with torch.autocast("cuda", dtype=torch.float16):
            result["lpips_alex"] = self.lp(x, y, normalize=True).float().flatten()
        result["dinov2_cos"] = (self.features(y) * (self.features(x) if ref is None else ref)).sum(
            1
        )
        return result
