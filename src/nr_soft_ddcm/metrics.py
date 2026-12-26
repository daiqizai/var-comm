"""Image-level scores and paired, image-resampled percentile intervals."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .env import CONV_WEIGHTS, SD15_DIR, WEIGHTS_DIR

CKPT_DINO = WEIGHTS_DIR / "dinov2_vits14_pretrain.pth"
CLIP_WEIGHTS = WEIGHTS_DIR / "ViT-L-14.pt"


def paired_bootstrap_ci(
    vec_a: np.ndarray,
    vec_b: np.ndarray | None = None,
    *,
    n_boot: int = 5000,
    seed: int = 20261226,
) -> dict[str, float]:
    """5,000-draw paired percentile 95% CI over independent images or video clips."""
    rng = np.random.default_rng(seed)
    diff = (
        np.asarray(vec_a, dtype=np.float64)
        if vec_b is None
        else (np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64))
    )
    if (
        diff.ndim != 1
        or not diff.size
        or (vec_b is not None and np.shape(vec_a) != np.shape(vec_b))
    ):
        raise ValueError("Expected nonempty paired image vectors")
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "std": float(diff.std(ddof=1)) if n > 1 else 0.0,
    }


def batch_psnr(x: Tensor, y: Tensor) -> Tensor:
    mse = (x.clamp(0.0, 1.0) - y.clamp(0.0, 1.0)).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_components(x: Tensor, y: Tensor, win: Tensor) -> tuple[Tensor, Tensor]:
    c1, c2 = 0.01**2, 0.03**2
    ch = x.shape[1]
    pad = win.shape[-1] // 2
    mu1 = F.conv2d(x, win, padding=pad, groups=ch)
    mu2 = F.conv2d(y, win, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu12 = mu1.square(), mu2.square(), mu1 * mu2
    sig1_sq = F.conv2d(x * x, win, padding=pad, groups=ch) - mu1_sq
    sig2_sq = F.conv2d(y * y, win, padding=pad, groups=ch) - mu2_sq
    sig12 = F.conv2d(x * y, win, padding=pad, groups=ch) - mu12
    cs = ((2.0 * sig12 + c2) / (sig1_sq + sig2_sq + c2)).clamp_min(1e-6)
    l_term = ((2.0 * mu12 + c1) / (mu1_sq + mu2_sq + c1)).clamp_min(1e-6)
    return (l_term * cs).mean(dim=(1, 2, 3)), cs.mean(dim=(1, 2, 3))


def batch_msssim(x: Tensor, y: Tensor) -> Tensor:
    weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=x.device)
    win = _gaussian_window(11, 1.5, x.shape[1], x.device)
    mcs_list = []
    curr_x, curr_y = x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)
    for i in range(5):
        ssim_val, cs_val = _ssim_components(curr_x, curr_y, win)
        if i < 4:
            mcs_list.append(cs_val)
            curr_x = F.avg_pool2d(curr_x, kernel_size=2, stride=2)
            curr_y = F.avg_pool2d(curr_y, kernel_size=2, stride=2)
        else:
            mcs_list.append(ssim_val)
    return torch.prod(torch.stack(mcs_list, dim=-1).clamp_min(1e-6) ** weights, dim=-1)


class FrozenEvaluator:
    """Computes PSNR, LPIPS-Alex, DINOv2 ViT-S/14 CLS cosine, 16x16 patch cosine map, and foreground IoU."""

    def __init__(self, device: torch.device | str = "cuda:0"):
        import lpips

        self.dev = torch.device(device)
        self.lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(self.dev).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.w = {
            k: v.to(self.dev).float()
            for k, v in torch.load(CKPT_DINO, map_location="cpu", weights_only=True).items()
        }
        self.norm_mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev)[None, :, None, None]
        self.norm_std = torch.tensor([0.229, 0.224, 0.225], device=self.dev)[None, :, None, None]
        pe = self.w["pos_embed"]
        grid = pe[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        pos = F.interpolate(
            grid, scale_factor=(16.1 / 37.0, 16.1 / 37.0), mode="bicubic", align_corners=False
        )
        self.pos = torch.cat([pe[:, :1], pos.flatten(2).transpose(1, 2)], dim=1)
        coord = torch.arange(16, device=self.dev)
        edge = (coord == 0) | (coord == 15)
        self.edge = (edge[:, None] | edge[None, :]).flatten().float()

    @torch.no_grad()
    def dino_tokens(self, x_01: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized [B, 257, 384] tokens (index 0 = CLS, 1..256 = 16x16 patches)."""
        outs = []
        w = self.w
        for xb in x_01.split(32):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = (
                    F.interpolate(xb, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                    - self.norm_mean
                ) / self.norm_std
                b = len(x)
                z = F.conv2d(x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14)
                z = (
                    torch.cat(
                        [w["cls_token"].expand(b, -1, -1), z.flatten(2).transpose(1, 2)], dim=1
                    )
                    + self.pos
                )

                def norm(a: torch.Tensor, k: str) -> torch.Tensor:
                    return F.layer_norm(a, (384,), w[k + ".weight"], w[k + ".bias"], 1e-6)

                def linear(a: torch.Tensor, k: str) -> torch.Tensor:
                    return F.linear(a, w[k + ".weight"], w[k + ".bias"])

                for i in range(12):
                    p = f"blocks.{i}."
                    q, k, v = (
                        linear(norm(z, p + "norm1"), p + "attn.qkv")
                        .view(b, 257, 3, 6, 64)
                        .permute(2, 0, 3, 1, 4)
                    )
                    attn = ((q / 8.0) @ k.transpose(-2, -1)).softmax(dim=-1)
                    t = (attn @ v).transpose(1, 2).reshape(b, 257, 384)
                    z = z + linear(t, p + "attn.proj") * w[p + "ls1.gamma"]
                    t = F.gelu(linear(norm(z, p + "norm2"), p + "mlp.fc1"))
                    z = z + linear(t, p + "mlp.fc2") * w[p + "ls2.gamma"]
                z_out = F.normalize(norm(z, "norm").float(), dim=-1)
            outs.append(z_out)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def fg_mask_from_tokens(self, z_tok: torch.Tensor) -> torch.Tensor:
        patches = z_tok[:, 1:]  # [B, 256, 384]
        bg = F.normalize((patches * self.edge[None, :, None]).sum(dim=1), dim=1)
        d = 1.0 - (patches * bg[:, None, :]).sum(dim=2)
        a = d.sort(dim=1).values
        k = torch.arange(1, 256, device=self.dev)[None, :]
        gap = (a[:, :-1].cumsum(dim=1) - k * a.mean(dim=1, keepdim=True)).square() / (k * (256 - k))
        idx = gap.argmax(dim=1, keepdim=True)
        return d > ((a.gather(1, idx) + a.gather(1, idx + 1)) * 0.5)


@torch.no_grad()
def evaluate_images_metrics(
    ev: FrozenEvaluator,
    ref_512: torch.Tensor,
    rec_512: torch.Tensor,
    ref_dino_tok: torch.Tensor,
    convnext_cls: torch.nn.Module | None = None,
    gt_labels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    ref_c = ref_512.clamp(0.0, 1.0)
    rec_c = rec_512.clamp(0.0, 1.0)
    mse = (ref_c - rec_c).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    psnr = (-10.0 * torch.log10(mse)).cpu().numpy()
    msssim = batch_msssim(rec_c, ref_c).cpu().numpy()

    lps = []
    for xb, yb in zip(ref_c.split(12), rec_c.split(12)):
        lps.append(ev.lpips_fn(xb * 2.0 - 1.0, yb * 2.0 - 1.0).flatten())
    lpips_v = torch.cat(lps, dim=0).cpu().numpy()

    rec_256 = F.interpolate(rec_c, size=(256, 256), mode="bicubic", align_corners=False).clamp(0, 1)
    rec_tok = ev.dino_tokens(rec_256)
    dino_cls = (ref_dino_tok[:, 0] * rec_tok[:, 0]).sum(dim=-1).cpu().numpy()
    m_ref = ev.fg_mask_from_tokens(ref_dino_tok)
    m_rec = ev.fg_mask_from_tokens(rec_tok)
    fg_iou = (
        ((m_ref & m_rec).sum(dim=1).float() / (m_ref | m_rec).sum(dim=1).clamp_min(1).float())
        .cpu()
        .numpy()
    )

    out = {"psnr": psnr, "msssim": msssim, "lpips": lpips_v, "dino_cls": dino_cls, "fg_iou": fg_iou}
    if convnext_cls is not None and gt_labels is not None:
        mean_im = torch.tensor([0.485, 0.456, 0.406], device=rec_c.device)[None, :, None, None]
        std_im = torch.tensor([0.229, 0.224, 0.225], device=rec_c.device)[None, :, None, None]
        x224 = (
            F.interpolate(rec_c, size=(224, 224), mode="bicubic", align_corners=False) - mean_im
        ) / std_im
        preds = []
        for xb in x224.split(32):
            preds.append(convnext_cls(xb).argmax(dim=-1).cpu().numpy())
        pred_cls = np.concatenate(preds, axis=0)
        out["top1_acc"] = (pred_cls == gt_labels).astype(np.float32)
    return out


class Rich8Evaluator:
    """Computes PSNR, MS-SSIM, LPIPS, DISTS, CLIP-I, CLIP-T (caption alignment), and DINOv2."""

    def __init__(self, base_ev: FrozenEvaluator, device: torch.device) -> None:
        self.ev = base_ev
        self.dev = device

        from DISTS_pytorch import DISTS

        weights = WEIGHTS_DIR / "dists.pt"
        self.dists_net = DISTS(load_weights=not weights.is_file())
        if weights.is_file():
            state = torch.load(weights, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name in ("alpha", "beta"):
                    getattr(self.dists_net, name).copy_(state[name])
        self.dists_net.to(device).eval()
        self.dists_net.requires_grad_(False)
        self.clip_jit = torch.jit.load(str(CLIP_WEIGHTS), map_location=device).eval()
        for p in self.clip_jit.parameters():
            p.requires_grad_(False)

        # Load exact OpenAI CLIP BPE tokenizer from local frozen SD-v1.5 CLIP tokenizer assets (zero external file dep)
        from transformers import CLIPTokenizer

        self._hf_clip_tok = CLIPTokenizer.from_pretrained(str(SD15_DIR / "tokenizer"))

    def _tokenize(self, captions: list[str], truncate: bool = True) -> torch.Tensor:
        enc = self._hf_clip_tok(
            captions, padding="max_length", max_length=77, truncation=truncate, return_tensors="pt"
        )
        ids = enc.input_ids.clone()
        # Match OpenAI clip.tokenize bit-for-bit: keep first <|endoftext|> (49407) and set subsequent pad positions to 0
        eos_id = int(self._hf_clip_tok.eos_token_id)
        for r in range(ids.shape[0]):
            pos = (ids[r] == eos_id).nonzero(as_tuple=False)
            if len(pos) > 1:
                ids[r, int(pos[0].item()) + 1 :] = 0
        return ids

    @torch.no_grad()
    def encode_text_refs(self, captions: list[str]) -> torch.Tensor:
        next(self.clip_jit.parameters()).dtype
        toks = self._tokenize(captions, truncate=True).to(self.dev)
        tf = self.clip_jit.encode_text(toks).float()
        return F.normalize(tf, dim=-1)

    @torch.no_grad()
    def encode_clip_img(self, x_01: torch.Tensor) -> torch.Tensor:
        dt = next(self.clip_jit.parameters()).dtype
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as tvf

        outs = []
        for xb in x_01.split(25):
            cx = tvf.resize(
                xb.clamp(0, 1), [224, 224], interpolation=InterpolationMode.BICUBIC, antialias=True
            )
            cx = tvf.normalize(
                cx, [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
            )
            outs.append(F.normalize(self.clip_jit.encode_image(cx.to(dt)).float(), dim=-1))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def evaluate(
        self,
        ref_512: torch.Tensor,
        rec_512: torch.Tensor,
        ref_dino_256: torch.Tensor,
        ref_clip_img: torch.Tensor,
        ref_clip_txt: torch.Tensor | None = None,
    ) -> dict[str, np.ndarray]:
        rf = ref_512.clamp(0, 1)
        rc = rec_512.clamp(0, 1)
        psnr = (
            (-10.0 * torch.log10((rf - rc).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)))
            .cpu()
            .numpy()
        )
        msssim = batch_msssim(rc, rf).cpu().numpy()
        lp = (
            torch.cat(
                [
                    self.ev.lpips_fn(a * 2 - 1, b * 2 - 1).flatten()
                    for a, b in zip(rf.split(16), rc.split(16))
                ],
                0,
            )
            .cpu()
            .numpy()
        )
        ds = (
            torch.cat(
                [
                    self.dists_net(a, b, require_grad=False, batch_average=False).flatten()
                    for a, b in zip(rf.split(16), rc.split(16))
                ],
                0,
            )
            .cpu()
            .numpy()
        )

        rc_dino = self.ev.dino_tokens(
            F.interpolate(rc, size=(256, 256), mode="bicubic", align_corners=False).clamp(0, 1)
        )
        dino_cos = (ref_dino_256[:, 0] * rc_dino[:, 0]).sum(dim=-1).cpu().numpy()

        rc_clip = self.encode_clip_img(rc)
        clip_i = (ref_clip_img * rc_clip).sum(dim=-1).cpu().numpy()
        out = {
            "psnr": psnr,
            "msssim": msssim,
            "lpips": lp,
            "dists": ds,
            "clip_i": clip_i,
            "dino_cls": dino_cos,
        }
        if ref_clip_txt is not None:
            out["clip_t"] = (ref_clip_txt * rc_clip).sum(dim=-1).cpu().numpy()
        return out


class Metrics:
    """Cache reference features. Supply captions for CLIP-T and labels for Top-1."""

    def __init__(self, rich, images, labels=None, captions=None):
        from torchvision.models import convnext_tiny

        self.text = rich.encode_text_refs(captions) if captions is not None else None
        self.rich, self.images, self.labels = rich, images, labels
        small = F.interpolate(images, 256, mode="bicubic", align_corners=False)
        self.dino = rich.ev.dino_tokens(small.clamp(0, 1) if labels is None else small)
        self.clip = rich.encode_clip_img(images)
        if labels is not None:
            self.model = convnext_tiny(weights=None)
            self.model.load_state_dict(
                torch.load(CONV_WEIGHTS, map_location="cpu", weights_only=True)
            )
            self.model.to(images.device).eval().requires_grad_(False)
            self.mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            self.std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]

    @torch.no_grad()
    def __call__(self, rec):
        scores = self.rich.evaluate(self.images, rec, self.dino, self.clip, self.text)
        if self.labels is not None:
            x = F.interpolate(rec.clamp(0, 1), 224, mode="bicubic", align_corners=False)
            pred = torch.cat(
                [self.model(b).argmax(-1) for b in ((x - self.mean) / self.std).split(25)]
            )
            scores["top1_acc"] = (pred.cpu().numpy() == self.labels).astype(float)
        return scores


def summarize(values, reference=None):
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite results before bootstrap")
    return {
        k: paired_bootstrap_ci(v, None if reference is None else reference[k])
        for k, v in values.items()
    }
