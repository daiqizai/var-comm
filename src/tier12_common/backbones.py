"""Offline loaders for frozen SD1.5 VAE, VQVAE (VAR codebook), and Official SwinJSCC w/ SA&RA."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace as NS

import torch
import torch.nn as nn

from .paths import CKPT_VQVAE, ROUTEB_CFG, SWIN_CKPT, WEIGHTS_ROOT, setup_offline_env

PATCH_NUMS_10 = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)


class FrozenSD15VAE(nn.Module):
    """SD1.5 FP16 VAE wrapper mapping RGB [B,3,256,256] in [0,1] <-> latent [B,4,32,32]."""

    def __init__(self, device: str | torch.device = "cuda:0") -> None:
        super().__init__()
        setup_offline_env()
        from diffusers import AutoencoderKL

        self.dev = torch.device(device)
        self.vae = (
            AutoencoderKL.from_pretrained(
                str(WEIGHTS_ROOT / "sd15_fp16" / "vae"),
                local_files_only=True,
                torch_dtype=torch.float16,
            )
            .eval()
            .requires_grad_(False)
            .to(self.dev, memory_format=torch.channels_last)
        )
        self.scale = float(self.vae.config.scaling_factor)

    @torch.no_grad()
    def encode(self, x_01: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        outs = []
        for xb in x_01.split(batch_size):
            xh = (xb.to(self.dev) * 2.0 - 1.0).half().contiguous(memory_format=torch.channels_last)
            z = self.vae.encode(xh).latent_dist.mean.float() * self.scale
            outs.append(z)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        outs = []
        for zb in z.split(batch_size):
            zh = (zb.to(self.dev) / self.scale).half()
            rec = (self.vae.decode(zh).sample.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            outs.append(rec)
        return torch.cat(outs, dim=0)


def load_sd15_vae(device: str | torch.device = "cuda:0") -> FrozenSD15VAE:
    return FrozenSD15VAE(device=device)


def load_frozen_vqvae(device: str | torch.device = "cuda:0") -> nn.Module:
    """Load frozen VAR VQVAE (vocab_size=4096, z_channels=32, 16x16 grid for 256x256 RGB)."""
    setup_offline_env()
    from models.vqvae import VQVAE

    dev = torch.device(device)
    vae = VQVAE(
        vocab_size=4096,
        z_channels=32,
        ch=160,
        test_mode=True,
        share_quant_resi=4,
        v_patch_nums=PATCH_NUMS_10,
    )
    vae.load_state_dict(torch.load(CKPT_VQVAE, map_location="cpu", weights_only=True), strict=True)
    vae.to(dev).eval().requires_grad_(False)
    return vae


def _swin_mod(module: nn.Module, tokens: torch.Tensor, cond: torch.Tensor, suffix: str = "") -> torch.Tensor:
    layers = getattr(module, "sm_list" + suffix)
    mults = getattr(module, "bm_list" + suffix)
    cond_b = cond.to(dtype=tokens.dtype, device=tokens.device).reshape(tokens.shape[0], 1)
    hid = tokens
    for lyr, gate in zip(layers, mults):
        hid = lyr(hid) * gate(cond_b)[:, None, :]
    return tokens * getattr(module, "sigmoid" + suffix)(layers[-1](hid))


def load_official_swinjscc(
    img_size: int = 256,
    device: str | torch.device = "cuda:0",
) -> tuple[nn.Module, list[int]]:
    """Load official DIV2K-pretrained SwinJSCC w/ SA & RA configured for img_size in {256, 512}."""
    setup_offline_env()
    from swin_nq_routeB.swinjscc_backbone.network import SwinJSCC as SWINJSCC_CLS

    if img_size not in (256, 512):
        raise ValueError(f"SwinJSCC img_size must be 256 or 512, got {img_size}")
    dev = torch.device(device)
    tpl_obj = json.loads((ROUTEB_CFG / "swin_nested_template.json").read_text(encoding="utf-8"))
    nested_96: list[int] = tpl_obj["nested"]

    mode = "SwinJSCC_w/_SAandRA"
    common = dict(
        model=mode,
        img_size=(256, 256),
        C=None,
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )
    cfg = NS(
        logger=None,
        pass_channel=True,
        downsample=4,
        device=dev,
        norm=False,
        CUDA=True,
        encoder_kwargs=dict(
            **common,
            patch_size=2,
            in_chans=3,
            embed_dims=[128, 192, 256, 320],
            depths=[2, 2, 6, 2],
            num_heads=[4, 6, 8, 10],
        ),
        decoder_kwargs=dict(
            **common,
            embed_dims=[320, 256, 192, 128],
            depths=[2, 6, 2, 2],
            num_heads=[10, 8, 6, 4],
        ),
    )
    args = NS(
        model=mode,
        multiple_snr="1,4,7,10,13",
        C="32,64,96,128,192",
        channel_type="awgn",
        trainset="DIV2K",
        distortion_metric="MSE",
    )
    with redirect_stdout(io.StringIO()):
        model = SWINJSCC_CLS(args, cfg)
    state = torch.load(SWIN_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for mod in model.modules():
        if "attn_mask" in mod._buffers:
            mod._non_persistent_buffers_set.add("attn_mask")
    model = model.to(dev).eval().requires_grad_(False)

    h = w = img_size
    for net in (model.encoder, model.decoder):
        for i, layer in enumerate(net.layers):
            scale = 2 ** (i + 1) if net is net is model.encoder else 2 ** (4 - i)
            if net is model.encoder:
                scale = 2 ** (i + 1)
            else:
                scale = 2 ** (4 - i)
            sz = (h // scale, w // scale)
            for blk in layer.blocks:
                blk.input_resolution = sz
                if blk.shift_size:
                    a, b = sz
                    win, shift = blk.window_size, blk.shift_size

                    def _lbls(length: int) -> torch.Tensor:
                        t = torch.arange(length, device=dev)
                        return (t >= length - win).long() + (t >= length - shift).long()

                    ids = 3 * _lbls(a)[:, None] + _lbls(b)[None, :]
                    ids = ids.view(a // win, win, b // win, win).permute(0, 2, 1, 3).reshape(-1, win * win)
                    blk.attn_mask = (ids[:, :, None] != ids[:, None, :]).float() * (-100.0)
                else:
                    blk.attn_mask = None
            if net is model.encoder and layer.downsample is not None:
                layer.downsample.input_resolution = (2 * sz[0], 2 * sz[1])
            if net is model.decoder:
                layer.input_resolution = sz
                if layer.upsample is not None:
                    layer.upsample.input_resolution = sz
    model.decoder.H, model.decoder.W = h, w
    return model, nested_96


@torch.no_grad()
def swinjscc_encode(
    swin: nn.Module,
    nested_96: list[int],
    imgs: torch.Tensor,
    k_ch: int = 32,
    snr_db: float = 10.0,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode RGB [B,3,H,W] -> power-normalized complex tensor [B, k_ch, H//16, W//16] (unit E[|z|^2]=1 per image? No: returns real [B, k_ch, H//16, W//16] normalized so E[z_real^2]=0.5, i.e., complex unit power!) and per-image rms [B, 1]."""
    dev = next(swin.parameters()).device
    ch_ids = torch.tensor(nested_96[:k_ch], device=dev, dtype=torch.long)
    rate_cond = float(max(32, k_ch))
    snr_val = max(1.0, min(15.0, float(snr_db)))
    h16, w16 = imgs.shape[-2] // 16, imgs.shape[-1] // 16
    xs, rmss = [], []
    for xb in imgs.split(batch_size):
        xb_d = xb.to(dev).float()
        bsz = len(xb_d)
        snr_c = torch.full((bsz, 1), snr_val, device=dev)
        z = swin.encoder.patch_embed(xb_d)
        for lyr in swin.encoder.layers:
            z = lyr(z)
        z = swin.encoder.norm(z)
        z = _swin_mod(swin.encoder, z, snr_c, "1")
        z = _swin_mod(swin.encoder, z, xb_d.new_full((bsz, 1), rate_cond), "")
        z320 = z.transpose(1, 2).reshape(bsz, 320, h16, w16)
        z_sel = z320.index_select(1, ch_ids)
        rms = torch.sqrt(z_sel.reshape(bsz, -1).square().mean(dim=1, keepdim=True).clamp_min(1e-8))
        x_norm = (z_sel / rms[:, :, None, None]) / (2.0**0.5)
        xs.append(x_norm)
        rmss.append(rms)
    return torch.cat(xs, dim=0), torch.cat(rmss, dim=0)


@torch.no_grad()
def swinjscc_decode(
    swin: nn.Module,
    nested_96: list[int],
    x_norm: torch.Tensor,
    rms: torch.Tensor,
    img_size: int = 256,
    snr_db: float = 10.0,
    batch_size: int = 16,
) -> torch.Tensor:
    """Decode normalized real tensor [B, k_ch, H//16, W//16] (with E[x^2]=0.5 scale) back to RGB [B,3,H,W] in [0,1]."""
    dev = next(swin.parameters()).device
    k_ch, h16, w16 = x_norm.shape[1], x_norm.shape[2], x_norm.shape[3]
    ch_ids = torch.tensor(nested_96[:k_ch], device=dev, dtype=torch.long)
    snr_val = max(1.0, min(15.0, float(snr_db)))
    outs = []
    for xb, rb in zip(x_norm.split(batch_size), rms.split(batch_size)):
        xb_d = xb.to(dev).float()
        rb_d = rb.to(dev).float()
        bsz = len(xb_d)
        z_hat_sel = xb_d * (2.0**0.5) * rb_d[:, :, None, None]
        z_rec320 = xb_d.new_zeros((bsz, 320, h16, w16))
        z_rec320.index_copy_(1, ch_ids, z_hat_sel)
        tok = z_rec320.flatten(2).transpose(1, 2).contiguous()
        snr_c = torch.full((bsz, 1), snr_val, device=dev)
        tok = _swin_mod(swin.decoder, tok, snr_c, "")
        for lyr in swin.decoder.layers:
            tok = lyr(tok)
        rec = tok.reshape(bsz, img_size, img_size, 3).permute(0, 3, 1, 2).clamp(0.0, 1.0)
        outs.append(rec)
    return torch.cat(outs, dim=0)
