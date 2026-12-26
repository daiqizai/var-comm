"""Frozen SD-v1.5 trajectories. The transmitter mirrors every clean receiver update."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from .env import SD15_DIR
from .hadamard_posterior import fwht_lastdim, int_to_bits_lsb, z_gamma

if TYPE_CHECKING:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

DIM = 4 * 64 * 64
SCHEDULES = [(28, 24, 16), (16, 12, 32), (12, 9, 32), (8, 6, 64)]


def load_frozen_sd15(
    device: torch.device,
) -> tuple[AutoencoderKL, UNet2DConditionModel, torch.Tensor, DDIMScheduler]:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    vae = (
        AutoencoderKL.from_pretrained(str(SD15_DIR), subfolder="vae", torch_dtype=torch.float16)
        .to(device)
        .eval()
    )
    unet = (
        UNet2DConditionModel.from_pretrained(
            str(SD15_DIR), subfolder="unet", torch_dtype=torch.float16
        )
        .to(device)
        .eval()
    )
    tokenizer = CLIPTokenizer.from_pretrained(str(SD15_DIR), subfolder="tokenizer")
    text_enc = (
        CLIPTextModel.from_pretrained(
            str(SD15_DIR), subfolder="text_encoder", torch_dtype=torch.float16
        )
        .to(device)
        .eval()
    )
    sched = DDIMScheduler.from_pretrained(str(SD15_DIR), subfolder="scheduler")

    with torch.no_grad():
        toks = tokenizer(
            [""], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt"
        )
        null_emb = text_enc(toks.input_ids.to(device))[0].detach()  # [1, 77, 768] fp16
    del text_enc
    torch.cuda.empty_cache()
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    return vae, unet, null_emb, sched


@torch.no_grad()
def encode_sd_latents(vae: AutoencoderKL, imgs_01: torch.Tensor) -> torch.Tensor:
    """Encode [B, 3, 512, 512] in [0,1] -> [B, 4, 64, 64] float32 scaled by 0.18215."""
    outs = []
    for xb in imgs_01.split(8):
        inp = (xb * 2.0 - 1.0).to(dtype=torch.float16)
        z = vae.encode(inp).latent_dist.mode().float() * vae.config.scaling_factor
        outs.append(z)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def decode_sd_latents(vae: AutoencoderKL, z: torch.Tensor) -> torch.Tensor:
    """Decode [B, 4, 64, 64] float32 -> [B, 3, 512, 512] in [0,1]."""
    outs = []
    for zb in z.split(6):
        zin = (zb / vae.config.scaling_factor).to(dtype=torch.float16)
        rec = vae.decode(zin).sample.float()
        outs.append(((rec.clamp(-1.0, 1.0) + 1.0) * 0.5))
    return torch.cat(outs, dim=0)


def step_permutation_and_signs(
    d: int, step_idx: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared PRNG permutation P_t and Rademacher signs D_t for implicit Hadamard codebook at step_idx."""
    gen = torch.Generator(device=device).manual_seed(100003 + 7919 * int(step_idx))
    perm = torch.randperm(d, generator=gen, device=device)
    inv_perm = torch.argsort(perm)
    signs = torch.randint(0, 2, (d,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
    return perm, inv_perm, signs


def _layout(total, active, blocks, dimension=DIM):
    if not 0 < active <= total or not 0 < blocks <= dimension or dimension % blocks:
        raise ValueError("Active steps must fit the schedule and M must divide the latent size")
    k = dimension // blocks
    return k, k.bit_length()


def pack_stages(packets):
    """Flatten LSB-first indices followed by their signs, then split in time order."""
    if not packets:
        raise ValueError("Expected at least one active step")
    bits = [torch.cat((p["idx_bits"], p["sign_bit"][..., None]), -1).flatten(1) for p in packets]
    stream = torch.cat(bits, 1)
    # Custom schedules may leave one or two unused positions in the last packet.
    padding = -stream.size(1) % 3
    if padding:
        stream = F.pad(stream, (0, padding))
    return stream.reshape(len(bits[0]), 3, -1).byte().cpu().numpy()


@torch.no_grad()
def _run(unet, emb, alpha, ts, active, blocks, *, target=None, post=None, gamma=0.0, sparse=False):
    """With a target, quantize residuals. With observations, infer the same innovations."""
    n = len(target) if target is not None else len(post)
    device = emb.device
    dimension = DIM // 2 if sparse else DIM
    k, width = _layout(len(ts), active, blocks, dimension)
    if post is not None:
        count = active * blocks * width
        stream = torch.as_tensor(post, dtype=torch.float32, device=device).flatten(1)
        if stream.size(1) != count + (-count % 3):
            raise ValueError("Packet length does not match the active schedule")
        llrs = stream[:, :count].reshape(n, active, blocks, width)
    generator = torch.Generator(device=device).manual_seed(20261226)
    x = (
        torch.randn((1, 4, 64, 64), generator=generator, device=device)
        .expand(n, -1, -1, -1)
        .clone()
    )
    cond = emb.expand(n, -1, -1)
    packets = []
    for j, (t, prev) in enumerate(zip(ts, ts[1:] + [0])):
        a, p = alpha[t].item(), alpha[prev].item() if prev > 0 else 1.0
        times = torch.full((n,), t, dtype=torch.long, device=device)
        eps = unet(x.half(), times, encoder_hidden_states=cond).sample.float()
        x0 = ((x - math.sqrt(1 - a) * eps) / math.sqrt(a)).clamp(-4.5, 4.5)
        if j >= active:
            x = math.sqrt(p) * x0 + math.sqrt(1 - p) * eps
            continue
        sigma = math.sqrt((1 - p) / (1 - a) * (1 - a / p))
        direction = math.sqrt(max(0, 1 - p - sigma**2)) * eps
        drift = math.sqrt(p) * x0 + direction
        perm, inv, signs = step_permutation_and_signs(DIM, j + (500 if sparse else 0), device)
        if target is not None:
            residual = (
                math.sqrt(p) * (target - x0)
                if sparse
                else math.sqrt(p) * target + direction - drift
            )
            values = residual.flatten(1)[:, perm[:dimension]] * signs[:dimension]
            corr = fwht_lastdim(values.reshape(n, blocks, k))
            index = corr.abs().argmax(-1)
            sign = (corr.gather(-1, index[..., None]).squeeze(-1) < 0).long()
            packets.append(dict(idx_bits=int_to_bits_lsb(index, width - 1), sign_bit=sign))
            z = fwht_lastdim(F.one_hot(index, k).float()) * math.sqrt(k) * (1 - 2 * sign[..., None])
        else:
            step = llrs[:, j]
            z = z_gamma(step[..., :-1], step[..., -1], gamma)
        noise = z.flatten(1)
        if sparse:
            noise = F.pad(noise * math.sqrt(2), (0, DIM - dimension))
        x = drift + sigma * (noise * signs)[:, inv].reshape_as(x)
    return x, packets


def encode_ddcm_bitstream(
    x0_lat, unet, null_emb, alphas_cumprod, timesteps, active_steps, M_blocks
):
    """Quantize a constant-M active prefix followed by deterministic DDIM steps."""
    if len(M_blocks) < active_steps or len(set(M_blocks[:active_steps])) != 1:
        raise ValueError("Specify one common block count for the active prefix")
    x, packets = _run(
        unet, null_emb, alphas_cumprod, timesteps, active_steps, M_blocks[0], target=x0_lat
    )
    return dict(packets=packets, x0_clean_codebook=x)


def reconstruct_from_post_llrs(
    stage_post_llrs,
    unet,
    null_emb,
    alphas_cumprod,
    timesteps,
    *,
    gamma_rdp=0.0,
    temp_sharpen=None,
    active=24,
    blocks=16,
):
    if temp_sharpen is not None:
        stage_post_llrs = np.clip(stage_post_llrs / max(1e-3, temp_sharpen), -40.0, 40.0)
    return _run(
        unet,
        null_emb,
        alphas_cumprod,
        timesteps,
        active,
        blocks,
        post=stage_post_llrs,
        gamma=gamma_rdp,
    )[0]


class Trajectory:
    """Configure (total steps, active steps, M) once for both endpoints."""

    def __init__(self, models, spec):
        self.vae, self.unet, self.emb, scheduler = models
        total, self.active, self.m = spec
        k, width = _layout(*spec)
        info_bits = self.active * self.m * width
        self.payload = (info_bits + 2) // 3
        scheduler.set_timesteps(total, device=self.emb.device)
        self.ts = scheduler.timesteps.tolist()
        self.alpha = scheduler.alphas_cumprod.to(self.emb.device)
        self.meta = dict(
            S_tot=total,
            S_act=self.active,
            M=self.m,
            K=k,
            b_blk=width,
            bits_per_stage=self.payload,
            info_bits=info_bits,
            timesteps=self.ts,
            final_active_sigma_zero=(total == self.active),
        )

    def encode(self, images):
        target = encode_sd_latents(self.vae, images)
        x, packets = _run(
            self.unet, self.emb, self.alpha, self.ts, self.active, self.m, target=target
        )
        return pack_stages(packets), x

    def reconstruct_latents(self, post, gamma=0.0, temp_sharpen=None):
        return reconstruct_from_post_llrs(
            post,
            self.unet,
            self.emb,
            self.alpha,
            self.ts,
            active=self.active,
            blocks=self.m,
            gamma_rdp=gamma,
            temp_sharpen=temp_sharpen,
        )

    def reconstruct(self, post, gamma=0.0):
        return decode_sd_latents(self.vae, self.reconstruct_latents(post, gamma))


def encode_uncoded(x0_lat, unet, null_emb, alphas_cumprod, timesteps):
    """Sparse baseline with 24 × 64 × 8 raw bits and half the coordinates per step."""
    x, packets = _run(unet, null_emb, alphas_cumprod, timesteps, 24, 64, target=x0_lat, sparse=True)
    return dict(x0_clean=x, bits_12288=pack_stages(packets).reshape(len(x), -1))


def decode_uncoded(llrs, unet, emb, alpha, ts, hard):
    return _run(unet, emb, alpha, ts, 24, 64, post=llrs, gamma=float(hard), sparse=True)[0]
