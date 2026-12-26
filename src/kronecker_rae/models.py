"""Frozen representation autoencoder, whitening statistics and CovAlign EMA."""
import torch
from zca_rae.dit import DiT
from zca_rae.whitening import Whitener

from .env import CONFIGS, WEIGHTS


def load_official_rae_and_covalign(device: torch.device, *, with_vae=False):
    """Load local frozen backbones. Only the SD-VAE comparison needs diffusers."""
    from stage1.rae import RAE

    ckpt_root = WEIGHTS
    dinov2_dir = str(ckpt_root / "dinov2_wreg_base")
    vitxl_ckpt = ckpt_root / "rae_collections" / "decoders/dinov2/wReg_base/ViTXL_n08/model.pt"
    decb_ckpt = ckpt_root / "rae_collections" / "decoders/dinov2/wReg_base/decB_ganv3/dinov2_decoder.pt"

    if vitxl_ckpt.exists():
        dec_cfg = str(CONFIGS / "nyu_rae_decoder" / "ViTXL")
        dec_path = str(vitxl_ckpt)
        dec_tag = "ViTXL_n08 (official CovAlign-RAE paired decoder)"
    else:
        dec_cfg = str(CONFIGS / "nyu_rae_decoder" / "ViTB")
        dec_path = str(decb_ckpt)
        dec_tag = "decB_ganv3 (official NYU RAE ViT-B decoder)"
    print(f"Loading official NYU RAE with {dec_tag}...", flush=True)

    rae = RAE(
        encoder_cls="Dinov2withNorm",
        encoder_config_path=dinov2_dir,
        encoder_input_size=224,
        encoder_params={"dinov2_path": dinov2_dir, "normalize": True},
        decoder_config_path=dec_cfg,
        decoder_patch_size=16,
        pretrained_decoder_path=dec_path,
        noise_tau=0.0,
        reshape_to_2d=False,
        normalization_stat_path=None,
    ).to(device).eval()
    rae.requires_grad_(False)

    cov_dir = ckpt_root / "covalign_rae"
    w_diag = Whitener.load(str(cov_dir / "stats/dinov2/whitener_diag.pt")).to(device)
    w_zca = Whitener.load(str(cov_dir / "stats/dinov2/whitener_zca.pt")).to(device)
    moments = torch.load(cov_dir / "stats/dinov2/moments.pt", map_location="cpu", weights_only=True)
    # Covariance in standardized y = W_diag (z - mu) coordinates:
    W_d = w_diag.W.cpu().double()
    sig_raw = moments["sigma"].double() if "sigma" in moments else moments["cov"].double()
    sig_y = 0.5 * (W_d @ sig_raw @ W_d.T + (W_d @ sig_raw @ W_d.T).T)

    # Load official 400k CovAlign DiT-B EMA weights
    dit = DiT(in_dim=768, hidden=768, depth=12, heads=12, num_classes=1000).to(device)
    dit_ckpt_path = cov_dir / "checkpoints/main_400k_fp32/dit_b_dinov2_covalign_fp32_400k.pt"
    ckpt = torch.load(dit_ckpt_path, map_location="cpu", weights_only=False)
    dit.load_state_dict(ckpt["model"])
    if "ema" in ckpt and "shadow" in ckpt["ema"]:
        params = dict(dit.named_parameters())
        for name, avg in ckpt["ema"]["shadow"].items():
            params[name].data.copy_(avg.to(device=params[name].device, dtype=params[name].dtype))
    del ckpt
    dit.eval().requires_grad_(False)

    sd_vae = None
    if with_vae:
        from diffusers import AutoencoderKL

        sd_vae = AutoencoderKL.from_pretrained(
            str(ckpt_root / "sd15_fp16"), subfolder="vae", torch_dtype=torch.float16
        ).to(device).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    return rae, w_diag, w_zca, sig_y.float().to(device), dit, sd_vae


@torch.no_grad()
def rae_encode_batches(rae, imgs_01: torch.Tensor, bs: int = 24) -> torch.Tensor:
    outs = []
    for xb in imgs_01.split(bs):
        outs.append(rae.encode(xb).float())
    return torch.cat(outs, dim=0)  # [N, 256, 768]


@torch.no_grad()
def rae_decode_batches(rae, z_raw: torch.Tensor, bs: int = 16) -> torch.Tensor:
    outs = []
    for zb in z_raw.split(bs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=zb.is_cuda):
            rec = rae.decode(zb)
        outs.append(rec.float().clamp(0.0, 1.0))
    return torch.cat(outs, dim=0)


def load_adapter(model, path):
    """Require exactly the trainable keys before overlaying a partial checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if set(saved) != expected:
        raise ValueError(f"Unexpected adapter key difference: {set(saved) ^ expected}")
    model.load_state_dict(saved, strict=False)
    return saved


def adapter_state(model):
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
