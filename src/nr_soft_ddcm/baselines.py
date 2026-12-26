"""Image baselines at matched channel budgets, including their transport and outage rules."""

from __future__ import annotations

import io
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .ddcm_trajectory import decode_sd_latents, decode_uncoded
from .env import ASSETS, BPGDEC_BIN, BPGENC_BIN, WEIGHTS_DIR
from .hadamard_posterior import int_to_bits_lsb
from .ldpc_3gpp import LDPCBlock
from .link import HARQ, RGB, SLOT, decode_slot, encode_slot, retransmit
from .phy_ofdm_3gpp import rayleigh_qpsk

SWIN_CKPT = WEIGHTS_DIR / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
N_CODED_BITS_TOTAL = 2 * SLOT


def build_bpg_payloads(
    imgs_01: torch.Tensor, max_bytes_list: list[int]
) -> dict[int, list[dict[str, Any]]]:
    """Search odd BPG quantizers, accounting for the two-byte stream length."""
    B_sz, _, H, W = imgs_01.shape
    imgs_np = (
        (imgs_01.cpu().numpy().transpose(0, 2, 3, 1) * 255.0).round().clip(0, 255).astype(np.uint8)
    )
    means_np = imgs_01.mean(dim=(2, 3), keepdim=True).expand(B_sz, 3, H, W).cpu().numpy()
    max_cap = max(max_bytes_list)

    def _encode_one(i: int) -> dict[int, dict[str, Any]]:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_png = td_p / "in.png"
            Image.fromarray(imgs_np[i]).save(in_png, compress_level=1)
            qp_entries = []
            for qp in range(51, 27, -2):
                out_bpg = td_p / f"q{qp}.bpg"
                subprocess.run(
                    [BPGENC_BIN, "-q", str(qp), "-o", str(out_bpg), str(in_png)],
                    check=True,
                    capture_output=True,
                )
                raw_b = out_bpg.read_bytes()
                if len(raw_b) > max_cap - 2:
                    # Monotonic BPG file size: smaller QPs will only be even larger, so early-exit immediately
                    break
                dec_png = td_p / f"d{qp}.png"
                subprocess.run(
                    [BPGDEC_BIN, "-o", str(dec_png), str(out_bpg)], check=True, capture_output=True
                )
                rec_im = Image.open(dec_png).convert("RGB")
                if rec_im.size != (W, H):
                    rec_im = rec_im.resize((W, H), Image.BICUBIC)
                rec_arr = np.asarray(rec_im, dtype=np.float32).transpose(2, 0, 1) / 255.0
                qp_entries.append((len(raw_b), qp, raw_b, rec_arr))

            res_i = {}
            for mb in max_bytes_list:
                fits = [e for e in qp_entries if e[0] <= mb - 2]
                if fits:
                    fits.sort(key=lambda x: x[1])
                    n_b, qp_best, b_pay, rec_arr = fits[0]
                    bit_arr = np.unpackbits(
                        np.frombuffer(int(n_b).to_bytes(2, "big") + b_pay, dtype=np.uint8)
                    )
                    res_i[mb] = {
                        "fits": True,
                        "n_bytes": n_b,
                        "qp": qp_best,
                        "bits": bit_arr,
                        "rec_01": rec_arr,
                        "fallback_01": means_np[i],
                    }
                else:
                    res_i[mb] = {
                        "fits": False,
                        "n_bytes": 0,
                        "qp": 99,
                        "bits": np.zeros((16,), dtype=np.uint8),
                        "rec_01": means_np[i],
                        "fallback_01": means_np[i],
                    }
            return res_i

    with ThreadPoolExecutor(max_workers=12) as ex:
        per_img = list(ex.map(_encode_one, range(B_sz)))
    return {mb: [per_img[i][mb] for i in range(B_sz)] for mb in max_bytes_list}


def packetize_bpg(entries, payload):
    """Fill three equal blocks in order. Zero needed blocks signals a capacity outage."""
    data = np.zeros((len(entries), 3 * payload), dtype=np.uint8)
    needed = np.zeros(len(entries), dtype=int)
    for i, entry in enumerate(entries):
        size = len(entry["bits"])
        if entry["fits"] and size <= data.shape[1]:
            data[i, :size] = entry["bits"]
            needed[i] = math.ceil(size / payload)
    return data.reshape(len(entries), 3, payload), needed


def bpg_reconstructions(entries, needed, delivered, device):
    """Only the codeblocks carrying stream bytes must have arrived intact."""
    success = (needed > 0) & np.all(delivered | (np.arange(3) >= needed[:, None]), axis=1)
    images = [e["rec_01"] if good else e["fallback_01"] for e, good in zip(entries, success)]
    return torch.from_numpy(np.stack(images)).to(device), success


def eval_bpg_5gnr_over_slot(bpg_entries, ldpc_blocks_3, snr_db, seed, dev):
    """Deliver BPG over a fixed slot, using the source mean on outage as in the study."""
    bits, needed = packetize_bpg(bpg_entries, ldpc_blocks_3[0].A)
    channel = rayleigh_qpsk(encode_slot(bits, ldpc_blocks_3), snr_db, seed)
    _, _, ok = decode_slot(channel, ldpc_blocks_3, {}, "M0_Uncalibrated")
    rec, success = bpg_reconstructions(bpg_entries, needed, ok, dev)
    return rec, 1.0 - float(success.mean())


def bpg_harq_trial(entries, blocks, snr, seed, metrics, fit):
    """Spend one RV2 round on the first failed block and score both outage policies."""
    bits, needed = packetize_bpg(entries, blocks[0].A)
    ch = rayleigh_qpsk(encode_slot(bits, blocks), snr, seed)
    initial = decode_slot(ch, blocks, fit)
    failed = ~initial[2]
    targets = np.where(failed.any(1), failed.argmax(1), -1)
    post, ok, trigger = retransmit(bits, blocks, initial, targets, snr, seed, fit)
    # Cached BPG decode is valid only on delivery of the original stream, including its header.
    delivered = ok & np.all((post < 0) == bits, axis=2)
    rec, success = bpg_reconstructions(entries, needed, delivered, metrics.images.device)
    # Preserve the paper's optimistic outage convention separately. The receiver has no source mean.
    legacy = metrics(rec)
    rec[torch.from_numpy(~success).to(rec.device)] = 0.5
    scores = metrics(rec)
    scores.update({f"source_mean_fallback_{k}": v for k, v in legacy.items()})
    re = SLOT + HARQ * trigger
    return dict(
        scores,
        p_harq=trigger,
        expected_re=re,
        cbr_eff=re / RGB,
        outage_rate=~success,
        no_fit_rate=needed == 0,
    )


def build_orthonormal_dct_1d(n: int, device: torch.device) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=torch.float64).unsqueeze(0)
    mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    scale = torch.full((n, 1), math.sqrt(2.0 / n), device=device, dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / n)
    return (scale * mat).float()


# Official DIV2K-Pretrained SwinJSCC w/ SA & RA Loader (SA and RA)


def load_official_swinjscc_512(device: torch.device) -> tuple[nn.Module, list[int]]:
    from swinjscc_backbone.network import SwinJSCC as SWINJSCC_CLS

    tpl_obj = json.loads(
        (ASSETS / "configs" / "swin_nested_template.json").read_text(encoding="utf-8")
    )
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
        device=device,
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
            **common, embed_dims=[320, 256, 192, 128], depths=[2, 6, 2, 2], num_heads=[10, 8, 6, 4]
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
    model = model.to(device).eval()
    model.requires_grad_(False)

    # Configure window resolution for 512x512
    h, w = 512, 512
    for net in (model.encoder, model.decoder):
        for i, layer in enumerate(net.layers):
            scale = 2 ** (i + 1) if net is model.encoder else 2 ** (4 - i)
            sz = (h // scale, w // scale)
            for blk in layer.blocks:
                blk.input_resolution = sz
                if blk.shift_size:
                    a, b = sz
                    win, shift = blk.window_size, blk.shift_size

                    def _lbls(length: int) -> torch.Tensor:
                        t = torch.arange(length, device=device)
                        return (t >= length - win).long() + (t >= length - shift).long()

                    ids = 3 * _lbls(a)[:, None] + _lbls(b)[None, :]
                    ids = (
                        ids.view(a // win, win, b // win, win)
                        .permute(0, 2, 1, 3)
                        .reshape(-1, win * win)
                    )
                    blk.attn_mask = (ids[:, :, None] != ids[:, None, :]).float() * (-100.0)
            if net is model.encoder and layer.downsample is not None:
                layer.downsample.input_resolution = (2 * sz[0], 2 * sz[1])
            if net is model.decoder:
                layer.input_resolution = sz
                if layer.upsample is not None:
                    layer.upsample.input_resolution = sz
    model.decoder.H, model.decoder.W = h, w
    return model, nested_96


def _swin_mod(
    module: nn.Module, tokens: torch.Tensor, cond: torch.Tensor, suffix: str = ""
) -> torch.Tensor:
    layers = getattr(module, "sm_list" + suffix)
    mults = getattr(module, "bm_list" + suffix)
    cond_b = cond.to(dtype=tokens.dtype, device=tokens.device).reshape(tokens.shape[0], 1)
    hid = tokens
    for lyr, gate in zip(layers, mults):
        hid = lyr(hid) * gate(cond_b)[:, None, :]
    return tokens * getattr(module, "sigmoid" + suffix)(layers[-1](hid))


@torch.no_grad()
def eval_swinjscc_analog_rayleigh(
    swin: nn.Module,
    nested_96: list[int],
    imgs_512: torch.Tensor,
    k_ch: int,  # 12 channels for 6144 symbols, 32 for the native rate
    snr_db: float,
    seed: int,
) -> torch.Tensor:
    """Transmit k_ch nested SwinJSCC channels over paired 4-subband Rayleigh block-fading channel with MMSE equalization."""
    dev = imgs_512.device
    outs = []
    ch_ids = torch.tensor(nested_96[:k_ch], device=dev, dtype=torch.long)
    rate_cond_val = float(max(32, k_ch))  # SwinJSCC RA ModNet trained on C >= 32
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sigma_real = math.sqrt(1.0 / (2.0 * snr_lin))

    for b0 in range(0, len(imgs_512), 8):
        xb = imgs_512[b0 : b0 + 8]
        bsz = len(xb)
        snr_c = torch.full((bsz, 1), max(1.0, min(15.0, float(snr_db))), device=dev)
        z = swin.encoder.patch_embed(xb)
        for lyr in swin.encoder.layers:
            z = lyr(z)
        z = swin.encoder.norm(z)
        z = _swin_mod(swin.encoder, z, snr_c, "1")
        z = _swin_mod(swin.encoder, z, xb.new_full((bsz, 1), rate_cond_val), "")
        z320 = z.transpose(1, 2).reshape(bsz, 320, 32, 32)

        z_sel = z320.index_select(1, ch_ids).reshape(
            bsz, -1
        )  # [bsz, 1024 * k_ch] real dims = 512 * k_ch complex symbols
        # Strictly normalize per-image complex symbol energy E[|x_c|^2] == 1.0 (E[x_real^2] == 0.5)
        rms = torch.sqrt(z_sel.square().mean(dim=1, keepdim=True).clamp_min(1e-8))
        x_real = (z_sel / rms) / math.sqrt(2.0)

        n_syms = x_real.shape[1] // 2
        sub_idx = np.arange(n_syms) % 4
        x_hat_real = torch.empty_like(x_real)
        for i in range(bsz):
            img_idx = b0 + i
            rng = np.random.default_rng(int(seed) * 10007 + img_idx * 131)
            hr, hi = rng.standard_normal(4), rng.standard_normal(4)
            h_sub = np.maximum(1e-4, np.sqrt(0.5 * (hr**2 + hi**2))).astype(np.float32)
            h_bit = torch.from_numpy(np.repeat(h_sub[sub_idx], 2)).to(dev)
            noise = torch.from_numpy(
                rng.normal(0.0, sigma_real, size=x_real.shape[1]).astype(np.float32)
            ).to(dev)
            y_r = h_bit * x_real[i] + noise
            # Exact linear MMSE equalization for E[x_real^2] = 0.5, Var(noise) = 1/(2*SNR) => h / (h^2 + 1/SNR)
            w_mmse = h_bit / (h_bit.square() + (1.0 / snr_lin))
            x_hat_real[i] = w_mmse * y_r

        z_hat_sel = (x_hat_real * math.sqrt(2.0) * rms).reshape(bsz, k_ch, 32, 32)
        z_rec320 = torch.zeros_like(z320)
        z_rec320.index_copy_(1, ch_ids, z_hat_sel)

        tok = z_rec320.flatten(2).transpose(1, 2).contiguous()
        tok = _swin_mod(swin.decoder, tok, snr_c, "")
        for lyr in swin.decoder.layers:
            tok = lyr(tok)
        rec = tok.reshape(bsz, 512, 512, 3).permute(0, 3, 1, 2).clamp(0.0, 1.0)
        outs.append(rec)
    return torch.cat(outs, dim=0)


# SD-VAE Analog & Digital (Quantized + 3GPP 5G NR LDPC) Baselines @ 6,144 REs


@torch.no_grad()
def eval_sdvae_analog_and_digital_6144(
    vae,
    lat_64: torch.Tensor,  # [B, 4, 64, 64] = 16,384 real dims
    F64: torch.Tensor,  # [64, 64] orthonormal 1D DCT
    unif_blks_3: list[LDPCBlock],  # 3 x (1408 info -> 2048 QPSK REs) = 6,144 REs
    fit_models: dict[str, Any],
    snr_db: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare analog low-pass DCT and digital 5/3/2-bit quantization at 6144 REs.

    Each digital payload includes 48 scale bits and 4176 quantized coefficient bits.
    """
    B_sz = lat_64.shape[0]
    dev = lat_64.device
    # 2D Orthonormal DCT per latent channel: [B, 4, 64, 64]
    tmp = torch.einsum("ih,bchw->bciw", F64, lat_64)
    dct_2d = torch.einsum("jw,bciw->bcij", F64, tmp)  # [B, 4, 64, 64]

    # Sort spatial frequencies (u, v) by u^2 + v^2 so top frequencies preserve 2D isotropic low-pass energy
    uu, vv = torch.meshgrid(
        torch.arange(64, device=dev), torch.arange(64, device=dev), indexing="ij"
    )
    freq_order = torch.argsort((uu.square() + vv.square()).reshape(-1))
    dct_flat = dct_2d.reshape(B_sz, 4, 4096)[:, :, freq_order]  # [B, 4, 4096]

    # --- (1) Analog SD-VAE JSCC: keep top 3,072 spatial frequencies x 4 channels = 12,288 real dims = 6,144 complex symbols! ---
    a_keep = dct_flat[:, :, :3072].reshape(B_sz, 12288)
    rms_a = torch.sqrt(a_keep.square().mean(dim=1, keepdim=True).clamp_min(1e-8))
    x_real = (a_keep / rms_a) / math.sqrt(2.0)
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sigma_real = math.sqrt(1.0 / (2.0 * snr_lin))
    sub_idx = np.arange(6144) % 4
    x_hat_a = torch.empty_like(x_real)
    for i in range(B_sz):
        rng = np.random.default_rng(int(seed) * 10007 + i * 131)
        hr, hi = rng.standard_normal(4), rng.standard_normal(4)
        h_sub = np.maximum(1e-4, np.sqrt(0.5 * (hr**2 + hi**2))).astype(np.float32)
        h_bit = torch.from_numpy(np.repeat(h_sub[sub_idx], 2)).to(dev)
        noise = torch.from_numpy(rng.normal(0.0, sigma_real, size=12288).astype(np.float32)).to(dev)
        y_r = h_bit * x_real[i] + noise
        x_hat_a[i] = (h_bit / (h_bit.square() + 1.0 / snr_lin)) * y_r

    dct_rec_a = torch.zeros_like(dct_flat)
    dct_rec_a[:, :, :3072] = (x_hat_a * math.sqrt(2.0) * rms_a).reshape(B_sz, 4, 3072)
    dct_2d_a = torch.zeros_like(dct_2d).reshape(B_sz, 4, 4096)
    dct_2d_a.index_copy_(2, freq_order, dct_rec_a)
    lat_rec_a = torch.einsum(
        "jw,bchj->bchw", F64, torch.einsum("ih,bcij->bchj", F64, dct_2d_a.reshape(B_sz, 4, 64, 64))
    )
    rec_analog = decode_sd_latents(vae, lat_rec_a)

    # --- (2) Quantized Digital SD-VAE + 3GPP 5G NR LDPC (4,224 payload bits -> 6,144 QPSK REs) ---
    # 3 frequency bands (DC/Low 32 coeffs @ 5 bits = 640 bits + Mid 160 coeffs @ 3 bits = 1920 bits + High 202 coeffs @ 2 bits = 1616 bits
    # + 48 bits header for 3x fp16 band scales = 640 + 1920 + 1616 + 48 = 4,224 bits!)
    b1_c = dct_flat[:, :, :32].reshape(B_sz, 128)  # 128 * 5 = 640 bits
    b2_c = dct_flat[:, :, 32:192].reshape(B_sz, 640)  # 640 * 3 = 1920 bits
    b3_c = dct_flat[:, :, 192:394].reshape(B_sz, 808)  # 808 * 2 = 1616 bits

    s1 = b1_c.abs().amax(dim=1, keepdim=True).clamp_min(1e-4)
    s2 = (b2_c.std(dim=1, keepdim=True) * 2.5).clamp_min(1e-4)
    s3 = (b3_c.std(dim=1, keepdim=True) * 2.1).clamp_min(1e-4)

    # Charge 48-bit quantizer scale metadata explicitly inside CB0
    scales_fp16 = np.stack(
        [s1.squeeze(1).cpu().numpy(), s2.squeeze(1).cpu().numpy(), s3.squeeze(1).cpu().numpy()],
        axis=1,
    ).astype(np.float16)
    hdr_bits_48 = np.unpackbits(scales_fp16.view(np.uint8), axis=1)  # [B, 48]

    def quant_u(x: torch.Tensor, sc: torch.Tensor, nb: int) -> np.ndarray:
        lv = (1 << nb) - 1
        qi = torch.round((((x / sc).clamp(-1.0, 1.0) + 1.0) * 0.5 * lv)).long().clamp(0, lv)
        return int_to_bits_lsb(qi, nb).reshape(B_sz, -1).cpu().numpy().astype(np.uint8)

    all_4224 = np.concatenate(
        [hdr_bits_48, quant_u(b1_c, s1, 5), quant_u(b2_c, s2, 3), quant_u(b3_c, s3, 2)], axis=1
    )
    assert all_4224.shape == (B_sz, 4224)
    st_3 = all_4224.reshape(B_sz, 3, 1408)
    channel = rayleigh_qpsk(encode_slot(st_3, unif_blks_3), snr_db, seed)
    _, post, _ = decode_slot(channel, unif_blks_3, fit_models)
    llrs_4224 = post.reshape(B_sz, -1)

    # Decode 48-bit scale header (clamped to sane latent scale bounds [0.01, 60.0] if CB0 fails CRC)
    hdr_hard = (llrs_4224[:, :48] < 0.0).astype(np.uint8)
    sc_rx = np.packbits(hdr_hard, axis=1).view(np.float16).astype(np.float32)
    sc_rx = np.nan_to_num(sc_rx, nan=2.0, posinf=10.0, neginf=2.0)
    s1_rx = torch.from_numpy(np.clip(sc_rx[:, 0:1], 0.5, 55.0)).to(dev)
    s2_rx = torch.from_numpy(np.clip(sc_rx[:, 1:2], 0.1, 15.0)).to(dev)
    s3_rx = torch.from_numpy(np.clip(sc_rx[:, 2:3], 0.05, 10.0)).to(dev)

    llrs_t = torch.from_numpy(llrs_4224[:, 48:]).to(dev, dtype=torch.float32)

    def soft_deq(l_seg: torch.Tensor, n_elem: int, nb: int, sc: torch.Tensor) -> torch.Tensor:
        lv = float((1 << nb) - 1)
        p1 = torch.sigmoid(-l_seg.reshape(B_sz, n_elem, nb))
        w = 2.0 ** torch.arange(nb, device=dev, dtype=torch.float32)
        e_i = (p1 * w).sum(dim=-1)
        v_i = (p1 * (1.0 - p1) * w.square()).sum(dim=-1)
        rel = 1.0 / (1.0 + 4.0 * v_i / (lv**2))
        return (((e_i / lv) * 2.0 - 1.0) * rel) * sc

    b1_h = soft_deq(llrs_t[:, :640], 128, 5, s1_rx).reshape(B_sz, 4, 32)
    b2_h = soft_deq(llrs_t[:, 640:2560], 640, 3, s2_rx).reshape(B_sz, 4, 160)
    b3_h = soft_deq(llrs_t[:, 2560:4176], 808, 2, s3_rx).reshape(B_sz, 4, 202)

    dct_rec_d = torch.zeros_like(dct_flat)
    dct_rec_d[:, :, :32] = b1_h
    dct_rec_d[:, :, 32:192] = b2_h
    dct_rec_d[:, :, 192:394] = b3_h
    dct_2d_d = torch.zeros_like(dct_2d).reshape(B_sz, 4, 4096)
    dct_2d_d.index_copy_(2, freq_order, dct_rec_d)
    lat_rec_d = torch.einsum(
        "jw,bchj->bchw", F64, torch.einsum("ih,bcij->bchj", F64, dct_2d_d.reshape(B_sz, 4, 64, 64))
    )
    rec_digital = decode_sd_latents(vae, lat_rec_d)
    return rec_analog, rec_digital


def decode_uncoded_12288_rx(
    bits_12288, unet, null_emb, alphas_cumprod, timesteps, *, snr_db, seed, hard
):
    channel = rayleigh_qpsk(bits_12288, snr_db, seed)
    return decode_uncoded(channel, unet, null_emb, alphas_cumprod, timesteps, hard)


def decode_rep_uep_6144(
    stage_bits: np.ndarray,  # [B, 3, 1408] = 4,224 info bits
    snr_db: float,
    seed: int,
) -> np.ndarray:
    """Repetition-UEP matched to 12,288 coded bits (6,144 QPSK REs):
    - Stage 0 (1,408 bits): 4x repetition -> 5,632 coded bits
    - Stage 1 (1,408 bits): 3x repetition -> 4,224 coded bits
    - Stage 2 (1,408 bits): 2x on first 1,024 bits + 1x on last 384 bits -> 2,048 + 384 = 2,432 coded bits
    Total = 5,632 + 4,224 + 2,432 = 12,288 coded bits = 6,144 QPSK REs
    """
    B_sz = stage_bits.shape[0]
    s0 = np.tile(stage_bits[:, 0, :], (1, 4))  # 5632
    s1 = np.tile(stage_bits[:, 1, :], (1, 3))  # 4224
    s2 = np.concatenate(
        [np.tile(stage_bits[:, 2, :1024], (1, 2)), stage_bits[:, 2, 1024:]], axis=1
    )  # 2432
    coded = np.concatenate([s0, s1, s2], axis=1)
    assert coded.shape == (B_sz, N_CODED_BITS_TOTAL)
    ch_llrs = rayleigh_qpsk(coded, snr_db=snr_db, seed=seed)

    post = np.empty((B_sz, 3, 1408), dtype=np.float32)
    post[:, 0, :] = ch_llrs[:, :5632].reshape(B_sz, 4, 1408).sum(axis=1)
    post[:, 1, :] = ch_llrs[:, 5632:9856].reshape(B_sz, 3, 1408).sum(axis=1)
    l2 = ch_llrs[:, 9856:]
    post[:, 2, :1024] = l2[:, :2048].reshape(B_sz, 2, 1024).sum(axis=1)
    post[:, 2, 1024:] = l2[:, 2048:]
    return np.clip(post, -36.0, 36.0)
