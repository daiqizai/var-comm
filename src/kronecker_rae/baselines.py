"""Paired SwinJSCC SA/RA, SD-VAE DCT and link-adapted BPG/NR baselines."""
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
from PIL import Image
from torch import nn

from .basis import RECT as CONFIG, dct_1d
from .env import CONFIGS, WEIGHTS, BPGENC_BIN, BPGDEC_BIN
from .ldpc import SoftNR3GPPLDPCBlock, load_ldpc_c_lib
from .lmmse import Slot

SWIN_CKPT = WEIGHTS / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
RATES = (0.25, 0.34, 0.50, 0.65)
R1 = [(b, snr) for b in CONFIG for snr in
      ((0., 4., 8., 12.) if b in (1024, 4096) else (4.,))]


def swin_mod(module, tokens, cond, suffix=""):
    layers = getattr(module, "sm_list" + suffix)
    mults = getattr(module, "bm_list" + suffix)
    cond_b = cond.to(dtype=tokens.dtype, device=tokens.device).reshape(tokens.shape[0], 1)
    hid = tokens
    for lyr, gate in zip(layers, mults):
        hid = lyr(hid) * gate(cond_b)[:, None, :]
    return tokens * getattr(module, "sigmoid" + suffix)(layers[-1](hid))


def load_official_swinjscc_256(device: torch.device) -> tuple[nn.Module, list[int]]:
    """Load official DIV2K SwinJSCC checkpoint with its PyTorch-1.12 tie-breaking nested channel table
    (required because PyTorch 2.x changed torch.sort tie-breaking on saturated 1.0 rate gates)."""
    from swinjscc_backbone.network import SwinJSCC

    tpl_obj = json.loads((CONFIGS / "swin_nested_template.json").read_text(encoding="utf-8"))
    nested_96: list[int] = tpl_obj["nested"]
    mode = "SwinJSCC_w/_SAandRA"
    common = dict(
        model=mode, img_size=(256, 256), C=None, window_size=8, mlp_ratio=4.0,
        qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm, patch_norm=True,
    )
    cfg = NS(
        logger=None, pass_channel=True, downsample=4, device=device, norm=False, CUDA=True,
        encoder_kwargs=dict(**common, patch_size=2, in_chans=3, embed_dims=[128, 192, 256, 320], depths=[2, 2, 6, 2], num_heads=[4, 6, 8, 10]),
        decoder_kwargs=dict(**common, embed_dims=[320, 256, 192, 128], depths=[2, 6, 2, 2], num_heads=[10, 8, 6, 4]),
    )
    args = NS(model=mode, multiple_snr="1,4,7,10,13", C="32,64,96,128,192", channel_type="awgn", trainset="DIV2K", distortion_metric="MSE")
    with redirect_stdout(io.StringIO()):
        model = SwinJSCC(args, cfg)
    state = torch.load(SWIN_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for mod in model.modules():
        if "attn_mask" in mod._buffers:
            mod._non_persistent_buffers_set.add("attn_mask")
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, nested_96


def swin_reconstruct(swin, images, slot):
    model, nested = swin
    k_ch = 2 * slot.budget // 256
    ids = torch.tensor(nested[:k_ch], dtype=torch.long, device=images.device)
    rate_cond_val = float(max(32, k_ch))
    snr_c = images.new_full((len(images), 1), max(1., min(15., slot.snr)))
    selected = []
    for xb, cond in zip(images.split(8), snr_c.split(8)):
        z = model.encoder.patch_embed(xb)
        for layer in model.encoder.layers:
            z = layer(z)
        z = swin_mod(model.encoder, model.encoder.norm(z), cond, "1")
        z = swin_mod(model.encoder, z, torch.full_like(cond, rate_cond_val))
        assert z.shape[1:] == (256, 320)
        selected.append(z.transpose(1, 2).index_select(1, ids).flatten(1))
    rx = slot.analog(torch.cat(selected)).view(len(images), k_ch, 256)
    outputs = []
    for part, cond in zip(rx.split(8), snr_c.split(8)):
        full = part.new_zeros((len(part), 320, 256))
        full.index_copy_(1, ids, part)
        tok = swin_mod(model.decoder, full.transpose(1, 2).contiguous(), cond)
        for layer in model.decoder.layers:
            tok = layer(tok)
        outputs.append(tok.reshape(len(part), 256, 256, 3).permute(0, 3, 1, 2))
    return torch.cat(outputs).clamp(0, 1)


class SDEigen:
    def __init__(self, vae, images):
        self.vae = vae
        self.dct = dct_1d(32, images.device)
        lat = torch.cat([vae.encode((2*x-1).half()).latent_dist.mode().float()
                         for x in images.split(16)]) * 0.18215
        assert lat.shape[1:] == (4, 32, 32)
        self.coeff = (self.dct @ lat @ self.dct.T).flatten(2)
        f = torch.arange(32, device=images.device).square()
        self.order = (f[:, None] + f).flatten().argsort(stable=True)

    def reconstruct(self, slot):
        n = len(self.coeff)
        ids = self.order[:min(1024, slot.budget//2)]
        tx = self.coeff.index_select(2, ids).flatten(1)
        rx = slot.analog(tx, branches=max(1, slot.budget//2048))
        full = torch.zeros_like(self.coeff)
        full.index_copy_(2, ids, rx.view(n, 4, -1))
        lat = self.dct.T @ full.view(n, 4, 32, 32) @ self.dct
        rec = torch.cat([self.vae.decode((x / 0.18215).half()).sample.float()
                         for x in lat.split(16)])
        return ((rec + 1) / 2).clamp(0, 1)


class BPGLink:
    """Byte-aligned transport blocks with independent CRC and rate matching."""
    def __init__(self, library, budget, rate):
        re = min(2048, budget)
        self.count = budget // re
        self.block = SoftNR3GPPLDPCBlock(8 * round(2*re*rate / 8), re, library, 25)
        self.capacity = self.count * self.block.A // 8
        self.info = dict(target_rate=rate, actual_rate=self.block.rate, blocks=self.count,
                         re_per_block=re, payload_bits_per_block=self.block.A,
                         capacity_bytes=self.capacity)

    def transmit(self, payloads, slot):
        entries = payloads[self.capacity]
        block, n = self.block, len(entries)
        bits = np.zeros((n, 8*self.capacity), dtype=np.uint8)
        needed = np.full(n, self.count+1, dtype=int)
        for i, entry in enumerate(entries):
            if entry["fits"]:
                size = len(entry["bits"])
                bits[i, :size] = entry["bits"]
                needed[i] = math.ceil(size / block.A)
        tx = bits.reshape(-1, block.A)
        coded = block.encode_batch(tx).reshape(n, -1)
        llrs = slot.qpsk_llrs(coded).reshape(-1, block.E)
        _, hard, crc = block.decode_soft_batch(llrs)
        # Cached BPG reconstructions apply only to correctly delivered bytes.
        valid = (crc & (hard == tx).all(axis=1)).reshape(n, self.count)
        fits = needed <= self.count
        ok = fits & (valid | (np.arange(self.count) >= needed[:, None])).all(axis=1)
        rec = np.stack([e["rec_01"] if hit else e["fallback_01"]
                        for e, hit in zip(entries, ok)])
        stats = dict(self.info, no_fit=float((~fits).mean()), outage=float((~ok).mean()),
                     channel_failure=float((fits & ~ok).mean()))
        return torch.from_numpy(rec).to(slot.h.device), stats


def build_bpg_payloads_fast_parallel(imgs_01: torch.Tensor, max_bytes_list: list[int]) -> dict[int, list[dict[str, Any]]]:
    """Choose the lowest measured QP fitting each capacity including a two-byte header."""
    B_sz, _, H, W = imgs_01.shape
    imgs_np = (imgs_01.cpu().numpy().transpose(0, 2, 3, 1) * 255.0).round().clip(0, 255).astype(np.uint8)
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
                subprocess.run([BPGENC_BIN, "-q", str(qp), "-o", str(out_bpg), str(in_png)], check=True, capture_output=True)
                raw_b = out_bpg.read_bytes()
                if len(raw_b) > max_cap - 2:
                    # Stop at the first oversize file as in the validation sweep.
                    break
                dec_png = td_p / f"d{qp}.png"
                subprocess.run([BPGDEC_BIN, "-o", str(dec_png), str(out_bpg)], check=True, capture_output=True)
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
                    bit_arr = np.unpackbits(np.frombuffer(int(n_b).to_bytes(2, "big") + b_pay, dtype=np.uint8))
                    res_i[mb] = {"fits": True, "n_bytes": n_b, "qp": qp_best, "bits": bit_arr, "rec_01": rec_arr, "fallback_01": means_np[i]}
                else:
                    res_i[mb] = {"fits": False, "n_bytes": 0, "qp": 99, "bits": np.zeros((16,), dtype=np.uint8), "rec_01": means_np[i], "fallback_01": means_np[i]}
            return res_i

    with ThreadPoolExecutor(max_workers=12) as ex:
        per_img = list(ex.map(_encode_one, range(B_sz)))
    return {mb: [per_img[i][mb] for i in range(B_sz)] for mb in max_bytes_list}


def encode_bpg(images, links):
    caps = sorted({link.capacity for link in links})
    payloads = build_bpg_payloads_fast_parallel(images, caps)
    if not any(entry["fits"] for entry in payloads[max(caps)]):
        raise RuntimeError("No payload fits even at maximum capacity. Check BPG tools.")
    return payloads


def condition(b, snr):
    return f"B_{b}_{snr:g}dB"


def select_links(val16):
    library = load_ldpc_c_lib()
    candidates = {(b, r): BPGLink(library, b, r) for b in CONFIG for r in RATES}
    payloads = encode_bpg(val16, candidates.values())
    chosen, report = {}, {}
    for b, snr in R1:
        slot = Slot(val16, b, snr, 555)
        scores = []
        for rate in RATES:
            rec, stats = candidates[b, rate].transmit(payloads, slot)
            mse = (val16-rec).square().mean((1, 2, 3)).clamp_min(1e-10)
            scores.append(dict(stats, psnr=float((-10*mse.log10()).mean())))
        best = max(scores, key=lambda s: s["psnr"])["target_rate"]
        chosen[b, snr] = candidates[b, best]
        report[condition(b, snr)] = dict(selected_rate=best, candidates=scores)
        print(f"[Val16] {condition(b, snr)} R={best}", flush=True)
    return chosen, report
