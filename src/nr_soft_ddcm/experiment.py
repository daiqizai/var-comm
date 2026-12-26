"""Shared setup for the 28-step studies and their disjoint calibration split."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import load_cal16, load_kodak24_512
from .ddcm_trajectory import (
    Trajectory,
    encode_ddcm_bitstream,
    encode_sd_latents,
    load_frozen_sd15,
    pack_stages,
)
from .env import CONV_WEIGHTS
from .ldpc_3gpp import LDPCBlock, fit_syndrome_calibration_models, load_ldpc_c_lib
from .link import UEP, UNIFORM, encode_slot
from .metrics import FrozenEvaluator, Rich8Evaluator
from .phy_ofdm_3gpp import rayleigh_qpsk


def atomic_json_dump(path: Path | str, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


class Study:
    """Share frozen models and cached rate matchers across experimental arms."""

    def __init__(self, *, rich=False, classification=False):
        self.dev = torch.device("cuda:0")
        self.dl_lib = load_ldpc_c_lib()
        self.traj = Trajectory(load_frozen_sd15(self.dev), (28, 24, 16))
        self.ev = FrozenEvaluator(self.dev)
        self.rich_ev = Rich8Evaluator(self.ev, self.dev) if rich else None
        if classification:
            from torchvision.models import convnext_tiny

            self.convnext = convnext_tiny(weights=None)
            self.convnext.load_state_dict(
                torch.load(CONV_WEIGHTS, map_location="cpu", weights_only=True)
            )
            self.convnext.to(self.dev).eval().requires_grad_(False)

    @lru_cache(maxsize=32)
    def get_blk(self, payload, n_re):
        return LDPCBlock(payload, n_re, self.dl_lib)

    def blocks(self, allocation):
        return [self.get_blk(1408, n) for n in allocation]

    def fit_models(self, snrs):
        _, images = load_cal16(self.dev)
        bits, _ = self.traj.encode(images)
        samples = []
        for allocation in (UNIFORM, UEP):
            blocks = self.blocks(allocation)
            coded = encode_slot(bits, blocks)
            for snr in snrs:
                channel = rayleigh_qpsk(coded, snr, seed=707)
                offsets = np.cumsum([0] + [block.E for block in blocks])
                for s, block in enumerate(blocks):
                    result = block.decode_with_syndrome_batch(
                        channel[:, offsets[s] : offsets[s + 1]]
                    )
                    fail = ~result["crc_ok"]
                    if fail.any():
                        samples.append(
                            (
                                snr,
                                result["raw_app"][fail],
                                bits[fail, s],
                                result["eta_synd"][fail],
                                result["mean_abs_l"][fail],
                            )
                        )
        # Preserve the SNR-major calibration order.
        samples.sort(key=lambda item: item[0])
        return fit_syndrome_calibration_models(
            *(np.concatenate(group) for group in list(zip(*samples))[1:])
        )


class Kodak:
    """Kodak reference features and clean packets shared by all channel trials."""

    def __init__(self, study: Study):
        traj = study.traj
        self.images = load_kodak24_512(study.dev)
        small = F.interpolate(self.images, 256, mode="bicubic", align_corners=False).clamp(0, 1)
        self.dino = study.ev.dino_tokens(small)
        if study.rich_ev:
            self.clip = study.rich_ev.encode_clip_img(self.images)
        self.latent = encode_sd_latents(traj.vae, self.images)
        tx = encode_ddcm_bitstream(
            self.latent, traj.unet, traj.emb, traj.alpha, traj.ts, 24, [16] * 24
        )
        self.bits = pack_stages(tx["packets"])
        self.clean = tx["x0_clean_codebook"]
