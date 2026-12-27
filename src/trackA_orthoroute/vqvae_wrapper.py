"""Frozen VAR tokenizer with continuous and residual multi-scale reconstruction."""

import torch

from l1l2_core.datasets import BASE

CHECKPOINT = (
    BASE / "liberai-checkpoint/liulu/var_comm/code_assets_20261028/var_comm_runtime_20261010"
    / "assets/model_seed_v1/external/home/liulu/projects/VAR-MAP-GATE0/checkpoints"
    / "vae_ch160v4096z32.pth"
)


class VQVAEWrapper:
    def __init__(self):
        from models.vqvae import VQVAE

        vq = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True,
                   share_quant_resi=4, v_patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16))
        vq.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        self.vq = vq.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)

    @torch.no_grad()
    def encode(self, x_01):
        return self.vq.quant_conv(self.vq.encoder(x_01 * 2.0 - 1.0)).float()

    @torch.no_grad()
    def decode_continuous(self, f):
        return (self.vq.fhat_to_img(f).float() * 0.5 + 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def decode_msvq(self, f):
        f_q = self.vq.quantize.f_to_idxBl_or_fhat(f, to_fhat=True)[-1]
        return self.decode_continuous(f_q)
