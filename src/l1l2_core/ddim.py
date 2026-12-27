"""Deterministic SD1.5 DDIM with a shared time per image and optional measurement projection."""

import torch

from .datasets import WEIGHTS


class Restore:
    def __init__(self):
        from diffusers import DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        root = WEIGHTS / "sd15_fp16"
        tok = CLIPTokenizer.from_pretrained(str(root / "tokenizer"), local_files_only=True)
        text = CLIPTextModel.from_pretrained(
            str(root / "text_encoder"), local_files_only=True
        ).eval()
        ids = tok([""], padding="max_length", max_length=77, return_tensors="pt").input_ids
        self.empty = text(ids)[0].detach().half().cuda()
        scheduler = DDIMScheduler.from_pretrained(str(root / "scheduler"), local_files_only=True)
        self.alphas = scheduler.alphas_cumprod.cuda()
        self.net = (
            UNet2DConditionModel.from_pretrained(
                str(root / "unet"), torch_dtype=torch.float16, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
            .to("cuda", memory_format=torch.channels_last)
        )

    @torch.no_grad()
    def __call__(
        self,
        observation,
        variance,
        forward=lambda x: x,
        inverse=lambda x: x,
        mode="channel",
        consistent=False,
    ):
        # Physical observation is z + sqrt(v) eps in the orthonormal domain.
        # Normalize each reliability exactly, then approximate its score at a common time.
        alpha = 1 / (1 + variance)
        mean_alpha = alpha.flatten(1).mean(1)
        t0 = (self.alphas[None] - mean_alpha[:, None]).abs().argmin(1).clamp_min(4)
        state = inverse(observation * alpha.sqrt())
        for i in range(4):
            t = (t0 * (4 - i) / 4).round().long()
            at = self.alphas[t, None, None, None]
            eps = self.net(
                state.half(), t, encoder_hidden_states=self.empty.expand(len(t), -1, -1)
            ).sample.float()
            pred = (state - (1 - at).sqrt() * eps) / at.sqrt()
            if mode != "scalar":
                code = forward(pred)
                tau2 = (1 - at) / at
                if mode in ("source", "permuted"):
                    # Local coefficient variance proxy. Normalize within each band
                    # so location shuffling holds the entire marginal precision fixed.
                    energy = torch.nn.functional.avg_pool2d(
                        code.square(), 3, 1, 1, count_include_pad=False
                    )
                    local = ((energy + 0.03) / (energy.mean((-1, -2), keepdim=True) + 0.03)).clamp(
                        0.2, 5
                    )
                    if mode == "permuted":
                        g = torch.Generator(device=code.device).manual_seed(721 + i)
                        idx = torch.randperm(
                            local.shape[-1] * local.shape[-2], device=code.device, generator=g
                        )
                        local = local.flatten(2)[:, :, idx].view_as(local)
                    tau2 = tau2 * local
                weight = tau2 / (tau2 + variance)
                pred = inverse(code + weight * (observation - code))
                if consistent:
                    # Recompute the deterministic DDIM direction after moving x0.
                    eps = (state - at.sqrt() * pred) / (1 - at).sqrt()
            if i < 3:
                an = self.alphas[(t0 * (3 - i) / 4).round().long(), None, None, None]
                state = an.sqrt() * pred + (1 - an).sqrt() * eps
        return pred
