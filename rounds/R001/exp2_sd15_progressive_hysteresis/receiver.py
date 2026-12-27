"""Frozen EXP-2 policies. No dependency on the simulator or evaluator."""
import torch
from diffusers import DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

ARMS = (
    "Fidelity-Wiener", "Wait-Then-Diff", "Naive-Inherit-Shallow",
    "Naive-Inherit-Deep", "Killer-Direct-Overwrite", "Killer-Fixed-Reset",
    "Placebo-LowSNR-Reset", "Adaptive-True-CSI-Reset", "Adaptive-Shuffled-CSI-Reset",
)
PRE_COST = (0, 0, 2, 10, 10, 10, 10, 10, 10)
PRE_GRID = (750, 700, 650, 591, 532, 474, 415, 356, 298, 239, 180)


def expand_blocks(values):
    return values.reshape(-1, 1, 2, 2).repeat_interleave(32, 2).repeat_interleave(32, 3)


def fuse(y0, y1, db):
    precision = expand_blocks(10 ** (db / 10))
    weight = precision / (1 + precision)
    return torch.lerp(y0, y1, weight), weight, precision


class Receiver:
    def __init__(self, root):
        opts = dict(local_files_only=True, torch_dtype=torch.float16)
        self.unet = UNet2DConditionModel.from_pretrained(root / "unet", **opts)
        self.unet.requires_grad_(False).eval().to("cuda", memory_format=torch.channels_last)
        self.tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        self.text = CLIPTextModel.from_pretrained(root / "text_encoder", **opts)
        self.text.requires_grad_(False).eval().to("cuda")
        scheduler = DDIMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
        assert scheduler.config.prediction_type == "epsilon" and not scheduler.config.clip_sample
        # Custom nonuniform DDIM transitions, eta=0. Use the checkpoint's alpha curve.
        alpha = scheduler.alphas_cumprod.float()
        self.a = alpha.sqrt().tolist()
        self.s = (1 - alpha).sqrt().tolist()
        self.calls = 0

    def context(self, prompts):
        tokens = self.tokenizer([""] * len(prompts) + prompts, padding="max_length",
                                max_length=77, truncation=True, return_tensors="pt")
        return self.text(tokens.input_ids.cuda())[0]

    def step(self, x, t, u, context, observation=None, precision=None):
        # One batched classifier-free guidance evaluation per step.
        inp = torch.cat([x, x]).to(dtype=torch.float16, memory_format=torch.channels_last)
        null, cond = self.unet(inp, t, encoder_hidden_states=context,
                               return_dict=False)[0].float().chunk(2)
        self.calls += 1
        eps = null + 7.5 * (cond - null)
        clean = (x - self.s[t] * eps) / self.a[t]
        if observation is not None:
            # Gaussian likelihood update of x0 with uncertainty 1-alpha_bar.
            ratio = precision * self.s[t] ** 2
            clean = torch.lerp(clean, observation, ratio / (1 + ratio))
            eps = (x - self.a[t] * clean) / self.s[t]
        return self.a[u] * clean + self.s[u] * eps

    def before(self, y0, prompts, noise):
        """One shared prefix. The shallow checkpoint is saved before the deeper steps."""
        context = self.context(prompts)
        x = self.a[750] * y0 + self.s[750] * noise
        start = self.calls
        for t, u in zip(PRE_GRID, PRE_GRID[1:]):
            x = self.step(x, t, u, context)
            if u == 650:
                assert self.calls - start == 2
                shallow = x
        assert self.calls - start == 10
        return shallow, x

    def after(self, arm, y0, y1, db, context, noise, shallow, deep):
        # The shuffled control receives only its permuted dB vector, even for guidance.
        estimate, w, precision = fuse(y0, y1, db)
        if arm == 1:
            return estimate
        t0 = 600
        if arm == 2:
            t0 = 650
            x = self.a[t0] * estimate + self.s[t0] * noise
        elif arm == 3:
            t0, x = 650, shallow
        elif arm == 4:
            t0, x = 180, deep
        elif arm == 5:
            t0, x = 180, torch.lerp(deep, estimate, w)
        elif arm == 6:
            x = self.a[t0] * (deep + estimate) * 0.5 + self.s[t0] * noise
        elif arm in (7, 8, 9):
            selected = expand_blocks(db < 0 if arm == 7 else db > 0)
            anchor = torch.lerp(deep, y1, w)
            x = torch.where(selected, self.a[t0] * anchor + self.s[t0] * noise, deep)
        else:
            raise ValueError(arm)
        for t in range(t0, 0, -(t0 // 10)):
            x = self.step(x, t, t - t0 // 10, context,
                          None if arm == 5 else y1, precision)
        return x
