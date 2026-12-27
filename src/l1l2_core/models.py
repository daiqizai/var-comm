import torch
import torch.nn.functional as F
from torch import nn

from .datasets import WEIGHTS


def normalize(z, length=None, power=1.0):
    """Flattened complex codes, grouped in raster order."""
    w = z.reshape(len(z), -1, length or z[0].numel())
    energy = (w.real.square() + w.imag.square()).mean(-1, keepdim=True)
    return (w * (power / energy.clamp_min(1e-12)).sqrt()).reshape_as(z)


def pack(x):
    y = x.permute(0, 2, 3, 1).float().contiguous()
    return torch.view_as_complex(y.reshape(len(y), -1, 2))


def unpack(z, h, w):
    return torch.view_as_real(z.contiguous()).reshape(len(z), h, w, -1).permute(0, 3, 1, 2)


class FrozenVAE(nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = (
            AutoencoderKL.from_pretrained(
                str(WEIGHTS / "sd15_fp16" / "vae"), local_files_only=True, torch_dtype=torch.float16
            )
            .eval()
            .requires_grad_(False)
            .to("cuda", memory_format=torch.channels_last)
        )
        self.scale = self.vae.config.scaling_factor

    def grid(self, size):
        return size // 8, size // 8, 2

    def encode(self, x):
        x = (x * 2 - 1).half().contiguous(memory_format=torch.channels_last)
        return pack(self.vae.encode(x).latent_dist.mean) * self.scale

    def decode(self, z, rel, size):
        h, w, _ = self.grid(size)
        x = unpack(z / self.scale, h, w)
        return (self.vae.decode(x.half()).sample.float() * 0.5 + 0.5).clamp(0, 1)


class Next(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c)
        self.ff = nn.Sequential(
            nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c)
        )

    def forward(self, x):
        return x + self.ff(self.dw(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtJSCC(nn.Module):
    """CBR = complex_width/96 before right padding. Decoder sees local reliability."""

    def __init__(self, complex_width=8, shell=None):
        super().__init__()
        self.width = complex_width
        self.shell = shell
        self.enc = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(48, 64, 3, padding=1),
            Next(64),
            Next(64),
            nn.Conv2d(64, 96, (2, 3), stride=(2, 3)),
            Next(96),
            nn.Conv2d(96, 2 * complex_width, 1),
        )
        self.embed = nn.Conv2d(2 * complex_width, 96, 3, padding=1)
        self.film = nn.Sequential(nn.Conv2d(complex_width, 32, 1), nn.SiLU(), nn.Conv2d(32, 192, 1))
        self.dec = nn.Sequential(
            Next(96),
            nn.ConvTranspose2d(96, 64, (2, 3), stride=(2, 3)),
            Next(64),
            Next(64),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.PixelShuffle(4),
            nn.Sigmoid(),
        )

    def grid(self, size):
        return size // 8, (size + 11) // 12, self.width

    def encode(self, x):
        x = F.pad(x, (0, (-x.shape[-1]) % 12, 0, 0), mode="reflect")
        return pack(self.enc(x.contiguous(memory_format=torch.channels_last)))

    def transmit(self, x):
        return normalize(self.encode(x), self.shell)

    def decode(self, z, rel, size):
        h, w, c = self.grid(size)
        r = rel.reshape(len(z), h, w, c).permute(0, 3, 1, 2)
        gain, bias = self.film(r).chunk(2, 1)
        y = self.embed(unpack(z, h, w)) * (1 + gain) + bias
        return self.dec(y).float()[..., :size, :size]
