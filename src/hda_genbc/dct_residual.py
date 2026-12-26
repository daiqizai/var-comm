"""2D-DCT Continuous Latent Residual Compaction and Coarse Token Bit Serialization."""

from __future__ import annotations

import math
import numpy as np
import torch


def build_dct_matrix(size: int = 16, device: torch.device | str = "cpu") -> torch.Tensor:
    """Construct orthonormal Type-II DCT matrix `F` (`F @ F.T == I`)."""
    dev = torch.device(device)
    k = torch.arange(size, device=dev, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(size, device=dev, dtype=torch.float64).unsqueeze(0)
    mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * size))
    sc = torch.full((size, 1), math.sqrt(2.0 / size), device=dev, dtype=torch.float64)
    sc[0, 0] = math.sqrt(1.0 / size)
    return (sc * mat).float()


def build_radial_frequency_order(size: int = 16, device: torch.device | str = "cpu") -> torch.Tensor:
    """Order 2D DCT frequencies `(u, v)` radially from DC `(0, 0)` to highest spatial frequency."""
    dev = torch.device(device)
    uu, vv = torch.meshgrid(torch.arange(size, device=dev), torch.arange(size, device=dev), indexing="ij")
    return torch.argsort((uu.square() + vv.square()).reshape(-1))


def dct2d_pack(
    lat_bchw: torch.Tensor,
    dct_mat: torch.Tensor,
    freq_order: torch.Tensor,
    n_real_dims: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal 2D-DCT per channel, interleave across channels by radial frequency, keep `n_real_dims`,
    and normalize to unit complex symbol power (`E[x_real^2] == 0.5`).
    """
    b_sz, c_ch, h, w = lat_bchw.shape
    tmp = torch.einsum("ih,bchw->bciw", dct_mat, lat_bchw)
    d2 = torch.einsum("jw,bciw->bcij", dct_mat, tmp).reshape(b_sz, c_ch, h * w)[:, :, freq_order]
    d_inter = d2.permute(0, 2, 1).reshape(b_sz, -1)[:, :n_real_dims]
    rms = torch.sqrt(d_inter.square().mean(dim=1, keepdim=True).clamp_min(1e-8))
    x_real = (d_inter / rms) / math.sqrt(2.0)
    return x_real, rms


def dct2d_unpack(
    x_hat_real: torch.Tensor,
    rms: torch.Tensor,
    dct_mat: torch.Tensor,
    freq_order: torch.Tensor,
    n_real_dims: int,
    n_channels: int = 32,
    spatial_size: int = 16,
) -> torch.Tensor:
    """Invert `dct2d_pack` zero-filling discarded high-frequency modes."""
    b_sz = x_hat_real.shape[0]
    dev = x_hat_real.device
    n_pix = spatial_size * spatial_size
    d_rec = torch.zeros((b_sz, n_channels * n_pix), device=dev, dtype=x_hat_real.dtype)
    d_rec[:, :n_real_dims] = x_hat_real * math.sqrt(2.0) * rms
    d2_ord = d_rec.reshape(b_sz, n_pix, n_channels).permute(0, 2, 1)
    d2 = torch.zeros_like(d2_ord)
    d2[:, :, freq_order] = d2_ord
    d2_4d = d2.reshape(b_sz, n_channels, spatial_size, spatial_size)
    tmp = torch.einsum("ih,bciw->bchw", dct_mat, d2_4d)
    return torch.einsum("jw,bchj->bchw", dct_mat, tmp)


def pack_55tokens_to_660bits(ms_0to4: list[torch.Tensor]) -> np.ndarray:
    """Serialize 55 coarse 12-bit VQ tokens (`1^2 + 2^2 + 3^2 + 4^2 + 5^2 = 55`) into `[N, 660]` bits."""
    tok55 = torch.cat(ms_0to4, dim=1).cpu().numpy()
    n_batch = tok55.shape[0]
    bits = np.zeros((n_batch, 55 * 12), dtype=np.uint8)
    for b in range(12):
        bits[:, b::12] = ((tok55 >> b) & 1).astype(np.uint8)
    return bits


def unpack_660bits_to_ms0to4(bits: np.ndarray, device: torch.device | str = "cpu") -> list[torch.Tensor]:
    """Deserialize `[N, 660]` bits into 5 multiscale token tensors of lengths `[1, 4, 9, 16, 25]`."""
    n_batch = bits.shape[0]
    tok55 = np.zeros((n_batch, 55), dtype=np.int64)
    for b in range(12):
        tok55 |= bits[:, b::12].astype(np.int64) << b
    t = torch.from_numpy(tok55).long().to(device)
    out, pos = [], 0
    for sz in (1, 4, 9, 16, 25):
        out.append(t[:, pos : pos + sz])
        pos += sz
    return out
