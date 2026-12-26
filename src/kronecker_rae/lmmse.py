"""Paired 16-RE Rayleigh slots, CSI-aware combining, and decoder-free inference."""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class Slot:
    """Replay KroneckerSpatialSpectralChannel.transmit_lmmse's full CUDA draws.

    Work in phase-compensated I/Q coordinates. The Kronecker implementation
    multiplies both signal and noise by sqrt(2) relative to physical I/Q.
    """
    def __init__(self, images, budget, snr, seed):
        n, dev = len(images), images.device
        self.budget, self.snr, self.seed = budget, snr, seed
        n_sub = (budget + 15) // 16
        gen = None if seed is None else torch.Generator(device=dev).manual_seed(seed)

        def draw(*shape):
            return torch.randn(shape, device=dev, generator=gen)

        hr, hi = draw(n, n_sub), draw(n, n_sub)
        h = (0.5 * (hr.square() + hi.square())).sqrt().clamp_min(1e-3)
        self.h = h.repeat_interleave(32, dim=1)[:, :2*budget]
        self.n0 = 10. ** (-snr / 10.)
        self.noise = draw(n, 2*budget) * math.sqrt(self.n0 / 2)

    def analog(self, coeff, branches=1):
        n, width = coeff.shape
        assert (n, width * branches) == self.h.shape
        scale = (2 * coeff.square().mean(1, keepdim=True)).clamp_min(1e-12).sqrt()
        x = coeff / scale
        h = self.h.view(n, branches, width)
        y = h * x[:, None, :] + self.noise.view_as(h)
        return scale * (h*y).sum(1) / (h.square().sum(1) + self.n0)

    def qpsk_llrs(self, coded):
        assert coded.shape == self.h.shape
        bits = torch.as_tensor(coded, dtype=torch.float32, device=self.h.device)
        amp = self.h / math.sqrt(2.)
        y = amp * (1 - 2*bits) + self.noise
        return (4*amp*y / self.n0).clamp(-45, 45).cpu().numpy()


def complex_lmmse(y, h, p, sigma_e2, n0):
    """Unit-variance complex prior, isotropic independent per-antenna errors.

    For q = h^H h, Var(h^H e | h) = sigma_e2 q. The matched filter
    noise variance is (p sigma_e2 + N0) q. Cancelling q leaves no Nr
    multiplier. Gamma is the fractional linear-MMSE reduction.
    """
    p = torch.as_tensor(p, device=y.device, dtype=y.real.dtype)
    q = h.abs().square().sum(-1)
    denom = p * (q + sigma_e2) + n0
    u_hat = p.sqrt() * (h.conj() * y).sum(-1) / denom
    return u_hat, p * q / denom


def make_meta_5d(B_sz: int, snr_db: float | torch.Tensor, g_sp: int, r_m: float, Gamma_3d: torch.Tensor, dev: torch.device) -> torch.Tensor:
    b_sym = max(64.0, 0.5 * g_sp * g_sp * r_m)
    snr = torch.as_tensor(snr_db, device=dev, dtype=torch.float32)
    s_col = snr.reshape(-1, 1).expand(B_sz, 1) / 12
    lb_col = torch.full((B_sz, 1), math.log2(b_sym) / 14.0, device=dev)
    g_col = torch.full((B_sz, 1), g_sp / 16.0, device=dev)
    r_col = torch.full((B_sz, 1), r_m / 768.0, device=dev)
    gm_col = Gamma_3d.mean(dim=(1, 2, 3)).view(B_sz, 1)
    return torch.cat([s_col, lb_col, g_col, r_col, gm_col], dim=-1)


def unpack(a, estimate, gamma, snr):
    """Scatter into full tensors. Token conditioning uses the active mean, metadata the full mean."""
    n = len(estimate)
    sm = estimate.new_zeros((n, *a.kron.prior_var_3d.shape))
    gm = torch.zeros_like(sm)
    sm.flatten(1)[:, a.idx] = estimate
    gm.flatten(1)[:, a.idx] = gamma.clamp(0, 1)
    active = gamma.mean(1)
    rel = torch.stack((active, torch.full_like(active, a.g**2 / 256)), -1)
    r_eff = 2*a.b / a.g**2
    meta = make_meta_5d(n, snr, a.g, r_eff, gm, sm.device)
    return a.kron.from_kronecker(sm), sm, gm, rel[:, None].expand(-1, 256, -1), meta


def rayleigh(a, coeff, slot, snr):
    """Transmit an active support and return receiver inputs and empirical symbol power."""
    # Slot supplies physical I/Q noise. Training uses a 0 dB draw scaled per image.
    n0 = 10. ** (-snr.reshape(-1, 1) / 10) if torch.is_tensor(snr) else slot.n0
    noise = slot.noise * (2*n0 / slot.n0)**0.5
    unit = coeff.flatten(1)[:, a.idx] / a.std
    amp = slot.h * a.p.sqrt()
    denom = amp.square() + n0
    estimate = amp / denom * (amp * unit + noise) * a.std
    power = (a.p * unit.square()).mean(1)
    return unpack(a, estimate, amp.square() / denom, snr), power


def train_zero_decode_1000class_head(
    z_train_pooled: torch.Tensor,   # [N_tr, 768] float32 on GPU
    teacher_logits: torch.Tensor,   # [N_tr, 1000] float32 ConvNeXt-Tiny logits on Train6K
) -> nn.Linear:
    """Distill a 1,000-class Zero-Decode Linear Classifier onto clean Train6K pooled RAE tokens."""
    dev = z_train_pooled.device
    head = nn.Linear(768, 1000).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    T_kd = 2.0
    with torch.no_grad():
        p_teach = F.softmax(teacher_logits / T_kd, dim=-1)
        hard_y = teacher_logits.argmax(dim=-1)

    N_tr = z_train_pooled.shape[0]
    bs = 256
    for ep in range(18):
        perm = torch.randperm(N_tr, device=dev)
        for i in range(0, N_tr, bs):
            idx = perm[i : i + bs]
            xb = F.normalize(z_train_pooled[idx], dim=-1)
            lg = head(xb)
            loss_kd = F.kl_div(F.log_softmax(lg / T_kd, dim=-1), p_teach[idx], reduction="batchmean") * (T_kd ** 2)
            loss_ce = F.cross_entropy(lg, hard_y[idx])
            loss = 0.7 * loss_kd + 0.3 * loss_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval().requires_grad_(False)
    return head


def foreground_mask(tokens: torch.Tensor) -> torch.Tensor:
    """Return a 16 by 16 mask of patches in the top 35% of border contrast."""
    grid = torch.arange(16, device=tokens.device)
    edge = (grid == 0) | (grid == 15)
    border = (edge[:, None] | edge[None, :]).flatten()
    patches = F.normalize(tokens, dim=-1)
    bg = F.normalize((patches * border[None, :, None]).sum(1), dim=-1)
    distance = 1 - (patches * bg[:, None]).sum(-1)
    cutoff = torch.quantile(distance, 0.65, dim=1, keepdim=True)
    return (distance >= cutoff).reshape(-1, 16, 16)


@torch.no_grad()
def zero_decode_machine_metrics(z_clean_raw, z_rx_raw):
    """Cosine retrieval and mask agreement with the clean token gallery."""
    N = z_clean_raw.shape[0]
    dev = z_clean_raw.device
    g_ref = F.normalize(z_clean_raw.mean(dim=1), dim=-1)  # [N, 768]
    g_rx = F.normalize(z_rx_raw.mean(dim=1), dim=-1)      # [N, 768]

    sim_mat = g_rx @ g_ref.T  # [N, N]
    top1_hit = (sim_mat.argmax(dim=-1) == torch.arange(N, device=dev)).float().cpu().numpy()
    feat_cos = (g_rx * g_ref).sum(dim=-1).cpu().numpy()

    m_ref = foreground_mask(z_clean_raw).flatten(1)
    m_rx = foreground_mask(z_rx_raw).flatten(1)
    seg_iou = ((m_ref & m_rx).sum(dim=1).float() / (m_ref | m_rx).sum(dim=1).clamp_min(1).float()).cpu().numpy()
    return {
        "zd_top1_acc": top1_hit,
        "zd_feat_cos": feat_cos,
        "zd_seg_iou": seg_iou,
    }
