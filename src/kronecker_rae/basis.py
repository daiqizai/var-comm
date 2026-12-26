"""Separable analysis, hierarchical mode selection and calibration."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from zca_rae.whitening import _eig_sym

RECT = {1024: (4, 128), 2048: (8, 64), 4096: (16, 32), 8192: (16, 64)}
STAIR = {1024: (4, 102, 518), 2048: (8, 56, 568),
         4096: (16, 30, 542), 8192: (16, 62, 574)}


def dct_1d(n: int, device="cpu", dtype=torch.float32) -> Tensor:
    """Type-II analysis matrix with orthonormal rows, including the DC row."""
    x = torch.arange(n, device=device, dtype=torch.float64)
    matrix = math.sqrt(2 / n) * torch.cos(math.pi * x[:, None] * (2*x + 1) / (2*n))
    matrix[0].fill_(1 / math.sqrt(n))
    return matrix.to(dtype)


def dct_2d(n: int = 16, device="cpu", dtype=torch.float32) -> Tensor:
    """Spatial analysis matrix for a flattened row-major grid."""
    f = dct_1d(n, device, dtype)
    return torch.kron(f, f)


def covariance_eigenbasis(covariance: Tensor) -> tuple[Tensor, Tensor]:
    """Descending variances and column eigenvectors, using CovAlign's relative floor."""
    values, vectors = _eig_sym((covariance + covariance.T) * 0.5)
    return values.flip(0).to(covariance), vectors.flip(1).to(covariance)


def analysis(y: Tensor, f: Tensor, u: Tensor) -> Tensor:
    """Apply T to [batch, sites, features] without materializing the full matrix."""
    grid = y.reshape(len(y), len(f), len(f), len(u))
    rows = torch.einsum("ih,bhwc->biwc", f, grid)
    return torch.einsum("jw,biwc->bijc", f, rows) @ u


def synthesis(coeff: Tensor, f: Tensor, u: Tensor) -> Tensor:
    """Apply the adjoint T inverse, returning row-major tokens."""
    rows = torch.einsum("ih,biwc->bhwc", f, coeff @ u.T)
    return torch.einsum("jw,bhjc->bhwc", f, rows).flatten(1, 2)


def staircase_support(g: int, r_sp: int, r_dc: int, order: Tensor, side=16) -> Tensor:
    """A_stair as flat indices, DC first then spatial detail in raster order."""
    if not (1 <= g <= side and 0 <= r_sp <= r_dc <= len(order)):
        raise ValueError("Invalid spatial extent or spectral ranks")
    grid = torch.arange(side**2, device=order.device).view(side, side)[:g, :g].flatten()
    detail = grid[1:, None] * len(order) + order[:r_sp]
    return torch.cat((order[:r_dc], detail.flatten()))


def rectangular_support(g: int, r: int, order: Tensor, side=16) -> Tensor:
    """A(g,r) retains the same rank at every selected spatial frequency."""
    return staircase_support(g, r, r, order, side)


def utility_weights(variance: Tensor, utility: Tensor) -> Tensor:
    """Unnormalized weights for a tier. The final axis indexes feature directions."""
    return variance.mean(-1, keepdim=True).pow(0.20) * utility.clamp_min(1e-8).pow(0.42)


@dataclass(frozen=True)
class Support:
    idx: Tensor
    std: Tensor
    p: Tensor
    g: int
    b: int
    kron: KroneckerSpatialSpectralChannel


@dataclass
class KroneckerSpatialSpectralChannel:
    """Calibrated basis and priors shared by both receivers."""
    F16: Tensor
    U_eig: Tensor
    prior_var_3d: Tensor
    utility_order: Tensor
    utility_scores: Tensor

    def __post_init__(self):
        self.prior_var_3d = self.prior_var_3d.clamp_min(1e-6)
        self.pca_order = torch.arange(len(self.U_eig), device=self.F16.device)

    def to_kronecker(self, y):
        return analysis(y, self.F16, self.U_eig)

    def from_kronecker(self, coeff):
        return synthesis(coeff, self.F16, self.U_eig)

    def allocate(self, g, r_sp, r_dc=None, *, pca=False, uniform=False):
        """Normalize power jointly across both tiers, preserving their relative weights."""
        r_dc = r_sp if r_dc is None else r_dc
        order = self.pca_order if pca else self.utility_order
        idx = staircase_support(g, r_sp, r_dc, order, len(self.F16))
        if not len(idx) or len(idx) % 2:
            raise ValueError("The active real coordinates must form complete I/Q pairs")
        var = self.prior_var_3d.flatten()[idx]
        power = torch.ones_like(var)
        if not uniform:
            power[:r_dc] = utility_weights(var[:r_dc], self.utility_scores[order[:r_dc]])
            if g > 1 and r_sp:
                power[r_dc:] = utility_weights(
                    var[r_dc:].view(-1, r_sp), self.utility_scores[order[:r_sp]]
                ).flatten()
        return Support(idx, var.sqrt(), power / power.mean(), g, len(idx)//2, self)

    def transmit_lmmse(self, y_clean, g_spatial, r_modes, snr_db, *,
                       mode_ordering="utility", power_alloc="utility", seed=None):
        """Return token and coefficient estimates, fractional reliability and token metadata."""
        from .lmmse import Slot, rayleigh

        if mode_ordering not in {"utility", "pca"} or power_alloc not in {"utility", "uniform"}:
            raise ValueError("Unknown mode ordering or power allocation")
        a = self.allocate(g_spatial, r_modes, pca=mode_ordering == "pca",
                          uniform=power_alloc == "uniform")
        slot = Slot(y_clean, a.b, 0 if torch.is_tensor(snr_db) else snr_db, seed)
        rx, _ = rayleigh(a, self.to_kronecker(y_clean), slot, snr_db)
        return rx[:4]

    def project_consistent(self, y_pred, estimate, gamma):
        return self.from_kronecker(gamma * estimate + (1 - gamma) * self.to_kronecker(y_pred))


@torch.no_grad()
def calibrate_human_machine_utility(
    rae,
    w_diag,
    U_eig: torch.Tensor,         # [768, 768] descending eigenvectors of Sigma_y
    evals_desc: torch.Tensor,    # [768] descending eigenvalues of Sigma_y
    cal_imgs: torch.Tensor,      # validation images
    ev,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate visual and task utility by dropping groups of 32 modes on Val32."""
    from .lmmse import zero_decode_machine_metrics
    from .models import rae_encode_batches, rae_decode_batches

    z_cal = rae_encode_batches(rae, cal_imgs[:32])
    y_cal = w_diag(z_cal)              # [32, 256, 768]
    c_cal = y_cal @ U_eig              # [32, 256, 768]
    rec_full = rae_decode_batches(rae, z_cal)
    ref_tok = ev.dino_tokens(cal_imgs[:32])
    base_ev = ev.evaluate_batch(cal_imgs[:32], rec_full, ref_dino_tok=ref_tok)
    base_lp = base_ev["lpips"].mean().item()

    n_groups = 24
    g_size = 768 // n_groups  # 32
    u_vis = torch.zeros(768, device=cal_imgs.device)
    u_task = torch.zeros(768, device=cal_imgs.device)

    for g in range(n_groups):
        s, e = g * g_size, (g + 1) * g_size
        c_drop = c_cal.clone()
        c_drop[:, :, s:e] = 0.0
        z_drop = w_diag.inverse(c_drop @ U_eig.T)
        rec_drop = rae_decode_batches(rae, z_drop)
        ev_drop = ev.evaluate_batch(cal_imgs[:32], rec_drop, ref_dino_tok=ref_tok)
        delta_vis = max(1e-5, (ev_drop["lpips"].mean().item() - base_lp) + 0.15 * (1.0 - ev_drop["dino_cls"].mean().item()))

        zm = zero_decode_machine_metrics(z_cal, z_drop)
        delta_task = max(1e-5, (1.0 - float(zm["zd_feat_cos"].mean())) + 0.5 * (1.0 - float(zm["zd_seg_iou"].mean())))

        # Fine-grained within-group ordering weighted by mode energy * measured group marginal utility per unit rate
        mode_w = evals_desc[s:e] / evals_desc[s:e].mean().clamp_min(1e-6)
        u_vis[s:e] = delta_vis * mode_w.pow(0.65)
        u_task[s:e] = delta_task * mode_w.pow(0.45)

    # Joint Human-Machine utility (lambda = 0.55 visual + 0.45 machine task)
    u_joint = 0.55 * (u_vis / u_vis.sum()) + 0.45 * (u_task / u_task.sum())
    order = torch.argsort(u_joint, descending=True)
    return order, u_joint
