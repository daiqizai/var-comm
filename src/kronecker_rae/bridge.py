"""Rank-16 conditioning, projected rectified flow and anisotropic posterior sampling."""
import math

import torch
from torch import nn
from zca_rae.dit import DiT
from zca_rae.flow import shift_t
from zca_rae.utils import NULL_CLASS_ID

from .basis import KroneckerSpatialSpectralChannel


class LoRALinear(nn.Module):
    """Zero-initialized Rank-r LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.requires_grad_(False)
        self.scale = alpha / float(rank)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.randn((rank, in_f), device=dev, dtype=dt) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x @ self.lora_A.to(x.dtype).T) @ self.lora_B.to(x.dtype).T
        return out + self.scale * delta


class ConditionalCovAlignDiT(nn.Module):
    """Conditional CovAlign-RAE Flow Transformer wrapping official pretrained 400k DiT-B:
      - Zero-initialized token conditioning projection taking `[y_mmse, y_mmse - x_t, tok_rel(2)]` (1538 -> 768)
      - Zero-initialized global wireless metadata MLP taking `[snr_norm, log_budget, g_norm, r_norm, gamma_mean]` (5 -> 768)
      - Rank-16 LoRA across all 12 DiT attention/MLP blocks + final output layer
    """

    def __init__(self, frozen_dit: DiT, lora_rank: int = 16) -> None:
        super().__init__()
        self.dit = frozen_dit
        self.dit.requires_grad_(False)
        hidden = self.dit.hidden
        dev = self.dit.input_proj.weight.device

        # Inject Rank-16 LoRA into every DiTBlock QKV, Proj, MLP.fc1, MLP.fc2 + FinalLayer.linear
        for blk in self.dit.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=lora_rank, alpha=float(lora_rank))
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=lora_rank, alpha=float(lora_rank))
            blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank=lora_rank, alpha=float(lora_rank))
            blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank=lora_rank, alpha=float(lora_rank))
        self.dit.final_layer.linear = LoRALinear(self.dit.final_layer.linear, rank=lora_rank, alpha=float(lora_rank))

        self.cond_token_proj = nn.Sequential(
            nn.Linear(self.dit.input_proj.in_features * 2 + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        ).to(dev)
        nn.init.zeros_(self.cond_token_proj[-1].weight)
        nn.init.zeros_(self.cond_token_proj[-1].bias)

        self.cond_global_mlp = nn.Sequential(
            nn.Linear(5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        ).to(dev)
        nn.init.zeros_(self.cond_global_mlp[-1].weight)
        nn.init.zeros_(self.cond_global_mlp[-1].bias)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(
        self,
        x_t: torch.Tensor,         # [B, 256, 768]
        t: torch.Tensor,           # [B] in [0, 1]
        y_mmse: torch.Tensor,      # [B, 256, 768]
        tok_rel: torch.Tensor,     # [B, 256, 2]
        meta_5d: torch.Tensor,     # [B, 5]
    ) -> torch.Tensor:
        B_sz = x_t.shape[0]
        null_y = torch.full((B_sz,), NULL_CLASS_ID, device=x_t.device, dtype=torch.long)
        cond_in = torch.cat([y_mmse, y_mmse - x_t, tok_rel], dim=-1).to(x_t.dtype)

        h = self.dit.input_proj(x_t) + self.dit.pos_embed.to(dtype=x_t.dtype, device=x_t.device) + self.cond_token_proj(cond_in)
        c = self.dit.t_embedder(t.float() * 1000.0) + self.dit.y_embedder(null_y) + self.cond_global_mlp(meta_5d.to(x_t.dtype))
        for blk in self.dit.blocks:
            h = blk(h, c)
        return self.dit.final_layer(h, c)


@torch.no_grad()
def sample_conditional_covalign_flow(
    cond_dit: ConditionalCovAlignDiT,
    kron_ch: KroneckerSpatialSpectralChannel,
    y_mmse: torch.Tensor,
    S_mmse: torch.Tensor,
    Gamma_3d: torch.Tensor,
    tok_rel: torch.Tensor,
    meta_5d: torch.Tensor,
    *,
    steps: int = 8,
    shift_alpha: float = 2.5,
    stochastic: bool = True,
    seed: int = 20261226,
    bs: int = 40,
) -> torch.Tensor:
    """Conditional Rectified-Flow Sampler from t = 1.0 -> 0.0 (exact train-test prior match at t=1)
    with Kronecker reliability projection at every step.
    """
    if steps < 0:
        raise ValueError("NFE must be nonnegative")
    if steps == 0:
        return y_mmse
    N_tot = y_mmse.shape[0]
    dev = y_mmse.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    grid = shift_t(torch.linspace(1.0, 0.0, steps + 1, device=dev), shift_alpha)

    outs = []
    for s0 in range(0, N_tot, bs):
        s1 = min(N_tot, s0 + bs)
        B_c = s1 - s0
        ym_b = y_mmse[s0:s1]
        Sm_b = S_mmse[s0:s1]
        Gm_b = Gamma_3d[s0:s1]
        tr_b = tok_rel[s0:s1]
        mt_b = meta_5d[s0:s1]

        if stochastic:
            x = torch.randn(ym_b.shape, device=dev, dtype=ym_b.dtype, generator=gen)
        else:
            # Deterministic zero-noise posterior mean probe
            x = torch.zeros_like(ym_b)

        for i in range(steps):
            t_cur, t_next = grid[i].item(), grid[i + 1].item()
            t_vec = torch.full((B_c,), t_cur, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = cond_dit(x, t_vec, ym_b, tr_b, mt_b).float()
            y0_hat = x - t_cur * v_pred
            y0_proj = kron_ch.project_consistent(y0_hat, Sm_b, Gm_b)
            if i < steps - 1:
                eps_implied = (x - (1.0 - t_cur) * y0_hat) / max(t_cur, 1e-4)
                x = (1.0 - t_next) * y0_proj + t_next * eps_implied
            else:
                x = y0_proj
        outs.append(x)
    return torch.cat(outs, dim=0)


class AnisotropicBridgeCovAlignDiT(nn.Module):
    """Exact covariance-matched Posterior Bridge around pretrained CovAlign 400k DiT-B with guaranteed step-0 identity."""

    def __init__(self, base_cond_dit: ConditionalCovAlignDiT) -> None:
        super().__init__()
        self.net = base_cond_dit
        # Zero-init per-channel output residual gate so step-0 is EXACTLY y_mmse
        self.out_gate = nn.Parameter(torch.zeros((1, 1, base_cond_dit.dit.input_proj.in_features), device=base_cond_dit.dit.input_proj.weight.device))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def predict_delta_y0(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y_mmse: torch.Tensor,
        tok_rel: torch.Tensor,
        meta_5d: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.net(x_t, t, y_mmse, tok_rel, meta_5d)
        return raw * torch.tanh(self.out_gate)


def posterior_endpoint(kron, mean, gamma, tau_noise=1.0, *, generator=None):
    """Draw a conditional endpoint with coefficient variance tau_noise² Σ (1 − Γ)."""
    if tau_noise == 0:
        return mean
    std = (kron.prior_var_3d * (1 - gamma).clamp_min(0)).sqrt()
    xi = torch.randn(std.shape, device=std.device, dtype=std.dtype, generator=generator)
    return mean + kron.from_kronecker(std * (tau_noise * xi))


@torch.no_grad()
def sample_anisotropic_posterior_bridge(
    bridge: AnisotropicBridgeCovAlignDiT,
    kron_ch: KroneckerSpatialSpectralChannel,
    y_mmse: torch.Tensor,
    S_mmse: torch.Tensor,
    Gamma_3d: torch.Tensor,
    tok_rel: torch.Tensor,
    meta_5d: torch.Tensor,
    *,
    steps: int = 6,
    stochastic: bool = True,
    tau_noise: float = 0.85,
    seed: int = 20261226,
    bs: int = 40,
) -> torch.Tensor:
    """Integrate exact covariance-matched Posterior Bridge from t=1 -> 0:
      x_1 = y_mmse + T^{-1}( tau_noise * sqrt(Sigma_3D * (1 - Gamma_3D)) * xi )
    """
    if steps < 0:
        raise ValueError("NFE must be nonnegative")
    if steps == 0:
        return y_mmse
    N_tot = y_mmse.shape[0]
    dev = y_mmse.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    grid = shift_t(torch.linspace(1.0, 0.0, steps + 1, device=dev), 1.8)

    outs = []
    for s0 in range(0, N_tot, bs):
        s1 = min(N_tot, s0 + bs)
        B_c = s1 - s0
        ym_b, Sm_b, Gm_b, tr_b, mt_b = y_mmse[s0:s1], S_mmse[s0:s1], Gamma_3d[s0:s1], tok_rel[s0:s1], meta_5d[s0:s1]
        endpoint = posterior_endpoint(
            kron_ch, ym_b, Gm_b, tau_noise if stochastic else 0.0, generator=gen
        )
        x = endpoint
        for i in range(steps):
            t_cur, t_next = grid[i].item(), grid[i + 1].item()
            t_vec = torch.full((B_c,), t_cur, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                delta_y = bridge.predict_delta_y0(x, t_vec, ym_b, tr_b, mt_b).float()
            # Project delta strictly onto uncertain/unobserved Kronecker modes (1 - Gamma_3D)
            S_delta = kron_ch.to_kronecker(delta_y)
            y0_proj = kron_ch.from_kronecker(Sm_b + (1.0 - Gm_b) * S_delta)
            if i < steps - 1:
                # Bridge trajectory interpolation between current y0_proj and endpoint y_prior
                x = (1.0 - t_next) * y0_proj + t_next * endpoint
            else:
                x = y0_proj
        outs.append(x)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def anisotropic_covalign_flow_repair(
    dit: DiT,
    U_eig: torch.Tensor,
    c_mmse: torch.Tensor,        # [N, 256, 768]
    v_post: torch.Tensor,        # [N, 256, 768]
    gamma_lock: torch.Tensor,    # [N, 256, 768]
    *,
    t_start: float = 0.55,
    steps: int = 14,
    shift_alpha: float = 3.0,
    seed: int = 2026,
    bs: int = 24,
) -> torch.Tensor:
    """Exact marginal-covariance-matched Anisotropic Rectified-Flow Posterior Repair in CovAlign-RAE space
    Uses ONLY unconditional NULL_CLASS_ID=1000 (zero class-label side information at RX).
    """
    N, L, D = c_mmse.shape
    dev = c_mmse.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # Shift time grid from t_start down to 0.0
    raw_grid = torch.linspace(t_start, 0.0, steps + 1, device=dev)
    grid = shift_t(raw_grid, shift_alpha)
    t0 = grid[0].item()

    # Exact marginal variance matching at t0: Var(x_{t0, i}) = (1-t0)^2 (lambda_i - v_post_i) + (1-t0)^2 v_post_i + t0^2
    noise_std = torch.sqrt(((1.0 - t0) ** 2) * v_post + (t0 ** 2))
    xi = torch.randn((N, L, D), device=dev, generator=gen)
    c_t = (1.0 - t0) * c_mmse + noise_std * xi
    x_t = c_t @ U_eig.T  # back to standardized y-coordinates expected by CovAlign DiT-B

    outs = []
    for idx_s in range(0, N, bs):
        xb = x_t[idx_s : idx_s + bs].clone()
        cm_b = c_mmse[idx_s : idx_s + bs]
        gl_b = gamma_lock[idx_s : idx_s + bs]
        B_cur = xb.shape[0]
        null_lbl = torch.full((B_cur,), NULL_CLASS_ID, device=dev, dtype=torch.long)

        for i in range(steps):
            t_cur, t_next = grid[i], grid[i + 1]
            t_vec = torch.full((B_cur,), t_cur.item(), device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v_pred = dit(xb, t_vec, null_lbl).float()
            # Predicted clean y_0 from current flow tangent
            y0_flow = xb - t_cur.item() * v_pred
            # Anisotropic precision-weighted data consistency in U_eig space:
            c0_flow = y0_flow @ U_eig
            # Lock reliable channel modes proportionally to gamma_lock while letting flow synthesize uncertain/missing modes
            lock_strength = gl_b * (0.65 + 0.35 * (1.0 - t_next.item() / max(t0, 1e-4)))
            c0_fused = lock_strength * cm_b + (1.0 - lock_strength) * c0_flow
            y0_fused = c0_fused @ U_eig.T
            # Transport to t_next along rectified trajectory
            if i < steps - 1:
                eps_est = (xb - (1.0 - t_cur.item()) * y0_flow) / max(t_cur.item(), 1e-4)
                xb = (1.0 - t_next.item()) * y0_fused + t_next.item() * eps_est
            else:
                xb = y0_fused
        outs.append(xb)
    return torch.cat(outs, dim=0)  # [N, 256, 768] in standardized y-space
