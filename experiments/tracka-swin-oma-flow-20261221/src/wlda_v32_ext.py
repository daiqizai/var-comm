"""V3.2 Round-2 TCCN extension module (additive; zero edits to SHA-pinned V3.1 files).

Covers:
  - N1: Full 2x2x2 factorial {1-Ring ZC, 2D Chu-CO-4Ring} x {Unscrambled, QPSK Scrambled} x {ICL, Ours-WLDA}
  - N2: Unseen PA laws (SoftLimiter/SEL, HardClipAM, Rapp p=1, Rapp p=4, Saleh, Rapp p=2) + Prop. 1 theory
  - N4: Independently trained OFDM pilot controls (Coherent-Ramp 4-Ring, Random-Phase 4-Ring, 1-Ring 2D Chu),
        under both standard domain-randomized training and 50%-OFDM-PA training
  - N5: Exact single-factor decomposition of the C1 AWGN framing gap + whole-image RMS normalization
  - N6: Smooth C^1 gate + null-variance second-difference shrinkage + broad-IRR [12..38 dB] training
  - N7: Independently trained Anchor-Only 3-seed receiver + Known-PA & Gain Nonlinear Genie
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import roots_laguerre
import torch
from torch import nn
import torch.nn.functional as F

import formal_common as fc
import oma_v2_models as om
import wlda_bussgang_v3 as v

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
SEEDS_TRAIN = [20261234, 20261235, 20261236]

# Existing V3.1 base arms (already trained & cached for core/sweeps)
V31_CHU_SCRAM_WLDA = "v31_chuco4ring_wlda"
V31_ZC_SCRAM_WLDA = "v31_1ringzc_wlda"
V31_CHU_SCRAM_ICL = "v31_chuco4ring_huaicl"
V31_ZC_RAW_ICL = "v31_rawzc_huaicl"
V31_GAUSS_RAW_ICL = "v31_rawgauss_huaicl"

# N1: 4 missing cells of the 2x2x2 factorial
N1_ZC_SCRAM_ICL = "v32_scramzc_huaicl"
N1_CHU_RAW_ICL = "v32_rawchuco4ring_huaicl"
N1_ZC_RAW_WLDA = "v32_rawzc_wlda"
N1_CHU_RAW_WLDA = "v32_rawchuco4ring_wlda"

# N4-A: 3 independently trained pilot geometries on the identical general prior
N4_RAMP4_WLDA = "v32_ramp4ring_wlda"
N4_RAND4_WLDA = "v32_randphase4ring_wlda"
N4_CHU1_WLDA = "v32_chu1ring_wlda"

# N4-B: 3 independently trained pilot geometries with 50% time-domain OFDM PA in training
N4_OFDM_CHU4_WLDA = "v32_ofdm_chu4_wlda"
N4_OFDM_RAMP4_WLDA = "v32_ofdm_ramp4_wlda"
N4_OFDM_CHU1_WLDA = "v32_ofdm_chu1_wlda"

# N6: Smooth C^1 gate + null-variance shrinkage + broad-IRR [12, 38 dB] training
N6_CHU_JS_WLDA = "v32_chuco4ring_wlda_js"

# N7: Independently trained Anchor-Only control (zero learned symbol residual)
N7_ANCHOR_ONLY = "v32_chuco4ring_anchor_only"

NEW_ARMS = (
    N1_ZC_SCRAM_ICL,
    N1_CHU_RAW_ICL,
    N1_ZC_RAW_WLDA,
    N1_CHU_RAW_WLDA,
    N4_RAMP4_WLDA,
    N4_RAND4_WLDA,
    N4_CHU1_WLDA,
    N4_OFDM_CHU4_WLDA,
    N4_OFDM_RAMP4_WLDA,
    N4_OFDM_CHU1_WLDA,
    N6_CHU_JS_WLDA,
    N7_ANCHOR_ONLY,
)

PILOT_MODE = {
    V31_CHU_SCRAM_WLDA: "chu4",
    V31_ZC_SCRAM_WLDA: "zc1",
    V31_CHU_SCRAM_ICL: "chu4",
    V31_ZC_RAW_ICL: "zc1",
    V31_GAUSS_RAW_ICL: "gauss",
    N1_ZC_SCRAM_ICL: "zc1",
    N1_CHU_RAW_ICL: "chu4",
    N1_ZC_RAW_WLDA: "zc1",
    N1_CHU_RAW_WLDA: "chu4",
    N4_RAMP4_WLDA: "ramp4",
    N4_RAND4_WLDA: "rand4",
    N4_CHU1_WLDA: "chu1",
    N4_OFDM_CHU4_WLDA: "chu4",
    N4_OFDM_RAMP4_WLDA: "ramp4",
    N4_OFDM_CHU1_WLDA: "chu1",
    N6_CHU_JS_WLDA: "chu4",
    N7_ANCHOR_ONLY: "chu4",
}

UNSCRAMBLED_ARMS = {
    V31_ZC_RAW_ICL,
    V31_GAUSS_RAW_ICL,
    N1_CHU_RAW_ICL,
    N1_ZC_RAW_WLDA,
    N1_CHU_RAW_WLDA,
}

ICL_ARMS = {
    V31_CHU_SCRAM_ICL,
    V31_ZC_RAW_ICL,
    V31_GAUSS_RAW_ICL,
    N1_ZC_SCRAM_ICL,
    N1_CHU_RAW_ICL,
}

OFDM_TRAIN_ARMS = {
    N4_OFDM_CHU4_WLDA,
    N4_OFDM_RAMP4_WLDA,
    N4_OFDM_CHU1_WLDA,
}


@functools.lru_cache(None)
def pilots_v32(mode: str, r: int, device: torch.device) -> torch.Tensor:
    """Construct frozen pilot banks across subbands B=16 and budget R in {1,2,4,8}."""
    if mode == "zc1":
        return om.make_zadoff_chu_pilots_var(device, r)
    if mode == "chu4":
        return v.pilots(False, r, device, ramp=False)
    if mode == "ramp4":
        return v.pilots(False, r, device, ramp=True)
    if r not in (1, 2, 4, 8):
        raise ValueError(r)
    b = np.arange(16)[:, None]
    if mode == "rand4":
        u = v.quantile_powers()
        row = np.sqrt(u) * np.exp(1j * v.co_phases(u))
        row_r = {1: [1], 2: [1, 1j], 4: row, 8: np.r_[row, row * np.exp(0.25j * math.pi)]}[r]
        psi = np.random.default_rng(20261224).uniform(0.0, 2.0 * math.pi, size=(16, 1))
        bank = np.exp(1j * psi) * row_r
        return torch.as_tensor(bank, dtype=torch.complex64, device=device)
    if mode == "chu1":
        # Unit-modulus 1-ring 2D Chu with conjugate-orthogonal phases: 0 dB PAPR in both domains AND kappa=1.
        c_chu = np.exp(-1j * math.pi * b**2 / 16)
        unit4 = np.array([1.0, 1j, -1.0, -1j])
        row_r = {1: [1.0], 2: [1.0, 1j], 4: unit4, 8: np.r_[unit4, unit4 * np.exp(0.25j * math.pi)]}[r]
        return torch.as_tensor(c_chu * row_r, dtype=torch.complex64, device=device)
    raise ValueError(f"Unknown pilot mode: {mode}")


def wl_anchor_js(p: torch.Tensor, yp: torch.Tensor, yd: torch.Tensor, low: torch.Tensor, high: torch.Tensor):
    """Smooth C^1 circularity gate + null-variance second-difference empirical-Bayes subband shrinkage."""
    r = p.shape[-1]
    g = p.abs().square().sum(-1).clamp_min(1e-6)
    q = p.conj().square().sum(-1)
    z = (p.conj() * yp).sum(-1)
    ls = z / g
    res1 = (yp - ls[..., None] * p).abs().square().sum(-1)
    d2 = (ls[:, 2:] - 2 * ls[:, 1:-1] + ls[:, :-2]).abs().square().mean(-1, True)
    if r == 1:
        n1 = d2 / 6.0
    else:
        n1 = (res1 / (r - 1)).mean(-1, True)
    det = g.square() - q.abs().square()
    valid = det > 0.15 * g.square()
    h2 = torch.where(valid, (g * (p * yp).sum(-1) - q.conj() * z) / det.clamp_min(1e-6), 0.0)
    hp = ls - q * h2 / g
    if r >= 3:
        res = yp - hp[..., None] * p - h2[..., None] * p.conj()
        rss = res.abs().square().sum(-1)
        n2 = torch.where(valid, rss / max(float(r - 2), 1.0), res1 / (r - 1)).mean(-1, True)
    else:
        n2 = n1
    n0 = n2.clamp(1e-4, 6.0)
    noise = n1.clamp(1e-4, 6.0)
    rho = (ls[:, :-1] * ls[:, 1:].conj()).mean(-1, True).abs() / ls.abs().square().mean(-1, True).clamp_min(1e-6)
    mag = yd.abs()
    clip = yd * (3.2 * torch.tanh(mag / 3.2) / mag.clamp_min(1e-6))
    c = 0.5 * clip.square().mean(-1)
    unit = hp / hp.abs().clamp_min(1e-6)
    aligned = unit.conj().square() * c
    eta = aligned.mean(-1, True)
    # C^1 smoothstep gate on the identical validation-calibrated interval [low, high]
    gate = v.smoothstep((eta.abs() - low) / (high - low))
    # Exact null-hypothesis second-difference variance under white pilot noise: (1^2 + (-2)^2 + 1^2) * (noise / r) = 6 * noise / r
    null_var = 6.0 * noise / max(float(r), 1.0)
    eb_shrink = (null_var / d2.clamp_min(1e-6)).clamp(0.0, 1.0).square()
    blend = (1.0 - gate) * eb_shrink
    pad = torch.cat([ls[:, :1], ls, ls[:, -1:]], -1)
    h = ls + 0.15 * blend * (pad[:, :-2] + pad[:, 2:] - 2 * ls)
    power = h.abs().square()
    lin = (h.conj() / (power + noise))[..., None] * yd
    err = noise / (power + noise)
    angle = 0.425 * gate * torch.angle(aligned * eta.conj() + 1e-12)
    unit = unit * torch.polar(torch.ones_like(angle), angle)
    ea = (unit.conj().square() * c).mean(-1, True)
    signal = (clip.abs().square().mean(-1) - n0).clamp_min(1e-4)
    disc = (signal.square() - 4 * (gate * ea.abs()).square()).clamp_min(1e-8).sqrt()
    amp = torch.lerp(hp.abs(), (0.5 * (signal + disc)).sqrt(), 0.85 * gate).clamp_min(1e-5)
    a = unit * amp
    coh = (ea.abs() / c.abs().mean(-1, True).clamp_min(1e-6)).clamp(0.0, 1.0)
    b_im = gate * (coh * ea * unit + (1.0 - coh) * 0.5 * c * unit.conj()) / amp
    aa, bb = a.abs().square(), b_im.abs().square()
    determinant = ((aa + bb + n0).square() - 4 * aa * bb).clamp_min(1e-5)
    w1 = a.conj() * (aa - bb + n0) / determinant
    w2 = -b_im * (aa - bb - n0) / determinant
    err_wl = ((aa + bb + n0) * n0 / determinant).clamp(1e-4, 1.5)
    err_eff = torch.lerp(err, err_wl, gate)
    ratio = ((1.0 - err_eff).clamp_min(1e-4) / err_eff.clamp_min(1e-4)).mean(-1, True)
    snr = (10.0 * torch.log10(ratio)).flatten().clamp(-2.0, 18.0)
    ds = gate[..., None] * (w1[..., None] * yd + w2[..., None] * yd.conj() - lin)
    return dict(s_anchor=lin + ds, s_lmmse_adaptive=lin, ds_wl_raw=ds, h=h, err=err_eff,
                n0_wl=n2, eta=eta.abs(), gate=gate, snr=snr, mag=mag, rho=rho, blend=blend)


class JSSmoothFrontendV32(v.FastWLDABussgangFrontendV3):
    """Same parameter count and architecture as FastWLDABussgangFrontendV3, using wl_anchor_js."""

    def forward(self, p_sb, yp_sb, yd_sb):
        p, y, d = p_sb, yp_sb, yd_sb
        f, _, r = p.shape
        a = wl_anchor_js(p, y, d, self.tau[0], self.tau[1])
        h, err, mag = a["h"], a["err"], a["mag"]
        m2 = mag.square()
        m2_sb = m2.mean(-1)
        tail = (m2 / (1 + m2 / 9)).square().mean(-1) / (m2_sb.square() + 1e-5)

        def expand(x):
            return x.unsqueeze(-1).expand_as(p.real)

        tokens = torch.stack([p.real, p.imag, y.real, y.imag, p.abs(), expand(h.real),
                              expand(h.imag), expand(err), expand(a["gate"]), expand(tail),
                              expand(m2_sb)], -1)
        emb = self.in_proj(tokens) + self.position[:, :, :r]
        sb = self.op_tr(emb.flatten(1, 2)).reshape(f, 16, r, 128).mean(2)
        glob = sb.mean(1)
        op = self.summary(sb.reshape(f, 8, 2, 128).mean(2))
        context = sb + glob[:, None]
        coef = self.poly(context).float()
        c1, c3, c5 = torch.complex(coef[..., ::2], coef[..., 1::2]).split(1, -1)
        s = a["s_anchor"]
        radius = s.abs()
        poly = (c1 + radius * (c3 + radius * c5)) * s
        ds = a["ds_wl_raw"]
        feat = torch.stack([s.real, s.imag, radius, d.real, d.imag, mag, ds.real, ds.imag,
                            err[..., None].expand_as(mag), tail[..., None].expand_as(mag)], -1)
        extra = self.reduce(context).unsqueeze(2).expand(-1, -1, d.shape[-1], -1)
        re, im, logit = self.residual(torch.cat([feat, extra], -1)).float().unbind(-1)
        delta = poly + logit.sigmoid() * torch.complex(re.tanh(), im.tanh())
        unc = self.unc(feat.detach()).squeeze(-1).float()
        sigma = (err.detach().sqrt()[..., None] * F.softplus(unc + 0.55)).clamp(0.02, 1.5)
        return dict(s_hat=s + delta, s_anchor=s, sigma_sym=sigma, sigma_ch=sigma.square().mean((1, 2)).sqrt(),
                    c_sb=sb, c_global=glob, c_op=op, est_snr_db=a["snr"], eta_da_abs=a["eta"].flatten(),
                    g_wl=a["gate"].flatten(), smoothing=a["blend"].flatten())


class AnchorOnlyFrontendV32(nn.Module):
    """Pure analytical WL-DA anchor with zero learned symbol-equalization residual (for N7)."""

    def __init__(self, tau_low: float, tau_high: float):
        super().__init__()
        self.register_buffer("tau", torch.tensor([tau_low, tau_high]))

    def forward(self, p_sb, yp_sb, yd_sb):
        a = v.wl_anchor(p_sb, yp_sb, yd_sb, self.tau[0], self.tau[1], legacy=False)
        s = a["s_anchor"]
        sigma = a["err"].detach().sqrt()[..., None].expand_as(s.real).clamp(0.02, 1.5)
        return dict(s_hat=s, s_anchor=s, sigma_sym=sigma, sigma_ch=sigma.square().mean((1, 2)).sqrt(),
                    est_snr_db=a["snr"], eta_da_abs=a["eta"].flatten(),
                    g_wl=a["gate"].flatten(), smoothing=a["blend"].flatten())


def apply_training_operator_v32(x_sb: torch.Tensor, snr_db: torch.Tensor,
                                ofdm_pa: bool = False, broad_irr: bool = False) -> torch.Tensor:
    """Training channel prior supporting optional 50% time-domain OFDM PA (N4-B) and broad IRR [12..38 dB] (N6)."""
    if not ofdm_pa and not broad_irr:
        return om.apply_meta_training_random_operator_v2(x_sb, snr_db)[0]
    nf = x_sb.shape[0]
    dev = x_sb.device
    out = x_sb.clone()

    # 1) 45% 3-tap FIR multipath
    use_fir = torch.rand((nf, 1), device=dev) < 0.45
    taps = torch.complex(
        torch.randn((nf, 3), device=dev) * torch.tensor([0.65, 0.26, 0.15], device=dev),
        torch.randn((nf, 3), device=dev) * torch.tensor([0.65, 0.26, 0.15], device=dev),
    )
    h_fir = torch.fft.fft(taps, n=16, dim=-1)
    h_fir = h_fir / h_fir.abs().square().mean(dim=-1, keepdim=True).clamp_min(1e-5).sqrt()
    out = out * torch.where(use_fir, h_fir, torch.ones_like(h_fir)).unsqueeze(-1)

    # 2) 45% nonlinear compression (50% single-carrier subblock, 50% time-domain 16-pt OFDM IFFT->PA->FFT if ofdm_pa)
    use_nl = torch.rand((nf, 1, 1), device=dev) < 0.45
    c_sat = torch.empty((nf, 1, 1), device=dev).uniform_(0.55, 1.60)
    r_knee = torch.empty((nf, 1, 1), device=dev).uniform_(0.55, 1.15)
    phi_slope = torch.empty((nf, 1, 1), device=dev).uniform_(-0.75, 0.75)

    def nl_fn(sig):
        mag = sig.abs().clamp_min(1e-6)
        nl_gain = torch.tanh(c_sat * mag) / (c_sat * mag)
        nl_rot = torch.exp(1j * phi_slope * F.softplus(mag - r_knee, beta=4.0))
        return sig * nl_gain * nl_rot

    if ofdm_pa:
        use_mc = torch.rand((nf, 1, 1), device=dev) < 0.50
        mc_out = torch.fft.fft(nl_fn(torch.fft.ifft(out, dim=1, norm="ortho")), dim=1, norm="ortho")
        sc_out = nl_fn(out)
        nl_applied = torch.where(use_mc, mc_out, sc_out)
    else:
        nl_applied = nl_fn(out)
    out = torch.where(use_nl, nl_applied, out)

    # 3) 40% I/Q gain-shear + subband phase jitter (broad_irr covers 12..38 dB IRR uniformly)
    use_wl = torch.rand((nf, 1, 1), device=dev) < 0.40
    if broad_irr:
        mild = torch.rand((nf, 1, 1), device=dev) < 0.50
        g_i = torch.where(mild, torch.empty((nf, 1, 1), device=dev).uniform_(0.965, 1.035),
                          torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16))
        g_q = torch.where(mild, torch.empty((nf, 1, 1), device=dev).uniform_(0.965, 1.035),
                          torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16))
        sh_iq = torch.where(mild, torch.empty((nf, 1, 1), device=dev).uniform_(-0.045, 0.045),
                            torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24))
        sh_qi = torch.where(mild, torch.empty((nf, 1, 1), device=dev).uniform_(-0.045, 0.045),
                            torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24))
    else:
        g_i = torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16)
        g_q = torch.empty((nf, 1, 1), device=dev).uniform_(0.84, 1.16)
        sh_iq = torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24)
        sh_qi = torch.empty((nf, 1, 1), device=dev).uniform_(-0.24, 0.24)
    re_s = g_i * out.real + sh_iq * out.imag
    im_s = sh_qi * out.real + g_q * out.imag
    sheared = torch.complex(re_s, im_s)
    sheared = sheared / ((g_i.square() + g_q.square() + sh_iq.square() + sh_qi.square()) * 0.5).sqrt()
    ph0 = torch.empty((nf, 1, 1), device=dev).uniform_(-0.45, 0.45)
    ph_sl = torch.empty((nf, 1, 1), device=dev).uniform_(-0.50, 0.50)
    f_grid = torch.linspace(-1.0, 1.0, 16, device=dev).view(1, 16, 1)
    ph_jit = torch.randn((nf, 16, 1), device=dev) * 0.30 * (torch.rand((nf, 1, 1), device=dev) < 0.65).float()
    sheared = sheared * torch.exp(1j * (ph0 + ph_sl * f_grid + ph_jit))
    out = torch.where(use_wl, sheared, out)

    # 4) Noise mixture identical to apply_meta_training_random_operator_v2
    n0 = (10.0 ** (-snr_db.float() / 10.0)).view(nf, 1, 1)
    sigma_g = (0.5 * n0).sqrt()
    w_g = torch.complex(torch.randn_like(out.real) * sigma_g, torch.randn_like(out.imag) * sigma_g)
    chi = torch.distributions.Chi2(df=4.0).sample((nf, 16, out.shape[-1])).to(dev)
    w_t = w_g / (chi / 2.0).clamp_min(0.15).sqrt()
    spike_mask = (torch.rand_like(out.real) < 0.06).float()
    w_imp = w_g * (0.45 + 3.6 * spike_mask)
    w_imp = w_imp * (n0 / w_imp.abs().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).sqrt()
    w_t = w_t * (n0 / w_t.abs().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).sqrt()
    u_noise = torch.rand((nf, 1, 1), device=dev)
    noise = torch.where(u_noise < 0.50, w_g, torch.where(u_noise < 0.75, w_t, w_imp))
    return out + noise


def build_v32(arm: str, seed_idx: int, cal: dict, device: torch.device):
    """Instantiate any V3.2 arm with identical initialization seeding to V3.1."""
    if arm not in NEW_ARMS:
        raise ValueError(arm)
    seed = SEEDS_TRAIN[seed_idx]
    is_icl = arm in ICL_ARMS
    pmode = PILOT_MODE[arm]
    kind = "hua_icl_zc" if is_icl else "subband_lmmse"
    m = om.build_seeded_codec(seed, kind, use_flow=False, device=device,
                              flow_guidance="direct_refiner",
                              fixed_zc_probes=(pmode == "zc1"))
    m.variant = arm
    m.pilot_mode = pmode
    m.unscrambled = arm in UNSCRAMBLED_ARMS
    m.gaussian = (pmode == "gauss")
    if not is_icl:
        if arm == N6_CHU_JS_WLDA:
            m.oma = JSSmoothFrontendV32(cal["tau_low"], cal["tau_high"]).to(device)
        elif arm == N7_ANCHOR_ONLY:
            m.oma = AnchorOnlyFrontendV32(cal["tau_low"], cal["tau_high"]).to(device)
        else:
            m.oma = v.FastWLDABussgangFrontendV3(cal["tau_low"], cal["tau_high"], legacy=False).to(device)
    return m


def forward_v32(model, x: torch.Tensor, channel, nominal, k: int = 32, r: int = 4):
    """Forward pass supporting all V3.1 & V3.2 pilot modes, scrambling flags, and Anchor-Only."""
    b = len(x)
    nom = nominal if torch.is_tensor(nominal) else x.new_full((b,), float(nominal))
    z = fc.swin_encode_320(model.encoder, model.decoder, x, nom, k)
    ids = torch.tensor(fc.SWIN_NESTED_96[:k], device=x.device)
    raw = getattr(model, "unscrambled", False)
    pack_fn = om.pack_kch_to_frames if raw else v.pack
    s, amp, grid = pack_fn(z.index_select(1, ids), k, r, model.training)
    pmode = getattr(model, "pilot_mode", None)
    if getattr(model, "gaussian", False) or pmode == "gauss":
        p = om.make_gaussian_pilots_batch(len(s), x.device, r, training=model.training)
    elif pmode is not None:
        p = pilots_v32(pmode, r, x.device).expand(len(s), -1, -1)
    else:
        ramp = getattr(model, "ramp", False)
        p = v.pilots(model.fixed_zc_probes, r, x.device, ramp).expand(len(s), -1, -1)
    y = channel(torch.cat([p, s], -1))
    args = p, y[..., :r], y[..., r:]
    if hasattr(model, "icl_eq"):
        sh, sigma, snr = model.icl_eq(*args)
        out = dict(s_hat=sh, sigma_sym=sigma, est_snr_db=snr, sigma_ch=sigma.mean((1, 2)))
    else:
        out = model.oma(*args)
        sh, sigma = out["s_hat"], out["sigma_sym"]
    if model.training:
        out["sym_loss"] = (sh - s.detach()).abs().square().mean()
        err = (sh.detach() - s.detach()).abs().clamp_max(2.5)
        if sigma.requires_grad:
            out["unc_loss"] = F.l1_loss(sigma, err) + F.l1_loss(out["sigma_ch"], err.square().mean((1, 2)).sqrt())
        else:
            out["unc_loss"] = sh.real.new_zeros(())
    zk, _ = (om.unpack_frames_to_kch if raw else v.unpack)(sh, sigma, amp, grid)
    snr = out["est_snr_db"].reshape(b, -1).mean(1)
    z0 = torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype))
    return fc.swin_decode_320(model.encoder, model.decoder, z0, snr), out


def fit_v32(m, name: str, path: Path, seed: int, steps: int, train_data, cal: dict,
            device: torch.device, extra: dict | None = None):
    """Exact 2,200-step Stage-1A training schedule matching wlda_bussgang_v3.fit()."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    m.train()
    trainable = [p for p in m.parameters() if p.requires_grad]
    groups = [[], []]
    for key, param in m.named_parameters():
        if param.requires_grad:
            groups[int(not key.startswith(("encoder.", "decoder.")))].append(param)
    param_groups = [dict(params=groups[0], lr=2.8e-5)]
    if groups[1]:
        param_groups.append(dict(params=groups[1], lr=3.0e-4))
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-6)
    ofdm_pa = name in OFDM_TRAIN_ARMS
    broad_irr = (name == N6_CHU_JS_WLDA)
    start = time.monotonic()
    history = []
    print("Training V3.2", name, seed, steps, f"ofdm_pa={ofdm_pa} broad_irr={broad_irr}", flush=True)
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_data), size=16)
        x = torch.from_numpy(np.array(train_data[idx])).to(device, dtype=torch.float32).div_(255.0)
        k = int(rng.choice([32, 64, 96], p=[0.52, 0.24, 0.24]))
        r = int(rng.choice([1, 2, 4, 8], p=[0.08, 0.12, 0.68, 0.12]))
        true = torch.empty(16, device=device).uniform_(0.2, 18.5)
        nom = torch.where(torch.rand(16, device=device) < 0.25,
                          torch.empty(16, device=device).uniform_(4.0, 15.0), true)
        snr = true.repeat_interleave(k // 32)

        def channel(tx):
            return apply_training_operator_v32(tx, snr, ofdm_pa=ofdm_pa, broad_irr=broad_irr)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, audit = forward_v32(m, x, channel, nom, k, r)
            mse = F.mse_loss(rec, x)
            w = 0.12 * max(0.0, 1.0 - step / 704.0)
            loss = mse + w * audit["sym_loss"] + 0.06 * audit["unc_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, 10) or step % 200 == 0 or step == steps:
            row = dict(step=step, k=k, r=r, mse=mse.item(), loss=loss.item(),
                       elapsed_s=round(time.monotonic() - start, 2))
            history.append(row)
            print(name, row, flush=True)
    meta = dict(name=name, seed=seed, steps=steps, batch_size=16, calibration=cal, history=history,
                code_sha256=v.sha(__file__), pilot_floats=0, train_size=len(train_data),
                pilot_mode=PILOT_MODE[name], unscrambled=(name in UNSCRAMBLED_ARMS),
                ofdm_pa=ofdm_pa, broad_irr=broad_irr, warmup_sym_steps=704)
    meta.update(extra or {})
    om.save_verified_ckpt(m, path, head_only=False, use_fp16=False, meta=meta)
    om.load_verified_ckpt(m, path, device, expected_head_only=False)
    return meta


# --- N2: Extended PA laws & Proposition 1 theoretical gain MSE ---

def pa_gain_v32(u, family: str, ibo: float):
    """Complex radial PA gain f(u) where u = |x|^2 and t = u * 10^(-IBO/10)."""
    t = u / (10.0 ** (ibo / 10.0))
    is_torch = torch.is_tensor(t)
    exp = torch.exp if is_torch else np.exp
    sqrt = torch.sqrt if is_torch else np.sqrt
    if family == "Rapp":  # p=2 SSPA + saturating rational AM/PM
        return (1.0 + t * t) ** (-0.25) * exp(1j * (math.pi / 3.0) * (t * t) / (1.0 + t * t))
    if family == "Rapp_p1":  # p=1 soft SSPA + AM/PM
        return (1.0 + t) ** (-0.5) * exp(1j * (math.pi / 3.0) * t / (1.0 + t))
    if family == "Rapp_p4":  # p=4 sharp-knee SSPA + AM/PM
        t4 = t * t * t * t
        return (1.0 + t4) ** (-0.125) * exp(1j * (math.pi / 3.0) * t4 / (1.0 + t4))
    if family == "Saleh":  # Normalized Saleh TWT
        return v.saleh_gain(u, ibo)
    if family == "SoftLimiter":  # Ideal soft envelope limiter (p->inf) + thresholded saturating AM/PM
        if is_torch:
            t_safe = t.clamp_min(1e-12)
            am = torch.minimum(torch.ones_like(t), 1.0 / sqrt(t_safe))
            over = (t - 0.85).clamp_min(0.0)
            pm = exp(1j * (math.pi / 3.0) * (over / (0.35 + over)).clamp(0.0, 1.0))
            return am * pm
        t_arr = np.asarray(t, dtype=float)
        t_safe = np.maximum(t_arr, 1e-12)
        am = np.minimum(1.0, 1.0 / np.sqrt(t_safe))
        over = np.maximum(t_arr - 0.85, 0.0)
        pm = np.exp(1j * (math.pi / 3.0) * np.clip(over / (0.35 + over), 0.0, 1.0))
        return am * pm
    if family == "HardClipAM":  # Pure AM/AM ideal envelope clipper (zero AM/PM)
        if is_torch:
            return torch.minimum(torch.ones_like(t), 1.0 / sqrt(t.clamp_min(1e-12))) + 0j
        t_arr = np.asarray(t, dtype=float)
        return np.minimum(1.0, 1.0 / np.sqrt(np.maximum(t_arr, 1e-12))) + 0j
    raise ValueError(f"Unknown PA family: {family}")


def pa_theory_v32(ibos=(0, 1, 3, 6)) -> dict:
    """Compute Proposition 1 analytical Bussgang gain, distortion power, and pilot LS MSE across all 6 PA laws."""
    import run_step1_v3_validation as s1
    u, w = roots_laguerre(256)
    two = np.repeat(np.array([0.55, 1.30]) ** 2, 2)
    powers = {"ZC_1Ring": np.ones(4), "CO_2Ring": two / two.mean(), "Chu_CO_4Ring": v.quantile_powers()}
    out = {}
    for fam in ("Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter", "HardClipAM"):
        for ibo in ibos:
            fn = functools.partial(pa_gain_v32, family=fam, ibo=ibo)
            fu = fn(u)
            h_star = complex(w @ (u * fu))
            dist_var = max(0.0, float(w @ (u * np.abs(fu) ** 2) - abs(h_star) ** 2))
            data = {k: (complex((x * fn(x)).mean()), 0.0, 0.25) for k, x in powers.items()}
            data["Gaussian_R4"] = s1.gaussian_ls(fn, 4)
            data["Gaussian_frame64"] = s1.gaussian_ls(fn, 64)
            pilots_out = {}
            for pname, (mu, var, inv) in data.items():
                bias = mu - h_star
                mse0 = float(abs(bias) ** 2 + var)
                pilots_out[pname] = dict(
                    abs_bias=float(abs(bias)),
                    bias_sq=float(abs(bias) ** 2),
                    sampling_variance=float(var),
                    mse_noiseless=mse0,
                    mse_12dB=float(mse0 + 10.0 ** (-1.2) * inv),
                    mse_18dB=float(mse0 + 10.0 ** (-1.8) * inv),
                )
            out[f"{fam}_{ibo}"] = dict(
                h_star=[h_star.real, h_star.imag],
                h_star_abs=float(abs(h_star)),
                distortion_var=dist_var,
                pilots=pilots_out,
            )
    return out


def pilot_waveform_diagnostics() -> dict:
    """Compute exact column PAPR, Gram condition number, and OFDM PA commutation error for all 5 pilot geometries."""
    rows = {}
    for mode in ("chu4", "chu1", "rand4", "ramp4", "zc1"):
        p = pilots_v32(mode, 4, torch.device("cpu"))
        t = torch.fft.ifft(p, dim=0, norm="ortho")
        pwr = t.abs().square()
        col_papr = float(10.0 * torch.log10((pwr / pwr.mean(0, keepdim=True)).max()))
        g_energy = p.abs().square().sum(-1)
        q_conj = p.conj().square().sum(-1).abs()
        ratio = float((q_conj / g_energy).max())
        kappa = float((1.0 + ratio) / max(1.0 - ratio, 1e-12))
        pa_t = t * pa_gain_v32(t.abs().square(), "Rapp", 1.0)
        pa_f = p * pa_gain_v32(p.abs().square(), "Rapp", 1.0)
        comm_err = float((torch.fft.fft(pa_t, dim=0, norm="ortho") - pa_f).abs().max())
        rows[mode] = dict(
            max_column_papr_db=col_papr,
            max_gram_ratio=ratio,
            gram_condition_kappa=kappa,
            ifft_modulus_diff=float((t.abs() - p.abs()).abs().max()),
            rapp_commutation_error=comm_err,
        )
    return rows


# --- N5: Exact 5-step telescoping C1 AWGN framing cost decomposition + Whole-Image Norm ---

C1_DECOMP_STEPS = (
    "0_Official_WholeImg_Direct",
    "1_Interleave_Bijection",
    "2_TileNorm_ExactGain",
    "3_TileNorm_AGC10bit",
    "4_TileNorm_AGC10bit_Punc4_ZF",
    "5_TileNorm_AGC10bit_Punc4_MMSE",
    "WholeImg_AGC10bit_Punc4_ZF",
    "WholeImg_AGC10bit_Punc4_LMMSE",
)


def pack_flex(z_sel: torch.Tensor, n_probes: int, whole_img: bool, q10: bool):
    """Flexible interleaver/normalizer supporting n_probes in {0..16}, tile vs whole-image RMS, exact vs 10-bit AGC."""
    b, c, hs, ws = z_sel.shape
    assert c % 32 == 0 and hs % 16 == 0 and ws % 16 == 0 and 0 <= n_probes <= 16
    m = c // 32
    bh, bw = hs // 16, ws // 16
    nf = b * m * bh * bw
    rate_rms = fc.SWIN_RATE_RMS[c]
    n_data = 256 - n_probes
    tiles = (
        (z_sel / rate_rms)
        .view(b, m, 32, bh, 16, bw, 16)
        .permute(0, 1, 3, 5, 4, 6, 2)
        .reshape(nf, 256, 16, 2)
        .permute(0, 2, 1, 3)
        .reshape(nf, 4096, 2)
    )
    inv_perm, fwd_restore = om._get_subband_interleave_perm(z_sel.device)
    iq_sb = tiles.index_select(1, inv_perm).view(nf, 16, 256, 2)
    data_iq = iq_sb[:, :, :n_data, :]
    c_data = torch.complex(data_iq[..., 0].float(), data_iq[..., 1].float())
    if whole_img:
        nf_per_img = m * bh * bw
        amp_img = c_data.view(b, nf_per_img, 16, n_data).abs().square().mean((1, 2, 3), keepdim=True).clamp_min(1e-8).sqrt()
        amp_raw = amp_img.expand(b, nf_per_img, 1, 1).reshape(nf, 1, 1)
    else:
        amp_raw = c_data.abs().square().mean((1, 2), keepdim=True).clamp_min(1e-8).sqrt()
    amp_rx = om.quantize_frame_amp_10bit(amp_raw, training=False) if q10 else amp_raw
    s_unit = c_data / amp_raw
    return s_unit, amp_rx, (b, m, bh, bw, n_probes, rate_rms, fwd_restore)


def unpack_flex(s_hat: torch.Tensor, amp_rx: torch.Tensor, meta) -> torch.Tensor:
    b, m, bh, bw, n_probes, rate_rms, fwd_restore = meta
    nf = b * m * bh * bw
    rec_c = s_hat * amp_rx
    rec_iq = torch.stack([rec_c.real, rec_c.imag], dim=-1)
    if n_probes > 0:
        full_iq = F.pad(rec_iq, (0, 0, 0, n_probes), value=0.0).reshape(nf, 4096, 2)
    else:
        full_iq = rec_iq.reshape(nf, 4096, 2)
    tok_iq = full_iq.index_select(1, fwd_restore).view(nf, 16, 256, 2).permute(0, 2, 1, 3).reshape(nf, 256, 32)
    return (
        (tok_iq * rate_rms)
        .view(b, m, bh, bw, 16, 16, 32)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .reshape(b, m * 32, bh * 16, bw * 16)
        .contiguous()
    )


def c1_framing_variant(official_model, x: torch.Tensor, gen: torch.Generator, variant: str) -> torch.Tensor:
    """Exact single-factor telescoping decomposition on C1 AWGN (10 dB, nested I_32 support)."""
    b, _, h, w = x.shape
    snr = x.new_full((b,), 10.0)
    z = fc.swin_encode_320(official_model.encoder, official_model.decoder, x, snr, 32)
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=x.device)
    sel = z.index_select(1, ids)
    n0 = 0.1  # 10 dB complex noise variance

    if variant == "0_Official_WholeImg_Direct":
        amp = (2.0 * sel.square().mean((1, 2, 3), keepdim=True)).sqrt().clamp_min(1e-8)
        noise = torch.randn(sel.shape, device=x.device, generator=gen) * math.sqrt(0.5 * n0)
        rx = sel + noise * amp
        return fc.swin_decode_320(official_model.encoder, official_model.decoder,
                                  torch.zeros_like(z).index_copy(1, ids, rx), snr)

    cfg = {
        "1_Interleave_Bijection":        dict(n_probes=0, whole_img=True,  q10=False, mode="zf"),
        "2_TileNorm_ExactGain":          dict(n_probes=0, whole_img=False, q10=False, mode="zf"),
        "3_TileNorm_AGC10bit":           dict(n_probes=0, whole_img=False, q10=True,  mode="zf"),
        "4_TileNorm_AGC10bit_Punc4_ZF":  dict(n_probes=4, whole_img=False, q10=True,  mode="zf"),
        "5_TileNorm_AGC10bit_Punc4_MMSE":dict(n_probes=4, whole_img=False, q10=True,  mode="mmse"),
        "WholeImg_AGC10bit_Punc4_ZF":    dict(n_probes=4, whole_img=True,  q10=True,  mode="zf"),
        "WholeImg_AGC10bit_Punc4_LMMSE": dict(n_probes=4, whole_img=True,  q10=True,  mode="pilot_lmmse"),
    }[variant]

    s_unit, amp_rx, meta = pack_flex(sel, cfg["n_probes"], cfg["whole_img"], cfg["q10"])
    if cfg["n_probes"] == 4:
        p = v.pilots(True, 4, x.device).expand(len(s_unit), -1, -1)
        tx = torch.cat([p, s_unit], -1)
        noise = torch.complex(
            torch.randn(tx.shape, device=x.device, generator=gen),
            torch.randn(tx.shape, device=x.device, generator=gen),
        ) * math.sqrt(0.5 * n0)
        y = tx + noise
        yp, yd = y[..., :4], y[..., 4:]
    else:
        noise = torch.complex(
            torch.randn(s_unit.shape, device=x.device, generator=gen),
            torch.randn(s_unit.shape, device=x.device, generator=gen),
        ) * math.sqrt(0.5 * n0)
        yp, yd = None, s_unit + noise

    if cfg["mode"] == "zf":
        sh = yd
    elif cfg["mode"] == "mmse":
        sh = yd / (1.0 + n0)
    elif cfg["mode"] == "pilot_lmmse":
        sh, _, _, _ = om.subband_robust_lmmse_var(p, yp, yd)
    else:
        raise ValueError(cfg["mode"])

    zk = unpack_flex(sh, amp_rx, meta)
    return fc.swin_decode_320(official_model.encoder, official_model.decoder,
                              torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype)), snr)


def forward_wholeimg_ours_c1(model, x: torch.Tensor, gen: torch.Generator, k: int = 32, r: int = 4):
    """Evaluate a trained Ours-Det model on C1 AWGN (10 dB) using whole-image 10-bit RMS normalization."""
    b = len(x)
    nom = x.new_full((b,), 10.0)
    z = fc.swin_encode_320(model.encoder, model.decoder, x, nom, k)
    ids = torch.tensor(fc.SWIN_NESTED_96[:k], device=x.device)
    s_raw, amp_rx, meta = pack_flex(z.index_select(1, ids), r, whole_img=True, q10=True)
    s = v.rotate(s_raw)
    p = v.pilots(False, r, x.device, False).expand(len(s), -1, -1)
    tx = torch.cat([p, s], -1)
    # Whole-image average transmit symbol energy equals 1.0 across (pilots + payload) for every image
    img_pwr = tx.view(b, -1).abs().square().mean(-1)
    assert float((img_pwr - 1.0).abs().max().item()) < 1e-4, f"Whole-image unit power violated: {img_pwr}"
    n0 = 0.1  # 10 dB AWGN
    noise = torch.complex(
        torch.randn(tx.shape, device=x.device, generator=gen),
        torch.randn(tx.shape, device=x.device, generator=gen),
    ) * math.sqrt(0.5 * n0)
    y = tx + noise
    out = model.oma(p, y[..., :r], y[..., r:])
    sh_unrot = v.rotate(out["s_hat"], inverse=True)
    zk = unpack_flex(sh_unrot, amp_rx, meta)
    snr = out["est_snr_db"].reshape(b, -1).mean(1)
    return fc.swin_decode_320(model.encoder, model.decoder,
                              torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype)), snr)


def nonlinear_pa_genie(model, x: torch.Tensor, pa_family: str, ibo: float, snr_db: float, gen: torch.Generator):
    """Privileged Nonlinear + Gain Genie for N7: knows exact radial PA law f(u) and inverts radial phase + MMSE envelope."""
    b = len(x)
    nom = x.new_full((b,), float(snr_db))
    z = fc.swin_encode_320(model.encoder, model.decoder, x, nom, 32)
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=x.device)
    s, amp, grid = om.pack_kch_to_frames(z.index_select(1, ids), 32, 4, False)
    p = v.pilots(False, 4, x.device).expand(len(s), -1, -1)
    tx = torch.cat([p, s], -1)
    clean_pa = tx * pa_gain_v32(tx.abs().square(), pa_family, ibo)
    n0 = 10.0 ** (-snr_db / 10.0)
    noise = torch.complex(
        torch.randn(tx.shape, device=x.device, generator=gen),
        torch.randn(tx.shape, device=x.device, generator=gen),
    ) * math.sqrt(0.5 * n0)
    yd = (clean_pa + noise)[..., 4:]
    # Exact minimum-MSE tabular Bayes estimator E[S | Y = y] over 128-point Gauss-Laguerre radial grid x 64 azimuth angles
    u_nodes, u_weights = roots_laguerre(64)
    r_nodes = torch.as_tensor(np.sqrt(u_nodes), dtype=torch.float32, device=x.device)  # [64]
    w_rad = torch.as_tensor(u_weights, dtype=torch.float32, device=x.device)          # [64]
    f_rad = pa_gain_v32(r_nodes.square(), pa_family, ibo).to(torch.complex64)         # [64]
    out_r = r_nodes * f_rad.abs()                                                     # [64]
    # For S = r e^{j theta} ~ CN(0,1), Y | S ~ CN(r f(r^2) e^{j theta}, n0):
    # Integrating azimuth analytically via modified Bessel I1/I0:
    # E[S | Y=y] = (y / |y|) * E_r[ r * e^{-j arg f(r^2)} * I1(2 |y| |r f| / n0) * exp(-|r f|^2 / n0) ]
    #              / E_r[ I0(2 |y| |r f| / n0) * exp(-|r f|^2 / n0) ]
    y_abs = yd.abs()                                                                  # [Nf, 16, 252]
    y_dir = yd / y_abs.clamp_min(1e-8)
    arg_bessel = (2.0 * y_abs[..., None] * out_r / n0).clamp_max(80.0)                # [Nf, 16, 252, 64]
    # Use exponentially scaled i0e, i1e so large arguments never overflow!
    # i0(z) * exp(-a) = i0e(z) * exp(z - a)
    log_w = torch.log(w_rad.clamp_min(1e-30)) + arg_bessel - (out_r.square() / n0)
    log_w = log_w - log_w.max(dim=-1, keepdim=True).values
    wt = torch.exp(log_w)
    num = (wt * torch.special.i1e(arg_bessel) * r_nodes * torch.conj(f_rad / f_rad.abs().clamp_min(1e-8))).sum(-1)
    den = (wt * torch.special.i0e(arg_bessel)).sum(-1).clamp_min(1e-12)
    sh = y_dir * (num / den)
    zk, _ = om.unpack_frames_to_kch(sh, torch.zeros_like(sh.real), amp, grid)
    return fc.swin_decode_320(model.encoder, model.decoder,
                              torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype)), nom)
