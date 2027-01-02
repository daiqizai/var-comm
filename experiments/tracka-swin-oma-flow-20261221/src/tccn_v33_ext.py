"""V3.3 IEEE TCCN revision extension module (additive; zero edits to SHA-pinned V3.1/V3.2 files).

Implements the two priority experimental packages from TCCN_revision_plan.md:
  - Experiment A (Section V-A & V-C):
      Unscrambled Hua-inspired subband ICL 1-ring vs. 2-ring (2+2) vs. 4-ring 2D Chu comparison
      (plus existing 1-ring ZC and frame-normalized Gaussian controls), recording both image
      reconstruction quality and pre-decoder normalized symbol MSE across C1..C5, the PA knee
      sharpness continuum (Saleh, Rapp p=1/2/4, SoftLimiter w/ AM/PM, pure AM/AM HardClip),
      external datasets, and zero-shot 16-subcarrier OFDM PA / OFDM I/Q waveforms.
  - Experiment B (Section V-B):
      Causal gate intervention on frozen 3-seed `v31_chuco4ring_wlda` checkpoints (no retraining,
      perceptual head disabled), overriding `gate` immediately after gate evaluation and before
      subband smoothing (`adaptive`, `g=0`, `g=1`, single validation-selected global scalar `g*`,
      plus smoothing-locked branch-isolation controls `adaptive_nosmooth` and `g0_nosmooth`),
      evaluated on C1..C5, IRR 12..36 dB, and a paired 10 dB 2x2 {TX PA} x {RX I/Q} compound test.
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
import wlda_v32_ext as v32

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
SEEDS_TRAIN = list(v32.SEEDS_TRAIN)

# Experiment A: 2 new provenance-matched 3-seed unscrambled Hua-inspired subband ICL arms
V33_CHU1_RAW_ICL = "v33_rawchu1ring_huaicl"
V33_CHU2_RAW_ICL = "v33_rawchu2ring_huaicl"

NEW_ARMS_V33 = (
    V33_CHU1_RAW_ICL,
    V33_CHU2_RAW_ICL,
)

PILOT_MODE_V33 = {
    **v32.PILOT_MODE,
    V33_CHU1_RAW_ICL: "chu1",
    V33_CHU2_RAW_ICL: "chu2",
}

UNSCRAMBLED_ARMS_V33 = set(v32.UNSCRAMBLED_ARMS) | {
    V33_CHU1_RAW_ICL,
    V33_CHU2_RAW_ICL,
}

ICL_ARMS_V33 = set(v32.ICL_ARMS) | {
    V33_CHU1_RAW_ICL,
    V33_CHU2_RAW_ICL,
}

GATE_POLICIES = (
    "adaptive",
    "g0",
    "g1",
    "gval",
    "adaptive_nosmooth",
    "g0_nosmooth",
)


def chu2_radii() -> tuple[float, float]:
    """2+2 two-ring radii proportionally normalized from (0.55, 1.30) to a^2 + b^2 = 2 (total power 4)."""
    base = np.array([0.55, 1.30], dtype=np.float64)
    scale = math.sqrt(2.0 / float(np.sum(base * base)))
    scaled = base * scale
    return float(scaled[0]), float(scaled[1])


def chu2_row_r4() -> np.ndarray:
    """R=4 conjugate-orthogonal 2+2 row (a, j*a, b, j*b) with sum |p|^2 = 4 and sum p^2 = 0."""
    a, b = chu2_radii()
    return np.array([a, 1j * a, b, 1j * b], dtype=np.complex128)


@functools.lru_cache(None)
def pilots_v33(mode: str, r: int, device: torch.device) -> torch.Tensor:
    """Extend V3.2 pilot banks with 2+2 two-ring 2D Chu (`chu2`) across R in {1, 2, 4, 8}."""
    if mode == "chu2":
        if r not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported pilot budget r={r}")
        b_idx = np.arange(16)[:, None]
        c_chu = np.exp(-1j * math.pi * (b_idx ** 2) / 16.0)
        row2 = chu2_row_r4()
        row_r = {
            1: np.array([1.0], dtype=np.complex128),
            2: np.array([1.0, 1j], dtype=np.complex128),
            4: row2,
            8: np.r_[row2, row2 * np.exp(0.25j * math.pi)],
        }[r]
        return torch.as_tensor(c_chu * row_r, dtype=torch.complex64, device=device)
    return v32.pilots_v32(mode, r, device)


def pilot_v33_diagnostics() -> dict:
    """Waveform, Gram conditioning, peak power, and nonlinear radial-PA conjugate leakage diagnostics."""
    from scipy.integrate import quad

    pa_fams = ("Saleh", "Rapp_p1", "Rapp", "Rapp_p4", "SoftLimiter", "HardClipAM")
    u_hinge = 0.85 * (10.0 ** 0.1)
    u_clip = 10.0 ** 0.1

    def exact_h_star(fam: str) -> complex:
        intervals = (
            [(0.0, u_hinge), (u_hinge, u_clip), (u_clip, np.inf)]
            if fam in ("SoftLimiter", "HardClipAM")
            else [(0.0, np.inf)]
        )
        re_sum, im_sum = 0.0, 0.0
        for lo_u, hi_u in intervals:
            re_seg, _ = quad(
                lambda u: float(np.real(u * v32.pa_gain_v32(np.array([u]), fam, 1.0)[0]) * math.exp(-u)),
                lo_u,
                hi_u,
                limit=200,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            im_seg, _ = quad(
                lambda u: float(np.imag(u * v32.pa_gain_v32(np.array([u]), fam, 1.0)[0]) * math.exp(-u)),
                lo_u,
                hi_u,
                limit=200,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            re_sum += re_seg
            im_sum += im_seg
        return complex(re_sum, im_sum)

    h_star_map = {fam: exact_h_star(fam) for fam in pa_fams}
    rows = {}
    for mode in ("chu1", "chu2", "chu4", "zc1", "rand4", "ramp4"):
        p = pilots_v33(mode, 4, torch.device("cpu"))
        p64 = p.to(torch.complex128)
        t = torch.fft.ifft(p64, dim=0, norm="ortho")
        pwr_t = t.abs().square()
        col_papr = float(10.0 * torch.log10((pwr_t / pwr_t.mean(0, keepdim=True)).max()))
        g_energy = p64.abs().square().sum(-1)
        q_conj = p64.conj().square().sum(-1).abs()
        ratio = float((q_conj / g_energy).max())
        kappa = float((1.0 + ratio) / max(1.0 - ratio, 1e-12))
        pa_t = t * v32.pa_gain_v32(t.abs().square(), "Rapp", 1.0)
        pa_f = p64 * v32.pa_gain_v32(p64.abs().square(), "Rapp", 1.0)
        comm_err = float((torch.fft.fft(pa_t, dim=0, norm="ortho") - pa_f).abs().max())

        p_np = p64.numpy()
        u_p = np.abs(p_np) ** 2  # [16, 4]
        pa_leak = {}
        pa_bias_sq = {}
        for fam in pa_fams:
            h_star = h_star_map[fam]
            fu_p = v32.pa_gain_v32(u_p, fam, 1.0)
            h_ls = np.mean(u_p * fu_p, axis=-1)
            h_conj_apparent = np.mean((p_np ** 2) * fu_p, axis=-1)
            pa_bias_sq[fam] = float(np.max(np.abs(h_ls - h_star) ** 2))
            pa_leak[fam] = float(np.max(np.abs(h_conj_apparent)))

        rows[mode] = dict(
            subband_energy=float(g_energy.mean()),
            min_symbol_power=float(p64.abs().square().min()),
            peak_symbol_power=float(p64.abs().square().max()),
            row_powers_subband0=[float(x) for x in p64[0].abs().square().tolist()],
            max_column_papr_db=col_papr,
            max_gram_ratio=ratio,
            gram_condition_kappa=kappa,
            ifft_modulus_diff=float((t.abs() - p64.abs()).abs().max()),
            rapp_commutation_error=comm_err,
            pa_ibo1_bias_sq=pa_bias_sq,
            pa_ibo1_pseudo_conj_abs=pa_leak,
        )
    return rows


def wl_anchor_intervene(
    p: torch.Tensor,
    yp: torch.Tensor,
    yd: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    gate_policy: str = "adaptive",
    const_g: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Exact non-legacy V3.1 WL-DA anchor with causal gate intervention right after gate evaluation.

    When `gate_policy == "adaptive"`, reproduces `wlda_bussgang_v3.wl_anchor(..., legacy=False)` identically.
    """
    if gate_policy not in GATE_POLICIES:
        raise ValueError(f"Unknown gate_policy: {gate_policy}")
    r = p.shape[-1]
    g = p.abs().square().sum(-1).clamp_min(1e-6)
    q = p.conj().square().sum(-1)
    z = (p.conj() * yp).sum(-1)
    ls = z / g
    res1 = (yp - ls[..., None] * p).abs().square().sum(-1)
    if r == 1:
        d2 = ls[:, 2:] - 2 * ls[:, 1:-1] + ls[:, :-2]
        n1 = d2.abs().square().mean(-1, True) / 6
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
    gate_raw = ((eta.abs() - low) / (high - low)).clamp(0, 1)

    # Causal intervention point: immediately after gate computation, prior to smoothing and WL synthesis
    if gate_policy in ("adaptive", "adaptive_nosmooth"):
        gate = gate_raw
    elif gate_policy in ("g0", "g0_nosmooth"):
        gate = torch.zeros_like(gate_raw)
    elif gate_policy == "g1":
        gate = torch.ones_like(gate_raw)
    elif gate_policy == "gval":
        gate = torch.full_like(gate_raw, float(const_g)).clamp(0.0, 1.0)
    else:
        raise AssertionError(gate_policy)

    if gate_policy in ("adaptive_nosmooth", "g0_nosmooth"):
        blend = torch.zeros_like(gate)
    else:
        blend = (1 - gate) * v.smoothstep((rho - 0.35) / 0.30)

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
    coh = (ea.abs() / c.abs().mean(-1, True).clamp_min(1e-6)).clamp(0, 1)
    b = gate * (coh * ea * unit + (1 - coh) * 0.5 * c * unit.conj()) / amp
    aa, bb = a.abs().square(), b.abs().square()
    determinant = ((aa + bb + n0).square() - 4 * aa * bb).clamp_min(1e-5)
    w1 = a.conj() * (aa - bb + n0) / determinant
    w2 = -b * (aa - bb - n0) / determinant
    err_wl = ((aa + bb + n0) * n0 / determinant).clamp(1e-4, 1.5)
    err_eff = torch.lerp(err, err_wl, gate)
    ratio = ((1 - err_eff).clamp_min(1e-4) / err_eff.clamp_min(1e-4)).mean(-1, True)
    snr = (10 * torch.log10(ratio)).flatten().clamp(-2, 18)
    ds = gate[..., None] * (w1[..., None] * yd + w2[..., None] * yd.conj() - lin)
    return dict(
        s_anchor=lin + ds,
        s_lmmse_adaptive=lin,
        ds_wl_raw=ds,
        h=h,
        err=err_eff,
        n0_wl=n2,
        eta=eta.abs(),
        gate=gate,
        gate_raw=gate_raw,
        snr=snr,
        mag=mag,
        rho=rho,
        blend=blend,
    )


def forward_oma_intervene(
    oma: v.FastWLDABussgangFrontendV3,
    p_sb: torch.Tensor,
    yp_sb: torch.Tensor,
    yd_sb: torch.Tensor,
    gate_policy: str = "adaptive",
    const_g: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Run frozen `FastWLDABussgangFrontendV3` (`legacy=False`) with `wl_anchor_intervene`."""
    if getattr(oma, "legacy", False):
        raise ValueError("forward_oma_intervene requires non-legacy V3.1 frontend")
    p, y, d = p_sb, yp_sb, yd_sb
    f, _, r = p.shape
    a = wl_anchor_intervene(p, y, d, oma.tau[0], oma.tau[1], gate_policy=gate_policy, const_g=const_g)
    h, err, mag = a["h"], a["err"], a["mag"]
    m2 = mag.square()
    m2_sb = m2.mean(-1)
    tail = (m2 / (1 + m2 / 9)).square().mean(-1) / (m2_sb.square() + 1e-5)

    def expand(x):
        return x.unsqueeze(-1).expand_as(p.real)

    tokens = torch.stack(
        [
            p.real,
            p.imag,
            y.real,
            y.imag,
            p.abs(),
            expand(h.real),
            expand(h.imag),
            expand(err),
            expand(a["gate"]),
            expand(tail),
            expand(m2_sb),
        ],
        -1,
    )
    emb = oma.in_proj(tokens) + oma.position[:, :, :r]
    sb = oma.op_tr(emb.flatten(1, 2)).reshape(f, 16, r, 128).mean(2)
    glob = sb.mean(1)
    op = oma.summary(sb.reshape(f, 8, 2, 128).mean(2))
    context = sb + glob[:, None]
    coef = oma.poly(context).float()
    c1, c3, c5 = torch.complex(coef[..., ::2], coef[..., 1::2]).split(1, -1)
    s = a["s_anchor"]
    radius = s.abs()
    poly = (c1 + radius * (c3 + radius * c5)) * s
    ds = a["ds_wl_raw"]
    feat = torch.stack(
        [
            s.real,
            s.imag,
            radius,
            d.real,
            d.imag,
            mag,
            ds.real,
            ds.imag,
            err[..., None].expand_as(mag),
            tail[..., None].expand_as(mag),
        ],
        -1,
    )
    extra = oma.reduce(context).unsqueeze(2).expand(-1, -1, d.shape[-1], -1)
    re, im, logit = oma.residual(torch.cat([feat, extra], -1)).float().unbind(-1)
    delta = poly + logit.sigmoid() * torch.complex(re.tanh(), im.tanh())
    unc = oma.unc(feat.detach()).squeeze(-1).float()
    sigma = (err.detach().sqrt()[..., None] * F.softplus(unc + 0.55)).clamp(0.02, 1.5)
    return dict(
        s_hat=s + delta,
        s_anchor=s,
        sigma_sym=sigma,
        sigma_ch=sigma.square().mean((1, 2)).sqrt(),
        c_sb=sb,
        c_global=glob,
        c_op=op,
        est_snr_db=a["snr"],
        eta_da_abs=a["eta"].flatten(),
        g_wl=a["gate"].flatten(),
        g_wl_raw=a["gate_raw"].flatten(),
        smoothing=a["blend"].flatten(),
    )


def build_v33(arm: str, seed_idx: int, cal: dict, device: torch.device):
    """Instantiate V3.3 unscrambled subband ICL 1-ring or 2-ring 2D Chu arm with V3.2-matched seeding."""
    if arm not in NEW_ARMS_V33:
        raise ValueError(f"Unknown V3.3 arm: {arm}")
    seed = SEEDS_TRAIN[seed_idx]
    pmode = PILOT_MODE_V33[arm]
    m = om.build_seeded_codec(
        seed,
        "hua_icl_zc",
        use_flow=False,
        device=device,
        flow_guidance="direct_refiner",
        fixed_zc_probes=False,
    )
    m.variant = arm
    m.pilot_mode = pmode
    m.unscrambled = True
    m.gaussian = False
    return m


def forward_v33(
    model,
    x: torch.Tensor,
    channel,
    nominal,
    k: int = 32,
    r: int = 4,
    gate_policy: str | None = None,
    const_g: float = 0.0,
):
    """Unified forward pass for V3.1/V3.2/V3.3 models + optional WL-DA causal gate intervention.

    Records pre-decoder normalized symbol MSE per image (`sym_mse_img`) and pilot LS statistics.
    """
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
        p = pilots_v33(pmode, r, x.device).expand(len(s), -1, -1)
    else:
        ramp = getattr(model, "ramp", False)
        p = v.pilots(model.fixed_zc_probes, r, x.device, ramp).expand(len(s), -1, -1)

    y = channel(torch.cat([p, s], -1))
    yp, yd = y[..., :r], y[..., r:]
    args = p, yp, yd
    if hasattr(model, "icl_eq"):
        if gate_policy is not None:
            raise ValueError("gate_policy cannot be applied to an ICL receiver")
        sh, sigma, snr = model.icl_eq(*args)
        out = dict(s_hat=sh, sigma_sym=sigma, est_snr_db=snr, sigma_ch=sigma.mean((1, 2)))
    else:
        if gate_policy is not None:
            out = forward_oma_intervene(model.oma, p, yp, yd, gate_policy=gate_policy, const_g=const_g)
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
    else:
        out["sym_mse_img"] = (sh - s).abs().square().mean((1, 2)).reshape(b, -1).mean(1)
        g_p = p.abs().square().sum(-1).clamp_min(1e-6)
        ls_mean = ((p.conj() * yp).sum(-1) / g_p).reshape(b, -1).mean(1)
        out["pilot_ls_phase_rad"] = torch.angle(ls_mean)
        out["pilot_ls_amp"] = ls_mean.abs()

    zk, _ = (om.unpack_frames_to_kch if raw else v.unpack)(sh, sigma, amp, grid)
    snr = out["est_snr_db"].reshape(b, -1).mean(1)
    z0 = torch.zeros_like(z).index_copy(1, ids, zk.to(z.dtype))
    return fc.swin_decode_320(model.encoder, model.decoder, z0, snr), out


def fit_v33(
    m,
    name: str,
    path: Path,
    seed: int,
    steps: int,
    train_data,
    cal: dict,
    device: torch.device,
    extra: dict | None = None,
):
    """Exact 2,200-step Stage-1A training schedule matching `wlda_v32_ext.fit_v32`."""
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
    start = time.monotonic()
    history = []
    print("Training V3.3", name, seed, steps, f"pilot_mode={PILOT_MODE_V33[name]}", flush=True)
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_data), size=16)
        x = torch.from_numpy(np.array(train_data[idx])).to(device, dtype=torch.float32).div_(255.0)
        k = int(rng.choice([32, 64, 96], p=[0.52, 0.24, 0.24]))
        r = int(rng.choice([1, 2, 4, 8], p=[0.08, 0.12, 0.68, 0.12]))
        true = torch.empty(16, device=device).uniform_(0.2, 18.5)
        nom = torch.where(
            torch.rand(16, device=device) < 0.25,
            torch.empty(16, device=device).uniform_(4.0, 15.0),
            true,
        )
        snr = true.repeat_interleave(k // 32)

        def channel(tx):
            return om.apply_meta_training_random_operator_v2(tx, snr)[0]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, audit = forward_v33(m, x, channel, nom, k, r)
            mse = F.mse_loss(rec, x)
            w = 0.12 * max(0.0, 1.0 - step / 704.0)
            loss = mse + w * audit["sym_loss"] + 0.06 * audit["unc_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, 10) or step % 200 == 0 or step == steps:
            row = dict(
                step=step,
                k=k,
                r=r,
                mse=mse.item(),
                loss=loss.item(),
                elapsed_s=round(time.monotonic() - start, 2),
            )
            history.append(row)
            print(name, row, flush=True)
    meta = dict(
        name=name,
        seed=seed,
        steps=steps,
        batch_size=16,
        calibration=cal,
        history=history,
        code_sha256=v.sha(__file__),
        pilot_floats=0,
        train_size=len(train_data),
        pilot_mode=PILOT_MODE_V33[name],
        unscrambled=True,
        ofdm_pa=False,
        broad_irr=False,
        warmup_sym_steps=704,
    )
    meta.update(extra or {})
    om.save_verified_ckpt(m, path, head_only=False, use_fp16=False, meta=meta)
    om.load_verified_ckpt(m, path, device, expected_head_only=False)
    return meta


# --- Experiment B: Same-SNR (10 dB) 2x2 {TX PA} x {RX I/Q} Compound Impairment Suite ---

COMPOUND_10DB_CONDS = (
    "Comp10_Clean",
    "Comp10_PA",
    "Comp10_IQ",
    "Comp10_PA_IQ",
    "Comp10Jit_Clean",
    "Comp10Jit_PA",
    "Comp10Jit_IQ",
    "Comp10Jit_PA_IQ",
)


def iq_mixer_coefficients(irr_db: float | None = None) -> tuple[complex, complex]:
    """Normalized wide-linear I/Q mixer coefficients matching C4 (`eps=0.22, dphi=14 deg`, IRR=11.98 dB)."""
    a = math.radians(7.0)
    mu = complex(math.cos(a), 0.22 * math.sin(a))
    nu = complex(0.22 * math.cos(a), -math.sin(a))
    if irr_db is not None:
        nu *= abs(mu) / abs(nu) * (10.0 ** (-irr_db / 20.0))
    nrm = math.hypot(abs(mu), abs(nu))
    return mu / nrm, nu / nrm


def compound_10db_channel(tx: torch.Tensor, cond: str, gen: torch.Generator) -> torch.Tensor:
    """Paired 10 dB (true_snr = nominal_snr = 10 dB) 2x2 {TX PA} x {RX I/Q} cascade:

      TX Rapp PA (p=2, IBO=1 dB) -> Channel (flat identity or 20-deg subband phase) -> RX I/Q -> 10 dB AWGN.

    Draws `theta` and `noise` in identical order across all 8 conditions so every cell in the 2x2
    factorial observes identical noise (and identical subband phase in `Comp10Jit_*`) per image/draw.
    """
    if cond not in COMPOUND_10DB_CONDS:
        raise ValueError(f"Unknown compound condition: {cond}")
    assert tx.shape[1:] == (16, 256)
    pwr = tx.abs().square().mean(dim=(1, 2))
    assert float((pwr - 1.0).abs().max().item()) < 1e-5, f"TX unit power violated: {pwr}"

    has_jitter = cond.startswith("Comp10Jit_")
    suffix = cond.split("_", 1)[1]  # Clean, PA, IQ, or PA_IQ
    use_pa = suffix in ("PA", "PA_IQ")
    use_iq = suffix in ("IQ", "PA_IQ")

    theta = torch.randn((len(tx), 16, 1), device=tx.device, generator=gen) * math.radians(20.0)
    std_g = math.sqrt(0.5 * (10.0 ** (-10.0 / 10.0)))  # 10 dB -> N0 = 0.1
    w = torch.complex(
        torch.randn(tx.shape, device=tx.device, generator=gen) * std_g,
        torch.randn(tx.shape, device=tx.device, generator=gen) * std_g,
    )

    z = tx
    if use_pa:
        z = z * v32.pa_gain_v32(z.abs().square(), "Rapp", 1.0)
    if has_jitter:
        z = torch.exp(1j * theta) * z
    if use_iq:
        mu, nu = iq_mixer_coefficients(None)
        z = mu * z + nu * z.conj()
    return z + w
