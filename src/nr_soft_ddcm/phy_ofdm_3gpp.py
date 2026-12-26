"""Paired block fading and subcarrier-resolved TR 38.901 OFDM simulations."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor


def qpsk(bits):
    return (1 - 2 * bits.astype(np.float32)) / math.sqrt(2)


def fade(symbols, snr, rng):
    """Interleaved I/Q components with coherent phase correction, as in the RV0 slot."""
    hr, hi = rng.standard_normal(4), rng.standard_normal(4)
    h = np.maximum(1e-4, np.sqrt(0.5 * (hr**2 + hi**2))).astype(np.float32)
    gain = np.repeat(h[np.arange(symbols.size // 2) % 4], 2)
    variance = 0.5 * 10 ** (-snr / 10)
    noise = rng.normal(0, math.sqrt(variance), size=symbols.size).astype(np.float32)
    return gain * symbols + noise, gain, variance


def demap(y, gain, variance):
    return np.clip(2 * (gain / math.sqrt(2)) * y / variance, -45, 45)


def rayleigh_qpsk(coded_bits, snr_db, seed):
    """Interleave IQ pairs over four independent subbands, paired by seed and image."""
    if coded_bits.ndim != 2 or coded_bits.shape[1] % 2:
        raise ValueError("Expected a batch of even-length bit streams")
    return np.stack(
        [
            demap(*fade(qpsk(bits), snr_db, np.random.default_rng(seed * 10007 + i * 131)))
            for i, bits in enumerate(coded_bits)
        ]
    )


def rayleigh_16qam(coded_bits, snr_db, seed):
    """Four-subband 16-QAM slot with coherent, exact soft demapping."""
    const, labels = build_3gpp_qam_constellation(4)
    symbols = modulate_bits_to_qam(coded_bits, 4, const)
    y, h = np.empty_like(symbols), np.empty_like(symbols)
    n = symbols.shape[1]
    n0 = 10.0 ** (-snr_db / 10)
    sigma = math.sqrt(n0 / 2)
    for i in range(len(symbols)):
        rng = np.random.default_rng(seed * 10007 + i * 131)
        taps = (rng.standard_normal(4) + 1j * rng.standard_normal(4)) / math.sqrt(2)
        h[i] = taps[np.arange(n) % 4]
        noise = rng.normal(0, sigma, n) + 1j * rng.normal(0, sigma, n)
        y[i] = h[i] * symbols[i] + noise.astype(np.complex64)
    return demap_heteroscedastic_logsumexp_llrs(y, h, n0, 0.0, 4, const, labels)


def build_3gpp_qam_constellation(mod_order_q: int) -> tuple[np.ndarray, np.ndarray]:
    """3GPP TS 38.211 Gray-mapped QPSK (q=2) or 16-QAM (q=4) unit-average-energy constellation."""
    if mod_order_q not in (2, 4):
        raise ValueError("Expected 2 or 4 bits per symbol")
    bits = (
        (np.arange(1 << mod_order_q)[:, None] >> np.arange(mod_order_q - 1, -1, -1)) & 1
    ).astype(np.uint8)
    a = 1.0 - 2.0 * bits.astype(np.float64)
    re, im = a[:, 0].copy(), a[:, 1].copy()
    if mod_order_q == 4:
        re = re * (2.0 - a[:, 2])
        im = im * (2.0 - a[:, 3])
    norm = math.sqrt(2.0 if mod_order_q == 2 else 10.0)
    const = ((re + 1j * im) / norm).astype(np.complex64)
    return const, bits


def modulate_bits_to_qam(coded_bits: np.ndarray, mod_order_q: int, const: np.ndarray) -> np.ndarray:
    B_sz, E = coded_bits.shape
    assert E % mod_order_q == 0
    weights = (1 << np.arange(mod_order_q - 1, -1, -1)).astype(np.int32)
    idx = coded_bits.reshape(B_sz, E // mod_order_q, mod_order_q) @ weights
    return const[idx]  # [B, N_sym] complex64


def demap_heteroscedastic_logsumexp_llrs(
    y_rx: np.ndarray,  # [B, N_sym] or [B, N_sym, Nr] complex64
    h_hat: np.ndarray,  # [B, N_sym] or [B, N_sym, Nr] complex64
    n0_scalar: float,
    sigma_ce2: np.ndarray
    | float,  # [B, N_sym] or scalar channel estimation error variance per Rx antenna
    mod_order_q: int,
    const: np.ndarray,
    bit_labels: np.ndarray,
) -> np.ndarray:
    """Exact pre-equalization log-sum-exp bit LLR demapper (positive LLR = bit 0) under h = h_hat + e:
    d(x) = sum_{r=1..Nr} [ |y_r - h_hat_r * x|^2 / (N0 + sigma_e^2 * |x|^2) + log(N0 + sigma_e^2 * |x|^2) ]
    """
    if y_rx.ndim == 2:
        y_rx = y_rx[:, :, None]
        h_hat = h_hat[:, :, None]
    B_sz, N_sym, Nr = y_rx.shape
    x_cand = const[None, None, None, :]  # [1, 1, 1, M_c]
    x_pow = (np.abs(x_cand) ** 2).astype(np.float64)

    if isinstance(sigma_ce2, np.ndarray):
        sce = sigma_ce2[:, :, None, None].astype(np.float64)
    else:
        sce = float(sigma_ce2)
    v_eff = np.maximum(1e-7, float(n0_scalar) + sce * x_pow)  # [B or 1, N_sym or 1, 1, M_c]

    diff_sq = (
        np.abs(
            y_rx[:, :, :, None].astype(np.complex128)
            - h_hat[:, :, :, None].astype(np.complex128) * x_cand
        )
        ** 2
    )
    d_metric = np.sum(diff_sq / v_eff + np.log(v_eff), axis=2)  # [B, N_sym, M_c]

    # Numerically stable log-sum-exp over -d_metric for bit=0 minus bit=1
    neg_d = -d_metric
    llrs = np.empty((B_sz, N_sym, mod_order_q), dtype=np.float32)
    for b_pos in range(mod_order_q):
        m0 = bit_labels[:, b_pos] == 0
        m1 = ~m0
        nd0 = neg_d[:, :, m0]
        nd1 = neg_d[:, :, m1]
        mx0 = nd0.max(axis=-1, keepdims=True)
        mx1 = nd1.max(axis=-1, keepdims=True)
        lse0 = mx0.squeeze(-1) + np.log(np.sum(np.exp(nd0 - mx0), axis=-1))
        lse1 = mx1.squeeze(-1) + np.log(np.sum(np.exp(nd1 - mx1), axis=-1))
        llrs[:, :, b_pos] = np.clip(lse0 - lse1, -45.0, 45.0).astype(np.float32)
    return llrs.reshape(B_sz, N_sym * mod_order_q)


TDL_C_3GPP = [
    (0.0000, -4.4),
    (0.2099, -1.2),
    (0.2219, -3.5),
    (0.2329, -5.2),
    (0.2176, -2.5),
    (0.6366, 0.0),
    (0.6448, -2.2),
    (0.6560, -3.9),
    (0.6584, -7.4),
    (0.7935, -7.1),
    (0.8213, -10.7),
    (0.9336, -11.1),
    (1.2285, -5.1),
    (1.3083, -6.8),
    (2.1704, -8.7),
    (2.7105, -13.2),
    (4.2589, -13.9),
    (4.6003, -13.9),
    (5.4902, -15.8),
    (5.6077, -17.1),
    (6.3065, -16.0),
    (6.6374, -15.7),
    (7.0427, -21.6),
    (8.6523, -22.8),
]

TDL_A_3GPP = [
    (0.0000, -13.4),
    (0.3819, 0.0),
    (0.4025, -2.2),
    (0.5868, -4.0),
    (0.4610, -6.0),
    (0.5375, -8.2),
    (0.6708, -9.9),
    (0.5750, -10.5),
    (0.7618, -7.5),
    (1.5375, -15.9),
    (1.8978, -6.6),
    (2.2242, -16.7),
    (2.1718, -12.4),
    (2.4942, -15.2),
    (2.5119, -10.8),
    (3.0582, -11.3),
    (4.0810, -12.7),
    (4.4579, -16.2),
    (4.5695, -18.3),
    (4.7966, -18.9),
    (5.0066, -16.6),
    (5.3043, -19.9),
    (9.6586, -29.7),
]

TDL_D_3GPP_NLOS = [
    (0.0000, -18.8),
    (0.0350, -18.8),
    (0.6120, -21.0),
    (1.3630, -22.8),
    (1.4050, -17.9),
    (1.8040, -20.1),
    (2.5960, -21.9),
    (1.7750, -22.9),
    (4.0420, -27.8),
    (7.9370, -23.6),
    (9.4240, -24.8),
    (9.7080, -30.0),
    (12.5250, -27.7),
]


def _toeplitz_sqrt_corr(n_ant: int, rho: float, device: torch.device) -> Tensor:
    if n_ant <= 1 or abs(rho) < 1e-6:
        return torch.eye(n_ant, device=device, dtype=torch.complex64)
    idx = torch.arange(n_ant, device=device, dtype=torch.float32)
    r_mat = (float(rho) ** (idx[:, None] - idx[None, :]).abs()).clamp_min(0.0)
    eigvals, eigvecs = torch.linalg.eigh(r_mat)
    r_sqrt = eigvecs @ torch.diag(torch.sqrt(eigvals.clamp_min(1e-7))) @ eigvecs.T
    return r_sqrt.to(torch.complex64)


class Wideband3GPPNRChannel:
    """Subcarrier-resolved 3GPP TR 38.901 Wideband MIMO-OFDM Channel with flexible Nr, Rician K, and spatial correlation."""

    def __init__(
        self,
        nt: int = 4,
        nr: int = 4,
        n_prb: int = 16,
        n_sc_per_prb: int = 12,
        scs_hz: float = 30e3,
        fc_hz: float = 4.5e9,
        delay_spread_s: float = 300e-9,
        profile: str = "TDL-C",
        rician_k_db: float | None = None,
        spatial_corr_rho: float = 0.0,
        keyhole_rank: int | None = None,
        m_tot_syms: int = 14,
        subrays_per_tap: int = 8,
        device: str | torch.device = "cuda",
    ) -> None:
        self.nt = nt
        self.nr = nr
        self.n_prb = n_prb
        self.n_sc_prb = n_sc_per_prb
        self.n_sc_total = n_prb * n_sc_per_prb
        self.scs_hz = scs_hz
        self.fc_hz = fc_hz
        self.delay_spread_s = delay_spread_s
        self.profile = profile.upper()
        self.spatial_corr_rho = float(spatial_corr_rho)
        self.keyhole_rank = keyhole_rank
        self.m_tot = m_tot_syms
        self.subrays = subrays_per_tap
        self.device = torch.device(device)
        self.wavelength = 3.0e8 / fc_hz
        self.dt_sym_s = 1.0e-3 / 28.0  # 30 kHz SCS: 14 symbols = 0.5 ms -> T_sym = 35.71 us

        if self.profile == "TDL-C":
            table = TDL_C_3GPP
            default_k_db = None
        elif self.profile == "TDL-A":
            table = TDL_A_3GPP
            default_k_db = None
        elif self.profile == "TDL-D":
            table = TDL_D_3GPP_NLOS
            default_k_db = 13.3
        else:
            raise ValueError(f"Unsupported 3GPP TDL profile: {profile}")

        self.rician_k_db = default_k_db if rician_k_db is None else rician_k_db

        norm_delays = [t[0] for t in table]
        pow_db = [t[1] for t in table]
        self.num_taps = len(norm_delays)
        self.norm_delays = torch.tensor(norm_delays, device=self.device, dtype=torch.float32)
        p_lin = 10.0 ** (torch.tensor(pow_db, device=self.device, dtype=torch.float32) / 10.0)
        self.nlos_tap_powers = p_lin / p_lin.sum()

        sc_idx = (
            torch.arange(self.n_sc_total, device=self.device, dtype=torch.float32)
            - (self.n_sc_total - 1) / 2.0
        )
        self.sc_freqs_hz = sc_idx * self.scs_hz
        self.ant_tx = torch.arange(nt, device=self.device, dtype=torch.float32)
        self.ant_rx = torch.arange(nr, device=self.device, dtype=torch.float32)
        self.r_tx_sqrt = _toeplitz_sqrt_corr(nt, self.spatial_corr_rho, self.device)
        self.r_rx_sqrt = _toeplitz_sqrt_corr(nr, self.spatial_corr_rho, self.device)

    @staticmethod
    def _ula_steering(angles: Tensor, ant_idx: Tensor) -> Tensor:
        phase = math.pi * torch.sin(angles).unsqueeze(-1) * ant_idx
        return torch.polar(torch.ones_like(phase), phase)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        snr_db: float | Tensor,
        velocity_kmh: float | Tensor = 60.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Samples subcarrier-resolved wideband MIMO-OFDM channel `h_sc` of shape `(B, M_tot, N_prb, 12, Nr, Nt)`
        normalized so `E[|H_{m,p,c,r,t}|^2] == 1.0`.
        """
        B = batch_size
        Nt, Nr = self.nt, self.nr
        T_taps, M_sub = self.num_taps, self.subrays
        R = T_taps * M_sub
        dev = self.device

        snr_t = (
            torch.full((B,), float(snr_db), device=dev, dtype=torch.float32)
            if isinstance(snr_db, (int, float))
            else snr_db.to(device=dev, dtype=torch.float32)
        )
        vel_t = (
            torch.full((B,), float(velocity_kmh), device=dev, dtype=torch.float32)
            if isinstance(velocity_kmh, (int, float))
            else velocity_kmh.to(device=dev, dtype=torch.float32)
        )
        n0 = 10.0 ** (-snr_t / 10.0)

        base_delays = self.norm_delays[None, :, None] * self.delay_spread_s
        jitter = torch.randn((B, T_taps, M_sub), generator=generator, device=dev) * (
            0.03 * self.delay_spread_s
        )
        delays = (base_delays + jitter).clamp_min(0.0).reshape(B, R)

        p_nlos = (
            (self.nlos_tap_powers[None, :, None] / float(M_sub))
            .expand(B, T_taps, M_sub)
            .reshape(B, R)
            .clone()
        )

        c_aod = (torch.rand((B, T_taps, 1), generator=generator, device=dev) - 0.5) * (
            2.0 * math.radians(60.0)
        )
        c_aoa = (torch.rand((B, T_taps, 1), generator=generator, device=dev) - 0.5) * (
            2.0 * math.pi
        )
        aod = (
            c_aod
            + torch.randn((B, T_taps, M_sub), generator=generator, device=dev) * math.radians(5.0)
        ).reshape(B, R)
        aoa = (
            c_aoa
            + torch.randn((B, T_taps, M_sub), generator=generator, device=dev) * math.radians(12.0)
        ).reshape(B, R)

        heading = (torch.rand((B, 1), generator=generator, device=dev) - 0.5) * (2.0 * math.pi)
        f_max = (vel_t / 3.6) / self.wavelength
        doppler_hz = f_max[:, None] * torch.cos(aoa - heading)

        g_re = torch.randn((B, R), generator=generator, device=dev)
        g_im = torch.randn((B, R), generator=generator, device=dev)
        alpha0 = torch.complex(g_re, g_im) * torch.sqrt(p_nlos * 0.5)

        a_rx = self._ula_steering(aoa, self.ant_rx)  # (B, R, Nr)
        a_tx_h = self._ula_steering(aod, self.ant_tx).conj()  # (B, R, Nt)
        spatial = a_rx.unsqueeze(-1) * a_tx_h.unsqueeze(-2)  # (B, R, Nr, Nt)

        frame_times = torch.arange(self.m_tot, device=dev, dtype=torch.float32) * self.dt_sym_s
        ph_t = 2.0 * math.pi * doppler_hz.unsqueeze(1) * frame_times[None, :, None]  # (B, M, R)
        alpha_t = alpha0.unsqueeze(1) * torch.polar(torch.ones_like(ph_t), ph_t)
        ph_f = -2.0 * math.pi * self.sc_freqs_hz[None, :, None] * delays.unsqueeze(1)  # (B, F, R)
        f_sc = torch.polar(torch.ones_like(ph_f), ph_f)

        # Contract over R: (B, F, R) @ (B, R, M*Nr*Nt)
        ts = alpha_t.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1) * spatial.unsqueeze(
            2
        )  # (B, R, M, Nr, Nt)
        h_nlos_flat = torch.bmm(f_sc, ts.reshape(B, R, self.m_tot * Nr * Nt))
        h_sc = (
            h_nlos_flat.reshape(B, self.n_prb, self.n_sc_prb, self.m_tot, Nr, Nt)
            .permute(0, 3, 1, 2, 4, 5)
            .contiguous()
        )

        # Optional Kronecker spatial antenna correlation (preserving unit per-entry variance)
        if abs(self.spatial_corr_rho) > 1e-6:
            h_sc = torch.einsum("ij,bmpcjk,lk->bmpcil", self.r_rx_sqrt, h_sc, self.r_tx_sqrt.conj())

        # Optional Rician Specular LoS Rank-1 Component at tau = 0
        if self.rician_k_db is not None and math.isfinite(self.rician_k_db):
            k_lin = 10.0 ** (float(self.rician_k_db) / 10.0)
            w_los = math.sqrt(k_lin / (k_lin + 1.0))
            w_nlos = math.sqrt(1.0 / (k_lin + 1.0))
            los_aod = (torch.rand((B,), generator=generator, device=dev) - 0.5) * (
                2.0 * math.radians(60.0)
            )
            los_aoa = (torch.rand((B,), generator=generator, device=dev) - 0.5) * (2.0 * math.pi)
            los_ph0 = (torch.rand((B,), generator=generator, device=dev) - 0.5) * (2.0 * math.pi)
            los_fd = f_max * torch.cos(los_aoa - heading.squeeze(-1))
            ph_los_t = (
                los_ph0[:, None] + 2.0 * math.pi * los_fd[:, None] * frame_times[None, :]
            )  # (B, M)
            a_rx_los = self._ula_steering(los_aoa, self.ant_rx)  # (B, Nr)
            a_tx_los_h = self._ula_steering(los_aod, self.ant_tx).conj()  # (B, Nt)
            h_los_sp = a_rx_los.unsqueeze(-1) * a_tx_los_h.unsqueeze(-2)  # (B, Nr, Nt)
            h_los = (
                torch.polar(torch.ones_like(ph_los_t), ph_los_t)[:, :, None, None, None, None]
                * h_los_sp[:, None, None, None, :, :]
            )
            h_sc = w_los * h_los + w_nlos * h_sc

        # Optional exact keyhole rank collapse
        if self.keyhole_rank is not None and self.keyhole_rank < min(Nr, Nt):
            rk = int(self.keyhole_rank)
            u_kh = torch.complex(
                torch.randn((B, 1, 1, 1, Nr, rk), generator=generator, device=dev),
                torch.randn((B, 1, 1, 1, Nr, rk), generator=generator, device=dev),
            ) / math.sqrt(2.0)
            v_kh = torch.complex(
                torch.randn((B, 1, 1, 1, rk, Nt), generator=generator, device=dev),
                torch.randn((B, 1, 1, 1, rk, Nt), generator=generator, device=dev),
            ) / math.sqrt(2.0 * float(rk))
            # Modulate keyhole by the physical scalar multipath fading of entry (0, 0)
            fading_tf = h_sc[:, :, :, :, :1, :1]
            h_sc = fading_tf * torch.matmul(u_kh, v_kh)
            # Re-normalize average entry power to 1.0
            p_cur = h_sc.abs().square().mean(dim=(1, 2, 3, 4, 5), keepdim=True).clamp_min(1e-8)
            h_sc = h_sc * torch.rsqrt(p_cur)

        return {
            "h_sc": h_sc,  # (B, M_tot, N_prb, 12, Nr, Nt) - PRIVATE to air interface
            "snr_db": snr_t,  # (B,)
            "n0": n0,  # (B,)
            "dt_sym_s": self.dt_sym_s,
        }


# 3GPP TS 38.211 Section 7.4.1.1 Type-1 Comb-2 + FD-OCC Multi-Port DMRS & Air Interface


def build_nr_type1_dmrs_positions(
    m_tot: int = 14, config: str = "1+1", double_symbol: bool = False
) -> tuple[list[list[int]], list[int]]:
    w = 2 if double_symbol else 1
    if config == "pos0":
        starts = [2]
    elif config == "1+1":
        starts = [2, 11] if m_tot == 14 else [2, max(2 + w, (2 * m_tot) // 3)]
    elif config == "1+2":
        starts = [2, 6, 11] if m_tot == 14 else [1, m_tot // 2 - w // 2, m_tot - 2 - w]
    elif config == "1+3":
        starts = [1, 4, 8, 11] if m_tot == 14 else [1, m_tot // 3, (2 * m_tot) // 3, m_tot - 2 - w]
    else:
        raise ValueError(f"Unknown NR DMRS config={config}")

    pilot_blocks: list[list[int]] = []
    p_set: set[int] = set()
    for st in starts:
        blk = list(range(st, st + w))
        pilot_blocks.append(blk)
        p_set.update(blk)
    data_pos = [m for m in range(m_tot) if m not in p_set]
    return pilot_blocks, data_pos


def make_nr_type1_dmrs_grid(
    num_ports: int, n_prb: int, double_symbol: bool, device: torch.device
) -> Tensor:
    """Exact 3GPP TS 38.211 Table 7.4.1.1.2-1 Type-1 Comb-2 + FD-OCC DMRS `(P_ports, W_sym, N_prb, 12)`
    with unit total symbol energy per active RE across ports.
    """
    max_p = 8 if double_symbol else 4
    if num_ports > max_p:
        raise ValueError(f"NR Type-1 DMRS supports <= {max_p} ports, got {num_ports}")
    w_sym = 2 if double_symbol else 1
    grid = torch.zeros((num_ports, w_sym, n_prb, 12), device=device, dtype=torch.complex64)

    idx = torch.arange(n_prb * 6, device=device, dtype=torch.int64)
    h0 = ((idx * 1103515245 + 12345) >> 16) & 3
    h1 = ((idx * 214013 + 2531011) >> 16) & 3
    qpsk = torch.tensor(
        [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], device=device, dtype=torch.complex64
    ) / math.sqrt(2.0)
    base_comb0 = qpsk[h0].reshape(n_prb, 6)[:, [0, 0, 2, 2, 4, 4]]
    base_comb1 = qpsk[h1].reshape(n_prb, 6)[:, [1, 1, 3, 3, 5, 5]]

    ports_comb0 = [p for p in range(num_ports) if (p % 4) in (0, 1)]
    ports_comb1 = [p for p in range(num_ports) if (p % 4) in (2, 3)]
    n_active_combs = (1 if len(ports_comb0) > 0 else 0) + (1 if len(ports_comb1) > 0 else 0)
    comb_budget = 2.0 / float(n_active_combs)

    fd_occ_plus = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=device, dtype=torch.complex64)
    fd_occ_minus = torch.tensor(
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=device, dtype=torch.complex64
    )

    for p in range(num_ports):
        is_comb1 = (p % 4) in (2, 3)
        is_fd_minus = (p % 2) == 1
        is_td_minus = p >= 4
        n_same_comb = len(ports_comb1 if is_comb1 else ports_comb0)
        amp = math.sqrt(comb_budget / float(n_same_comb))
        base = base_comb1 if is_comb1 else base_comb0
        fd_w = fd_occ_minus if is_fd_minus else fd_occ_plus
        seq = amp * base * fd_w[None, :]
        sc_slice = slice(1, 12, 2) if is_comb1 else slice(0, 12, 2)
        grid[p, 0, :, sc_slice] = seq
        if w_sym == 2:
            grid[p, 1, :, sc_slice] = (-seq) if is_td_minus else seq
    return grid


def air_interface_nr_mimo(
    s_data_raw: Tensor,
    h_sc: Tensor,
    n0: Tensor,
    pilot_blocks: list[list[int]],
    data_pos: list[int],
    precoder_prb: Tensor | None = None,
    double_symbol_dmrs: bool = False,
    noise_full: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict:
    """Zero-Leak, Strict Whole-Frame Equal-Radiated-Energy 3GPP NR MIMO-OFDM Air Interface (`E_frame === 1.000000`).

    Args:
      `s_data_raw`:   `(B, S, M_data, N_prb, 12)` logical stream payload symbols (pre-precoder)
      `h_sc`:         `(B, M_tot, N_prb, 12, Nr, Nt)` PRIVATE physical subcarrier channel
      `n0`:           `(B,)` AWGN noise power per Rx antenna per RE
      `precoder_prb`: Optional `(B, M_tot, N_prb, Nt, S)` smooth PRB-level spatial precoder; defaults to isotropic `I_Nt / sqrt(S)`
    """
    s_rms = torch.sqrt(
        s_data_raw.abs().square().mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-8)
    )
    s_unit = s_data_raw / s_rms  # (B, S, M_data, N_prb, 12) with E[|s_unit|^2] == 1.0

    B, S, M_data, N_prb, N_sc = s_unit.shape
    _, M_tot, _, _, Nr, Nt = h_sc.shape
    dev = s_unit.device

    if precoder_prb is None:
        if S == Nt:
            eye_p = torch.eye(Nt, device=dev, dtype=torch.complex64) / math.sqrt(float(Nt))
            p_unit = eye_p[None, None, None].expand(B, M_tot, N_prb, Nt, S)
        else:
            # Open-loop cyclic delay / DFT spatial expansion for S < Nt (e.g., Rank-1 CDD or Rank-2 SM across 4 Tx ports)
            p_unit = make_openloop_cdd_precoder(B, M_tot, N_prb, Nt, S, dev)
    else:
        p_pow = (
            precoder_prb.abs()
            .square()
            .sum(dim=(-2, -1), keepdim=True)
            .mean(dim=(1, 2), keepdim=True)
            .clamp_min(1e-8)
        )
        p_unit = precoder_prb / torch.sqrt(p_pow)

    phi_dmrs = make_nr_type1_dmrs_grid(S, N_prb, double_symbol_dmrs, dev)  # (S, W, N_prb, 12)

    x_tx = torch.zeros((B, M_tot, N_prb, N_sc, Nt), device=dev, dtype=torch.complex64)
    for blk in pilot_blocks:
        idx_p = torch.tensor(blk, device=dev, dtype=torch.long)
        x_p = torch.einsum("bwpns,swpc->bwpcn", p_unit[:, idx_p], phi_dmrs)
        x_tx[:, idx_p] = x_p

    if M_data > 0:
        idx_d = torch.tensor(data_pos, device=dev, dtype=torch.long)
        x_d = torch.einsum("bmpns,bsmpc->bmpcn", p_unit[:, idx_d], s_unit)
        x_tx[:, idx_d] = x_d

    # STRICT whole-frame radiated energy normalization: sum_{t=1..Nt} E[|x_tx|^2] === 1.000000
    e_frame = x_tx.abs().square().sum(dim=-1).mean(dim=(1, 2, 3)).clamp_min(1e-8)
    pa_scale = torch.rsqrt(e_frame)
    x_tx = x_tx * pa_scale[:, None, None, None, None]

    y_clean = torch.einsum("bmpcrn,bmpcn->bmpcr", h_sc, x_tx)  # (B, M_tot, N_prb, 12, Nr)
    if noise_full is None:
        noise_std = torch.sqrt(n0 * 0.5)[:, None, None, None, None]
        noise_full = (
            torch.complex(
                torch.randn(y_clean.shape, generator=generator, device=dev),
                torch.randn(y_clean.shape, generator=generator, device=dev),
            )
            * noise_std
        )
    y_rx = y_clean + noise_full

    y_pilot_blocks = [
        y_rx[:, torch.tensor(blk, device=dev, dtype=torch.long)] for blk in pilot_blocks
    ]
    idx_d = torch.tensor(data_pos, device=dev, dtype=torch.long)
    y_data = y_rx[:, idx_d]

    return {
        "y_rx_full": y_rx,  # (B, M_tot, N_prb, 12, Nr)
        "y_pilot_blocks": y_pilot_blocks,  # list of (B, W_sym, N_prb, 12, Nr)
        "y_data": y_data,  # (B, M_data, N_prb, 12, Nr)
        "phi_dmrs": phi_dmrs,  # (S, W_sym, N_prb, 12)
        "n0": n0,  # (B,)
        "pilot_blocks": pilot_blocks,
        "data_pos": data_pos,
        "m_tot": M_tot,
        "n_prb": N_prb,
        "num_streams": S,
    }


def make_openloop_cdd_precoder(
    B: int, M_tot: int, N_prb: int, Nt: int, S: int, device: torch.device
) -> Tensor:
    """3GPP TS 38.211 Open-Loop Small-Delay Cyclic Delay Diversity (CDD) + DFT Precoder `(B, M_tot, N_prb, Nt, S)`.
    Smooth across PRBs (phase step `pi/6` per PRB per antenna) so Comb-2 DMRS estimation remains high-accuracy
    while providing full `Nt`-antenna frequency diversity for Rank-1 / Rank-2 digital broadcast
    """
    t_idx = torch.arange(Nt, device=device, dtype=torch.float32)[:, None]
    s_idx = torch.arange(S, device=device, dtype=torch.float32)[None, :]
    dft_base = torch.polar(
        torch.ones((Nt, S), device=device), 2.0 * math.pi * t_idx * s_idx / float(Nt)
    )
    prb_idx = torch.arange(N_prb, device=device, dtype=torch.float32)[:, None]
    # Gentle smooth CDD slope across PRBs (`0.22 rad/PRB * t_idx` -> well inside 300ns delay-spread Wiener filter passband)
    cdd_ph = torch.polar(
        torch.ones((N_prb, Nt), device=device), -0.22 * prb_idx * t_idx.squeeze(-1)[None, :]
    )
    p_prb = (cdd_ph.unsqueeze(-1) * dft_base[None, :, :]) / math.sqrt(
        float(Nt * S)
    )  # Frobenius norm^2 == 1.0
    return p_prb[None, None].expand(B, M_tot, N_prb, Nt, S).contiguous()


# 2D Frequency-Time Wiener DMRS Estimator


def despread_nr_type1_dmrs(
    y_pilot_blocks: list[Tensor], phi_dmrs: Tensor, n0: Tensor
) -> tuple[Tensor, Tensor]:
    S, W_sym, N_prb, _ = phi_dmrs.shape
    phi_q = phi_dmrs.reshape(S, W_sym, N_prb, 3, 4)
    port_quad_energy = phi_q.abs().square().sum(dim=(1, 4)).clamp_min(1e-8)  # (S, N_prb, 3)

    g_blks = []
    for yp in y_pilot_blocks:
        yq = yp.reshape(*yp.shape[:3], 3, 4, yp.shape[-1])  # (B, W, N_prb, 3, 4, Nr)
        corr = torch.einsum("bwpqcr,swpqc->bpqrs", yq, phi_q.conj())  # (B, N_prb, 3, Nr, S)
        g_ls = corr / port_quad_energy.permute(1, 2, 0)[None, :, :, None, :]
        g_blks.append(g_ls)

    g_sub = torch.stack(g_blks, dim=1)  # (B, B_p, N_prb, 3, Nr, S)
    mean_e = float(port_quad_energy.mean().item())
    sigma_ls2 = n0 / max(mean_e, 1e-8)
    return g_sub, sigma_ls2


def wiener_2d_estimate_nr_channel(
    rx_obs: dict,
    delay_spread_s: float = 350e-9,
    scs_hz: float = 30e3,
    f_doppler_max_hz: float = 450.0,
    dt_sym_s: float = 1e-3 / 28.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form Separable 2D Frequency-Time MMSE / Wiener Channel Estimator for 5G NR Type-1 DMRS.

    Returns:
      `g_hat_all`:  `(B, M_tot, N_prb, 12, Nr, S)` across ALL `M_tot` OFDM symbols
      `g_hat_data`: `(B, M_data, N_prb, 12, Nr, S)` on data OFDM symbols
      `err_var_all`:`(B, M_tot)` theoretical per-entry MMSE channel estimation error variance
    """
    y_p = rx_obs["y_pilot_blocks"]
    phi = rx_obs["phi_dmrs"]
    n0 = rx_obs["n0"]
    p_blks = rx_obs["pilot_blocks"]
    d_pos = rx_obs["data_pos"]
    M_tot = rx_obs["m_tot"]

    g_sub, sigma_ls2 = despread_nr_type1_dmrs(y_p, phi, n0)  # (B, B_p, N_prb, 3, Nr, S)
    B, B_p, N_prb, _, Nr, S = g_sub.shape
    dev = g_sub.device
    N_obs_f = N_prb * 3
    N_tot_f = N_prb * 12

    # Note: E[|G_{r,s}|^2] = 1/S because total frame power across S streams is 1.0 while E[|s_unit|^2] = 1.0
    sig_g2 = 1.0 / float(S)

    q_centers = (
        torch.arange(N_prb, device=dev, dtype=torch.float32)[:, None] * 12.0
        + torch.tensor([1.5, 5.5, 9.5], device=dev)
    ).reshape(-1)
    all_sc = torch.arange(N_tot_f, device=dev, dtype=torch.float32)

    df_obs = (q_centers[:, None] - q_centers[None, :]) * scs_hz
    r_ff = 1.0 / (1.0 + 1j * 2.0 * math.pi * df_obs * delay_spread_s)
    df_cross = (all_sc[:, None] - q_centers[None, :]) * scs_hz
    r_cf = 1.0 / (1.0 + 1j * 2.0 * math.pi * df_cross * delay_spread_s)

    # Normalized noise-to-channel-entry-variance ratio `sigma_ls2 / sig_g2`
    rel_sig2 = (sigma_ls2 / sig_g2).clamp(1e-5, 100.0)
    med_rel2 = float(rel_sig2.mean().item())
    eye_f = torch.eye(N_obs_f, device=dev, dtype=torch.complex64)
    w_freq = (
        torch.linalg.solve(
            r_ff.to(torch.complex64) + med_rel2 * eye_f, r_cf.to(torch.complex64).conj().T
        )
        .conj()
        .T
    )

    f_rel_mse = float(
        (1.0 - (w_freq * r_cf.to(torch.complex64).conj()).sum(dim=-1).real)
        .clamp_min(1e-4)
        .mean()
        .item()
    )
    g_p_flat = g_sub.reshape(B, B_p, N_obs_f, Nr * S)
    g_p_sc = torch.einsum("fo,bjom->bjfm", w_freq, g_p_flat)  # (B, B_p, N_tot_f, Nr*S)

    p_centers = torch.tensor(
        [sum(blk) / float(len(blk)) for blk in p_blks], device=dev, dtype=torch.float32
    )
    all_m = torch.arange(M_tot, device=dev, dtype=torch.float32)
    dt_pp = (p_centers[:, None] - p_centers[None, :]).abs() * dt_sym_s
    dt_mp = (all_m[:, None] - p_centers[None, :]).abs() * dt_sym_s
    r_tt = torch.special.bessel_j0(2.0 * math.pi * f_doppler_max_hz * dt_pp)
    r_mt = torch.special.bessel_j0(2.0 * math.pi * f_doppler_max_hz * dt_mp)  # (M_tot, B_p)

    sig_t2 = (f_rel_mse * (rel_sig2 / max(med_rel2, 1e-8))).clamp_min(1e-5)
    eye_t = torch.eye(B_p, device=dev, dtype=torch.float32)[None]
    rhs = r_mt.T[None].expand(B, B_p, M_tot)
    w_time = torch.linalg.solve(r_tt[None] + sig_t2[:, None, None] * eye_t, rhs).transpose(
        -2, -1
    )  # (B, M_tot, B_p)
    err_var_all = sig_g2 * (1.0 - (w_time * r_mt[None]).sum(dim=-1)).clamp(1e-5, 1.0)  # (B, M_tot)

    g_all_flat = torch.einsum("bmj,bjfn->bmfn", w_time.to(torch.complex64), g_p_sc)
    g_hat_all = g_all_flat.reshape(B, M_tot, N_prb, 12, Nr, S)
    idx_d = torch.tensor(d_pos, device=dev, dtype=torch.long)
    return g_hat_all, g_hat_all[:, idx_d], err_var_all
