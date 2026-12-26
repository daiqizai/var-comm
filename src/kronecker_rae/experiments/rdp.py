"""Temperature and NFE sweeps, dual-pilot TDL-C comparisons and GPU latency."""
import math
import time
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

from ..baselines import load_official_swinjscc_256, swin_mod
from ..basis import utility_weights
from ..bridge import sample_anisotropic_posterior_bridge
from ..data import atomic_json_dump, load_ext400_with_labels, load_kodak24_256, rgb
from ..env import RESULTS
from ..lmmse import complex_lmmse, foreground_mask, make_meta_5d
from ..metrics import conv_input, paired_bootstrap_ci
from ..models import rae_encode_batches, rae_decode_batches
from ..phy_ofdm_3gpp import (
    Wideband3GPPNRChannel, air_interface_nr_mimo, build_nr_type1_dmrs_positions,
    wiener_2d_estimate_nr_channel,
)
from .common import SEED, restore

RESULT = RESULTS / "rdp_tdlc_and_latency.json"


@dataclass
class Dataset:
    x: torch.Tensor
    y: torch.Tensor
    dino: torch.Tensor
    clip: torch.Tensor
    labels: np.ndarray | None


def dataset(m, x, labels=None):
    z = rae_encode_batches(m.rae, x, bs=32)
    return Dataset(x, m.w(z), m.ev.dino_tokens(x), m.rich.encode_clip_img(x), labels)


def metrics(m, data, y):
    n = len(y)
    ref = data.x[:n]
    rec = rae_decode_batches(m.rae, m.w.inverse(y), bs=24)
    labels = None if data.labels is None else data.labels[:n]
    out = m.rich.evaluate(ref, rec, data.dino[:n], data.clip[:n], labels=labels)
    if any(v.shape != (n,) or not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid per-image metrics")
    return out


def summarize(rows, baseline):
    return {
        "baseline": baseline,
        "metrics": {key: {k: paired_bootstrap_ci(v) for k, v in row.items()}
                    for key, row in rows.items()},
        "paired_minus_baseline": {
            key: {k: paired_bootstrap_ci(v, rows[baseline][k]) for k, v in row.items()}
            for key, row in rows.items() if key != baseline},
    }


def sample(m, rx, steps, temp):
    if steps == 0:
        return rx[0]
    return sample_anisotropic_posterior_bridge(
        m.bridge, m.kron, *rx, steps=steps, stochastic=temp > 0, tau_noise=temp, seed=2026)


def rayleigh(m, y, g, r, seed):
    rx = m.kron.transmit_lmmse(y, g, r, snr_db=4.0, seed=seed)
    return (*rx, make_meta_5d(len(y), 4.0, g, r, rx[2], m.dev))


def run_r3(m, datasets):
    out = {"snr_db": 4.0, "R3-A": {}, "R3-B": {}, "extra_symbols": 0}
    for budget, g, temp in [(2048, 8, 0.85), (8192, 16, 0.0)]:
        key = f"B_{budget}_g{g}_r64"
        out["R3-A"][key] = {"steps": 6}
        for name, data in datasets.items():
            rx = rayleigh(m, data.y, g, 64, 909 if name == "Ext200" else 606)
            sweep = {f"{t:.2f}": metrics(m, data, sample(m, rx, 6, t))
                     for t in (0.00, 0.20, 0.40, 0.60, 0.85, 1.00)}
            out["R3-A"][key][name] = summarize(sweep, "0.00")
            if name == "Ext200":
                nfe = {str(k): sweep[f"{temp:.2f}"] if k == 6 else
                       metrics(m, data, sample(m, rx, k, temp)) for k in (0, 1, 2, 4, 6, 10)}
                out["R3-B"][key] = dict(dataset=name, noise_temp=temp, **summarize(nfe, "0"))
            print("R3", key, name, flush=True)
    return out


N_PRB = 29
DATA_RE = 12 * N_PRB * 12
PAYLOAD = 4096
SCHEMES = (
    "RAE_16x16_PCA_EstCSI_Naive",
    "Kronecker_NoFlow_EstCSI_Aware",
    "Ours_AnisoBridge_EstCSI_Naive",
    "Ours_AnisoBridge_EstCSI_Aware",
    "Oracle_Ours_AnisoBridge_PerfectCSI",
)


def pack_slot(kron, coeff, perm, pca):
    idx = (kron.pca_order if pca else kron.utility_order)[:32]
    var = kron.prior_var_3d[..., idx]
    x = coeff[..., idx] / var.sqrt()
    weights = torch.ones_like(var)
    if not pca:
        weights = utility_weights(var, kron.utility_scores[idx])
    pair = weights.reshape(PAYLOAD, 2).mean(-1)
    power = pair / pair.mean()
    u = torch.view_as_complex(x.reshape(len(x), PAYLOAD, 2).contiguous()) / math.sqrt(2)
    # Prior unit variance is an ensemble property. Enforce the finite-slot
    # energy constraint at TX, with no data-dependent gain supplied to RX.
    raw = power.sqrt() * u
    rms = raw.abs().square().mean(1, keepdim=True).sqrt()
    payload = raw / rms
    flat = payload.new_full((len(x), DATA_RE), (1+1j) / math.sqrt(2))
    flat[:, perm] = payload
    energy = payload.abs().square().mean(1)
    slot_rms = flat.abs().square().mean(1).sqrt()
    for v in (power.mean(), energy, slot_rms):
        torch.testing.assert_close(v, torch.ones_like(v), atol=2e-6, rtol=0)
    stats = dict(mean_pair_power=power.mean().item(), raw_rms_mean=rms.mean().item(),
                 payload_power=energy.mean().item(), max_power_error=(energy-1).abs().max().item(),
                 max_slot_rms_error=(slot_rms-1).abs().max().item())
    return NS(grid=flat.reshape(len(x), 1, 12, N_PRB, 12), power=power,
              idx=idx, std=var.sqrt(), stats=stats)


def recover(m, packet, y, h, err, n0, snr):
    u, gamma = complex_lmmse(y, h, packet.power, err, n0)
    b = len(y)
    modes = torch.view_as_real(u).reshape(b, 16, 16, 32) * math.sqrt(2)
    sm = modes.new_zeros((b, 16, 16, 768))
    gm = torch.zeros_like(sm)
    sm[..., packet.idx] = modes * packet.std
    gm[..., packet.idx] = gamma.repeat_interleave(2, dim=1).reshape_as(modes)
    rel = gamma.mean(1)
    tok = torch.stack((rel, torch.ones_like(rel)), -1)[:, None].expand(-1, 256, -1)
    meta = make_meta_5d(b, snr, 16, 32, gm, m.dev)
    rx = (m.kron.from_kronecker(sm), sm, gm, tok, meta)
    arr = gamma.detach().float().cpu().numpy()
    q05, q50, q95 = np.quantile(arr, [0.05, 0.50, 0.95]).tolist()
    return rx, dict(
        shape=list(gamma.shape),
        mean=float(arr.mean()),
        std=float(arr.std()),
        q05=float(q05),
        q50=float(q50),
        q95=float(q95),
    )


def evaluate_slot(m, data, packets, channel, nr, snr, pilots, positions, perm, seed):
    def generator(offset):
        return torch.Generator(device=m.dev).manual_seed(seed + offset)

    n = len(packets[0].grid)
    cb = channel.sample_batch(n, snr_db=snr, velocity_kmh=60.0, generator=generator(0))

    def observe(packet):
        return air_interface_nr_mimo(packet.grid, cb["h_sc"], cb["n0"], pilots,
                                     positions, generator=generator(1))

    def gather(grid):
        return grid.reshape(n, DATA_RE, nr)[:, perm]

    pca, utility = packets
    obs = observe(utility)
    y = gather(obs["y_data"])
    yp = gather(observe(pca)["y_data"])
    _, estimate, err_all = wiener_2d_estimate_nr_channel(
        obs, delay_spread_s=300e-9, scs_hz=30e3, f_doppler_max_hz=(60/3.6)*4.5e9/3e8)
    # Single stream Type-1 pilots have power 2 on half the tones. With
    # unit-RMS data the PHY whole-frame PA gain is unity for both codebooks.
    true = gather(cb["h_sc"][:, positions, ..., 0])
    est = gather(estimate[..., 0])
    err = err_all[:, positions].repeat_interleave(N_PRB * 12, dim=1)[:, perm]
    n0 = cb["n0"][:, None]
    rows, reliability = {}, {}
    for packet, received, h, variance, arms in (
        (pca, yp, est, 0.0, [(0, 0)]),
        (utility, y, est, err, [(1, 0), (3, 6)]),
        (utility, y, est, 0.0, [(2, 6)]),
        (utility, y, true, 0.0, [(4, 6)]),
    ):
        rx, gamma = recover(m, packet, received, h, variance, n0, snr)
        for index, steps in arms:
            name = SCHEMES[index]
            rows[name] = metrics(m, data, sample(m, rx, steps, 0.0))
            if index == arms[0][0]:
                reliability[name] = gamma
            else:
                reliability[name] = {"same_as": SCHEMES[arms[0][0]]}
    return dict(n=n, seed=seed, N0=n0.mean().item(), estimated_sigma_e2=err.mean().item(),
                empirical_csi_mse=(est-true).abs().square().mean().item(),
                gamma_tilde=reliability, **summarize(rows, SCHEMES[3]))


def run_r4(m, datasets):
    pilots, positions = build_nr_type1_dmrs_positions(14, "1+1")
    if len(positions) != 12 or list(map(len, pilots)) != [1, 1]:
        raise ValueError("Unexpected DMRS allocation")
    perm = torch.as_tensor(np.random.default_rng(SEED).permutation(DATA_RE)[:PAYLOAD],
                           device=m.dev, dtype=torch.long)
    out = dict(profile="TDL-C NLOS", delay_ns=300, scs_khz=30, fc_ghz=4.5, velocity_kmh=60,
               nt=1, n_prb=N_PRB, pilots=pilots, data_positions=positions,
               dmrs="Type-1 Comb-2 1+1", pilot_overhead=2/14, B_sym=PAYLOAD,
               data_re=DATA_RE, dummy_re=DATA_RE-PAYLOAD, permutation_seed=SEED,
               g=16, r=32, CBR_data=PAYLOAD/(3*256*256), CBR_eff=14*N_PRB*12/(3*256*256),
               bridge_steps=6, noise_temp=0.0, power="paired, TX unit RMS per image",
               gamma_formula="p*q/(p*(q+sigma_e2)+N0), q=sum_r |h_hat_r|^2")
    for j, (name, data) in enumerate(datasets.items()):
        label = "Ext200_first100" if name == "Ext200" else name
        coeff = m.kron.to_kronecker(data.y[:100])
        packets = [pack_slot(m.kron, coeff, perm, pca) for pca in (True, False)]
        out[label] = dict(pca_power=packets[0].stats, utility_power=packets[1].stats)
        for nr in (1, 2):
            channel = Wideband3GPPNRChannel(
                nt=1, nr=nr, n_prb=N_PRB, scs_hz=30e3, fc_hz=4.5e9, delay_spread_s=300e-9,
                profile="TDL-C", m_tot_syms=14, spatial_corr_rho=0.0, device=m.dev)
            config = out[label][f"Nt1_Nr{nr}"] = {}
            for snr in (0.0, 4.0, 8.0, 12.0):
                config[f"{snr:.0f}dB"] = evaluate_slot(
                    m, data, packets, channel, nr, snr, pilots, positions, perm,
                    SEED + 1000*j + 100*nr + int(snr))
                print("R4", label, nr, snr, flush=True)
    return out


def benchmark(fn, bs, warmup=5, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        del value
    peak = torch.cuda.max_memory_allocated()
    return dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)), mean_ms_per_image=float(np.mean(times)/bs),
                peak_allocated_GiB=peak/2**30, incremental_peak_GiB=(peak-baseline)/2**30)


def profile_batch(m, swin, x, gallery):
    bs = len(x)
    z = m.rae.encode(x).float()
    y = m.w(z)
    rx = rayleigh(m, y, 16, 32, 909)

    def path_a():
        tokens = m.w.inverse(m.kron.from_kronecker(rx[1]))
        pooled = F.normalize(tokens.mean(1), dim=-1)
        cls = m.head(pooled).argmax(-1)
        retrieval = (pooled @ gallery.T).argmax(-1)
        return cls, retrieval, foreground_mask(tokens)

    def decode(latent):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return m.rae.decode(latent).float().clamp(0, 1)

    def path_b(steps):
        ym = m.kron.from_kronecker(rx[1])
        return decode(m.w.inverse(sample(m, (ym, *rx[1:]), steps, 0.0)))

    snr_cond = x.new_full((bs, 1), 4.0)
    rate_cond = x.new_full((bs, 1), 32.0)

    def swin_encode():
        zt = swin.encoder.patch_embed(x)
        for lyr in swin.encoder.layers:
            zt = lyr(zt)
        zt = swin_mod(swin.encoder, swin.encoder.norm(zt), snr_cond, "1")
        zt = swin_mod(swin.encoder, zt, rate_cond, "")
        return zt[:, :, :32].contiguous()

    encoded = swin_encode()

    def swin_decode():
        full = encoded.new_zeros((bs, 256, 320))
        full[:, :, :32] = encoded
        tok = swin_mod(swin.decoder, full, snr_cond, "")
        for lyr in swin.decoder.layers:
            tok = lyr(tok)
        return tok.reshape(bs, 256, 256, 3).permute(0, 3, 1, 2).clamp(0, 1)

    pixels = swin_decode()

    def pixel_classify():
        return m.conv(conv_input(pixels)).argmax(-1)

    def swin_rx():
        return m.conv(conv_input(swin_decode())).argmax(-1)

    ops = {
        "tx_rae_encode": lambda: m.rae.encode(x),
        "tx_dct_eigen": lambda: m.kron.to_kronecker(y),
        "rx_path_a": path_a,
        "rx_rae_vit_decode": lambda: decode(z),
        "swinjscc_encode": swin_encode,
        "swinjscc_decode": swin_decode,
        "convnext_tiny_cls1000": pixel_classify,
        "swinjscc_decode_and_classify": swin_rx,
    }
    for k in (2, 4, 6):
        ops[f"rx_bridge_nfe{k}"] = lambda k=k: sample(m, rx, k, 0.0)
        ops[f"rx_path_b_nfe{k}"] = lambda k=k: path_b(k)
    return {name: benchmark(fn, bs) for name, fn in ops.items()}


def run_r5(m, ext):
    swin, _ = load_official_swinjscc_256(m.dev)
    gallery = F.normalize(m.w.inverse(ext.y).mean(1), dim=-1)
    out = dict(device=torch.cuda.get_device_name(m.dev), torch_version=str(torch.__version__),
               input_shape=[3, 256, 256], snr_db=4.0, B_sym=4096, swin_channels=32,
               g=16, r=32, noise_temp=0.0, warmup=5, repeats=30,
               precision="FP32 with BF16 autocast for bridge DiT and RAE decoder",
               memory="Process peak allocated and increase over warm resident tensors per operator",
               path_a="Inverse, unwhiten, 1000-class probe, 200-way retrieval, 16x16 mask",
               path_b="Inverse, bridge, unwhiten, ViT decode")
    for bs in (1, 16):
        out[f"bs_{bs}"] = profile_batch(m, swin, ext.x[:bs], gallery)
        print("R5", bs, flush=True)
    return out


def main():
    start = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.manual_seed(SEED)
    m = restore(dev)
    with torch.no_grad():
        arr, labels, _ = load_ext400_with_labels()
        datasets = {
            "Ext200": dataset(m, rgb(arr[200:400], dev), labels[200:400]),
            "Kodak24": dataset(m, load_kodak24_256(dev)),
        }
        results = dict(seed=SEED, bridge_seed=2026, bootstrap_draws=5000,
                       probe="Recomputed on train_15k[:4000] from ConvNeXt-Tiny logits",
                       R3=run_r3(m, datasets))
        results["R4"] = run_r4(m, datasets)
        del m.rich, m.ev
        torch.cuda.empty_cache()
        results["R5"] = run_r5(m, datasets["Ext200"])
    results["elapsed_sec"] = time.perf_counter() - start
    atomic_json_dump(RESULT, results)
    print("Saved", RESULT, flush=True)
