"""Supplemental zero-retrain verification for Route B IEEE TCCN revision:
1. 3GPP-style single-codeword CRC-6-aided Polar [E=160, K=45+6] CA-SCL(L=16) control header
   (`Ep_SpatialVar45b_CAPolar160`, exact same 80 reserved QPSK slots = 3.9609 bit/sym as `9 x RM(1,4)`),
   directly addressing Reviewer Minor Point 2 across 3GPP TDL-C, TDL-A, 4-Tap and Imperfect CSI (TDD/FDD).
2. Retrained 6,600-step UCLR component ablations (`Ours_UCLR_N1`, `Ours_UCLR_N2`,
   `Ours_IsoDecoder_36M_NoSigma`, `Ours_UCLR_wo_BinFloor`, `Ours_NoUCLR_33M`, `Ours_UCLR_HardML`)
   under spatially heterogeneous 3GPP TDL-C 16-subband fading (fixed 16-QAM and subband-adaptive QAM).
3. 6,600-step EMA-prior vs. exact uniform-prior sensitivity audit on `Ours_UCLR_N1`.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import run_routeB_clean_overhaul as clean
import run_routeB_tccn_revision as rev
from swin_nq_routeB import formal_common as fc, trackB_models as tb

SUPP_REPORT = clean.RESULTS_REPO_DIR / "results_routeB_tccn_supplement.json"
POLAR_EP = "Ep_SpatialVar45b_CAPolar160"
# 3GPP TS 38.212 Section 5.1 CRC-6 polynomial g_CRC6(D) = D^6 + D^5 + 1
CRC6_POLY = np.array([1, 1, 0, 0, 0, 0, 1], dtype=np.uint8)


def polar_reliability_order(n_mother: int = 128, design_snr_db: float = 1.5) -> np.ndarray:
    z = np.zeros(n_mother, dtype=np.float64)
    z[0] = math.exp(-10.0 ** (design_snr_db / 10.0))
    m = 1
    while m < n_mother:
        z_prev = z[:m].copy()
        z[: 2 * m : 2] = np.clip(2.0 * z_prev - z_prev**2, 1e-300, 1.0 - 1e-16)
        z[1 : 2 * m : 2] = np.clip(z_prev**2, 1e-300, 1.0 - 1e-16)
        m *= 2
    return np.argsort(z)[::-1]  # ascending reliability


_REL128 = polar_reliability_order(128, 1.5)
_K_TOTAL = 45 + 6
_INFO_POS128 = np.sort(_REL128[-_K_TOTAL:])
_FROZEN128 = np.ones(128, dtype=bool)
_FROZEN128[_INFO_POS128] = False
_PERM160 = (np.arange(160, dtype=np.int64) * 37) % 160
_INV_PERM160 = np.argsort(_PERM160)


def crc6_bits(msg45: np.ndarray) -> np.ndarray:
    reg = np.concatenate([msg45.astype(np.uint8), np.zeros(6, dtype=np.uint8)])
    for i in range(len(msg45)):
        if reg[i]:
            reg[i : i + 7] ^= CRC6_POLY
    return reg[-6:]


def polar_encode_batch_128(u: np.ndarray) -> np.ndarray:
    x = u.copy()
    step = 1
    while step < 128:
        for i in range(0, 128, 2 * step):
            x[:, i : i + step] ^= x[:, i + step : i + 2 * step]
        step *= 2
    return x


def ca_scl_decode_128(llr128: np.ndarray, list_size: int = 16) -> tuple[np.ndarray, bool]:
    n = 7
    L_arr = np.zeros((1, n + 1, 128), dtype=np.float64)
    B_arr = np.zeros((1, n + 1, 128), dtype=np.uint8)
    L_arr[0, 0, :] = llr128
    pm = np.zeros(1, dtype=np.float64)
    u_hist = np.zeros((1, 128), dtype=np.uint8)

    def calc_llr(layer: int, idx: int) -> None:
        if layer == 0:
            return
        half = 1 << (n - layer)
        blk = idx // half
        base = (blk // 2) * (2 * half)
        if blk % 2 == 0 and idx % half == 0:
            calc_llr(layer - 1, base)
            a = L_arr[:, layer - 1, base : base + half]
            b = L_arr[:, layer - 1, base + half : base + 2 * half]
            L_arr[:, layer, blk * half : (blk + 1) * half] = 2.0 * np.arctanh(
                np.clip(np.tanh(a * 0.5) * np.tanh(b * 0.5), -0.999999, 0.999999)
            )
        elif blk % 2 == 1 and idx % half == 0:
            a = L_arr[:, layer - 1, base : base + half]
            b = L_arr[:, layer - 1, base + half : base + 2 * half]
            u_prev = B_arr[:, layer, (blk - 1) * half : blk * half]
            L_arr[:, layer, blk * half : (blk + 1) * half] = b + (1.0 - 2.0 * u_prev) * a

    def prop_bits(layer: int, idx: int) -> None:
        if layer == 0:
            return
        half = 1 << (n - layer)
        blk = idx // half
        if blk % 2 == 1 and idx % half == half - 1:
            base = (blk // 2) * (2 * half)
            B_arr[:, layer - 1, base : base + half] = (
                B_arr[:, layer, (blk - 1) * half : blk * half]
                ^ B_arr[:, layer, blk * half : (blk + 1) * half]
            )
            B_arr[:, layer - 1, base + half : base + 2 * half] = B_arr[
                :, layer, blk * half : (blk + 1) * half
            ]
            prop_bits(layer - 1, base + 2 * half - 1)

    for i in range(128):
        calc_llr(n, i)
        cur_l = np.clip(L_arr[:, n, i], -40.0, 40.0)
        if _FROZEN128[i]:
            pm = pm + np.log1p(np.exp(-cur_l))
            B_arr[:, n, i] = 0
            u_hist[:, i] = 0
        else:
            pm0 = pm + np.log1p(np.exp(-cur_l))
            pm1 = pm + np.log1p(np.exp(cur_l))
            cand_pm = np.concatenate([pm0, pm1])
            cand_b = np.concatenate(
                [np.zeros(len(pm), dtype=np.uint8), np.ones(len(pm), dtype=np.uint8)]
            )
            cand_p = np.concatenate([np.arange(len(pm)), np.arange(len(pm))])
            keep = np.argsort(cand_pm)[:list_size]
            p_idx = cand_p[keep]
            pm = cand_pm[keep]
            L_arr = L_arr[p_idx].copy()
            B_arr = B_arr[p_idx].copy()
            u_hist = u_hist[p_idx].copy()
            B_arr[:, n, i] = cand_b[keep]
            u_hist[:, i] = cand_b[keep]
        prop_bits(n, i)

    for path in range(len(pm)):
        bits = u_hist[path, _INFO_POS128]
        msg, crc_rx = bits[:-6], bits[-6:]
        if np.array_equal(crc6_bits(msg), crc_rx):
            return msg, True
    return u_hist[0, _INFO_POS128][:-6], False


def transmit_control_header_capolar160(
    slot_to_blk_f: torch.Tensor,
    h_true_f: torch.Tensor,
    h_rx_est_f: torch.Tensor,
    n0_f: torch.Tensor,
    eta: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Transmits 45-bit Lehmer permutation + 6-bit 5G NR CRC-6 over a single [E=160, K=51]
    rate-matched Polar codeword across all 80 reserved unit-energy QPSK control slots
    (5 QPSK symbols in every one of the 16 OFDM subbands -> 3.9609 bit/sym)."""
    dev = slot_to_blk_f.device
    nf = slot_to_blk_f.shape[0]
    perms_cpu = slot_to_blk_f.detach().cpu().tolist()
    msgs = np.array([clean.encode_perm16_lehmer45(p) for p in perms_cpu], dtype=np.uint8)
    u = np.zeros((nf, 128), dtype=np.uint8)
    for f_i in range(nf):
        u[f_i, _INFO_POS128] = np.concatenate([msgs[f_i], crc6_bits(msgs[f_i])])
    c128 = polar_encode_batch_128(u)
    c160 = np.concatenate([c128, c128[:, :32]], axis=1)
    c_tx = c160[:, _PERM160]

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    q_re = (1.0 - 2.0 * c_tx[:, 0::2].astype(np.float32)) * inv_sqrt2
    q_im = (1.0 - 2.0 * c_tx[:, 1::2].astype(np.float32)) * inv_sqrt2
    qpsk_c = torch.complex(
        torch.from_numpy(q_re).to(dev),
        torch.from_numpy(q_im).to(dev),
    )  # [Nf, 80], exact |s|^2 == 1.0000

    sb_map = torch.arange(80, device=dev) % 16
    h_true_w = h_true_f[:, sb_map]  # [Nf, 80]
    h_est_w = h_rx_est_f[:, sb_map]
    std = (n0_f * 0.5).sqrt()  # [Nf, 1]
    noise = torch.complex(
        torch.randn(qpsk_c.shape, device=dev, generator=generator) * std,
        torch.randn(qpsk_c.shape, device=dev, generator=generator) * std,
    )
    y_w = h_true_w * qpsk_c + noise

    eff_n0 = (n0_f + float(eta)).clamp_min(1e-6)  # [Nf, 1]
    mf = torch.conj(h_est_w) * y_w * (2.0 * math.sqrt(2.0) / eff_n0)
    llr_tx = np.empty((nf, 160), dtype=np.float64)
    llr_tx[:, 0::2] = mf.real.detach().cpu().numpy()
    llr_tx[:, 1::2] = mf.imag.detach().cpu().numpy()
    llr160 = llr_tx[:, _INV_PERM160]
    llr128 = llr160[:, :128].copy()
    llr128[:, :32] += llr160[:, 128:]

    dec_perms = []
    n_err = 0
    for f_i in range(nf):
        dec_m, _ = ca_scl_decode_128(llr128[f_i], list_size=16)
        if not np.array_equal(dec_m, msgs[f_i]):
            n_err += 1
        dec_perms.append(clean.decode_perm16_lehmer45(dec_m))
    rx_perm = torch.tensor(dec_perms, dtype=torch.long, device=dev)
    rx_order = torch.full((nf, 16), 2, dtype=torch.long, device=dev)
    return rx_perm, rx_order, n_err, nf


def mp_codec_capolar(m, x, db, profile, seed, nmse="Perfect", fdd=False, audit=None):
    b = len(x)
    nf = b * x.shape[-2] * x.shape[-1] // 65536
    true, rx, tx, eta = rev.csi(nf, profile, seed, nmse, fdd)
    nominal = 10.0 ** (-db / 10.0)
    tx_sb = 10.0 * (tx.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()
    rx_sb = 10.0 * (rx.abs().square().clamp_min(1e-5) / (nominal + eta)).log10()
    tx_db = tx_sb.reshape(b, -1).mean(1)
    rx_db = rx_sb.reshape(b, -1).mean(1)
    spread = (rx_sb.reshape(b, -1).std(1) / 10.0).clamp(0, 2)
    z, _, u = rev.encode(m, x, tx_db, 32)
    iq = rev.pack(u)
    ctrl = 5
    ndata = 256 - ctrl
    weights = rev.spatial_weights(m, z, u, rev.EP)
    perm = torch.arange(16, device=rev.DEV).expand(nf, -1)
    perm = torch.zeros_like(perm).scatter_(
        1, tx_sb.argsort(descending=True), weights.argsort(descending=True)
    )
    order = torch.full_like(perm, 2)
    tx_iq, _ = rev.quantize(m, rev.gather_slots(iq, perm), order, 10)
    data = tx_iq[:, :, :ndata]
    power = (data.square().sum((1, 2, 3)) + 16 * ctrl) / 4096.0
    n0 = power * nominal
    y, sig = rev.physical(tx_iq, n0, rev.gen(seed), true, rx, eta)
    with torch.autocast("cuda", enabled=False):
        rx_perm, rx_order, errors, total = transmit_control_header_capolar160(
            perm, true, rx, n0[:, None], eta, rev.gen(seed + 20000000)
        )
    assert total == nf
    recovered, sigma, _ = rev.demap(m, y, sig, rx_order, ctrl)
    field = rev.gather_slots(recovered, rx_perm.argsort())
    rec_u = rev.unpack(field, u.shape)
    sig_u = None if sigma is None else rev.unpack(rev.gather_slots(sigma, rx_perm.argsort()), u.shape)
    bps = (2 * ndata * rx_order.sum(1) + 32 * ctrl).float().reshape(b, -1).mean(1) / 4096.0
    if audit is not None:
        audit.update(
            tx=data, order=order, power=power, n0=n0, errors=errors, ctrl=ctrl,
            frames=nf, billed=(2 * ndata * order.sum(1) + 32 * ctrl).float() / 4096.0,
        )
    return rev.restore(m, rec_u, sig_u, rx_db, spread, bps, z.dtype, None)


@torch.no_grad()
def eval_polar_cell(bench: rev.Bench, ds: str, db: int, profile: str, nmse="Perfect", fdd: bool = False) -> dict:
    m = bench.model(rev.SC)
    arr, targets, refs = bench.dataset(ds)
    n = len(arr)
    powers, n0s, distances, errors, seed_rows, roi = [], [], [], 0, [], []
    for seed in rev.SEEDS[ds]:
        results = []
        batches = targets if ds == rev.KODAK else targets.split(25)
        offset = 0
        for xb in batches:
            x = xb.to(rev.DEV)
            seed_i = seed * 100 + offset if ds == rev.KODAK else seed + offset
            a = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = mp_codec_capolar(m, x, db, profile, seed_i, nmse, fdd, a)
            powers.append(a["power"])
            n0s.append(a["n0"])
            distances.append(rev.grid_distance(a["tx"], a["order"]))
            assert bool((a["billed"] == 4.0 - 5.0 / 128.0).all())
            errors += a["errors"]
            if ds == rev.KODAK and offset == 22 and profile == "TDL-C" and db == 8 and nmse == "Perfect" and not fdd:
                yr = y.float().clamp(0, 1)[:, :, 188:324, 120:324]
                xr = x[:, :, 188:324, 120:324]
                roi.append(dict(
                    seed=seed_i,
                    psnr=float(fc.batch_psnr(yr, xr).item()),
                    lpips=float(bench.evaluator.lpips_net(2 * yr - 1, 2 * xr - 1).mean().item()),
                    full_psnr=float(fc.batch_psnr(y.float().clamp(0, 1), x).item()),
                    header_errors=a["errors"],
                ))
            results.append(y.float().clamp(0, 1).cpu())
            offset += len(x)
        assert offset == n
        ev = bench.evaluator.evaluate_dataset(results if ds == rev.KODAK else torch.cat(results), targets, refs)
        vals = ev["per_sample"]
        if ds != rev.CLEAN:
            vals["top1_agreement"] = vals.pop("top1")
            vals["top5_source_top1_inclusion"] = vals.pop("top5")
        seed_rows.append(vals)
    per = {met: np.mean([r[met] for r in seed_rows], axis=0).tolist() for met in seed_rows[0]}
    p_cat, n0_cat = torch.cat(powers).tolist(), torch.cat(n0s).tolist()
    from scipy.stats import beta
    cnt = len(p_cat)
    cp1 = 1.0 if errors == cnt else float(beta.ppf(0.95, errors + 1, cnt - errors))
    cp2 = 1.0 if errors == cnt else float(beta.ppf(0.975, errors + 1, cnt - errors))
    ctrl = dict(
        errors=errors, frames=cnt, fer=errors / cnt,
        cp95_upper_one_sided=cp1, cp95_upper_two_sided=cp2,
        reserved_slots=80, header_symbols=80, code="CA-Polar(E=160,K=45+CRC6,L=16)",
    )
    out = dict(
        key=dict(dataset=ds, snr_db=db, profile=profile, policy=POLAR_EP, csi_nmse_db=nmse, fdd=fdd),
        means={met: float(np.mean(v)) for met, v in per.items()},
        per_sample=per, seeds=rev.SEEDS[ds],
        power=rev.power_summary(p_cat, n0_cat, float(torch.stack(distances).max()), db, True),
        control=ctrl,
    )
    if roi:
        out["kodim23"] = roi
    return out


@torch.no_grad()
def eval_fading_ablation_cell(bench: rev.Bench, ds: str, name: str, db: int, bits, layout: str = "block") -> dict:
    m = bench.model(name)
    arr, targets, refs = bench.dataset(ds)
    seed_rows = []
    for seed in rev.SEEDS[ds]:
        results = []
        batches = targets if ds == rev.KODAK else targets.split(25)
        offset = 0
        for xb in batches:
            x = xb.to(rev.DEV)
            seed_i = seed * 100 + offset if ds == rev.KODAK else seed + offset
            nf = len(x) * x.shape[-2] * x.shape[-1] // 65536
            h_f = rev.fading(nf, "TDL-C", rev.gen(seed_i + 10000000))
            # Image-level 16-subband response for Stage-1 codec (`[B, 16]`, using first frame per image on Kodak)
            h_img = h_f.view(len(x), -1, 16)[:, 0, :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y, _, _ = rev.codec(m, x, db, 32, bits, rev.gen(seed_i), h=h_img, layout=layout, matched=True)
            results.append(y.float().clamp(0, 1).cpu())
            offset += len(x)
        ev = bench.evaluator.evaluate_dataset(results if ds == rev.KODAK else torch.cat(results), targets, refs)
        vals = ev["per_sample"]
        if ds != rev.CLEAN:
            vals["top1_agreement"] = vals.pop("top1")
            vals["top5_source_top1_inclusion"] = vals.pop("top5")
        seed_rows.append(vals)
    per = {met: np.mean([r[met] for r in seed_rows], axis=0).tolist() for met in seed_rows[0]}
    return dict(
        key=dict(dataset=ds, model=name, snr_db=db, bits=str(bits), layout=layout, profile="TDL-C"),
        means={met: float(np.mean(v)) for met, v in per.items()},
        per_sample=per, seeds=rev.SEEDS[ds],
    )


@torch.no_grad()
def eval_prior_sensitivity(bench: rev.Bench) -> dict:
    m = bench.model(rev.M1)
    saved_ema = m.ema_priors.detach().clone()
    max_dev = {}
    for j, name in enumerate(("QPSK", "16QAM", "64QAM", "256QAM")):
        L = 1 << (j + 1)
        max_dev[name] = float((saved_ema[j, :L] - (1.0 / L)).abs().max().item())

    uni = torch.zeros_like(saved_ema)
    for j in range(4):
        L = 1 << (j + 1)
        uni[j, :L] = 1.0 / L

    arr, targets, refs = bench.dataset(rev.KODAK)
    out = dict(max_abs_ema_minus_uniform=max_dev, kodak24={})
    for bits, mod in ((2, "QPSK"), (4, "16QAM"), (6, "64QAM"), (8, "256QAM")):
        out["kodak24"][mod] = {}
        for db in (-2, 4, 10, 18):
            ema_rec = bench.run(rev.KODAK, rev.M1, db, k=32, bits=bits, matched=True)
            m.ema_priors.copy_(uni)
            seed_rows = []
            for seed in rev.SEEDS[rev.KODAK]:
                recs = []
                for idx, xb in enumerate(targets):
                    x = xb.to(rev.DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y, _, _ = rev.codec(m, x, db, 32, bits, rev.gen(seed * 100 + idx), matched=True)
                    recs.append(y.float().clamp(0, 1).cpu())
                ev = bench.evaluator.evaluate_dataset(recs, targets, refs)
                seed_rows.append(ev["per_sample"])
            m.ema_priors.copy_(saved_ema)
            uni_psnr = float(np.mean([r["psnr"] for r in seed_rows]))
            uni_lpips = float(np.mean([r["lpips"] for r in seed_rows]))
            out["kodak24"][mod][str(db)] = dict(
                ema_psnr=ema_rec["means"]["psnr"],
                uniform_psnr=uni_psnr,
                delta_psnr=ema_rec["means"]["psnr"] - uni_psnr,
                ema_lpips=ema_rec["means"]["lpips"],
                uniform_lpips=uni_lpips,
                delta_lpips=ema_rec["means"]["lpips"] - uni_lpips,
            )
    return out


def main() -> None:
    rev.setup()
    rev.gpu_setup()
    bench = rev.Bench()
    t0 = time.monotonic()

    # 1. Measure A800 + CPU E2E latency of CA-Polar-160 45-bit routing
    x1 = bench.dataset(rev.CLEAN)[1][:1].to(rev.DEV)
    m_sc = bench.model(rev.SC)
    samples = []
    for i in range(60):
        torch.cuda.synchronize(rev.DEV)
        st = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mp_codec_capolar(m_sc, x1, 8, "TDL-C", 93000 + i)
        torch.cuda.synchronize(rev.DEV)
        if i >= 10:
            samples.append(1000.0 * (time.perf_counter() - st))
    polar_lat = dict(**rev.timing(samples), warmup=10, device=torch.cuda.get_device_name(0), channel="TDL-C 8 dB", k=32)
    print(f"CA-Polar-160 E2E latency: median={polar_lat['median_ms']:.2f} ms", flush=True)

    # 2. Multipath CA-Polar-160 across TDL-C, TDL-A, 4-Tap + paired 95% CIs vs existing cached policies
    mp_polar = {}
    kodim23_polar = None
    for ds in (rev.KODAK, rev.CLEAN):
        mp_polar[ds] = {}
        for profile in rev.PROFILES:
            mp_polar[ds][profile] = {}
            for db in ((4, 8, 12, 16) if ds == rev.KODAK else (8, 12)):
                pol_cell = eval_polar_cell(bench, ds, db, profile)
                if "kodim23" in pol_cell:
                    roi = pol_cell.pop("kodim23")
                    kodim23_polar = dict(
                        per_seed=roi,
                        means={met: float(np.mean([r[met] for r in roi])) for met in ("psnr", "lpips", "full_psnr")},
                    )
                refs = {
                    p: bench.run(ds, rev.model_for_policy(p), db, profile=profile, policy=p)
                    for p in (rev.SYM, rev.BLOCK, rev.AMC, rev.EP, rev.VQS, rev.HLP)
                }
                cis = {
                    f"{POLAR_EP} minus {p}": rev.comparisons(pol_cell, refs[p])
                    for p in (rev.SYM, rev.BLOCK, rev.AMC, rev.EP, rev.VQS, rev.HLP)
                }
                mp_polar[ds][profile][str(db)] = dict(
                    row=rev.summarize(pol_cell),
                    paired_ci95=cis,
                )
                d_sym = cis[f"{POLAR_EP} minus {rev.SYM}"]["psnr"]
                d_rm = cis[f"{POLAR_EP} minus {rev.EP}"]["psnr"]
                print(
                    f"[Polar MP] {ds} {profile} {db}dB: PSNR={pol_cell['means']['psnr']:.3f} "
                    f"FER={pol_cell['control']['errors']}/{pol_cell['control']['frames']} "
                    f"vs Sym={d_sym['mean']:+.3f}[{d_sym['ci95_low']:+.3f},{d_sym['ci95_high']:+.3f}] "
                    f"vs RM14={d_rm['mean']:+.3f}",
                    flush=True,
                )

    # 3. Imperfect CSI CA-Polar-160 on TDL-C & 4-Tap (TDD & FDD) at 8 dB
    csi_polar = {}
    for ds in (rev.KODAK, rev.CLEAN):
        csi_polar[ds] = {}
        for profile in ("TDL-C", "4-Tap"):
            csi_polar[ds][profile] = {"TDD": {}, "FDD": {}}
            for fdd in (False, True):
                mode = "FDD" if fdd else "TDD"
                for nmse in rev.CSI_DB:
                    pol_cell = eval_polar_cell(bench, ds, 8, profile, nmse=nmse, fdd=fdd)
                    refs = {
                        p: bench.run(ds, rev.model_for_policy(p), 8, profile=profile, policy=p, nmse=nmse, fdd=fdd)
                        for p in (rev.SYM, rev.BLOCK, rev.AMC, rev.EP, rev.HLP)
                    }
                    cis = {
                        f"{POLAR_EP} minus {p}": rev.comparisons(pol_cell, refs[p])
                        for p in (rev.SYM, rev.BLOCK, rev.AMC, rev.EP, rev.HLP)
                    }
                    csi_polar[ds][profile][mode][str(nmse)] = dict(
                        row=rev.summarize(pol_cell),
                        paired_ci95=cis,
                    )
                print(f"[Polar CSI] Completed {ds} {profile} {mode}", flush=True)

    # 4. Selective-Fading UCLR Retrained Component Ablations on 3GPP TDL-C
    fading_abl = {}
    abl_models = (rev.M1, rev.M2, rev.ISO, rev.FLOOR, rev.NO, rev.HARD)
    for ds in (rev.KODAK, rev.CLEAN):
        fading_abl[ds] = {}
        for mode_lbl, bits, layout in (("block_16QAM", 4, "block"), ("adaptive_QAM_block", "adaptive", "block")):
            fading_abl[ds][mode_lbl] = {}
            for db in ((4, 8, 12) if ds == rev.KODAK else (8,)):
                cells = {m: eval_fading_ablation_cell(bench, ds, m, db, bits, layout) for m in abl_models}
                fading_abl[ds][mode_lbl][str(db)] = rev.table(cells, [(rev.M1, m) for m in abl_models[1:]])
                r_m1 = cells[rev.M1]["means"]["psnr"]
                r_iso = cells[rev.ISO]["means"]["psnr"]
                r_no = cells[rev.NO]["means"]["psnr"]
                r_hd = cells[rev.HARD]["means"]["psnr"]
                print(
                    f"[Fading Abl] {ds} {mode_lbl} {db}dB: N1={r_m1:.3f} NoSigma={r_iso:.3f} "
                    f"NoUCLR={r_no:.3f} HardML={r_hd:.3f}",
                    flush=True,
                )

    # 5. EMA vs Uniform Prior Check on 6,600-step M1
    prior_check = eval_prior_sensitivity(bench)
    max_d_psnr = max(
        abs(v["delta_psnr"])
        for mod_d in prior_check["kodak24"].values()
        for v in mod_d.values()
    )
    print(f"[Prior Check] Max |EMA - Uniform| PSNR diff = {max_d_psnr:.5f} dB", flush=True)

    doc = dict(
        status="COMPLETE",
        master_revision_sha256=rev.sha(rev.REPORT),
        elapsed_sec=time.monotonic() - t0,
        polar_control_latency=polar_lat,
        kodim23_capolar160=kodim23_polar,
        multipath_capolar160=mp_polar,
        imperfect_csi_capolar160=csi_polar,
        fading_tdlc_uclr_ablations=fading_abl,
        prior_ema_vs_uniform=prior_check,
    )
    rev.save(doc, SUPP_REPORT)
    print("Saved supplement:", SUPP_REPORT, rev.sha(SUPP_REPORT), flush=True)


if __name__ == "__main__":
    main()
