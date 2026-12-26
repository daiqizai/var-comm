"""Train10K staircase adaptation, fixed-rate comparisons and sparse pilot evaluation."""
import hashlib
import math
import os
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

from ..baselines import condition
from ..basis import RECT as CONFIG, STAIR
from ..bridge import (
    AnisotropicBridgeCovAlignDiT, ConditionalCovAlignDiT, sample_anisotropic_posterior_bridge,
)
from ..data import (
    atomic_json_dump, load_coco100_512_with_captions, load_ext400_with_labels,
    load_kodak24_256, rgb,
)
from ..env import RESULTS, RECTANGULAR as WARM, STAIRCASE as BEST
from ..lmmse import Slot, complex_lmmse, rayleigh, unpack, zero_decode_machine_metrics
from ..metrics import Rich8Evaluator, paired_bootstrap_ci
from ..models import adapter_state, load_adapter, rae_encode_batches, rae_decode_batches
from ..phy_ofdm_3gpp import (
    DATA, DATA_RE, DMRS, FD, PAYLOAD, PRBS, TONES, single_dmrs_tdlc,
)
from .common import SEED, calibrate, setup, train_images, validation
from .training import bridge_objective, image_loss

OUTPUT = RESULTS / "staircase_and_highdoppler.json"
BOOT, PIXELS = 5000, 3 * 256 * 256
TAU = {1024: 0.85, 2048: 0.40, 4096: 0., 8192: 0.}
SNRS = (0, 4, 8, 12)
RECT, AUTO = "Rectangular_Train4K_Auto", "Staircase_AnisoBridge_Auto"


def bridge(net, a, rx, tau):
    return sample_anisotropic_posterior_bridge(
        net, a.kron, *rx, steps=6, stochastic=tau > 0, tau_noise=tau, seed=2026)


def splits(dev):
    val = validation(dev)
    ext, labels, _ = load_ext400_with_labels()
    hr, captions, _ = load_coco100_512_with_captions(dev)
    coco = F.interpolate(hr, (256, 256), mode="bicubic", align_corners=False, antialias=True)
    tests = {"Ext200": (rgb(ext[200:400], dev), 909, labels[200:400], None),
             "Kodak24": (load_kodak24_256(dev), 606, None, None),
             "COCO100": (coco.clamp(0, 1), 707, None, captions)}
    train = train_images(10000)
    held = torch.cat([val] + [x for x, *_ in tests.values()])
    assert [len(train), len(val), *(len(v[0]) for v in tests.values())] == [10000, 64, 200, 24, 100]
    hashes = {hashlib.sha256(x).digest() for x in (255*held).round().byte().contiguous().cpu().numpy()}
    if any(hashlib.sha256(x).digest() in hashes for x in train):
        raise ValueError("Train10K contains a held-out image")
    return train, val, tests


def prepare(dev, train, val):
    m = setup(dev, val)
    models, bank = calibrate(m, train, prefixes=(4000,))
    m.old, m.new = models[4000], models[10000]
    m.old.rect = m.old.supports()
    m.new.rect = m.new.supports()
    m.new.stair = m.new.supports(staircase=True)
    m.net = AnisotropicBridgeCovAlignDiT(ConditionalCovAlignDiT(m.dit))
    m.warm = load_adapter(m.net, WARM)
    return m, bank


@torch.no_grad()
def validate(m, val, coeff):
    m.net.eval()
    scores = []
    for b, a in m.new.stair.items():
        rx, _ = rayleigh(a, coeff, Slot(val, b, 4, 555), 4)
        rec = rae_decode_batches(m.rae, m.w.inverse(bridge(m.net, a, rx, TAU[b])))
        scores.append(m.ev.lpips_fn(2*val-1, 2*rec-1).mean().item())
    return float(np.mean(scores))


def fine_tune(m, bank, train, val):
    k, net = m.new.kron, m.net
    val = val[:32]
    coeff = k.to_kronecker(m.w(rae_encode_batches(m.rae, val)))
    params = net.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=1.2e-4, weight_decay=1e-4, betas=(.9, .95))
    # There are 799 LR transitions between optimizer updates 1 and 800.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=799, eta_min=2e-5)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    # Exactly 520 staircase and 280 rectangular batches, balanced over budgets.
    schedule = list(m.new.stair.values()) * 130 + list(m.new.rect.values()) * 70
    rng.shuffle(schedule)
    history, best = {}, math.inf
    for step, a in enumerate(schedule, 1):
        net.train()
        ids = rng.integers(len(bank), size=48)
        y = bank[ids].to(val.device, dtype=torch.float32)
        snr = y.new_empty(len(y)).uniform_(0, 12)
        s = k.to_kronecker(y)
        rx, _ = rayleigh(a, s, Slot(y, a.b, 0, SEED+step), snr)
        loss, projected = bridge_objective(net, k, y, s, rx)
        if step % 2 == 0:
            target = rgb(train[ids[:8]], val.device)
            loss = loss + image_loss(m, projected, target, backprop=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if step < 800:
            scheduler.step()
        if step % 100 == 0:
            score = history[step] = validate(m, val, coeff)
            print("Val32 LPIPS", step, score, flush=True)
            if not math.isfinite(score):
                raise ValueError("Invalid validation score")
            if score < best:
                best = score
                m.best = adapter_state(net)
    tmp = BEST.with_suffix(f".{os.getpid()}.tmp")
    torch.save(m.best, tmp)
    tmp.replace(BEST)
    net.load_state_dict(m.best, strict=False)
    return dict(steps=800, staircase_steps=520, rectangular_steps=280, batch_size=48,
                lr_cosine=[1.2e-4, 2e-5], snr_db=[0, 12], validation_seed=555,
                warm_start=WARM.name, checkpoint=BEST.name,
                criterion="mean Auto LPIPS over four staircase budgets on Val64[:32] at 4 dB",
                val32_lpips=history, best_step=min(history, key=history.get))


def references(m, x, labels, captions):
    z = rae_encode_batches(m.rae, x, bs=32)
    return NS(x=x, z=z, labels=labels, coeff=m.new.kron.to_kronecker(m.w(z)),
              dino=m.ev.dino_tokens(x), clip=m.rich.encode_clip_img(x),
              text=m.rich.encode_text_refs(captions) if captions else None)


def evaluate(m, data, head, rx, power, human):
    """Path A always uses instantaneous LMMSE tokens. Only Path B sees the bridge."""
    n = len(human)
    z = m.w.inverse(rx[0])
    machine = zero_decode_machine_metrics(data.z[:n], z)
    pooled = F.normalize(z.mean(1), dim=-1)
    gallery = F.normalize(data.z.mean(1), dim=-1)
    hits = (pooled @ gallery.T).argmax(-1) == torch.arange(n, device=z.device)
    rec = rae_decode_batches(m.rae, m.w.inverse(human), bs=24)
    row = m.rich.evaluate(data.x[:n], rec, data.dino[:n], data.clip[:n], data.text, data.labels[:n] if data.labels is not None else None)
    row.update(zd_ret_top1=hits.float().cpu().numpy(), zd_seg_iou=machine["zd_seg_iou"],
               tx_symbol_power=power.cpu().numpy())
    if data.labels is not None:
        row["zd_cls1000_top1"] = (head(pooled).argmax(-1).cpu().numpy() == data.labels[:n]).astype(float)
    if any(v.shape != (n,) or not np.isfinite(v).all() for v in row.values()):
        raise ValueError("Invalid per-image metrics")
    return row


def summarize(rows, energy=None):
    """Shared image resamples. For NMSE recompute the ratio of sums on each draw."""
    n = len(next(iter(rows.values()))["tx_symbol_power"])
    idx = np.random.default_rng(SEED).integers(n, size=(BOOT, n))

    def intervals(row, base=None):
        out = {}
        for key, values in row.items():
            v = values.astype(np.float64)
            if base is not None:
                v = v - base[key]
            mean, draws = v.mean(), v[idx].mean(1)
            if key == "active_sse":
                key = "active_nmse"
                mean /= energy.mean()
                draws /= energy[idx].mean(1)
            if not np.isfinite(mean) or not np.isfinite(draws).all():
                raise ValueError(f"Nonfinite bootstrap for {key}")
            low, high = np.percentile(draws, [2.5, 97.5])
            out[key] = dict(mean=float(mean), ci95_low=float(low), ci95_high=float(high))
        return out

    report = dict(n=n, arms={name: intervals(row) for name, row in rows.items()})
    if energy is None:
        report["paired_auto_minus_arm"] = {
            name: intervals(rows[AUTO], row) for name, row in rows.items() if name != AUTO}
        report["paired_arm_minus_rectangular"] = {
            name: intervals(row, rows[RECT]) for name, row in rows.items() if name != RECT}
    else:
        report["paired_aware_minus_naive"] = intervals(rows["Aware"], rows["Naive"])
    return report


def run_r6(m, data, b, snr, seed):
    slot = Slot(data.x, b, snr, seed)
    rect, a = m.old.rect[b], m.new.stair[b]
    rx, power = rayleigh(rect, data.coeff, slot, snr)
    m.net.load_state_dict(m.warm, strict=False)
    legacy_tau = .85 if rect.g < 16 else 0.
    rows = {RECT: evaluate(m, data, m.old.head, rx, power, bridge(m.net, rect, rx, legacy_tau))}
    del rx
    rx, power = rayleigh(a, data.coeff, slot, snr)

    def score(y):
        return evaluate(m, data, m.new.head, rx, power, y)

    rows["Staircase_NoFlow"] = score(rx[0])
    rows["Staircase_Train4K_ZeroShot_Auto"] = score(bridge(m.net, a, rx, TAU[b]))
    m.net.load_state_dict(m.best, strict=False)
    modes = {t: score(bridge(m.net, a, rx, t)) for t in dict.fromkeys((0., .85, TAU[b]))}
    rows.update(Staircase_AnisoBridge_Det=modes[0.], Staircase_AnisoBridge_Stoch=modes[.85])
    rows[AUTO] = modes[TAU[b]]
    return dict(B_sym=b, snr_db=snr, cbr=b/PIXELS, auto_tau=TAU[b], rectangular_tau=legacy_tau,
                gamma_3d_mean=rx[2].mean().item(), **summarize(rows))
def run_r7(m, data, nr, snr, seed):
    """One observation per slot, shared by the three receivers including pilot and data noise."""
    n, a = min(100, len(data.x)), m.new.stair[PAYLOAD]
    clean = data.coeff[:n].flatten(1)[:, a.idx]
    dev = clean.device
    perm = torch.as_tensor(np.random.default_rng(SEED).permutation(DATA_RE)[:PAYLOAD], device=dev)
    p = a.p.view(-1, 2).mean(1)
    u = torch.view_as_complex((clean / a.std).reshape(n, PAYLOAD, 2).contiguous()) / math.sqrt(2)
    payload = p.sqrt() * u
    power = payload.abs().square().mean(1)
    # Fixed unit-energy filler. There is no slot gain or data-dependent receiver side information.
    grid = payload.new_full((n, DATA_RE), (1+1j)/math.sqrt(2))
    grid[:, perm] = payload
    h, est, err, noise, n0 = single_dmrs_tdlc(n, nr, snr, seed, dev)
    y = (h * grid[..., None] + noise)[:, perm]
    true, hat, sigma = h[:, perm], est[:, perm], err[perm]
    mse = (hat-true).abs().square().mean((1, 2)).cpu().numpy()
    rows = {}
    # Under independent Rx errors the denominator is p*(||h_hat||² + variance) + N0.
    for name, channel, variance in (("Naive", hat, 0.), ("Aware", hat, sigma), ("Oracle", true, 0.)):
        unit, gamma = complex_lmmse(y, channel, p, variance, n0)
        estimate = torch.view_as_real(unit).flatten(1) * math.sqrt(2) * a.std
        rx = unpack(a, estimate, gamma.repeat_interleave(2, dim=1), snr)
        rows[name] = evaluate(m, data, m.new.head, rx, power, bridge(m.net, a, rx, 0.))
        rows[name]["active_sse"] = (estimate-clean).double().square().sum(1).cpu().numpy()
    energy = clean.double().square().sum(1).cpu().numpy()
    report = summarize(rows, energy)
    delta = report["paired_aware_minus_naive"]["active_nmse"]
    return dict(seed=seed, nr=nr, snr_db=snr, N0=n0, predicted_sigma_e2=sigma.mean().item(),
                empirical_csi_mse=paired_bootstrap_ci(mse, n_boot=BOOT, seed=SEED),
                aware_lower_nmse=delta["mean"] < 0, aware_nmse_ci_below_zero=delta["ci95_high"] < 0,
                **report)


@torch.no_grad()
def experiments(m, tests, report):
    m.rich = Rich8Evaluator(m.ev, m.dev, m.conv)
    for name, (images, seed, labels, captions) in tests.items():
        data = references(m, images, labels, captions)
        r6 = report["R6"][name] = dict(channel_seed=seed, gallery_size=len(images), conditions={})
        for b in ((1024, 4096) if name == "COCO100" else STAIR):
            for snr in (SNRS if name == "Ext200" and b == 4096 else (4,)):
                key = condition(b, snr)
                r6["conditions"][key] = run_r6(m, data, b, snr, seed)
                print("R6", name, key, flush=True)
        if name != "COCO100":
            label = "Ext200_first100" if name == "Ext200" else name
            r7 = report["R7"][label] = dict(gallery_size=len(images))
            for nr in (1, 2):
                group = r7[f"Nt1_Nr{nr}"] = {}
                for snr in SNRS:
                    group[f"{snr}dB"] = run_r7(m, data, nr, snr, SEED + 10000*seed + 100*nr + snr)
                    print("R7", label, nr, snr, flush=True)
            r7["aware_lower_nmse_at_all_snrs"] = {
                key: all(row["aware_lower_nmse"] for row in group.values())
                for key, group in r7.items() if key.startswith("Nt1_")}
        del data


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.manual_seed(SEED)
    train, val, tests = splits(dev)
    m, bank = prepare(dev, train, val)
    training = fine_tune(m, bank, train, val)
    del bank
    m.net.eval()
    protocol = dict(seed=SEED, bootstrap_draws=BOOT, bootstrap_unit="image", bridge_steps=6,
                    bridge_seed=2026, supports_g_sp_dc=STAIR, rect_g_r=CONFIG,
                    train="train_15k[:10000], first 4000 for rectangular prior and head",
                    zero_shot="Train4K bridge with Train10K staircase moments and probe",
                    labels="Ext200 only", captions="COCO100 only", rayleigh_block_re=16,
                    mask_reference="clean RAE token foreground mask", det_tau=0., stoch_tau=.85,
                    train_overlap_check="no matching 256x256 RGB uint8 images in Val64 or test splits")
    radio = dict(profile="TR 38.901 TDL-C", delay_ns=300, velocity_kmh=120, fc_ghz=4.5,
                 doppler_hz=FD, scs_khz=30, n_prb=PRBS, symbols=14, B_sym=PAYLOAD, data_re=DATA_RE,
                 nt=1, support_g_sp_dc=STAIR[PAYLOAD], data_symbols=DATA, filler_re=DATA_RE-PAYLOAD,
                 dmrs="Type-1 Comb-2", pilot_symbol=DMRS, active_pilot_re=TONES//2, pilot_energy=1,
                 reserved_overhead=1/14, active_pilot_fraction=1/28, CBR_data=PAYLOAD/PIXELS,
                 CBR_eff=14*TONES/PIXELS, permutation_seed=SEED, power="ensemble, adjacent pair mean",
                 channel="Independent Rayleigh taps and Rx branches, J0 time covariance, diagonal OFDM",
                 path_b_tau=0., csi_errors="payload REs, averaged over receive branches",
                 active_nmse="sum of active squared errors / sum of clean active energies")
    report = dict(protocol=protocol, training=training, R6={}, R7=dict(protocol=radio))
    experiments(m, tests, report)
    atomic_json_dump(OUTPUT, report)
    print("Saved", OUTPUT, flush=True)
