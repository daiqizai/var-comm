"""Run with CUDA_VISIBLE_DEVICES=1. Default is full training and evaluation.

One frame has 16 subblocks of 4 pilots and 252 data symbols. Longer timing
experiments concatenate 256-symbol tiles, pay four pilots once and decode
all tiles. All held-out estimates use the phase12 batch order and draw seeds.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import roots_jacobi, roots_laguerre
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
import formal_common as fc
import oma_v2_models as om
import run_phase12_train_and_eval as old
import wlda_bussgang_v3 as v

D = v.DEVICE
OUT = ROOT / "results/step1_v3_validation.json"
SUITE = dict(C1=("awgn", 10., 2.), C2=("rapp_sspa", 12., 1.),
             C3=("middleton_a", 8., 2.), C4=("iq_phasenoise", 10., 2.),
             C5=("multipath_mismatch", 4., 2.))
SEEDS = dict(Kodak24=[7201, 7202, 7203, 7204, 7205], ImageNet_Ext200=[8201])
CACHED = {
    "LMMSE": ("subband_lmmse", "meta_lmmse_mcbr"),
    "V2": ("oma", "ours_a2_4ring_det_mcbr"),
    "Hua_4ring": ("hua_icl_4ring", "hua_icl_4ring_mcbr"),
    "Hua_ZC": ("hua_icl_zc", "hua_icl_zc_mcbr"),
    "Hua_Gauss": ("hua_icl_gauss", "hua_icl_gauss_mcbr"),
}


def save(result):
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    tmp.replace(OUT)


def gain(u, family, ibo):
    """Saleh input backoff is a drive attenuation at fixed reference input power."""
    t = u/10**(ibo/10)
    if family == "Rapp":
        return (1+t*t)**(-.25) * np.exp(1j*math.pi/3*t*t/(1+t*t))
    if family == "Saleh":
        return 10**(-ibo/20)*2.1587/(1+1.1517*t) * np.exp(1j*4.0033*t/(1+9.104*t))
    raise ValueError(family)


def beta_rule(a, b, n=48):
    x, w = roots_jacobi(n, b-1, a-1)
    return (1+x)/2, w/w.sum()


def gaussian_ls(fn, total):
    """Condition on subblock energy E, integrate shares V_i=U_i/E.

    For unit-normalized CN probes the shares are Dirichlet(1,1,1,1),
    independent of E. E=4 for local normalization, or 64 Beta(4,60)
    for phase12 frame normalization. Cross moment via V2/(1-V1).
    """
    e, we = (np.array([4.]), np.ones(1)) if total == 4 else beta_rule(4, 60)
    if total != 4:
        e *= total
    x, wx = beta_rule(1, 3)
    y, wy = beta_rule(1, 2)
    f = x*fn(e[:, None]*x)
    v2 = (1-x[:, None])*y
    f2 = v2*fn(e[:, None, None]*v2)
    mu = 4*we@(f@wx)
    second = we@((4*abs(f)**2+12*(f.conj()*(f2@wy)).real)@wx)
    return mu, max(0., float(second-abs(mu)**2)), (total-1)/(3*total) if total != 4 else .25


def theory(gain=gain, saleh_ibos=(1, 3)):
    u, w = roots_laguerre(256)
    co = v.pilots(False, 4, torch.device("cpu"))
    ratio = co.square().sum(-1).abs()/co.abs().square().sum(-1)
    assert ratio.max() < 1e-6
    two = np.repeat(np.array([.55, 1.30])**2, 2)
    powers = {"ZC": np.ones(4), "CO2": two/two.mean(), "CO4": v.quantile_powers()}
    ans = dict(powers={k: x.tolist() for k, x in powers.items()},
               max_gram_ratio=float(ratio.max()), min_delta_ratio=float((1-ratio**2).min()),
               max_condition=float(((1+ratio)/(1-ratio)).max()), learned_pilot_floats=0,
               documentation="Complex pairs [real,imag]. Gauss-Laguerre 256, Dirichlet Gauss-Jacobi 48. "
               "LS MSE = squared bias + sampling variance + N0 E[1/E]. N0 at 12 dB.",
               PA={})
    for family, ibos in [("Rapp", [0, 1, 2, 4, 6]), ("Saleh", saleh_ibos)]:
        for ibo in ibos:
            fn = functools.partial(gain, family=family, ibo=ibo)
            alpha = w@(u*fn(u))
            data = {k: ((x*fn(x)).mean(), 0., .25) for k, x in powers.items()}
            data["Gaussian_R4"] = gaussian_ls(fn, 4)
            data["Gaussian_frame64"] = gaussian_ls(fn, 64)
            rows = {}
            for name, (mu, var, inv) in data.items():
                bias = mu-alpha
                rows[name] = dict(bias=[bias.real, bias.imag], abs_bias=abs(bias),
                                  sampling_variance=var, mse_noiseless=abs(bias)**2+var,
                                  mse_12dB=abs(bias)**2+var+10**(-1.2)*inv)
            ans["PA"][f"{family}_{ibo}"] = dict(alpha=[alpha.real, alpha.imag], pilots=rows)
    return ans


def iq_coefficients(irr=None):
    a = math.radians(7)
    mu = complex(math.cos(a), .22*math.sin(a))
    nu = complex(.22*math.cos(a), -math.sin(a))
    if irr is not None:
        nu *= abs(mu)/abs(nu)*10**(-irr/20)
    norm = math.hypot(abs(mu), abs(nu))
    return mu/norm, nu/norm


def nonlinear(x, family, ibo):
    t = x.abs().square()/10**(ibo/10)
    if family == "Saleh":
        return x*(10**(-ibo/20)*2.1587/(1+1.1517*t))*torch.exp(1j*4.0033*t/(1+9.104*t))
    return x*(1+t*t)**(-.25)*torch.exp(1j*math.pi/3*t*t/(1+t*t))


def channel(x, condition, gen, state=None):
    if condition in SUITE:
        name, snr, ibo = SUITE[condition]
        return om.apply_literature_named_channel(x, name, snr_db=snr, ibo_db=ibo,
                                                  generator=gen, channel_state=state)[0]
    assert (x.abs().square().mean((1, 2))-1).abs().max() < 1e-5
    if condition.startswith("IRR") or condition == "OFDM_IQ":
        theta = om.sample_literature_channel_state(len(x), "iq_phasenoise", D, gen)["theta"]
        mu, nu = iq_coefficients(int(condition[3:]) if condition.startswith("IRR") else None)
        # Sixteen frequency bins per OFDM symbol, including DC and Nyquist.
        mirror = x.flip(1).roll(1, 1) if condition == "OFDM_IQ" else x
        z = torch.exp(1j*theta)*(mu*x+nu*mirror.conj())
        snr = 10.
    elif condition.startswith("Saleh"):
        z, snr = nonlinear(x, "Saleh", int(condition[-1])), 12.
    elif condition == "OFDM_Rapp":
        time_domain = torch.fft.ifft(x, dim=1, norm="ortho")
        z = torch.fft.fft(nonlinear(time_domain, "Rapp", 1), dim=1, norm="ortho")
        snr = 12.
    else:
        raise ValueError(condition)
    re, im = [torch.randn(x.shape, generator=gen, device=D) for _ in range(2)]
    return z + torch.complex(re, im)*math.sqrt(.5*10**(-snr/10))


def nominal(cond):
    if cond == "C5":
        return 13.
    if cond in SUITE:
        return SUITE[cond][1]
    return 10. if cond.startswith("IRR") or cond == "OFDM_IQ" else 12.


def genie(x, m, cond, g, correction=False):
    """Genie knows the channel law/state, never the realized additive noise or source."""
    name, snr, ibo = SUITE[cond]
    b = len(x)
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
    z = fc.swin_encode_320(m.encoder, m.decoder, x, x.new_full((b,), nominal(cond)), 32)
    s, amp, grid = om.pack_kch_to_frames(z.index_select(1, ids))
    p = v.pilots(True, 4, D).expand(len(s), -1, -1)
    st = om.sample_literature_channel_state(len(s), name, D, g)
    y = channel(torch.cat([p, s], -1), cond, g, st)
    d = y[..., 4:]
    n = 10**(-snr/10)
    if cond == "C2":
        u, w = roots_laguerre(256)
        a = gain(u, "Rapp", ibo)
        h = complex(w@(u*a))
        n += float(w@(u*abs(a)**2)-abs(h)**2)
        if correction:
            _, ls, _, _ = om.subband_robust_lmmse_var(p, y[..., :4], d)
            h = ls.unsqueeze(-1)*h/complex(gain(1., "Rapp", ibo))
    elif cond == "C5":
        h = st["H_sb"].unsqueeze(-1)
    elif cond == "C4":
        mu, nu = iq_coefficients()
        a = torch.exp(1j*st["theta"])*mu
        c = torch.exp(1j*st["theta"])*nu
        diff = abs(mu)**2-abs(nu)**2
        sh = (a.conj()*(diff+n)*d-c*(diff-n)*d.conj())/((1+n)**2-4*abs(mu*nu)**2)
    else:
        h = 1.
    if cond != "C4":
        h = torch.as_tensor(h, dtype=torch.complex64, device=D)
        sh = h.conj()/(h.abs().square()+n)*d
    zk, _ = om.unpack_frames_to_kch(sh, torch.zeros_like(sh.real), amp, grid)
    rec = torch.zeros_like(z).index_copy(1, ids, zk)
    return fc.swin_decode_320(m.encoder, m.decoder, rec, x.new_full((b,), snr))


class Dataset:
    def __init__(self, name, evaluator):
        self.name = name
        self.eval = evaluator
        self.kodak = name == "Kodak24"
        if self.kodak:
            _, self.raw, t = fc.load_kodak24_fullres()
            self.gt = [x.to(D) for x in t]
            self.refs = evaluator.precompute_references(self.raw)
        else:
            self.raw, labels, self.ids = fc.load_imagenet_ext200()
            self.gt = torch.from_numpy(self.raw).to(D).float()/255
            self.refs = evaluator.precompute_references(self.raw, gt_labels=labels)
        groups = {}
        for i, x in enumerate(self.gt):
            groups.setdefault(tuple(x.shape[-2:]), []).append(i)
        size = 3 if self.kodak else 25
        self.groups = [ix[j:j+size] for ix in groups.values() for j in range(0, len(ix), size)]

    def batches(self):
        for ix in self.groups:
            yield ix, torch.cat([self.gt[i] for i in ix]) if self.kodak else self.gt[ix]

    def metrics(self, recs):
        images = recs if self.kodak else torch.cat(recs)
        return self.eval.evaluate_dataset(images, self.gt, self.refs)["per_sample"]


def aggregate(draws):
    per = {k: np.mean([d[k] for d in draws], axis=0) for k in draws[0]}
    return dict(means={k: round(float(x.mean()), 6) for k, x in per.items()},
                by_seed=[{k: float(np.mean(x)) for k, x in d.items()} for d in draws],
                per_sample={k: per[k].tolist() for k in ("psnr", "lpips")})


def packetize(w, payload):
    """Vectorized Thangaraj parity generation for many independent transport blocks.
    Audit against phase12 for every MCS before use. All blocks include NR CRC.
    """
    rows, cols = w.bm.shape
    k = cols-rows
    cw = np.zeros((cols, len(payload), w.Z), np.uint8)
    poly = {"16": 0x11021, "24A": 0x1864cfb}[w.poly]
    length = w.B-w.A
    # Mirror installed py3gpp nrCRCEncode in parallel across blocks.
    crc = np.zeros(len(payload), np.uint32)
    for bit in payload.T:
        crc = (crc << 1) ^ ((((crc >> (length-1)) & 1) ^ bit)*poly)
    extra = ((crc[:, None] >> np.arange(length-1, -1, -1)) & 1).astype(np.uint8)
    msg = np.pad(np.c_[payload, extra], ((0, 0), (0, w.K-w.B)))
    cw[:k] = msg.reshape(len(payload), k, w.Z).transpose(1, 0, 2)

    def parity(row, stop):
        ans = np.zeros_like(cw[0])
        for j in np.flatnonzero(w.bm[row, :stop] >= 0):
            ans ^= np.roll(cw[j], -int(w.bm[row, j]), axis=1)
        return ans

    shift = w.bm[1 if w.bm[2, k] == -1 else 2, k]
    cw[k] = np.roll(np.bitwise_xor.reduce([parity(i, k) for i in range(4)], axis=0), int(shift), 1)
    for i in range(3):
        cw[k+i+1] = parity(i, k+i+1)
    for i in range(4, rows):
        cw[k+i] = parity(i, k+4)
    bits = cw[2:].transpose(1, 0, 2).reshape(len(payload), -1)[:, w.rm_map]
    idx = bits.reshape(len(payload), -1, w.q) @ (1 << np.arange(w.q-1, -1, -1))
    return w.const[idx]


def prepare_digital(dataset, engine, k=32, r=4, ladder_tag=None):
    frames = (6 if dataset.kodak else 1)*(k//32)
    ladders = engine.get_bpg_ladders(list(dataset.raw), ladder_tag or ("kodak24" if dataset.kodak else "imagenet_ext200_v3_clean"))
    codes = old.get_nr_var_codecs(engine, 4*(256-r))
    packets = [{} for _ in ladders]
    for mcs, w in codes.items():
        blocks, selected = [], []
        for i, lad in enumerate(ladders):
            cap = frames*4*w.A
            row = next((entry for entry in reversed(lad) if entry["bits"] <= cap), None)
            if row is None:
                continue
            rng = np.random.default_rng([20261234, i, mcs, frames])
            pad = rng.integers(0, 2, cap-row["bits"], dtype=np.uint8)
            blocks.append(np.r_[row["bit_arr"], pad].reshape(-1, w.A))
            selected.append((i, row))
        if not blocks:
            continue
        payload = np.concatenate(blocks)
        qam = packetize(w, payload)
        assert np.array_equal(qam[:2], w.encode_and_modulate(payload[:2]))
        for (i, row), symbols in zip(selected, np.split(qam, len(selected))):
            s = symbols.T.copy().reshape(frames, 16, 256-r)
            delta = (row["rec_u8"].astype(float)-dataset.raw[i])/255.
            packets[i][mcs] = (s, row, float(-10*np.log10(np.mean(delta**2))))
    return packets, codes


def decode(w, obs, var, row, limit, early=False):
    """Phase12 max-log detector with explicit pre-rate-recovery LLR clipping.
    Stop an oracle-only trial at the first failed TB, since the image is then lost.
    """
    used = math.ceil(row["bits"]/w.A)
    good = hits = 0
    for i in range(used):
        dist = abs(obs[i, :, None]-w.const)**2
        llr = np.stack([dist[:, label == 1].min(1)-dist[:, label == 0].min(1)
                        for label in w.labels.T], axis=1)
        soft = np.clip(llr/np.maximum(var[i, :, None], 1e-6), -limit, limit)
        buf = np.zeros(w.N+2*w.Z, dtype=np.float32)
        np.add.at(buf, w.rm_map+2*w.Z, soft.ravel())
        buf[w.B:w.K] = 64.
        w.decoder(buf, w.Z, len(w.bm), w.start, w.cols, w.shifts, 20)
        u = (buf[:w.B] < 0).astype(np.uint8)
        # Oracle scoring and the post-decode integrity audit alone use source bits.
        expected = row["bit_arr"][i*w.A:(i+1)*w.A]
        equal = np.array_equal(u[:len(expected)], expected)
        if early and not equal:
            return False, None
        crc_ok = np.array_equal(fc._crc_encode(u[:w.A], w.poly), u)
        good += crc_ok
        hits += crc_ok and equal
        if early and hits != i+1:
            return False, None
    return hits == used, 1-good/used


DIGITAL = ["BPG_pilot", "BPG_EVM_clip12", "BPG_oracle_MCS"]


def digital_image(engine, codes, packets, target, cond, gen, *, k=32, r=4, device=D,
                  link=channel, law=None, stale_db=None):
    frames = target.shape[-1]*target.shape[-2]//65536*(k//32)
    p = v.pilots(True, r, device).expand(frames, -1, -1)
    state = om.sample_literature_channel_state(frames, law or SUITE[cond][0], device, gen)
    # Same preceding sounding frame for both causal methods. EVM uses a public
    # unit-power Gaussian reference, never an unsent image symbol.
    ref = torch.complex(*[torch.randn(frames, 16, 256-r, device=device, generator=gen)
                          for _ in range(2)])/math.sqrt(2)
    probe = torch.cat([p, ref], -1)
    probe = probe/probe.abs().square().mean((1, 2), True).sqrt()
    y = link(probe, cond, gen, state)
    est, _, ev, _ = om.subband_robust_lmmse_var(p, y[..., :r], y[..., r:])
    pilot = (1-ev)/ev.clamp_min(1e-4)
    # Retain the phase12 stale 13 dB CQI on C5 for both causal choices.
    unbiased = est/(1-ev[..., None].clamp_max(.95))
    evm = probe[..., r:].abs().square().mean(-1)/(unbiased-probe[..., r:]).abs().square().mean(-1).clamp_min(1e-6)
    if stale_db is None and cond == "C5":
        stale_db = 13
    choices = [engine.select_mcs_miesm(10**(stale_db/10) if stale_db is not None else a.cpu().numpy(), margin_db=1.15)
               for a in (pilot, evm)]
    start = gen.get_state()
    # Reserve one common physical draw, independent of rates, decoder or source outage.
    link(probe, cond, gen, state)
    local = torch.Generator(device=device)
    decoded = {}
    cache = {}

    def try_mcs(index, limit, early):
        key = index, limit
        if key in decoded:
            return decoded[key]
        if index not in packets:
            return None, 1.
        s, row, _ = packets[index]
        if index not in cache:
            tx = torch.cat([p, torch.from_numpy(s).to(device)], -1)
            tx = tx/tx.abs().square().mean((1, 2), True).sqrt()
            rx = link(tx, cond, local.set_state(start), state)
            sh, _, error, _ = om.subband_robust_lmmse_var(p, rx[..., :r], rx[..., r:])
            g = 1-error.clamp(1e-4, .95)
            obs = sh/g[..., None]
            var = (error/g)[..., None].expand_as(sh.real)
            cache[index] = [a.reshape(4*(256-r), frames*4).T.contiguous().cpu().numpy() for a in (obs, var)]
        ok, bler = decode(codes[index], *cache[index], row, limit, early)
        decoded[key] = row if ok else None, bler
        return decoded[key]

    results = [try_mcs(i, cap, False) for i, cap in zip(choices, [50, 12])]
    # Same clipped detector as EVM. Ordering by achievable BPG PSNR proves no
    # lower-ranked candidate can beat the first success, even for nonmonotone BLER.
    tested = 0
    for i in sorted(packets, key=lambda j: packets[j][2], reverse=True):
        tested += 1
        row, _ = try_mcs(i, 12, True)
        if row is not None:
            choices.append(i)
            results.append((row, 0.))
            break
    else:
        choices.append(-1)
        results.append((None, None))
    for j, ((row, bler), mcs) in enumerate(zip(results, choices)):
        info = dict(mcs=mcs, outage_pct=100.*(row is None))
        if j < 2:
            info.update(tb_bler=bler, source_rate_outage_pct=100.*(mcs not in packets))
        else:
            info.update(candidates_tested=tested)
        rec = torch.from_numpy(row["rec_u8"]).float()/255 if row is not None else torch.full(target.shape, .5)
        yield rec.unsqueeze(0), info


def digital(dataset, prepared, cond):
    engine, (packets, codes) = prepared
    draws = {name: [] for name in DIGITAL}
    for seed in SEEDS[dataset.name]:
        gen = torch.Generator(device=D).manual_seed(seed)
        batch = {name: [] for name in DIGITAL}
        for i, target in enumerate(dataset.raw):
            for tag, result in zip(DIGITAL, digital_image(engine, codes, packets[i], target, cond, gen)):
                batch[tag].append(result)
        for tag, items in batch.items():
            recs, stats = zip(*items)
            per = dataset.metrics(list(recs))
            per.update({k: [s[k] for s in stats] for k in stats[0]})
            draws[tag].append(per)
    return {name: aggregate(items) for name, items in draws.items()}


def gate_stats(gates):
    g = torch.cat(gates).float().flatten()
    return dict(n=g.numel(), mean=float(g.mean()), nonzero_pct=float(100*(g > 0).float().mean()),
                saturated_pct=float(100*(g >= 1).float().mean()))


def run_model(tag, models, x, cond, g):
    nom = nominal(cond)

    def ch(tx):
        return channel(tx, cond, g)

    if tag == "Official":
        name, snr, ibo = SUITE[cond]
        return old.eval_official_swinjscc_mcbr(models["Official"], x, name, snr_db=snr,
                                               ibo_db=ibo, generator=g), {}
    if tag in ("Official_genie", "Tuned_genie", "ZC_Bussgang"):
        m = models["Official" if tag == "Official_genie" else "LMMSE"]
        return genie(x, m, cond, g, tag == "ZC_Bussgang"), {}
    if tag == "Official_LMMSE":
        tag = "Official"
    if tag == "V2_WLDA" or tag in CACHED or tag == "Official":
        m = models["V2" if tag == "V2_WLDA" else tag]
        return m.forward_codec(x, ch, tx_nominal_snr_db=nom, flow_steps=0, alpha=0.,
                               eq_mode="wlda_closedform" if tag == "V2_WLDA" else "full", return_audit=True)
    if tag == "V3_WLDA":
        m = models[v.FAST]
        ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
        z = fc.swin_encode_320(m.encoder, m.decoder, x, x.new_full((len(x),), nom), 32)
        s, amp, grid = v.pack(z.index_select(1, ids), 32, 4)
        p = v.pilots(False, 4, D).expand(len(s), -1, -1)
        rx = ch(torch.cat([p, s], -1))
        a = v.wl_anchor(p, rx[..., :4], rx[..., 4:], *m.oma.tau)
        zk, _ = v.unpack(a["s_anchor"], torch.zeros_like(s.real), amp, grid)
        snr = a["snr"].reshape(len(x), -1).mean(1)
        return fc.swin_decode_320(m.encoder, m.decoder, torch.zeros_like(z).index_copy(1, ids, zk), snr), {
            "g_wl": a["gate"], "smoothing": a["blend"]}
    return v.forward(models[tag], x, ch, nom)


def evaluate(dataset, models, tag, cond):
    draws, gates, smoothing = [], [], []
    for seed in SEEDS[dataset.name]:
        gen = torch.Generator(device=D).manual_seed(seed)
        recs = [None]*len(dataset.gt)
        for ix, x in dataset.batches():
            y, out = run_model(tag, models, x, cond, gen)
            for i, item in zip(ix, y.split(1)):
                recs[i] = item
            gate = out.get("g_wl", out.get("g_wl_nf"))
            if gate is not None:
                gates.append(gate.flatten())
            if "smoothing" in out:
                smoothing.append(out["smoothing"].flatten())
        draws.append(dataset.metrics(recs))
    result = aggregate(draws)
    if gates:
        result["gate"] = gate_stats(gates)
    if smoothing:
        result["mean_smoothing"] = float(torch.cat(smoothing).mean())
    return result


def circularity(dataset, model):
    frames = []
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
    for _, x in dataset.batches():
        z = fc.swin_encode_320(model.encoder, model.decoder, x, x.new_full((len(x),), 10.), 32)
        frames.append(om.pack_kch_to_frames(z.index_select(1, ids))[0])
    s = torch.cat(frames)
    t = v.rotate(s)
    assert torch.equal(s.abs(), t.abs()) and torch.equal(s, v.rotate(t, True))
    out = dict(n=len(s), exact_magnitudes=True, exact_inverse=True)
    for name, x in [("raw", s), ("scrambled", t)]:
        eta = .5*x.square().mean(-1).mean(-1).abs()
        out[name] = dict(mean=float(eta.mean()), p95=float(eta.quantile(.95)), maximum=float(eta.max()))
    out["below_0.010"] = out["scrambled"]["mean"] < .010
    return out


def latency_functions(tag, model, source):
    nd = source.shape[-1]
    tiles = (nd+4)//256
    bh, bw = (1, 1) if tiles == 1 else (1, 2) if tiles == 2 else (2, 2)
    ids = torch.tensor(fc.SWIN_NESTED_96[:32], device=D)
    amp = om.quantize_frame_amp_10bit(torch.ones(1, 1, 1, device=D))
    if tag == "V2":
        p = model.oma.get_unit_probes(4, device=D)[0]
    else:
        p = v.pilots(tag == "LMMSE", 4, D)
    p = p.unsqueeze(0)
    scramble = tag in (v.FAST, v.HUA)
    y = torch.cat([p, v.rotate(source) if scramble else source], -1)
    y = y + .1*torch.randn_like(y)

    def equalize():
        args = p, y[..., :4], y[..., 4:]
        if tag == "LMMSE":
            s, _, err, snr = om.subband_robust_lmmse_var(*args)
            sig = err.sqrt().unsqueeze(-1).expand_as(s.real)
        elif tag == v.HUA:
            s, sig, snr = model.icl_eq(*args)
        else:
            o = model.oma(*args)
            s, sig, snr = o["s_hat"], o["sigma_sym"], o["est_snr_db"]
        return v.rotate(s, True) if scramble else s, sig, snr

    def full():
        s, sig, snr = equalize()
        if tiles == 1:
            z, _ = om.unpack_frames_to_kch(s, sig, amp, (1, 1, 1, 1, 4))
        else:
            # One shared 4-pilot prefix. Only the last tile is punctured.
            def to_grid(a):
                flat = a.reshape(16, tiles, 256, 2).permute(1, 0, 2, 3).reshape(tiles, 4096, 2)
                restored = flat.index_select(1, om._get_subband_interleave_perm(D)[1])
                tokens = restored.view(tiles, 16, 256, 2).transpose(1, 2).reshape(bh, bw, 16, 16, 32)
                return tokens.permute(4, 0, 2, 1, 3).reshape(1, 32, 16*bh, 16*bw)
            z = to_grid(torch.view_as_real(torch.nn.functional.pad(s*amp, (0, 4))))*fc.SWIN_RATE_RMS[32]
            to_grid(torch.nn.functional.pad(sig, (0, 4), value=1.).unsqueeze(-1).expand(-1, -1, -1, 2))
        latent = z.new_zeros((1, 320, bh*16, bw*16)).index_copy(1, ids, z)
        return fc.swin_decode_320(model.encoder, model.decoder, latent, snr)

    return equalize, full


def latency(models, baseline):
    tags = ["LMMSE", "V2", v.HUA, v.FAST]
    ans = dict(pre_run_gpu=baseline, warmup=10, repeats=40, precision="FP32, eager, synchronized wall time",
               protocol="one frame, native pilots, rotating method order, all payload tiles decoded", lengths={})
    for nd in (252, 508, 1020):
        source = torch.randn(1, 16, nd, device=D, dtype=torch.complex64)
        methods = {tag: latency_functions(tag, models[tag], source) for tag in tags}
        table = {tag: {} for tag in tags}
        for part, key in enumerate(["equalizer_ms", "full_rx_ms"]):
            elapsed = {t: [] for t in tags}
            for i in range(-10, 40):
                for j in range(len(tags)):
                    tag = tags[(i+j) % len(tags)]
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    res = methods[tag][part]()
                    torch.cuda.synchronize()
                    duration = (time.perf_counter_ns()-start)*1e-6
                    if i >= 0:
                        elapsed[tag].append(duration)
                    del res
            for tag in tags:
                table[tag][key] = float(np.median(elapsed[tag]))
                table[tag][key+"_p90"] = float(np.percentile(elapsed[tag], 90))
        ans["lengths"][str(nd)] = table
        print("timing", nd, table, flush=True)
    base = ans["lengths"]["252"]
    ans["under_19_ms"] = base[v.FAST]["full_rx_ms"] < 19
    ans["beats_hua_252"] = base[v.FAST]["full_rx_ms"] < base[v.HUA]["full_rx_ms"]
    ans["equalizer_1020_over_252"] = {
        tag: ans["lengths"]["1020"][tag]["equalizer_ms"]/base[tag]["equalizer_ms"] for tag in tags}
    return ans


def load_models(result):
    models = {}
    result["checkpoints"] = {}
    for name, (variant, filename) in CACHED.items():
        model = om.build_seeded_codec(20261234, variant, use_flow=False, device=D)
        path = v.CKPT/(filename+".pt")
        meta = om.load_verified_ckpt(model, path, D)
        models[name] = model.eval()
        result["checkpoints"][name] = dict(filename=path.name, sha256=v.sha(path), manifest=meta)
    models["Official"] = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=D).eval()
    cal = v.calibrate(fc.load_imagenet_train_val()[1])
    result["gate_calibration"] = cal
    for name in v.MODELS:
        model = v.build(name, cal)
        meta = v.load(model, name)
        if meta["calibration"] != cal or meta["code_sha256"] != v.sha(v.__file__):
            raise RuntimeError("Code or calibration mismatch in "+name)
        models[name] = model.eval()
        path = v.CKPT/(name+".pt")
        result["checkpoints"][name] = dict(filename=path.name, sha256=v.sha(path), manifest=meta)
    # True pre-training receiver, independent of the post-training analytical ablation.
    models["Step0"] = v.build(v.FAST, cal).eval()
    return models


def paired(rows):
    out = {}
    for a, b in [(v.FAST, v.HUA), (v.FAST, v.ZFAST), (v.HUA, v.ZHUA), (v.ZFAST, v.ZHUA),
                 (v.FAST, "V2"), (v.FAST, "Hua_4ring"), (v.CTX, v.BLIND),
                 ("V3_WLDA", "V2_WLDA"), (v.FAST, "LMMSE")]:
        if a not in rows or b not in rows:
            continue
        out[f"{a} minus {b}"] = {
            k: fc.paired_bootstrap_ci(np.array(rows[a]["per_sample"][k])-rows[b]["per_sample"][k])
            for k in ("psnr", "lpips")}
    return out


def decomposition(c1):
    # Path through the equalizer and perfect-CSI controls. Keep the final
    # V3 receiver change separate from the backbone term.
    path = ["Official", "Official_LMMSE", "Official_genie", "Tuned_genie", "LMMSE", v.FAST]
    vals = [c1[tag]["means"]["psnr"] for tag in path]
    return dict(path=path, successive_deltas_dB=np.diff(vals).tolist(), total_dB=vals[-1]-vals[0],
                official_to_lmmse_dB=vals[-2]-vals[0],
                three_terms_dB=dict(official_to_perfect_punctured=vals[2]-vals[0],
                                    backbone_at_perfect_CSI=vals[3]-vals[2],
                                    estimated_LMMSE_penalty=vals[4]-vals[3]))


def plan():
    standard = [*v.MODELS, *CACHED, "Official", "Official_LMMSE", "Official_genie", "Tuned_genie",
                "V2_WLDA", "V3_WLDA", "Step0"]
    grid = {c: standard + (["ZC_Bussgang"] if c == "C2" else []) for c in SUITE}
    diag = ["V2_WLDA", "V3_WLDA", "LMMSE", v.HUA, v.FAST, "V2"]
    for irr in [12, 16, 20, 24, 28, 32]:
        grid[f"IRR{irr}"] = diag
    for name in ("Saleh1", "Saleh3", "OFDM_Rapp", "OFDM_IQ"):
        grid[name] = diag + [v.ZFAST, v.ZHUA, "Hua_4ring"]
    return grid


def summary(result):
    for name, section in result["metrics"].items():
        print(name, "PSNR (dB)", *SUITE)
        for tag in section["C1"]:
            print(f"{tag:36}", " ".join(f'{section[c][tag]["means"]["psnr"]:.3f}' for c in SUITE))


def identity():
    return {str(path.relative_to(ROOT)): v.sha(path) for path in [
        Path(__file__).resolve(), Path(v.__file__), Path(fc.__file__), Path(om.__file__),
        Path(old.__file__), ROOT/"results/results_trackA_phase3_complete.json",
        ROOT/"tests/test_tracka_swin_oma_flow.py"]}


def data_audit():
    train, val = fc.load_imagenet_train_val()
    images, _, ids = fc.load_imagenet_ext200()
    hashes = [{hashlib.sha256(x).digest() for x in data} for data in (train, val, images)]
    assert not any(hashes[i] & hashes[j] for i, j in [(0, 1), (0, 2), (1, 2)])
    return dict(train=len(train), val=len(val), external=len(ids), pixel_overlap=0,
                external_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())


@torch.no_grad()
def benchmark(mode):
    gpu = v.gpu_check()
    if OUT.exists():
        result = json.loads(OUT.read_text())
        if result["source_sha256"] != identity():
            raise RuntimeError("Source changed since previous run. Preserve previous results separately before rerun.")
    else:
        result = dict(status="IN_PROGRESS", source_sha256=identity(), software=dict(torch=str(torch.__version__)),
                      gpu=gpu, seeds=SEEDS, data=data_audit(), pretrained_sha256=v.sha(fc.get_swin_pretrained_ckpt()),
                      conditions=SUITE, rate_k=32, R=4, AGC="phase12 ideal 10-bit per frame",
                      theory=theory(), metrics={}, circularity={}, paired_ci95={}, C1_decomposition={},
                      protocol={
                          "digital": "4x1008 symbols/frame, 27 MCS, 1.15 dB margin, fresh causal Gaussian sounding "
                          "in addition to data, shared noise and state across MCS. Stale C5 CQI=13 dB. "
                          "LLR limits 50 pilot, 12 EVM and oracle. Oracle maximizes successfully decoded BPG PSNR "
                          "per image/draw. Oracle mcs=-1 on total outage. Padding fixed per image and MCS.",
                          "genie": "Punctured ZC, known linear channel and noise variance, "
                          "WL MMSE for IQ, Gaussian Bussgang gain and distortion for PA. Tuned backbone is meta_lmmse.",
                          "OOD": "IRR preserves IQ phase, 10 dB. Saleh drive scaled by 10^(-IBO/20), "
                          "12 dB. OFDM uses unitary 16-bin IFFT/FFT or conjugated (-k mod 16), no CP or fading.",
                          "Step0": "official weights and zero residual. V3_WLDA uses the trained V3 backbone.",
                          "CI": "paired percentile bootstrap, 5000 replicates over images after averaging draws"})
        save(result)
    if mode != "digital":
        previous = result.get("checkpoints")
        models = load_models(result)
        if previous and previous != result["checkpoints"]:
            raise RuntimeError("Checkpoint identity changed")
        if "latency" not in result:
            if gpu["utilization_pct"] > 5:
                raise RuntimeError("GPU 1 is busy. Rerun evaluation when idle.")
            result["latency"] = latency(models, gpu)
            save(result)
    evaluator = fc.FormalMetricEvaluator(D)
    for name in SEEDS:
        ds = Dataset(name, evaluator)
        section = result["metrics"].setdefault(name, {})
        if not all("BPG_oracle_MCS" in section.get(c, {}) for c in SUITE):
            engine = fc.Authentic5GNRLDPCEngine()
            prepared = engine, prepare_digital(ds, engine)
            for cond in SUITE:
                rows = section.setdefault(cond, {})
                if "BPG_oracle_MCS" not in rows:
                    rows.update(digital(ds, prepared, cond))
                    print("digital", name, cond, [rows[t]["means"]["psnr"] for t in DIGITAL], flush=True)
                    save(result)
            del prepared
        if mode == "digital":
            continue
        result["circularity"][name] = {tag: circularity(ds, models[tag]) for tag in ("V2", v.FAST)}
        result["paired_ci95"][name] = {}
        for cond, tags in plan().items():
            rows = section.setdefault(cond, {})
            for tag in tags:
                if tag in rows:
                    continue
                start = time.monotonic()
                rows[tag] = evaluate(ds, models, tag, cond)
                print(name, cond, tag, rows[tag]["means"]["psnr"], round(time.monotonic()-start, 2), flush=True)
                save(result)
            result["paired_ci95"][name][cond] = paired(rows)
        result["C1_decomposition"][name] = decomposition(section["C1"])
    if mode != "digital":
        result["status"] = "COMPLETE"
        summary(result)
    save(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("all", "train", "digital", "eval"), default="all")
    args = cli.parse_args()
    if args.stage in ("all", "train"):
        v.train_all()
        torch.cuda.empty_cache()
        time.sleep(3)
    if args.stage != "train":
        benchmark(args.stage)


if __name__ == "__main__":
    main()
