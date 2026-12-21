"""Observation 1. Prior index changes and free-running entropy desynchronization."""
import math
import numpy as np
import torch
from dataclasses import replace
from neural_r1.frozen import load, dump, ycbcr2rgb, rgb2ycbcr, round_and_to_int8
from neural_r1.s2_plh_codec import S2PLHCodec, same, InvalidTermination, quant


def mse(v, rgb):
    return ((255 * ycbcr2rgb(v.frame)).round() -
            (255 * rgb).round()).double().square().mean().item()


@torch.no_grad()
def compare(c):
    rows = []
    values = []
    for name, rgb in load('cal'):
        for fixed in (False, True):
            c.fixed = fixed
            tx = rx = None
            for t, x in enumerate(rgb2ycbcr(rgb).split(1)):
                pkt, tx = c.encode(x, tx, 32, 1)
                rx = c.decode(*pkt, rx)
                d = mse(tx, rgb[t:t + 1])
                rows.append(
                    dict(clip=name,
                         t=t,
                         fixed=fixed,
                         exact=same(tx, rx),
                         bytes=sum(map(len, pkt)),
                         mse=d,
                         psnr=10 * math.log10(65025 / d)))
                if not fixed and t:
                    values.append(tx.feature.cpu().numpy().ravel())
        print(name, flush=True)
    v = np.concatenate(values)
    stats = dict(feature_rms=float(np.sqrt(np.mean(np.square(v, dtype=np.float64)))),
                 feature_std=float(v.std(dtype=np.float64)),
                 feature_abs_p95=float(np.percentile(abs(v), 95)),
                 clipped_fraction=float(np.mean((v < -8) | (v > 32767 / 4096))),
                 samples=v.size)
    modes = []
    for fixed in (False, True):
        r = [a for a in rows if a['fixed'] == fixed]
        modes.append(
            dict(fixed=fixed,
                 frames=len(r),
                 mismatches=sum(not a['exact'] for a in r),
                 mean_psnr=np.mean([a['psnr'] for a in r]),
                 bytes=sum(a['bytes'] for a in r)))
    return dict(**stats,
                qp=32,
                modes=modes,
                delta_db=modes[1]['mean_psnr'] - modes[0]['mean_psnr'],
                rows=rows)


def priors(codec, ref, q, z, a):
    p = codec.p
    _, ct = codec.context(ref, codec.size)
    par = p.res_prior_param_decoder(z, ct * p.q_feature[q:q + 1])
    _, s, m = p.separate_prior_for_video_decoding(par)
    b, c = p.get_mask_2x(*m.shape, m.dtype, m.device)
    h = (m + a.repeat(1, 2, 1, 1)) * b
    s1, m1 = p.y_spatial_prior(torch.cat((h, par), 1)).chunk(2, 1)
    return (m * b + m1 * c, (s * b + s1 * c).clamp(.11, 16))


def diagnostics(ge, tx, rx):
    m, s = tx
    n, r = rx
    index = lambda x: ge.build_indexes_decoder(x.clone())[0]
    flips = index(s) != index(r)
    m, s, n, r = [x.double() for x in (m, s, n, r)]
    d = (torch.log(r / s) + .5 * ((s / r)**2 + ((m - n) / r)**2 - 1)) / math.log(2)
    return dict(kl_bits_per_latent=d.mean().item(),
                idx_mismatch=flips.double().mean().item(),
                mismatched_symbols=flips.sum().item())


from neural_r1.s2_plh_codec import TransceiverSession, Header, WIDTH


@torch.no_grad()
def perturb(c, rms):
    torch.manual_seed(71)
    c.fixed = False
    rows = []
    for name, rgb in load('cal'):
        x = rgb2ycbcr(rgb)
        tx = None
        for t, v in enumerate(x.split(1)):
            pkt, nxt = c.encode(v, tx, 32)
            if t in (3, 6, 9):
                p = c.p
                ctx, ct = c.context(tx, c.size)
                y = p.encoder(v, ctx, p.q_encoder[32:33])
                z = round_and_to_int8(p.hyper_encoder(y))[0]
                par = p.res_prior_param_decoder(z, ct * p.q_feature[32:33])
                a = p.compress_prior_2x(y, par, p.y_spatial_prior)[0]
                correct = priors(c, tx, 32, z, a)
                noise = torch.randn_like(tx.feature)
                for s in (0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, .01, .1, 1):
                    rx = replace(tx, feature=tx.feature + s * noise)
                    stats = diagnostics(p.gaussian_encoder, correct, priors(c, rx, 32, z, a))
                    try:
                        child = c.decode(pkt[0], None, rx, verify=False)
                        outcome = 'exact' if same(nxt, child) else 'different_fp32'
                    except InvalidTermination:
                        outcome = 'invalid'
                    rows.append(
                        dict(clip=name,
                             t=t,
                             sigma=s,
                             relative=s / rms,
                             snr_db=-20 * math.log10(s / rms) if s else None,
                             outcome=outcome,
                             **stats))
            tx = nxt
    return rows


@torch.no_grad()
def pairs(c):
    """Condition on a single flipped detail ACK. Hold first ACK and seq correct."""
    c.fixed = True
    rng = np.random.default_rng(891)
    sessions = {
        b: TransceiverSession(S2PLHCodec(tag_bits=b, fixed=True, nets=(c.i, c.p)))
        for b in WIDTH
    }
    hits = {b: 0 for b in WIDTH}
    both = hits.copy()
    payload = 0
    for name, rgb in load('cal'):
        x = rgb2ycbcr(rgb)
        for j in range(10):
            prev = None
            for t in range(11):
                q = int(rng.integers(12, 53))
                v = x[t:t + 1]
                pk, full = c.encode(v, prev, q, 1)
                base = c.decode(pk[0], None, prev)
                if t:
                    raw = pk[0][4:]
                    detail = pk[1][4:]
                    payload += len(raw) + len(detail)
                    h = Header.read(pk[0])
                    for b, session in sessions.items():
                        # Independent trial. A flipped ACK makes TX choose the opposite child.
                        session.tx, session.rx = prev, wrong
                        session.rx_prev = None
                        salt = (j + t) % (8 if b == 4 else 4 if b else 1)
                        test = replace(h, tag_bits=b, salt=salt, digest=prev.tag(salt, b))
                        hit = test.matches(wrong)
                        hits[b] += int(hit)
                        both[b] += int(hit and prev.tag(salt ^ 1, b) == wrong.tag(salt ^ 1, b))
                        session.receive(test.pack() + raw,
                                        replace(test, part=1).pack() + detail, full, rgb[t:t + 1])
                prev, wrong = (full, base) if rng.integers(2) else (base, full)
                assert not same(prev, wrong)
        print(name, flush=True)
    out = []
    for b, sess in sessions.items():
        a = sess.tracker
        n = a.frames
        assert n == 1000 and n - a.guard_rejects == hits[b]
        out.append(
            dict(tag_bits=b,
                 pairs=n,
                 accepted=hits[b],
                 collision_rate=hits[b] / n if b else None,
                 dual_salt_collisions=both[b] if b else None,
                 header_bytes=WIDTH[b],
                 overhead_pct=100 * 2 * n * WIDTH[b] / payload,
                 guard_rejects=a.guard_rejects,
                 rans_terminations_invalid=a.rans_terminations_invalid,
                 silent_drift_frames=a.silent_drift_frames,
                 silent_drift_rate=a.silent_drift_frames / n,
                 silent_drift_psnr_loss_db=a.silent_drift_psnr_loss_db))
    return out


if __name__ == '__main__':
    c = S2PLHCodec()
    comparison = compare(c)
    dump(
        'entropy_audit_r1.json',
        dict(
            observation=
            'Prior index changes can invalidate rANS or yield a different valid reconstruction.',
            comparison=comparison,
            perturbations=perturb(c, comparison['feature_rms']),
            pairs=pairs(c),
            protocol=
            'Independent flipped detail ACK trials, same sequence bit, no active salt separation. Header overhead divided by unframed split payload. Gaussian probes bypass guard on FP32. Zero sigma SNR is +infinity (null).'
        ))
