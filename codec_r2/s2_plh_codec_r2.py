"""S2-PLH. Session geometry, fixed-point mode and tag width are negotiated."""
from dataclasses import dataclass, replace, field
from functools import cached_property
from pathlib import Path
import binascii, struct
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
if __package__:
    from .prog_weights import install
    from .lca_model import ProgressiveLatticeAdapter
    from .frozen import endpoint, round_and_to_int8, ycbcr2rgb, rgb2ycbcr
else:
    from prog_weights import install
    from lca_model import ProgressiveLatticeAdapter
    from frozen import endpoint, round_and_to_int8, ycbcr2rgb, rgb2ycbcr

CAL = Path(__file__).with_name('source_cal_r2.json')
WIDTH = {0: 2, 4: 3, 8: 3, 16: 4}


class Corrupt(ValueError):
    pass


class NoFit(ValueError):
    pass


class Desync(Corrupt):
    pass


class InvalidTermination(Corrupt):
    pass


def quant(v):
    return (v * 4096).round().clamp(-32768, 32767).short()


def checkpoint(v):
    return None if v is None else quant(v).float() / 4096


def resize(x, size):
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size, mode='bilinear', align_corners=False,
                         antialias=size[0] < x.size(-2) or size[1] < x.size(-1))


def pad(x):
    return F.pad(x, (0, -x.size(-1) % 64, 0, -x.size(-2) % 64), mode='replicate')


@dataclass(frozen=True)
class RefFrame:
    feature: torch.Tensor | None
    frame: torch.Tensor  # cropped coding resolution
    seq: int = 0

    @cached_property
    def fingerprint(self):
        # CCITT-FALSE, polynomial 0x1021, init FFFF, no reflection or xorout.
        crc = 0xffff
        for v in (self.frame, self.feature):
            if v is not None:
                crc = binascii.crc_hqx(struct.pack('>4I', *v.shape), crc)
                crc = binascii.crc_hqx(
                    quant(v).contiguous().cpu().numpy().astype('<i2', copy=False), crc)
        return crc

    def tag(self, salt, bits=16):
        if bits not in WIDTH or not 0 <= salt < (4 if bits else 1):
            raise ValueError('invalid salt or digest width')
        return binascii.crc_hqx(bytes([salt]), self.fingerprint) & ((1 << bits) - 1) if bits else 0


def same(a, b):
    if a is None or b is None: return a is b
    return a.seq == b.seq and torch.equal(a.frame, b.frame.to(
        a.frame.device)) and (a.feature is b.feature is None or
                              (a.feature is not None and b.feature is not None
                               and torch.equal(a.feature, b.feature.to(a.feature.device))))


@dataclass(frozen=True)
class Header:
    idr: int
    part: int
    split: int
    scale_idx: int
    qp: int
    parent_seq: int
    digest: int
    salt: int
    tag_bits: int = 16

    def pack(self):
        b = self.tag_bits
        if (b not in WIDTH or self.idr not in (0, 1) or self.part not in (0, 1)
                or not 0 <= self.split <= (3 if self.idr else 1) or (self.part and not self.split)
                or not 0 <= self.scale_idx < 4 or not 0 <= self.qp < 64
                or self.parent_seq not in (0, 1) or not 0 <= self.salt < (4 if b else 1)
                or not 0 <= self.digest < 1 << b
                or (self.idr and (self.parent_seq or self.digest))):
            raise Corrupt('header')
        ctrl = self.idr << 7 | self.part << 6 | self.split << 3 | self.scale_idx << 1 | self.parent_seq
        v = self.digest << 3 | self.salt if b == 4 else self.digest
        return bytes([ctrl, self.qp << 2 |
                      (0 if b == 4 else self.salt)]) + v.to_bytes(WIDTH[b] - 2, 'big')

    @classmethod
    def read(cls, raw, part=0, tag_bits=16):
        n = WIDTH[tag_bits]
        if len(raw) < n + 4: raise Corrupt('short TB')
        a, b = raw[:2]
        v = int.from_bytes(raw[2:n], 'big')
        h = cls(a >> 7, (a >> 6) & 1, (a >> 3) & 3, (a >> 1) & 3, b >> 2, a & 1,
                v >> 3 if tag_bits == 4 else v, v & 7 if tag_bits == 4 else b & 3, tag_bits)
        if h.part != part or h.pack() != raw[:n]: raise Corrupt('header')
        return h

    def matches(self, ref):
        return self.idr or (
            ref is not None and
            (not self.tag_bits or
             (ref.seq == self.parent_seq and ref.tag(self.salt, self.tag_bits) == self.digest)))


class S2PLHCodec:

    def __init__(self, size=(256, 256), tag_bits=16, fixed=True, nets=None, use_lca: bool | None = None,
                 canonical_prior: bool = True, device='cuda', cpu_nets=None, adapter=None,
                 native_display=False, prog_weights=None):
        self.canonical_prior = canonical_prior
        if canonical_prior and not fixed:
            raise ValueError("canonical mode requires Q4.12 checkpoints")
        if canonical_prior and nets is None and torch.device(device).type == 'cpu':
            cpu_nets = cpu_nets or endpoint('cpu')
            nets = cpu_nets
        self.native_i, self.native_p = nets or endpoint(device, native_tables=not canonical_prior)
        self.device = self.native_p.q_encoder.device
        if canonical_prior:
            self.i, self.p = cpu_nets or endpoint('cpu')
        else:
            self.i, self.p = self.native_i, self.native_p
        self.prior_device = self.p.q_encoder.device
        if canonical_prior and self.prior_device.type != 'cpu':
            raise ValueError("canonical priors require CPU weights")
        self.calibration = CAL
        self.prog_step = None
        if prog_weights is not None:
            if use_lca or adapter is not None:
                raise ValueError("DCVC-RT-Prog uses mean completion without an LCA adapter")
            self.prog_step = install(prog_weights, (self.native_i, self.native_p), (self.i, self.p))
            self.calibration = CAL.with_name('source_cal_prog_r2.json')
        self.use_lca = prog_weights is None if use_lca is None else use_lca
        self.adapter = adapter
        self.native_display = native_display
        self.last_display = None
        self.size = size
        self.tag_bits = tag_bits
        self.header_bytes = WIDTH[tag_bits]
        self.fixed = fixed
        self.alpha_R = {}
        self.rates = {}

    @property
    def lca(self):
        if self.adapter is None:
            self.adapter = ProgressiveLatticeAdapter.trained(self.prior_device)
        return self.adapter

    @cached_property
    def display_adapter(self):
        from copy import deepcopy
        return deepcopy(self.lca).to(self.device)

    def shape(self, idx):
        return tuple(max(1, x * (4 - idx) // 4) for x in self.size)

    def display(self, ref):
        return resize(ref.frame, self.size)

    def layout(self, x):
        return x.to(self.prior_device).contiguous(
            memory_format=torch.channels_last if self.prior_device.type ==
            "cpu" else torch.contiguous_format)

    def context(self, ref, size):
        p = self.p
        if ref.feature is None or ref.frame.shape[-2:] != size:
            f = p.feature_adaptor_i(
                self.layout(F.pixel_unshuffle(pad(resize(ref.frame.to(self.prior_device), size)),
                                              8)))
        else:
            f = p.feature_adaptor_p(self.layout(ref.feature))
        return p.feature_extractor(f, torch.ones_like(p.q_feature[:1]))

    def enc_i(self, x, qe):
        i = self.i
        y = self.native_i.enc(x, qe.to(self.device))
        z, zw = round_and_to_int8(self.native_i.hyper_enc(i.pad_for_y(y)))
        y, z = y.to(self.prior_device).contiguous(), z.to(self.prior_device).contiguous()
        par = i.y_prior_fusion(i.hyper_dec(z))
        vals = i.compress_prior_4x(y, par, i.y_spatial_prior_reduction, i.y_spatial_prior_adaptor_1,
                                   i.y_spatial_prior_adaptor_2, i.y_spatial_prior_adaptor_3,
                                   i.y_spatial_prior)
        return zw, vals[-1], *(i.gaussian_encoder.build_indexes_encoder(a, b)
                               for a, b in zip(vals[:4], vals[4:8]))

    def enc_p(self, x, ctx, ct, qe, qf):
        p = self.p
        y = self.native_p.encoder(x, ctx.to(self.device), qe.to(self.device))
        z, zw = round_and_to_int8(self.native_p.hyper_encoder(p.pad_for_y(y)))
        y, z = y.to(self.prior_device).contiguous(), z.to(self.prior_device).contiguous()
        par = p.res_prior_param_decoder(z, ct * qf)
        a, b, s, r, full = p.compress_prior_2x(y, par, p.y_spatial_prior)
        return zw, full, p.gaussian_encoder.build_indexes_encoder(
            a, s), p.gaussian_encoder.build_indexes_encoder(b, r)

    @staticmethod
    def stream(net, q, z, stages):
        ec = net.entropy_coder
        ec.reset()
        if z is not None: net.bit_estimator_z.encode_z(z, q)
        for v in stages:
            ec.encode_y(v, net.gaussian_encoder.cdf_group_index)
        ec.flush()
        return ec.get_encoded_stream()

    def recon(self, h, y, ctx, missing=None, receiver=False):
        y = self.layout(y)
        q = h.qp
        if h.idr:
            x = self.i.dec(y, self.i.q_scale_dec[q:q + 1]).clamp(0, 1)
            f = None
        else:
            p = self.p
            f = p.decoder(y, ctx, p.q_decoder[q:q + 1])
            if missing is not None:
                f = self.lca.align(f, ctx, missing, q)
            x = p.recon_generation_net(f, p.q_recon[q:q + 1])
        H, W = self.shape(h.scale_idx)
        x = x[:, :, :H, :W].contiguous()
        if self.fixed:
            x, f = checkpoint(x), checkpoint(f)
        # Only canonical synthesis may feed the next entropy context. Local
        # display synthesis is optional and never enters the reference ring.
        if receiver and self.native_display and self.device != self.prior_device:
            if h.idr:
                pic = self.native_i.dec(y.to(self.device),
                                        self.native_i.q_scale_dec[q:q + 1]).clamp(0, 1)
            elif missing is None:
                p = self.native_p
                pic, _ = p.get_recon_and_feature(y.to(self.device), ctx.to(self.device),
                                                 p.q_decoder[q:q + 1], p.q_recon[q:q + 1])
            else:
                p = self.native_p
                local_ctx = ctx.to(self.device)
                f0 = p.decoder(y.to(self.device), local_ctx, p.q_decoder[q:q + 1])
                f_local = self.display_adapter.align(f0, local_ctx, missing.to(self.device), q)
                pic = p.recon_generation_net(f_local, p.q_recon[q:q + 1])
            self.last_display = pic[:, :, :H, :W]
        else:
            self.last_display = x.to(self.device)
        return RefFrame(None if f is None else f.to(self.device), x.to(self.device),
                        0 if h.idr else 1 - h.parent_seq)

    @torch.no_grad()
    def encode(self, x, ref, q, split=0, idx=0, k=None, salt=0, context=None):
        if x.shape != (1, 3, *self.size): raise ValueError('session geometry')
        idr = ref is None
        net = self.i if idr else self.p
        total = 4 if idr else 2
        if k is None: k = total
        if not 1 <= k <= total or (k < total and split): raise ValueError('stage count')
        h = Header(int(idr), 0, split or (k if k < total else 0), idx, q, 0 if idr else ref.seq,
                   0 if idr else ref.tag(salt, self.tag_bits), salt, self.tag_bits)
        h.pack()
        size = self.shape(idx)
        src = pad(resize(x, size))
        if idr:
            ctx = None
            z, y, *syms = self.enc_i(src, net.q_scale_enc[q:q + 1])
        else:
            ctx, ct = context if context is not None else self.context(ref, size)
            z, y, *syms = self.enc_p(src, ctx, ct, net.q_encoder[q:q + 1], net.q_feature[q:q + 1])
        packets = [h.pack() + self.stream(net, q, z, syms[:split or k])]
        if split:
            packets.append(replace(h, part=1).pack() + self.stream(net, q, None, syms[split:k]))
        tx = self.recon(h, y, ctx) if k == len(syms) else self.decode(
            packets[0], packets[1] if split else None, ref)
        return packets, tx

    @torch.no_grad()
    def decode(self, raw, detail, ref, verify=True):
        raw = unpad_tb(raw)
        h = Header.read(raw, 0, self.tag_bits)
        if not h.idr and ref is None: raise Desync("missing reference")
        if verify and not h.matches(ref): raise Desync('reference mismatch')
        if detail is not None:
            detail = unpad_tb(detail)
            if Header.read(detail, 1, self.tag_bits) != replace(h, part=1):
                raise Corrupt('detail header')
        n = self.header_bytes
        net = self.i if h.idr else self.p
        ec = net.entropy_coder

        def check():
            if not ec.decoder.complete(): raise InvalidTermination("rANS termination")

        ec.set_stream(raw[n:])
        size = self.shape(h.scale_idx)
        sz = tuple((v + 63) // 64 for v in size)
        q = h.qp
        net.bit_estimator_z.decode_z(sz, q)
        z = net.bit_estimator_z.get_z(sz, self.prior_device, torch.float32)
        count = h.split if h.split and detail is None else (4 if h.idr else 2)
        ctx = None

        def residual(j, s, mask):
            if j and j == h.split:
                check()
                ec.set_stream(detail[n:])
            fold = net.single_part_for_writing_4x if h.idr else net.single_part_for_writing_2x
            return net.gaussian_encoder.decode_and_get_y(fold(s * mask), torch.float32,
                                                         self.prior_device)

        missing = None
        if h.idr:
            par = net.y_prior_fusion(net.hyper_dec(z))
            _, qd, s, m = net.separate_prior(par)
            reduced = net.y_spatial_prior_reduction(par)
            a = rem = scales = mask_rem = 0
            for j, mask in enumerate(net.get_mask_4x(*m.shape, m.dtype, m.device)):
                if j:
                    ad = getattr(net, f'y_spatial_prior_adaptor_{j}')
                    s, m = net.y_spatial_prior(ad(torch.cat((a, reduced), 1))).chunk(2, 1)
                if j < count: m = m + residual(j, s, mask).repeat(1, 4, 1, 1)
                elif self.use_lca:
                    if j == count:
                        known = a
                    rem = rem + m * mask
                    scales = scales + s * mask
                    mask_rem = mask_rem + mask
                a = a + mask * m
            y = self.lca.complete_i(known, rem, scales, mask_rem, reduced, qd,
                                    q) if count < 4 and self.use_lca else a * qd
        else:
            ctx, ct = self.context(ref, size)
            par = net.res_prior_param_decoder(z, ct * net.q_feature[q:q + 1])
            qd, s, m = net.separate_prior_for_video_decoding(par)
            b, c = net.get_mask_2x(*m.shape, m.dtype, m.device)
            a = (m + residual(0, s, b).repeat(1, 2, 1, 1)) * b
            s, m = net.y_spatial_prior(torch.cat((a, par), 1)).chunk(2, 1)
            if count == 2: m = m + residual(1, s, c).repeat(1, 2, 1, 1)
            if count == 1 and self.use_lca:
                y = self.lca.complete_p(a, m, s, c, par, qd, q)
                missing = c
            else:
                y = (a + m * c) * qd
        check()
        return self.recon(h, y, ctx, missing, receiver=True)

    def curve(self, idx, kind, split):
        if not self.rates:
            data = json.loads(self.calibration.read_text())
            for row in data['rows']:
                key = row['idx'], row['type']
                entry = self.rates.setdefault(key, {})
                entry.setdefault(row['qp'], []).append(
                    [row[c + '_bytes'] - data['header_bytes'] for c in ('mono', 'base', 'detail')])
            for key, entry in self.rates.items():
                self.rates[key] = (np.array(sorted(entry)),
                                   np.log([np.mean(entry[q], 0) for q in sorted(entry)]))
        q, logs = self.rates[idx, kind]
        return q, (logs[:, 1:] if split else logs[:, :1]) + math.log(math.prod(self.size) / 65536)

    @torch.no_grad()
    def fit(self, x, ref, caps, split=None, salt=0, start_idx=0):
        """First feasible predicted point, back off using measured log residual."""
        if len(caps) not in (1, 2): raise ValueError('one or two TBs')
        split = (split or 1) if len(caps) == 2 else 0
        kind = 'P' if ref is not None else 'I' + str(split or 1)
        limits = np.log(np.maximum(1, np.array(caps) - self.header_bytes))
        trials = 0
        for idx in range(start_idx, 4):
            qs, logs = self.curve(idx, kind, split)
            key = self.size, kind, idx, split
            factor = self.alpha_R.get(key, np.ones(len(caps)))

            def predict(alpha):
                targets = limits - np.log(alpha)
                return min(
                    np.interp(t, np.maximum.accumulate(col), qs) for t, col in zip(targets, logs.T))

            q = int(predict(factor))
            ctx = None if ref is None else self.context(ref, self.shape(idx))
            k = 4 if ref is None else 2
            while True:
                trials += 1
                pk, full = self.encode(x, ref, q, split, idx, k, salt, ctx)
                actual = np.array(list(map(len, pk)))
                if k == (4 if ref is None else 2):
                    estimated = np.exp([np.interp(q, qs, col) for col in logs.T])
                    observed = (actual - self.header_bytes) / estimated
                    self.alpha_R[key] = .7 * factor + .3 * observed
                if np.all(actual <= caps):
                    base = self.decode(pk[0], None, ref) if split else full
                    return pk, full, base, dict(qp=q, scale=self.shape(idx), idx=idx, k=k,
                                                split=split, trials=trials, idr=ref is None)
                if q:
                    q = max(0, min(q - 1, int(predict(observed)) - 1))
                elif idx == 3 and ref is None and not split and k > 1:
                    k -= 1
                else:
                    break
        raise NoFit(caps)


def pad_tb(packet, cap):
    if len(packet) > cap: raise ValueError('TB overflow')
    ctrl = packet[0] | (32 if cap > len(packet) else 0)
    raw = bytes([ctrl]) + packet[1:]
    return raw if len(raw) == cap else (raw + b'\x80').ljust(cap, b'\x00')


def unpad_tb(raw):
    if len(raw) < 6: raise Corrupt('short TB')
    if raw[0] & 32:
        raw = raw.rstrip(b'\x00')
        if len(raw) < 2 or raw[-1] != 128: raise Corrupt('bad padding')
        raw = raw[:-1]
    return bytes([raw[0] & ~32]) + raw[1:]


@dataclass
class SilentDriftTracker:
    frames: int = 0
    guard_rejects: int = 0
    rans_terminations_invalid: int = 0
    silent_drift_frames: int = 0
    silent_drift_streak_lengths: list = field(default_factory=list)
    silent_drift_psnr_loss_db: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def record(self, codec, status, expected, actual, source_rgb, tx_parent, rx_parent):
        """Compare homologous children after valid termination, never parent vs child."""
        self.frames += 1
        self.guard_rejects += status == 'guard'
        self.rans_terminations_invalid += status == 'termination'
        event = dict(status=status, drift=False, parent_equal=same(tx_parent, rx_parent))
        if status in ('base', 'full'):
            diff = 0
            for a, b in ((expected.frame, actual.frame), (expected.feature, actual.feature)):
                if a is b is None: continue
                if a is None or b is None or a.shape != b.shape:
                    diff = 65536
                else:
                    diff = max(diff, int((quant(a).int() - quant(b).int()).abs().max()))
            a, b = [(255 * ycbcr2rgb(codec.display(v))).round().double()
                    for v in (expected, actual)]
            gap = (a - b).square().mean().item()
            event.update(max_q_diff=diff, rgb_mse=gap, drift=bool(diff or gap))
            if event['drift']:
                gt = (255 * source_rgb).round()
                err = lambda x: max((x - gt).square().mean().item(), 1e-12)
                loss = 10 * math.log10(err(b) / err(a))
                self.silent_drift_psnr_loss_db.append(loss)
                event['loss_db'] = loss
                self.silent_drift_frames += 1
                if not self.events or not self.events[-1]['drift']:
                    self.silent_drift_streak_lengths.append(0)
                self.silent_drift_streak_lengths[-1] += 1
        self.events.append(event)
        return status


class TransceiverSession:
    """Two parent hypotheses per endpoint. Oracle metrics never drive feedback."""

    def __init__(self, codec):
        self.codec = codec
        self.tx = self.tx_prev = self.rx = self.rx_prev = None
        self.nacks = 0
        self.tracker = SilentDriftTracker()

    def salt(self, slot):
        # Appending the same salt preserves CRC collisions by linearity.
        return slot % 4 if self.codec.tag_bits else 0

    def receive(self, raw, detail, expected, source_rgb):
        c = self.codec
        parent = None
        status = 'erasure'
        if raw is not None:
            try:
                h = Header.read(unpad_tb(raw), 0, c.tag_bits)
                if not h.idr:
                    parent = next((p for p in (self.rx, self.rx_prev) if h.matches(p)), None)
                    if parent is None: raise Desync()
                child = c.decode(raw, detail, parent)
                status = 'base' if h.split and detail is None else 'full'
                self.rx_prev, self.rx = parent, child
            except Desync:
                status = 'guard'
            except InvalidTermination:
                status = 'termination'
            except Corrupt:
                status = 'corrupt'
        return self.tracker.record(c, status, expected, self.rx, source_rgb, self.tx, parent)

    def feedback(self, ack, candidate, alternate=None):
        if ack:
            self.tx_prev, self.tx = self.tx, candidate
            self.nacks = 0
        else:
            self.nacks += 1
            if self.nacks >= 3:
                self.tx = self.tx_prev = None
                self.nacks = 0
            elif self.tx_prev is not None:
                self.tx, self.tx_prev = self.tx_prev, self.tx

    def step(self, x, source_rgb, caps, first=True, detail=True, flips=(False, False),
             refresh=False, split=1):
        if refresh:
            self.tx = self.tx_prev = None
        pk, full, base, info = self.codec.fit(x, self.tx, caps, split,
                                              self.salt(self.tracker.frames))
        b = pad_tb(pk[0], caps[0]) if first else None
        sent = len(pk) == 2 and (first ^ flips[0])
        d = pad_tb(pk[1], caps[1]) if sent and detail else None
        status = self.receive(b, d, full if d is not None else base, source_rgb)
        ack = (status in ('base', 'full')) ^ flips[0]
        use_full = sent and (bool(d) ^ flips[1])
        self.feedback(ack, full if use_full else base, base if use_full else full)
        return status, info

    def plan(self, controller, source_rgb, remaining, n_data=1008, n_pilot=0):
        """Use only TX-local RGB8 measurements. Call observe() before planning."""
        ref = self.tx
        gt = (source_rgb * 255).round()

        def mse(v):
            pic = ycbcr2rgb(self.codec.display(v)) if v is not None else torch.full_like(
                source_rgb, .5)
            return (gt - (255 * pic).round()).double().square().mean().item()

        a = controller.select(mse(ref), remaining, n_data, ref is None, n_pilot)
        pk, full, base, info = self.codec.fit(rgb2ycbcr(source_rgb), ref, a.caps, a.cut,
                                              self.salt(self.tracker.frames), a.idx)
        controller.update_source(info['idx'], info['qp'], list(map(len, pk)), mse(full),
                                 mse(base) if a.cut else None, a.cut, ref is None)
        return a, pk, full, base, info
