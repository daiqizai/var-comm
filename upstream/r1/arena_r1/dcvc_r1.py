"""Source-only DCVC-RT, adapted from neural_core/core.py and s2_codec.py.
The same quantized symbols feed a single rANS stream and two independent
streams. The receiver checks termination of each received stream.
"""

import os
import sys
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
core = Path(os.environ["OLD"]).parent / "neural_core"
sys.path.insert(0, str(core))
sys.path.insert(0, str(core / "src/cpp"))
import torch

torch.cuda.set_per_process_memory_fraction(0.40)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
assert torch.cuda.device_count() == 1
import torch.nn.functional as F
from src.layers.cuda_inference import CUSTOMIZED_CUDA_INFERENCE, round_and_to_int8
from src.models.image_model import DMCI
from src.models.video_model import DMC
from src.utils.common import get_state_dict
from src.utils.transforms import rgb2ycbcr as rgb2ycbcr
from src.utils.transforms import ycbcr2rgb

assert not CUSTOMIZED_CUDA_INFERENCE


def models(entropy=True):
    i, p = DMCI(), DMC()
    for net, k in zip((i, p), ("image", "video")):
        net.load_state_dict(get_state_dict(os.environ["DCVC"] + f"/checkpoints/cvpr2025_{k}.pth.tar"))
        net.requires_grad_(False).eval().cuda()
        if not entropy:
            continue
        net.update()
        net.set_use_two_entropy_coders(False)
    return i, p


def tensor(a):
    return torch.from_numpy(a).cuda().permute(0, 3, 1, 2).contiguous().float() / 255


def rgb8(y):
    return (ycbcr2rgb(y) * 255).round().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()


from dataclasses import dataclass, replace


class Corrupt(ValueError):
    pass


def pad(x):
    return F.pad(x, (0, -x.size(-1) % 64, 0, -x.size(-2) % 64), mode="replicate")


@dataclass(frozen=True)
class RefFrame:
    feature: torch.Tensor | None
    frame: torch.Tensor  # cropped coding resolution
    seq: int = 0


def same(a, b):
    if a is None or b is None:
        return a is b
    return (
        a.seq == b.seq
        and torch.equal(a.frame, b.frame)
        and (
            a.feature is b.feature is None
            or (a.feature is not None and b.feature is not None and torch.equal(a.feature, b.feature))
        )
    )


@dataclass(frozen=True)
class Header:
    idr: int
    part: int
    k: int
    split: int  # 0 for monolithic
    scale_idx: int
    qp: int
    parent_seq: int
    ref_hash_4bit: int
    salt: int
    variant: int = 0

    def pack(self):
        v = 0
        for a, b in zip(vars(self).values(), (1, 1, 3, 3, 2, 6, 1, 4, 3)):
            if not 0 <= a < 1 << b:
                raise ValueError(self)
            v = v << b | int(a)
        if (
            not (0 <= self.split < self.k <= (4 if self.idr else 2))
            or (self.part and not self.split)
            or (not self.idr and self.k != 2)
        ):
            raise Corrupt("stage configuration")
        if not 0 <= self.variant <= 3 or (self.variant and (self.idr or not self.split)):
            raise Corrupt("invalid P refinement index")
        return ((v - (8 << 16)) | (self.variant << 17)).to_bytes(3, "big")

    @classmethod
    def read(cls, raw, part=0):
        if len(raw) < 7:
            raise Corrupt("short TB")
        a, b, c = raw[:3]
        h = cls(
            a >> 7,
            a >> 6 & 1,
            (a >> 3 & 3) + 1,
            a & (7 if a >> 7 else 1),
            b >> 6,
            b & 63,
            c >> 7,
            c >> 3 & 15,
            c & 7,
            0 if a >> 7 else (a >> 1) & 3,
        )
        if h.part != part or h.pack() != raw[:3]:
            raise Corrupt("header")
        return h


class S2WNVCCodec:
    def __init__(self, size=(256, 256)):
        self.i, self.p = models()
        self.size = size

    def context(self, ref, size):
        p = self.p
        if ref.feature is None or ref.frame.shape[-2:] != size:
            f = p.feature_adaptor_i(F.pixel_unshuffle(pad(ref.frame), 8))
        else:
            f = p.feature_adaptor_p(ref.feature)
        return p.feature_extractor(f, torch.ones_like(p.q_feature[:1]))

    def enc_i(self, x, qe):
        i = self.i
        y = i.enc(x, qe)
        z, zw = round_and_to_int8(i.hyper_enc(i.pad_for_y(y)))
        par = i.y_prior_fusion(i.hyper_dec(z))
        vals = i.compress_prior_4x(
            y,
            par,
            i.y_spatial_prior_reduction,
            i.y_spatial_prior_adaptor_1,
            i.y_spatial_prior_adaptor_2,
            i.y_spatial_prior_adaptor_3,
            i.y_spatial_prior,
        )
        return (
            zw,
            vals[-1],
            *(i.gaussian_encoder.build_indexes_encoder(a, b) for a, b in zip(vals[:4], vals[4:8])),
        )

    def enc_p(self, x, ctx, ct, qe, qf):
        p = self.p
        y = p.encoder(x, ctx, qe)
        z, zw = round_and_to_int8(p.hyper_encoder(p.pad_for_y(y)))
        par = p.res_prior_param_decoder(z, ct * qf)
        a, b, s, r, full = p.compress_prior_2x(y, par, p.y_spatial_prior)
        return (
            zw,
            full,
            p.gaussian_encoder.build_indexes_encoder(a, s),
            p.gaussian_encoder.build_indexes_encoder(b, r),
        )

    @staticmethod
    def stream(net, q, z, stages):
        ec = net.entropy_coder
        ec.reset()
        if z is not None:
            net.bit_estimator_z.encode_z(z, q)
        for v in stages:
            ec.encode_y(v, net.gaussian_encoder.cdf_group_index)
        ec.flush()
        return ec.get_encoded_stream()

    def recon(self, h, y, ctx):
        q = h.qp
        if h.idr:
            x = self.i.dec(y, self.i.q_scale_dec[q : q + 1]).clamp(0, 1)
            f = None
        else:
            p = self.p
            x, f = p.get_recon_and_feature(y, ctx, p.q_decoder[q : q + 1], p.q_recon[q : q + 1])
        H, W = self.size
        return RefFrame(f, x[:, :, :H, :W].contiguous(), 0 if h.idr else 1 - h.parent_seq)

    def decode(self, raw, detail, ref):
        h = Header.read(raw)
        if not h.idr and (ref is None or ref.seq != h.parent_seq):
            raise Corrupt("parent sequence")
        if detail is not None and Header.read(detail, 1) != replace(h, part=1):
            raise Corrupt("different parent or mode")
        net = self.i if h.idr else self.p
        ec = net.entropy_coder

        def check():
            if not ec.decoder.complete():
                raise Corrupt("rANS termination")

        ec.set_stream(raw[4:])
        size = self.size
        sz = tuple((v + 63) // 64 for v in size)
        q = h.qp
        net.bit_estimator_z.decode_z(sz, q)
        z = net.bit_estimator_z.get_z(sz, "cuda", torch.float32)
        count = h.split if h.split and detail is None else h.k
        ctx = None

        def residual(j, s, mask):
            if j and j == h.split:
                check()
                ec.set_stream(detail[4:])
            fold = net.single_part_for_writing_4x if h.idr else net.single_part_for_writing_2x
            return net.gaussian_encoder.decode_and_get_y(fold(s * mask), torch.float32, "cuda")

        if h.idr:
            par = net.y_prior_fusion(net.hyper_dec(z))
            _, qd, s, m = net.separate_prior(par)
            reduced = net.y_spatial_prior_reduction(par)
            a = 0
            for j, mask in enumerate(net.get_mask_4x(*m.shape, m.dtype, m.device)):
                if j:
                    ad = getattr(net, f"y_spatial_prior_adaptor_{j}")
                    s, m = net.y_spatial_prior(ad(torch.cat((a, reduced), 1))).chunk(2, 1)
                if j < count:
                    m = m + residual(j, s, mask).repeat(1, 4, 1, 1)
                a = a + mask * m
            y = a * qd
        else:
            ctx, ct = self.context(ref, size)
            par = net.res_prior_param_decoder(z, ct * net.q_feature[q : q + 1])
            qd, s, m = net.separate_prior_for_video_decoding(par)
            b, c = net.get_mask_2x(*m.shape, m.dtype, m.device)
            a = (m + residual(0, s, b).repeat(1, 2, 1, 1)) * b
            s, m = net.y_spatial_prior(torch.cat((a, par), 1)).chunk(2, 1)
            if count == 2:
                m = m + residual(1, s, c).repeat(1, 2, 1, 1)
            y = (a + m * c) * qd
        check()
        return self.recon(h, y, ctx)

    def packets(self, x, ref, q, base_only=False, check_mono=False):
        intra = ref is None
        net = self.i if intra else self.p
        h = Header(int(intra), 0, 4 if intra else 2, 1, 0, q, 0 if intra else ref.seq, 0, 0)
        x = pad(x)
        if intra:
            z, y, *syms = self.enc_i(x, net.q_scale_enc[q : q + 1])
        else:
            ctx, ct = self.context(ref, self.size)
            z, y, *syms = self.enc_p(x, ctx, ct, net.q_encoder[q : q + 1], net.q_feature[q : q + 1])
        b = h.pack() + b"\0" + self.stream(net, q, z, syms[:1])
        if base_only:
            return self.decode(b, None, ref), len(b)
        e = replace(h, part=1).pack() + b"\0" + self.stream(net, q, None, syms[1:])
        mono = self.stream(net, q, z, syms)
        out = self.decode(b, e, ref)
        if check_mono:
            raw = replace(h, split=0).pack() + bytes(1) + mono
            assert same(out, self.decode(raw, None, ref))
        return out, len(mono), len(b), len(e)
