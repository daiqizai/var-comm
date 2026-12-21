"""Low delay Annex B encoders. No private encoder data structures."""

import os
import subprocess
from fractions import Fraction

import av
import cv2
import numpy as np

cv2.setNumThreads(1)
SCALES = (1.0, 0.75, 0.5, 0.25)
DEC = {"x264": "h264", "x265": "hevc", "vvenc": "vvc"}
PFRAME = "P 1 0 0 0 0 0 1 0 0 0 0 0 0 0 1 1 1 0 0"


def options(codec, preset, gop, qp):
    if codec == "vvenc":
        return [
            "--preset",
            preset,
            "--GOPSize",
            "1",
            "--IntraPeriod",
            str(gop),
            "--NumRefPics",
            "1",
            "--MCTF",
            "0",
            "--BIM",
            "0",
            "--LookAhead",
            "0",
            "--Threads",
            "0",
            "--AccessUnitDelimiter",
            "1",
            "--PicReordering",
            "0",
            "--DecodingRefreshType",
            "none",
            "--POC0IDR",
            "1",
            "--Frame1",
            PFRAME,
            "-q",
            str(qp),
            "-r",
            "30",
            "-v",
            "1",
        ]
    common = f"bframes=0:ref=1:rc-lookahead=0:scenecut=0:keyint={gop}:repeat-headers=1:open-gop=0"
    if codec == "x264":
        sub = {"ultrafast": 2, "medium": 7, "veryslow": 10}[preset]
        extra = f"cabac=1:8x8dct=1:deblock=0,0:subme={sub}:threads=1"
    else:
        sub = {"ultrafast": 2, "medium": 3, "veryslow": 5}[preset]
        rd = {"ultrafast": 2, "medium": 3, "veryslow": 4}[preset]
        extra = f"qp={qp}:temporal-mvp=0:weightp=0:sao=1:deblock=0,0:rd={rd}:subme={sub}:pools=none:frame-threads=1:log-level=error"
    return {
        "preset": preset,
        "tune": "zerolatency",
        **({"qp": str(qp)} if codec == "x264" else {}),
        codec + "-params": common + ":" + extra,
    }


def yuv(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)


def rgb(y):
    return cv2.cvtColor(y, cv2.COLOR_YUV2RGB_I420)


def encode(ys, codec, preset, gop, qp, zones=None, verify_vvc=False):
    h, w = ys[0].shape
    h = h * 2 // 3
    opt = options(codec, preset, gop, qp)
    if zones:
        opt[codec + "-params"] += ":zones=" + "/".join(
            f"{i},{i},q={q}" for i, q in enumerate(zones, int(codec == "x265"))
        )
    if codec == "vvenc":
        fd = os.memfd_create("annexb")
        recfd = os.memfd_create("reconstruction") if verify_vvc else None
        try:
            cmd = [
                os.environ["VV"],
                *opt,
                "-s",
                f"{w}x{h}",
                "-f",
                str(gop),
                "-i",
                "-",
                "-b",
                f"/proc/self/fd/{fd}",
            ]
            fds = (fd,)
            if verify_vvc:
                fds += (recfd,)
                cmd.extend(["-o", f"/proc/self/fd/{recfd}", "--OutputBitDepth", "10"])
            res = subprocess.run(
                cmd,
                input=np.ascontiguousarray(ys).tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=fds,
            )
            if res.returncode:
                raise RuntimeError(res.stdout.decode())
            data = os.pread(fd, os.fstat(fd).st_size, 0)
            if verify_vvc:
                raw = os.pread(recfd, os.fstat(recfd).st_size, 0)
                truth = np.frombuffer(raw, "<u2").reshape(len(ys), h * 3 // 2, w)
        finally:
            if verify_vvc:
                os.close(recfd)
            os.close(fd)
        parser = av.CodecContext.create("vvc", "r")
        packets = [bytes(p) for p in parser.parse(data) + parser.parse(None)]
        assert b"".join(packets) == data
        if verify_vvc and not np.array_equal(truth, decode(packets, codec)):
            raise RuntimeError("VVEnc vs PyAV YUV mismatch")
    else:
        c = av.CodecContext.create("lib" + codec, "w")
        c.width = w
        c.height = h
        c.pix_fmt = "yuv420p"
        c.time_base = Fraction(1, 30)
        c.framerate = 30
        c.thread_count = 1
        c.options = opt
        c.open()
        assert not c.options, c.options
        packets = []
        for j, y in enumerate(ys):
            f = av.VideoFrame.from_ndarray(y, format="yuv420p")
            f.pts = j
            packets.extend(bytes(p) for p in c.encode(f))
        packets.extend(bytes(p) for p in c.encode(None))
    assert len(packets) == len(ys)
    return packets


def decoder_context(codec):
    d = av.CodecContext.create(DEC[codec], "r")
    d.thread_count = 1
    d.options = {"err_detect": "explode"}
    return d


def decode(packets, codec):
    d = decoder_context(codec)
    frames = [f for p in packets for f in d.decode(av.Packet(p))] + d.decode(None)
    assert len(frames) == len(packets)
    for j, f in enumerate(frames):
        assert not f.is_corrupt and f.pict_type == (2 if j else 1), (j, f)
    return np.stack([planes(f) for f in frames])


def i420_8(a):
    return ((a + 2) >> 2).clip(0, 255).astype(np.uint8) if a.dtype == np.uint16 else a


def planes(f):
    if f.format.name == "yuv420p":
        return f.to_ndarray()
    assert f.format.name == "yuv420p10le"
    return np.concatenate(
        [
            np.frombuffer(p, np.uint16).reshape(-1, p.line_size // 2)[: p.height, : p.width].ravel()
            for p in f.planes
        ]
    ).reshape(-1, f.width)


def payload(packet, codec):
    """Discard only encoder-identification SEI. Retain all parameter sets."""
    import re

    if codec == "vvenc":
        return packet
    starts = [m.start() for m in re.finditer(b"\x00\x00\x00?\x01", packet)]
    out = []
    for a, b in zip(starts, starts[1:] + [len(packet)]):
        n = packet[a:b]
        raw = n.lstrip(b"\0")[1:]
        if codec == "x264":
            if raw[0] & 31 == 6 and raw[1] == 5:
                continue
        elif (raw[0] >> 1) & 63 == 39 and raw[2] == 5:
            continue
        out.append(n)
    return b"".join(out)


import hashlib
from dataclasses import dataclass

OUTCOMES = ("ok_full", "ok_enh", "hold_phy_crc", "hold_ref_reject", "hold_src_overflow")


def dimensions(width, height, scale):
    if scale not in SCALES:
        raise ValueError(scale)
    return tuple(round(n * scale / 8) * 8 for n in (width, height))


def display(rec, width, height):
    a = rgb(i420_8(rec))
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_CUBIC)


def tag(rec):
    return hashlib.blake2s(memoryview(rec), digest_size=1).digest()[0] & 31


@dataclass(frozen=True)
class Candidate:
    packet: bytes
    history: tuple
    packets: tuple
    rec: np.ndarray
    generation: int

    @property
    def scale(self):
        return self.history[-1][0]

    @property
    def qp(self):
        return self.history[-1][1]

    @property
    def idr(self):
        return bool(self.packet[0] & 32)


class Encoder:
    """Transactional GOP replay. Trials never mutate committed state."""

    def __init__(self, codec, width=256, height=256, gop=30, preset=None):
        self.codec = codec
        self.preset = preset or ("fast" if codec == "vvenc" else "medium")
        self.width, self.height = width, height
        self.gop = gop
        self.generation = 0
        self.history = self.packets = ()
        self.rec = None

    def trial(self, image, qp, scale=1.0, force_idr=False):
        assert image.shape == (self.height, self.width, 3) and image.dtype == np.uint8
        if not 1 <= qp <= (63 if self.codec == "vvenc" else 51):
            raise ValueError(qp)
        size = dimensions(self.width, self.height, scale)
        src = yuv(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        src.flags.writeable = False
        idr = (
            force_idr
            or not self.history
            or len(self.history) >= self.gop
            or self.history[-1][0] != scale
            or (self.codec == "vvenc" and qp != self.history[-1][1])
        )
        hist = (() if idr else self.history) + ((scale, qp, src),)
        q = [row[1] for row in hist]
        pkt = encode(
            [row[2] for row in hist],
            self.codec,
            self.preset,
            self.gop,
            q[0],
            None if self.codec == "vvenc" else q,
            verify_vvc=self.codec == "vvenc",
        )
        packets = tuple(payload(p, self.codec) for p in pkt)
        if not idr and packets[:-1] != self.packets:
            raise RuntimeError("replay changed an accepted access unit")
        recon = decode(packets, self.codec)
        if not idr and not np.array_equal(self.rec, recon[-2]):
            raise RuntimeError("reference mismatch")
        header = SCALES.index(scale) << 6 | (32 if idr else tag(self.rec))
        return Candidate(
            bytes([header]) + packets[-1], hist, packets, recon[-1].copy(), self.generation
        )

    def fit(self, image, capacity, force_idr=False, scales=SCALES):
        # Keep a VVC P picture whenever it fits. vvenc_reconfig returns
        # VVENC_ERR_NOT_SUPPORTED in 1.14, so QP changes start a new IDR.
        for scale in scales:
            hi = 64 if self.codec == "vvenc" else 52
            lo = 0
            best = None
            if (
                self.codec == "vvenc"
                and self.history
                and self.history[-1][0] == scale
                and not force_idr
            ):
                cand = self.trial(image, self.history[-1][1], scale)
                if len(cand.packet) <= capacity:
                    return cand
                lo = cand.qp
            while hi - lo > 1:
                mid = (lo + hi) // 2
                cand = self.trial(image, mid, scale, force_idr)
                if len(cand.packet) <= capacity:
                    hi, best = mid, cand
                else:
                    lo = mid
            if best is not None:
                return best
        return None

    def feedback(self, candidate, ack):
        if candidate is not None and candidate.generation != self.generation:
            raise ValueError("stale trial")
        if ack:
            if candidate is None:
                raise ValueError("ACK without packet")
            self.history, self.packets, self.rec = candidate.history, candidate.packets, candidate.rec
        self.generation += 1


class Decoder:
    """RX sees only delivered bytes. Flush each replay for buffered VVC output."""

    def __init__(self, codec, width=256, height=256):
        self.codec, self.width, self.height = codec, width, height
        self.packets = ()
        self.rec = self.scale = self.context = None

    def receive(self, packet):
        if not packet:
            return "hold_phy_crc"
        head = packet[0]
        scale = SCALES[head >> 6]
        idr = bool(head & 32)
        if not idr and (self.scale != scale or self.rec is None or tag(self.rec) != (head & 31)):
            return "hold_ref_reject"
        packets = (() if idr else self.packets) + (packet[1:],)
        w, h = dimensions(self.width, self.height, scale)
        try:
            if self.codec == "vvenc":
                rec = decode(packets, self.codec)[-1].copy()
            else:
                decoder = decoder_context(self.codec) if idr else self.context
                if decoder is None:
                    decoder = decoder_context(self.codec)
                    for p in self.packets:
                        decoder.decode(av.Packet(p))
                frames = decoder.decode(av.Packet(packet[1:]))
                assert len(frames) == 1 and not frames[0].is_corrupt
                assert frames[0].pict_type == (1 if idr else 2)
                rec = planes(frames[0])
            assert rec.shape == (h * 3 // 2, w)
        except (av.error.FFmpegError, AssertionError, ValueError):
            self.context = None
            return "hold_ref_reject"
        if self.codec != "vvenc":
            self.context = decoder
        self.packets, self.rec, self.scale = packets, rec, scale
        return "ok_full"

    def display(self):
        if self.rec is None:
            return np.full((self.height, self.width, 3), 128, np.uint8)
        return display(self.rec, self.width, self.height)


class Link:
    def __init__(self, codec, width=256, height=256, gop=30, preset=None):
        self.tx = Encoder(codec, width, height, gop, preset)
        self.rx = Decoder(codec, width, height)
        self.log = []
        self.force_idr = True

    def finish(self, candidate, crc=True, flip=False):
        c = candidate
        if c is not None and c.generation != self.tx.generation:
            raise ValueError("stale trial")
        outcome = "hold_src_overflow" if c is None else self.rx.receive(c.packet if crc else None)
        ack = outcome == "ok_full"
        return self._record(c, outcome, bool(c and ack != flip))

    def _record(self, c, outcome, tx_ack, **fields):
        self.tx.feedback(c, tx_ack)
        if c is not None and c.idr:
            self.force_idr = not tx_ack
        self.log.append(
            dict(
                frame=len(self.log),
                outcome=outcome,
                tx_ack=tx_ack,
                **fields,
                bytes=len(c.packet) if c else 0,
                scale=c.scale if c else None,
                qp=c.qp if c else None,
                idr=c.idr if c else None,
            )
        )
        return self.log[-1]

    def transmit(self, candidate, m, ch, mode="full", flips=(False, False)):
        """Run the actual bit-level link. Deliver decoded TB bytes including
        Annex B trailing_zero_8bits, without a side channel for packet length.
        """
        from arena_r1.phy_r1 import air, observe

        if candidate is None:
            row = self.finish(None)
            row.update(mcs=m, data_re=0)
            return row
        if candidate.generation != self.tx.generation:
            raise ValueError("stale trial")
        result = air(candidate.packet, m, ch, mode=mode, flips=flips)
        outcome = self.rx.receive(result["got"])
        ack = outcome == "ok_full"
        tx_ack = observe(ack, flips[int(result["retry"])])
        return self._record(
            candidate,
            outcome,
            tx_ack,
            mcs=m,
            data_re=result["data_re"],
            retry=result["retry"],
            undetected=result["undetected"],
        )

    def step(self, image, capacity, crc=True, flip=False):
        if len(self.log) % self.tx.gop == 0:
            self.force_idr = True
        return self.finish(self.tx.fit(image, capacity, self.force_idr), crc, flip)
