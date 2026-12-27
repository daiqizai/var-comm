"""Two-description grayscale WebP codes. The receiver accepts only wire bytes."""
from io import BytesIO
import struct

import numpy as np
from PIL import Image, ImageFilter

N = 256
CAP = 2048
NAMES = (
    "C1_Rep_FullWebP",
    "C2_Split_TwoHalfStream",
    "C3_BasePreview_Plus_SplitHiWebP",
    "C4_BasePreview_Plus_SplitHiWebP_LightBase",
    "C5_Checkerboard_Quincunx_MDC",
    "C6_FullWebP_Plus_ResidualPatch",
)
# Magic, codec:3/index:1/parameter:4, W-1, H-1, preview Q, detail Q, base length.
HEADER = struct.Struct(">cBBBBBH")
BODY = CAP - HEADER.size
PREVIEW = {3: 600, 4: 350, 5: 350, 6: 450}
RADII = (0, .45, .65, .85, 1.1, 1.5, 2, 3, 5, 8, 16, 32)
STEPS = (.25, .5, 1, 2, 4, 8, 16)
PHASE = np.indices((N, N)).sum(axis=0) % 2


def check_size(packet):
    if len(packet) > CAP:
        raise AssertionError(f"wire cap exceeded: {len(packet)}")


def _pack(codec, index, param, q, detail, base=b"", base_q=255):
    flags = (codec << 5) | (index << 4) | param
    packet = HEADER.pack(b"M", flags, N-1, N-1, base_q, q, len(base)) + base + detail
    check_size(packet)
    return packet


def unpack(packet):
    check_size(packet)
    magic, flags, w, h, bq, q, size = HEADER.unpack_from(packet)
    c, i, p = flags >> 5, (flags >> 4) & 1, flags & 15
    base = packet[HEADER.size:HEADER.size+size]
    detail = packet[HEADER.size+size:]
    if (magic != b"M" or (w+1, h+1) != (N, N) or not 1 <= c <= 6 or
            q > 100 or not detail or (c == 1 and i) or
            bool(size) != (c in (3, 4, 5) or (c == 6 and i == 1)) or
            (bq > 100 if size else bq != 255) or size > PREVIEW.get(c, 0) or
            p >= len(STEPS if c == 5 or (c == 6 and i) else RADII)):
        raise ValueError("invalid wire header")
    return c, i, p, q, detail, base, bq


def _webp(image, q):
    buf = BytesIO()
    image.save(buf, "WEBP", quality=q, method=4)
    return buf.getvalue()


def _fit(image, budget):
    """Fast rate search for auxiliary streams. None if even Q0 overflows."""
    data = _webp(image, 0)
    if len(data) > budget:
        return None
    lo, hi = 0, 101
    while hi-lo > 1:
        q = (lo+hi)//2
        trial = _webp(image, q)
        if len(trial) <= budget:
            data, lo = trial, q
        else:
            hi = q
    return lo, data


def _full_streams(image):
    # Descend the entire integer Q range: WebP sizes need not be monotone.
    pending = {1: BODY, 2: 2*BODY, 3: 2*(BODY-600), 4: 2*(BODY-350)}
    result = {}
    for p, radius in enumerate(RADII):
        source = image if not p else image.filter(ImageFilter.GaussianBlur(radius))
        if p and len(_webp(source, 0)) > max(pending.values()):
            continue
        for q in range(100, -1, -1):
            data = _webp(source, q)
            for c in list(pending):
                if len(data) <= pending[c]:
                    result[c] = p, q, data
                    del pending[c]
            if not pending:
                return result
    raise ValueError("full-resolution rate search failed")


def _preview(image, budget):
    for side in (96, 80, 64, 48, 32, 16):
        result = _fit(image.resize((side, side), Image.Resampling.LANCZOS), budget)
        if result:
            return result
    raise ValueError("preview rate search failed")


def _pixels(data, preview=False):
    with Image.open(BytesIO(data), formats=["WEBP"]) as im:
        if preview:
            im = im.convert("L").resize((N, N), Image.Resampling.BICUBIC)
        return np.array(im.convert("L"), dtype=np.uint8)


def _u8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _enhance(c, i, preview, residual):
    bq, base = preview
    for p, step in enumerate(STEPS):
        symbols = _u8(128 + residual/step)
        result = _fit(Image.fromarray(symbols), BODY-PREVIEW[c])
        if result:
            return _pack(c, i, p, *result, base, bq)
    raise ValueError("residual rate search failed")


def encode_all(x):
    if x.shape != (N, N) or x.dtype != np.uint8:
        raise ValueError("expected uint8 luminance")
    image = Image.fromarray(x)
    streams = _full_streams(image)
    repeated = _pack(1, 0, *streams[1])
    pairs = [(repeated, repeated)]
    previews = {b: _preview(image, b) for b in set(PREVIEW.values())}
    for c in (2, 3, 4):
        p, q, stream = streams[c]
        if c == 2:
            stream = stream.ljust(2*BODY, b"\0")
            bq, base = 255, b""
        else:
            bq, base = previews[PREVIEW[c]]
        mid = len(stream)//2
        pairs.append((_pack(c, 0, p, q, stream[:mid], base, bq),
                      _pack(c, 1, p, q, stream[mid:], base, bq)))
    low = previews[PREVIEW[5]]
    residual = x.astype(float) - _pixels(low[1], True)
    pairs.append(tuple(_enhance(5, i, low, residual[PHASE == i].reshape(N, N//2))
                       for i in (0, 1)))
    residual = x.astype(float) - _pixels(streams[1][2])
    pairs.append((_pack(6, 0, *streams[1]), _enhance(6, 1, previews[450], residual)))
    return dict(zip(NAMES, pairs))


def _interpolate(samples, mask):
    """Directional cubic at missing sites using known sites one and three away."""
    a = np.pad(samples.astype(float), 3, mode="reflect")
    estimates, weights = [], []
    for axis in (0, 1):
        def shift(k):
            start = 3+k
            if axis == 0:
                return a[start:start+N, 3:-3]
            return a[3:-3, start:start+N]

        l, r = shift(-1), shift(1)
        estimates.append((9*(l+r)-shift(-3)-shift(3))/16)
        weights.append(1/(4+abs(l-r)))
    pred = np.average(estimates, axis=0, weights=weights)
    return np.where(mask, samples, _u8(pred))


def decode(pkt_0=None, pkt_1=None):
    received = {}
    for slot, packet in enumerate((pkt_0, pkt_1)):
        if packet is None:
            continue
        item = unpack(packet)
        if item[0] != 1 and item[1] != slot:
            raise ValueError("wrong packet index")
        received[slot] = item
    if not received:
        return np.full((N, N), 128, dtype=np.uint8)
    c, _, _, _, detail, base, _ = next(iter(received.values()))
    if any(item[0] != c for item in received.values()):
        raise ValueError("mixed codecs")
    if c == 1:
        if len(received) == 2 and pkt_0 != pkt_1:
            raise ValueError("repetition mismatch")
        return _pixels(detail)
    if c in (2, 3, 4):
        if len(received) == 1:
            return _pixels(base, True) if base else decode()
        stream = received[0][4] + received[1][4]
        if c == 2:
            stream = stream[:8+int.from_bytes(stream[4:8], "little")]
        return _pixels(stream)
    if c == 5:
        out = np.zeros((N, N), dtype=np.uint8)
        for i, packet in received.items():
            mask = PHASE == i
            delta = (_pixels(packet[4]).astype(float).ravel()-128)*STEPS[packet[2]]
            out[mask] = _u8(_pixels(packet[5], True)[mask] + delta)
        return out if len(received) == 2 else _interpolate(out, mask)
    if 0 not in received:
        return _pixels(base, True)
    full = _pixels(received[0][4])
    if 1 not in received:
        return full
    delta = (_pixels(received[1][4]).astype(float)-128)*STEPS[received[1][2]]
    return _u8(full + delta)
