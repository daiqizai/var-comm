#!/usr/bin/env python3
"""Deterministic equal-byte (12,288 B) framed image codecs and exact reflection-shift operators for R39-P1."""

from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from PIL import Image


HEADER_FMT = ">2sH"
HEADER_BYTES = 4
CODEC_TAGS = {
    "JPEG": b"JG",
    "JPEG2000": b"J2",
    "WebP": b"WP",
}
TAG_TO_CODEC = {v: k for k, v in CODEC_TAGS.items()}


@dataclass(frozen=True)
class EncodedFrame:
    codec: str
    packet: bytes
    total_bytes: int
    header_bytes: int
    useful_payload_bytes: int
    padding_bytes: int
    quality_param: float
    packet_sha256: str


def shift_reflect(arr: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
    """Shift an image (H,W,C) or map (H,W) by (+dy down, +dx right) using integer reflection padding.

    Under this exact convention:
        out[r + dy, c + dx] == arr[r, c]
    for every interior coordinate (r, c) where 0 <= r + dy < H and 0 <= c + dx < W.
    Zero interpolation is performed.
    """
    if dy == 0 and dx == 0:
        return arr.copy()
    h, w = arr.shape[:2]
    pad_y = abs(dy)
    pad_x = abs(dx)
    if arr.ndim == 3:
        padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    elif arr.ndim == 2:
        padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")
    r0 = pad_y - dy
    c0 = pad_x - dx
    return np.ascontiguousarray(padded[r0 : r0 + h, c0 : c0 + w])


def unshift_reflect(arr: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
    """Exact inverse of shift_reflect on the shared interior: unshift_reflect(shift_reflect(X, dy, dx), dy, dx) == X."""
    return shift_reflect(arr, dy=-dy, dx=-dx)


def _encode_raw_payload(im: Image.Image, codec: str, param: float, cfg: Dict) -> bytes:
    buf = io.BytesIO()
    if codec == "JPEG":
        c = cfg["jpeg"]
        im.save(
            buf,
            format="JPEG",
            quality=int(round(param)),
            subsampling=int(c["subsampling"]),
            optimize=bool(c["optimize"]),
        )
    elif codec == "JPEG2000":
        c = cfg["jpeg2000"]
        im.save(
            buf,
            format="JPEG2000",
            quality_mode=str(c["quality_mode"]),
            quality_layers=[float(param)],
            irreversible=bool(c["irreversible"]),
        )
    elif codec == "WebP":
        c = cfg["webp"]
        im.save(
            buf,
            format="WEBP",
            quality=int(round(param)),
            method=int(c["method"]),
        )
    else:
        raise ValueError(f"Unsupported rate-matched codec: {codec}")
    return buf.getvalue()


def encode_equal_byte_frame(rgb_u8: np.ndarray, codec: str, codec_cfg: Dict) -> EncodedFrame:
    """Deterministically select the highest permitted quality fitting within target_total_bytes (12,288 B)."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected uint8 RGB (H,W,3), got {rgb_u8.dtype} {rgb_u8.shape}")

    target_total = int(codec_cfg["target_total_bytes"])
    header_bytes = int(codec_cfg["header_bytes"])
    max_payload = int(codec_cfg["max_payload_bytes"])
    assert header_bytes == HEADER_BYTES and target_total == header_bytes + max_payload

    im = Image.fromarray(rgb_u8, mode="RGB")

    best_payload: bytes | None = None
    best_param: float | None = None

    if codec in ("JPEG", "WebP"):
        sub = codec_cfg["jpeg"] if codec == "JPEG" else codec_cfg["webp"]
        lo = int(sub["quality_min"])
        hi = int(sub["quality_max"])
        while lo <= hi:
            mid = (lo + hi) // 2
            payload = _encode_raw_payload(im, codec, mid, codec_cfg)
            if len(payload) <= max_payload:
                best_payload = payload
                best_param = float(mid)
                lo = mid + 1
            else:
                hi = mid - 1
    elif codec == "JPEG2000":
        sub = codec_cfg["jpeg2000"]
        # OpenJPEG quality_mode='rates': smaller rate => higher quality => larger file.
        lo = float(sub["rate_min"])
        hi = float(sub["rate_max"])
        iters = int(sub["binary_search_iters"])
        # Verify upper bound (lowest quality) fits.
        hi_payload = _encode_raw_payload(im, codec, hi, codec_cfg)
        if len(hi_payload) <= max_payload:
            best_payload = hi_payload
            best_param = hi
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            payload = _encode_raw_payload(im, codec, mid, codec_cfg)
            if len(payload) <= max_payload:
                best_payload = payload
                best_param = mid
                hi = mid
            else:
                lo = mid
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    if best_payload is None or best_param is None:
        raise RuntimeError(f"Codec {codec} could not fit image within {max_payload} payload bytes.")

    n_useful = len(best_payload)
    n_pad = target_total - header_bytes - n_useful
    if n_pad < 0:
        raise RuntimeError(f"Negative padding {n_pad} for {codec}")

    header = struct.pack(HEADER_FMT, CODEC_TAGS[codec], n_useful)
    packet = header + best_payload + (b"\x00" * n_pad)
    if len(packet) != target_total:
        raise RuntimeError(f"Packet length mismatch: {len(packet)} != {target_total}")

    return EncodedFrame(
        codec=codec,
        packet=packet,
        total_bytes=len(packet),
        header_bytes=header_bytes,
        useful_payload_bytes=n_useful,
        padding_bytes=n_pad,
        quality_param=float(best_param),
        packet_sha256=hashlib.sha256(packet).hexdigest(),
    )


def decode_equal_byte_frame(packet: bytes, expected_shape: Tuple[int, int] = (480, 640)) -> Tuple[str, np.ndarray]:
    """Decode strictly from the 12,288-byte packet with zero external side information (G04/G05)."""
    if len(packet) != 12288:
        raise ValueError(f"Expected exact 12288-byte packet, got {len(packet)}")
    tag, n_useful = struct.unpack(HEADER_FMT, packet[:HEADER_BYTES])
    if tag not in TAG_TO_CODEC:
        raise ValueError(f"Unknown codec tag: {tag!r}")
    if n_useful == 0 or HEADER_BYTES + n_useful > len(packet):
        raise ValueError(f"Invalid useful payload length: {n_useful}")
    payload = packet[HEADER_BYTES : HEADER_BYTES + n_useful]
    with Image.open(io.BytesIO(payload)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h_exp, w_exp = expected_shape
    if rgb.shape != (h_exp, w_exp, 3):
        raise ValueError(f"Decoded shape {rgb.shape} != expected {(h_exp, w_exp, 3)}")
    return TAG_TO_CODEC[tag], np.ascontiguousarray(rgb)


def self_test_codecs_and_shifts(codec_cfg: Dict) -> None:
    """Synthetic self-test (no dataset access) verifying bit-exact shift inversion and 12,288B codecs."""
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    # Test coordinate ramp shift/unshift exactness on interior [32:H-32, 32:W-32]
    ramp = (yy * 1000 + xx).astype(np.int64)
    for dy, dx in [(0, 0), (0, 1), (0, 4), (0, 7), (0, 12), (4, 0), (8, 0), (0, -4)]:
        s = shift_reflect(ramp, dy=dy, dx=dx)
        u = unshift_reflect(s, dy=dy, dx=dx)
        assert np.array_equal(u[32 : h - 32, 32 : w - 32], ramp[32 : h - 32, 32 : w - 32]), f"Failed shift ({dy},{dx})"
        # Verify forward mapping out[r+dy, c+dx] == arr[r, c]
        r_test, c_test = 100, 200
        assert s[r_test + dy, c_test + dx] == ramp[r_test, c_test], f"Forward shift mismatch ({dy},{dx})"

    # Test equal-byte encode/decode round-trip across all 3 rate-matched codecs
    rng = np.random.default_rng(12345)
    synth = np.zeros((h, w, 3), dtype=np.uint8)
    synth[..., 0] = ((xx * 0.25 + yy * 0.15) % 255).astype(np.uint8)
    synth[..., 1] = ((120 * (xx > 300) + 40 * ((yy // 40) % 2)) % 255).astype(np.uint8)
    synth[..., 2] = ((80 * ((xx // 24 + yy // 24) % 2) + 50) % 255).astype(np.uint8)
    synth = np.clip(synth.astype(np.int32) + rng.integers(-10, 11, size=synth.shape), 0, 255).astype(np.uint8)

    for codec in codec_cfg["rate_matched_arms"]:
        ef = encode_equal_byte_frame(synth, codec, codec_cfg)
        assert ef.total_bytes == 12288
        assert ef.header_bytes + ef.useful_payload_bytes + ef.padding_bytes == 12288
        dec_codec, dec_rgb = decode_equal_byte_frame(ef.packet, (h, w))
        assert dec_codec == codec
        assert dec_rgb.shape == (h, w, 3) and dec_rgb.dtype == np.uint8
        mae = float(np.mean(np.abs(dec_rgb.astype(np.float32) - synth.astype(np.float32))))
        assert mae < 40.0, f"Unexpectedly high decode MAE {mae} for {codec}"


if __name__ == "__main__":
    import json
    from pathlib import Path

    cfg = json.loads((Path(__file__).resolve().parent / "prereg_config.json").read_text())
    self_test_codecs_and_shifts(cfg["codecs"])
    print("codecs_r39.py synthetic self-test PASSED.")
