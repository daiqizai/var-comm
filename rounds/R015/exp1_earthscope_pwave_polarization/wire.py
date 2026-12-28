"""Closed 20 B / 28 B / 44 B wire framing, CRC-16/CCITT-FALSE, and bit packing for R015-EXP1."""

from __future__ import annotations

import struct
import numpy as np


MAGIC_VER = 0xB5
ALLOWED_BUDGETS = (20, 28, 44)
K5_METHOD_ID = 5


def _build_crc16_table() -> tuple[int, ...]:
    tbl = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    tbl = CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


class WireFormatError(ValueError):
    """Raised when packet magic, length, flags, or CRC-16 check fails."""


def pack_packet(
    method_id: int,
    budget_bytes: int,
    station_or_flags: int,
    event_slot: int,
    payload: bytes,
) -> bytes:
    if budget_bytes not in ALLOWED_BUDGETS:
        raise WireFormatError(f"Unsupported budget {budget_bytes}")
    if len(payload) != budget_bytes - 8:
        raise WireFormatError(f"Payload length {len(payload)} != {budget_bytes - 8}")
    if method_id != K5_METHOD_ID and station_or_flags != 0:
        raise WireFormatError(f"Non-zero station_or_flags={station_or_flags} forbidden for method {method_id}")
    if not (0 <= method_id <= 255 and 0 <= station_or_flags <= 255 and 0 <= event_slot <= 0xFFFF):
        raise WireFormatError("Header integer out of range")

    prefix6 = struct.pack(">BBBBH", MAGIC_VER, method_id, budget_bytes, station_or_flags, event_slot)
    crc = crc16_ccitt(prefix6 + payload)
    pkt = prefix6 + struct.pack(">H", crc) + payload
    if len(pkt) != budget_bytes:
        raise AssertionError("Packet size invariant violated")
    return pkt


def unpack_packet_no_event_slot(pkt: bytes) -> tuple[int, int, int, bytes]:
    """Verify magic, length, flags, and CRC-16; intentionally omits event_slot_u16."""
    n = len(pkt)
    if n not in ALLOWED_BUDGETS:
        raise WireFormatError(f"Invalid packet length {n}")
    magic, method_id, budget_u8, station_or_flags, _unused_slot, rx_crc = struct.unpack_from(">BBBBHH", pkt, 0)
    if magic != MAGIC_VER:
        raise WireFormatError(f"Bad magic {magic:#x}")
    if budget_u8 != n:
        raise WireFormatError(f"Header budget {budget_u8} != len {n}")
    if method_id != K5_METHOD_ID and station_or_flags != 0:
        raise WireFormatError(f"Illegal non-zero flags {station_or_flags} on method {method_id}")
    payload = pkt[8:]
    calc_crc = crc16_ccitt(pkt[:6] + payload)
    if calc_crc != rx_crc:
        raise WireFormatError(f"CRC-16 mismatch: {calc_crc:#06x} != {rx_crc:#06x}")
    return method_id, budget_u8, station_or_flags, payload


def pack_variable_bits(indices: np.ndarray, bit_widths: np.ndarray, total_bytes: int) -> bytes:
    total_bits_cap = total_bytes * 8
    used_bits = int(np.sum(bit_widths))
    if used_bits > total_bits_cap:
        raise ValueError(f"Bit overflow: {used_bits} > {total_bits_cap}")
    acc = 0
    nbits = 0
    out = bytearray()
    for val, bw in zip(indices.tolist(), bit_widths.tolist()):
        if bw <= 0:
            continue
        mask = (1 << bw) - 1
        if not (0 <= val <= mask):
            raise ValueError(f"Quantizer index {val} out of {bw}-bit range")
        acc = (acc << bw) | (val & mask)
        nbits += bw
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        out.append((acc << (8 - nbits)) & 0xFF)
    while len(out) < total_bytes:
        out.append(0)
    return bytes(out)


def unpack_variable_bits(buf: bytes, bit_widths: np.ndarray) -> np.ndarray:
    used_bits = int(np.sum(bit_widths))
    if used_bits > len(buf) * 8:
        raise WireFormatError(f"Insufficient buffer {len(buf)*8} bits for {used_bits} bits")
    out = np.zeros(len(bit_widths), dtype=np.int32)
    acc = 0
    nbits = 0
    pos = 0
    n_buf = len(buf)
    for idx, bw in enumerate(bit_widths.tolist()):
        if bw <= 0:
            continue
        while nbits < bw:
            if pos >= n_buf:
                raise WireFormatError("Unexpected end of bit buffer")
            acc = (acc << 8) | buf[pos]
            nbits += 8
            pos += 1
        nbits -= bw
        out[idx] = (acc >> nbits) & ((1 << bw) - 1)
        acc &= (1 << nbits) - 1
    return out


def exhaustive_single_bit_crc_audit(packets: list[bytes]) -> dict:
    """Flip every single bit of every packet and verify 100.000000% CRC rejection."""
    total_packets = len(packets)
    total_flips = 0
    rejected_flips = 0
    for pkt in packets:
        ba = bytearray(pkt)
        n = len(ba)
        for byte_idx in range(n):
            orig = ba[byte_idx]
            for bit in range(8):
                total_flips += 1
                ba[byte_idx] = orig ^ (1 << bit)
                mutated = bytes(ba)
                rx_crc = (mutated[6] << 8) | mutated[7]
                calc_crc = crc16_ccitt(mutated[:6] + mutated[8:])
                if calc_crc != rx_crc:
                    rejected_flips += 1
            ba[byte_idx] = orig
    rate = rejected_flips / float(max(total_flips, 1))
    return {
        "total_packets_tested": total_packets,
        "total_single_bit_flips": total_flips,
        "rejected_single_bit_flips": rejected_flips,
        "unrejected_single_bit_flips": total_flips - rejected_flips,
        "rejection_rate": rate,
    }
