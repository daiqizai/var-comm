"""Closed 9 B per-witness (3 x 9 B = 27 B per patient) wire framing & CRC-16 for R015-EXP2."""

from __future__ import annotations

import struct


MAGIC_VER = 0xB6
PACKET_BYTES = 9
MODE_HARD_1BIT = 1
MODE_SOFT_8BIT = 8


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


class WitnessWireError(ValueError):
    """Raised on malformed 9 B witness packet or CRC-16 mismatch."""


def pack_witness_packet(
    witness_id: int,
    mode_u8: int,
    patient_slot: int,
    payload_u8: int,
) -> bytes:
    """Serialize a strictly closed 9 B packet (8 B header + 1 B payload)."""
    if witness_id not in (0, 1, 2, 3):
        raise WitnessWireError(f"Invalid witness_id {witness_id}")
    if mode_u8 not in (MODE_HARD_1BIT, MODE_SOFT_8BIT):
        raise WitnessWireError(f"Invalid mode_u8 {mode_u8}")
    if mode_u8 == MODE_HARD_1BIT and payload_u8 not in (0, 1):
        raise WitnessWireError(f"1-bit mode payload {payload_u8} has illegal upper bits")
    if not (0 <= payload_u8 <= 255 and 0 <= patient_slot <= 0xFFFF):
        raise WitnessWireError("Integer out of range")

    prefix6 = struct.pack(">BBBBH", MAGIC_VER, witness_id, mode_u8, 0, patient_slot)
    pay1 = struct.pack(">B", payload_u8)
    crc = crc16_ccitt(prefix6 + pay1)
    pkt = prefix6 + struct.pack(">H", crc) + pay1
    assert len(pkt) == PACKET_BYTES
    return pkt


def unpack_witness_packet_no_slot(pkt: bytes) -> tuple[int, int, int]:
    """Verify magic, length=9, zero flags, and CRC-16; strips patient_slot_u16."""
    if len(pkt) != PACKET_BYTES:
        raise WitnessWireError(f"Expected 9 B packet, got {len(pkt)} B")
    magic, witness_id, mode_u8, flags_u8, _unused_slot, rx_crc, payload_u8 = struct.unpack(">BBBBHHB", pkt)
    if magic != MAGIC_VER:
        raise WitnessWireError(f"Bad magic {magic:#x}")
    if flags_u8 != 0:
        raise WitnessWireError(f"Non-zero flags {flags_u8} forbidden")
    if witness_id not in (0, 1, 2, 3) or mode_u8 not in (MODE_HARD_1BIT, MODE_SOFT_8BIT):
        raise WitnessWireError("Header witness/mode invalid")
    if mode_u8 == MODE_HARD_1BIT and payload_u8 not in (0, 1):
        raise WitnessWireError("Illegal upper bits in 1-bit mode")
    calc_crc = crc16_ccitt(pkt[:6] + pkt[8:9])
    if calc_crc != rx_crc:
        raise WitnessWireError(f"CRC-16 mismatch: {calc_crc:#06x} != {rx_crc:#06x}")
    return witness_id, mode_u8, payload_u8


def quantize_logodds_u8(log_odds: float) -> int:
    clipped = min(6.0, max(-6.0, float(log_odds)))
    q = int(round(((clipped + 6.0) / 12.0) * 255.0))
    return min(255, max(0, q))


def dequantize_logodds_u8(payload_u8: int) -> float:
    return -6.0 + 12.0 * (float(payload_u8) / 255.0)


def exhaustive_single_bit_crc_audit_9b(packets: list[bytes]) -> dict:
    total_packets = len(packets)
    total_flips = 0
    rejected = 0
    for pkt in packets:
        ba = bytearray(pkt)
        for byte_idx in range(PACKET_BYTES):
            orig = ba[byte_idx]
            for bit in range(8):
                total_flips += 1
                ba[byte_idx] = orig ^ (1 << bit)
                mutated = bytes(ba)
                rx_crc = (mutated[6] << 8) | mutated[7]
                calc_crc = crc16_ccitt(mutated[:6] + mutated[8:9])
                if calc_crc != rx_crc:
                    rejected += 1
            ba[byte_idx] = orig
    return {
        "total_packets_tested": total_packets,
        "total_single_bit_flips": total_flips,
        "rejected_single_bit_flips": rejected,
        "unrejected_single_bit_flips": total_flips - rejected,
        "rejection_rate": rejected / float(max(total_flips, 1)),
    }
