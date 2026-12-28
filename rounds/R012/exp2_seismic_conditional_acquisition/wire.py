"""Fixed role headers. Decoder has no sender context or event-specific defaults."""
from binascii import crc_hqx
from dataclasses import dataclass
import struct

HEADER = struct.Struct("<HBBHH")
F, U, L, SECOND_L, RICH, CSI = range(6)
ROLES = ((1, 0, 1), (1, 1, 1), (2, 2, 1), (2, 3, 1), (2, 2, 10), (3, 4, 1))
TAU = 1/21


def packet(role, value):
    typ, slot, size = ROLES[role]
    payload = value if isinstance(value, bytes) else bytes([int(value)])
    if len(payload) != size:
        raise ValueError("payload length")
    prefix = HEADER.pack(0, typ, slot, size, 0)[:6]
    return prefix + struct.pack("<H", crc_hqx(prefix + payload, 0xffff)) + payload


def parse(raw):
    if not isinstance(raw, bytes) or len(raw) < HEADER.size:
        raise ValueError("short packet")
    seq, typ, slot, n, crc = HEADER.unpack_from(raw)
    payload = raw[8:]
    if crc_hqx(raw[:6] + payload, 0xffff) != crc:
        raise ValueError("CRC")
    if seq or n != len(payload) or (typ, slot, n) not in ROLES:
        raise ValueError("header")
    return ROLES.index((typ, slot, n)), payload


@dataclass(frozen=True)
class Receiver:
    silence: tuple
    joint: object = None


def decode_seismic(raw_pkts: list[bytes | None], b_joint: float, frozen_rx) -> int:
    early = late = None
    for raw in raw_pkts:
        if raw is None:
            continue
        role, payload = parse(raw)
        if role in (F, U):
            early = payload[0]
        elif role in (L, SECOND_L):
            late = payload[0]
        elif role == RICH:
            # Float64 late posterior is sufficient for the prescribed loss.
            return int(struct.unpack("<dBB", payload)[0] >= TAU)
        else:
            raise ValueError("control is not evidence")
    if late is not None:
        if early is not None and frozen_rx.joint is not None:
            return int(frozen_rx.joint[early, late] >= TAU)
        return int(late/255 >= TAU)
    if early is not None:
        return int(early/255 >= TAU)
    return int(frozen_rx.silence[round(40*b_joint)])
