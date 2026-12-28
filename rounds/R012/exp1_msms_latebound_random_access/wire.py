"""Fixed roles for independent transactions. The sequence number is always zero."""
import struct
from binascii import crc_hqx

HEADER = struct.Struct("<HBBHH")
LENGTH = {(1, 0): 11, (2, 0): 1, (2, 1): 2, (3, 0): 1, (4, 0): 2}


def crc16(data):
    return crc_hqx(data, 0xFFFF)


def pack_packet(pkt_type, slot, payload):
    if type(payload) is not bytes or LENGTH.get((pkt_type, slot)) != len(payload):
        raise ValueError("invalid role or length")
    if pkt_type == 3 and payload[0] >= 32:
        raise ValueError("invalid query")
    prefix = HEADER.pack(0, pkt_type, slot, len(payload), 0)[:6]
    return prefix + crc16(prefix + payload).to_bytes(2, "little") + payload


def unpack_packet(raw_bytes):
    if type(raw_bytes) is not bytes or len(raw_bytes) < HEADER.size:
        return None
    seq, kind, slot, n, crc = HEADER.unpack_from(raw_bytes)
    data = raw_bytes[8:]
    if seq or len(data) != n or LENGTH.get((kind, slot)) != n:
        return None
    if crc16(raw_bytes[:6] + data) != crc or (kind == 3 and data[0] >= 32):
        return None
    return kind, slot, data


def receive(raw, kind, slot=0):
    packet = unpack_packet(raw)
    if packet is None or packet[:2] != (kind, slot):
        return None
    return int.from_bytes(packet[2], "little")


def send(kind, word, slot=0):
    return pack_packet(kind, slot, int(word).to_bytes(LENGTH[kind, slot], "little"))
