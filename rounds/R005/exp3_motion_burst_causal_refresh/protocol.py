"""CPU-only experiment, locked development inputs and actual wire codec."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import io
import json
from pathlib import Path
import zlib
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "design.json").read_text())
H, P = D["H"], D["prefix_frames"]
LS = np.array(D["L"])
FMT = ["Fmt_Pos8B", "Fmt_Pos7B_Vel1B", "Fmt_Pos6B_Vel2B"]
FILTERS = ["CV-KF", "CA-KF", "IMM-KF", "AR"]
DIGEST = "c8b77d1283375134f652f925ca6066199e048f2087fdca0eedc24a107028ab9e"


def load_dev(manifest, root):
    if manifest.name != "exp3_motion_dev_manifest.json" or manifest.parent.name != "dev_only":
        raise ValueError("Only the registered dev manifest is supported")
    if manifest.is_symlink():
        raise ValueError("Manifest link")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Development manifest fingerprint mismatch")
    m = json.loads(data)
    assert m["split"] == "dev"
    groups = {name: {u: [] for u in m[key]} for name, key in
              [("UJI", "uji_writers"), ("CULM", "culm_subjects")]}
    assert [len(v) for v in groups.values()] == [30, 6]
    for row in m["uji_trajectories"]:
        groups["UJI"][row["writer_id"]].append(np.asarray(row["points_xy"], float))
    max_time_error = 0.
    for row in m["culm_files"]:
        rel = Path(row["rel_csv"])
        unit = row["subject_id"]
        assert unit in groups["CULM"] and len(rel.parts) == 2 and rel.parts[0] == unit
        path = root / rel
        assert not path.parent.is_symlink() and not path.is_symlink()
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        a = np.loadtxt(io.BytesIO(raw), delimiter=";", skiprows=1)
        error = np.max(abs(a[:, 0] - np.arange(1, len(a)+1)/120))
        max_time_error = max(max_time_error, error)
        assert error <= .005001 and np.isfinite(a).all()
        groups["CULM"][unit].append(a[:, 1:])
    return groups, max_time_error


def screen(groups, error):
    """Capacity audit. Exact source recovery cannot bound a relative squared loss."""
    out = {"manifest_sha256": DIGEST, "max_time_roundoff_s": error,
           "full_dual_delivery_probability_12B": 0,
           "relative_mse_gain_upper_bound": 1.0,
           "basis": "One addressed frame cannot deliver both current packets. Zero risk oracle allows 100% relative improvement for positive baseline."}
    for name, g in groups.items():
        tracks = [x for xs in g.values() for x in xs]
        sizes = [len(zlib.compress(x.astype(">f8").tobytes(), 9)) for x in tracks]
        out[name] = dict(units=len(g), tracks=len(tracks), samples=sum(map(len, tracks)),
                         deflate_bytes=sum(sizes), min_deflated_track_bytes=min(sizes))
    return out


def widths(n, d):
    return [n//d + (i >= d-n%d) for i in range(d)]


def quantize(a, bits, bound):
    levels = (1 << np.array(bits)) - 1
    return np.rint((np.clip(a/bound, -1, 1)+1)*.5*levels).astype(np.uint64)


def crc16(buf):
    """CRC-16/CCITT-FALSE, parallel over frames."""
    r = np.full(buf.shape[:-1], 65535, np.uint16)
    for b in np.moveaxis(buf, -1, 0):
        r ^= b.astype(np.uint16) << 8
        for _ in range(8):
            r = (r << 1) ^ ((r >> 15)*np.uint16(0x1021))
    return np.stack([r >> 8, r & 255], -1).astype(np.uint8)


def encode(p, v, mode, seq, subject, c):
    """Last axis = coordinates. Header: 13-bit sequence, 1-bit target, 2-bit mode."""
    d = c["dimension"]
    if mode not in range(3) or p.shape[-1] != d:
        raise ValueError("bad frame")
    word = np.zeros(p.shape[:-1], np.uint64)
    for a, n, bound in [(p, 64-8*mode, c["position_limit"]),
                        (v, 8*mode, c["velocity_limit"])]:
        if n:
            bits = widths(n, d)
            q = quantize(a, bits, bound)
            for j, b in enumerate(bits):
                word = (word << b) | q[..., j]
    head = ((np.asarray(seq, dtype=np.int64) % 8192) << 3) | (np.asarray(subject, dtype=np.int64) << 2) | mode
    buf = np.empty(word.shape+(10,), np.uint8)
    buf[..., 0], buf[..., 1] = head >> 8, head & 255
    buf[..., 2:] = (word[..., None] >> np.arange(56, -1, -8, dtype=np.uint64)) & 255
    return np.concatenate([buf, crc16(buf)], -1)


def decode(frame, c):
    if frame.dtype != np.uint8 or frame.shape[-1] != 12 or not np.array_equal(
            crc16(frame[..., :10]), frame[..., 10:]):
        raise ValueError("CRC or size")
    head = frame[..., 0].astype(np.int64)*256 + frame[..., 1]
    mode = int((head & 3).flat[0])
    if mode > 2 or not np.all((head & 3) == mode):
        raise ValueError("need homogeneous valid frame mode")
    word = np.zeros(frame.shape[:-1], np.uint64)
    for b in np.moveaxis(frame[..., 2:10], -1, 0):
        word = (word << 8) | b.astype(np.uint64)
    rem, result = 64, []
    for n, bound in [(64-8*mode, c["position_limit"]), (8*mode, c["velocity_limit"])]:
        if not n:
            result.append(None)
            continue
        vals = []
        for bits in widths(n, c["dimension"]):
            rem -= bits
            levels = (1 << bits)-1
            vals.append((((word >> rem) & levels).astype(float)*2/levels-1)*bound)
        result.append(np.stack(vals, -1))
    return head >> 3, (head >> 2) & 1, mode, *result


def request(seq, lag):
    if np.any((lag < 1) | (lag > 255)):
        raise ValueError("invalid lag")
    buf = np.stack([np.broadcast_to(seq, lag.shape) % 256, lag], -1).astype(np.uint8)
    return np.concatenate([buf, crc16(buf)], -1)


def parse_request(buf):
    if buf.shape[-1] != 4 or not np.array_equal(crc16(buf[..., :2]), buf[..., 2:]):
        raise ValueError("request")
    return buf[..., 0].astype(int), buf[..., 1].astype(int)


def ge(L):
    q = D["epsilon"]/(1-D["epsilon"])/L
    return np.array([[1-q, q], [1/L, 1-1/L]])


def law(times, L):
    """Rows = t0 good/bad. Columns = chronological binary masks (1=received)."""
    trans = ge(L)
    prob = np.array([.8, .2])[:, None]
    prev = np.array([[0], [1]])
    last = 0
    for t in times:
        m = np.linalg.matrix_power(trans, t-last)
        prob = (prob[..., None]*m[prev, ::-1]).reshape(2, -1)
        prev = np.arange(prob.shape[1])[None, :] % 2 ^ 1
        last = t
    return prob
