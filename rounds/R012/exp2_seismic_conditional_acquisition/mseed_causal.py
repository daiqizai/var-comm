"""SEED 2 records, common sample grid and causal DS-044 features."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

DEV_SHA = "f87daa35b3dff617680b5bb0ec0dfed06e0939a09e16751aac6edf7d597b2273"
GAMMA_KEY = "gamma_future_pga_threshold_ms2_locked_on_dev_train_q78"
FEATURES = ("log10_pga_05", "log10_pgv_05", "log10_cav2_05", "growth_025_05",
            "log10_tauc_05", "vh_ratio_05", "log10_pga_20", "log10_pgv_20",
            "log10_cav2_20", "innovation_pga_ratio_20_05", "log10_tauc_20",
            "horiz_energy_growth_05_20")


def manifest(path):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEV_SHA
    obj = json.loads(raw)
    splits = obj["splits"]
    assert {k: len(v) for k, v in splits.items()} == dict(dev_train=294, dev_cal=97, dev_eval=194)
    for key in ("seq_cluster_id", "event_id", "mseed_filename", "mseed_sha256"):
        assert len({r[key] for rows in splits.values() for r in rows}) == 585
    return splits, obj[GAMMA_KEY]


def unpack_samples(data, enc, n, endian):
    assert n > 0 and endian in ("<", ">")
    if enc == 3:
        # Uncompressed records have no integration constants.
        return np.frombuffer(data, endian + "i4", n).astype(np.int64)
    assert enc in (10, 11) and len(data) % 64 == 0
    x0, xn = struct.unpack_from(endian + "ii", data, 4)
    diffs = []
    for frame, words in enumerate(struct.iter_unpack(endian + "16I", data)):
        control = words[0]
        assert control >> (26 if frame == 0 else 30) == 0
        for j in range(3 if frame == 0 else 1, 16):
            code = (control >> (30 - 2*j)) & 3
            if not code:
                continue
            w = words[j]
            offset = frame*64 + j*4
            if code == 1:
                diffs.extend(struct.unpack_from("4b", data, offset))
            elif enc == 10:
                diffs.extend(struct.unpack_from(endian + ("2h" if code == 2 else "i"), data, offset))
            else:
                dnib = w >> 30
                count = ((0, 1, 2, 3) if code == 2 else (5, 6, 7, 0))[dnib]
                assert count
                bits = 30 // count
                sign = 1 << (bits - 1)
                for shift in range((count-1)*bits, -1, -bits):
                    diffs.append((((w >> shift) & (2*sign-1)) ^ sign) - sign)
    assert len(diffs) == n, (len(diffs), n)
    # First difference bridges records. Integrate from X0, check both directions.
    diffs[0] = x0
    samples = np.cumsum(diffs, dtype=np.int64)
    assert samples[-1] == xn and xn - sum(diffs[1:]) == x0
    return samples


def records(raw, fs, stats):
    i = 0
    while i < len(raw):
        header = raw[i:i+48]
        assert header[18:20] == b"IV" and header[15:17] == b"HN"
        year, day, hour, minute, second, frac, n, factor, mult = struct.unpack_from(
            ">HHBBBxHHhh", header, 20)
        assert factor*mult == fs and factor > 0 and mult > 0
        corr, start, block = struct.unpack_from(">iHH", header, 40)
        enc = None
        micro = 0
        for _ in range(header[39]):
            assert 48 <= block <= start-8
            kind, nxt = struct.unpack_from(">HH", raw, i+block)
            if kind == 1000:
                enc, order, exponent = struct.unpack_from("BBB", raw, i+block+4)
                assert order in (0, 1)
            elif kind == 1001:
                micro = struct.unpack_from("b", raw, i+block+5)[0]
            block = nxt
        assert block == 0 and enc is not None
        size = 1 << exponent
        assert start < size <= len(raw)-i
        seconds = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
        seconds += (day-1)*86400 + hour*3600 + minute*60 + second
        t = seconds*1000000 + 100*frac + micro
        if not header[36] & 2:
            t += 100*corr
        samples = unpack_samples(raw[i+start:i+size], enc, n, ">" if order else "<")
        stats[enc] += 1
        yield chr(header[17]), t, samples
        i += size


def waveform(row, directory, stats):
    name = row["mseed_filename"]
    assert Path(name).name == name and name.endswith(".mseed")
    raw = (Path(directory)/name).read_bytes()
    assert len(raw) == row["mseed_bytes"] and hashlib.sha256(raw).hexdigest() == row["mseed_sha256"]
    fs = int(row["sample_rate_hz"])
    channels = defaultdict(list)
    for axis, t, samples in records(raw, fs, stats):
        channels[axis].append((t, samples))
    assert set(channels) == set("ENZ")
    origin = max(min(t for t, _ in seq) for seq in channels.values())
    axes = []
    overlaps = 0
    for axis in "ENZ":
        # Use the first record covering each nominal sample. Never interpolate.
        pieces = []
        end = 0
        for t, samples in sorted(channels[axis], key=lambda x: x[0]):
            start = round((t/1e6-origin/1e6)*fs)
            assert start <= end, (name, axis, "gap")
            if end > 0 and start < end:
                overlaps += 1
            suffix = samples[end-start:]
            pieces.append(suffix)
            end += len(suffix)
        axes.append(np.concatenate(pieces))
    if overlaps:
        stats.setdefault("overlap_ids", []).append(row["seq_cluster_id"])
        stats["overlapping_records"] += overlaps
        stats["files_with_overlap"] += 1
    length = min(map(len, axes))
    counts = np.column_stack([x[:length] for x in axes])
    scales = np.array([row[f"scale_{axis}_counts_per_ms2"] for axis in "enz"])
    assert np.all(scales > 0)
    return (counts-counts[:4*fs].mean(axis=0))/scales, fs


def check_trigger(x, fs, row, stats):
    i = row["trig_idx"]
    assert 4*fs <= i and i+22*fs < len(x)
    n, m = fs//4, 7*fs//2
    c = np.r_[0., np.cumsum(np.sum(x[:i+1]**2, axis=1))]
    sta = (c[n+m:] - c[m:-n])/n
    lta = (c[m:-n] - c[:-n-m])/m
    ratios = sta/np.maximum(lta, 1.e-30)
    assert ratios[-1] >= 4.5
    assert abs(ratios[-1]-row["sta_lta_at_trig"]) < 0.00051, (i, ratios[-1], row["sta_lta_at_trig"])
    stats["earlier_crossings_after_dc"] += int(np.any(ratios[4*fs+1-n-m:-1] >= 4.5))
    stats["above_threshold_previous_sample"] += int(ratios[-2] >= 4.5)
    stats["verified"] += 1
    return i


def features(segment, fs, late=False):
    """Segment starts at t0. Inclusive endpoints and rectangular sample sums."""
    h, q = fs//2, fs//4
    end = (2*fs if late else h)+1
    a = segment[:end]
    assert a.shape == (end, 3)
    speed2 = np.sum((a.cumsum(axis=0)/fs)**2, axis=1)
    energy = a*a
    norm = np.sqrt(energy.sum(axis=1))
    horizontal = energy[:, :2].sum(axis=1)
    log = np.log10

    def summary(k):
        cav = energy[:k].sum()/fs + 1e-10
        tauc = 2*np.pi*np.sqrt((speed2[:k].sum()/fs+1e-12)/cav)
        return log(norm[:k].max()+1e-6), log(np.sqrt(speed2[:k].max())+1e-7), log(cav), log(tauc)

    p, v, c, t = summary(h+1)
    he = horizontal[:h+1].sum()/fs+1e-10
    growth = log((norm[q:h+1].max()+1e-6)/(norm[:q+1].max()+1e-6))
    early = [p, v, c, growth, t, log((energy[:h+1, 2].sum()/fs+1e-10)/he)]
    if not late:
        return np.array(early)
    pl, vl, cl, tl = summary(end)
    return np.array(early+[pl, vl, cl, pl-p, tl, log((horizontal[h:].sum()/fs+1e-10)/he)])


def extract(rows, directory, gamma, stats):
    X, Y, segments = [], [], []
    for row in rows:
        x, fs = waveform(row, directory, stats)
        i = check_trigger(x, fs, row, stats)
        segment = x[i:i+22*fs+1].copy()
        early = features(segment[:fs//2+1], fs)
        late = features(segment[:2*fs+1], fs, True)
        assert early.tobytes() == late[:6].tobytes()
        future = np.linalg.norm(segment[5*fs//2+1:], axis=1).max()
        stats["future_peak_differs_from_cache"] += int(abs(future-row["pga_future_25_220_ms2"]) > 1e-12)
        stats["label_differs_from_cache"] += int((future > gamma) != (row["pga_future_25_220_ms2"] > gamma))
        X.append(late)
        Y.append(int(future > gamma))
        segments.append((segment, fs))
    return np.array(X), np.array(Y), segments
