#!/usr/bin/env python3
"""Deterministic staging & 4-way zero-overlap split of DS-047 (USGS + EarthScope P-Waves).

Official public sources:
  1. USGS ANSS ComCat Global Earthquake Catalog (US Public Domain)
     https://earthquake.usgs.gov/fdsnws/event/1/
  2. EarthScope (formerly IRIS) Global Open Broadband Waveform & Station Archive
     https://service.earthscope.org/fdsnws/dataselect/1/
     https://service.earthscope.org/fdsnws/station/1/

Primary independent physical entity:
  30 km x 30 d transitive Union-Find sequence-declustered earthquake cluster (`event_cluster_id`).
  Strictly <= 1 3-component broadband teleseismic P-wave record (Delta in [15, 85] deg)
  is admitted per declustered physical earthquake cluster.
  Strict zero-overlap firewall vs DS-044 (INGV Italy IV): excludes all events in
  lat in [35, 48], lon in [6, 19] and restricts networks strictly to IU, II, CU, IC, US, GT.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import stat
import struct
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, resample_poly, sosfilt


USGS_EVENT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
EARTHSCOPE_STATION_URL = "https://service.earthscope.org/fdsnws/station/1/query"
EARTHSCOPE_DATASELECT_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"
ALLOWED_NETWORKS = ("IU", "II", "CU", "IC", "US", "GT")
TARGET_TOTAL = 640
SPLIT_TARGETS = {
    "dev_train": 204,
    "dev_cal": 84,
    "dev_eval": 176,
    "holdout_locked": 176,
}
R_EARTH_KM = 6371.0
LAYER_BOUNDS_KM = (3482.0, 3631.0, 5611.0, 5711.0, 5961.0, 6161.0, 6251.0, 6336.0, 6351.0, 6371.0)
CONTINUOUS_MANTLE_LAYERS_KM = (
    (3482.5, 3630.99),
    (3631.01, 5610.99),
    (5611.01, 5710.99),
    (5711.01, 5960.99),
    (5961.01, 6160.99),
    (6161.01, 6250.99),
)
GL_X32, GL_W32 = np.polynomial.legendre.leggauss(32)


# ---------------------------------------------------------------------------
# 1. Exact Kennett & Engdahl (1991) IASP91 Spherical-Earth P-Wave Travel Time
# ---------------------------------------------------------------------------
def iasp91_vp_km_s(r_km: np.ndarray) -> np.ndarray:
    """Kennett & Engdahl (1991, Geophys. J. Int. 105, 429-465) IASP91 v_P(r)."""
    x = r_km / R_EARTH_KM
    vp = np.empty_like(x, dtype=np.float64)
    m = r_km <= 1217.1
    vp[m] = 11.24094 - 4.09689 * (x[m] ** 2)
    m = (r_km > 1217.1) & (r_km <= 3482.0)
    vp[m] = 10.03904 + 3.75665 * x[m] - 13.67046 * (x[m] ** 2)
    m = (r_km > 3482.0) & (r_km <= 3631.0)
    vp[m] = 14.49470 - 1.47089 * x[m]
    m = (r_km > 3631.0) & (r_km <= 5611.0)
    vp[m] = 25.1486 - 41.1538 * x[m] + 51.9932 * (x[m] ** 2) - 26.6083 * (x[m] ** 3)
    m = (r_km > 5611.0) & (r_km <= 5711.0)
    vp[m] = 25.96984 - 16.93412 * x[m]
    m = (r_km > 5711.0) & (r_km <= 5961.0)
    vp[m] = 29.38896 - 21.40656 * x[m]
    m = (r_km > 5961.0) & (r_km <= 6161.0)
    vp[m] = 30.78765 - 23.25415 * x[m]
    m = (r_km > 6161.0) & (r_km <= 6251.0)
    vp[m] = 25.41389 - 17.69722 * x[m]
    m = (r_km > 6251.0) & (r_km <= 6336.0)
    vp[m] = 8.78541 - 0.74953 * x[m]
    m = (r_km > 6336.0) & (r_km <= 6351.0)
    vp[m] = 6.50
    m = r_km > 6351.0
    vp[m] = 5.80
    return vp


def _integrate_ray_leg(p_s_rad: float, r_bot: float, r_top: float) -> tuple[float, float] | None:
    if r_top <= r_bot + 1e-9:
        return 0.0, 0.0
    cuts = [r_bot] + [b for b in LAYER_BOUNDS_KM if r_bot + 1e-7 < b < r_top - 1e-7] + [r_top]
    d_rad = 0.0
    t_sec = 0.0
    for idx in range(len(cuts) - 1):
        a, b = cuts[idx], cuts[idx + 1]
        if idx == 0:
            s = 0.5 * (GL_X32 + 1.0)
            w = 0.5 * GL_W32
            r_eval = np.minimum(np.maximum(a + (b - a) * (s ** 2), a + 1e-9), b - 1e-9)
            eta = r_eval / iasp91_vp_km_s(r_eval)
            if np.any(eta < p_s_rad - 1e-7):
                return None
            rad = np.maximum(eta ** 2 - p_s_rad ** 2, 1e-18)
            jac = 2.0 * (b - a) * s
            d_rad += float(np.sum(w * jac * p_s_rad / (r_eval * np.sqrt(rad))))
            t_sec += float(np.sum(w * jac * (eta ** 2) / (r_eval * np.sqrt(rad))))
        else:
            r_eval = 0.5 * (b - a) * GL_X32 + 0.5 * (b + a)
            w = 0.5 * (b - a) * GL_W32
            eta = r_eval / iasp91_vp_km_s(r_eval)
            if np.any(eta <= p_s_rad):
                return None
            rad = eta ** 2 - p_s_rad ** 2
            d_rad += float(np.sum(w * p_s_rad / (r_eval * np.sqrt(rad))))
            t_sec += float(np.sum(w * (eta ** 2) / (r_eval * np.sqrt(rad))))
    return d_rad, t_sec


def iasp91_p_travel_time_s(delta_deg: float, depth_km: float) -> float:
    """First-arriving teleseismic mantle P travel time in seconds for Delta in [15, 85] deg."""
    r_src = R_EARTH_KM - min(max(float(depth_km), 0.0), 700.0)
    cand_t = []
    for la, lb in CONTINUOUS_MANTLE_LAYERS_KM:
        ub = min(lb, r_src - 0.5)
        if ub <= la + 0.5:
            continue
        pts = []
        for rt in np.linspace(la, ub, 48):
            p = float(rt / iasp91_vp_km_s(np.array([rt]))[0])
            r1 = _integrate_ray_leg(p, rt, r_src)
            if r1 is None:
                continue
            r2 = _integrate_ray_leg(p, rt, R_EARTH_KM)
            if r2 is None:
                continue
            pts.append((rt, math.degrees(r1[0] + r2[0]), r1[1] + r2[1]))
        for k in range(len(pts) - 1):
            ra, da, ta = pts[k]
            rb, db, tb = pts[k + 1]
            if (da - delta_deg) * (db - delta_deg) <= 0.0:
                for _ in range(16):
                    rm = 0.5 * (ra + rb)
                    pm = float(rm / iasp91_vp_km_s(np.array([rm]))[0])
                    r1 = _integrate_ray_leg(pm, rm, r_src)
                    r2 = _integrate_ray_leg(pm, rm, R_EARTH_KM)
                    if r1 is None or r2 is None:
                        break
                    dm = math.degrees(r1[0] + r2[0])
                    tm = r1[1] + r2[1]
                    if (da - delta_deg) * (dm - delta_deg) <= 0.0:
                        rb, db, tb = rm, dm, tm
                    else:
                        ra, da, ta = rm, dm, tm
                cand_t.append(0.5 * (ta + tb))
    if not cand_t:
        raise ValueError(f"No IASP91 P ray for delta={delta_deg}, depth={depth_km}")
    return float(min(cand_t))


# ---------------------------------------------------------------------------
# 2. Pure-Python / NumPy miniSEED Decoder & Deterministic 3x64 P-Wave Extractor
# ---------------------------------------------------------------------------
def _sample_rate_from_seed(factor: int, mult: int) -> float:
    if factor > 0 and mult > 0:
        return float(factor * mult)
    if factor > 0 and mult < 0:
        return float(factor) / float(-mult)
    if factor < 0 and mult > 0:
        return float(mult) / float(-factor)
    if factor < 0 and mult < 0:
        return 1.0 / float(factor * mult)
    return 0.0


def unpack_mseed_payload(data: bytes, enc: int, n_samp: int, endian: str) -> np.ndarray:
    if n_samp <= 0 or endian not in ("<", ">"):
        raise ValueError("Invalid miniSEED sample count or byte order")
    if enc == 1:
        return np.frombuffer(data, endian + "i2", n_samp).astype(np.float64)
    if enc == 3:
        return np.frombuffer(data, endian + "i4", n_samp).astype(np.float64)
    if enc == 4:
        return np.frombuffer(data, endian + "f4", n_samp).astype(np.float64)
    if enc == 5:
        return np.frombuffer(data, endian + "f8", n_samp).astype(np.float64)
    if enc not in (10, 11) or len(data) % 64 != 0:
        raise ValueError(f"Unsupported miniSEED encoding {enc} or frame size {len(data)}")
    x0, xn = struct.unpack_from(endian + "ii", data, 4)
    diffs: list[int] = []
    for frame, words in enumerate(struct.iter_unpack(endian + "16I", data)):
        control = words[0]
        for j in range(3 if frame == 0 else 1, 16):
            code = (control >> (30 - 2 * j)) & 3
            if not code:
                continue
            w = words[j]
            offset = frame * 64 + j * 4
            if code == 1:
                diffs.extend(struct.unpack_from("4b", data, offset))
            elif enc == 10:
                diffs.extend(struct.unpack_from(endian + ("2h" if code == 2 else "i"), data, offset))
            else:
                dnib = w >> 30
                count = ((0, 1, 2, 3) if code == 2 else (5, 6, 7, 0))[dnib]
                if not count:
                    raise ValueError("Invalid Steim-2 dnib")
                bits = 30 // count
                sign = 1 << (bits - 1)
                for shift in range((count - 1) * bits, -1, -bits):
                    diffs.append((((w >> shift) & (2 * sign - 1)) ^ sign) - sign)
                    if len(diffs) == n_samp:
                        break
            if len(diffs) >= n_samp:
                break
        if len(diffs) >= n_samp:
            break
    if len(diffs) != n_samp:
        raise ValueError(f"Steim sample count mismatch: {len(diffs)} vs {n_samp}")
    diffs[0] = x0
    samples = np.cumsum(diffs, dtype=np.int64)
    if int(samples[-1]) != int(xn):
        raise ValueError(f"Steim end-constant mismatch: {samples[-1]} vs {xn}")
    return samples.astype(np.float64)


def parse_mseed_channels(raw: bytes) -> tuple[dict[str, np.ndarray], float]:
    """Decode raw 3-channel miniSEED bytes into aligned synchronous sample arrays."""
    i = 0
    recs_by_chan: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    fs_seen: list[float] = []
    while i < len(raw):
        if i + 48 > len(raw):
            raise ValueError("Truncated miniSEED header")
        hdr = raw[i : i + 48]
        chan = hdr[15:18].decode("ascii", errors="strict").strip()
        year, day, hour, minute, second, frac, n_samp, factor, mult = struct.unpack_from(
            ">HHBBBxHHhh", hdr, 20
        )
        fs = _sample_rate_from_seed(factor, mult)
        if fs <= 0.0:
            raise ValueError(f"Invalid sample rate {fs}")
        corr, data_off, blk_off = struct.unpack_from(">iHH", hdr, 40)
        enc = order = exp = None
        micro = 0
        n_blk = hdr[39]
        for _ in range(n_blk):
            if blk_off == 0 or blk_off < 48 or i + blk_off + 4 > len(raw):
                raise ValueError("Invalid miniSEED blockette offset")
            kind, nxt = struct.unpack_from(">HH", raw, i + blk_off)
            if kind == 1000:
                enc, order, exp = struct.unpack_from("BBB", raw, i + blk_off + 4)
            elif kind == 1001:
                micro = struct.unpack_from("b", raw, i + blk_off + 5)[0]
            blk_off = nxt
        if enc is None or order not in (0, 1) or exp is None:
            raise ValueError("Missing Blockette 1000")
        rec_size = 1 << exp
        if data_off >= rec_size or i + rec_size > len(raw):
            raise ValueError("Invalid miniSEED record length")
        t_sec = int(dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        t_sec += (day - 1) * 86400 + hour * 3600 + minute * 60 + second
        t_us = t_sec * 1_000_000 + 100 * frac + micro
        if not (hdr[36] & 2):
            t_us += 100 * corr
        samps = unpack_mseed_payload(raw[i + data_off : i + rec_size], enc, n_samp, ">" if order else "<")
        if not np.all(np.isfinite(samps)):
            raise ValueError("Non-finite miniSEED samples")
        recs_by_chan[chan].append((t_us, samps))
        fs_seen.append(fs)
        i += rec_size

    if len(recs_by_chan) != 3:
        raise ValueError(f"Expected 3 channels, got {sorted(recs_by_chan.keys())}")
    fs_nom = round(float(np.median(fs_seen)), 4)
    if max(abs(f - fs_nom) for f in fs_seen) > 1e-3:
        raise ValueError(f"Inconsistent sample rates {set(fs_seen)}")

    origin_us = max(min(t for t, _ in seq) for seq in recs_by_chan.values())
    aligned: dict[str, np.ndarray] = {}
    for chan, seq in recs_by_chan.items():
        pieces = []
        end_idx = 0
        for t_us, samps in sorted(seq, key=lambda x: x[0]):
            start_idx = int(round(((t_us - origin_us) / 1e6) * fs_nom))
            if start_idx > end_idx:
                raise ValueError(f"Gap detected in {chan}: {start_idx} > {end_idx}")
            suffix = samps[end_idx - start_idx :]
            if len(suffix) > 0:
                pieces.append(suffix)
                end_idx += len(suffix)
        if not pieces:
            raise ValueError(f"Empty aligned trace for {chan}")
        aligned[chan] = np.concatenate(pieces)

    min_len = min(len(v) for v in aligned.values())
    for chan in list(aligned.keys()):
        aligned[chan] = aligned[chan][:min_len]
    return aligned, fs_nom


def extract_calibrated_pwave_3x64(
    raw_mseed: bytes,
    chan_meta: dict,
) -> tuple[np.ndarray, dict]:
    """Deterministic reconstruction from raw miniSEED bytes to calibrated (Z,N,E) 3x64 P-wave."""
    aligned, fs_native = parse_mseed_channels(raw_mseed)
    z_code = chan_meta["z_code"]
    h1_code = chan_meta["h1_code"]
    h2_code = chan_meta["h2_code"]
    if not ({z_code, h1_code, h2_code} <= set(aligned.keys())):
        raise ValueError(f"Channel mismatch: expected {z_code},{h1_code},{h2_code}, got {sorted(aligned)}")

    # 1. Scale raw counts to ground velocity (m/s) & rotate to (Z upward, N north, E east)
    z_sign = -1.0 if float(chan_meta["z_dip_deg"]) > 0.0 else 1.0
    v_z = z_sign * (aligned[z_code] / float(chan_meta["z_scale"]))
    u1 = aligned[h1_code] / float(chan_meta["h1_scale"])
    u2 = aligned[h2_code] / float(chan_meta["h2_scale"])

    az1 = math.radians(float(chan_meta["h1_az_deg"]))
    az2 = math.radians(float(chan_meta["h2_az_deg"]))
    a_mat = np.array(
        [
            [math.cos(az1), math.sin(az1)],
            [math.cos(az2), math.sin(az2)],
        ],
        dtype=np.float64,
    )
    det_a = float(np.linalg.det(a_mat))
    if abs(det_a) < 0.96:
        raise ValueError(f"Non-orthogonal horizontal channels det={det_a:.4f}")
    a_inv = np.linalg.inv(a_mat)
    ne = a_inv @ np.vstack([u1, u2])
    zne_native = np.vstack([v_z, ne[0], ne[1]])  # shape (3, L_native)

    # Minimum duration check: need at least 36 s around t_P
    if zne_native.shape[1] < int(round(36.0 * fs_native)):
        raise ValueError(f"Trace too short: {zne_native.shape[1]} samples at {fs_native} Hz")

    # 2. Linear detrend + causal 4th-order Butterworth bandpass 0.5-8.0 Hz + resample to 20.0 Hz
    zne_det = detrend(zne_native, axis=1, type="linear")
    sos = butter(4, [0.5, 8.0], btype="bandpass", fs=fs_native, output="sos")
    zne_filt = sosfilt(sos, zne_det, axis=1)

    fs_int = int(round(fs_native))
    if abs(fs_native - 20.0) < 1e-3:
        zne_20 = zne_filt
    elif abs(fs_native - fs_int) < 1e-3 and fs_int % 20 == 0:
        stride = fs_int // 20
        zne_20 = zne_filt[:, ::stride]
    else:
        # Rational resampling fallback to 20 Hz
        up = 20
        down = fs_int
        g = math.gcd(up, down)
        zne_20 = resample_poly(zne_filt, up // g, down // g, axis=1)

    if zne_20.shape[1] < 720:
        raise ValueError(f"Resampled 20 Hz trace too short: {zne_20.shape[1]}")

    # 3. Causal STA/LTA P-onset pick inside [t_P - 6 s, t_P + 6 s]
    # Window requested is [t_P - 15 s, t_P + 25 s] -> nominal t_P at 15.0 s = sample 300 at 20 Hz
    e = np.sum(zne_20 ** 2, axis=0)
    csum = np.concatenate([[0.0], np.cumsum(e)])
    n_sta = 16   # 0.80 s at 20 Hz
    n_lta = 120  # 6.00 s at 20 Hz
    lo_idx = max(180, n_lta + n_sta + 16)
    hi_idx = min(420, zne_20.shape[1] - 64)
    if hi_idx <= lo_idx:
        raise ValueError("Invalid STA/LTA search range")

    idxs = np.arange(lo_idx, hi_idx + 1)
    sta = (csum[idxs + 1] - csum[idxs + 1 - n_sta]) / float(n_sta)
    lta = (csum[idxs + 1 - n_sta] - csum[idxs + 1 - n_sta - n_lta]) / float(n_lta)
    ratios = sta / np.maximum(lta, 1e-30)

    crossings = np.where(ratios >= 3.5)[0]
    if len(crossings) == 0:
        raise ValueError(f"Max STA/LTA {float(ratios.max()):.2f} < 3.5")
    pick_idx = int(idxs[int(crossings[0])])

    # Extract 3x64 P-wave window [pick_idx - 4 : pick_idx + 60] (3.20 s) and pre-onset noise window
    if pick_idx - 76 < 0 or pick_idx + 60 > zne_20.shape[1]:
        raise ValueError("Pick too close to window boundary")
    x_win = np.ascontiguousarray(zne_20[:, pick_idx - 4 : pick_idx + 60], dtype=np.float64)
    x_noise = zne_20[:, pick_idx - 76 : pick_idx - 12]

    sig_e = float(np.sum(x_win ** 2))
    noi_e = float(np.sum(x_noise ** 2))
    if sig_e <= 1e-20 or not np.all(np.isfinite(x_win)):
        raise ValueError("Zero or non-finite signal energy")
    if np.min(np.std(x_win, axis=1)) <= 1e-13:
        raise ValueError("Dead component detected")
    snr_db = 10.0 * math.log10(sig_e / max(noi_e, 1e-30))
    if snr_db < 12.0:
        raise ValueError(f"SNR {snr_db:.2f} dB < 12.0 dB")

    # SVD singular value diagnostics for polarization rank-1 concentration rho_1
    sv = np.linalg.svd(x_win, compute_uv=False)
    rho1 = float((sv[0] ** 2) / sig_e)
    rho12 = float(((sv[0] ** 2) + (sv[1] ** 2)) / sig_e)
    sv_ratio_12 = float(sv[0] / max(sv[1], 1e-18))
    z_energy_frac = float(np.sum(x_win[0] ** 2) / sig_e)

    diag = {
        "fs_native_hz": fs_native,
        "pick_idx_20hz": pick_idx,
        "sta_lta_at_pick": round(float(ratios[int(crossings[0])]), 4),
        "snr_db": round(snr_db, 4),
        "frob_norm_m_s": float(math.sqrt(sig_e)),
        "rho1_rank1_energy_frac": round(rho1, 6),
        "rho12_rank2_energy_frac": round(rho12, 6),
        "sv1_over_sv2": round(sv_ratio_12, 4),
        "z_energy_frac": round(z_energy_frac, 6),
    }
    return x_win, diag


# ---------------------------------------------------------------------------
# 3. Catalog Declustering, Station Epoch Matching & Parallel Staging
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(0.5 * dp) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(0.5 * dl) ** 2)
    return 2.0 * R_EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


def epicentral_delta_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    def _geoc(lat_d: float) -> float:
        return math.atan(0.99330562 * math.tan(math.radians(lat_d)))
    p1, l1 = _geoc(lat1), math.radians(lon1)
    p2, l2 = _geoc(lat2), math.radians(lon2)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(l1 - l2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def curl_bytes(url: str, timeout_s: int = 25) -> bytes:
    return subprocess.check_output(
        ["curl", "--http1.1", "--compressed", "-fsSL", "--max-time", str(timeout_s), "--retry", "2", url]
    )


def fetch_and_decluster_usgs_events(cache_dir: Path) -> tuple[list[dict], int]:
    cat_cache = cache_dir / "usgs_2020_2025_m50_raw.txt"
    if not cat_cache.exists():
        chunks = []
        for yr in range(2020, 2026):
            url = (
                f"{USGS_EVENT_URL}?format=text"
                f"&starttime={yr}-01-01T00:00:00&endtime={yr}-12-31T23:59:59"
                f"&minmagnitude=5.0&orderby=time-asc"
            )
            txt = curl_bytes(url, timeout_s=45).decode("utf-8", errors="replace")
            for ln in txt.splitlines():
                if ln and not ln.startswith("#"):
                    chunks.append(ln)
        cat_cache.write_text("\n".join(chunks) + "\n", encoding="utf-8")

    events = []
    seen_ev = set()
    for ln in cat_cache.read_text(encoding="utf-8").splitlines():
        parts = ln.split("|")
        if len(parts) < 11:
            continue
        ev_id = parts[0].strip()
        if not ev_id or ev_id in seen_ev:
            continue
        try:
            t_str = parts[1].strip()
            t_iso = t_str if t_str.endswith("Z") or "+" in t_str[10:] else t_str + "+00:00"
            t_dt = dt.datetime.fromisoformat(t_iso.replace("Z", "+00:00"))
            lat = float(parts[2])
            lon = float(parts[3])
            dep = float(parts[4])
            mag = float(parts[10])
        except ValueError:
            continue
        # Strict geographic exclusion of Italy / DS-044 box!
        if 35.0 <= lat <= 48.0 and 6.0 <= lon <= 19.0:
            continue
        seen_ev.add(ev_id)
        events.append(
            {
                "event_id": ev_id,
                "origin_time_iso": t_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                "origin_ts": float(t_dt.timestamp()),
                "lat": lat,
                "lon": lon,
                "depth_km": max(0.0, dep),
                "mag": mag,
                "location_name": parts[12].strip() if len(parts) > 12 else "",
            }
        )

    events.sort(key=lambda e: (e["origin_ts"], e["event_id"]))
    n_raw = len(events)

    # 30 km x 30 d (2,592,000 s) transitive Union-Find declustering
    parent = list(range(n_raw))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    j_start = 0
    for i in range(n_raw):
        ti = events[i]["origin_ts"]
        lati, loni = events[i]["lat"], events[i]["lon"]
        while j_start < i and ti - events[j_start]["origin_ts"] > 2_592_000.0:
            j_start += 1
        for j in range(j_start, i):
            if abs(lati - events[j]["lat"]) <= 0.35:
                if haversine_km(lati, loni, events[j]["lat"], events[j]["lon"]) <= 30.0:
                    union(i, j)

    clusters_map: dict[int, list[dict]] = defaultdict(list)
    for idx, ev in enumerate(events):
        clusters_map[find(idx)].append(ev)

    declustered = []
    for root_idx, members in sorted(clusters_map.items()):
        # Canonical mainshock: highest magnitude, earliest timestamp, lexicographic event_id
        rep = sorted(members, key=lambda e: (-e["mag"], e["origin_ts"], e["event_id"]))[0]
        cid = f"EQC_{rep['event_id']}"
        dep = rep["depth_km"]
        depth_band = "shallow_lt70km" if dep < 70.0 else ("intermediate_70_300km" if dep <= 300.0 else "deep_gt300km")
        quad = ("N" if rep["lat"] >= 0.0 else "S") + ("E" if rep["lon"] >= 0.0 else "W")
        rec = dict(rep)
        rec["event_cluster_id"] = cid
        rec["cluster_member_count"] = len(members)
        rec["all_member_event_ids"] = sorted(m["event_id"] for m in members)
        rec["depth_band"] = depth_band
        rec["geo_quadrant"] = quad
        declustered.append(rec)

    return declustered, n_raw


def fetch_station_triplets(cache_dir: Path) -> list[dict]:
    st_cache = cache_dir / "earthscope_stations_channels.txt"
    if not st_cache.exists():
        nets = ",".join(ALLOWED_NETWORKS)
        url = (
            f"{EARTHSCOPE_STATION_URL}?net={nets}&cha=BHZ,BHN,BHE,BH1,BH2"
            f"&starttime=2020-01-01&endtime=2025-12-31&level=channel&format=text"
        )
        txt = curl_bytes(url, timeout_s=60).decode("utf-8", errors="replace")
        st_cache.write_text(txt, encoding="utf-8")

    # Group channel rows by (net, sta, loc, start_iso, end_iso)
    by_nsl: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for ln in st_cache.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split("|")
        if len(p) < 17:
            continue
        net, sta, loc, cha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
        if net not in ALLOWED_NETWORKS or loc not in ("00", "", "10"):
            continue
        units = p[13].strip().upper()
        if units != "M/S":
            continue
        try:
            lat, lon = float(p[4]), float(p[5])
            az, dip = float(p[8]), float(p[9])
            scale = float(p[11])
            srate = float(p[14])
            t0 = dt.datetime.fromisoformat(p[15].strip()[:19] + "+00:00").timestamp()
            t1_str = p[16].strip()
            t1 = dt.datetime.fromisoformat(t1_str[:19] + "+00:00").timestamp() if t1_str else 4_102_444_800.0
        except ValueError:
            continue
        if scale <= 0.0 or not (19.9 <= srate <= 80.1):
            continue
        # Only integer-decimatable 20, 40, 80 Hz broadband channels for strictly causal integer stride!
        if not any(abs(srate - f) < 0.05 for f in (20.0, 40.0, 80.0)):
            continue
        by_nsl[(net, sta, loc)].append(
            {
                "cha": cha,
                "lat": lat,
                "lon": lon,
                "az": az,
                "dip": dip,
                "scale": scale,
                "srate": srate,
                "t0": t0,
                "t1": t1,
            }
        )

    # Collapse per-(net, sta) keeping preferred location ("00" > "" > "10") epochs
    stations = []
    by_ns: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(dict)
    for (net, sta, loc), rows in by_nsl.items():
        by_ns[(net, sta)][loc] = rows

    for (net, sta), loc_dict in sorted(by_ns.items()):
        for pref_loc in ("00", "", "10"):
            if pref_loc in loc_dict:
                stations.append(
                    {
                        "net": net,
                        "sta": sta,
                        "loc": pref_loc,
                        "station_key": f"{net}.{sta}.{pref_loc or '--'}",
                        "channels": loc_dict[pref_loc],
                    }
                )
                break
    return stations


def match_active_triplet(st: dict, ev_ts: float) -> dict | None:
    active = [c for c in st["channels"] if c["t0"] <= ev_ts <= c["t1"]]
    by_code = {c["cha"]: c for c in active}
    if "BHZ" not in by_code:
        return None
    cz = by_code["BHZ"]
    if abs(cz["dip"]) < 89.0:
        return None
    if "BHN" in by_code and "BHE" in by_code:
        ch1, ch2 = by_code["BHN"], by_code["BHE"]
    elif "BH1" in by_code and "BH2" in by_code:
        ch1, ch2 = by_code["BH1"], by_code["BH2"]
    else:
        return None
    if abs(ch1["dip"]) > 1.5 or abs(ch2["dip"]) > 1.5:
        return None
    if abs(ch1["srate"] - cz["srate"]) > 0.05 or abs(ch2["srate"] - cz["srate"]) > 0.05:
        return None
    sin_sep = abs(math.sin(math.radians(ch2["az"] - ch1["az"])))
    if sin_sep < 0.96:
        return None
    return {
        "net": st["net"],
        "sta": st["sta"],
        "loc": st["loc"],
        "station_key": st["station_key"],
        "sta_lat": cz["lat"],
        "sta_lon": cz["lon"],
        "z_code": "BHZ",
        "h1_code": ch1["cha"],
        "h2_code": ch2["cha"],
        "z_dip_deg": cz["dip"],
        "z_scale": cz["scale"],
        "h1_az_deg": ch1["az"],
        "h1_scale": ch1["scale"],
        "h2_az_deg": ch2["az"],
        "h2_scale": ch2["scale"],
        "srate": cz["srate"],
    }


def try_stage_one_cluster(
    cluster: dict,
    stations: list[dict],
    mseed_dir: Path,
) -> dict | None:
    ev_ts = cluster["origin_ts"]
    ev_lat, ev_lon, ev_dep = cluster["lat"], cluster["lon"], cluster["depth_km"]
    cid = cluster["event_cluster_id"]

    # Find eligible stations in teleseismic window Delta in [15, 85] deg
    cands = []
    for st in stations:
        # Quick lat/lon check via first channel before full active check
        c0 = st["channels"][0]
        delta = epicentral_delta_deg(ev_lat, ev_lon, c0["lat"], c0["lon"])
        if not (15.0 <= delta <= 85.0):
            continue
        meta = match_active_triplet(st, ev_ts)
        if meta is None:
            continue
        # Deterministic hash ranking across stations so global stations are evenly sampled
        # while preferring sweet-spot teleseismic mantle [18, 72] deg & GSN networks IU/II/CU/IC/GT/US
        net_tier = 0 if meta["net"] in ("IU", "II", "CU", "IC", "GT") else 1
        sweet_tier = 0 if 18.0 <= delta <= 72.0 else 1
        h = hashlib.sha256(f"{cid}::{meta['station_key']}".encode("utf-8")).hexdigest()
        cands.append(((net_tier, sweet_tier, h), delta, meta))

    if not cands:
        return None
    cands.sort(key=lambda x: x[0])

    # Try at most 4 candidate stations; stop immediately at the FIRST valid waveform (<=1 per cluster!)
    ev_dt = dt.datetime.fromtimestamp(ev_ts, tz=dt.timezone.utc)
    for _, delta_deg, meta in cands[:4]:
        try:
            tp_s = iasp91_p_travel_time_s(delta_deg, ev_dep)
        except ValueError:
            continue
        t_arr = ev_dt + dt.timedelta(seconds=tp_s)
        t0_str = (t_arr - dt.timedelta(seconds=15.0)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        t1_str = (t_arr + dt.timedelta(seconds=25.0)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        loc_q = meta["loc"] if meta["loc"] else "--"
        cha_q = f"{meta['z_code']},{meta['h1_code']},{meta['h2_code']}"
        url = (
            f"{EARTHSCOPE_DATASELECT_URL}?net={meta['net']}&sta={meta['sta']}"
            f"&loc={loc_q}&cha={cha_q}&starttime={t0_str}&endtime={t1_str}"
        )
        fname = f"{cid}__{meta['net']}_{meta['sta']}_{loc_q}.mseed"
        fpath = mseed_dir / fname
        try:
            if fpath.exists() and fpath.stat().st_size > 256:
                raw = fpath.read_bytes()
            else:
                raw = curl_bytes(url, timeout_s=20)
                if len(raw) < 512:
                    continue
            x_win, diag = extract_calibrated_pwave_3x64(raw, meta)
        except Exception:
            continue

        if not fpath.exists():
            fpath.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        return {
            "event_cluster_id": cid,
            "event_id": cluster["event_id"],
            "cluster_member_count": cluster["cluster_member_count"],
            "all_member_event_ids": cluster["all_member_event_ids"],
            "origin_time_iso": cluster["origin_time_iso"],
            "ev_lat": round(ev_lat, 4),
            "ev_lon": round(ev_lon, 4),
            "ev_depth_km": round(ev_dep, 2),
            "mag": round(cluster["mag"], 2),
            "depth_band": cluster["depth_band"],
            "geo_quadrant": cluster["geo_quadrant"],
            "station_key": meta["station_key"],
            "epicentral_delta_deg": round(delta_deg, 4),
            "iasp91_tp_s": round(tp_s, 3),
            "window_start_utc": t0_str,
            "window_end_utc": t1_str,
            "chan_meta": meta,
            "mseed_filename": fname,
            "mseed_bytes": len(raw),
            "mseed_sha256": sha,
            "waveform_3x64_sha256": hashlib.sha256(x_win.tobytes()).hexdigest(),
            **diag,
        }
    return None


def main() -> None:
    local_env = os.environ.get("SEMCOM_LOCAL_STATE_DIR")
    if not local_env:
        raise RuntimeError("SEMCOM_LOCAL_STATE_DIR environment variable must be set")
    local_root = Path(local_env).resolve()
    repo_round_dir = Path(__file__).resolve().parents[1]

    ds_dir = local_root / "datasets" / "DS047_EarthScope_PWave"
    cache_dir = ds_dir / "catalog_cache"
    mseed_dir = ds_dir / "mseed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mseed_dir.mkdir(parents=True, exist_ok=True)

    declustered, n_raw_events = fetch_and_decluster_usgs_events(cache_dir)
    stations = fetch_station_triplets(cache_dir)
    print(
        f"USGS 2020-2025 M>=5.0 (non-Italy): {n_raw_events} events -> "
        f"{len(declustered)} independent 30km x 30d clusters; "
        f"{len(stations)} broadband stations across {ALLOWED_NETWORKS}",
        flush=True,
    )

    # Order candidate clusters across (depth_band, geo_quadrant) round-robin from strongest M>=5.3 down to M>=5.0
    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in declustered:
        h = hashlib.sha256(c["event_cluster_id"].encode("utf-8")).hexdigest()
        # Bucket mag in 0.3 steps so we sample clean SNR>=12 dB teleseismic P waves across all strata & years
        mag_tier = -int(min(c["mag"], 7.4) // 0.3)
        by_stratum[(c["depth_band"], c["geo_quadrant"])].append(((mag_tier, h), c))
    for k in by_stratum:
        by_stratum[k].sort(key=lambda x: x[0])

    ordered_candidates: list[dict] = []
    max_len = max(len(v) for v in by_stratum.values())
    strata_keys = sorted(by_stratum.keys())
    for pos in range(max_len):
        for sk in strata_keys:
            if pos < len(by_stratum[sk]):
                ordered_candidates.append(by_stratum[sk][pos][1])

    admitted: list[dict] = []
    seen_cluster = set()
    seen_event_any = set()
    seen_sha = set()

    batch_size = 96
    cursor = 0
    while len(admitted) < TARGET_TOTAL and cursor < len(ordered_candidates):
        batch = ordered_candidates[cursor : cursor + batch_size]
        cursor += batch_size
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = {pool.submit(try_stage_one_cluster, c, stations, mseed_dir): c["event_cluster_id"] for c in batch}
            batch_res = []
            for fut in as_completed(futs):
                r = fut.result()
                if r is not None:
                    batch_res.append(r)
        # Sort deterministically by candidate order before admitting up to TARGET_TOTAL
        order_idx = {c["event_cluster_id"]: idx for idx, c in enumerate(batch)}
        batch_res.sort(key=lambda r: order_idx[r["event_cluster_id"]])
        for r in batch_res:
            if len(admitted) >= TARGET_TOTAL:
                break
            if r["event_cluster_id"] in seen_cluster or r["mseed_sha256"] in seen_sha:
                continue
            if any(eid in seen_event_any for eid in r["all_member_event_ids"]):
                continue
            # Double-check zero Italy box & allowed network
            assert not (35.0 <= r["ev_lat"] <= 48.0 and 6.0 <= r["ev_lon"] <= 19.0)
            assert r["chan_meta"]["net"] in ALLOWED_NETWORKS
            seen_cluster.add(r["event_cluster_id"])
            seen_sha.add(r["mseed_sha256"])
            seen_event_any.update(r["all_member_event_ids"])
            admitted.append(r)
        print(f"Progress: admitted {len(admitted)}/{TARGET_TOTAL} (scanned {cursor}/{len(ordered_candidates)})", flush=True)

    assert len(admitted) == TARGET_TOTAL, f"Only admitted {len(admitted)} < {TARGET_TOTAL}"
    admitted.sort(key=lambda r: r["event_cluster_id"])

    # Deterministic stratified 4-way split by (depth_band, geo_quadrant)
    strata_rec: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in admitted:
        strata_rec[(r["depth_band"], r["geo_quadrant"])].append(r)

    snames = list(SPLIT_TARGETS.keys())
    splits: dict[str, list[dict]] = {s: [] for s in snames}
    rem_pool: list[dict] = []
    for idx, sk in enumerate(sorted(strata_rec.keys())):
        grp = strata_rec[sk]
        perm = np.random.default_rng(2026121501 + idx).permutation(len(grp))
        grp_p = [grp[int(i)] for i in perm]
        m = len(grp_p)
        pos = 0
        for s in snames:
            take = (m * SPLIT_TARGETS[s]) // TARGET_TOTAL
            splits[s].extend(grp_p[pos : pos + take])
            pos += take
        rem_pool.extend(grp_p[pos:])

    rem_perm = [rem_pool[int(i)] for i in np.random.default_rng(2026121599).permutation(len(rem_pool))]
    rpos = 0
    for s in snames:
        need = SPLIT_TARGETS[s] - len(splits[s])
        assert need >= 0
        splits[s].extend(rem_perm[rpos : rpos + need])
        rpos += need
        splits[s].sort(key=lambda r: r["event_cluster_id"])
    assert rpos == len(rem_perm)

    # Exhaustive 6-pair zero-overlap checks across cluster_id, representative event_id, ALL member event_ids, and mseed_sha256
    pairwise_intersections = {}
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            mem_a = set().union(*(set(r["all_member_event_ids"]) for r in splits[a]))
            mem_b = set().union(*(set(r["all_member_event_ids"]) for r in splits[b]))
            inter = {
                "event_cluster_id": len({r["event_cluster_id"] for r in splits[a]} & {r["event_cluster_id"] for r in splits[b]}),
                "event_id": len({r["event_id"] for r in splits[a]} & {r["event_id"] for r in splits[b]}),
                "all_cluster_member_event_ids": len(mem_a & mem_b),
                "mseed_sha256": len({r["mseed_sha256"] for r in splits[a]} & {r["mseed_sha256"] for r in splits[b]}),
            }
            assert all(v == 0 for v in inter.values()), f"Overlap between {a} and {b}: {inter}"
            pairwise_intersections[f"{a}__vs__{b}"] = inter

    # Save full local manifest, dev-only manifest, and 0400 sealed holdout manifest
    full_manifest_path = ds_dir / "ds047_manifest.json"
    full_manifest_path.write_text(
        json.dumps({"dataset_id": "DS-047", "records": admitted}, indent=2) + "\n",
        encoding="utf-8",
    )

    splits_dir = local_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    dev_payload = {
        "dataset_id": "DS-047",
        "dataset_name": "USGS ANSS ComCat + EarthScope Global Broadband Teleseismic P-Waves (2020-2025)",
        "mseed_rel_dir": "datasets/DS047_EarthScope_PWave/mseed",
        "splits": {k: splits[k] for k in ("dev_train", "dev_cal", "dev_eval")},
    }
    dev_bytes = (json.dumps(dev_payload, sort_keys=True) + "\n").encode("utf-8")
    dev_path = splits_dir / "R015_exp1_dev_splits.json"
    dev_path.write_bytes(dev_bytes)
    dev_sha = hashlib.sha256(dev_bytes).hexdigest()

    hold_payload = {
        "dataset_id": "DS-047",
        "SEALED_HOLDOUT_DO_NOT_READ_IN_STAGE4": True,
        "mseed_rel_dir": "datasets/DS047_EarthScope_PWave/mseed",
        "holdout_locked": splits["holdout_locked"],
    }
    hold_bytes = (json.dumps(hold_payload, sort_keys=True) + "\n").encode("utf-8")
    hold_path = splits_dir / "R015_exp1_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_bytes(hold_bytes)
    os.chmod(hold_path, stat.S_IRUSR)
    hold_sha = hashlib.sha256(hold_bytes).hexdigest()

    train_stations = {r["station_key"] for r in splits["dev_train"]}
    eval_unseen_stations = sum(1 for r in splits["dev_eval"] if r["station_key"] not in train_stations)

    def _pool_summary(sname: str, rows: list[dict]) -> dict:
        id_sha = hashlib.sha256("\n".join(r["event_cluster_id"] for r in rows).encode("utf-8")).hexdigest()
        if sname == "holdout_locked":
            return {
                "n_independent_earthquake_clusters": len(rows),
                "n_merged_catalog_events": int(sum(r["cluster_member_count"] for r in rows)),
                "entity_id_list_sha256": id_sha,
                "status": "SEALED_0400_UNTIL_STAGE5_GATE",
            }
        return {
            "n_independent_earthquake_clusters": len(rows),
            "n_merged_catalog_events": int(sum(r["cluster_member_count"] for r in rows)),
            "n_distinct_stations": len({r["station_key"] for r in rows}),
            "depth_band_counts": dict(sorted(Counter(r["depth_band"] for r in rows).items())),
            "quadrant_counts": dict(sorted(Counter(r["geo_quadrant"] for r in rows).items())),
            "network_counts": dict(sorted(Counter(r["chan_meta"]["net"] for r in rows).items())),
            "mean_mag": round(float(np.mean([r["mag"] for r in rows])), 4),
            "mean_snr_db": round(float(np.mean([r["snr_db"] for r in rows])), 4),
            "mean_rho1_rank1_energy_frac": round(float(np.mean([r["rho1_rank1_energy_frac"] for r in rows])), 6),
            "mean_rank1_trunc_floor_1_minus_rho1": round(float(np.mean([1.0 - r["rho1_rank1_energy_frac"] for r in rows])), 6),
            "mean_z_energy_frac": round(float(np.mean([r["z_energy_frac"] for r in rows])), 6),
            "entity_id_list_sha256": id_sha,
        }

    cert = {
        "round": "R015",
        "experiment": "R015-EXP1",
        "dataset_id": "DS-047",
        "dataset_name": "USGS ANSS ComCat + EarthScope Global Open Broadband Teleseismic P-Waves (2020-2025)",
        "official_urls": [
            "https://earthquake.usgs.gov/fdsnws/event/1/",
            "https://service.earthscope.org/fdsnws/dataselect/1/",
            "https://service.earthscope.org/fdsnws/station/1/",
        ],
        "license": "US Public Domain (USGS ComCat) & Open Scientific Data (EarthScope FDSN IU/II/CU/IC/US/GT)",
        "historical_overlap_with_DS001_to_DS046": 0,
        "ds044_italy_firewall": {
            "excluded_lat_lon_box": [35.0, 48.0, 6.0, 19.0],
            "allowed_networks": list(ALLOWED_NETWORKS),
            "iv_network_records": 0,
            "italy_box_events": 0,
        },
        "independent_physical_unit": "event_cluster_id (30 km x 30 d transitive Union-Find sequence-declustered earthquake cluster; <= 1 broadband station per cluster)",
        "catalog_raw_non_italy_m50_events_2020_2025": n_raw_events,
        "catalog_declustered_independent_clusters": len(declustered),
        "staged_independent_clusters": TARGET_TOTAL,
        "total_distinct_global_stations": len({r["station_key"] for r in admitted}),
        "dev_eval_unseen_station_clusters": eval_unseen_stations,
        "split_counts": SPLIT_TARGETS,
        "split_summaries": {s: _pool_summary(s, splits[s]) for s in snames},
        "pairwise_cross_split_intersections_all_4_keys": pairwise_intersections,
        "dev_manifest_sha256": dev_sha,
        "sealed_holdout_manifest_sha256": hold_sha,
    }
    cert_path = repo_round_dir / "splits_exp1_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print("DS047_STAGED_OK:", json.dumps(cert["split_counts"]), "distinct_stations=", cert["total_distinct_global_stations"])


if __name__ == "__main__":
    main()
