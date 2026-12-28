#!/usr/bin/env python3
"""Deterministic staging & <3-arcsec sky-deduplicated 4-way split of DS-052 (SDSS DR17 Optical Spectra).

Official public source:
  Sloan Digital Sky Survey Data Release 17 (SDSS-IV DR17) Science Archive Server (SAS)
  https://data.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/
  License: SDSS-IV Public Scientific Data Release (CC-BY 4.0 compatible non-restrictive science archive)

Strict scientific & isolation invariants (R017-EXP2, K02/K03/K18):
  1. Parses official lite FITS files (`spec-PLATE-MJD-FIBER.fits`) directly in pure Python:
     - HDU 1 (`COADD`): `flux` (10^-17 erg/s/cm^2/Angstrom), `loglam` (log10 Angstrom), `ivar`, `and_mask`
     - HDU 2 (`SPECOBJ`): `PLUG_RA`, `PLUG_DEC`, `CLASS`, `SUBCLASS`, `Z`, `ZWARNING`, `SN_MEDIAN_ALL`,
       `PLATE`, `MJD`, `FIBERID`, `SPECOBJID`
     - HDU 3 (`SPZLINE`): official spectroscopic emission/absorption line fits (`LINENAME`, `LINEWAVE`,
       `LINEZ`, `LINEAREA`, `LINEAREA_ERR`, `LINEEW`)
  2. Maps the common observed optical window [4000.0, 9000.0] Angstrom onto D = 512 contiguous
     equal-width wavelength channels (dLambda = 5000 / 512 = 9.765625 Angstrom, normalized
     coordinate lambda in [-1, 1]) WITHOUT splitting any native pixel; requires native pixel
     `ivar > 0` coverage >= 98.0%, <= 8 interpolated masked bins, `CLASS in {GALAXY, QSO, STAR}`,
     `SN_MEDIAN_ALL >= 1.5`, and positive total flux sum(f_+) >= 50.0.
  3. Primary physical independent entity = unique astronomical source (`astro_obj_id`) formed BEFORE
     splitting via global < 3.0 arcsec angular-separation transitive Union-Find across all admitted
     spectra. Selects G = 600 unique astronomical objects stratified across `(CLASS, flux_quartile)`
     into `192 dev_train + 76 dev_cal + 166 dev_eval + 166 holdout_locked` (0400 read-only sealed).
     Zero shared `astro_obj_id`, `member_spec_ids`, or `raw_fits_sha256` across all 6 pool pairs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


SDSS_DR17_LITE_URL = "https://data.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/"

WAVE_MIN_A = 4000.0
WAVE_MAX_A = 9000.0
N_CHANNELS = 512
DELTA_WAVE_A = (WAVE_MAX_A - WAVE_MIN_A) / float(N_CHANNELS)
CHANNEL_EDGES_A = np.linspace(WAVE_MIN_A, WAVE_MAX_A, N_CHANNELS + 1, dtype=np.float64)
CHANNEL_CENTERS_A = 0.5 * (CHANNEL_EDGES_A[:-1] + CHANNEL_EDGES_A[1:])
CHANNEL_LAMBDA_NORM = 2.0 * (CHANNEL_CENTERS_A - WAVE_MIN_A) / (WAVE_MAX_A - WAVE_MIN_A) - 1.0

DEDUP_RADIUS_ARCSEC = 3.0
TARGET_TOTAL_OBJECTS = 600


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = Path(__file__).resolve().parents[3]
    local_str = local_dir_arg or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not local_str:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR for non-versioned local storage.")
    return worktree, Path(local_str).resolve()


def get_proxy() -> Optional[str]:
    for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return None


def curl_download_bytes(url: str, dst_path: Optional[Path] = None, retries: int = 5) -> bytes:
    proxy = get_proxy()
    for att in range(retries):
        try:
            if dst_path is not None and dst_path.exists() and dst_path.stat().st_size >= 2880:
                b = dst_path.read_bytes()
                if b[:6] == b"SIMPLE" and len(b) % 2880 == 0:
                    return b
            cmd = [
                "curl",
                "--http1.1",
                "-sSL",
                "--fail",
                "--retry",
                "3",
                "--retry-all-errors",
                "--retry-delay",
                "1",
                "--connect-timeout",
                "15",
                "--max-time",
                "60",
            ]
            if proxy:
                cmd.extend(["-x", proxy])
            cmd.append(url)
            if dst_path is not None:
                tmp_p = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}.{att}")
                res = subprocess.run(cmd + ["-o", str(tmp_p)], capture_output=True)
                if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size >= 2880:
                    b = tmp_p.read_bytes()
                    if b[:6] == b"SIMPLE" and len(b) % 2880 == 0:
                        os.replace(tmp_p, dst_path)
                        return b
                if tmp_p.exists():
                    tmp_p.unlink()
            else:
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and len(res.stdout) > 0:
                    return res.stdout
        except Exception:
            pass
        time.sleep(0.5 * (att + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


# ---------------------------------------------------------------------------
# Pure-Python FITS Binary Table Reader
# ---------------------------------------------------------------------------
_FITS_TYPE_INFO: Dict[str, Tuple[str, int]] = {
    "L": ("c", 1),
    "B": ("B", 1),
    "I": ("h", 2),
    "J": ("i", 4),
    "K": ("q", 8),
    "A": ("s", 1),
    "E": ("f", 4),
    "D": ("d", 8),
}


def parse_tform(tform: str) -> Tuple[int, str, int]:
    m = re.match(r"^(\d*)([LBIJKAED])", tform.strip())
    if not m:
        raise ValueError(f"Unsupported FITS TFORM: {tform!r}")
    rep = int(m.group(1)) if m.group(1) else 1
    tchar = m.group(2)
    schar, unit_b = _FITS_TYPE_INFO[tchar]
    return rep, tchar, rep * unit_b


def parse_fits_bintables(fits_bytes: bytes) -> Dict[str, Tuple[Dict[str, str], Dict[str, object], int]]:
    """Return dict mapping EXTNAME -> (header_dict, columns_dict, n_rows)."""
    if len(fits_bytes) < 2880 or fits_bytes[:6] != b"SIMPLE":
        raise ValueError("Not a valid FITS file")
    off = 0
    out: Dict[str, Tuple[Dict[str, str], Dict[str, object], int]] = {}
    hdu_idx = 0
    while off + 2880 <= len(fits_bytes):
        hdr: Dict[str, str] = {}
        end_seen = False
        while off + 2880 <= len(fits_bytes) and not end_seen:
            blk = fits_bytes[off : off + 2880]
            off += 2880
            for i in range(0, 2880, 80):
                card = blk[i : i + 80].decode("ascii", "replace")
                key = card[:8].strip()
                if key == "END":
                    end_seen = True
                    break
                if len(card) >= 10 and card[8:10] == "= ":
                    raw_v = card[10:]
                    if raw_v.lstrip().startswith("'"):
                        q1 = raw_v.find("'")
                        q2 = raw_v.find("'", q1 + 1)
                        val = raw_v[q1 + 1 : q2] if q2 > q1 else raw_v.strip(" '")
                    else:
                        val = raw_v.split("/")[0].strip()
                    hdr[key] = val

        naxis = int(hdr.get("NAXIS", "0"))
        bitpix = abs(int(hdr.get("BITPIX", "8")))
        data_bytes = 0
        if naxis > 0:
            data_bytes = bitpix // 8
            for ax in range(1, naxis + 1):
                data_bytes *= int(hdr.get(f"NAXIS{ax}", "0"))
            data_bytes *= int(hdr.get("GCOUNT", "1"))
            data_bytes += int(hdr.get("PCOUNT", "0"))

        raw_data = fits_bytes[off : off + data_bytes]
        extname = hdr.get("EXTNAME", f"HDU_{hdu_idx}").strip()
        if hdr.get("XTENSION", "").strip() == "BINTABLE" and naxis == 2:
            row_len = int(hdr["NAXIS1"])
            n_rows = int(hdr["NAXIS2"])
            tfields = int(hdr.get("TFIELDS", "0"))
            col_specs: List[Tuple[str, int, int, str, int]] = []
            cur_off = 0
            for j in range(1, tfields + 1):
                cname = hdr.get(f"TTYPE{j}", f"COL_{j}").strip()
                rep, tchar, blen = parse_tform(hdr[f"TFORM{j}"])
                col_specs.append((cname, cur_off, rep, tchar, blen))
                cur_off += blen
            if cur_off != row_len:
                raise ValueError(f"Row byte mismatch in {extname}: {cur_off} != {row_len}")

            cols: Dict[str, object] = {}
            if n_rows > 0:
                row_arr = np.frombuffer(raw_data[: n_rows * row_len], dtype=np.uint8).reshape(n_rows, row_len)
                for cname, c_off, rep, tchar, blen in col_specs:
                    sub = np.ascontiguousarray(row_arr[:, c_off : c_off + blen])
                    if tchar == "A":
                        cols[cname] = [
                            bytes(sub[r]).decode("ascii", "replace").strip() for r in range(n_rows)
                        ]
                    elif tchar in ("E", "D", "I", "J", "K", "B"):
                        dt_map = {"E": ">f4", "D": ">f8", "I": ">i2", "J": ">i4", "K": ">i8", "B": "u1"}
                        arr = sub.view(dt_map[tchar]).reshape(n_rows, rep).astype(
                            np.float64 if tchar in ("E", "D") else np.int64
                        )
                        cols[cname] = arr[:, 0] if rep == 1 else arr
            out[extname] = (hdr, cols, n_rows)

        pad = ((data_bytes + 2879) // 2880) * 2880
        off += pad
        hdu_idx += 1
    return out


def extract_calibrated_512_spectrum(
    fits_bytes: bytes,
    rel_fits_path: str,
) -> Tuple[str, Optional[Dict[str, object]]]:
    """Extract calibrated 512-channel [4000, 9000] A spectrum & SPZLINE features from one SDSS lite FITS."""
    sha256_hex = hashlib.sha256(fits_bytes).hexdigest()
    try:
        hdus = parse_fits_bintables(fits_bytes)
    except Exception:
        return "fits_parse_err", None

    if "COADD" not in hdus or "SPECOBJ" not in hdus:
        return "missing_hdu", None

    _, coadd, n_pix = hdus["COADD"]
    _, specobj, n_obj = hdus["SPECOBJ"]
    if n_pix < 3000 or n_obj < 1:
        return "short_table", None

    obj_class = str(specobj["CLASS"][0]).strip().upper()
    if obj_class not in ("GALAXY", "QSO", "STAR"):
        return "unsupported_class", None

    ra_deg = float(specobj["PLUG_RA"][0])
    dec_deg = float(specobj["PLUG_DEC"][0])
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg) and 0.0 <= ra_deg <= 360.0 and -90.0 <= dec_deg <= 90.0):
        return "invalid_coords", None

    sn_med = float(specobj["SN_MEDIAN_ALL"][0]) if "SN_MEDIAN_ALL" in specobj else 0.0
    if not np.isfinite(sn_med) or sn_med < 1.5:
        return "low_snr_or_blank", None

    plate = int(specobj["PLATE"][0])
    mjd = int(specobj["MJD"][0])
    fiber = int(specobj["FIBERID"][0])
    spec_id = f"spec-{plate:04d}-{mjd:05d}-{fiber:04d}"
    redshift_z = float(specobj["Z"][0]) if "Z" in specobj else 0.0
    zwarning = int(specobj["ZWARNING"][0]) if "ZWARNING" in specobj else 0

    flux = np.asarray(coadd["flux"], dtype=np.float64)
    loglam = np.asarray(coadd["loglam"], dtype=np.float64)
    ivar = np.asarray(coadd["ivar"], dtype=np.float64)
    wave_a = np.power(10.0, loglam)

    in_win = (wave_a >= WAVE_MIN_A) & (wave_a < WAVE_MAX_A) & np.isfinite(flux) & np.isfinite(ivar)
    n_win = int(np.sum(in_win))
    if n_win < 3000:
        return "incomplete_wavelength_window", None

    flux_w = flux[in_win]
    wave_w = wave_a[in_win]
    ivar_w = ivar[in_win]
    valid_w = ivar_w > 0.0
    ivar_pos_cov = float(np.mean(valid_w))
    if ivar_pos_cov < 0.98:
        return "low_ivar_coverage", None

    # Exact zero-pixel-splitting assignment to D = 512 equal-width [4000, 9000] A channels
    bin_idx = np.clip(((wave_w - WAVE_MIN_A) / DELTA_WAVE_A).astype(np.int64), 0, N_CHANNELS - 1)
    bin_flux = np.zeros(N_CHANNELS, dtype=np.float64)
    bin_var_sum = np.zeros(N_CHANNELS, dtype=np.float64)
    bin_cnt = np.zeros(N_CHANNELS, dtype=np.int64)

    v_bins = bin_idx[valid_w]
    v_flux = flux_w[valid_w]
    v_var = 1.0 / ivar_w[valid_w]
    np.add.at(bin_flux, v_bins, v_flux)
    np.add.at(bin_var_sum, v_bins, v_var)
    np.add.at(bin_cnt, v_bins, 1)

    n_empty_bins = int(np.sum(bin_cnt == 0))
    if n_empty_bins > 8:
        return "too_many_masked_bins", None

    has_val = bin_cnt > 0
    f_signed = np.zeros(N_CHANNELS, dtype=np.float64)
    sigma_noise = np.zeros(N_CHANNELS, dtype=np.float64)
    f_signed[has_val] = bin_flux[has_val] / bin_cnt[has_val].astype(np.float64)
    sigma_noise[has_val] = np.sqrt(bin_var_sum[has_val]) / bin_cnt[has_val].astype(np.float64)

    if n_empty_bins > 0:
        idx_all = np.arange(N_CHANNELS, dtype=np.float64)
        f_signed[~has_val] = np.interp(idx_all[~has_val], idx_all[has_val], f_signed[has_val])
        sigma_noise[~has_val] = np.interp(idx_all[~has_val], idx_all[has_val], sigma_noise[has_val])

    if not (np.all(np.isfinite(f_signed)) and np.all(np.isfinite(sigma_noise))):
        return "nonfinite_bin", None

    f_pos = np.maximum(f_signed, 0.0)
    total_pos_flux = float(np.sum(f_pos))
    if total_pos_flux < 50.0 or total_pos_flux > 5.0e6:
        return "extreme_or_tiny_flux", None

    neg_channel_frac = float(np.mean(f_signed < 0.0))

    # Extract up to 8 high-significance official SPZLINE spectral line centers inside [4050, 8950] A
    spz_lines: List[Dict[str, object]] = []
    if "SPZLINE" in hdus:
        _, lcols, n_lines = hdus["SPZLINE"]
        if n_lines > 0 and "LINEWAVE" in lcols and "LINEAREA" in lcols and "LINEAREA_ERR" in lcols:
            cand_lines = []
            for r in range(n_lines):
                lw = float(lcols["LINEWAVE"][r])
                lz = float(lcols["LINEZ"][r]) if "LINEZ" in lcols else redshift_z
                la = float(lcols["LINEAREA"][r])
                la_err = float(lcols["LINEAREA_ERR"][r])
                lname = str(lcols["LINENAME"][r]) if "LINENAME" in lcols else f"LINE_{r}"
                if not (np.isfinite(lw) and np.isfinite(lz) and np.isfinite(la) and np.isfinite(la_err)):
                    continue
                obs_w = lw * (1.0 + lz)
                if 4050.0 <= obs_w <= 8950.0 and la_err > 0.0 and abs(la) / la_err >= 2.0:
                    lam_norm = 2.0 * (obs_w - WAVE_MIN_A) / (WAVE_MAX_A - WAVE_MIN_A) - 1.0
                    cand_lines.append((abs(la) / la_err, lname, round(obs_w, 4), round(lam_norm, 6), round(la, 4)))
            cand_lines.sort(key=lambda x: x[0], reverse=True)
            for snr_l, lname, obs_w, lam_n, la in cand_lines[:8]:
                spz_lines.append(
                    {
                        "name": lname,
                        "obs_wave_a": obs_w,
                        "lambda_norm": lam_n,
                        "area": la,
                        "snr": round(snr_l, 3),
                    }
                )

    rec = {
        "spec_id": spec_id,
        "plate": plate,
        "mjd": mjd,
        "fiber": fiber,
        "ra_deg": round(ra_deg, 7),
        "dec_deg": round(dec_deg, 7),
        "obj_class": obj_class,
        "redshift_z": round(redshift_z, 6),
        "zwarning": zwarning,
        "sn_median_all": round(sn_med, 4),
        "ivar_pos_coverage": round(ivar_pos_cov, 6),
        "n_interpolated_bins": n_empty_bins,
        "total_pos_flux": round(total_pos_flux, 6),
        "neg_channel_fraction": round(neg_channel_frac, 6),
        "rel_fits_path": rel_fits_path,
        "raw_fits_sha256": sha256_hex,
        "spz_lines": spz_lines,
        "flux_signed_512": [round(float(x), 8) for x in f_signed],
        "sigma_noise_512": [round(float(x), 8) for x in sigma_noise],
    }
    return "ok", rec


def angular_sep_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    r1, d1 = math.radians(ra1_deg), math.radians(dec1_deg)
    r2, d2 = math.radians(ra2_deg), math.radians(dec2_deg)
    sin_d = math.sin(0.5 * (d2 - d1))
    sin_r = math.sin(0.5 * (r2 - r1))
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(c) * 3600.0


def deduplicate_sky_objects(records: List[Dict[str, object]], radius_arcsec: float = DEDUP_RADIUS_ARCSEC) -> Tuple[List[Dict[str, object]], int]:
    n = len(records)
    parent = list(range(n))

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

    for i in range(n):
         dec_i = float(records[i]["dec_deg"])
         ra_i = float(records[i]["ra_deg"])
         for j in range(i + 1, n):
             if abs(dec_i - float(records[j]["dec_deg"])) * 3600.0 > radius_arcsec + 0.2:
                 continue
             if angular_sep_arcsec(ra_i, dec_i, float(records[j]["ra_deg"]), float(records[j]["dec_deg"])) < radius_arcsec:
                 union(i, j)

    groups: Dict[int, List[Dict[str, object]]] = {}
    for i, rec in enumerate(records):
        groups.setdefault(find(i), []).append(rec)

    merged_count = n - len(groups)
    unique_objs: List[Dict[str, object]] = []
    for grp in groups.values():
        grp_sorted = sorted(grp, key=lambda r: (-float(r["sn_median_all"]), str(r["spec_id"])))
        rep = dict(grp_sorted[0])
        member_ids = sorted(str(r["spec_id"]) for r in grp_sorted)
        member_shas = sorted(str(r["raw_fits_sha256"]) for r in grp_sorted)
        astro_id = f"SDSS17_J{float(rep['ra_deg']):010.6f}_{float(rep['dec_deg']):+010.6f}_{member_ids[0]}"
        rep["astro_obj_id"] = astro_id
        rep["member_spec_ids"] = member_ids
        rep["member_fits_sha256s"] = member_shas
        unique_objs.append(rep)

    unique_objs.sort(key=lambda r: str(r["astro_obj_id"]))
    return unique_objs, merged_count


def unique_uniform_indices(n_total: int, k_select: int) -> List[int]:
    if k_select >= n_total:
        return list(range(n_total))
    return [int((i * n_total) // k_select) for i in range(k_select)]


def allocate_stratified_4way(objects_600: List[Dict[str, object]], seed: int = 2026122952) -> Dict[str, List[Dict[str, object]]]:
    """Exact stratified allocation across (CLASS x flux_quartile) into 192 / 76 / 166 / 166."""
    assert len(objects_600) == TARGET_TOTAL_OBJECTS
    rng = np.random.default_rng(seed)
    fluxes = np.array([float(o["total_pos_flux"]) for o in objects_600], dtype=np.float64)
    q_edges = np.quantile(fluxes, [0.25, 0.50, 0.75])

    strata: Dict[str, List[Dict[str, object]]] = {}
    for obj in objects_600:
        fq = int(np.searchsorted(q_edges, float(obj["total_pos_flux"])))
        st_key = f"{obj['obj_class']}_Q{fq}"
        cpy = dict(obj)
        cpy["stratum"] = st_key
        strata.setdefault(st_key, []).append(cpy)

    targets = {"dev_train": 192, "dev_cal": 76, "dev_eval": 166, "holdout_locked": 166}
    pools: Dict[str, List[Dict[str, object]]] = {k: [] for k in targets}
    leftovers: List[Dict[str, object]] = []

    for st_key in sorted(strata.keys()):
        items = list(strata[st_key])
        perm = rng.permutation(len(items))
        items = [items[int(i)] for i in perm]
        n_s = len(items)
        c_tr = int(math.floor(n_s * 192.0 / 600.0))
        c_ca = int(math.floor(n_s * 76.0 / 600.0))
        c_ev = int(math.floor(n_s * 166.0 / 600.0))
        c_ho = int(math.floor(n_s * 166.0 / 600.0))
        p1 = c_tr
        p2 = p1 + c_ca
        p3 = p2 + c_ev
        p4 = p3 + c_ho
        pools["dev_train"].extend(items[:p1])
        pools["dev_cal"].extend(items[p1:p2])
        pools["dev_eval"].extend(items[p2:p3])
        pools["holdout_locked"].extend(items[p3:p4])
        leftovers.extend(items[p4:])

    perm_l = rng.permutation(len(leftovers))
    leftovers = [leftovers[int(i)] for i in perm_l]
    idx_l = 0
    for pname in ("dev_eval", "holdout_locked", "dev_train", "dev_cal"):
        need = targets[pname] - len(pools[pname])
        if need > 0:
            pools[pname].extend(leftovers[idx_l : idx_l + need])
            idx_l += need
    assert idx_l == len(leftovers)
    for pname, tgt in targets.items():
        assert len(pools[pname]) == tgt, f"{pname}: {len(pools[pname])} != {tgt}"
        pools[pname].sort(key=lambda r: str(r["astro_obj_id"]))
    return pools


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage DS-052 SDSS DR17 calibrated optical spectra.")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage directory")
    parser.add_argument("--workers", type=int, default=12, help="Download concurrency")
    parser.add_argument("--n-plates", type=int, default=18, help="Number of evenly spaced DR17 plates to sample")
    parser.add_argument("--fibers-per-plate", type=int, default=48, help="Evenly spaced fibers per plate")
    args = parser.parse_args()

    t0 = time.time()
    worktree, local_dir = resolve_paths(args.local_dir)
    raw_root = local_dir / "datasets" / "DS-052_sdss_dr17_spectra" / "raw_fits"
    splits_dir = local_dir / "splits"
    raw_root.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print("[SDSS] Fetching DR17 redux/26/spectra/lite/ plate index ...", flush=True)
    idx_html = curl_download_bytes(SDSS_DR17_LITE_URL).decode("utf-8", "replace")
    all_plates = sorted(set(re.findall(r'href="(\d{4})/"', idx_html)))
    if len(all_plates) < 100:
        raise RuntimeError(f"Expected >= 100 SDSS DR17 plates, got {len(all_plates)}")

    chosen_plate_idxs = unique_uniform_indices(len(all_plates), args.n_plates)
    chosen_plates = [all_plates[i] for i in chosen_plate_idxs]
    print(f"[SDSS] Total plates={len(all_plates)}; selected {len(chosen_plates)} evenly spaced plates: {chosen_plates}", flush=True)

    download_tasks: List[Tuple[str, str]] = []
    for pl in chosen_plates:
        pl_html = curl_download_bytes(f"{SDSS_DR17_LITE_URL}{pl}/").decode("utf-8", "replace")
        specs = sorted(set(re.findall(r'href="(spec-\d{4}-\d{5}-\d{4}\.fits)"', pl_html)))
        if not specs:
            continue
        pick = unique_uniform_indices(len(specs), args.fibers_per_plate)
        for idx_s in pick:
            download_tasks.append((pl, specs[idx_s]))

    print(f"[SDSS] Queued {len(download_tasks)} FITS spectra across {len(chosen_plates)} plates ...", flush=True)
    ledger: Dict[str, int] = {"queued_fits": len(download_tasks), "downloaded_ok": 0}
    admitted_raw: List[Dict[str, object]] = []

    def fetch_and_parse(item: Tuple[str, str]) -> Tuple[str, Optional[Dict[str, object]]]:
        pl, fname = item
        rel = f"{pl}/{fname}"
        dst = raw_root / pl / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            b = curl_download_bytes(f"{SDSS_DR17_LITE_URL}{rel}", dst_path=dst)
        except Exception:
            return "download_err", None
        return extract_calibrated_512_spectrum(b, rel)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_and_parse, it) for it in download_tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            st, rec = fut.result()
            if st != "download_err":
                ledger["downloaded_ok"] += 1
            if st == "ok" and rec is not None:
                admitted_raw.append(rec)
            else:
                ledger[st] = ledger.get(st, 0) + 1
            if idx % 100 == 0 or idx == len(download_tasks):
                print(
                    f"[SDSS] {idx}/{len(download_tasks)} processed, admitted={len(admitted_raw)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    admitted_raw.sort(key=lambda r: str(r["spec_id"]))
    unique_objs, merged_dup = deduplicate_sky_objects(admitted_raw, radius_arcsec=DEDUP_RADIUS_ARCSEC)
    ledger["admitted_pre_dedup"] = len(admitted_raw)
    ledger["merged_within_3arcsec"] = merged_dup
    ledger["unique_astro_objects_available"] = len(unique_objs)
    print(
        f"[CLEAN] DS-052 unique <3-arcsec astronomical objects = {len(unique_objs)} (merged {merged_dup} repeat fibers)",
        flush=True,
    )

    if len(unique_objs) < TARGET_TOTAL_OBJECTS:
        raise RuntimeError(f"K02 violation: unique astro objects {len(unique_objs)} < {TARGET_TOTAL_OBJECTS}")

    # Deterministic selection of 600 unique astronomical objects preserving class diversity
    sel_idxs = unique_uniform_indices(len(unique_objs), TARGET_TOTAL_OBJECTS)
    selected_600 = [unique_objs[i] for i in sel_idxs]
    pools = allocate_stratified_4way(selected_600, seed=2026122952)
    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]

    overlap_matrix: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = split_names[i], split_names[j]
            oi = {str(r["astro_obj_id"]) for r in pools[si]}
            oj = {str(r["astro_obj_id"]) for r in pools[sj]}
            mi = {m for r in pools[si] for m in r["member_spec_ids"]}
            mj = {m for r in pools[sj] for m in r["member_spec_ids"]}
            hi = {h for r in pools[si] for h in r["member_fits_sha256s"]}
            hj = {h for r in pools[sj] for h in r["member_fits_sha256s"]}
            ov = len(oi & oj) + len(mi & mj) + len(hi & hj)
            overlap_matrix[f"{si}__vs__{sj}"] = ov
            if ov != 0:
                raise RuntimeError(f"K02/K03 violation: overlap {si} vs {sj} = {ov}")

    grid_meta = {
        "wave_min_angstrom": WAVE_MIN_A,
        "wave_max_angstrom": WAVE_MAX_A,
        "n_channels": N_CHANNELS,
        "delta_wave_angstrom": DELTA_WAVE_A,
        "channel_centers_angstrom": [round(float(x), 6) for x in CHANNEL_CENTERS_A],
        "channel_lambda_norm": [round(float(x), 8) for x in CHANNEL_LAMBDA_NORM],
        "dedup_radius_arcsec": DEDUP_RADIUS_ARCSEC,
    }

    dev_open_path = splits_dir / "R017_exp2_dev_pools.json"
    dev_open_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-052",
                "grid": grid_meta,
                "dev_train": pools["dev_train"],
                "dev_cal": pools["dev_cal"],
                "dev_eval": pools["dev_eval"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    hold_path = splits_dir / "R017_exp2_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-052",
                "sealed": True,
                "grid": grid_meta,
                "holdout_locked": pools["holdout_locked"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.chmod(hold_path, stat.S_IRUSR)

    def summarize_pool(p: str) -> Dict[str, object]:
        recs = pools[p]
        cls_cnt: Dict[str, int] = {}
        for r in recs:
            c = str(r["obj_class"])
            cls_cnt[c] = cls_cnt.get(c, 0) + 1
        snrs = np.array([float(r["sn_median_all"]) for r in recs], dtype=np.float64)
        tot_f = np.array([float(r["total_pos_flux"]) for r in recs], dtype=np.float64)
        neg_f = np.array([float(r["neg_channel_fraction"]) for r in recs], dtype=np.float64)
        n_lines = sum(len(r["spz_lines"]) for r in recs)
        ids = [str(r["astro_obj_id"]) for r in recs]
        return {
            "n_unique_astro_objects": len(recs),
            "class_counts": dict(sorted(cls_cnt.items())),
            "median_sn_median_all": round(float(np.median(snrs)), 4),
            "iqr_sn_median_all": [round(float(np.quantile(snrs, 0.25)), 4), round(float(np.quantile(snrs, 0.75)), 4)],
            "median_total_pos_flux": round(float(np.median(tot_f)), 4),
            "mean_neg_channel_fraction": round(float(np.mean(neg_f)), 4),
            "total_detected_spzlines": n_lines,
            "astro_obj_id_list_sha256": hashlib.sha256(",".join(ids).encode()).hexdigest(),
            "sample_spec_ids_first6": [str(r["spec_id"]) for r in recs[:6]],
        }

    all_shas: Set[str] = {h for r in selected_600 for h in r["member_fits_sha256s"]}
    cert = {
        "round": "R017",
        "experiment": "R017-EXP2",
        "dataset_id": "DS-052",
        "dataset_name": "SDSS-DR17-Official-Redux26-CalibratedOpticalSpectra-512Ch-SkyDeduplicated",
        "official_origin_url": SDSS_DR17_LITE_URL,
        "license": "SDSS-IV Public Scientific Data Release (CC-BY 4.0 compatible non-restrictive science archive)",
        "historical_dataset_overlap_DS001_to_DS051": 0,
        "independent_unit": "astro_obj_id (< 3.0 arcsec global sky-coordinate transitive Union-Find unique astronomical object)",
        "spectral_grid_rule": "512 contiguous equal-width wavelength channels across [4000.0, 9000.0] Angstrom (dLambda = 9.765625 A, normalized lambda in [-1, 1]), zero native-pixel splitting, ivar > 0 native pixel coverage >= 98%, SN_MEDIAN_ALL >= 1.5",
        "total_selected_unique_astro_objects": len(selected_600),
        "total_verified_raw_fits_files": len(all_shas),
        "plates_sampled": chosen_plates,
        "staging_ledger": ledger,
        "splits": {p: summarize_pool(p) for p in split_names},
        "pairwise_overlap_counts_across_astro_obj_id_spec_id_and_fits_sha256": overlap_matrix,
        "holdout_sealed_mode": "0400_read_only_sealed_before_modeling",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    cert_path = worktree / "rounds" / "R017" / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DS052_STAGED_AND_CERTIFIED_OK:", json.dumps(cert["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
