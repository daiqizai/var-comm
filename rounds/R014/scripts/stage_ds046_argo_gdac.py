#!/usr/bin/env python3
"""Deterministic staging & 4-way zero-overlap split of DS-046 (Ifremer Core Argo GDAC).

Official source:
  International Argo Program / Ifremer Global Data Assembly Centre (Argo GDAC)
  https://data-argo.ifremer.fr/  (DOI: 10.17882/42182)

Primary independent physical entity:
  Unique physical WMO float identifier (wmo_id / PLATFORM_NUMBER).
  Strictly <= 1 canonical delayed-mode (DATA_MODE == 'D') profile per wmo_id.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import stat
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import netcdf_file


GDAC_BASE = "https://data-argo.ifremer.fr/dac"
TARGET_TOTAL = 640
CYCLE_PRIORITY = (10, 20, 5, 15, 1)


def eos80_rho_1atm(s: np.ndarray | float, theta: np.ndarray | float) -> np.ndarray:
    """UNESCO 1983 (Millero & Poisson 1981) 1-atm seawater density rho(S, theta, 0) in kg/m^3."""
    s_arr = np.asarray(s, dtype=np.float64)
    t_arr = np.asarray(theta, dtype=np.float64)
    rw = (
        999.842594
        + 6.793952e-2 * t_arr
        - 9.095290e-3 * (t_arr ** 2)
        + 1.001685e-4 * (t_arr ** 3)
        - 1.120083e-6 * (t_arr ** 4)
        + 6.536332e-9 * (t_arr ** 5)
    )
    a_t = (
        8.24493e-1
        - 4.0899e-3 * t_arr
        + 7.6438e-5 * (t_arr ** 2)
        - 8.2467e-7 * (t_arr ** 3)
        + 5.3875e-9 * (t_arr ** 4)
    )
    b_t = -5.72466e-3 + 1.0227e-4 * t_arr - 1.6546e-6 * (t_arr ** 2)
    return rw + a_t * s_arr + b_t * (np.maximum(s_arr, 0.0) ** 1.5) + 4.8314e-4 * (s_arr ** 2)


def eos80_adiabatic_lapse_rate(s: np.ndarray, t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bryden (1973) / UNESCO (1983) adiabatic lapse rate ATG(S, T, P) in degC/dbar."""
    ds = s - 35.0
    a0 = 3.5803e-5 + 8.5258e-6 * t - 6.8360e-8 * (t ** 2) + 6.6228e-10 * (t ** 3)
    b0 = ds * (1.8932e-6 - 4.2393e-8 * t)
    c0 = p * (
        1.8741e-8
        - 6.7795e-10 * t
        + 8.7330e-12 * (t ** 2)
        - 5.4481e-14 * (t ** 3)
        + ds * (-1.1351e-10 + 2.7759e-12 * t)
    )
    d0 = (p ** 2) * (-4.6206e-13 + 1.8676e-14 * t - 2.1687e-16 * (t ** 2))
    return a0 + b0 + c0 + d0


def eos80_potential_temp(s: np.ndarray | float, t: np.ndarray | float, p: np.ndarray | float, pr: float = 0.0) -> np.ndarray:
    """Fofonoff (1977) / UNESCO (1983) 4th-order Runge-Kutta potential temperature theta(S, T, P, Pr)."""
    s_arr = np.asarray(s, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    h = pr - p_arr
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t_arr, p_arr)
    t1 = t_arr + 0.5 * xk
    q1 = xk
    p_mid = p_arr + 0.5 * h
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t1, p_mid)
    t2 = t1 + 0.29289322 * (xk - q1)
    q2 = 0.58578644 * xk + 0.121320344 * q1
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t2, p_mid)
    t3 = t2 + 1.707106781 * (xk - q2)
    q3 = 3.414213562 * xk - 4.121320344 * q2
    p_end = p_arr + h
    xk = h * eos80_adiabatic_lapse_rate(s_arr, t3, p_end)
    return t3 + (xk - 2.0 * q3) / 6.0


def verify_unesco_check_values() -> dict:
    rho_chk = float(eos80_rho_1atm(35.0, 25.0))
    theta_chk = float(eos80_potential_temp(40.0, 40.0, 10000.0, 0.0))
    rho_err = abs(rho_chk - 1023.34306)
    theta_err = abs(theta_chk - 36.89073)
    assert rho_err < 1e-5, f"UNESCO rho check failed: {rho_chk} (err={rho_err})"
    assert theta_err < 5e-5, f"UNESCO theta check failed: {theta_chk} (err={theta_err})"
    return {
        "rho_35_25_0_computed": rho_chk,
        "rho_35_25_0_unesco1983": 1023.34306,
        "rho_abs_err": rho_err,
        "theta_40_40_10000_0_computed": theta_chk,
        "theta_40_40_10000_0_unesco1983": 36.89073,
        "theta_abs_err": theta_err,
    }


def classify_basin(lat: float, lon: float) -> str:
    if lat < -40.0:
        return "Southern_Ocean"
    # Normalize lon to [-180, 180]
    lon_n = ((lon + 180.0) % 360.0) - 180.0
    if 20.0 <= lon_n <= 120.0 and lat < 30.0:
        return "Indian_Ocean"
    if -75.0 <= lon_n < 20.0:
        return "Atlantic_Ocean"
    return "Pacific_Ocean"


def validate_argo_netcdf(nc_path: Path, expected_wmo: str, dac: str, cycle: int) -> dict | None:
    try:
        raw_bytes = nc_path.read_bytes()
        if len(raw_bytes) < 1024 or raw_bytes[:3] != b"CDF":
            return None
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with netcdf_file(str(nc_path), "r", mmap=False) as nc:
            dm_raw = nc.variables["DATA_MODE"].data
            dm = dm_raw.ravel()[0]
            dm_s = dm.decode("ascii", "ignore") if isinstance(dm, (bytes, np.bytes_)) else str(dm)
            if dm_s != "D":
                return None
            pnum_raw = nc.variables["PLATFORM_NUMBER"].data[0]
            pnum = "".join(ch.decode("ascii", "ignore") if isinstance(ch, (bytes, np.bytes_)) else str(ch) for ch in pnum_raw).strip()
            if pnum != expected_wmo:
                return None
            lat = float(np.ravel(nc.variables["LATITUDE"].data)[0])
            lon = float(np.ravel(nc.variables["LONGITUDE"].data)[0])
            juld = float(np.ravel(nc.variables["JULD"].data)[0])
            if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            pres = np.asarray(nc.variables["PRES_ADJUSTED"].data[0], dtype=np.float64)
            temp = np.asarray(nc.variables["TEMP_ADJUSTED"].data[0], dtype=np.float64)
            psal = np.asarray(nc.variables["PSAL_ADJUSTED"].data[0], dtype=np.float64)
            pqc = nc.variables["PRES_ADJUSTED_QC"].data[0]
            tqc = nc.variables["TEMP_ADJUSTED_QC"].data[0]
            sqc = nc.variables["PSAL_ADJUSTED_QC"].data[0]
            terr = np.asarray(nc.variables["TEMP_ADJUSTED_ERROR"].data[0], dtype=np.float64)
            serr = np.asarray(nc.variables["PSAL_ADJUSTED_ERROR"].data[0], dtype=np.float64)

        valid = (
            np.isfinite(pres)
            & np.isfinite(temp)
            & np.isfinite(psal)
            & np.isfinite(terr)
            & np.isfinite(serr)
            & (pres < 9000.0)
            & (temp < 9000.0)
            & (psal < 9000.0)
            & (terr > 0.0)
            & (terr < 1.0)
            & (serr > 0.0)
            & (serr < 1.0)
            & np.isin(pqc, [b"1", b"2"])
            & np.isin(tqc, [b"1", b"2"])
            & np.isin(sqc, [b"1", b"2"])
        )
        if int(valid.sum()) < 80:
            return None
        qc1 = valid & (pqc == b"1") & (tqc == b"1") & (sqc == b"1")
        if float(qc1.sum()) / float(valid.sum()) < 0.90:
            return None

        p_v = pres[valid]
        t_v = temp[valid]
        s_v = psal[valid]
        te_v = terr[valid]
        se_v = serr[valid]

        # Sort strictly by pressure and merge duplicate exact pressure levels if any
        order = np.argsort(p_v, kind="mergesort")
        p_v, t_v, s_v, te_v, se_v = p_v[order], t_v[order], s_v[order], te_v[order], se_v[order]
        uniq_p, uniq_idx = np.unique(p_v, return_index=True)
        if len(uniq_p) < 80:
            return None
        p_v, t_v, s_v, te_v, se_v = p_v[uniq_idx], t_v[uniq_idx], s_v[uniq_idx], te_v[uniq_idx], se_v[uniq_idx]

        if p_v[0] > 10.0 or p_v[-1] < 1000.0:
            return None

        # Check maximum gap covering [10, 1000] dbar including boundary brackets
        idx_lo = max(0, int(np.searchsorted(p_v, 10.0, side="right")) - 1)
        idx_hi = min(len(p_v) - 1, int(np.searchsorted(p_v, 1000.0, side="left")))
        p_win = p_v[idx_lo : idx_hi + 1]
        max_gap = float(np.max(np.diff(p_win)))
        if max_gap > 25.0:
            return None

        theta_v = eos80_potential_temp(s_v, t_v, p_v, 0.0)
        if np.any(theta_v < -2.2) or np.any(theta_v > 35.0) or np.any(s_v < 20.0) or np.any(s_v > 41.0):
            return None

        # Verify clean PCHIP evaluation on 10..1000 dbar
        grid_p = np.arange(10.0, 1000.1, 10.0, dtype=np.float64)
        s_100 = PchipInterpolator(p_v, s_v, extrapolate=False)(grid_p)
        th_100 = PchipInterpolator(p_v, theta_v, extrapolate=False)(grid_p)
        if not (np.all(np.isfinite(s_100)) and np.all(np.isfinite(th_100))):
            return None
        if np.any(th_100 < -2.2) or np.any(th_100 > 35.0) or np.any(s_100 < 20.0) or np.any(s_100 > 41.0):
            return None

        basin = classify_basin(lat, lon)
        return {
            "wmo_id": expected_wmo,
            "dac": dac,
            "cycle": cycle,
            "rel_nc_file": f"D{expected_wmo}_{cycle:03d}.nc",
            "source_url": f"{GDAC_BASE}/{dac}/{expected_wmo}/profiles/D{expected_wmo}_{cycle:03d}.nc",
            "sha256": sha256,
            "file_bytes": len(raw_bytes),
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "juld": round(juld, 4),
            "basin": basin,
            "n_valid_levels": int(len(p_v)),
            "min_pres_dbar": round(float(p_v[0]), 2),
            "max_pres_dbar": round(float(p_v[-1]), 2),
            "max_gap_10_1000_dbar": round(max_gap, 2),
            "median_temp_err_K": round(float(np.median(te_v)), 5),
            "median_psal_err_psu": round(float(np.median(se_v)), 5),
        }
    except Exception:
        return None


def fetch_and_validate_one(cand: tuple[str, str], raw_dir: Path, proxy: str, cache_only: bool = False) -> dict | None:
    dac, wmo = cand
    # Check existing cached raw file first
    for cyc in CYCLE_PRIORITY:
        dest = raw_dir / f"D{wmo}_{cyc:03d}.nc"
        if dest.exists() and dest.stat().st_size > 1024:
            rec = validate_argo_netcdf(dest, wmo, dac, cyc)
            if rec is not None:
                return rec
            dest.unlink(missing_ok=True)

    if cache_only:
        return None

    for cyc in CYCLE_PRIORITY:
        url = f"{GDAC_BASE}/{dac}/{wmo}/profiles/D{wmo}_{cyc:03d}.nc"
        tmp_dest = raw_dir / f".tmp_D{wmo}_{cyc:03d}.nc"
        final_dest = raw_dir / f"D{wmo}_{cyc:03d}.nc"
        cmd = ["curl", "--http1.1", "-fsSL", "--connect-timeout", "4", "--max-time", "8"]
        if proxy:
            cmd.extend(["-x", proxy])
        cmd.extend([url, "-o", str(tmp_dest)])
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rc == 0 and tmp_dest.exists():
            rec = validate_argo_netcdf(tmp_dest, wmo, dac, cyc)
            if rec is not None:
                tmp_dest.replace(final_dest)
                return rec
        tmp_dest.unlink(missing_ok=True)
    return None


def main() -> None:
    unesco_cert = verify_unesco_check_values()
    worktree_root = Path(__file__).resolve().parents[3]
    local_root = Path(
        os.environ.get(
            "SEMCOM_LOCAL_STATE_DIR",
            str(worktree_root.parent / "_semcom_local_state"),
        )
    )
    ds_dir = local_root / "datasets" / "DS046_Argo_GDAC"
    raw_dir = ds_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = local_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    meta_gz = ds_dir / "ar_index_global_meta.txt.gz"
    assert meta_gz.exists(), "Missing ar_index_global_meta.txt.gz"
    meta_sha256 = hashlib.sha256(meta_gz.read_bytes()).hexdigest()

    # Deterministically extract 2024-2026 updated 7-digit modern floats stratified across WMO regional prefixes
    by_prefix: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_wmos: set[str] = set()
    with gzip.open(meta_gz, "rt", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#") or line.startswith("file,"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            rel, _, _, upd = parts[:4]
            if len(upd) < 4 or upd[:4] < "2024":
                continue
            segs = rel.split("/")
            if len(segs) < 3:
                continue
            dac, wmo = segs[0], segs[1]
            if len(wmo) == 7 and wmo.isdigit() and wmo not in seen_wmos:
                seen_wmos.add(wmo)
                by_prefix[wmo[0]].append((dac, wmo))

    for pfx in by_prefix:
        by_prefix[pfx].sort(key=lambda item: hashlib.sha256(f"R014_DS046:{item[1]}".encode()).hexdigest())

    # Round-robin across WMO regional prefixes (1..7 cover all global WMO ocean regions!)
    ordered_candidates: list[tuple[str, str]] = []
    max_len = max(len(v) for v in by_prefix.values())
    prefixes = sorted(by_prefix.keys())
    for idx in range(max_len):
        for pfx in prefixes:
            if idx < len(by_prefix[pfx]):
                ordered_candidates.append(by_prefix[pfx][idx])

    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "http://127.0.0.1:21946"
    # Clean any partial .tmp_*.nc files left by interrupted run
    for tf in raw_dir.glob(".tmp_*.nc"):
        tf.unlink(missing_ok=True)

    cache_only = len(list(raw_dir.glob("D*.nc"))) >= TARGET_TOTAL

    # Continuous sliding-window parallel executor preserving deterministic prefix-round-robin candidate order!
    max_workers = 36
    window_ahead = 180
    results_by_idx: dict[int, dict | None] = {}
    accepted: list[dict] = []
    next_submit = 0
    next_commit = 0
    total_cands = len(ordered_candidates)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        in_flight: dict = {}
        while len(accepted) < TARGET_TOTAL and (next_commit < total_cands):
            while (
                next_submit < total_cands
                and (next_submit - next_commit) < (TARGET_TOTAL - len(accepted) + window_ahead)
                and len(in_flight) < max_workers * 2
            ):
                fut = pool.submit(fetch_and_validate_one, ordered_candidates[next_submit], raw_dir, proxy, cache_only)
                in_flight[fut] = next_submit
                next_submit += 1
            if not in_flight:
                break
            for fut in as_completed(list(in_flight.keys())):
                idx_done = in_flight.pop(fut)
                results_by_idx[idx_done] = fut.result()
                progressed = False
                while next_commit in results_by_idx:
                    rec_c = results_by_idx.pop(next_commit)
                    next_commit += 1
                    if rec_c is not None and len(accepted) < TARGET_TOTAL:
                        accepted.append(rec_c)
                        progressed = True
                if progressed and (len(accepted) % 40 == 0 or len(accepted) >= TARGET_TOTAL):
                    print(
                        f"[DS-046 stage] committed_idx={next_commit}, submitted={next_submit}, accepted={len(accepted)}/{TARGET_TOTAL}",
                        flush=True,
                    )
                break
    probed = next_commit

    # Remove any extra downloaded raw files not in accepted set so raw/ matches 1-to-1
    accepted_files = {r["rel_nc_file"] for r in accepted}
    for f in raw_dir.glob("*.nc"):
        if f.name not in accepted_files:
            f.unlink(missing_ok=True)

    assert len(accepted) >= 600, f"K01 triggered: only {len(accepted)} floats accepted"

    # Stratify deterministically by (basin, abs_lat_tertile) using purely geographic metadata
    abs_lats = sorted(abs(r["latitude"]) for r in accepted)
    q33 = abs_lats[len(abs_lats) // 3]
    q66 = abs_lats[(2 * len(accepted)) // 3]

    strata: dict[str, list[dict]] = defaultdict(list)
    for rec in accepted:
        alat = abs(rec["latitude"])
        lat_band = "low_lat" if alat <= q33 else ("mid_lat" if alat <= q66 else "high_lat")
        key = f"{rec['basin']}__{lat_band}"
        rec["stratum"] = key
        strata[key].append(rec)

    pools: dict[str, list[dict]] = {
        "dev_train": [],
        "dev_cal": [],
        "dev_eval": [],
        "holdout_locked": [],
    }
    # Target proportions: 205 / 640 = 32.03%, 83 / 640 = 12.97%, 176 / 640 = 27.5%, 176 / 640 = 27.5%
    for key in sorted(strata.keys()):
        grp = sorted(
            strata[key],
            key=lambda r: hashlib.sha256(f"R014_SPLIT_V1:{r['wmo_id']}".encode()).hexdigest(),
        )
        n = len(grp)
        n_hold = int(round(0.275 * n))
        n_eval = int(round(0.275 * n))
        n_cal = int(round(0.130 * n))
        # Ensure sum <= n
        while n_hold + n_eval + n_cal > n:
            if n_hold >= n_eval and n_hold > 0:
                n_hold -= 1
            elif n_eval > 0:
                n_eval -= 1
            else:
                n_cal -= 1
        n_train = n - (n_hold + n_eval + n_cal)
        pools["dev_train"].extend(grp[:n_train])
        pools["dev_cal"].extend(grp[n_train : n_train + n_cal])
        pools["dev_eval"].extend(grp[n_train + n_cal : n_train + n_cal + n_eval])
        pools["holdout_locked"].extend(grp[n_train + n_cal + n_eval :])

    for pname in pools:
        pools[pname].sort(key=lambda r: r["wmo_id"])

    # Hard zero-overlap assertions across all 6 split pairs on wmo_id and sha256
    pool_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    overlap_checks = {}
    for i in range(len(pool_names)):
        for j in range(i + 1, len(pool_names)):
            pa, pb = pool_names[i], pool_names[j]
            wmo_ov = len({r["wmo_id"] for r in pools[pa]} & {r["wmo_id"] for r in pools[pb]})
            sha_ov = len({r["sha256"] for r in pools[pa]} & {r["sha256"] for r in pools[pb]})
            assert wmo_ov == 0 and sha_ov == 0
            overlap_checks[f"{pa}__vs__{pb}"] = {"wmo_id_overlap": wmo_ov, "nc_sha256_overlap": sha_ov}

    assert len(pools["dev_eval"]) >= 165 and len(pools["holdout_locked"]) >= 165

    # Write open dev splits (EXCLUDING holdout_locked) and 0400 sealed holdout manifest
    open_dev_path = splits_dir / "R014_exp1_dev_splits.json"
    open_dev_payload = {
        "dataset_id": "DS-046",
        "round": "R014",
        "experiment": "R014-EXP1",
        "unesco_eos80_check": unesco_cert,
        "meta_index_sha256": meta_sha256,
        "counts": {k: len(pools[k]) for k in ("dev_train", "dev_cal", "dev_eval")},
        "holdout_sealed_count": len(pools["holdout_locked"]),
        "splits": {k: pools[k] for k in ("dev_train", "dev_cal", "dev_eval")},
    }
    open_dev_path.write_text(json.dumps(open_dev_payload, indent=2, ensure_ascii=False) + "\n")

    sealed_path = splits_dir / "R014_exp1_holdout_SEALED.json"
    if sealed_path.exists():
        os.chmod(sealed_path, stat.S_IRUSR | stat.S_IWUSR)
    sealed_payload = {
        "dataset_id": "DS-046",
        "round": "R014",
        "experiment": "R014-EXP1",
        "status": "SEALED_0400_DO_NOT_READ_UNLESS_ALL_UNLOCK_GATES_PASS",
        "count": len(pools["holdout_locked"]),
        "holdout_locked": pools["holdout_locked"],
    }
    sealed_path.write_text(json.dumps(sealed_payload, indent=2, ensure_ascii=False) + "\n")
    os.chmod(sealed_path, stat.S_IRUSR)

    # Write public sanitized certificate inside git worktree rounds/R014/splits_exp1_cert.json
    cert_path = worktree_root / "rounds" / "R014" / "splits_exp1_cert.json"
    public_cert = {
        "round": "R014",
        "experiment": "R014-EXP1",
        "dataset_id": "DS-046",
        "dataset_name": "Ifremer-Core-Argo-GDAC-DelayedMode-10-1000dbar-WMOFloats",
        "official_origin_url": "https://data-argo.ifremer.fr/",
        "official_doi": "https://doi.org/10.17882/42182",
        "meta_index_sha256": meta_sha256,
        "independent_unit": "wmo_id (unique physical Argo profiling float PLATFORM_NUMBER, <=1 profile per float)",
        "unesco_eos80_verification": unesco_cert,
        "total_probed_candidates": probed,
        "total_verified_independent_floats": sum(len(v) for v in pools.values()),
        "split_counts": {k: len(pools[k]) for k in pool_names},
        "basin_distribution_total": dict(Counter(r["basin"] for r in accepted)),
        "basin_distribution_by_split": {k: dict(Counter(r["basin"] for r in pools[k])) for k in pool_names},
        "dac_distribution_total": dict(Counter(r["dac"] for r in accepted)),
        "pairwise_overlap_audit": overlap_checks,
        "holdout_firewall": {
            "sealed_mode_octal": "0400",
            "holdout_ids_omitted_from_dev_manifest": True,
            "unlock_holdout": False,
        },
        "dev_split_wmo_sha256_digests": {
            k: hashlib.sha256(",".join(r["wmo_id"] for r in pools[k]).encode()).hexdigest()
            for k in pool_names
        },
    }
    cert_path.write_text(json.dumps(public_cert, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(public_cert, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
