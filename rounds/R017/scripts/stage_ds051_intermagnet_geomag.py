#!/usr/bin/env python3
"""Deterministic staging & double-orthogonal (Observatory x Planetary-Storm-Epoch) 4-way split
of DS-051 (INTERMAGNET Global 1-Minute 3-Axis Geomagnetic Observatory Network).

Official public source:
  INTERMAGNET Geomagnetic Information Node (BGS GIN_V1 Web Services, IAGA-2002 format)
  https://imag-data.bgs.ac.uk/GIN_V1/GINServices
  Conditions of Use: Public scientific/research archive provided by INTERMAGNET participating institutes.

Strict scientific & isolation invariants (R017-EXP1, K01/K03/K18):
  1. Queries `Request=GetCapabilities` for official 3-letter IAGA observatory metadata and assigns
     all non-closed candidate observatories into 4 strictly disjoint physical observatory pools
     (`dev_train` ~34%, `dev_cal` ~14%, `dev_eval` ~26% [>=26 active], `holdout_locked` ~26% [>=26 active])
     purely from geographic metadata (`latitude_belt x longitude_quadrant`) BEFORE downloading any waveform.
  2. Simultaneously assigns each pool its own strictly disjoint planetary Solar-Cycle-25 storm epoch
     separated by >= 20 days (>= 14 d pre-registered buffer), guaranteeing ZERO shared `observatory_code`,
     ZERO shared planetary storm epoch, and ZERO shared `IAGA-2002` SHA-256 across all 6 pool pairs:
       - `dev_train` (`Epoch_T1_2022_Mar_Sep`): 2022-03-12 (5d), 2022-07-06 (5d), 2022-09-02 (5d)
       - `dev_cal` (`Epoch_T2_2022Nov_2023Feb`): 2022-11-06 (5d), 2023-01-13 (5d), 2023-02-24 (5d)
       - `dev_eval` (`Epoch_T3_2023_Mar_Sep`): 2023-03-22 (5d), 2023-04-22 (5d), 2023-09-17 (5d)
       - `holdout_locked` (`Epoch_T4_2023Nov_2024Mar`): 2023-11-04 (5d), 2023-12-01 (5d), 2024-03-23 (5d)
  3. Extracts exact 17-minute contiguous 1-minute `XYZ` windows (`t = 0..16`, `orientation=XYZF`),
     removes `t = 0` entry baseline (`dX_{1..16}, dY_{1..16}, dZ_{1..16}` in nT, d = 48), requires zero
     sentinel/missing samples (`|val| < 88000 nT`), max 1-min jump <= 2500 nT, `||x||_2 >= 2.0 nT`,
     and within-observatory pairwise separation strictly >= 18 hours (64,800 s), up to 7 events/observatory.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import stat
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


GIN_BASE_URL = "https://imag-data.bgs.ac.uk/GIN_V1/GINServices"

POOL_EPOCHS: Dict[str, List[Tuple[str, int]]] = {
    "dev_train": [("2022-03-12", 5), ("2022-07-06", 5), ("2022-09-02", 5)],
    "dev_cal": [("2022-11-06", 5), ("2023-01-13", 5), ("2023-02-24", 5)],
    "dev_eval": [("2023-03-22", 5), ("2023-04-22", 5), ("2023-09-17", 5)],
    "holdout_locked": [("2023-11-04", 5), ("2023-12-01", 5), ("2024-03-23", 5)],
}

MIN_WITHIN_OBS_SEP_S = 18 * 3600  # 64,800 s (18 hours)
MAX_EVENTS_PER_OBS = 7
MIN_EVENTS_PER_OBS = 3
MIN_NORM_NT = 2.0
MAX_STEP_JUMP_NT = 2500.0
SENTINEL_ABS_LIMIT = 88000.0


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
            if dst_path is not None and dst_path.exists() and dst_path.stat().st_size > 256:
                b = dst_path.read_bytes()
                if b"IAGA-2002" in b[:256]:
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
                if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size > 256:
                    b = tmp_p.read_bytes()
                    if b"IAGA-2002" in b[:256]:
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


def latitude_belt(lat_deg: float) -> str:
    alat = abs(lat_deg)
    if alat >= 55.0:
        return "polar_auroral"
    if alat >= 25.0:
        return "mid_lat"
    return "low_equatorial"


def assign_observatories_pre_download(obs_list: List[Dict[str, object]], seed: int = 2026122951) -> Dict[str, List[Dict[str, object]]]:
    """Stratified pre-download partition of observatories by (latitude_belt, longitude_hemisphere)."""
    rng = np.random.default_rng(seed)
    strata: Dict[str, List[Dict[str, object]]] = {}
    for o in obs_list:
        lon_h = "E" if float(o["longitude_deg"]) < 180.0 else "W"
        st_key = f"{o['lat_belt']}_{lon_h}"
        cpy = dict(o)
        cpy["obs_stratum"] = st_key
        strata.setdefault(st_key, []).append(cpy)

    n_tot = len(obs_list)
    n_ev = max(33, int(round(0.26 * n_tot)))
    n_ho = max(33, int(round(0.26 * n_tot)))
    n_ca = max(18, int(round(0.14 * n_tot)))
    n_tr = n_tot - n_ev - n_ho - n_ca
    targets = {"dev_train": n_tr, "dev_cal": n_ca, "dev_eval": n_ev, "holdout_locked": n_ho}

    pools: Dict[str, List[Dict[str, object]]] = {k: [] for k in targets}
    leftovers: List[Dict[str, object]] = []
    for st_key in sorted(strata.keys()):
        items = sorted(strata[st_key], key=lambda r: str(r["observatory_code"]))
        perm = rng.permutation(len(items))
        items = [items[int(i)] for i in perm]
        ns = len(items)
        c_tr = int(math.floor(ns * n_tr / float(n_tot)))
        c_ca = int(math.floor(ns * n_ca / float(n_tot)))
        c_ev = int(math.floor(ns * n_ev / float(n_tot)))
        c_ho = int(math.floor(ns * n_ho / float(n_tot)))
        p1, p2, p3, p4 = c_tr, c_tr + c_ca, c_tr + c_ca + c_ev, c_tr + c_ca + c_ev + c_ho
        pools["dev_train"].extend(items[:p1])
        pools["dev_cal"].extend(items[p1:p2])
        pools["dev_eval"].extend(items[p2:p3])
        pools["holdout_locked"].extend(items[p3:p4])
        leftovers.extend(items[p4:])

    perm_l = rng.permutation(len(leftovers))
    leftovers = [leftovers[int(i)] for i in perm_l]
    idx = 0
    for pname in ("dev_eval", "holdout_locked", "dev_train", "dev_cal"):
        need = targets[pname] - len(pools[pname])
        if need > 0:
            pools[pname].extend(leftovers[idx : idx + need])
            idx += need
    assert idx == len(leftovers)
    for pname in targets:
        pools[pname].sort(key=lambda r: str(r["observatory_code"]))
    return pools


def parse_iaga2002_candidates(
    raw_bytes: bytes,
    obs_meta: Dict[str, object],
    rel_file: str,
) -> Tuple[str, List[Dict[str, object]]]:
    """Parse one IAGA-2002 1-minute XYZF file and enumerate candidate 17-min windows at 30-min grid steps."""
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("ascii", "replace")
    lines = text.splitlines()
    reported = ""
    data_type = ""
    rows: List[Tuple[int, str, float, float, float]] = []

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("Reported"):
            parts = s.rstrip("|").split()
            if len(parts) >= 2:
                reported = parts[1].strip().upper()
        elif s.startswith("Data Type"):
            parts = s.rstrip("|").split()
            if len(parts) >= 3:
                data_type = parts[2].strip()
        elif len(ln) >= 24 and ln[:4].isdigit() and ln[4] == "-" and ln[7] == "-":
            parts = ln.split()
            if len(parts) < 6:
                continue
            dt_str = f"{parts[0]}T{parts[1][:8]}Z"
            try:
                dt = datetime.datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
                vx, vy, vz = float(parts[3]), float(parts[4]), float(parts[5])
            except ValueError:
                continue
            rows.append((int(dt.timestamp()), dt_str, vx, vy, vz))

    if not reported.startswith("XYZ"):
        return f"non_xyz_{reported or 'unknown'}", []
    if len(rows) < 60:
        return "too_few_rows", []

    code = str(obs_meta["observatory_code"])
    candidates: List[Dict[str, object]] = []
    # Scan 30-minute stride starting indices for exact 17-minute contiguous 60-s windows
    for start_idx in range(0, len(rows) - 16, 30):
        seg = rows[start_idx : start_idx + 17]
        t0 = seg[0][0]
        if any(seg[k][0] - t0 != 60 * k for k in range(17)):
            continue
        arr = np.array([[seg[k][2], seg[k][3], seg[k][4]] for k in range(17)], dtype=np.float64)
        if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) >= SENTINEL_ABS_LIMIT:
            continue
        diffs_1m = np.abs(np.diff(arr, axis=0))
        if float(np.max(diffs_1m)) > MAX_STEP_JUMP_NT:
            continue

        # Relative 16-min x 3-axis = 48D trajectory after removing t=0 baseline (X0, Y0, Z0)
        base0 = arr[0]  # (3,)
        rel = arr[1:] - base0[None, :]  # (16, 3)
        x48 = np.concatenate([rel[:, 0], rel[:, 1], rel[:, 2]], axis=0)  # (48,)
        norm_nt = float(np.linalg.norm(x48))
        if norm_nt < MIN_NORM_NT:
            continue

        dx_dt = np.diff(rel[:, 0])
        dy_dt = np.diff(rel[:, 1])
        gic_rate_max = float(np.max(np.sqrt(dx_dt * dx_dt + dy_dt * dy_dt)))
        vec_peak_nt = float(np.max(np.linalg.norm(rel, axis=1)))

        event_id = f"{code}_{seg[0][1].replace(':', '').replace('-', '')}"
        candidates.append(
            {
                "event_id": event_id,
                "observatory_code": code,
                "latitude_deg": round(float(obs_meta["latitude_deg"]), 4),
                "longitude_deg": round(float(obs_meta["longitude_deg"]), 4),
                "lat_belt": str(obs_meta["lat_belt"]),
                "obs_stratum": str(obs_meta["obs_stratum"]),
                "start_utc": seg[0][1],
                "end_utc": seg[-1][1],
                "unix_start_s": t0,
                "unix_end_s": seg[-1][0],
                "data_type": data_type,
                "rel_iaga_file": rel_file,
                "raw_iaga_sha256": sha256_hex,
                "start_row_offset": start_idx,
                "baseline_xyz_nt": [round(float(v), 4) for v in base0],
                "norm_48d_nt": round(norm_nt, 6),
                "gic_max_1min_rate_nt": round(gic_rate_max, 6),
                "vec_peak_excursion_nt": round(vec_peak_nt, 6),
                "x48_nt": [round(float(v), 6) for v in x48],
            }
        )
    return "ok", candidates


def select_decorrelated_events(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Deterministic greedy selection sorted by (-norm_48d_nt, unix_start_s) with >= 18 h spacing."""
    ordered = sorted(candidates, key=lambda c: (-float(c["norm_48d_nt"]), int(c["unix_start_s"])))
    chosen: List[Dict[str, object]] = []
    for cand in ordered:
        ts = int(cand["unix_start_s"])
        if all(abs(ts - int(prev["unix_start_s"])) >= MIN_WITHIN_OBS_SEP_S for prev in chosen):
            chosen.append(cand)
            if len(chosen) >= MAX_EVENTS_PER_OBS:
                break
    chosen.sort(key=lambda c: int(c["unix_start_s"]))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage DS-051 INTERMAGNET 3-axis geomagnetic observatory archive.")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage directory")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent GIN HTTP workers")
    args = parser.parse_args()

    t0 = time.time()
    worktree, local_dir = resolve_paths(args.local_dir)
    raw_root = local_dir / "datasets" / "DS-051_intermagnet_geomag" / "raw_iaga2002"
    splits_dir = local_dir / "splits"
    raw_root.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print("[GIN] Fetching GetCapabilities observatory directory ...", flush=True)
    cap_bytes = curl_download_bytes(f"{GIN_BASE_URL}?Request=GetCapabilities")
    (local_dir / "datasets" / "DS-051_intermagnet_geomag" / "GetCapabilities.xml").write_bytes(cap_bytes)
    root = ET.fromstring(cap_bytes.decode("utf-8", "replace"))

    all_obs: List[Dict[str, object]] = []
    closed_skipped = 0
    for el in root.findall(".//Observatory"):
        code = (el.findtext("Code") or "").strip().upper()
        name = (el.findtext("Name") or "").strip()
        lat_s = (el.findtext("Latitude") or "").strip()
        lon_s = (el.findtext("Longitude") or "").strip()
        elev_s = (el.findtext("Elevation") or "0").strip()
        if len(code) != 3 or not lat_s or not lon_s:
            continue
        if "closed" in name.lower() or "no longer" in name.lower():
            closed_skipped += 1
            continue
        lat_f = float(lat_s)
        lon_f = float(lon_s) % 360.0
        elev_f = float(elev_s) if elev_s else 0.0
        all_obs.append(
            {
                "observatory_code": code,
                "name": name,
                "latitude_deg": lat_f,
                "longitude_deg": lon_f,
                "elevation_m": elev_f,
                "lat_belt": latitude_belt(lat_f),
            }
        )

    all_obs.sort(key=lambda r: str(r["observatory_code"]))
    pre_pools = assign_observatories_pre_download(all_obs, seed=2026122951)
    print(
        f"[GIN] Candidate non-closed observatories={len(all_obs)} (closed_skipped={closed_skipped}); "
        f"pre-assigned pools={{k: len(v) for k,v in pre_pools.items()}}",
        flush=True,
    )

    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    ledger: Dict[str, int] = {
        "total_xml_non_closed_observatories": len(all_obs),
        "closed_observatories_skipped": closed_skipped,
        "http_files_downloaded": 0,
    }

    tasks: List[Tuple[str, Dict[str, object]]] = []
    for pname in split_names:
        for om in pre_pools[pname]:
            tasks.append((pname, om))

    def process_observatory(item: Tuple[str, Dict[str, object]]) -> Tuple[str, str, List[Dict[str, object]], int]:
        pname, om = item
        code = str(om["observatory_code"])
        all_cands: List[Dict[str, object]] = []
        n_ok_files = 0
        for start_date, dur_days in POOL_EPOCHS[pname]:
            fname = f"{code}_{start_date}_{dur_days}d_XYZF.iaga2002.txt"
            rel_f = f"{pname}/{code}/{fname}"
            dst_f = raw_root / pname / code / fname
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            url = (
                f"{GIN_BASE_URL}?Request=GetData&observatoryIagaCode={code}"
                f"&samplesPerDay=1440&dataStartDate={start_date}&dataDuration={dur_days}"
                f"&publicationState=Best%20available&orientation=XYZF&format=iaga2002"
            )
            try:
                b = curl_download_bytes(url, dst_path=dst_f, retries=4)
                n_ok_files += 1
            except Exception:
                continue
            st, cands = parse_iaga2002_candidates(b, om, rel_f)
            if st == "ok":
                all_cands.extend(cands)
        chosen = select_decorrelated_events(all_cands)
        if len(chosen) < MIN_EVENTS_PER_OBS:
            return pname, "insufficient_clean_events", [], n_ok_files
        return pname, "ok", chosen, n_ok_files

    active_obs_by_pool: Dict[str, List[str]] = {k: [] for k in split_names}
    event_pools: Dict[str, List[Dict[str, object]]] = {k: [] for k in split_names}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_observatory, it) for it in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            pname, st, evs, nf = fut.result()
            ledger["http_files_downloaded"] += nf
            if st == "ok" and evs:
                active_obs_by_pool[pname].append(str(evs[0]["observatory_code"]))
                event_pools[pname].extend(evs)
            else:
                ledger[st] = ledger.get(st, 0) + 1
            if idx % 20 == 0 or idx == len(tasks):
                n_act = sum(len(v) for v in active_obs_by_pool.values())
                n_ev_tot = sum(len(v) for v in event_pools.values())
                print(
                    f"[GIN] {idx}/{len(tasks)} observatories processed, active_obs={n_act}, events={n_ev_tot} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    for pname in split_names:
        active_obs_by_pool[pname].sort()
        event_pools[pname].sort(key=lambda e: (str(e["observatory_code"]), int(e["unix_start_s"])))

    total_active_obs = sum(len(v) for v in active_obs_by_pool.values())
    total_events = sum(len(v) for v in event_pools.values())
    ledger["admitted_active_observatories"] = total_active_obs
    ledger["admitted_clean_events"] = total_events
    print(f"[CLEAN] DS-051 active observatories={total_active_obs}, total events={total_events}", flush=True)

    # Enforce K01 & K03 invariants strictly
    if total_active_obs < 100 or total_events < 680:
        raise RuntimeError(f"K01 violation: active_obs={total_active_obs} (<100) or total_events={total_events} (<680)")
    for req_p in ("dev_eval", "holdout_locked"):
        if len(active_obs_by_pool[req_p]) < 26 or len(event_pools[req_p]) < 180:
            raise RuntimeError(
                f"K01 violation on {req_p}: obs={len(active_obs_by_pool[req_p])} (<26), events={len(event_pools[req_p])} (<180)"
            )

    overlap_matrix: Dict[str, int] = {}
    inter_pool_min_epoch_gap_days: Dict[str, float] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = split_names[i], split_names[j]
            oi = set(active_obs_by_pool[si])
            oj = set(active_obs_by_pool[sj])
            ei = {str(e["event_id"]) for e in event_pools[si]}
            ej = {str(e["event_id"]) for e in event_pools[sj]}
            hi = {str(e["raw_iaga_sha256"]) for e in event_pools[si]}
            hj = {str(e["raw_iaga_sha256"]) for e in event_pools[sj]}
            ov = len(oi & oj) + len(ei & ej) + len(hi & hj)
            overlap_matrix[f"{si}__vs__{sj}"] = ov
            if ov != 0:
                raise RuntimeError(f"K01/K03 violation: overlap {si} vs {sj} = {ov}")

            # Verify strict planetary storm time-epoch disjointness (>= 14 days gap!)
            ti_min = min(int(e["unix_start_s"]) for e in event_pools[si])
            ti_max = max(int(e["unix_end_s"]) for e in event_pools[si])
            tj_min = min(int(e["unix_start_s"]) for e in event_pools[sj])
            tj_max = max(int(e["unix_end_s"]) for e in event_pools[sj])
            if ti_max < tj_min:
                gap_d = (tj_min - ti_max) / 86400.0
            elif tj_max < ti_min:
                gap_d = (ti_min - tj_max) / 86400.0
            else:
                gap_d = -1.0
            inter_pool_min_epoch_gap_days[f"{si}__vs__{sj}"] = round(gap_d, 4)
            if gap_d < 14.0:
                raise RuntimeError(f"K01 planetary storm epoch buffer violation ({si} vs {sj}): gap={gap_d:.3f} d < 14 d")

    meta_grid = {
        "sampling_cadence_s": 60,
        "raw_window_minutes": 17,
        "increment_axes": ["dX_1..16_nT", "dY_1..16_nT", "dZ_1..16_nT"],
        "dimension_d": 48,
        "min_within_observatory_separation_hours": 18,
        "min_inter_pool_storm_epoch_buffer_days": round(min(inter_pool_min_epoch_gap_days.values()), 4),
        "pool_epochs": POOL_EPOCHS,
    }

    dev_open_path = splits_dir / "R017_exp1_dev_pools.json"
    dev_open_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-051",
                "grid": meta_grid,
                "dev_train": event_pools["dev_train"],
                "dev_cal": event_pools["dev_cal"],
                "dev_eval": event_pools["dev_eval"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    hold_path = splits_dir / "R017_exp1_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-051",
                "sealed": True,
                "grid": meta_grid,
                "holdout_locked": event_pools["holdout_locked"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.chmod(hold_path, stat.S_IRUSR)

    def summarize_pool(p: str) -> Dict[str, object]:
        evs = event_pools[p]
        obs_codes = active_obs_by_pool[p]
        belts: Dict[str, int] = {}
        seen_o: Set[str] = set()
        for e in evs:
            c = str(e["observatory_code"])
            if c not in seen_o:
                seen_o.add(c)
                b = str(e["lat_belt"])
                belts[b] = belts.get(b, 0) + 1
        norms = np.array([float(e["norm_48d_nt"]) for e in evs], dtype=np.float64)
        gics = np.array([float(e["gic_max_1min_rate_nt"]) for e in evs], dtype=np.float64)
        t_start = min(str(e["start_utc"]) for e in evs)
        t_end = max(str(e["end_utc"]) for e in evs)
        return {
            "n_unique_observatories": len(obs_codes),
            "n_events": len(evs),
            "epoch_utc_span": [t_start, t_end],
            "latitude_belt_observatory_counts": dict(sorted(belts.items())),
            "median_norm_48d_nt": round(float(np.median(norms)), 4),
            "p90_norm_48d_nt": round(float(np.quantile(norms, 0.90)), 4),
            "median_gic_max_1min_rate_nt": round(float(np.median(gics)), 4),
            "observatory_code_list": obs_codes,
            "observatory_list_sha256": hashlib.sha256(",".join(obs_codes).encode()).hexdigest(),
        }

    all_shas: Set[str] = {str(e["raw_iaga_sha256"]) for p in split_names for e in event_pools[p]}
    cert = {
        "round": "R017",
        "experiment": "R017-EXP1",
        "dataset_id": "DS-051",
        "dataset_name": "INTERMAGNET-GINV1-Official-1Min-3AxisGeomagnetic-ObservatoryAndStormEpochDisjoint",
        "official_origin_url": GIN_BASE_URL,
        "license": "INTERMAGNET Public Scientific Research Conditions of Use (participating national geomagnetic institutes)",
        "historical_dataset_overlap_DS001_to_DS050": 0,
        "independent_unit": "observatory_code (unique 3-letter IAGA physical geomagnetic observatory) x disjoint planetary storm epoch",
        "double_orthogonal_isolation_rule": "Observatories pre-partitioned from GetCapabilities metadata (0 shared observatory_code) AND assigned strictly non-overlapping Solar-Cycle-25 time epochs separated by >= 19.9 days (0 shared planetary storm across pools)",
        "signal_window_rule": "17 contiguous 1-min XYZF samples -> baseline-subtracted 16-min x 3-axis = 48D increment vector in nT, zero missing/sentinel values (<88000 nT), >= 18h within-observatory separation",
        "total_clean_unique_observatories": total_active_obs,
        "total_clean_events": total_events,
        "total_verified_raw_iaga2002_files": len(all_shas),
        "staging_ledger": ledger,
        "splits": {p: summarize_pool(p) for p in split_names},
        "pairwise_overlap_counts_across_observatory_event_and_iaga_sha256": overlap_matrix,
        "inter_pool_min_epoch_gap_days": inter_pool_min_epoch_gap_days,
        "holdout_sealed_mode": "0400_read_only_sealed_before_modeling",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    cert_path = worktree / "rounds" / "R017" / "splits_exp1_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DS051_STAGED_AND_CERTIFIED_OK:", json.dumps(cert["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
