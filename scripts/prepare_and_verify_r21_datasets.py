#!/usr/bin/env python3
"""Prepare and verify zero-overlap split manifests & certificate for Round 21 (Open Exploration R6).

Datasets prepared (zero overlap across fit / cal / val / confirm_holdout; confirm_holdout features NEVER parsed
into dev manifests and kept 100% SEALED_NOT_RUN):
  1. DS-EXT-UCI-WISDM-507 (`datasets/external/uci_wisdm_507/wisdm_507.zip`):
     51 distinct human subjects (`1600..1650`) wearing hardware-synchronized 20 Hz Smartwatch Accelerometer (`tx`)
     and Smartwatch Gyroscope (`rx`) on the same monotonic nanosecond clock (`<50 ms` alignment; explicitly avoiding
     unaligned cross-device phone monotonic clocks). Partitioned strictly by human `subject_id` (`seed=2101507`):
       fit=13 subjects, cal=12 subjects, val=16 unseen subjects, confirm_holdout=10 unseen subjects (0 floats parsed).
     Non-overlapping 4.0s (`4e9` ns) windows separated by `>= 4.0s` (`4e9` ns) purged intra-bout guard bands across
     primary fine-grained wrist quartet `wrist4 = {I:chips, K:drinking, Q:writing, S:folding}` and companion
     action quartet `action4 = {A:walking, G:teeth, M:kicking, R:clapping}` (all 8 activities present in 51/51 subjects).
  2. DS-EXT-UCI-HYDRAULIC-447 (`datasets/external/uci_hydraulic_447/hydraulic_447.zip`):
     36 complete full-factorial 40-cycle physical hydraulic test-rig macro-sweeps (`1,440` balanced 60s working cycles,
     purging warm-up/single-class transition blocks and cycle-0 pump step transitions) across 3 Cooler degradation
     regimes `{3, 20, 100}` x 4 Accumulator pressures `{90, 100, 115, 130}` x 3 Pump leakage levels `{0, 1, 2}`,
     where target `Valve in {73, 80, 90, 100}` has exact `(10, 10, 10, 10)` uniform counts inside EVERY macro-sweep
     (`I(Y_Valve; U_Cooler) == 0.000000000 bits` in hardware!). Stratified by `Cooler` (`seed=2101447`):
       fit=9 sweeps (360 cycles), cal=9 sweeps (360 cycles), val=12 sweeps (480 cycles),
       confirm_holdout=6 sweeps (240 cycles, 0 sensor floats parsed).
  3. DS-EXT-UCI-PEMS-SF-204 (`datasets/external/uci_pems_sf_204/pems_sf_204.zip`):
     963 real San Francisco Bay Area freeway loop sensors x 144 10-minute occupancy slots across 440 unique calendar
     days (`randperm` inverted to true chronological order `cal_day = 1..440`), partitioned with `>= 10-day` purged
     chronological moats:
       fit=days 1..100 (100 days), [moat 101..110], cal=days 111..190 (80 days -> 20 disjoint 4-day graph cohorts),
       [moat 191..200], val=days 201..328 (128 days -> 32 disjoint 4-day graph cohorts), [moat 329..340],
       confirm_holdout=days 341..440 (100 days, 0 sensor matrix floats parsed).
  4. DS-EXT-UCI-ELD-GRID-321 (`datasets/external/uci_eld_grid_321/eld_grid_321.zip`):
     Portuguese smart-grid 15-minute electricity load network across the 730 complete calendar days of 2013–2014
     (`70,080` 15-min steps x 370 grid meters; continuously active meters selected strictly on `fit` epoch only),
     partitioned chronologically with `14-day` (`1,344`-step = 2-week) purged guard bands:
       fit=days 0..149 (150 days), [moat 150..163], cal=days 164..283 (120 days -> 20 disjoint 6-day graph cohorts),
       [moat 284..297], val=days 298..489 (192 days -> 32 disjoint 6-day graph cohorts), [moat 490..503],
       confirm_holdout=days 504..729 (226 days, 0 meter load floats parsed).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_RAW_SHA256 = {
    "wisdm_507_zip": "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
    "hydraulic_447_zip": "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2",
    "pems_sf_204_zip": "371d15048b5401026396d4587e5f9be79792e06d74f7a42a0ec84975e692147e",
    "eld_grid_321_zip": "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1",
    "steel_energy_851_standby_zip": "d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_3axis_window_features(xyz: np.ndarray) -> list[float]:
    """Extract 15 deterministic physical 3-axis features from a single 4.0s window (`N >= 40` x 3)."""
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and xyz.shape[0] >= 30
    means = np.mean(xyz, axis=0)
    stds = np.std(xyz, axis=0)
    q75 = np.percentile(xyz, 75.0, axis=0)
    q25 = np.percentile(xyz, 25.0, axis=0)
    iqrs = q75 - q25
    mag = np.linalg.norm(xyz - means[None, :], axis=1)
    mag_std = float(np.std(mag))
    jerk = np.diff(xyz, axis=0)
    jerk_rms = float(np.sqrt(np.mean(np.sum(jerk * jerk, axis=1))))
    # Dominant high-vs-low frequency energy ratio on centered L2 magnitude
    centered_mag = mag - float(np.mean(mag))
    spec = np.abs(np.fft.rfft(centered_mag)) ** 2
    tot_e = float(np.sum(spec[1:])) + 1e-12
    mid_k = max(2, spec.size // 3)
    hf_ratio = float(np.sum(spec[mid_k:]) / tot_e)
    # Pairwise axis covariances normalized
    c_xy = float(np.mean((xyz[:, 0] - means[0]) * (xyz[:, 1] - means[1])) / (stds[0] * stds[1] + 1e-6))
    c_xz = float(np.mean((xyz[:, 0] - means[0]) * (xyz[:, 2] - means[2])) / (stds[0] * stds[2] + 1e-6))
    c_yz = float(np.mean((xyz[:, 1] - means[1]) * (xyz[:, 2] - means[2])) / (stds[1] * stds[2] + 1e-6))
    feats = [
        float(means[0]), float(means[1]), float(means[2]),
        float(stds[0]), float(stds[1]), float(stds[2]),
        float(iqrs[0]), float(iqrs[1]), float(iqrs[2]),
        mag_std, jerk_rms, hf_ratio, c_xy, c_xz, c_yz,
    ]
    assert all(np.isfinite(feats))
    return feats


def _parse_wisdm_watch_modality(raw_text: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Parse raw WISDM watch sensor file into sorted `(ts_ns, xyz)` arrays per activity code."""
    by_act: dict[str, list[tuple[int, float, float, float]]] = collections.defaultdict(list)
    for ln in raw_text.splitlines():
        s = ln.strip().rstrip(";").strip()
        if not s:
            continue
        parts = s.split(",")
        if len(parts) != 6:
            continue
        act = parts[1].strip()
        try:
            ts = int(parts[2].strip())
            x = float(parts[3].strip())
            y = float(parts[4].strip())
            z = float(parts[5].strip())
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            by_act[act].append((ts, x, y, z))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for act, items in by_act.items():
        # Sort by monotonic timestamp and deduplicate identical timestamps
        items.sort(key=lambda t: t[0])
        dedup_ts: list[int] = []
        dedup_xyz: list[tuple[float, float, float]] = []
        last_t = None
        for t, x, y, z in items:
            if t != last_t:
                dedup_ts.append(t)
                dedup_xyz.append((x, y, z))
                last_t = t
        if len(dedup_ts) >= 400:
            out[act] = (np.asarray(dedup_ts, dtype=np.int64), np.asarray(dedup_xyz, dtype=np.float64))
    return out


def prepare_all(repo_root: Path) -> dict[str, Any]:
    raw_paths = {
        "wisdm_507_zip": repo_root / "datasets/external/uci_wisdm_507/wisdm_507.zip",
        "hydraulic_447_zip": repo_root / "datasets/external/uci_hydraulic_447/hydraulic_447.zip",
        "pems_sf_204_zip": repo_root / "datasets/external/uci_pems_sf_204/pems_sf_204.zip",
        "eld_grid_321_zip": repo_root / "datasets/external/uci_eld_grid_321/eld_grid_321.zip",
        "steel_energy_851_standby_zip": repo_root / "datasets/external/uci_steel_energy_851/steel_energy_851.zip",
    }
    verified_raw_hashes: dict[str, str] = {}
    for k, p in raw_paths.items():
        if not p.is_file():
            raise RuntimeError(f"Missing required external dataset archive: {p}")
        got = sha256_file(p)
        if got != EXPECTED_RAW_SHA256[k]:
            raise RuntimeError(f"Raw SHA-256 mismatch on {k}: {got} != {EXPECTED_RAW_SHA256[k]}")
        verified_raw_hashes[k] = got

    man_dir = repo_root / "rounds/round21/manifests"
    aud_dir = repo_root / "rounds/round21/audits"
    man_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. DS-EXT-UCI-WISDM-507 (51 human subjects: fit=13, cal=12, val=16, confirm=10)
    # =========================================================================
    all_subjects = list(range(1600, 1651))
    assert len(all_subjects) == 51
    rng_w = np.random.Generator(np.random.PCG64(2101507))
    perm_w = [all_subjects[int(i)] for i in rng_w.permutation(len(all_subjects))]
    w_fit_subj = sorted(perm_w[:13])
    w_cal_subj = sorted(perm_w[13:25])
    w_val_subj = sorted(perm_w[25:41])
    w_conf_subj = sorted(perm_w[41:51])
    assert len(w_fit_subj) == 13 and len(w_cal_subj) == 12 and len(w_val_subj) == 16 and len(w_conf_subj) == 10
    assert len(set(w_fit_subj) | set(w_cal_subj) | set(w_val_subj) | set(w_conf_subj)) == 51

    w_split_of = (
        {s: "fit" for s in w_fit_subj}
        | {s: "cal" for s in w_cal_subj}
        | {s: "val" for s in w_val_subj}
        | {s: "confirm_holdout" for s in w_conf_subj}
    )
    quartets_wisdm = {
        "wrist4": ["I", "K", "Q", "S"],   # chips, drinking, writing, folding (all 51/51 subjects)
        "action4": ["A", "G", "M", "R"],  # walking, teeth, kicking, clapping (all 51/51 subjects)
    }
    win_ns = 4_000_000_000   # 4.0 seconds
    step_ns = 8_000_000_000  # 4.0s window + 4.0s purged guard band = 8.0s stride (>=4.0s moat!)
    max_wins_per_act = 16

    wisdm_suites: dict[str, dict[str, list[dict[str, Any]]]] = {
        qk: {"fit": [], "cal": [], "val": []} for qk in quartets_wisdm
    }
    wisdm_conf_anchors: list[dict[str, Any]] = []

    with zipfile.ZipFile(raw_paths["wisdm_507_zip"], "r") as outer_z:
        inner_bytes = outer_z.read("wisdm-dataset.zip")
    inner_sha256 = sha256_bytes(inner_bytes)
    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as zf:
        for sid in all_subjects:
            sp = w_split_of[sid]
            pa_name = f"wisdm-dataset/raw/watch/accel/data_{sid}_accel_watch.txt"
            pg_name = f"wisdm-dataset/raw/watch/gyro/data_{sid}_gyro_watch.txt"
            ba = zf.read(pa_name)
            bg = zf.read(pg_name)
            if sp == "confirm_holdout":
                # ZERO float parsing on confirm_holdout!
                wisdm_conf_anchors.append(
                    {
                        "subject_id": sid,
                        "watch_accel_sha256": sha256_bytes(ba),
                        "watch_gyro_sha256": sha256_bytes(bg),
                    }
                )
                continue

            acc_map = _parse_wisdm_watch_modality(ba.decode("utf-8", errors="ignore"))
            gyr_map = _parse_wisdm_watch_modality(bg.decode("utf-8", errors="ignore"))

            for qk, acts4 in quartets_wisdm.items():
                for y_idx, act_code in enumerate(acts4):
                    if act_code not in acc_map or act_code not in gyr_map:
                        raise RuntimeError(f"Subject {sid} missing synchronized activity {act_code}")
                    ta, xa = acc_map[act_code]
                    tg, xg = gyr_map[act_code]
                    t_start = max(int(ta[0]), int(tg[0]))
                    t_end = min(int(ta[-1]), int(tg[-1]))
                    extracted: list[tuple[int, list[float], list[float]]] = []
                    cur_t = t_start
                    while cur_t + win_ns <= t_end and len(extracted) < max_wins_per_act:
                        ia0 = int(np.searchsorted(ta, cur_t, side="left"))
                        ia1 = int(np.searchsorted(ta, cur_t + win_ns, side="right"))
                        ig0 = int(np.searchsorted(tg, cur_t, side="left"))
                        ig1 = int(np.searchsorted(tg, cur_t + win_ns, side="right"))
                        if (ia1 - ia0) >= 50 and (ig1 - ig0) >= 50:
                            # Ensure no large internal dropout gap > 0.5s inside this 4.0s window
                            max_gap_a = int(np.max(np.diff(ta[ia0:ia1])))
                            max_gap_g = int(np.max(np.diff(tg[ig0:ig1])))
                            if max_gap_a <= 500_000_000 and max_gap_g <= 500_000_000:
                                fa = _extract_3axis_window_features(xa[ia0:ia1])
                                fg = _extract_3axis_window_features(xg[ig0:ig1])
                                extracted.append((cur_t, fa, fg))
                        cur_t += step_ns
                    if len(extracted) < 4:
                        raise RuntimeError(f"Subject {sid} activity {act_code} yielded only {len(extracted)} windows")
                    # Keep even count so early vs late bout half (`u_bout_half in {0, 1}`) is EXACT 50/50 balanced per (subject, class)!
                    n_even = (len(extracted) // 2) * 2
                    extracted = extracted[:n_even]
                    half_n = n_even // 2
                    for w_i, (t0_ns, fa, fg) in enumerate(extracted):
                        wisdm_suites[qk][sp].append(
                            {
                                "subject_id": sid,
                                "split": sp,
                                "quartet": qk,
                                "activity_code": act_code,
                                "y_class": y_idx,
                                "window_idx_in_bout": w_i,
                                "u_bout_half": int(w_i >= half_n),
                                "window_start_ns": t0_ns,
                                "tx_watch_accel_15d": fa,
                                "rx_watch_gyro_15d": fg,
                            }
                        )

    wisdm_dev_path = man_dir / "wisdm_507_dev.json"
    wisdm_conf_path = man_dir / "wisdm_507_confirm_holdout.json"
    wisdm_dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-WISDM-507",
                "raw_outer_zip_sha256": verified_raw_hashes["wisdm_507_zip"],
                "raw_inner_zip_sha256": inner_sha256,
                "subject_splits": {"fit": w_fit_subj, "cal": w_cal_subj, "val": w_val_subj},
                "window_ns": win_ns,
                "purged_guard_band_ns": step_ns - win_ns,
                "quartets": quartets_wisdm,
                "suites": wisdm_suites,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    wisdm_conf_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-WISDM-507",
                "split": "confirm_holdout",
                "status": "SEALED_NOT_RUN_ZERO_SENSOR_FLOATS_PARSED",
                "num_sealed_subjects": len(wisdm_conf_anchors),
                "sealed_subjects": wisdm_conf_anchors,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # 2. DS-EXT-UCI-HYDRAULIC-447 (36 full-factorial 40-cycle sweeps: 9/9/12/6)
    # =========================================================================
    with zipfile.ZipFile(raw_paths["hydraulic_447_zip"], "r") as zf:
        prof_lines = [ln.strip() for ln in zf.read("profile.txt").decode("utf-8").splitlines() if ln.strip()]
        assert len(prof_lines) == 2205
        prof = [tuple(int(float(x)) for x in ln.split()) for ln in prof_lines]

        # Identify the exact 36 full-factorial 4-Valve macro-sweeps (each 40 balanced cycles: 10 each of {73,80,90,100})
        raw_blocks: list[tuple[int, int, tuple[int, int, int]]] = []
        cur_k = (prof[0][0], prof[0][2], prof[0][3])
        s_idx = 0
        for i, r in enumerate(prof):
            k = (r[0], r[2], r[3])
            if k != cur_k:
                raw_blocks.append((s_idx, i, cur_k))
                cur_k = k
                s_idx = i
        raw_blocks.append((s_idx, len(prof), cur_k))

        sweeps_36: list[dict[str, Any]] = []
        for s_i, e_i, (cooler, pump, accum) in raw_blocks:
            v_cnt = collections.Counter(prof[c][1] for c in range(s_i, e_i))
            if set(v_cnt.keys()) == {73, 80, 90, 100} and all(v_cnt[v] >= 10 for v in (73, 80, 90, 100)):
                # Skip cycle s_i (pump transition cycle) and take exact first 10 cycles of each Valve state {73,80,90,100}
                chosen_cycles: list[int] = []
                taken_per_v: dict[int, int] = collections.Counter()
                for c in range(s_i + 1, e_i):
                    v_val = prof[c][1]
                    if taken_per_v[v_val] < 10:
                        chosen_cycles.append(c)
                        taken_per_v[v_val] += 1
                assert len(chosen_cycles) == 40 and all(taken_per_v[v] == 10 for v in (73, 80, 90, 100))
                sweeps_36.append(
                    {
                        "sweep_id": len(sweeps_36),
                        "cooler_pct": cooler,
                        "pump_leak": pump,
                        "accum_bar": accum,
                        "raw_block_range": [s_i, e_i - 1],
                        "balanced_40_cycles": chosen_cycles,
                    }
                )
        assert len(sweeps_36) == 36, f"Expected 36 full-factorial sweeps, got {len(sweeps_36)}"

        # Stratified split across the 3 Cooler states (12 sweeps each -> fit=3, cal=3, val=4, confirm=2 per Cooler state!)
        rng_h = np.random.Generator(np.random.PCG64(2101447))
        h_fit_sw, h_cal_sw, h_val_sw, h_conf_sw = [], [], [], []
        for cooler_val in (3, 20, 100):
            pool = [sw["sweep_id"] for sw in sweeps_36 if sw["cooler_pct"] == cooler_val]
            assert len(pool) == 12
            p_ord = [pool[int(i)] for i in rng_h.permutation(12)]
            h_fit_sw.extend(p_ord[:3])
            h_cal_sw.extend(p_ord[3:6])
            h_val_sw.extend(p_ord[6:10])
            h_conf_sw.extend(p_ord[10:12])
        h_fit_sw.sort()
        h_cal_sw.sort()
        h_val_sw.sort()
        h_conf_sw.sort()
        assert len(h_fit_sw) == 9 and len(h_cal_sw) == 9 and len(h_val_sw) == 12 and len(h_conf_sw) == 6
        assert len(set(h_fit_sw) | set(h_cal_sw) | set(h_val_sw) | set(h_conf_sw)) == 36

        h_split_of_sweep = (
            {s: "fit" for s in h_fit_sw}
            | {s: "cal" for s in h_cal_sw}
            | {s: "val" for s in h_val_sw}
            | {s: "confirm_holdout" for s in h_conf_sw}
        )
        dev_cycle_to_sweep: dict[int, tuple[int, str]] = {}
        for sw in sweeps_36:
            sp = h_split_of_sweep[sw["sweep_id"]]
            if sp != "confirm_holdout":
                for c in sw["balanced_40_cycles"]:
                    assert c not in dev_cycle_to_sweep
                    dev_cycle_to_sweep[c] = (sw["sweep_id"], sp)
        assert len(dev_cycle_to_sweep) == 30 * 40  # 1,200 dev cycles; 240 holdout cycles NEVER parsed!

        def _summarize_sensor_file(member_name: str) -> dict[int, list[float]]:
            """Parse ONLY non-holdout cycle rows into 4 physical cycle statistics: mean, std, iqr, early_step_delta."""
            res: dict[int, list[float]] = {}
            with zf.open(member_name) as sf:
                for c_idx, raw_b in enumerate(sf):
                    if c_idx not in dev_cycle_to_sweep:
                        continue  # Confirm_holdout & transition cycles skipped at raw byte level!
                    arr = np.fromstring(raw_b.decode("ascii"), dtype=np.float64, sep="\t")
                    assert arr.size >= 60 and np.all(np.isfinite(arr))
                    k_early = max(6, arr.size // 10)
                    early_delta = float(np.mean(arr[k_early : 2 * k_early]) - np.mean(arr[:k_early]))
                    q75, q25 = np.percentile(arr, [75.0, 25.0])
                    res[c_idx] = [float(np.mean(arr)), float(np.std(arr)), float(q75 - q25), early_delta]
            assert len(res) == len(dev_cycle_to_sweep)
            return res

        tx_sensors = ["PS1.txt", "PS2.txt", "PS3.txt", "EPS1.txt", "CE.txt", "CP.txt"]
        rx_sensors = ["FS1.txt", "FS2.txt", "VS1.txt", "SE.txt", "TS1.txt", "TS2.txt", "TS3.txt", "TS4.txt"]
        tx_maps = {sn: _summarize_sensor_file(sn) for sn in tx_sensors}
        rx_maps = {sn: _summarize_sensor_file(sn) for sn in rx_sensors}

        valve_to_y = {73: 0, 80: 1, 90: 2, 100: 3}
        hyd_splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": []}
        for sw in sweeps_36:
            sid = sw["sweep_id"]
            sp = h_split_of_sweep[sid]
            if sp == "confirm_holdout":
                continue
            for c_idx in sw["balanced_40_cycles"]:
                tx_vec: list[float] = []
                for sn in tx_sensors:
                    tx_vec.extend(tx_maps[sn][c_idx])
                rx_vec: list[float] = []
                for sn in rx_sensors:
                    rx_vec.extend(rx_maps[sn][c_idx])
                cooler_pct = sw["cooler_pct"]
                accum_bar = sw["accum_bar"]
                pump_leak = sw["pump_leak"]
                hyd_splits[sp].append(
                    {
                        "cycle_id": c_idx,
                        "sweep_id": sid,
                        "split": sp,
                        "y_valve_class": valve_to_y[prof[c_idx][1]],
                        "valve_pct": prof[c_idx][1],
                        "cooler_pct": cooler_pct,
                        "pump_leak": pump_leak,
                        "accum_bar": accum_bar,
                        "u_cooler_severe": int(cooler_pct == 3),
                        "u_accum_low": int(accum_bar in (90, 100)),
                        "stable_flag": prof[c_idx][4],
                        "tx_upstream_24d": tx_vec,
                        "rx_downstream_32d": rx_vec,
                    }
                )

        hyd_conf_anchors = [
            {
                "sweep_id": sw["sweep_id"],
                "cooler_pct": sw["cooler_pct"],
                "pump_leak": sw["pump_leak"],
                "accum_bar": sw["accum_bar"],
                "sealed_cycle_ids": sw["balanced_40_cycles"],
                "profile_lines_sha256": sha256_bytes(
                    "\n".join(prof_lines[c] for c in sw["balanced_40_cycles"]).encode("utf-8")
                ),
            }
            for sw in sweeps_36
            if h_split_of_sweep[sw["sweep_id"]] == "confirm_holdout"
        ]

    hyd_dev_path = man_dir / "hydraulic_447_dev.json"
    hyd_conf_path = man_dir / "hydraulic_447_confirm_holdout.json"
    hyd_dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-HYDRAULIC-447",
                "raw_zip_sha256": verified_raw_hashes["hydraulic_447_zip"],
                "tx_sensors": tx_sensors,
                "rx_sensors": rx_sensors,
                "sweep_splits": {"fit": h_fit_sw, "cal": h_cal_sw, "val": h_val_sw},
                "exact_zero_mi_valve_vs_cooler_bits": 0.0,
                "fit": hyd_splits["fit"],
                "cal": hyd_splits["cal"],
                "val": hyd_splits["val"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hyd_conf_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-HYDRAULIC-447",
                "split": "confirm_holdout",
                "status": "SEALED_NOT_RUN_ZERO_SENSOR_FLOATS_PARSED",
                "num_sealed_sweeps": len(hyd_conf_anchors),
                "num_sealed_cycles": 240,
                "sealed_sweeps": hyd_conf_anchors,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # 3. DS-EXT-UCI-PEMS-SF-204 (963 real freeway sensors x 440 calendar days)
    # =========================================================================
    with zipfile.ZipFile(raw_paths["pems_sf_204_zip"], "r") as zf:
        randperm = [int(x) for x in zf.read("randperm").decode("ascii").strip().strip("[]").split()]
        tr_labels = [int(x) for x in zf.read("PEMS_trainlabels").decode("ascii").strip().strip("[]").split()]
        te_labels = [int(x) for x in zf.read("PEMS_testlabels").decode("ascii").strip().strip("[]").split()]
        stations = [int(x) for x in zf.read("stations_list").decode("ascii").strip().strip("[]").split()]
        assert len(randperm) == 440 and sorted(randperm) == list(range(1, 441))
        assert len(tr_labels) == 267 and len(te_labels) == 173 and len(stations) == 963

        def _pems_split_for_cal_day(cday: int) -> str:
            if 1 <= cday <= 100:
                return "fit"
            if 111 <= cday <= 190:
                return "cal"
            if 201 <= cday <= 328:
                return "val"
            if 341 <= cday <= 440:
                return "confirm_holdout"
            return "purged_moat"

        pems_day_records: dict[int, dict[str, Any]] = {}
        pems_conf_anchors: list[dict[str, Any]] = []

        for member_name, offset, lbls in [("PEMS_train", 0, tr_labels), ("PEMS_test", 267, te_labels)]:
            with zf.open(member_name) as mf:
                for line_i, raw_b in enumerate(mf):
                    if not raw_b.strip():
                        continue
                    cday = randperm[offset + line_i]
                    dow = lbls[line_i]
                    sp = _pems_split_for_cal_day(cday)
                    if sp == "purged_moat":
                        continue
                    if sp == "confirm_holdout":
                        # ZERO float parsing on confirm_holdout days!
                        pems_conf_anchors.append(
                            {
                                "calendar_day": cday,
                                "day_of_week": dow,
                                "archive_member": member_name,
                                "line_index": line_i,
                                "raw_line_sha256": sha256_bytes(raw_b),
                            }
                        )
                        continue
                    body = raw_b.decode("ascii").strip().lstrip("[").rstrip("]")
                    s_rows = body.split(";")
                    assert len(s_rows) == 963
                    mat = np.array([np.fromstring(sr, dtype=np.float64, sep=" ") for sr in s_rows], dtype=np.float64)
                    assert mat.shape == (963, 144) and np.all(np.isfinite(mat))
                    # Extract 23 non-overlapping 1-hour traffic occupancy ramp events per day:
                    # slot k in 0..22 compares 30-min mean occupancy at [6k+3..6k+6] minus [6k..6k+3] across all 963 sensors!
                    events_23_signs: list[tuple[float, str, int, list[int]]] = []
                    for ev_k in range(23):
                        t0 = 6 * ev_k
                        pre = np.mean(mat[:, t0 : t0 + 3], axis=1)
                        post = np.mean(mat[:, t0 + 3 : t0 + 6], axis=1)
                        delta = post - pre
                        # Deterministic non-zero sign (+1 if delta >= 0 else -1)
                        signs = np.where(delta >= 0.0, 1, -1).astype(np.int8)
                        coherence = abs(float(np.mean(signs)))
                        events_23_signs.append((coherence, f"D{cday:03d}_H{ev_k:02d}", ev_k, signs.tolist()))
                    # Keep top-8 highest-coherence network-wide traffic wave events on this day
                    # (sorted chronologically after top-8 wave selection, using zero labels or Polarity s_i!)
                    events_23_signs.sort(key=lambda t: (t[0], -t[2]), reverse=True)
                    top8 = sorted(events_23_signs[:8], key=lambda t: t[2])
                    pems_day_records[cday] = {
                        "calendar_day": cday,
                        "day_of_week": dow,
                        "split": sp,
                        "events": [
                            {
                                "event_id": ev_id,
                                "hour_slot": ev_k,
                                "network_coherence": coh,
                                "empirical_minority_disagreement": 0.5 * (1.0 - coh),
                                "sensor_signs_pm1_bitpack_hex": np.packbits((np.asarray(sgn, dtype=np.int8) > 0).astype(np.uint8)).tobytes().hex(),
                            }
                            for coh, ev_id, ev_k, sgn in top8
                        ],
                    }

    pems_fit_days = sorted(d for d, r in pems_day_records.items() if r["split"] == "fit")
    pems_cal_days = sorted(d for d, r in pems_day_records.items() if r["split"] == "cal")
    pems_val_days = sorted(d for d, r in pems_day_records.items() if r["split"] == "val")
    pems_conf_anchors.sort(key=lambda x: x["calendar_day"])
    pems_conf_days = [x["calendar_day"] for x in pems_conf_anchors]
    assert len(pems_fit_days) == 100 and len(pems_cal_days) == 80 and len(pems_val_days) == 128 and len(pems_conf_days) == 100
    assert min(pems_cal_days) - max(pems_fit_days) == 11  # 10 empty calendar days 101..110
    assert min(pems_val_days) - max(pems_cal_days) == 11  # 10 empty calendar days 191..200
    assert min(pems_conf_days) - max(pems_val_days) == 13  # 12 empty calendar days 329..340

    pems_dev_path = man_dir / "pems_sf_204_dev.json"
    pems_conf_path = man_dir / "pems_sf_204_confirm_holdout.json"
    pems_dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-PEMS-SF-204",
                "raw_zip_sha256": verified_raw_hashes["pems_sf_204_zip"],
                "num_sensors": 963,
                "station_ids": stations,
                "purged_moat_days": {"fit_to_cal": 10, "cal_to_val": 10, "val_to_confirm": 12},
                "day_counts": {"fit": 100, "cal": 80, "val": 128},
                "cal_4day_cohorts": 20,
                "val_4day_cohorts": 32,
                "fit_days": [pems_day_records[d] for d in pems_fit_days],
                "cal_days": [pems_day_records[d] for d in pems_cal_days],
                "val_days": [pems_day_records[d] for d in pems_val_days],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pems_conf_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-PEMS-SF-204",
                "split": "confirm_holdout",
                "status": "SEALED_NOT_RUN_ZERO_SENSOR_FLOATS_PARSED",
                "num_sealed_days": len(pems_conf_anchors),
                "sealed_days": pems_conf_anchors,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # 4. DS-EXT-UCI-ELD-GRID-321 (Portuguese Smart-Grid 2013-2014: 730 days x 96)
    # =========================================================================
    def _eld_split_for_day(d_idx: int) -> str:
        if 0 <= d_idx < 150:
            return "fit"
        if 164 <= d_idx < 284:
            return "cal"
        if 298 <= d_idx < 490:
            return "val"
        if 504 <= d_idx < 730:
            return "confirm_holdout"
        return "purged_moat"

    eld_fit_raw_days: list[tuple[int, str, np.ndarray]] = []
    eld_cal_raw_days: list[tuple[int, str, np.ndarray]] = []
    eld_val_raw_days: list[tuple[int, str, np.ndarray]] = []
    eld_conf_anchors: list[dict[str, Any]] = []

    with zipfile.ZipFile(raw_paths["eld_grid_321_zip"], "r") as zf:
        with zf.open("LD2011_2014.txt") as ef:
            hdr_cols = [c.strip('"') for c in ef.readline().decode("ascii").strip().split(";")[1:]]
            assert len(hdr_cols) == 370
            # Skip 2011-2012 (`70,176` rows = 731 days x 96 steps)
            for _ in range(70176):
                _ = ef.readline()
            for day_idx in range(730):
                day_lines = [ef.readline() for _ in range(96)]
                assert len(day_lines) == 96 and all(len(x) > 10 for x in day_lines)
                sp = _eld_split_for_day(day_idx)
                first_ts = day_lines[0][:22].decode("ascii", errors="ignore").split(";")[0].strip('"')
                if sp == "purged_moat":
                    continue
                if sp == "confirm_holdout":
                    # ZERO meter float parsing on confirm_holdout!
                    h_day = hashlib.sha256()
                    for lb in day_lines:
                        h_day.update(lb)
                    eld_conf_anchors.append(
                        {
                            "day_index_2013_2014": day_idx,
                            "first_timestamp": first_ts,
                            "raw_96lines_sha256": h_day.hexdigest(),
                        }
                    )
                    continue
                mat96 = np.empty((96, 370), dtype=np.float64)
                for r_i, lb in enumerate(day_lines):
                    s = lb.decode("ascii").strip().replace(",", ".")
                    first_semi = s.index(";")
                    mat96[r_i] = np.fromstring(s[first_semi + 1 :], dtype=np.float64, sep=";")
                if sp == "fit":
                    eld_fit_raw_days.append((day_idx, first_ts, mat96))
                elif sp == "cal":
                    eld_cal_raw_days.append((day_idx, first_ts, mat96))
                elif sp == "val":
                    eld_val_raw_days.append((day_idx, first_ts, mat96))

    assert len(eld_fit_raw_days) == 150 and len(eld_cal_raw_days) == 120
    assert len(eld_val_raw_days) == 192 and len(eld_conf_anchors) == 226

    # Select continuously active smart meters STRICTLY using `fit` days ONLY (`0` lookahead into cal/val/holdout!)
    fit_stack = np.concatenate([m for _, _, m in eld_fit_raw_days], axis=0)  # (14400, 370)
    active_meter_idx = [
        int(j)
        for j in range(370)
        if float(np.mean(fit_stack[:, j] > 0.0)) >= 0.98 and float(np.std(fit_stack[:, j])) >= 1.0
    ]
    assert len(active_meter_idx) >= 250, f"Too few active meters on fit: {len(active_meter_idx)}"
    active_meter_names = [hdr_cols[j] for j in active_meter_idx]

    def _encode_eld_days(raw_list: list[tuple[int, str, np.ndarray]], sp: str) -> list[dict[str, Any]]:
        out_days: list[dict[str, Any]] = []
        for d_idx, first_ts, mat96 in raw_list:
            m_act = mat96[:, active_meter_idx]  # (96, N_act)
            # 12 non-overlapping 2-hour load ramp blocks per day (comparing second hour [8k+4..8k+8] minus first hour [8k..8k+4])
            ev_12: list[tuple[float, str, int, list[int]]] = []
            for blk_k in range(12):
                t0 = 8 * blk_k
                pre = np.mean(m_act[t0 : t0 + 4, :], axis=0)
                post = np.mean(m_act[t0 + 4 : t0 + 8, :], axis=0)
                delta = post - pre
                signs = np.where(delta >= 0.0, 1, -1).astype(np.int8)
                coh = abs(float(np.mean(signs)))
                ev_12.append((coh, f"ELD_D{d_idx:03d}_B{blk_k:02d}", blk_k, signs.tolist()))
            ev_12.sort(key=lambda t: (t[0], -t[2]), reverse=True)
            top6 = sorted(ev_12[:6], key=lambda t: t[2])
            out_days.append(
                {
                    "day_index_2013_2014": d_idx,
                    "first_timestamp": first_ts,
                    "split": sp,
                    "events": [
                        {
                            "event_id": ev_id,
                            "block_2h": blk_k,
                            "network_coherence": coh,
                            "empirical_minority_disagreement": 0.5 * (1.0 - coh),
                            "meter_signs_pm1_bitpack_hex": np.packbits((np.asarray(sgn, dtype=np.int8) > 0).astype(np.uint8)).tobytes().hex(),
                        }
                        for coh, ev_id, blk_k, sgn in top6
                    ],
                }
            )
        return out_days

    eld_fit_enc = _encode_eld_days(eld_fit_raw_days, "fit")
    eld_cal_enc = _encode_eld_days(eld_cal_raw_days, "cal")
    eld_val_enc = _encode_eld_days(eld_val_raw_days, "val")

    eld_dev_path = man_dir / "eld_grid_321_dev.json"
    eld_conf_path = man_dir / "eld_grid_321_confirm_holdout.json"
    eld_dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-ELD-GRID-321",
                "raw_zip_sha256": verified_raw_hashes["eld_grid_321_zip"],
                "num_active_meters_selected_on_fit_only": len(active_meter_idx),
                "active_meter_indices": active_meter_idx,
                "active_meter_names": active_meter_names,
                "purged_moat_days": {"fit_to_cal": 14, "cal_to_val": 14, "val_to_confirm": 14},
                "day_counts": {"fit": 150, "cal": 120, "val": 192},
                "cal_6day_cohorts": 20,
                "val_6day_cohorts": 32,
                "fit_days": eld_fit_enc,
                "cal_days": eld_cal_enc,
                "val_days": eld_val_enc,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    eld_conf_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-ELD-GRID-321",
                "split": "confirm_holdout",
                "status": "SEALED_NOT_RUN_ZERO_METER_FLOATS_PARSED",
                "num_sealed_days": len(eld_conf_anchors),
                "sealed_days": eld_conf_anchors,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # Build cryptographic zero-overlap verification report (committed to Git)
    # =========================================================================
    eld_fit_ids = [d["day_index_2013_2014"] for d in eld_fit_enc]
    eld_cal_ids = [d["day_index_2013_2014"] for d in eld_cal_enc]
    eld_val_ids = [d["day_index_2013_2014"] for d in eld_val_enc]
    eld_conf_ids = [d["day_index_2013_2014"] for d in eld_conf_anchors]

    def _pair_intersections(a: list[int], b: list[int], c: list[int], d: list[int]) -> dict[str, int]:
        return {
            "fit_cal": len(set(a) & set(b)),
            "fit_val": len(set(a) & set(c)),
            "fit_confirm": len(set(a) & set(d)),
            "cal_val": len(set(b) & set(c)),
            "cal_confirm": len(set(b) & set(d)),
            "val_confirm": len(set(c) & set(d)),
        }

    report = {
        "round": "round21",
        "verification_status": "ALL_FOUR_ACTIVE_DATASETS_STRICT_ZERO_OVERLAP_AND_ZERO_HOLDOUT_FLOAT_PARSING_VERIFIED",
        "verified_raw_file_sha256": verified_raw_hashes,
        "datasets": {
            "DS-EXT-UCI-WISDM-507": {
                "independent_unit": "unique_human_participant_subject_id",
                "total_units": 51,
                "split_unit_counts": {"fit": 13, "cal": 12, "val": 16, "confirm_holdout": 10},
                "window_counts_wrist4": {sp: len(wisdm_suites["wrist4"][sp]) for sp in ("fit", "cal", "val")},
                "window_counts_action4": {sp: len(wisdm_suites["action4"][sp]) for sp in ("fit", "cal", "val")},
                "intra_bout_purged_guard_band_seconds": 4.0,
                "pairwise_id_intersections": _pair_intersections(w_fit_subj, w_cal_subj, w_val_subj, w_conf_subj),
                "confirm_holdout_float_rows_parsed": 0,
                "dev_manifest_sha256": sha256_file(wisdm_dev_path),
                "confirm_holdout_manifest_sha256": sha256_file(wisdm_conf_path),
            },
            "DS-EXT-UCI-HYDRAULIC-447": {
                "independent_unit": "full_factorial_40cycle_hydraulic_macro_sweep_id",
                "total_units": 36,
                "split_unit_counts": {"fit": 9, "cal": 9, "val": 12, "confirm_holdout": 6},
                "cycle_counts": {"fit": 360, "cal": 360, "val": 480, "confirm_holdout_sealed": 240},
                "exact_zero_mi_valve_vs_cooler_bits": 0.0,
                "pairwise_id_intersections": _pair_intersections(h_fit_sw, h_cal_sw, h_val_sw, h_conf_sw),
                "confirm_holdout_float_rows_parsed": 0,
                "dev_manifest_sha256": sha256_file(hyd_dev_path),
                "confirm_holdout_manifest_sha256": sha256_file(hyd_conf_path),
            },
            "DS-EXT-UCI-PEMS-SF-204": {
                "independent_unit": "chronological_calendar_day_and_4day_963sensor_graph_cohort",
                "num_physical_sensors": 963,
                "total_calendar_days": 440,
                "purged_moat_days": {"fit_to_cal": 10, "cal_to_val": 10, "val_to_confirm": 12},
                "split_day_counts": {"fit": 100, "cal": 80, "val": 128, "confirm_holdout": 100},
                "cal_4day_cohorts": 20,
                "val_4day_cohorts": 32,
                "pairwise_id_intersections": _pair_intersections(pems_fit_days, pems_cal_days, pems_val_days, pems_conf_days),
                "confirm_holdout_float_rows_parsed": 0,
                "dev_manifest_sha256": sha256_file(pems_dev_path),
                "confirm_holdout_manifest_sha256": sha256_file(pems_conf_path),
            },
            "DS-EXT-UCI-ELD-GRID-321": {
                "independent_unit": "chronological_calendar_day_and_6day_smartgrid_graph_cohort",
                "num_active_physical_meters_fit_selected": len(active_meter_idx),
                "total_2013_2014_calendar_days": 730,
                "purged_moat_days": {"fit_to_cal": 14, "cal_to_val": 14, "val_to_confirm": 14},
                "split_day_counts": {"fit": 150, "cal": 120, "val": 192, "confirm_holdout": 226},
                "cal_6day_cohorts": 20,
                "val_6day_cohorts": 32,
                "pairwise_id_intersections": _pair_intersections(eld_fit_ids, eld_cal_ids, eld_val_ids, eld_conf_ids),
                "confirm_holdout_float_rows_parsed": 0,
                "dev_manifest_sha256": sha256_file(eld_dev_path),
                "confirm_holdout_manifest_sha256": sha256_file(eld_conf_path),
            },
        },
        "untouched_standby_archives": {
            "DS-EXT-UCI-STEEL-ENERGY-851": {
                "raw_zip_sha256": verified_raw_hashes["steel_energy_851_standby_zip"],
                "status": "DOWNLOADED_STANDBY_NEVER_EVALUATED_ALL_35040_RECORDS_UNTOUCHED",
            }
        },
    }
    total_pairs_checked = 0
    for ds_k, ds_v in report["datasets"].items():
        pi = ds_v["pairwise_id_intersections"]
        total_pairs_checked += len(pi)
        assert all(v == 0 for v in pi.values()), f"Non-zero split overlap in {ds_k}: {pi}"
    report["total_pairwise_split_intersections_checked"] = total_pairs_checked
    assert total_pairs_checked == 24

    rep_path = aud_dir / "R21_split_verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def verify_only(repo_root: Path) -> None:
    rep_path = repo_root / "rounds/round21/audits/R21_split_verification_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    man_dir = repo_root / "rounds/round21/manifests"
    checks = [
        ("DS-EXT-UCI-WISDM-507", "wisdm_507_dev.json", "wisdm_507_confirm_holdout.json"),
        ("DS-EXT-UCI-HYDRAULIC-447", "hydraulic_447_dev.json", "hydraulic_447_confirm_holdout.json"),
        ("DS-EXT-UCI-PEMS-SF-204", "pems_sf_204_dev.json", "pems_sf_204_confirm_holdout.json"),
        ("DS-EXT-UCI-ELD-GRID-321", "eld_grid_321_dev.json", "eld_grid_321_confirm_holdout.json"),
    ]
    for ds_id, dev_fn, conf_fn in checks:
        info = rep["datasets"][ds_id]
        assert all(v == 0 for v in info["pairwise_id_intersections"].values()), f"Overlap in {ds_id}"
        assert info["confirm_holdout_float_rows_parsed"] == 0
        assert sha256_file(man_dir / dev_fn) == info["dev_manifest_sha256"], f"Dev SHA mismatch {ds_id}"
        assert sha256_file(man_dir / conf_fn) == info["confirm_holdout_manifest_sha256"], f"Conf SHA mismatch {ds_id}"
    print("R21_SPLIT_VERIFICATION_REPORT_EXACT_MATCH_OK:", sha256_file(rep_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify Round 21 zero-overlap datasets")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve() if args.repo_root is not None else Path(__file__).resolve().parents[1]
    if args.verify_only:
        verify_only(repo_root)
    else:
        rep = prepare_all(repo_root)
        print(json.dumps({k: v.get("split_unit_counts", v.get("split_day_counts")) for k, v in rep["datasets"].items()}, indent=2))
        verify_only(repo_root)


if __name__ == "__main__":
    main()
