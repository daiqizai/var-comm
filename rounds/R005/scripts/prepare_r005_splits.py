#!/usr/bin/env python3
"""Prepare physically isolated, zero-overlap Dev/Holdout splits and public certificates for Round R005."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def family_key_for_schema(filename: str) -> str:
    """Group related JSON Schema filenames into a single upstream tool/project family."""
    stem = Path(filename).name.lower()
    if stem.endswith(".schema.json"):
        stem = stem[: -len(".schema.json")]
    elif stem.endswith(".json"):
        stem = stem[: -len(".json")]
    # Strip trailing version / draft suffixes so e.g. docker-compose-v2 & v3 stay in one family
    stem = re.sub(r"([._-]v?\d+(\.\d+)*)+$", "", stem)
    stem = re.sub(r"([._-]draft[._-]?\d+)+$", "", stem)
    prefix = re.split(r"[-_.]", stem)[0]
    # Group known multi-file ecosystems by root prefix if >= 4 chars
    if len(prefix) >= 4:
        return prefix
    return stem


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_cell_latlon(cell: str) -> tuple[float, float]:
    # e.g. n37w113 -> center of 1x1 deg cell (36.5, -112.5)
    m = re.match(r"^([ns])(\d+)([ew])(\d+)$", cell.lower())
    assert m, f"Invalid cell {cell}"
    lat = float(m.group(2)) * (1.0 if m.group(1) == "n" else -1.0) - 0.5
    lon = float(m.group(4)) * (1.0 if m.group(3) == "e" else -1.0) + 0.5
    return lat, lon


def prepare_exp1_schemastore(ddir: Path, dev_dir: Path, ho_dir: Path, wt_r005: Path) -> dict:
    repo = ddir / "exp1_schema" / "schemastore"
    # Walk commit log with --raw --no-abbrev so Git outputs exact 40-char blob OIDs directly from local trees!
    log_out = subprocess.check_output(
        ["git", "-C", str(repo), "log", "--reverse", "--raw", "--no-abbrev", "--pretty=format:COMMIT:%H", "--", "src/schemas/json/*.json"],
        text=True,
    )
    file_vers: dict[str, list[tuple[str, str]]] = defaultdict(list)  # path -> [(commit, blob_oid)]
    cur_commit = None
    for line in log_out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("COMMIT:"):
            cur_commit = line.split(":", 1)[1]
        elif cur_commit and line.startswith(":"):
            meta_part, path_part = line.split("\t", 1)
            fields = meta_part.split()
            status = fields[4]
            new_oid = fields[3]
            if status.startswith(("A", "M")) and path_part.startswith("src/schemas/json/") and path_part.endswith(".json"):
                if len(new_oid) == 40 and set(new_oid) != {"0"}:
                    if not file_vers[path_part] or file_vers[path_part][-1][1] != new_oid:
                        file_vers[path_part].append((cur_commit, new_oid))

    multi_files = {f: cs for f, cs in file_vers.items() if len(cs) >= 2}
    by_fam: dict[str, list[str]] = defaultdict(list)
    for f in sorted(multi_files):
        by_fam[family_key_for_schema(f)].append(f)

    fams_sorted = sorted(by_fam.keys(), key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    chosen_specs = []
    oid_set = set()
    for fam in fams_sorted:
        files = sorted(by_fam[fam], key=lambda f: (-len(multi_files[f]), f))[:2]
        for f in files:
            cs = multi_files[f]
            pairs_idx = []
            for idx in range(max(0, len(cs) - 4), len(cs) - 1):
                pairs_idx.append((cs[idx][0], cs[idx][1], cs[idx + 1][0], cs[idx + 1][1], "adjacent"))
            if len(cs) >= 4:
                pairs_idx.append((cs[0][0], cs[0][1], cs[-1][0], cs[-1][1], "span_release"))
            for c0, o0, c1, o1, kind in pairs_idx:
                chosen_specs.append((fam, f, c0, o0, c1, o1, kind))
                oid_set.add(o0)
                oid_set.add(o1)
        if len(chosen_specs) >= 420:
            break

    # Fetch any missing blob OIDs in ONE single git packfile (0 network calls if already cached!)
    oid_list = sorted(oid_set)
    chk_p = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check"],
        input=("\n".join(oid_list) + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    missing_oids = [ln.split()[0] for ln in chk_p.stdout.decode("utf-8").splitlines() if ln.endswith("missing")]
    if missing_oids:
        print(f"Batch-fetching {len(missing_oids)} SchemaStore blobs in ONE packfile...")
        subprocess.run(
            ["git", "-C", str(repo), "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin", "--stdin", "--no-tags", "--no-write-fetch-head"],
            input=("\n".join(missing_oids) + "\n").encode("utf-8"),
            check=True,
        )

    proc = subprocess.Popen(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(("\n".join(oid_list) + "\n").encode("utf-8"))
    proc.stdin.close()

    blobs: dict[str, dict] = {}
    for oid in oid_list:
        hdr = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if hdr.endswith("missing"):
            continue
        parts = hdr.split()
        size = int(parts[2])
        raw = proc.stdout.read(size)
        proc.stdout.read(1)
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict) and len(raw) <= 200_000:
                blobs[oid] = {"raw_len": len(raw), "obj": parsed, "canon": json.dumps(parsed, sort_keys=True, separators=(",", ":"))}
        except Exception:
            continue
    proc.wait()

    valid_pairs = []
    seen_pair_keys = set()
    for fam, f, c0, o0, c1, o1, kind in chosen_specs:
        b0 = blobs.get(o0)
        b1 = blobs.get(o1)
        if not b0 or not b1:
            continue
        if b0["canon"] == b1["canon"]:
            continue  # exclude pure whitespace/formatting/comment-free no-op commits
        pk = (f, sha256_bytes(b0["canon"].encode()), sha256_bytes(b1["canon"].encode()))
        if pk in seen_pair_keys:
            continue
        seen_pair_keys.add(pk)
        valid_pairs.append({
            "pair_id": f"{Path(f).stem}_{c0[:7]}_{c1[:7]}_{kind}",
            "family_id": fam,
            "schema_path": f,
            "commit_old": c0,
            "commit_new": c1,
            "pair_kind": kind,
            "canon_bytes_old": len(b0["canon"].encode("utf-8")),
            "canon_bytes_new": len(b1["canon"].encode("utf-8")),
            "sha256_old": pk[1],
            "sha256_new": pk[2],
            "schema_old": b0["obj"],
            "schema_new": b1["obj"],
        })

    fams_valid = sorted({p["family_id"] for p in valid_pairs}, key=lambda k: hashlib.sha256(("R005_EXP1_" + k).encode()).hexdigest())
    n_dev_fam = int(round(0.6 * len(fams_valid)))
    dev_fams = set(fams_valid[:n_dev_fam])
    ho_fams = set(fams_valid[n_dev_fam:])
    assert len(dev_fams & ho_fams) == 0

    dev_pairs = [p for p in valid_pairs if p["family_id"] in dev_fams]
    ho_pairs = [p for p in valid_pairs if p["family_id"] in ho_fams]

    dev_path = dev_dir / "exp1_schemastore_dev_pairs.jsonl"
    ho_path = ho_dir / "exp1_schemastore_holdout_pairs.jsonl"
    with open(dev_path, "w") as f:
        for r in dev_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(ho_path, "w") as f:
        for r in ho_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cert = {
        "experiment": "R005-EXP1",
        "dataset": "SchemaStore-Git-History + JSON-Schema-Test-Suite",
        "independent_unit": "upstream_schema_family_id",
        "dev_families": len(dev_fams),
        "holdout_families": len(ho_fams),
        "family_overlap": len(dev_fams & ho_fams),
        "dev_pairs": len(dev_pairs),
        "holdout_pairs": len(ho_pairs),
        "dev_adjacent_pairs": sum(1 for p in dev_pairs if p["pair_kind"] == "adjacent"),
        "dev_span_pairs": sum(1 for p in dev_pairs if p["pair_kind"] == "span_release"),
        "holdout_adjacent_pairs": sum(1 for p in ho_pairs if p["pair_kind"] == "adjacent"),
        "holdout_span_pairs": sum(1 for p in ho_pairs if p["pair_kind"] == "span_release"),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r005 / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp2_usgs_dem(ddir: Path, dev_dir: Path, ho_dir: Path, wt_r005: Path) -> dict:
    meta = json.loads((ddir / "exp2_usgs_dem" / "usgs_3dep_24regions_meta.json").read_text())
    assert len(meta) == 24, len(meta)
    # Greedy max-separation split or west/east alternating cluster Check: ensure min cross-split distance >= 120 km!
    # Sort by longitude and assign contiguous geographic macro-clusters separated by >150 km buffer, or check pairwise distances
    enriched = []
    for m in meta:
        lat, lon = parse_cell_latlon(m["cell"])
        enriched.append({**m, "lat": lat, "lon": lon, "npy_file": f"USGS_13_{m['cell']}_{m['region_name']}_512.npy"})

    # Partition via spectral/greedy max-margin clustering so closest dev-holdout pair is maximized
    # Check candidate partitions across deterministic seeds to maximize min cross-split haversine distance
    best_min_km = -1.0
    best_dev, best_ho = [], []
    # Group nearby cells (< 220 km) into connected components first so nearby cells NEVER split across dev/holdout!
    n = len(enriched)
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(enriched[i]["lat"], enriched[i]["lon"], enriched[j]["lat"], enriched[j]["lon"])
            if d < 250.0:
                adj[i][j] = adj[j][i] = True
    visited = [False] * n
    comps = []
    for i in range(n):
        if not visited[i]:
            comp = []
            q = [i]
            visited[i] = True
            while q:
                u = q.pop()
                comp.append(u)
                for v in range(n):
                    if adj[u][v] and not visited[v]:
                        visited[v] = True
                        q.append(v)
            comps.append(comp)

    # Pack connected geographic components into 12 dev vs 12 holdout
    rng = np.random.default_rng(20261228)
    for _ in range(2000):
        perm = list(range(len(comps)))
        rng.shuffle(perm)
        d_idx = []
        h_idx = []
        for cid in perm:
            if len(d_idx) + len(comps[cid]) <= 12:
                d_idx.extend(comps[cid])
            else:
                h_idx.extend(comps[cid])
        if len(d_idx) != 12 or len(h_idx) != 12:
            continue
        min_km = min(
            haversine_km(enriched[i]["lat"], enriched[i]["lon"], enriched[j]["lat"], enriched[j]["lon"])
            for i in d_idx for j in h_idx
        )
        if min_km > best_min_km:
            best_min_km = min_km
            best_dev = [enriched[i] for i in sorted(d_idx)]
            best_ho = [enriched[j] for j in sorted(h_idx)]

    assert len(best_dev) == 12 and len(best_ho) == 12
    dev_cells = {x["cell"] for x in best_dev}
    ho_cells = {x["cell"] for x in best_ho}
    dev_shas = {x["sha256"] for x in best_dev}
    ho_shas = {x["sha256"] for x in best_ho}
    assert len(dev_cells & ho_cells) == 0 and len(dev_shas & ho_shas) == 0
    assert best_min_km >= 250.0, best_min_km

    # Define non-overlapping buffered 128x128 sub-tiles within each 512x512 region:
    # 4 tiles at (32,32), (32,320), (320,32), (320,320) -> 160-pixel (~1.6 km) internal buffer! Plus 256x256 sensitivity at (128,128)
    subtile_spec = {
        "primary_128_offsets": [[32, 32], [32, 320], [320, 32], [320, 320]],
        "sensitivity_256_offset": [128, 128],
    }
    dev_obj = {"split": "dev", "subtile_spec": subtile_spec, "regions": best_dev}
    ho_obj = {"split": "holdout", "subtile_spec": subtile_spec, "regions": best_ho}

    dev_path = dev_dir / "exp2_usgs_dem_dev_manifest.json"
    ho_path = ho_dir / "exp2_usgs_dem_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_obj, indent=2) + "\n")
    ho_path.write_text(json.dumps(ho_obj, indent=2) + "\n")

    cert = {
        "experiment": "R005-EXP2",
        "dataset": "USGS-3DEP-1_3-ArcSecond-Native-Float32-DEM",
        "independent_unit": "spatially_disjoint_1x1_deg_survey_region",
        "dev_regions": len(best_dev),
        "holdout_regions": len(best_ho),
        "primary_128x128_tiles_per_split": len(best_dev) * 4,
        "region_cell_overlap": len(dev_cells & ho_cells),
        "tile_sha256_overlap": len(dev_shas & ho_shas),
        "min_cross_split_great_circle_distance_km": round(best_min_km, 2),
        "dev_cells": sorted(dev_cells),
        "holdout_cells": sorted(ho_cells),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r005 / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp3_motion(ddir: Path, dev_dir: Path, ho_dir: Path, wt_r005: Path) -> dict:
    culm_root = ddir / "exp3_motion" / "culm_extracted" / "complex-upper-limb-movements-1.0.0"
    subjects = sorted([d.name for d in culm_root.iterdir() if d.is_dir() and d.name.startswith("S")])
    assert len(subjects) == 10, subjects
    # Deterministic hash sort of subjects -> 6 dev, 4 holdout
    subj_sorted = sorted(subjects, key=lambda s: hashlib.sha256(("R005_CULM_" + s).encode()).hexdigest())
    culm_dev_s = sorted(subj_sorted[:6])
    culm_ho_s = sorted(subj_sorted[6:])
    assert len(set(culm_dev_s) & set(culm_ho_s)) == 0

    def list_culm(subjs: list[str]) -> list[dict]:
        out = []
        for s in subjs:
            for fp in sorted((culm_root / s).glob("*.csv")):
                out.append({
                    "subject_id": s,
                    "rel_csv": f"{s}/{fp.name}",
                    "sha256": sha256_bytes(fp.read_bytes()),
                })
        return out

    culm_dev_files = list_culm(culm_dev_s)
    culm_ho_files = list_culm(culm_ho_s)

    # Parse UJI Pen v2 writers strictly by writer ID W01..W60
    uji_txt = (ddir / "exp3_motion" / "uji_extracted" / "ujipenchars2.txt").read_text(errors="replace")
    writers_trajs: dict[str, list[dict]] = defaultdict(list)
    lines = uji_txt.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("WORD "):
            parts = ln.split()
            label = parts[1]
            tag = parts[2]  # e.g. trn_UJI_W01-01 or tst_UJI_W45-02
            m = re.search(r"_(W\d+)-(\d+)$", tag)
            assert m, f"Unexpected UJI tag {tag}"
            wid = m.group(1)
            sess = m.group(2)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("NUMSTROKES"):
                i += 1
            n_strokes = int(lines[i].strip().split()[1])
            i += 1
            strokes = []
            for _ in range(n_strokes):
                while i < len(lines) and not lines[i].strip().startswith("POINTS"):
                    i += 1
                p_line = lines[i].strip()
                coords_str = p_line.split("#", 1)[1].strip().split()
                pts = [[int(coords_str[k]), int(coords_str[k + 1])] for k in range(0, len(coords_str), 2)]
                strokes.append(pts)
                i += 1
            # Concatenate multi-stroke or take longest continuous stroke >= 20 points
            longest = max(strokes, key=len) if strokes else []
            if len(longest) >= 20:
                writers_trajs[wid].append({
                    "traj_id": f"{tag}_{label}_{len(writers_trajs[wid]):03d}",
                    "writer_id": wid,
                    "session": sess,
                    "char_label": label,
                    "points_xy": longest,
                })
        else:
            i += 1

    all_writers = sorted(writers_trajs.keys())
    assert len(all_writers) == 60, len(all_writers)
    w_sorted = sorted(all_writers, key=lambda w: hashlib.sha256(("R005_UJI_" + w).encode()).hexdigest())
    uji_dev_w = sorted(w_sorted[:30])
    uji_ho_w = sorted(w_sorted[30:])
    assert len(set(uji_dev_w) & set(uji_ho_w)) == 0

    dev_obj = {
        "split": "dev",
        "culm_subjects": culm_dev_s,
        "culm_files": culm_dev_files,
        "uji_writers": uji_dev_w,
        "uji_trajectories": [t for w in uji_dev_w for t in writers_trajs[w]],
    }
    ho_obj = {
        "split": "holdout",
        "culm_subjects": culm_ho_s,
        "culm_files": culm_ho_files,
        "uji_writers": uji_ho_w,
        "uji_trajectories": [t for w in uji_ho_w for t in writers_trajs[w]],
    }
    dev_path = dev_dir / "exp3_motion_dev_manifest.json"
    ho_path = ho_dir / "exp3_motion_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_obj) + "\n")
    ho_path.write_text(json.dumps(ho_obj) + "\n")

    cert = {
        "experiment": "R005-EXP3",
        "datasets": ["PhysioNet-CULM-1.0.0", "UCI-UJI-Pen-Characters-v2"],
        "independent_units": {"culm": "human_subject_id", "uji": "human_writer_id"},
        "culm_dev_subjects": len(culm_dev_s),
        "culm_holdout_subjects": len(culm_ho_s),
        "culm_subject_overlap": len(set(culm_dev_s) & set(culm_ho_s)),
        "culm_dev_csvs": len(culm_dev_files),
        "culm_holdout_csvs": len(culm_ho_files),
        "uji_dev_writers": len(uji_dev_w),
        "uji_holdout_writers": len(uji_ho_w),
        "uji_writer_overlap": len(set(uji_dev_w) & set(uji_ho_w)),
        "uji_dev_trajectories": len(dev_obj["uji_trajectories"]),
        "uji_holdout_trajectories": len(ho_obj["uji_trajectories"]),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r005 / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp4_tables(ddir: Path, dev_dir: Path, ho_dir: Path, wt_r005: Path) -> dict:
    bts_csv = ddir / "exp4_tables" / "bts_flights.csv"
    # Partition tailnums into two strictly disjoint aircraft pools AND strictly disjoint calendar halves:
    # Dev: Months 1..6 & tailnum hash bit == 0
    # Holdout: Months 7..12 & tailnum hash bit == 1
    by_tail_day: dict[tuple[str, int, int, int], list[dict]] = defaultdict(list)
    with open(bts_csv, newline="") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            req_cols = ("tailnum", "dep_delay", "arr_delay", "dep_time", "sched_dep_time", "flight", "distance")
            if any(not row[c].strip() or row[c].strip() == "NA" for c in req_cols):
                continue
            tn = row["tailnum"].strip()
            month = int(row["month"])
            day = int(row["day"])
            year = int(row["year"])
            by_tail_day[(tn, year, month, day)].append({
                "year": year,
                "month": month,
                "day": day,
                "sched_dep_time": int(row["sched_dep_time"]),
                "dep_time": int(row["dep_time"]),
                "dep_delay": int(float(row["dep_delay"])),
                "arr_delay": int(float(row["arr_delay"])),
                "carrier": row["carrier"].strip(),
                "flight": int(row["flight"]),
                "tailnum": tn,
                "origin": row["origin"].strip(),
                "dest": row["dest"].strip(),
                "distance": int(float(row["distance"])),
            })

    # Keep aircraft-day chains with >= 2 consecutive legs (origin_2 == dest_1 or chronological rotation)
    dev_chains_by_month: dict[int, list[dict]] = defaultdict(list)
    ho_chains_by_month: dict[int, list[dict]] = defaultdict(list)
    dev_tails_seen, ho_tails_seen = set(), set()

    for (tn, year, month, day), legs in sorted(by_tail_day.items()):
        if len(legs) < 2:
            continue
        legs_sorted = sorted(legs, key=lambda x: (x["sched_dep_time"], x["flight"]))
        # Verify distinct flight legs
        if legs_sorted[0]["sched_dep_time"] == legs_sorted[1]["sched_dep_time"]:
            continue
        tail_bit = int(hashlib.sha256(("R005_BTS_" + tn).encode()).hexdigest(), 16) & 1
        rec = {
            "chain_id": f"{year}{month:02d}{day:02d}_{tn}",
            "time_block": f"{year}_M{month:02d}",
            "month": month,
            "day": day,
            "tailnum": tn,
            "legs": legs_sorted[:3],
        }
        if month <= 6 and tail_bit == 0:
            dev_chains_by_month[month].append(rec)
            dev_tails_seen.add(tn)
        elif month >= 7 and tail_bit == 1:
            ho_chains_by_month[month].append(rec)
            ho_tails_seen.add(tn)

    assert len(dev_tails_seen & ho_tails_seen) == 0

    # Assemble multi-record relational documents (each document = 4 distinct aircraft rotations from the same calendar month block)
    def build_docs(chains_by_m: dict[int, list[dict]], max_docs_per_month: int = 80) -> list[dict]:
        docs = []
        for m in sorted(chains_by_m):
            pool = chains_by_m[m]
            # Deterministic shuffle within month
            rng = np.random.default_rng(20260500 + m)
            idx = np.arange(len(pool))
            rng.shuffle(idx)
            used_d = 0
            pos = 0
            while pos + 4 <= len(idx) and used_d < max_docs_per_month:
                grp = [pool[int(k)] for k in idx[pos : pos + 4]]
                if len({g["tailnum"] for g in grp}) == 4:
                    docs.append({
                        "doc_id": f"BTS_M{m:02d}_D{used_d:03d}",
                        "month_cluster": f"2013_M{m:02d}",
                        "tailnums": [g["tailnum"] for g in grp],
                        "rotations": grp,
                    })
                    used_d += 1
                pos += 4
        return docs

    bts_dev_docs = build_docs(dev_chains_by_month, max_docs_per_month=80)
    bts_ho_docs = build_docs(ho_chains_by_month, max_docs_per_month=80)

    dev_doc_tails = {t for d in bts_dev_docs for t in d["tailnums"]}
    ho_doc_tails = {t for d in bts_ho_docs for t in d["tailnums"]}
    dev_months = {d["month_cluster"] for d in bts_dev_docs}
    ho_months = {d["month_cluster"] for d in bts_ho_docs}
    assert len(dev_doc_tails & ho_doc_tails) == 0
    assert len(dev_months & ho_months) == 0

    # Also split CORD-v2 validation (100 -> dev) vs test (100 -> holdout) with SHA-256 dedup check
    cord_rows = [json.loads(line) for line in open(ddir / "exp4_tables" / "cord_v2_ground_truth.jsonl")]
    cord_dev, cord_ho = [], []
    dev_cord_shas = set()
    purged_cord_dups = 0
    for r in cord_rows:
        canon = json.dumps(r["ground_truth"], sort_keys=True, separators=(",", ":"))
        sh = sha256_bytes(canon.encode("utf-8"))
        item = {**r, "canon_sha256": sh}
        if r["split"] == "validation":
            cord_dev.append(item)
            dev_cord_shas.add(sh)
        elif r["split"] == "test":
            if sh in dev_cord_shas:
                purged_cord_dups += 1
                continue
            cord_ho.append(item)

    dev_obj = {"split": "dev", "bts_documents": bts_dev_docs, "cord_receipts": cord_dev}
    ho_obj = {"split": "holdout", "bts_documents": bts_ho_docs, "cord_receipts": cord_ho}
    dev_path = dev_dir / "exp4_tables_dev_manifest.json"
    ho_path = ho_dir / "exp4_tables_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_obj) + "\n")
    ho_path.write_text(json.dumps(ho_obj) + "\n")

    cert = {
        "experiment": "R005-EXP4",
        "datasets": ["USDOT-BTS-OnTime-Flights-2013", "CORD-v2-MultiItem-Receipts"],
        "independent_units": {"bts": "disjoint_calendar_month_and_aircraft_tailnum", "cord": "receipt_id_canon_sha256"},
        "bts_dev_docs": len(bts_dev_docs),
        "bts_holdout_docs": len(bts_ho_docs),
        "bts_dev_unique_aircraft_tailnums": len(dev_doc_tails),
        "bts_holdout_unique_aircraft_tailnums": len(ho_doc_tails),
        "bts_tailnum_overlap": len(dev_doc_tails & ho_doc_tails),
        "bts_month_block_overlap": len(dev_months & ho_months),
        "cord_dev_receipts": len(cord_dev),
        "cord_holdout_receipts": len(cord_ho),
        "cord_purged_exact_dups": purged_cord_dups,
        "cord_sha256_overlap": len({x["canon_sha256"] for x in cord_dev} & {x["canon_sha256"] for x in cord_ho}),
        "dev_manifest_sha256": sha256_bytes(dev_path.read_bytes()),
        "holdout_manifest_sha256": sha256_bytes(ho_path.read_bytes()),
    }
    (wt_r005 / "splits_exp4_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--worktree", required=True)
    args = ap.parse_args()

    local_dir = Path(args.local_dir).resolve()
    wt = Path(args.worktree).resolve()
    ddir = local_dir / "datasets" / "r005"
    dev_dir = local_dir / "splits" / "R005" / "dev_only"
    ho_dir = local_dir / "splits" / "R005" / "holdout_locked"
    wt_r005 = wt / "rounds" / "R005"

    dev_dir.mkdir(parents=True, exist_ok=True)
    ho_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ho_dir, 0o700)
    (wt_r005 / "scripts").mkdir(parents=True, exist_ok=True)

    c1 = prepare_exp1_schemastore(ddir, dev_dir, ho_dir, wt_r005)
    print("EXP1 CERT:", json.dumps(c1, indent=2))
    c2 = prepare_exp2_usgs_dem(ddir, dev_dir, ho_dir, wt_r005)
    print("EXP2 CERT:", json.dumps(c2, indent=2))
    c3 = prepare_exp3_motion(ddir, dev_dir, ho_dir, wt_r005)
    print("EXP3 CERT:", json.dumps(c3, indent=2))
    c4 = prepare_exp4_tables(ddir, dev_dir, ho_dir, wt_r005)
    print("EXP4 CERT:", json.dumps(c4, indent=2))


if __name__ == "__main__":
    main()
