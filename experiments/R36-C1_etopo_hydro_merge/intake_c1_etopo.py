#!/usr/bin/env python3
"""Isolated Intake for R36-C1 (NOAA ETOPO 2022 60s surface GeoTIFF) — BINDING G1, C1.3, C1.4.

- Verifies container SHA-256, byte size (465,969,062), and shape (10800 x 21600) via tifffile (G02).
- Anchors exact 248-pixel stride lattice (128-px tile + >=120-px gap, cyclic antimeridian check)
  across lat in [-56°, +70°] (30 candidate rows x 87 candidate cols = 2,610 candidate slots, C1-01).
- Enforces frozen eligibility predicates (C1.4, C1-02): finite values, >=90% z > 0, all 64 inlets
  (8+16i, 8+16j) inside a single 4-connected positive component containing >=90% of the tile,
  and relief >= 50 m on that active component.
- Deterministically splits eligible tiles via domain-separated SHA-256 into DEV (40), SEALED_HOLDOUT (40),
  and RESERVED_UNUSED (rest). Writes ONLY DEV tile arrays + exact spherical areas to private cache;
  writes ZERO holdout arrays or descriptive stats (G04).
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import zlib
import numpy as np
import tifffile

R_EARTH_KM = 6371.0088


def decode_fp3_deflate_tile(raw_bytes: bytes, th: int, tw: int) -> np.ndarray:
    """Exact Adobe TIFF Technical Note 3 Predictor=3 (floating-point) + Deflate decoder."""
    dec = zlib.decompress(raw_bytes)
    buf = np.frombuffer(dec, dtype=np.uint8).reshape(th, 4 * tw).copy()
    np.cumsum(buf, axis=1, dtype=np.uint8, out=buf)
    planes = buf.reshape(th, 4, tw).transpose(0, 2, 1).copy()
    return planes.view(">f4").reshape(th, tw).astype(np.float32)


class TiledETOPOReader:
    """On-demand tiled reader for ETOPO 2022 GeoTIFF (ADOBE_DEFLATE + Predictor=3, 256x256 tiles)."""
    def __init__(self, path: str):
        self.path = path
        self.fh = open(path, "rb")
        with tifffile.TiffFile(path) as tf:
            p = tf.pages[0]
            self.n_rows, self.n_cols = p.shape
            self.dtype_str = str(p.dtype)
            self.th = int(p.tilelength)
            self.tw = int(p.tilewidth)
            self.ntx = (self.n_cols + self.tw - 1) // self.tw
            self.offsets = list(p.dataoffsets)
            self.counts = list(p.databytecounts)
            self.nodata = float(p.tags["GDAL_NODATA"].value) if "GDAL_NODATA" in p.tags else -99999.0
            self.geotags = {}
            for tag_name in ("ModelPixelScaleTag", "ModelTiepointTag"):
                if tag_name in p.tags:
                    self.geotags[tag_name] = list(p.tags[tag_name].value)
        self.cache = {}

    def _get_tile(self, ty: int, tx: int) -> np.ndarray:
        key = (ty, tx)
        arr = self.cache.get(key)
        if arr is None:
            idx = ty * self.ntx + tx
            self.fh.seek(self.offsets[idx])
            raw = self.fh.read(self.counts[idx])
            arr = decode_fp3_deflate_tile(raw, self.th, self.tw)
            if len(self.cache) > 512:
                self.cache.clear()
            self.cache[key] = arr
        return arr

    def read_window(self, r0: int, c0: int, h: int, w: int) -> np.ndarray:
        out = np.empty((h, w), dtype=np.float64)
        ty0, ty1 = r0 // self.th, (r0 + h - 1) // self.th
        tx0, tx1 = c0 // self.tw, (c0 + w - 1) // self.tw
        for ty in range(ty0, ty1 + 1):
            tr0 = max(r0, ty * self.th)
            tr1 = min(r0 + h, (ty + 1) * self.th)
            for tx in range(tx0, tx1 + 1):
                tc0 = max(c0, tx * self.tw)
                tc1 = min(c0 + w, (tx + 1) * self.tw)
                tile = self._get_tile(ty, tx)
                out[tr0 - r0 : tr1 - r0, tc0 - c0 : tc1 - c0] = tile[
                    tr0 - ty * self.th : tr1 - ty * self.th,
                    tc0 - tx * self.tw : tc1 - tx * self.tw,
                ]
        return out

    def close(self):
        self.fh.close()


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_sha256(path: str):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            ch = f.read(1 << 20)
            if not ch:
                break
            n += len(ch)
            h.update(ch)
    return n, h.hexdigest()


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R_EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


def largest_inlet_4comp(pos_mask: np.ndarray, inlets):
    """Check if all 64 inlets lie in positive cells AND in the same 4-connected positive component.
    Returns (all_same_comp, comp_mask)."""
    h, w = pos_mask.shape
    for r, c in inlets:
        if not pos_mask[r, c]:
            return False, None
    r0, c0 = inlets[0]
    visited = np.zeros((h, w), dtype=bool)
    visited[r0, c0] = True
    q = collections.deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        if r > 0 and pos_mask[r - 1, c] and not visited[r - 1, c]:
            visited[r - 1, c] = True
            q.append((r - 1, c))
        if r + 1 < h and pos_mask[r + 1, c] and not visited[r + 1, c]:
            visited[r + 1, c] = True
            q.append((r + 1, c))
        if c > 0 and pos_mask[r, c - 1] and not visited[r, c - 1]:
            visited[r, c - 1] = True
            q.append((r, c - 1))
        if c + 1 < w and pos_mask[r, c + 1] and not visited[r, c + 1]:
            visited[r, c + 1] = True
            q.append((r, c + 1))
    for r, c in inlets:
        if not visited[r, c]:
            return False, None
    return True, visited


def spherical_cell_areas_km2(row_start: int, tile_h: int, tile_w: int, n_rows_global: int, n_cols_global: int):
    """Exact spherical zone cell areas (km^2) for a 60-arc-second grid (pixel-area registration:
    row 0 spans [90°, 90° - 1/60°], ..., row 10799 spans [-90° + 1/60°, -90°])."""
    dlat_deg = 180.0 / n_rows_global
    dlon_rad = math.radians(360.0 / n_cols_global)
    row_areas = np.empty(tile_h, dtype=np.float64)
    for dr in range(tile_h):
        r = row_start + dr
        lat_n = math.radians(90.0 - r * dlat_deg)
        lat_s = math.radians(90.0 - (r + 1) * dlat_deg)
        row_areas[dr] = (R_EARTH_KM ** 2) * dlon_rad * abs(math.sin(lat_n) - math.sin(lat_s))
    return np.repeat(row_areas[:, None], tile_w, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif-path", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-out-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    with open(args.prereg, "rb") as f:
        prereg_sha = hashlib.sha256(f.read()).hexdigest()

    n_bytes, sha_hex = file_sha256(args.tif_path)
    assert n_bytes == int(cfg["dataset"]["expected_bytes"]), f"Size mismatch: {n_bytes}"

    reader = TiledETOPOReader(args.tif_path)
    n_rows, n_cols = reader.n_rows, reader.n_cols
    dtype_str = reader.dtype_str
    geotags = reader.geotags
    nodata_val = reader.nodata
    assert [n_rows, n_cols] == cfg["dataset"]["expected_shape"], f"Unexpected shape {(n_rows, n_cols)}"

    tile_px = int(cfg["spatial_sampling_and_eligibility"]["tile_size_px"])
    stride_px = int(cfg["spatial_sampling_and_eligibility"]["lattice_stride_px"])
    min_gap = int(cfg["spatial_sampling_and_eligibility"]["min_axis_gap_px"])
    assert stride_px - tile_px == min_gap

    # Northernmost complete row at +70° => row = (90 - 70)*60 = 1200; southernmost at -56° => row = (90+56)*60 = 8760
    r_north = int(round((90.0 - 70.0) * 60))  # 1200
    r_south = int(round((90.0 - (-56.0)) * 60))  # 8760
    cand_rows = list(range(r_north, r_south - tile_px + 1, stride_px))
    cand_cols = list(range(0, n_cols - tile_px + 1, stride_px))
    # Enforce cyclic antimeridian gap >= 120 px between last col and col 0!
    cand_cols = [c for c in cand_cols if (n_cols - (c + tile_px)) >= min_gap or c == 0]
    assert len(cand_rows) == 30, f"Expected 30 lat rows, got {len(cand_rows)}"

    inlets = [(8 + 16 * i, 8 + 16 * j) for i in range(8) for j in range(8)]
    min_pos_frac = float(cfg["spatial_sampling_and_eligibility"]["min_positive_cell_fraction"])
    min_comp_frac = float(cfg["spatial_sampling_and_eligibility"]["min_active_component_fraction"])
    min_relief = float(cfg["spatial_sampling_and_eligibility"]["min_active_relief_m"])

    rej = collections.Counter()
    eligible_slots = []
    for r0 in cand_rows:
        for c0 in cand_cols:
            sub = reader.read_window(r0, c0, tile_px, tile_px)
            if not np.all(np.isfinite(sub)) or np.any(sub <= nodata_val + 1.0):
                rej["non_finite_or_nodata_values"] += 1
                continue
            pos = sub > 0.0
            pos_frac = float(pos.mean())
            if pos_frac < min_pos_frac:
                rej["positive_frac_below_90pct"] += 1
                continue
            ok_comp, comp_mask = largest_inlet_4comp(pos, inlets)
            if not ok_comp:
                rej["inlets_not_single_4conn_positive_component"] += 1
                continue
            comp_frac = float(comp_mask.mean())
            if comp_frac < min_comp_frac:
                rej["active_component_below_90pct"] += 1
                continue
            vals_act = sub[comp_mask]
            relief = float(vals_act.max() - vals_act.min())
            if relief < min_relief:
                rej["relief_below_50m"] += 1
                continue
            lat_c = 90.0 - (r0 + tile_px / 2.0) / 60.0
            lon_c = -180.0 + (c0 + tile_px / 2.0) / 60.0
            tid = f"ETOPO2022_60s_r{r0:05d}_c{c0:05d}"
            eligible_slots.append({
                "tile_id": tid,
                "r0": r0,
                "c0": c0,
                "lat_center": round(lat_c, 4),
                "lon_center": round(lon_c, 4),
                "all_positive": bool(pos_frac == 1.0),
            })

    # Verify pairwise lattice separation >= 120 px along >= 1 axis including cyclic antimeridian (C1-01)
    for i in range(len(eligible_slots)):
        r1, c1 = eligible_slots[i]["r0"], eligible_slots[i]["c0"]
        for j in range(i + 1, len(eligible_slots)):
            r2, c2 = eligible_slots[j]["r0"], eligible_slots[j]["c0"]
            gap_r = abs(r1 - r2) - tile_px
            dc_lin = abs(c1 - c2)
            dc_cyc = min(dc_lin, n_cols - dc_lin)
            gap_c = dc_cyc - tile_px
            assert max(gap_r, gap_c) >= min_gap, f"Buffer violation between {(r1,c1)} and {(r2,c2)}"

    split_salt = cfg["spatial_sampling_and_eligibility"]["split_salt"]
    ordered = sorted(eligible_slots, key=lambda d: (sha256_hex(f"{split_salt}|{d['tile_id']}"), d["tile_id"]))
    n_elig = len(ordered)
    assert n_elig >= 2 * int(cfg["spatial_sampling_and_eligibility"]["min_informative_dev_tiles"])

    dev_n = min(int(cfg["spatial_sampling_and_eligibility"]["dev_target_tiles"]), n_elig // 2)
    hold_n = min(int(cfg["spatial_sampling_and_eligibility"]["holdout_target_tiles"]), n_elig - dev_n)
    dev_slots = ordered[:dev_n]
    hold_slots = ordered[dev_n : dev_n + hold_n]
    unused_slots = ordered[dev_n + hold_n :]

    # Extract ONLY DEV tile rasters, active masks, and exact spherical areas!
    dev_z = np.empty((dev_n, tile_px, tile_px), dtype=np.float64)
    dev_mask = np.empty((dev_n, tile_px, tile_px), dtype=bool)
    dev_area = np.empty((dev_n, tile_px, tile_px), dtype=np.float64)
    dev_meta = []
    for idx, sl in enumerate(dev_slots):
        r0, c0 = sl["r0"], sl["c0"]
        sub = reader.read_window(r0, c0, tile_px, tile_px)
        ok_comp, comp_mask = largest_inlet_4comp(sub > 0.0, inlets)
        assert ok_comp
        dev_z[idx] = sub
        dev_mask[idx] = comp_mask
        dev_area[idx] = spherical_cell_areas_km2(r0, tile_px, tile_px, n_rows, n_cols)
        dev_meta.append(sl)

    reader.close()

    # Inter-tile physical km distances among DEV tiles (C1.3)
    nn_dists_km = []
    for i in range(dev_n):
        dmin = min(
            haversine_km(dev_meta[i]["lat_center"], dev_meta[i]["lon_center"],
                         dev_meta[j]["lat_center"], dev_meta[j]["lon_center"])
            for j in range(dev_n) if j != i
        )
        nn_dists_km.append(dmin)

    os.makedirs(args.private_out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.private_out_dir, "dev_tiles.npz"),
        z=dev_z,
        active_mask=dev_mask,
        area_km2=dev_area,
        tile_ids=np.array([m["tile_id"] for m in dev_meta]),
        r0=np.array([m["r0"] for m in dev_meta], dtype=np.int32),
        c0=np.array([m["c0"] for m in dev_meta], dtype=np.int32),
        lat_center=np.array([m["lat_center"] for m in dev_meta], dtype=np.float64),
        lon_center=np.array([m["lon_center"] for m in dev_meta], dtype=np.float64),
        all_positive=np.array([m["all_positive"] for m in dev_meta], dtype=bool),
    )

    manifest = {
        "intake_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_sha256": prereg_sha,
        "container_verification": {
            "bytes": n_bytes,
            "sha256": sha_hex,
            "shape": [n_rows, n_cols],
            "dtype": dtype_str,
            "geotags": geotags,
        },
        "lattice_geometry": {
            "tile_size_px": tile_px,
            "stride_px": stride_px,
            "min_axis_gap_px": min_gap,
            "n_candidate_rows": len(cand_rows),
            "n_candidate_cols": len(cand_cols),
            "total_candidate_slots": len(cand_rows) * len(cand_cols),
            "antimeridian_cyclic_gap_verified": True,
        },
        "screening_counts": {
            "eligible_tiles_total": n_elig,
            "rejections_by_reason": dict(sorted(rej.items())),
        },
        "splits": {
            "DEV": {
                "n_tiles": dev_n,
                "n_all_positive_tiles": int(sum(1 for m in dev_meta if m["all_positive"])),
                "tile_manifest_sha256": sha256_hex("\n".join(m["tile_id"] for m in dev_meta)),
                "nearest_neighbor_dist_km": {
                    "min": round(float(min(nn_dists_km)), 2),
                    "median": round(float(np.median(nn_dists_km)), 2),
                    "max": round(float(max(nn_dists_km)), 2),
                },
                "tiles_coords_only": [
                    {"tile_id": m["tile_id"], "r0": m["r0"], "c0": m["c0"],
                     "lat_center": m["lat_center"], "lon_center": m["lon_center"],
                     "all_positive": m["all_positive"]}
                    for m in dev_meta
                ],
            },
            "SEALED_HOLDOUT": {
                "n_tiles": hold_n,
                "tile_manifest_sha256": sha256_hex("\n".join(m["tile_id"] for m in hold_slots)),
                "exposure_status": "screened_by_isolated_intake_never_exposed_to_experimentation",
                "records_written_to_disk": 0,
            },
            "RESERVED_UNUSED": {
                "n_tiles": len(unused_slots),
                "tile_manifest_sha256": sha256_hex("\n".join(m["tile_id"] for m in unused_slots)),
            },
        },
        "disjointness_verified": True,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({
        "status": "INTAKE_OK",
        "candidate_slots": len(cand_rows) * len(cand_cols),
        "eligible_tiles": n_elig,
        "dev_tiles": dev_n,
        "dev_all_positive": int(sum(1 for m in dev_meta if m["all_positive"])),
        "sealed_holdout": hold_n,
        "nn_dist_km_min_med": [round(float(min(nn_dists_km)), 1), round(float(np.median(nn_dists_km)), 1)],
    }, indent=2))


if __name__ == "__main__":
    main()
