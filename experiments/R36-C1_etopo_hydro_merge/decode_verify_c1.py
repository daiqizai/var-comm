#!/usr/bin/env python3
"""Independent Separate-Process Decoder Verification for R36-C1 — BINDING G3, G06.

Receives ONLY:
- Serialized 512-byte (4,096-bit) or 1,024-byte (8,192-bit) frames + public tile area + registered queries
  (NO original elevation raster `z`, NO ground-truth hydrology!)
Decodes every frame independently and verifies exact match against in-run decoded predicted volumes.
"""
import argparse
import hashlib
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codecs_c1 as c1


def decode_and_query(codec_name: str, frame: bytes, area_km2: np.ndarray, total_active_area: float, queries):
    """Independent decoder: takes ONLY serialized `frame`, public `area_km2` (fixed spherical lat-lon
    geometry), and `queries` [(S, h), ...]. Returns list of predicted volumes."""
    if codec_name == "C1-COMP-FIXED":
        st = c1.decode_comp_fixed_state(frame, total_active_area)
        return [c1.query_comp_fixed(st, S, h) for S, h in queries]
    if codec_name == "C1-COMP-EVENT":
        st = c1.decode_comp_event_state(frame, total_active_area)
        return [c1.query_comp_event(st, S, h) for S, h in queries]
    if codec_name == "C1-COMP-ADAPT":
        st = c1.decode_comp_adapt_state(frame, total_active_area)
        return [c1.query_comp_adapt(st, S, h) for S, h in queries]
    if codec_name in ("C1-PROP", "C1-ACT-ONLY"):
        st = c1.decode_prop_subsurface_state(frame, total_active_area)
        return [c1.query_prop_subsurface(st, S, h) for S, h in queries]
    if codec_name == "C1-DEM-DCT":
        z_hat = c1.decode_dem_dct(frame)
        # Reconstruct active mask strictly from decoded z_hat > 0 (ZERO reference mask leaked!)
        mask_hat = z_hat > 0.0
        return [c1.eval_exact_query_direct_dijkstra(z_hat, mask_hat, area_km2, S, h) for S, h in queries]
    if codec_name == "C1-DEM-HAAR":
        z_hat = c1.decode_dem_haar(frame)
        mask_hat = z_hat > 0.0
        return [c1.eval_exact_query_direct_dijkstra(z_hat, mask_hat, area_km2, S, h) for S, h in queries]
    raise ValueError(f"Unknown codec: {codec_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    with open(args.packets_json, "r") as f:
        packets = json.load(f)

    verified = 0
    max_abs_diff = 0.0
    mismatches = 0
    h = hashlib.sha256()

    for pkt in packets:
        cname = pkt["codec"]
        frame = bytes.fromhex(pkt["frame_hex"])
        assert len(frame) in (512, 1024)
        # Reconstruct public spherical cell area from tile row index r0 ONLY (public coordinate geometry)
        row_areas = np.array(pkt["row_areas_km2"], dtype=np.float64)
        area_km2 = np.repeat(row_areas[:, None], c1.TILE_N, axis=1)
        tot_a = float(pkt["total_active_area"])
        queries = [(q["S"], float(q["h"])) for q in pkt["queries"]]
        preds = decode_and_query(cname, frame, area_km2, tot_a, queries)
        exp = pkt["expected_preds"]
        for p, e in zip(preds, exp):
            diff = abs(p - e)
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > 1e-6 * max(1.0, abs(e)):
                mismatches += 1
        verified += len(preds)
        h.update(np.array(preds, dtype=np.float64).tobytes())

    out = {
        "separate_process_pid": os.getpid(),
        "packet_bundles_verified": len(packets),
        "query_predictions_verified": verified,
        "max_abs_diff": max_abs_diff,
        "mismatches": mismatches,
        "decoded_preds_sha256": h.hexdigest(),
        "status": "PASS" if mismatches == 0 else "FAIL",
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out))
    if mismatches != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
