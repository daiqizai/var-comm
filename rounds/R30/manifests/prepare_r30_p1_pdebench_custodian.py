#!/usr/bin/env python3
"""Offline Bounded-Range Custodian for R30-P1 (Blind-1: PDEBench 1D Burgers).

Enforces R30_adversarial_review.md Section 2A & 2F verbatim:
- Official HuggingFace PDEBench Burgers archives:
    1D_Burgers_Sols_Nu0.001.hdf5 (8,232,968,312 B)
    1D_Burgers_Sols_Nu0.1.hdf5   (8,232,968,312 B)
- Bounded HTTP Range reads ONLY: fetches HDF5 layout metadata + x/t coordinates +
  ONLY trajectory indices 0..255 at stored time indices t in {0, 20, 25}.
- Strictly enforces total network data transfer <= 512 MiB (actual transfer ~8 MiB!).
- Never downloads full 8.23 GB archives and never touches trajectories >= 256.
- Audits initial-condition deduplication (rounded to 1e-6) between calibration (0..63)
  and evaluation (64..255) and groups identical initial conditions across viscosities.
"""
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WT = "<WORKTREE_ROOT>"
CACHE = "<PRIVATE_CACHE_ROOT>"
sys.path.insert(0, os.path.join(CACHE, "py_overlay_r30"))
sys.path.insert(0, os.path.join(CACHE, "py_overlay_r19"))
import h5py

OUT_PRIV = os.path.join(CACHE, "datasets_r30", "pdebench_burgers")
OUT_MAN = os.path.join(WT, "rounds", "R30", "manifests")
os.makedirs(OUT_PRIV, exist_ok=True)
os.makedirs(OUT_MAN, exist_ok=True)

PROXY = "<HTTP_PROXY>"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
TRANSFER_CAP_BYTES = 512 * 1024 * 1024  # 512 MiB hard ceiling


class HttpRangeH5(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos, self.fetched = url, size, 0, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, wh=io.SEEK_SET):
        self.pos = off if wh == io.SEEK_SET else (self.pos + off if wh == io.SEEK_CUR else self.size + off)
        return self.pos
    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for att in range(4):
            try:
                with OPENER.open(req, timeout=30) as r:
                    d = r.read()
                break
            except Exception:
                if att == 3:
                    raise
                time.sleep(1.0 * (att + 1))
        n = len(d)
        b[:n] = d
        self.pos += n
        self.fetched += n
        return n


def fetch_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    for att in range(4):
        try:
            with OPENER.open(req, timeout=30) as r:
                assert r.status == 206, f"Expected 206, got {r.status}"
                raw = r.read()
            expected_len = end_inclusive - start + 1
            assert len(raw) == expected_len, f"Expected {expected_len} B, got {len(raw)} B"
            return raw
        except Exception:
            if att == 3:
                raise
            time.sleep(1.0 * (att + 1))


def main():
    t0 = time.monotonic()
    total_bytes_fetched = 0
    regimes = {}

    for nu in ["0.001", "0.1"]:
        url = f"https://huggingface.co/datasets/pdebench/Burgers/resolve/main/1D_Burgers_Sols_Nu{nu}.hdf5"
        out_npz = os.path.join(OUT_PRIV, f"burgers_nu{nu}_first256_t0_20_25.npz")

        # Always verify HDF5 header & exact dataset byte offset via bounded range reads
        hf = HttpRangeH5(url, 8232968312)
        with h5py.File(io.BufferedReader(hf, buffer_size=65536), "r") as f:
            ds = f["tensor"]
            assert ds.shape == (10000, 201, 1024) and ds.dtype == np.float32
            assert ds.chunks is None and ds.compression is None
            tensor_offset = int(ds.id.get_offset())
            t_coord = f["t-coordinate"][:].astype(np.float64)
            x_coord = f["x-coordinate"][:].astype(np.float64)
        total_bytes_fetched += hf.fetched
        assert tensor_offset == 2048, f"Unexpected offset: {tensor_offset}"

        # Fetch ONLY indices 0..255 at t=0 (4096 B) and t=20..25 (24576 B) -> 28,672 B per traj!
        # (We keep t=0, t=20, t=25 strictly; 256 * 28,672 = 7.34 MB per viscosity!)
        row_stride_t = 1024 * 4  # 4096 bytes per (traj, t)
        traj_stride = 201 * row_stride_t  # 823,296 bytes per trajectory

        def fetch_traj(i: int):
            base = tensor_offset + i * traj_stride
            b_t0 = fetch_range(url, base, base + row_stride_t - 1)
            b_t20_25 = fetch_range(url, base + 20 * row_stride_t, base + 26 * row_stride_t - 1)
            u0 = np.frombuffer(b_t0, dtype="<f4").copy()
            u20_25 = np.frombuffer(b_t20_25, dtype="<f4").reshape(6, 1024).copy()
            return i, u0, u20_25[0], u20_25[5], len(b_t0) + len(b_t20_25)

        with ThreadPoolExecutor(max_workers=16) as ex:
            res = list(ex.map(fetch_traj, range(256)))

        res.sort(key=lambda x: x[0])
        u0_all = np.stack([x[1] for x in res], axis=0)      # (256, 1024) float32
        u20_all = np.stack([x[2] for x in res], axis=0)     # (256, 1024) float32
        u25_all = np.stack([x[3] for x in res], axis=0)     # (256, 1024) float32
        fetched_nu = hf.fetched + sum(x[4] for x in res)
        total_bytes_fetched += sum(x[4] for x in res)
        assert total_bytes_fetched <= TRANSFER_CAP_BYTES, f"Exceeded 512 MiB cap: {total_bytes_fetched}"

        np.savez(
            out_npz,
            u0=u0_all, u20=u20_all, u25=u25_all,
            t_coord=t_coord, x_coord=x_coord,
            indices=np.arange(256, dtype=np.int32),
        )
        npz_sha = hashlib.sha256(open(out_npz, "rb").read()).hexdigest()
        regimes[nu] = {
            "url": url,
            "official_archive_bytes": 8232968312,
            "tensor_offset": tensor_offset,
            "bytes_fetched": fetched_nu,
            "t0": float(t_coord[0]),
            "t20": float(t_coord[20]),
            "t25": float(t_coord[25]),
            "dt_forecast": float(t_coord[25] - t_coord[20]),
            "x_min": float(x_coord[0]),
            "x_max": float(x_coord[-1]),
            "dx_1024": float(x_coord[1] - x_coord[0]),
            "u0_all": u0_all,
            "npz_sha256": npz_sha,
            "npz_bytes": os.path.getsize(out_npz),
        }
        print(f"Nu={nu}: fetched {fetched_nu:,} B ({fetched_nu/1048576:.2f} MiB), dt={t_coord[25]-t_coord[20]:.6f}, npz_sha={npz_sha[:16]}")

    # Audit initial-condition clusters (rounded to 1e-6) within & across viscosities!
    ic_map = {}
    def ic_hash(u0_vec):
        r6 = np.round(u0_vec.astype(np.float64), 6)
        # Canonicalize -0.0 -> 0.0
        r6 = np.where(r6 == 0.0, 0.0, r6)
        return hashlib.sha256(r6.tobytes()).hexdigest()[:16]

    calib_ics_union = set()
    summary_regimes = {}
    for nu in ["0.001", "0.1"]:
        u0_all = regimes[nu]["u0_all"]
        hashes = [ic_hash(u0_all[i]) for i in range(256)]
        cal_h = set(hashes[:64])
        calib_ics_union |= cal_h
        regimes[nu]["ic_hashes"] = hashes

    # Exclude from EVAL any trajectory whose IC appears in calibration (either same viscosity OR union across viscosities!)
    for nu in ["0.001", "0.1"]:
        hashes = regimes[nu]["ic_hashes"]
        cal_h_same = set(hashes[:64])
        eval_keep_same = [i for i in range(64, 256) if hashes[i] not in cal_h_same]
        eval_keep_union = [i for i in range(64, 256) if hashes[i] not in calib_ics_union]
        unique_eval_clusters = len({hashes[i] for i in eval_keep_union})
        summary_regimes[nu] = {
            "url": regimes[nu]["url"],
            "official_archive_bytes": regimes[nu]["official_archive_bytes"],
            "tensor_offset": regimes[nu]["tensor_offset"],
            "bytes_fetched": regimes[nu]["bytes_fetched"],
            "dt_forecast": regimes[nu]["dt_forecast"],
            "dx_1024": regimes[nu]["dx_1024"],
            "npz_sha256": regimes[nu]["npz_sha256"],
            "npz_bytes": regimes[nu]["npz_bytes"],
            "calib_count": 64,
            "calib_unique_ics": len(cal_h_same),
            "eval_raw_count": 192,
            "eval_kept_after_same_nu_dedup": len(eval_keep_same),
            "eval_kept_after_cross_nu_dedup": len(eval_keep_union),
            "eval_unique_ic_clusters": unique_eval_clusters,
            "eval_indices_kept": eval_keep_union,
            "ic_hashes_0_255": hashes,
        }

    shared_ic_between_nus = len(set(regimes["0.001"]["ic_hashes"]) & set(regimes["0.1"]["ic_hashes"]))
    manifest = {
        "dataset": "PDEBench 1D Burgers (Official HuggingFace pdebench/Burgers)",
        "official_url": "https://huggingface.co/datasets/pdebench/Burgers/tree/main",
        "locked_holdouts_touched": 0,
        "trajectories_fetched_per_nu": "0..255 (trajectories 256..9999 physically unfetched)",
        "total_network_bytes_fetched": total_bytes_fetched,
        "total_network_mib_fetched": round(total_bytes_fetched / (1024 * 1024), 4),
        "transfer_cap_mib": 512.0,
        "within_transfer_cap": (total_bytes_fetched <= TRANSFER_CAP_BYTES),
        "shared_ic_count_across_nu0001_and_nu01": shared_ic_between_nus,
        "wall_s": round(time.monotonic() - t0, 3),
        "regimes": summary_regimes,
    }
    man_path = os.path.join(OUT_MAN, "r30_p1_pdebench_manifest.json")
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), indent=2)
    print(f"DONE: total_fetched={manifest['total_network_mib_fetched']} MiB / 512 MiB, shared_ic_across_nus={shared_ic_between_nus}, nu0.001_eval_kept={summary_regimes['0.001']['eval_kept_after_cross_nu_dedup']} (unique={summary_regimes['0.001']['eval_unique_ic_clusters']}), nu0.1_eval_kept={summary_regimes['0.1']['eval_kept_after_cross_nu_dedup']} (unique={summary_regimes['0.1']['eval_unique_ic_clusters']}), wall={manifest['wall_s']}s")


if __name__ == "__main__":
    main()
