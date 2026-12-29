#!/usr/bin/env python3
r"""Stage `DS-057` Whole-Plate Uncropped `32x64` RGB Frames for `R021-EXP1` (`dev_train`, `dev_cal`, `dev_eval` ONLY).

Strict Provenance & Zero-BBox-Side-Information Guarantees:
  1. Never opens or touches `holdout_locked.npz` (verifies `0o400` permission seal before and after!).
  2. Uses pure PNG SHA-256 digest allowlist matching (`plate_sha256` from explicit `dev_train.npz`,
     `dev_cal.npz`, `dev_eval.npz`) against `raw/0.parquet` `image.bytes` without enumerating raw path IDs
     or reading `digits.bbox`.
  3. Resizes the **entire uncropped original photograph** directly to `32 x 64` RGB
     (`Image.Resampling.BICUBIC`) — ZERO ground-truth per-digit or union bounding boxes enter the
     whole-plate visual frame!
  4. Saves `$LOCAL/datasets/ds057_svhn_fullplate_extra/staged_wholeplate32x64/{dev_train,dev_cal,dev_eval}_wp32x64.npz`
     with padded label tensors `plate_digits_padded` `(M, 5)` (`10` = `<EOS/PAD>` token for positions `>= L`)
     and writes `rounds/R021/wholeplate_dev_cert.json`.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import stat
import sys
from typing import Dict, Tuple

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"
RAW_PARQUET = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "raw" / "0.parquet"
STAGED_SLOT_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged"
OUT_WP_DIR = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged_wholeplate32x64"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_holdout_seal() -> str:
    hp = STAGED_SLOT_DIR / "holdout_locked.npz"
    mode = stat.S_IMODE(hp.stat().st_mode)
    if mode != 0o400:
        raise PermissionError(f"Expected 0o400 on holdout_locked.npz, found {oct(mode)}")
    return oct(mode)


def main() -> None:
    mode_before = verify_holdout_seal()

    # Load ONLY explicit dev_train, dev_cal, dev_eval metadata (never glob staged dir)!
    dev_meta: Dict[str, Dict[str, np.ndarray]] = {}
    allowed_sha: Dict[str, Tuple[str, int, int]] = {}
    for s_name in ("dev_train", "dev_cal", "dev_eval"):
        with np.load(STAGED_SLOT_DIR / f"{s_name}.npz", allow_pickle=False) as z:
            pids = z["plate_ids"].copy()
            pshas = z["plate_sha256"].copy()
            plens = z["plate_lens"].copy()
            poffs = z["plate_slot_offsets"].copy()
            sdigs = z["slot_digit"].copy()
        dev_meta[s_name] = {
            "plate_ids": pids,
            "plate_sha256": pshas,
            "plate_lens": plens,
            "plate_slot_offsets": poffs,
            "slot_digit": sdigs,
        }
        for idx, (pid, sha) in enumerate(zip(pids.tolist(), pshas.tolist())):
            sha_s = str(sha)
            assert sha_s not in allowed_sha, f"Duplicate SHA-256 across dev splits: {sha_s}"
            allowed_sha[sha_s] = (s_name, idx, int(pid))

    assert len(allowed_sha) == 4000  # 2400 + 600 + 1000

    wp_rgbs: Dict[str, np.ndarray] = {
        s_name: np.zeros((len(dev_meta[s_name]["plate_ids"]), 32, 64, 3), dtype=np.uint8)
        for s_name in ("dev_train", "dev_cal", "dev_eval")
    }
    found_mask: Dict[str, np.ndarray] = {
        s_name: np.zeros(len(dev_meta[s_name]["plate_ids"]), dtype=bool)
        for s_name in ("dev_train", "dev_cal", "dev_eval")
    }

    pf = pq.ParquetFile(RAW_PARQUET)
    for batch in pf.iter_batches(batch_size=2048, columns=["image"]):
        for img_rec in batch.to_pydict()["image"]:
            png_bytes: bytes = img_rec["bytes"]
            digest = sha256_bytes(png_bytes)
            if digest not in allowed_sha:
                continue
            s_name, m_idx, _ = allowed_sha[digest]
            assert not found_mask[s_name][m_idx], f"Ambiguous duplicate raw PNG digest: {digest}"
            im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            # Resize full uncropped photograph to 32 (H) x 64 (W) — ZERO bounding-box coordinates used!
            wp_im = im.resize((64, 32), Image.Resampling.BICUBIC)
            wp_rgbs[s_name][m_idx] = np.asarray(wp_im, dtype=np.uint8)
            found_mask[s_name][m_idx] = True

    OUT_WP_DIR.mkdir(parents=True, exist_ok=True)
    cert_splits = {}
    for s_name in ("dev_train", "dev_cal", "dev_eval"):
        assert bool(np.all(found_mask[s_name])), f"Missing plates in {s_name}"
        meta = dev_meta[s_name]
        M = len(meta["plate_ids"])
        padded = np.full((M, 5), 10, dtype=np.int64)  # 10 = <PAD/EOS>
        offs = meta["plate_slot_offsets"]
        sdigs = meta["slot_digit"]
        plens = meta["plate_lens"]
        for m in range(M):
            seq = sdigs[offs[m] : offs[m + 1]]
            padded[m, : len(seq)] = seq

        out_p = OUT_WP_DIR / f"{s_name}_wp32x64.npz"
        np.savez_compressed(
            out_p,
            plate_ids=meta["plate_ids"],
            plate_sha256=meta["plate_sha256"],
            plate_lens=plens,
            plate_digits_padded=padded,
            wholeplate_rgb32x64=wp_rgbs[s_name],
        )
        len_hist = {str(k): int(np.sum(plens == k)) for k in sorted(set(int(x) for x in plens.tolist()))}
        cert_splits[s_name] = {
            "plates": int(M),
            "plates_L2_to_L4": int(np.sum((plens >= 2) & (plens <= 4))),
            "length_histogram": len_hist,
            "digit_slots": int(offs[-1]),
            "wp32x64_npz_sha256": sha256_file(out_p),
            "zero_bbox_used_in_cropping": True,
            "matched_strictly_by_plate_sha256_allowlist": True,
        }
        print(
            f"[R021 WP-STAGE] {s_name}: M={M} (L2..4={cert_splits[s_name]['plates_L2_to_L4']}), "
            f"sha256={cert_splits[s_name]['wp32x64_npz_sha256'][:16]}..."
        )

    mode_after = verify_holdout_seal()
    cert = {
        "round": "R021",
        "dataset_id": "DS-057-WholePlate32x64-DevOnly",
        "frame_resolution_HxW": [32, 64],
        "zero_bbox_side_information": True,
        "matched_strictly_by_plate_sha256_allowlist": True,
        "holdout_locked_opened": False,
        "holdout_mode_before": mode_before,
        "holdout_mode_after": mode_after,
        "dev_splits": cert_splits,
    }
    (ROUND_DIR / "wholeplate_dev_cert.json").write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[R021 WP-STAGE PASS] Saved rounds/R021/wholeplate_dev_cert.json")


if __name__ == "__main__":
    main()
