#!/usr/bin/env python3
"""One-command workspace bootstrapper for freshly cloned `codex/routeB-swin-nq-uclr` checkouts.

Usage after `git clone -b codex/routeB-swin-nq-uclr https://github.com/daiqizai/var-comm.git`:
  python3 experiments/routeB-swin-nq-uclr-20261221/scripts/bootstrap_workspace.py
  # Or after training new checkpoints to persist them back into the shared PFS vault:
  python3 experiments/routeB-swin-nq-uclr-20261221/scripts/bootstrap_workspace.py --sync-to-vault
  # Or on an external non-PFS workstation to fetch public Kodak24 PNGs:
  python3 experiments/routeB-swin-nq-uclr-20261221/scripts/bootstrap_workspace.py --download-kodak
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
SRC_DIR = EXP_ROOT / "src"
for _p in (str(THIS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from swin_nq_routeB import formal_common as fc


def _copy_if_missing_or_newer(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if (not dst.exists()) or (src.stat().st_mtime > dst.stat().st_mtime + 1.0):
        shutil.copy2(src, dst)
        return True
    return False


def sync_to_vault(vault: Path) -> None:
    print(f"[Bootstrap] Syncing local runtime checkpoints & portable assets -> vault {vault}", flush=True)
    (vault / "trackB_tccn_rev/ckpts").mkdir(parents=True, exist_ok=True)
    (vault / "trackB_clean_v3/ckpts").mkdir(parents=True, exist_ok=True)
    (vault / "trackB_formal/ckpts").mkdir(parents=True, exist_ok=True)
    (vault / "cache").mkdir(parents=True, exist_ok=True)
    (vault / "assets/kodak24").mkdir(parents=True, exist_ok=True)

    for pt in sorted((fc.FORMAL_ROOT / "trackB_tccn_rev/ckpts").glob("*")):
        if pt.is_file():
            _copy_if_missing_or_newer(pt, vault / "trackB_tccn_rev/ckpts" / pt.name)
    for pt in sorted((fc.FORMAL_ROOT / "trackB_clean_v3/ckpts").glob("*.pt")):
        _copy_if_missing_or_newer(pt, vault / "trackB_clean_v3/ckpts" / pt.name)
    for pt in sorted((fc.FORMAL_ROOT / "trackB_formal/ckpts").glob("*.pt")):
        _copy_if_missing_or_newer(pt, vault / "trackB_formal/ckpts" / pt.name)
    for cf in sorted(fc.CACHE_LOCAL.glob("*")):
        if cf.is_file():
            _copy_if_missing_or_newer(cf, vault / "cache" / cf.name)
    if fc.SWIN_CKPT.exists():
        _copy_if_missing_or_newer(fc.SWIN_CKPT, vault / "assets/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model")
    if (fc.AUDIT_DIR / "inputs").exists():
        for kp in sorted((fc.AUDIT_DIR / "inputs").glob("kodim*.png")):
            _copy_if_missing_or_newer(kp, vault / "assets/kodak24" / kp.name)
    if (fc.ASSET_LOCAL / "imagenet_clean300.npz").exists():
        _copy_if_missing_or_newer(fc.ASSET_LOCAL / "imagenet_clean300.npz", vault / "assets/imagenet_clean300.npz")
    print("[Bootstrap] Vault sync complete!", flush=True)


def restore_from_vault(vault: Path) -> int:
    copied = 0
    if not vault.exists():
        return 0
    print(f"[Bootstrap] Restoring runtime weights & caches from vault {vault} ...", flush=True)
    for sub in ("trackB_tccn_rev/ckpts", "trackB_clean_v3/ckpts", "trackB_formal/ckpts", "cache", "assets", "assets/kodak24"):
        src_d = vault / sub
        if not src_d.exists():
            continue
        for f in sorted(src_d.glob("*")):
            if f.is_file():
                if _copy_if_missing_or_newer(f, fc.FORMAL_ROOT / sub / f.name):
                    copied += 1
    return copied


def download_kodak24() -> None:
    kd = fc.ASSET_LOCAL / "kodak24"
    kd.mkdir(parents=True, exist_ok=True)
    for i in range(1, 25):
        dst = kd / f"kodim{i:02d}.png"
        if dst.exists():
            continue
        url = f"https://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png"
        print(f"  Downloading {url} -> {dst}", flush=True)
        urllib.request.urlretrieve(url, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vault", type=str, default=str(fc.PFS_VAULT_DIR))
    parser.add_argument("--sync-to-vault", action="store_true")
    parser.add_argument("--download-kodak", action="store_true")
    args = parser.parse_args()

    vault = Path(args.vault)
    # 1. Auto-compile embedded 5G NR LDPC C++ decoder
    so_path = fc.Authentic5GNRLDPCEngine._ensure_nr_decode_so()
    print(f"[Bootstrap] Verified compiled C++ 5G NR LDPC decoder: {so_path}", flush=True)

    # 2. Verify embedded SwinJSCC architecture instantiation (zero external vendor needed)
    m_cpu = fc.build_official_swinjscc(pretrained=False, device="cpu")
    n_p = sum(p.numel() for p in m_cpu.parameters())
    print(f"[Bootstrap] Verified embedded SwinJSCC backbone: {n_p:,} params", flush=True)
    del m_cpu

    if args.download_kodak:
        download_kodak24()

    if args.sync_to_vault:
        sync_to_vault(vault)
    else:
        n_restored = restore_from_vault(vault)
        print(f"[Bootstrap] Restored/updated {n_restored} runtime asset(s) into {fc.FORMAL_ROOT}", flush=True)

    # 3. Print clear readiness report
    tccn_ckpts = sorted((fc.FORMAL_ROOT / "trackB_tccn_rev/ckpts").glob("*.pt"))
    clean_ckpts = sorted((fc.FORMAL_ROOT / "trackB_clean_v3/ckpts").glob("*.pt"))
    kodak_ok = len(list(((fc.ASSET_LOCAL / "kodak24") if (fc.ASSET_LOCAL / "kodak24").exists() else (fc.AUDIT_DIR / "inputs")).glob("kodim*.png"))) == 24
    swin_ok = (fc.ASSET_LOCAL / "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model").exists() or fc.SWIN_CKPT.exists()
    im300_ok = (fc.ASSET_LOCAL / "imagenet_clean300.npz").exists() or (fc.SEMTRACK_ROOT / "review_v32_20261208/inputs/original_u8.npy").exists()
    print(
        f"[Bootstrap Status] tccn_rev_ckpts={len(tccn_ckpts)} | clean_ckpts={len(clean_ckpts)} | swin_pretrained={swin_ok} | kodak24={kodak_ok} | imagenet_clean300={im300_ok}",
        flush=True,
    )


if __name__ == "__main__":
    main()
