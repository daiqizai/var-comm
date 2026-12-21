#!/usr/bin/env python3
"""Verify zero symbolic links inside the Route B experiment and results directories on PFS."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TARGETS = [
    ROOT / "experiments/routeB-swin-nq-uclr-20261221",
    ROOT / "results/routeB_swin_nq_uclr_20261221",
]

def main() -> int:
    links = []
    for base in TARGETS:
        if not base.exists():
            continue
        for p in [base, *base.rglob("*")]:
            if p.is_symlink():
                links.append(str(p))
    if links:
        print("SYMLINKS FOUND:", links)
        return 1
    print("PASS: 0 symlinks in Route B PFS directories.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
