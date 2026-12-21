#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
{
    find . -maxdepth 1 -type f \( -name "*.py" -o -name "*.sh" -o -name "*.json" -o -name "summary_*.md" \) ! -name "trajectories_r2.json" -printf "%P\0"
    find filmstrip_hd720 -maxdepth 2 -type f \( -name "manifest.json" -o -name "*.png" \) -print0
} | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum --check --quiet SHA256SUMS
