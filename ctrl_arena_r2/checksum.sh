#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --check --quiet SHA256SUMS
