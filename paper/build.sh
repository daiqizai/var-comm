#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
TECTONIC_BIN="${TECTONIC_BIN:-tectonic}"
if ! command -v "$TECTONIC_BIN" >/dev/null 2>&1; then
  echo "ERROR: tectonic binary not found (set TECTONIC_BIN or install tectonic/TeXLive)" >&2
  exit 1
fi
"$TECTONIC_BIN" --outdir "$SCRIPT_DIR" "$SCRIPT_DIR/main.tex"
echo "Built: paper/main.pdf"
