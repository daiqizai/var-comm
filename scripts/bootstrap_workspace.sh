#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
PY="${PY:-python3}"
(cd checkpoints && sha256sum -c SHA256SUMS)
"$PY" -m kronecker_rae.env
"$PY" -m pytest -q
"$PY" scripts/derive_tables.py --check
