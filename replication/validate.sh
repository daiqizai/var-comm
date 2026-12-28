#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${VAR_PY:-python3}" -B verify.py --legacy
"${VAR_PY:-python3}" -B extension/verify_extension.py
