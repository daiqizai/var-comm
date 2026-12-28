#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
for test in discrete prices operate;do "${VAR_PY:-python3}" -B "$here/$test.py" "$1" "$2" >"$1/$test.log" 2>&1;done
