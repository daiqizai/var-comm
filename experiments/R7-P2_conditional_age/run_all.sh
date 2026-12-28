#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
"$PY" run_stage_a.py
"$PY" run_stage_b.py
"$PY" run_stage_c.py
"$PY" check_freeze.py
"$PY" verify.py
"$PY" report.py
