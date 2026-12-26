#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/wave3_env.sh
"$PY" -u tests/test_wave3.py
"$PY" -u experiments/run_exp4b_tele_matryoshka_mimo.py
"$PY" -u experiments/run_exp5b_orthoroute_dissection.py
"$PY" -u experiments/summarize_wave3.py
"$PY" -u experiments/verify_wave3.py
"$PY" -u experiments/plot_wave3.py
