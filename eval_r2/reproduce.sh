#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ./env.sh
workers=${WORKERS:-24}
[[ "$workers" -ge 1 && "$workers" -le 24 ]]
"$PY" awgn_bracket.py "$workers"
"$PY" ppv_len_model_r2.py
"$PY" phase_r2.py
"$PY" test_r2.py
"$PY" conv_r2.py reuse
"$PY" conv_r2.py run "$workers" x264 x265 vvenc
"$PY" source_rd_r2.py "$workers"
"$PY" conv_r2.py export "$workers"
"$PY" test_r2.py --exports
"$PY" report_r2.py
sha256sum ./*.sh ./*.py ./*.json ./*.md > SHA256SUMS
sha256sum --check SHA256SUMS
