#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python}"
TECTONIC_BIN="${TECTONIC_BIN:-/root/.liulu-isolated/home/.local/bin/tectonic}"

cd "$EXP_DIR"
"$PY_BIN" scripts/run_phase12_train_and_eval.py --stage smoke
"$PY_BIN" scripts/generate_trackA_phase12_figures.py
"$PY_BIN" scripts/build_verified_guide_tables.py
"$PY_BIN" scripts/verify_guide_numbers.py
"$PY_BIN" scripts/build_ieee_latex_manuscript.py
(cd paper_ieee && "$TECTONIC_BIN" --keep-logs swin_oma_flow_ieee_twc.tex)
"$PY_BIN" -m pytest tests/test_tracka_swin_oma_flow.py -q
