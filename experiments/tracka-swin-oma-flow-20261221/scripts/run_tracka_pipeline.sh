#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${PY_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import torch, timm" >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1 && python -c "import torch, timm" >/dev/null 2>&1; then
    PY_BIN="$(command -v python)"
  elif [[ -x "/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python" ]]; then
    PY_BIN="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  else
    PY_BIN="$(command -v python)"
  fi
fi

cd "$EXP_DIR"
"$PY_BIN" scripts/run_phase12_train_and_eval.py --stage smoke
# Avoid replacing the Step 3 paper panels with historical single-seed data.
if [[ -f cache/v31/projection_1.npz && -f checkpoints/v31_chuco4ring_wlda_s20261234.pt ]]; then
  if [[ -f cache/step3/plate.json ]]; then
    "$PY_BIN" scripts/generate_v31_publication_figures.py --reuse-plate
  else
    "$PY_BIN" scripts/generate_v31_publication_figures.py
  fi
else
  "$PY_BIN" scripts/generate_v31_publication_figures.py --only 1 2 5 6
  echo "Preserving published panels 0, 3 and 4 without local Step 2 assets."
fi
"$PY_BIN" scripts/build_verified_guide_tables.py
"$PY_BIN" scripts/build_chinese_report.py
"$PY_BIN" scripts/verify_guide_numbers.py
"$PY_BIN" scripts/build_ieee_latex_manuscript.py

if [[ -n "${TECTONIC_BIN:-}" && -x "$TECTONIC_BIN" ]]; then
  (cd paper_ieee && "$TECTONIC_BIN" --only-cached --keep-logs swin_oma_flow_ieee_twc.tex && "$TECTONIC_BIN" --only-cached --keep-logs swin_oma_flow_ieee_tccn_supp.tex)
elif [[ -x "${HOME}/.local/bin/tectonic" ]]; then
  (cd paper_ieee && "${HOME}/.local/bin/tectonic" --only-cached --keep-logs swin_oma_flow_ieee_twc.tex && "${HOME}/.local/bin/tectonic" --only-cached --keep-logs swin_oma_flow_ieee_tccn_supp.tex)
elif command -v tectonic >/dev/null 2>&1; then
  (cd paper_ieee && tectonic --only-cached --keep-logs swin_oma_flow_ieee_twc.tex && tectonic --only-cached --keep-logs swin_oma_flow_ieee_tccn_supp.tex)
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  (cd paper_ieee && pdflatex -interaction=nonstopmode swin_oma_flow_ieee_twc.tex && bibtex swin_oma_flow_ieee_twc && pdflatex -interaction=nonstopmode swin_oma_flow_ieee_twc.tex && pdflatex -interaction=nonstopmode swin_oma_flow_ieee_twc.tex && pdflatex -interaction=nonstopmode swin_oma_flow_ieee_tccn_supp.tex && pdflatex -interaction=nonstopmode swin_oma_flow_ieee_tccn_supp.tex)
else
  echo "[WARN] Neither tectonic nor pdflatex+bibtex found on PATH; skipping PDF TeX compile."
fi

"$PY_BIN" -m pytest tests -q
