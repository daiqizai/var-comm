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

# All six quantitative main figures (Fig. 2-7 -> figA1..figA6) rebuild directly from pinned JSON releases.
# Supplemental plates (Fig. S1-S3) and TikZ Fig. 1 (figA0) rebuild automatically when local caches/Tectonic are present.
if [[ -f cache/v31/projection_1.npz && -f cache/step3/plate.json ]]; then
  "$PY_BIN" scripts/generate_v31_publication_figures.py --only 1 2 3 4 5 6 --reuse-plate
else
  "$PY_BIN" scripts/generate_v31_publication_figures.py --only 1 2 3 4 5 6 --skip-supp
  echo "Rebuilt all six release-driven quantitative figures (figA1..figA6); preserved tracked figA0 and figS1..figS3."
fi

"$PY_BIN" scripts/build_verified_guide_tables.py
"$PY_BIN" scripts/build_chinese_report.py
"$PY_BIN" scripts/verify_guide_numbers.py
"$PY_BIN" scripts/build_ieee_latex_manuscript.py

compile_tectonic() {
  local tbin="$1"
  (
    cd paper_ieee
    "$tbin" --only-cached --keep-logs --keep-intermediates swin_oma_flow_ieee_twc.tex || \
      "$tbin" --keep-logs --keep-intermediates swin_oma_flow_ieee_twc.tex
    "$tbin" --only-cached --keep-logs --keep-intermediates swin_oma_flow_ieee_tccn_supp.tex || \
      "$tbin" --keep-logs --keep-intermediates swin_oma_flow_ieee_tccn_supp.tex
  )
}

if [[ -n "${TECTONIC_BIN:-}" && -x "$TECTONIC_BIN" ]]; then
  compile_tectonic "$TECTONIC_BIN"
elif [[ -x "${HOME}/.local/bin/tectonic" ]]; then
  compile_tectonic "${HOME}/.local/bin/tectonic"
elif command -v tectonic >/dev/null 2>&1; then
  compile_tectonic "$(command -v tectonic)"
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  (
    cd paper_ieee
    for doc in swin_oma_flow_ieee_twc swin_oma_flow_ieee_tccn_supp; do
      pdflatex -halt-on-error -interaction=nonstopmode "${doc}.tex"
      bibtex "$doc"
      pdflatex -halt-on-error -interaction=nonstopmode "${doc}.tex"
      pdflatex -halt-on-error -interaction=nonstopmode "${doc}.tex"
    done
  )
else
  echo "[WARN] Neither tectonic nor pdflatex+bibtex found on PATH; skipping PDF TeX compile."
fi

"$PY_BIN" -m pytest tests -q
