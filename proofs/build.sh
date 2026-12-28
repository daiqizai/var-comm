#!/usr/bin/env bash
# TeX Live with IEEEtran, AMS fonts, PSNFSS Times, booktabs, cite, graphics and hyperref.
set -euo pipefail
cd "$(dirname "$0")"
for format in review reading; do
  if command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -interaction=nonstopmode -halt-on-error "$format.tex"
  elif command -v pdflatex >/dev/null 2>&1; then
    for i in 1 2 3;do pdflatex -interaction=nonstopmode -halt-on-error "$format.tex";done
  else
    tectonic --keep-logs "$format.tex"
  fi
  if grep -E 'Overfull|undefined references|Citation .*undefined|Missing character' "$format.log";then exit 1;fi
done
