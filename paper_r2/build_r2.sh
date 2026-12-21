#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/.tmp" MPLCONFIGDIR="$PWD/.cache/mpl"
mkdir -p "$TMPDIR"
compiler="$COMPILE_TEX"
python="$PYTHON"
if [[ -z "$compiler" ]]; then compiler=compile-tex; fi
if [[ -z "$python" ]]; then python=python3; fi
if [[ " $* " == *" --derive "* ]]; then
    "$python" derive_tables_r2.py
    "$python" make_response.py
    "$python" verify_r2.py
fi
if [[ " $* " == *" --check-figures "* ]]; then
    "$python" replay_figures.py
fi
for name in main_double main_single response_to_reviewers_r2; do
    "$compiler" --keep-logs -r 3 -C "$name.tex"
    if grep -Ei '^!|undefined (references|citations)|LaTeX Warning|Overfull|Missing character:|LaTeX Error' "$name.log"; then
        exit 1
    fi
    grep 'Output written' "$name.log"
done
cp main_double.pdf manuscript_doublecolumn.pdf
cp main_single.pdf manuscript_singlecolumn.pdf
