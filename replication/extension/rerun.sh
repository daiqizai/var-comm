#!/usr/bin/env bash
# Usage: bash rerun.sh [/path/to/replication] [fresh_destination]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
base="$(realpath "${1:-$here/..}")"
export VAR_PY="$(command -v "${VAR_PY:-python3}")"
export PYTHONDONTWRITEBYTECODE=1
if [[ $# -gt 1 ]];then mkdir "$2";out="$(realpath "$2")";else out="$(mktemp -d "$here/recompute.XXXXXXXX")";fi
echo "Fresh experiment in $out"
bash "$here/tools/stage.sh" "$base" "$out"
source "$out/select76/env.sh"
"$PY" -B "$here/tools/link.py" "$out"
bash "$here/tools/folds.sh" "$out"
"$PY" -B "$here/tools/stats.py" "$out"
"$PY" -B "$here/tools/strong.py" "$out"
diff -qr "$here/tables" "$out/reports"
echo 'Ten tables reproduced byte for byte.'
