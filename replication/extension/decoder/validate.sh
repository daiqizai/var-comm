#!/usr/bin/env bash
# Input: path to the generated packet run (optional). Output: a fresh test folder.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
out="$(mktemp -d "$here/validation.XXXXXX")"
echo "Decoder checks in $out"
bash "$here/build.sh" "$out"
g++ -std=c++17 -O3 -Wall -Wextra -Werror "$here/example.cpp" -o "$out/example"
"$out/example"
py="${VAR_PY:-python3}"
"$py" -B "$here/check.py" "$out/receiver.so" "$out"
cmp "$here/results/synthetic.csv" "$out/synthetic.csv"
if [[ $# -gt 0 ]];then
  "$py" -B "$here/check.py" "$out/receiver.so" "$out" "$1" full
  cmp "$here/results/decoder.csv" "$out/decoder.csv"
  "$py" -B "$here/check.py" "$out/receiver.so" "$out" "$1" bench
fi
