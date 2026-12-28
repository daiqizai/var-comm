#!/usr/bin/env bash
set -eu -o pipefail
here="$(cd "$(dirname "$0")" && pwd)"
base="$(realpath "$1")"
out="$(realpath -m "$2")"
mkdir -p "$out"/{reports,logs,cache}
"${VAR_PY:-python3}" -B "$base/tools/stage.py" "$base/basis/receiver_memory_84_96" "$out"
cp -r "$base/trial/dsads98/evidence/." "$out/dsads98/evidence/"
cp "$base/trial/cut90/tables/weights.csv" "$out/cut90/tables/"
g++ -Wall -Wextra -Werror -std=c++17 -O3 -fPIC -shared -I"$out" "$here/standalone.cpp" -o "$out/cache/standalone.so"
g++ -Wall -Wextra -Werror -std=c++17 -O3 -fPIC -shared "$out/assign88/multi.cpp" -o "$out/cache/reference.so"
