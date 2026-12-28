#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "$1")"
mkdir -p "$out"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -fstack-usage -shared "$here/test.cpp" -o "$out/receiver.so"
