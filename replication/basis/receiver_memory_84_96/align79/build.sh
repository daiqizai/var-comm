#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tables cache
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared ../strong72/wire.cpp -o cache/wire.so
