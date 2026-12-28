#!/usr/bin/env bash
set -euo pipefail
source select76/env.sh
for pair in 'follow68/refine.cpp follow68/cache/refine.so' 'relay69/rank.cpp relay69/cache/rank.so' 'extra61/integral.cpp cut90/cache/integral.so';do
 read -r src lib <<< "$pair"
 g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror "$src" -o "$lib"
done
bash align79/build.sh
bash rows87/run.sh build
bash assign88/run.sh build
"$PY" cut90/link.py >cut90/logs/link.log
