#!/usr/bin/env bash
set -euo pipefail
source select76/env.sh
for s in 'MHEALTH PAMAP2' 'PAMAP2 MHEALTH';do
 read -r src test <<< "$s"
 "$PY" proxy95/proxy.py "$src" "$test" all
 "$PY" proxy95/proxy.py "$test"
done
