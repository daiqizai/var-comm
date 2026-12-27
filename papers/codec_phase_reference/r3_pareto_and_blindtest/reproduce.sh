#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f cache/lock.json ]; then bash run.sh calibrate.py; fi
if [ ! -f cache/encoded.pt ]; then bash run.sh data.py; fi
bash run.sh evaluate.py
bash run.sh latency.py
bash run.sh summarize.py
bash run.sh verify.py
bash run.sh exhibit.py
