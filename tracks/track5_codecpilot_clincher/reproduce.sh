#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache
for job in validate_codec optimize evaluate_swin evaluate_flow summarize_track5 verify; do
    ./python5.sh "$job.py" 2>&1 | tee "cache/$job.log"
done
