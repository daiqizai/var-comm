#!/bin/bash
# Run once in a fresh k32 cache. All stages use the same pinned interpreter.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p cache/k32 checkpoints/k32
for stage in frozen moments learn infer stress cycle check evaluate summarize report verify; do
    bash run32.sh "${stage}32.py"
done
