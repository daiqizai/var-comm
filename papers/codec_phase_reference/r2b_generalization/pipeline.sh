#!/bin/bash
# Run from this directory. All caches and checkpoints are local.
set -eu
source env.sh
if [ ! -e train.pt ]; then "$PY" -u prepare.py >prepare.log 2>&1; fi
if [ ! -e odd.pt ] || [ ! -e standard.pt ]; then "$PY" -u train.py >train.log 2>&1; fi
if [ ! -e stats.pt ]; then "$PY" -u stats.py >stats.log 2>&1; fi
"$PY" -u check.py >checks.log 2>&1
"$PY" -u dev.py swin standard odd vae > dev.log 2>&1
"$PY" -u lock.py >lock.log 2>&1
"$PY" -u run.py > run.log 2>&1
"$PY" -u audit.py
"$PY" -u figures.py
"$PY" -u tables.py
"$PY" -u assemble.py
