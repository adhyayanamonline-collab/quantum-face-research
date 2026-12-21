#!/bin/bash
set -eu
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:1}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
exec "$HOME/anaconda3/envs/auv2024/bin/python" -u live.py "$@"
