#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:0}"
exec $HOME/anaconda3/envs/auv2024/bin/python jetson_live_oak.py "$@"
