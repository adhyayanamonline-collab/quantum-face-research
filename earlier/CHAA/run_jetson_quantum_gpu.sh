#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CHAA_GPU=1
export DISPLAY="${DISPLAY:-:1}"
export XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}"
export PYTHONPATH=.
exec $HOME/anaconda3/envs/auv2024/bin/python -u jetson_oak_live_test.py --apps face_recognition_app --frames 0 --show "$@"
