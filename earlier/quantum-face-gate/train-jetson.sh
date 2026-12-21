#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
# Load sklearn's OpenMP runtime before OpenCV consumes ARM's static TLS slots.
for library in "$HOME"/env/lib/python*/site-packages/scikit_learn.libs/libgomp*.so*; do
    if [[ -f "$library" ]]; then
        export LD_PRELOAD="$library${LD_PRELOAD:+:$LD_PRELOAD}"
        break
    fi
done
exec "$PWD/.venv/bin/python" -u train.py "$@"
