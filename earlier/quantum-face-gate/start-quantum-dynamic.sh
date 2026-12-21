#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DEPTHAI_TELEMETRY=0 OMP_NUM_THREADS=2
for library in "$HOME"/.local/lib/python*/site-packages/depthai.libs/libgomp*.so*; do
    if [[ -f "$library" ]]; then
        export LD_PRELOAD="$library${LD_PRELOAD:+:$LD_PRELOAD}"
        break
    fi
done
exec "$PWD/.venv/bin/python" -u dynamic_quantum.py "$@"
