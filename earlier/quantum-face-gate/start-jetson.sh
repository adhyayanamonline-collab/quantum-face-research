#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DEPTHAI_TELEMETRY=0 OMP_NUM_THREADS=2
system_gomp=/usr/lib/aarch64-linux-gnu/libgomp.so.1
if [[ -f "$system_gomp" ]]; then
    export LD_PRELOAD="$system_gomp${LD_PRELOAD:+:$LD_PRELOAD}"
fi
for library in "$HOME"/.local/lib/python*/site-packages/depthai.libs/libgomp*.so*; do
    if [[ -f "$library" ]]; then
        export LD_PRELOAD="$library${LD_PRELOAD:+:$LD_PRELOAD}"
        break
    fi
done
exec "$PWD/.venv/bin/python" -u infer.py \
    --device cuda \
    --weights "$PWD/../python_baseline/models/checkpoints/20180402-114759-vggface2.pt" \
    --detector "$PWD/../classical-video-recognition/live/models/face_detection_yunet_2023mar.onnx" \
    --gallery "$PWD/../classical-video-recognition/live/data/gallery.sqlite" "$@"
