#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
for library in "$HOME"/env/lib/python*/site-packages/scikit_learn.libs/libgomp*.so*; do
    if [[ -f "$library" ]]; then export LD_PRELOAD="$library"; break; fi
done
exec > >(tee -a celeba50k-gpu-local-training.log) 2>&1
echo 'CelebA-50k: local quantum circuit on CUDA, same data and reserved evaluation split'
.venv/bin/python -u train_gpu_cached.py \
    --prepared outputs/celeba50k-quantum-gpu-20261118 \
    --output outputs/celeba50k-quantum-gpu-local-20261118 --epochs 30 --batch-size 2048
echo 'Local quantum training finished.'
read -r -p 'Press Enter to close.'
