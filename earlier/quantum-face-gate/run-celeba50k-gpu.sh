#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a celeba50k-gpu-training.log) 2>&1
echo 'CelebA-50k GPU quantum training'
echo '50,000 face sources + 50,000 annotated background crops'
echo 'CUDA state-vector simulation: 8 qubits, 6 layers, 32 reuploaded image features'
echo 'Identity/source-disjoint train, calibration and held-out partitions'
./train-gpu-jetson.sh \
    --celeba $HOME/datasets/celeba_50k \
    --identities data/identity_CelebA.txt \
    --background-zip data/wider-download/WIDER_train.zip \
    --annotations data/wider-download/wider_face_split/wider_face_train_bbx_gt.txt \
    --output outputs/celeba50k-quantum-gpu-20261118 \
    --epochs 20 --batch-size 2048 --layers 6 --pca-samples 4096
echo 'GPU training finished. Keep this terminal open to review results.'
read -r -p 'Press Enter to close.'
