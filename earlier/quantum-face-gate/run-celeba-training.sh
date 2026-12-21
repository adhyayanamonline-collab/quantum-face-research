#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
exec > >(tee -a celeba-dynamic-training.log) 2>&1
echo 'CelebA quantum face detector: preparing 1000 face and 1000 background crops'
echo 'Faces: aligned CelebA. Backgrounds: annotation-excluded WIDER regions.'
echo 'Classifier: 8 qubits, 3 entangling layers, direct Z measurement; no learned classical head.'
if [[ ! -f data/celeba-dynamic-20261118/preparation.json ]]; then
    .venv/bin/python -u prepare_celeba.py \
        --celeba $HOME/datasets/celeba_imgs \
        --background-zip data/wider-download/WIDER_train.zip \
        --annotations data/wider-download/wider_face_split/wider_face_train_bbx_gt.txt \
        --output data/celeba-dynamic-20261118 --count 1000
fi
./train-jetson.sh --data data/celeba-dynamic-20261118 --crops \
    --output outputs/celeba-quantum-dynamic-20261118 --measurement-head --epochs 25 --batch-size 32
echo 'Training finished. Results saved in outputs/celeba-quantum-dynamic-20261118.'
read -r -p 'Press Enter to close this training terminal.'
