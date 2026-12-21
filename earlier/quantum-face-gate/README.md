# Eight-qubit quantum face gate

> **Archive note** · See the [setup guide](../../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

## CelebA-50k CUDA retraining

The expanded run uses every image in `~/datasets/celeba_50k` as a face
source, plus 50,000 background crops outside annotated WIDER faces. Whole CelebA
images are never mislabeled as Non-face. The official identity annotation file
is checksum-verified against torchvision's published MD5. Identities and
background source images stay in separate train/calibration/held-out partitions.
The full corpus has 64,103 training, 15,902 calibration and 19,995 held-out samples;
reserved samples are not used in gradient updates.

The initial CUDA candidate is an eight-qubit, six-layer state-vector model with 32 features
reuploaded in blocks of eight. It uses RX, Rot and CNOT gates and directly measures
the probability that wire zero is 1. It has no classical learned output head.
`torch_quantum.py` implements these gates using PyTorch complex tensors on CUDA.
Both predictions and input/weight gradients were checked against PennyLane on
the Jetson. This is **GPU simulation of a quantum circuit**, not quantum hardware.
The GPU is used for circuit evaluation, loss and differentiation; image decoding,
CLAHE and PCA fitting/encoding remain CPU operations.

The dense candidate learned poorly despite useful input features. A second
design, `LocalStateVectorVQC`, uses four layers, trainable RY encoding scales,
local controlled-RY entanglers, and the direct mean of eight qubit measurement
probabilities. It has 144 trainable gate parameters and no learned classifier
head. Its outputs and gradients also passed PennyLane equivalence tests on
CPU and CUDA. It reuses the exact prepared corpus and evaluation split through
`train_gpu_cached.py`, avoiding repeated image preprocessing. Candidate selection
uses calibration performance; held-out results are not used to train the circuit.

Unlike the old model's eight globally scaled PCA features, the new model retains
32 PCA features, scales each by its training variance and maps with `2*atan(z)`.
PCA is fitted to a random 4,096-sample training-only subset, avoiding an in-memory
100,000-by-16,384 pixel matrix. All 100,000 examples are then encoded. Focal loss
emphasizes difficult examples, with extra penalty for non-face mistakes. Model
selection uses calibration AUC, and the held-out partition is evaluated afterward.

```bash
cd ~/Classical-Face-Recognition/quantum-face-gate
# Opens in the Jetson's visible terminal in the deployed workflow:
./run-celeba50k-gpu.sh
# The local circuit reuses that prepared corpus:
./run-celeba50k-gpu-local.sh
# Verify exact circuit outputs and gradients on CPU/CUDA:
.venv/bin/python -m unittest -v test_torch_quantum
# After training and whole-frame calibration:
./start-quantum-dynamic.sh --bundle outputs/celeba50k-quantum-gpu-local-20261118 --oak --device cuda --batch-size 512
```

`calibrate_gpu_scanner.py` chooses a frame-level threshold from maximum window
scores on reserved face-free background frames, then tests separate sources.
This addresses the amplification of crop false alarms when scanning hundreds of
windows. Aligned CelebA landmarks can check whether predicted boxes actually
cover the nose and at least four of five facial landmarks. These checks remain
limited: negatives are generated background crops, positives are portrait images,
and neither represents independent natural Jetson camera recordings. Larger data
and GPU execution do not guarantee reliable detection.

The live monitor and terminal use titles `CelebA 50k | GPU Quantum Training` and
`CelebA 50k CUDA Training | Jetson`. The new bundle is saved separately from all
earlier models. CUDA availability and the actual parameter/state-vector device
are recorded in training progress, along with epoch times and peak CUDA memory.

## New CelebA continuous quantum detector

`dynamic_quantum.py` implements the requested continuous Face / Non-face mode.
It does not import YuNet, Haar, FaceNet, the enrollment gallery, or name matching.
There is no registration. It accepts only the new `--measurement-head` model.

```text
Camera -> fixed multiscale windows -> grayscale / CLAHE / gamma / resize
       -> training-only PCA (8 features) -> RX angle encoding (8 qubits)
       -> 3 entangling layers -> direct Z measurement -> calibrated threshold
       -> deterministic overlap suppression -> Face detected / No face detected
```

The classifier has 72 trainable circuit parameters and no trainable classical
output head. Camera access, window enumeration, PCA, preprocessing, thresholding,
display and optimization remain classical operations. The circuit is simulated
on the Jetson CPU, not executed on physical quantum hardware. This is face
detection, not whole-body person detection; an obscured/back-facing person may
produce no face detection. A crop classifier with sliding windows is experimental
and is not equivalent to a trained object detector.

The new dataset uses 1,000 fixed central face crops from aligned CelebA images
and 1,000 annotation-excluded background regions from WIDER training images.
CelebA supplies **all positive examples**; it does not supply a Non-face class.
CelebA identities are grouped across train/calibration/test. Backgrounds are
grouped by source image. Generated background labels have not been exhaustively
reviewed and can contain annotation omissions. The initial run uses 25 epochs.

On the Jetson monitor, `training_monitor.py` shows the actual training loss,
epoch, training accuracy and counts. A visible terminal logs the same run.
The calibration partition supplies a threshold from its 99th-percentile negative
scores; the final held-out partition is not used to choose the threshold.
Crop false-positive rates do not directly establish whole-frame false-alarm rates.

```bash
cd ~/Classical-Face-Recognition/quantum-face-gate
# The training monitor and terminal were opened on the connected monitor.
# Start dynamic detection after the new bundle is complete:
./start-quantum-dynamic.sh --bundle outputs/celeba-quantum-dynamic-20261118 --oak
# A finite on-device smoke test:
./start-quantum-dynamic.sh --bundle outputs/celeba-quantum-dynamic-20261118 --oak --headless --frames 3
```

Every processed frame scores all fixed windows, including background regions.
The processing worker automatically selects the latest camera frame, without a
capture key. The window displays analyzed frames and their result age. It does
not draw stale detections on fresh unprocessed frames. Press Q to exit. Camera
capture FPS is not quantum analysis FPS; each result logs measured scan latency.
Smaller faces than the fixed windows, unusual poses, and unfamiliar backgrounds
can be missed or misclassified. The existing snapshot app below is preserved as
a separate historical workflow.

Training and inference for the earlier Face/Non-face VQC: eight RX-encoded features,
three StronglyEntanglingLayers, two Pauli-Z expectations, and a 2-to-2 linear head.
Execution uses PennyLane `default.qubit` on a classical CPU, not quantum hardware.
YuNet proposes boxes; the quantum model filters crops. FaceNet and the existing
gallery optionally identify accepted faces. This gate cannot recover faces YuNet misses.

## Windows environment

From `D:\Quantum`:

```powershell
python -m venv --system-site-packages .venv-quantum-gate
.\.venv-quantum-gate\Scripts\python.exe -m pip install -r quantum-face-gate\requirements.txt
.\.venv-quantum-gate\Scripts\python.exe -m unittest discover -s quantum-face-gate -p test_pipeline.py -v
```

The local environment reuses installed PyTorch/OpenCV. Optional recognition also
needs the existing `facenet_pytorch`, FaceNet checkpoint and matching local gallery.
OAK capture requires DepthAI and the Jetson's library preload configuration.
This environment's pinned package versions were selected for Windows Python 3.14;
they are not a tested installation recipe for the Jetson's older Python/CUDA stack.

## Dataset choice and preparation

Use **WIDER FACE** as the public face source. Download **training images** and
**face bounding-box annotations** from the official project:
https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html
Follow the dataset's terms. The software does not download the dataset automatically.

Extract the files, then prepare an initial 1,000 face / 1,000 background crop pilot:

```powershell
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\prepare_wider.py --images "D:\Quantum\datasets\WIDER_train\images" --annotations "D:\Quantum\datasets\wider_face_split\wider_face_train_bbx_gt.txt" --output "D:\Quantum\datasets\quantum-pilot" --limit 1000
```

The paths above are the intended extraction layout, not already installed data.
Preparation skips invalid, heavily occluded and <36-pixel faces. Background crops
exclude all annotated face boxes plus a margin. **Review `nonfaces/` and delete any
crop containing an unannotated human face.** Do not add registered-person names:
the labels are only Face=1 and Non-face=0. Crop names preserve source-image groups.
Inspect `preparation.json`; crowd images may yield fewer backgrounds than requested.

An alternative is manually reviewed face/background crops in `faces/` and `nonfaces/`.
Use `<source-or-session>__<crop>.jpg` filenames to keep related crops together in the
split; for camera footage, use the same group for every frame from one recording.
Without this convention, arbitrary manual crops are split by unique image content.
Do not treat neighboring video frames as independent train/test data.

## Train

```powershell
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\train.py --data "D:\Quantum\datasets\quantum-pilot" --crops --output "D:\Quantum\outputs\quantum-face-pilot" --epochs 10
```

Start with 10 epochs to measure runtime and learning behavior; the earlier full
configuration used 100 epochs (`--epochs 100`). Quantum simulation can be slow.
For unprepared original photos, omit `--crops`: Haar supplies the largest face and
non-face inputs use a centre crop. Review all non-face input images beforehand.

All paths below are inside the new output bundle:

- `weights.pt`: VQC and classical output-head weights.
- `preprocess.npz`: PCA mean/components and training angle min/max; no pickle needed.
- `metadata.json`: architecture, preprocessing version, package versions and held-out metrics.
- `split.csv`: exact sample paths, labels, source groups and train/held-out assignment.
- `history.json`: per-epoch training losses.

Data is split by source **before** PCA or angle scaling is fitted. Only training
data determines PCA and scaling. A fixed 0.5 probability threshold is used; it is
not calibrated. The held-out partition is evaluated once after training; if tuning
against it, reserve a new independent test set. Splits are source-disjoint, not
guaranteed identity-disjoint. Report accuracy, ROC AUC and the confusion matrix as
**crop classification**, not full-frame detection accuracy or identity recognition.

## Infer on a crop, full image, or camera

```powershell
# Direct Face/Non-face inference on an already cropped patch
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\infer.py --bundle outputs\quantum-face-pilot --patch "crop.jpg"

# YuNet boxes -> quantum crop gate -> annotated image and JSON detections
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\infer.py --bundle outputs\quantum-face-pilot --image "test.jpg" --output outputs\quantum-test.jpg

# Camera preview; C captures and processes, L returns to preview, Q quits
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\infer.py --bundle outputs\quantum-face-pilot --camera 0

# Add the existing FaceNet/gallery identity recognition stage
.\.venv-quantum-gate\Scripts\python.exe quantum-face-gate\infer.py --bundle outputs\quantum-face-pilot --camera 0 --recognize --gallery "D:\Quantum\classical-video-recognition\live\data\gallery.sqlite"
```

Use `--detector`, `--weights` and `--gallery` for device-specific model locations.
Use `--oak` in place of `--camera 0` on a compatible Jetson environment.
The camera uses manual snapshots, as in the earlier integration; this is not a
benchmarked continuous quantum video recognition implementation. `--recognize`
uses snapshot matching at cosine 0.65 and identity margin 0.15. Existing enrollment
data is read and remains intact.

## Differences from the original pasted script

The quantum architecture is unchanged. PCA/scaling now fit only the training set,
their parameters are saved, and training uses small batches. Enhancement runs on
each crop, identically for training/inference, to avoid full-frame CLAHE context
differences. These deliberate changes require retraining: old weights/PCA do not
constitute a compatible bundle. Existing unrelated ten-qubit QCNN files are not used.

Synthetic tests verify optimization, gradients, artifact reload and inference
consistency. They do not train or validate a usable face classifier. A reviewed
real dataset and independent camera tests are still required before deployment.

Circuit API reference: https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html

## Connected Jetson

Deployed folder: `~/Classical-Face-Recognition/quantum-face-gate`.
The separate `.venv` shares the existing CUDA PyTorch via a `.pth` file and adds
the simulator versions in `requirements-jetson.txt`. Six functional tests passed
on the Jetson. Do not install the Windows requirements into its CUDA environment.

```bash
cd ~/Classical-Face-Recognition/quantum-face-gate
.venv/bin/python -m unittest -v test_pipeline
# ARM OpenMP preload is handled by the training launcher:
./train-jetson.sh --data data/local-pilot --crops --output outputs/new-model --epochs 10 --batch-size 8
# After training the local pilot bundle:
./start-jetson.sh --bundle outputs/local-pilot --oak --recognize
```

`prepare_local_pilot.py` can use existing CelebA images plus explicitly reviewed
face-free backgrounds for a small smoke dataset. It preserves source groups in
filenames. This convenient local pilot does not replace WIDER FACE preparation,
hard-negative collection, or independent camera evaluation.
