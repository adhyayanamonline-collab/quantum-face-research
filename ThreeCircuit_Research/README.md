# Three-circuit face recognition experiment

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

This independent project trains a new embedding model on frozen SFace features. All data, model files, code, the Python environment and results are local to this folder. Offline training and evaluation have no webcam or personal gallery dependency.

## Live GPU test

Double-click Live-GPU.cmd. The first three consistent views of one face become a temporary reference. Press **R** to collect fresh views labeled **Me**, **C** to clear the reference and pause registration, or **Q** or **Esc** to quit. The app saves no photos or templates. The comparison uses one person at a time without liveness checks. It never opens the working camera application's gallery.

Green means the 512-D hybrid cleared its cosine cutoff on three consecutive comparisons. Orange includes pending checks, registration and unknown faces. The other two scores show SFace and the learned circuit features separately. The values are similarities, not probabilities. Cutoffs come from the offline benchmark. With only one reference there is no runner-up margin. A reference match measures consistency with the initial face and cannot independently verify a name.

YuNet and SFace run on CPU. The OpenCL GPU simulates three four-qubit circuits with 16 blocks each. The displayed kernel time excludes preprocessing, transfers, fusion and rendering. The first live embedding is checked against a CPU simulation. This preview focuses on recognition and does not include the other application's 10-qubit detector or its blur and coverage filters.

## What the test showed

On the 400-person CelebA test, the hybrid ranked one extra photo correctly. With separately calibrated thresholds it accepted two extra known photos and two extra unknown photos. At the same observed false-accept counts, neither system consistently won. There is no clear recognition benefit from the three circuits in this run.

| Model | Top match correct / 600 | Known accepted correctly / 600 | Known rejected | Wrong name on known | Unknown accepted / 600 |
|---|---:|---:|---:|---:|---:|
| SFace 128-D | 587 (97.83%) | 572 (95.33%) | 28 | 0 | 1 (0.17%) |
| SFace + trained circuits 512-D | 588 (98.00%) | 574 (95.67%) | 26 | 0 | 3 (0.50%) |
| SFace + classical control 512-D | 587 (97.83%) | 574 (95.67%) | 26 | 0 | 4 (0.67%) |
| Circuit features without direct SFace skip 384-D | 585 | 511 | 89 | 0 | 0 |
| Classical features without direct SFace skip 384-D | 586 | 546 | 53 | 1 | 2 |

All rows use the same SFace input. Removing the skip connection still uses SFace to produce the input features. Among known queries, three were accepted correctly only by the hybrid and one only by SFace. A paired bootstrap over known identities gave a 95% interval of -0.33 to +1.00 percentage points for the change in correct acceptance. The gallery, calibration and training seed are fixed in that calculation.

The first panel reproduces the earlier test. Both SFace and the hybrid ranked 149/150 correctly (99.33%). SFace accepted 145 correctly with zero unknown accepts. The hybrid accepted 146 correctly with one unknown accept.

### Comparing equal false-accept counts

These are descriptive points obtained by sweeping scores on the test set after evaluation. Keep the separate calibration thresholds for the primary benchmark. The sweep cannot select or validate a deployment threshold.

| Unknown accepts out of 600 | SFace correct | Hybrid correct | Classical control correct |
|---:|---:|---:|---:|
| 0 | 564 | 564 | 566 |
| 1 | 574 | 571 | 570 |
| 3 | 575 | 575 | 573 |
| 6 | 577 | 578 | 576 |

## Architecture and training

1. YuNet finds the largest face. OpenCV aligns it and SFace produces a unit 128-D descriptor. The detector and SFace are frozen.
2. A new 128 by 384 linear map produces 16 groups of eight input angles for each of three branches. Each branch shares its weights across its 16 groups.
3. The four-qubit circuits use a chain, a ring and a star with a changing center. Each starts in the all-zero state. Four layers of Y rotations alternate with three networks of controlled-X gates. The first and third rotations receive four input angles each. All four layers have independent trainable offsets. There are 16 offsets per circuit and 48 total. No earlier quantum checkpoint is loaded.
4. Each four-qubit state gives four single Z expectations and four adjacent ZZ correlations. The 48 executions give 384 real features. Subtract a center fitted on training samples, then normalize. Concatenating the 128-D descriptor with half the 384-D unit vector and normalizing gives 512 dimensions. The two terms contribute 80% and 20% of pairwise cosine similarity before gallery averaging.
5. Both new models have 49,200 trainable parameters, including 49,152 in the input projection. The classical control substitutes tanh and cosine scaling for the circuits. Both optimize a supervised metric loss for the learned features and for the combined embedding. Each batch contains 50 identities and six photos per identity. AdamW ran for 18 epochs. Selection used the lowest development cross-entropy, giving epoch 17 for the quantum model and 14 for the classical model.
6. The AMD gfx90c GPU ran OpenCL state-vector simulation and adjoint differentiation. OpenCV and the PyTorch encoder, loss and optimizer ran on CPU. A separate PyTorch simulation verified measurements and gradients. The three offset vectors changed by L2 distances 0.349, 0.467 and 0.601 radians. See results/benchmark.json for the learned angles and checkpoint hashes.

## Data and matching

The sample uses six detectable images per identity from the official CelebA partitions. The script checks that identities are disjoint across partitions. The fit partition provides 1,000 training and 100 development identities. The validation partition provides 100 calibration identities. The test partition provides four panels of 100 identities. Each panel has a fresh gallery of 50 known people with three enrollment photos each. The final three photos per person give 150 known and 150 unknown queries per panel. This is four separate 50-person galleries. The development score uses all 100 development identities as known.

Ranking uses cosine similarity to normalized gallery means. Acceptance also requires a 0.05 lead over the runner-up. Each model gets a calibration threshold of 0.02 above its maximum incorrect or unknown top score, with a 0.40 floor. The thresholds were 0.45756 for SFace, 0.43566 for the quantum hybrid and 0.43073 for the classical hybrid. Unknown accepts count probe photos, which can include several photos of one person.

This is a single-seed, offline study of usable face crops. It does not evaluate missed detections, video tracking, spoofing, live recognition or performance on a quantum processor. Overlap with the original SFace pretraining identities is unknown. No existing enrollment is compatible with this new embedding by default.

## Run locally

- Double-click Benchmark.cmd to load the saved checkpoints and repeat evaluation on the local cached splits. It rewrites results/benchmark.json.
- Double-click Train.cmd to retrain both models and evaluate them. It reuses existing splits and replaces this experiment's results and checkpoints. Save a copy of results first if you want to preserve this exact run.
- The selected checkpoint is results/quantum.pt. Training curves are in results/quantum_history.json and results/classical_history.json. Device and gradient checks are in results/training.json.

To compare two photos from PowerShell in this folder, run

```powershell
.\.venv\Scripts\python.exe recognize.py "first.jpg" "second.jpg"
```

Append `--cpu` for CPU inference. This prints cosine similarities for the largest face in each photo. They are not probabilities. The benchmark thresholds were calibrated for three enrollment images and a gallery with competitors.

The original environment used Python 3.12.10. To recreate it, install requirements.txt in a fresh Python 3.12 environment. Training and evaluation require an OpenCL GPU. The local data directory contains CelebA, its identity labels and feature caches. Keep the dataset and biometric features private. Only share them where permitted by the dataset terms.
