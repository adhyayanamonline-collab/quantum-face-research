# Jetson Training and Runtime Benchmark

Measured on 2026-11-23 on the deployed Jetson Xavier, CUDA 11.4.

## Training-compute contract

- Model: current eight-qubit CUDA state-vector VQC and classifier head.
- Dataset recipe: 25,000 samples (12,500 CelebA faces and 12,500 CIFAR-10 non-faces).
- Split: 20,000 training and 5,000 validation samples.
- Configuration: 30 epochs, batch size 64.
- Per epoch: 313 training batches and 79 validation batches.

Two repeated synthetic-batch compute benchmarks measured:

| Measurement | Run 1 | Run 2 |
| --- | ---: | ---: |
| Mean training batch | 162.87 ms | 154.97 ms |
| Mean validation batch | 40.83 ms | 40.71 ms |
| Estimated model compute per epoch | 54.20 s | 51.72 s |
| Estimated model compute for 30 epochs | 27.10 min | 25.86 min |

This is an extrapolated **model-compute** time, not a completed dataset training run. The real archives are not installed on the Jetson. It excludes ZIP/TAR reading, image decoding, CLAHE/gamma preprocessing, PCA fitting, checkpoint/plot output and thermal throttling. A defensible full training time requires copying the exact archives and executing the complete training job.

SFace and YuNet are pretrained ONNX models and are not trained by this project. Interactive registration only computes and encrypts embeddings; it is not model training.

## Complete inference runtime

The full path was repeated on 100 frames containing a real face: YuNet detection, three-crop preprocessing, CUDA VQC, SFace embedding and encrypted-gallery cosine search.

| Stage | Mean | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| YuNet detection | 11.60 ms | 11.01 ms | 14.31 ms | 22.91 ms |
| Three-crop preprocessing + PCA | 9.24 ms | 6.51 ms | 7.75 ms | 266.14 ms |
| Eight-qubit CUDA VQC | 52.35 ms | 51.84 ms | 54.40 ms | 58.01 ms |
| SFace embedding + vector search | 24.36 ms | 23.48 ms | 28.22 ms | 43.02 ms |
| Complete face pipeline | 98.27 ms | 94.24 ms | 101.42 ms | 391.05 ms |

Mean complete throughput: **10.18 processed face frames/second**.

The first preprocessing pass produced the 266 ms outlier. Median and p95 better describe steady-state latency.

## Camera-only observation

On 120 real OAK frames with no face visible, YuNet plus control flow measured 34.83 ms mean and 50.30 ms p95, or 28.71 frames/s. Because no face was present, this run did not invoke VQC or SFace and is not the complete-pipeline number.

Raw evidence:

- `jetson_benchmark_camera.json`
- `jetson_benchmark_full.json`
- Benchmark program: `benchmark_jetson.py`
