# Hybrid 10-qubit U-Net

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Open the three MP4 files in results. Each is a silent 20-second montage at 6 fps. Teal pixels mark predicted facial regions. The inset enlarges the widest proposal in the frame and can switch subjects. Each city PNG shows examples from separate clips. The NPZ stores thresholded 64 x 64 masks in frame and proposal order. Use the corresponding *_sample.json boxes (x0,y0,x1,y1, end exclusive) on 960 x 540 frames. The overlay thresholds probabilities after resizing, so edges can differ slightly from resized binary masks.

## Reproduce locally

Run Test-Videos.cmd to reuse cached frames and the trained amd_hybrid.pt. Run Train-AMD.cmd to retrain both branches, replacing checkpoints and results. Scripts use the sibling ThreeCircuit_Research Python 3.12 environment read-only (torch 2.2.2, numpy 1.26.4, opencv-contrib-python 4.11.0.86, pyopencl 2026.1.5). DirectML is isolated in deps. The local wheel declares torch 2.2.1, so this tested environment has a patch version mismatch. No camera, gallery or identity data are required. From this folder, run sample.py using that interpreter to resample all three original MP4s in the parent directory.

## Design and limits

* prepare.py selects 1,536 local CelebA images detected by YuNet at 0.82. An ellipse seeds two GrabCut iterations. These automatic targets can include hair or exclude facial regions. The split uses unique files, with 1,280 training, 128 validation and 128 test images. No identity separation is guaranteed. No street frames are used for training.
* model.py uses two encoder stages, skip connections and two decoder stages. Four spatial cells at the bottleneck each supply ten learned angles to a shared 10-qubit circuit. Three rotation and CNOT layers have 90 trainable parameters. Two Z readings per cell feed the decoder through a learned projection. The classical control substitutes a 93-parameter MLP. Both train for eight epochs using Adam, binary cross entropy plus soft Dice loss and the same augmentation sequence. Selection uses maximum validation Dice. Scores aggregate pixels over the held-out images at threshold 0.5.
* AMD DirectML runs convolutions. OpenCL simulates the circuit and its gradients on the AMD GPU. Data preparation, loss and some optimizer work run on CPU. Video rendering uses CPU convolutions and OpenCL quantum simulation. Training logs are in amd.log. Files with amd_ prefixes are the main results. Unprefixed model checkpoints and metrics are the earlier CPU-convolution experiment.
* sample.py uses YuNet at 0.70, minimum proposal width 14 pixels, on four-second windows starting at 5%, 18%, 32%, 48% and 61% of each source. The Sydney file produced decode errors at 90%. All output masks depend on YuNet proposals. Missed faces cannot be segmented and false detections may receive masks. Counts are repeated observations, not unique people. No manual street masks are available for scoring. Per-city throughput excludes detection, decoding, cropping and rendering.
* check.py zeros both circuit outputs after training. This tests dependence on the circuit. Only the independently trained classical control addresses relative performance, and a single run with automatic targets cannot demonstrate quantum advantage.

## Measured results

| AMD training run | Test Dice | IoU | Pixel accuracy |
| --- | ---: | ---: | ---: |
| Hybrid | 90.18% | 82.11% | 94.17% |
| Classical | 90.65% | 82.89% | 94.48% |

Zeroing the VQC readings changed 3,299 of 524,288 pixel decisions. Dice fell from 0.901783 to 0.901744. The classical control scored slightly higher. These numbers describe agreement with generated masks. A Bangalore example in results/preview.png shows a false positive on hair. Testing covered 120 sampled frames per video, with 78 Sydney, 289 Bangalore and 442 New Delhi proposals.
