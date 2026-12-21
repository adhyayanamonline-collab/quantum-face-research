# What changed and what the tests show

The experiments answer different questions. Segmentation scores measure overlap with generated masks. Crop classification measures whether a particular crop clears the gate. Detection counts depend on whether a detector proposed a box in the first place. Recognition evaluates which identity, if any, matches a query. Playback measures how much work fits into each second.

## 1. From crops to whole frames

[Hybrid U-Net](Hybrid_UNet/README.md) first tried a variational quantum circuit (VQC) inside a small encoder and decoder. YuNet supplied candidate crops. Four bottleneck cells each emitted ten angles. Three layers of rotations and controlled gates returned two Z measurements per cell. A learned projection connected them to the decoder. The classical control replaced the 90-parameter VQC with a 93-parameter multilayer perceptron.

On 128 held-out CelebA crops with generated targets, the AMD hybrid reached **90.18% Dice** and the independently trained classical model reached **90.65%**. Both relied on crop selection. The next step was to remove the proposal detector from inference and predict a mask across the full image.

[FullFrame V1](FullFrame_10Q/README.md) initialized from the crop model and added spatial context. Training mixed 1,536 WIDER FACE scene windows with background refinement. [V2](FullFrame_10Q_V2/README.md) introduced attention on the skip connections, residual blocks, difficult backgrounds and threshold calibration. [V3](FullFrame_10Q_V3/README.md) started with random weights and learned both masks and center heatmaps. A third training head used five CelebA landmarks. At inference the nearby center score attenuates mask probabilities.

| Configuration | Dice | IoU | Pixel precision | Pixel recall | Background windows with a mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| [V1 at 0.50](FullFrame_10Q_V2/evaluation.json) | 67.72% | 51.20% | 72.56% | 63.49% | 77/192 |
| [V2 at 0.50](FullFrame_10Q_V2/evaluation.json) | 68.11% | 51.64% | 69.38% | 66.88% | 76/192 |
| [V2 at 0.70 with filtering](FullFrame_10Q_V2/evaluation.json) | 66.35% | 49.65% | 78.62% | 57.39% | 29/192 |
| [V3 at 0.60 with filtering](FullFrame_10Q_V3/evaluation.json) | 68.62% | 52.23% | 79.29% | 60.48% | 16/192 |
| [V4 with a 0.85 gate](FullFrame_10Q_V4/v4_metrics.json) | 67.95% | 51.46% | 73.42% | 63.25% | 7/192 |

The full-frame comparison uses 128 WIDER face windows and 192 background windows. The mask references come from automatic annotation-seeded GrabCut. Dice is twice the intersection divided by the sum of predicted and reference areas. IoU divides the intersection by their union. These measurements depend on approximate masks, repeated use of evaluation data and version-specific filters. The V4 evaluation included an early test preview during development. Treat the comparison as exploratory.

V3 had the best Dice in this table. V4 left the fewest background windows with masks. Zeroing V3 circuit readings lowered Dice to 67.41%. This establishes some dependence on those readings. Quantifying a benefit would require training a matched classical alternative under the same conditions.

## 2. Moving the circuit into the acceptance decision

[V4](FullFrame_10Q_V4/README.md) transferred V3 convolutional layers and created a cascade. A CNN heatmap proposes candidates. The shared encoder processes each 48 × 48 patch. A projection maps 432 features into ten angles. The simulated circuit returns two measurements to a binary classifier. Only approved regions reach the mask decoder. On the street samples it accepted 142 of 227 candidates.

[V5](FullFrame_10Q_V5/README.md) froze the CNN and decoder, expanded the verifier input to 2,112 features and learned three classes. It used 31,208 training crops including 4,096 synthetic occlusions. Ten input rotations, three entangling layers and 90 learned rotation parameters produce three Pauli Z expectations. A learned readout converts them into non-face, partial and full scores. The full class must win and reach 0.90.

| True crop class | Predicted non-face | Predicted partial | Predicted full | Cleared gate |
| --- | ---: | ---: | ---: | ---: |
| Background | 170 | 22 | 0 | 0/192 |
| Partial | 53 | 284 | 123 | 13/460 |
| Full | 8 | 256 | 1,309 | 598/1,573 |

The [saved test](FullFrame_10Q_V5/test.json) gives **79.24%** three-class accuracy. Among 611 accepted crops, 598 were marked full (97.87%). Only 38.02% of all full crops cleared the strict cutoff. Visibility labels use pose, occlusion and image borders as proxies. These numbers exclude faces that never obtained proposals.

### Three V5 deployment paths

| Variant | Computation | Output and limitations |
| --- | --- | --- |
| [Jetson](FullFrame_10Q_V5_Jetson/README.md) | DepthAI RGB, CUDA CNN, circuit simulation, readout and decoder | OAK preview with masks. CPU handles proposals, cleanup and display. Stereo depth is unused. |
| [Laptop recognition](FullFrame_10Q_V5_Recognition/README.md) | V5 mask locates the crop, then SFace produces a normalized 128-D descriptor | Eight consistent enrollment samples. A match needs cosine similarity of at least 0.55 and a lead of 0.05. No challenge checks. |
| [C17 and OpenCL](FullFrame_10Q_V5_C/README.md) | Windows Media Foundation input, packed CNN weights, OpenCL simulation and CPU readout | Accepted and rejected boxes. Mask decoding and identity matching are omitted. |

## 3. V6 detection and playback

[V6](FullFrame_10Q_V6_C/README.md) changed the CNN center head, preserving the V5 encoder and verifier. Mining selected 1,097 difficult backgrounds and 9,712 enlarged face fragments. The native trainer fitted 24 coefficients and one bias with regularized least squares. A search at 0.625×, 1× and 1.75× maps proposals to a shared grid and suppresses duplicates.

| [WIDER internal check](FullFrame_10Q_V6_C/validation/wider.csv) | Scored boxes | Matched | Unmatched | Matched accepts |
| --- | ---: | ---: | ---: | ---: |
| Original head, single scale | 180 | 105 | 75 | 34 |
| Mined head, single scale | 63 | 53 | 10 | 22 |
| Original head, multiple scales | 509 | 215 | 294 | 59 |
| Mined head, multiple scales | 149 | 107 | 42 | 49 |

The comparison holds the CNN cutoff at 0.65 and the VQC cutoff at 0.90. It uses one-to-one matching of inset boxes at IoU ≥ 0.30 over 134 images containing 2,235 valid annotations. WIDER validation data contributed to earlier model development. This diagnostic does not estimate official average precision. The original multiscale head found more matches at a much higher proposal cost. The mined multiscale version still missed most labeled faces.

| [Street clips](FullFrame_10Q_V6_C/validation/streets.csv) | Frames | V5 proposals | V5 accepted | V6 proposals | V6 accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| New Delhi | 120 | 138 | 43 | 163 | 69 |
| Bangalore | 120 | 72 | 2 | 30 | 8 |
| Sydney | 120 | 17 | 0 | 5 | 1 |
| Total | 360 | 227 | 45 | 198 | 78 |

Each city contributed five four-second windows at 6 FPS. People can recur in adjacent frames. There are no manual labels for these clips, so a higher acceptance count alone cannot tell us whether accuracy improved.

The [optimized preview](FullFrame_10Q_V6_C/validation/video_after.log) processed all 70 frames at 31.38 FPS versus [11.44 FPS before optimization](FullFrame_10Q_V6_C/validation/video_before.log). A [310-frame headless comparison](FullFrame_10Q_V6_C/validation/new_delhi_compare.log) went from 12.20 to 35.00 FPS while preserving the JSON hash. [Timestamp-paced playback](FullFrame_10Q_V6_C/validation/video_paced.log) achieved 0.99× speed by analyzing 240 of 521 frames and skipping 281. The latter analyzed 27.37 FPS. A brief appearance can fall entirely between processed frames.

## 4. Two separate identity experiments

The [10Q camera app](Quantum_Face_10Q/RECOGNITION.md) uses a ten-qubit gate and a separate identity encoder. YuNet supplies landmarks. SFace produces 128 inputs split into 16 blocks. The adapted Quantum 3 circuits use six, six and four qubits. Each block contributes 32 projected outputs to the 512-D template. On [150 known and 150 unknown probes](Quantum_Face_10Q/identity_benchmark.json), the original embedding correctly accepted 0 known probes, the adaptation 141 and SFace 145. Each rejected all 150 unknown probes at its own calibrated threshold. This benchmark excludes live quality and spoof checks.

[ThreeCircuit Research](ThreeCircuit_Research/README.md) is an independent training experiment. It uses three four-qubit circuits with chain, ring and star connectivity. Their 384 features combine with the 128-D SFace descriptor. A classical control has the same trainable parameter count. The [saved benchmark](ThreeCircuit_Research/results/benchmark.json) uses four separate galleries of 50 known people each.

| Model | Correct first choice / 600 | Correct known accepts / 600 | Unknown accepts / 600 |
| --- | ---: | ---: | ---: |
| SFace | 587 | 572 | 1 |
| SFace plus simulated circuits | 588 | 574 | 3 |
| SFace plus classical control | 587 | 574 | 4 |

The hybrid accepted two additional known queries correctly and two additional unknowns incorrectly compared with SFace. The paired 95% interval for the change in correct acceptance was −0.33 to +1.00 percentage points. This single training seed provides no clear evidence of quantum advantage. Pretraining overlap is unknown. None of these photo tests establishes reliable access control.

## Verification during archiving

The Windows x64 C builds were rebuilt from staged source and tested with the original local arrays on an AMD gfx90c GPU. V5 agreed with all 227 saved Python proposals on boxes, labels and acceptance. V6 compatibility mode and default mode reproduced the three city totals. The rebuilt V6 WIDER check reproduced all eight rows in the archived CSV. The V5 gallery test used temporary synthetic data, and the OpenCL gradient check compared both input and weight derivatives with finite differences. Historical training, webcam, Jetson and playback measurements above come from the project records. They were not all repeated for this archive.
