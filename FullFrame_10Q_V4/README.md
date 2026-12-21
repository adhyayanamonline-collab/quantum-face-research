# V4 face detection, quantum verification and segmentation

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Run Webcam-AMD.cmd. The top bar shows how many CNN regions were proposed and how many passed the 10-qubit verifier. The original frame stays on top. The lower panel shows separate segmented crops against black. M cycles the bottom panel through crops, overlay and binary mask, + and - adjust the VQC threshold, and Q or Esc releases the camera. Webcam frames are not saved.

    .\Webcam-AMD.cmd
    .\Webcam-AMD.cmd --width 192 --detector 0.45
    .\Segment.cmd "D:\videos\example.mp4"

The webcam default scales the long edge to 128. Video input uses 256. Segment.cmd produces a silent overlay. Lower --detector to form more candidates. Components must still span at least two center cells and have a peak of 0.44. Lower --threshold to allow more of those candidates through verification. Neither setting changes the final 0.50 mask threshold.

## Design

V4 uses a private copy of the custom V3 CNN weights. Only the stem, residual blocks, merge, center head and decoder are transferred. There is no YuNet dependency. A fully classical heatmap detector proposes connected center regions at threshold 0.65. The largest 64 scores per frame are considered. Each square candidate is resampled to 48 x 48. The shared CNN extracts features and a projection maps 432 pooled features to 10 RX angles. The new three-layer 10-qubit circuit has 90 learned rotation parameters. Its two Z expectation values are the only inputs to the linear sigmoid readout. The default acceptance cutoff is 0.85. This is a learned score, not a guarantee of face presence.

The decoder receives only accepted feature slices. It predicts a 24 x 24 mask per accepted region. Overlaps use maximum probability, with no carryover from previous frames. Rejected candidates never trigger decoder work. The OpenCL circuit simulation, including gradients, and DirectML CNN use AMD graphics. The small projection and readout, postprocessing and some optimizer operations run on CPU.

## Reproduction and results

The launchers use the sibling ThreeCircuit_Research Python interpreter. Train-AMD.cmd replaces this folder's trained models and results. Compare-Videos.cmd rerenders the cached street samples. Run verify.py after rendering. V3 reference weights, data and video overlays are local copies. The original V3 checkpoint hash is checked separately.

The detector fine-tunes on 25,600 windows for one epoch. The decoder trains on 10,240 positive examples using approximate masks. The verifier uses balanced supervised crops with 18,432 training and 2,048 internal selection examples over six epochs. The CNN has seen those examples, so internal classifier scores do not measure generalization. Validation uses 128 separate WIDER face windows and 192 background windows to pick proposal geometry and the gate threshold. An early test preview exposed merged regions before this adjustment. The final comparison is exploratory. All mask metrics use automatic reference masks.

On 128 test face scenes, V4 precision was 73.42%, recall 63.25%, Dice 67.95% and IoU 51.46%. On 192 background windows, 15 contained CNN proposals and 7 retained masks after the VQC. V3 produced 16 masks on this background set. See v4_metrics.json and v3_reference.json.

The 360 sampled frames cover five four-second excerpts per city at 6 fps. The archived V3 output is on the left of each comparison and V4 on the right. Raw V4 input contains no earlier overlays. The VQC accepted 142 of 227 proposals. All 142 accepted candidates reached the decoder. No rejected candidate reached it. The gate traces store x, y, side, score and decision per proposal in model-input coordinates. Use np.unpackbits on the packed array along axis 2 to recover masks. No manual street labels are available. Small faces are often missed.

The default webcam test ran 450 frames at 28.5 FPS. The 192-pixel and lower detector cutoff checks ran 240 and 120 frames. None produced any CNN proposals. Face presence was unconfirmed. This verifies capture and detector execution only on the webcam.


Live preview cleanup runs after acceptance. It selects a central component per region, trims edges, and uses bounded GrabCut refinement on sufficiently large crops. It may trim facial edges or retain background of similar color. Segment.cmd saves the cleaned overlay. Archived evaluation and comparison videos use the raw decoder masks. Run check_preview.py to test the new preview on all 360 sampled frames.
