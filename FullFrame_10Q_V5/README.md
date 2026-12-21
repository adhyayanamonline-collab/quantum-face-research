# V5 full-visibility gate

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Start Webcam-AMD.cmd to preview the original frame above the cleaned, accepted face crops. M switches the bottom view, Q or Esc exits, and + or - changes the full-face cutoff. Webcam frames are never written to disk. If another camera application is running it may reduce throughput or prevent camera access.

    .\Webcam-AMD.cmd
    .\Webcam-AMD.cmd --width 192
    .\Segment.cmd "D:\videos\example.mp4"

The camera default uses 128 pixels on the long edge and file input uses 256. Segment.cmd saves a silent overlay. --detector adjusts the CNN proposal threshold. --threshold adjusts only the full-class confidence requirement. Lowering it may allow more partially covered faces.

## Model

A private copy of our V4 CNN proposes candidates, extracts spatial features from 48 x 48 crops and supplies the frozen mask decoder. No YuNet is used. A newly trained projection maps 2,112 CNN features to ten RX angles. A 10-qubit circuit with 90 trainable rotation parameters and three entangling layers outputs three Pauli Z expectations. A learned linear map and softmax convert these readings into scores ordered non-face, partial and full. No CNN score bypasses this gate. A crop reaches the decoder only when full wins and the full score is at least 0.900. Confirmed masks then undergo the same edge cleanup used for the V4 live display.

AMD DirectML runs the CNN. AMD OpenCL runs the circuit simulation and gradients. The projection, readout, optimizer, camera handling and postprocessing run on CPU. The fourth float in the OpenCL measurement buffer is padding. check_gpu.py compares analytical and numerical gradients.

## Experiment

31,208 gate training crops include 10,240 background windows, 3,680 partially visible or atypical-pose faces, 4,096 synthetically covered faces and 13,192 full-face examples. WIDER FACE annotations approximate visibility using occlusion, pose and border checks. Normal pose without annotated occlusion and with a box inside the source frame counts as full. This is not a guarantee that every facial feature is visible. WIDER validation images were split by source file for development and testing. The supplied screenshot was tested after calibration and never used in training or selection.

Nine training epochs were run. The first checkpoint had the lowest class-balanced development loss. A loading error after training was fixed and calibration was rerun on the saved weights. The default cutoff maximizes validation full-face acceptance subject to accepting at most 5% of partial crops and 2% of backgrounds. On the held-out crop classification set the three-class accuracy was 79.24%. At the calibrated cutoff the gate accepted 0/192 background crops, 13/460 partial crops and 598/1,573 full crops. These are gate-level results, not end-to-end mask accuracy. The strict threshold misses many valid faces.

The screenshot generated no mask at widths 128, 160, 192, 256 or 320. At 160 the top prediction was full but scored only 0.740. All 360 street frames were processed independently without using V4 decisions. The prior V4 overlay appears only in the left comparison panel. Each city montage contains five four-second samples at 6 fps. Sydney, Bangalore and New Delhi passed 0, 2 and 43 candidates respectively. No hand-labeled visibility ground truth is available on these videos.

## Files

Train-AMD.cmd retrains the gate from cached feature tensors and replaces V5 results. Use the sibling ThreeCircuit_Research Python environment. To rebuild cached data run dataset.py then features.py from this directory. Use train.py --evaluate for calibration and testing only. check_image.py accepts an image path and writes scores to image_test.json. Compare-Videos.cmd regenerates sampled videos. verify.py checks each decision against its three scores, rejects masks on frames without accepted candidates, compares model hashes and checks V4 file hashes. test.json contains the confusion matrix in non-face, partial, full order, with true classes on rows. results contains the videos, gate traces, packed masks and a comparison sheet.

The initial webcam test overlapped an open V4 preview and was stopped after 221 frames at 0.97 FPS with no proposals. A subsequent 60-frame run at 15.48 FPS had 60 full-class winners. Nine cleared 0.90 and all nine produced masks. No camera images were saved and actual visibility was not independently labeled.
