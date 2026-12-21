# FullFrame 10Q V3

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Run Webcam-AMD.cmd from this folder for the mirrored live view. Q or Esc closes it and M cycles between overlay, extracted regions and mask. The lower panel always shows the full source, extracted regions and binary mask. Use + or - to change the confidence cutoff. No webcam images, videos or templates are saved.

    .\Webcam-AMD.cmd
    .\Webcam-AMD.cmd --camera 1 --width 192
    .\Segment.cmd "D:\videos\example.mp4"

Segment.cmd uses 256 pixels on the long edge and writes a silent overlay into results. The webcam default is 128. Higher resolution changes the apparent scale of faces, so it can help distant faces but hurt close-ups. Closing a file preview saves the processed portion. Video display and webcam capture use OpenCV on the CPU.

## Architecture

The CNN and the shared 10-qubit variational circuit are randomly initialized. No YuNet model, teacher labels, earlier checkpoints or pretrained CNN weights enter V3 training or prediction. The project reuses the OpenCL circuit implementation and the display code. The launchers run the sibling ThreeCircuit_Research Python interpreter without installing into it. The dependencies under deps are local to V3.

A strided convolutional stem and residual blocks encode the whole padded frame at half, quarter and eighth resolution. The bottleneck maps each 32 x 32 cell to ten angles. Three trainable rotation and entangling layers produce two Z measurements per cell. The model projects and adds them back to the deep features. Two skip connections recover finer detail. A mask head predicts at half resolution and a face-center head predicts at quarter resolution. A third head learns five landmark heatmaps on CelebA. Landmarks act as auxiliary supervision only.

Inference multiplies each mask probability by the square root of the strongest nearby center probability, using a 7 x 7 neighborhood on the center map. A spatial filter suppresses tiny, weak and implausibly shaped regions. Video smoothing uses 72% current and 28% previous probabilities. The output is a semantic face mask. It does not assign identities, detect liveness or separate touching instances.

## Data and evaluation

data.py builds 64 x 64 training windows from local archives. There are 8,192 CelebA examples with five landmark coordinates, 7,168 WIDER FACE scene windows and 10,240 WIDER background windows outside annotated boxes. Multiple windows can share a source image. Foreground masks are approximate ellipses derived from landmarks or annotated boxes. WIDER annotations can omit some faces. The face-center head uses a smaller ellipse. Training uses focal losses and soft Dice loss, brightness and color augmentation, and horizontal flips with left-right landmark swaps.

The evaluation files val.npz and bg_val.npz are copies of the WIDER validation windows used for V2. The first 128 face and 192 background windows choose a checkpoint and cutoff. The remaining 128 and 192 are used for reporting. Validation references are box-seeded GrabCut masks. Checkpoint selection maximizes unfiltered Dice minus the fraction of background pixels marked. Calibration chooses the fewest background windows with a prediction within 1.5 percentage points of the best filtered validation Dice. Static scores omit temporal smoothing. Zeroing the circuit readings without retraining checks dependence on those readings. It cannot establish a quantum advantage.

The three cached video samples are the same 120 raw frames per city used for V2, with five four-second windows at 6 fps. V3 processes every sampled frame and resets smoothing at clip boundaries. In paired videos the left side is the archived V2 overlay and the right side is freshly computed V3. Only raw images enter V3. No per-pixel ground truth is available for the street clips. Frame counts and areas are descriptive. To recover masks, load the city's results NPZ with NumPy and call np.unpackbits(data['packed'], axis=2). Frame indices are stored as frame_ids.

## Reproduce

Train-AMD.cmd retrains from random weights with the prepared data and replaces this folder's model, calibration, evaluation and videos. Compare-Videos.cmd only regenerates the video outputs. To rebuild training data, run data.py first with the same Python interpreter. The archives are referenced in data.py. Do not run training while a previous run is writing checkpoints. AMD DirectML handles CNN operations and AMD OpenCL runs the state-vector circuit and gradients. Preprocessing, losses, fusion of output probabilities and some optimizer work run on CPU. Device execution may vary between runs.

## Measured results, December 17, 2026

The fourth checkpoint was selected after 1,600 training steps. The live cutoff is 0.60.

| Held-out metric | V2 | V3 |
| --- | ---: | ---: |
| Dice | 66.35% | 68.62% |
| IoU | 49.65% | 52.23% |
| Precision | 78.62% | 79.29% |
| Recall | 57.39% | 60.48% |
| Background windows with a mask | 29/192 | 16/192 |

With the same 0.60 cutoff and region filtering, dropping the center contribution increased recall to 66.09% but marked 32 of 192 background windows. Muting the simulated circuit lowered Dice to 67.41%. This checks dependence on the branch without establishing an advantage over a separate classical model.

The saved street clips produced nonempty V3 masks on 19/120 Sydney frames, 41/120 Bangalore frames and 60/120 New Delhi frames. Many distant faces were missed. The solo webcam check at 640 x 480 capture and 128 x 96 model input ran 300 frames at 14.95 FPS. Both this and the earlier 450-frame run produced no masks. Face presence was unconfirmed. Successful positive webcam segmentation remains unverified.
