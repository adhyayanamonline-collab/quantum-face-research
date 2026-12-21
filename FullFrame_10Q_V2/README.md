# FullFrame 10Q V2

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Open Webcam-AMD.cmd for a mirrored live preview. It keeps frames in memory and saves no webcam photos or video. M switches the main view. The original frame, cutout and binary mask remain visible below. Use + or - to change the threshold. Q or Esc exits. If the camera is busy, close the other preview first.

    .\Webcam-AMD.cmd --camera 0
    .\Webcam-AMD.cmd --width 256
    .\Segment.cmd "D:\videos\example.mp4"

The video launcher saves a silent overlay in results. It caps display resolution at 960 pixels on the long edge. The live default input is 128 pixels on the long edge. To run a file with the 256-pixel input used for the street comparisons, use the following command with an absolute path.

    .\Webcam-AMD.cmd --video "D:\videos\example.mp4" --width 256

## Inference

The entire image is scaled proportionally and padded to multiples of 32. No YuNet, face proposals, crop generator, landmark estimation or identity matching runs. The convolutional encoder has residual blocks at 16 and 24 channels. The shared ten-qubit circuit produces two Z measurements per 32 x 32 spatial cell. The decoder uses learned spatial attention on both skip connections. DirectML runs the classical network on AMD. OpenCL simulates the circuit on AMD. Input handling, display, mask filtering and parts of training run on CPU.

The live view blends 72% current probability with 28% previous smoothed probability. This can lag during quick motion. The filter drops connected regions smaller than 22 model pixels, weak peaks and unlikely shapes. The cutoff can suppress small, occluded or side-facing faces. These masks are semantic regions rather than separate identities.

## Reproduction

The project has its own checkpoints, cached datasets, OpenCL kernel and DirectML dependencies. The launchers reuse the Python interpreter in the sibling ThreeCircuit_Research environment. Run Train-AMD.cmd to replace this folder's V2 checkpoint, calibrate and evaluate. Compare-Videos.cmd regenerates three silent videos in results. The data and scripts are local. prepare.py and negatives.py are optional cache builders using the local WIDER FACE tree. The V1 checkpoint fullframe.pt was copied into this folder and is used for initialization and comparison. Its earliest crop pretraining used YuNet-assisted targets. V2 uses no YuNet for its own training or inference.

Training uses 1,536 WIDER FACE scene windows with automatic GrabCut targets seeded by annotation boxes. V1 scores 1,536 additional background windows outside annotated boxes. Each training epoch mixes the 512 most difficult backgrounds with the face scenes. The objective combines focal loss and soft Dice loss. The training log records circuit gradients and weight changes. The DirectML runtime reports an Adam operation on CPU and limited support for seeding. Exact reruns may differ.

Settings.json records checkpoint selection on the first 128 face validation images and 192 background validation images. The selection score is Dice minus 0.6 times the fraction of background pixels labeled as face. Calibration.json chooses the filtered threshold that minimizes background pixel errors within 1.5 percentage points of the best filtered validation Dice. Evaluation.json uses the remaining 128 face and 192 background windows. Face scores are pooled by pixel. The background rate counts the share of pixels predicted as face in the background windows. Missing annotations and imperfect masks can affect both scores. Static results omit temporal smoothing. The circuit ablation zeros the V2 output features from the quantum branch without retraining. It cannot establish quantum advantage.

The three video comparisons reuse the exact 120 decoded frames per city from the previous five four-second samples at 6 fps. Only frames and timestamps were copied. Both models process the same entire frame at 256 pixels on the long edge, then expand predictions to 960 x 540. V1 uses its original 0.5 threshold. V2 uses the calibrated threshold and resets temporal smoothing at each cut. No manual video masks are available. Reported mask areas and nonempty frame counts measure output behavior, not video accuracy.

## Results from the saved six-epoch run

| Version | Dice | IoU | Precision | Recall | Background windows with any mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 at 0.50 | 67.72% | 51.20% | 72.56% | 63.49% | 77/192 |
| V2 at 0.50 | 68.11% | 51.64% | 69.38% | 66.88% | 76/192 |
| V2 at 0.70 | 66.48% | 49.80% | 78.00% | 57.93% | 57/192 |
| V2 at 0.70 with region filter | 66.35% | 49.65% | 78.62% | 57.39% | 29/192 |

The selected configuration trades recall for fewer background errors. Most of that change comes from the threshold and filtering. Setting circuit outputs to zero at 0.70 reduced unfiltered Dice from 66.48% to 66.19%. This does not demonstrate quantum advantage.

Each paired street video decoded to 120 frames. V2 still marked some signs and pavement and missed small faces. Both default webcam tests ran without saving images. The final 300-frame run averaged 29.8 FPS with no predicted masks. Face presence was unconfirmed, so live positive detection is unverified. Try the following for a more sensitive preview.

    .\Webcam-AMD.cmd --threshold 0.50
