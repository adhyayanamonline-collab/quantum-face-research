# V5 face detection in C

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

This Windows x64 program runs the trained FullFrame_10Q_V5 detector and 10-qubit verifier. Build the executable first. This folder includes weights, C17 source and OpenCL C kernels. It needs a working OpenCL GPU driver with 256-thread workgroups and Windows Media Foundation. Python, PyTorch, OpenCV and the original project folder are unnecessary for live use.

## Run

Double-click **Webcam-AMD.cmd** or drag a local MP4 onto **Detect-Video.cmd**. From PowerShell in this folder you can also run

~~~powershell
.\Webcam-AMD.cmd
.\Webcam-AMD.cmd --camera 0 --width 192
.\Detect-Video.cmd "D:\videos\example.mp4" --width 256
.\V5.exe --video "D:\videos\example.mp4" --headless --frames 100 --json detections.json
~~~

Green boxes are accepted faces. Amber boxes are CNN candidates that did not clear the VQC decision. The counters show proposals and accepted faces for the current frame. Press **B** to hide or show rejected candidates, **+** or **-** to change the full-face cutoff by 0.025, and **Q** or **Esc** to exit.

The app saves no webcam images or overlay videos. Optional JSON is an array of frames, each containing zero or more candidates. The program requires a new output filename. Each candidate includes the CNN peak, three probabilities in non-face / partial / full order, winning label and accepted flag. The box is [x, y, side] in the resized input specified by [width, height]. The square includes context and may extend beyond the image. Multiply by the source-to-input size ratio to map it to the source. Display boxes use V5's inset approximation since there is no mask decoder.

## Detection steps

1. Windows Media Foundation reads mirrored camera frames (640 x 480 when offered) or decodes a video. File frames are resized to an even size with long edge at most 960. The inference long edge defaults to 128 for the webcam and 256 for a video. Other supported widths are 160, 192 and 320.
2. Resize BGR pixels, pad to a multiple of eight and normalize to [-1, 1]. The original residual CNN runs as OpenCL convolutions with batch normalization folded into the weights. The center heatmap uses the V5 proposal level of 0.65, minimum peak 0.44, eight-connected components, minimum two cells, size factor 11 and a limit of 64 candidates. Use --detector to adjust the level.
3. Extract each 48 x 48 crop with replicated edges. Reuse the CNN encoder to get 1,728 spatial features plus 384 pooled features. The CPU computes the learned layer normalization, 2,112 to 96 to 10 projection, tanh and 1.65 angle scale.
4. The original forward10 OpenCL kernel simulates 1,024 complex amplitudes per crop. Ten RX encodings feed three layers of learned rotations with CNOT ring distances 1, 2 and 3. The CPU applies the learned linear readout and softmax to three Pauli Z expectations.
5. A face passes only if full is the highest-scoring class and its probability is at least 0.90. Use --threshold to change this cutoff. A partial winner is always rejected. No mask generation, enrollment, embeddings for recognition, cosine matching or identity database is included.

## Rebuild and verify

- **Build.cmd** builds V5.exe with an x64 MSVC developer prompt and Windows SDK. On this laptop the installed VS 18 Build Tools have the C compiler. If the temporary SDK cache is cleared, run **Setup-SDK.ps1** to restore the two hash-checked Microsoft NuGet SDK packages under the Windows temporary directory. The OpenCL import library is generated locally from src/opencl.def. OpenCL headers in include/CL come from Khronos OpenCL-Headers v2025.07.22 and retain their license notices.
- **Pack-Weights.ps1** is optional. It reads the two original, SHA-256-checked .pt archives from the sibling V5 directory and copies their float32 tensors to models/v5.f32. It skips batch counters and the unused decoder. It never executes pickle code. The packed file SHA-256 is 72135F84835203A5B3526BDCF7A0B1288C9EC4D4D213F665C05A2AB1E2EAF2F3.
- Run **pwsh -File .\Validate.ps1** with the original samples and gate traces available. The script checks each frame, ordered box, label, decision and all three scores. It fails for any decision or box mismatch or an absolute score error above 0.0001. Run this from the project directory. The executable itself only reads the named sample data and its own model files.

## Validation on this laptop

| Saved V5 sample | Frames | Proposals | Faces passed | Box / label / decision differences |
| --- | ---: | ---: | ---: | ---: |
| New Delhi | 120 | 138 | 43 | 0 / 0 / 0 |
| Bangalore | 120 | 72 | 2 | 0 / 0 / 0 |
| Sydney | 120 | 17 | 0 | 0 / 0 / 0 |

See validation/parity.json for the score differences. This comparison used identical BGR frames at width 256 and the default thresholds. It measures agreement with V5. It does not measure real-world accuracy. Windows video decoding, resizing, GPU arithmetic and camera timing can differ from OpenCV and DirectML, especially near thresholds. A 60-frame live preview ran at 640 x 480 and produced no proposals. This verified camera capture and display only.
