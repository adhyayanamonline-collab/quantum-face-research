# V6 - Custom CNN and simulated 10-qubit face verifier

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

## Start here

Run **Build.cmd** first to create the Windows executables.

This Windows x64 build uses C17, OpenCL C, Windows Media Foundation and Windows Imaging Component. The packaged executable uses the local GPU driver. No Python, PyTorch, OpenCV, external detector, segmentation decoder or recognition gallery is involved. Keep models/ and src/ beside V6.exe.

Double-click **New-Delhi-Fast.cmd** for normal-speed playback of the local 60 FPS New Delhi video. **New-Delhi.cmd** analyzes every frame. Use **Webcam-AMD.cmd** for the camera or drag a local video onto **Detect-Video.cmd**. From PowerShell in this folder, run

~~~powershell
.\New-Delhi-Fast.cmd
.\New-Delhi.cmd
.\Webcam-AMD.cmd
.\Detect-Video.cmd "D:\videos\example.mp4"
.\V6.exe --image "D:\images\example.png"
.\V6.exe --video "D:\videos\example.mp4" --headless --frames 100 --json trial.json
~~~

**Amber** means the CNN proposed a crop that the verifier rejected. **Green** means full won and cleared the cutoff. The CNN count shows unique boxes after duplicate suppression, including green boxes. The terminal also gives the raw count before suppression. **B** hides or shows rejected boxes. **+ / -** change the full-face cutoff by 0.025. **Q / Esc** exit. No images or videos are saved. JSON is optional and requires a new filename.

| Goal | Extra arguments |
| --- | --- |
| Default video | --width 256 --detector 0.65 --threshold 0.90 |
| More candidates in crowds | --detector 0.55 |
| Faster single pass | --single |
| Original V5 detector weights with V6 multi-scale search | --base-head |
| Reproduce V5 on saved video frames | --single --base-head --width 256 --detector 0.65 --threshold 0.90 |

## Playback modes

- **--realtime** follows source timestamps. If the GPU is busy, the next inference uses the most recent waiting frame. A box always belongs to the displayed frame. Brief appearances can be missed. For 1080p playback the decoder requests native NV12 and downsamples during color conversion. This path can produce slightly different colors and scores than RGB32. Other formats use the normal decoder path. The frame rate in the window counts analyzed frames per second. The terminal reports the source frames reached, skipped frames and playback speed on exit.
- **--all-frames** is the default for V6.exe and New-Delhi.cmd. It decodes ahead while detection runs and waits for each frame to be processed. A JSON trace always selects this mode. Both modes use the same three scales, model weights and thresholds. The --frames limit refers to analyzed frames.
- The optimized area resizer precomputes pixel overlaps and reuses horizontal rows. The 1920 x 1080 RGB32 decoder averages 2 x 2 pixels with ties rounded to even. The preview uses a separate decoding thread. Timings for decoding and detection overlap.
- On this laptop, in a 70-frame New Delhi preview, exhaustive throughput rose from 11.44 to 31.38 FPS. In a separate paced test it processed 240 of 521 source frames in 8.77 s (0.99x playback, 27.37 analyzed FPS). A 310-frame headless comparison improved from 12.20 to 35.00 FPS and produced identical JSON hashes in every-frame mode (validation/new_delhi_compare.log). These are short hardware-specific checks. See validation/video_before.log, video_after.log and video_paced.log.

## Design

1. **Shared CNN.** The V5 model file is a private copy. V6 replaces only the last 1 x 1 convolution used for center scores, with 24 trained coefficients and one bias in models/center_v6.f32. The residual encoder, merged features, projection and verified 10-qubit circuit parameters stay fixed. The program chooses an OpenCL GPU, preferring AMD.
2. **Multi-scale search.** The detector runs independently at 0.625, 1 and 1.75 times the chosen long edge, rounded to multiples of eight and capped at 512. Repeated scales are skipped. Video and still images default to 160 / 256 / 448. Webcam defaults to 120 / 192 / 336. Downscaled file video follows the V5 preview convention of at most 960 pixels on the long edge. Still images use native BGR pixels. Supported base widths are 128, 160, 192, 256, 320, 384, 448 and 512.
3. **Verification.** A proposed region must contain at least two connected cells with peak at least 0.44. Up to 64 candidates per scale are sampled on their own grid as 48 x 48 patches. The same CNN supplies 2,112 features. Layer normalization and the projection produce ten RX angles. The GPU simulates three learned rotation layers and CNOT rings over 1,024 complex amplitudes. Three Pauli Z expectations feed the unchanged learned readout. A partial or non-face winner always fails, even if the threshold is reduced.
4. **Duplicate suppression.** Candidates are mapped to the largest input grid. Accepted boxes rank before rejected boxes. Accepted ones are ranked by full probability and remaining ties by CNN peak. A box is suppressed at square IoU of at least 0.34 or for nearby centers with comparable sizes (center distance below 0.25 of the larger side and smaller side over 0.30 of it). Up to 64 unique boxes remain. Adjacent faces can still merge. JSON reports square crop [x,y,side], common input [width,height], source scale, peak, three scores in non-face / partial / full order, winning label and acceptance. The displayed rectangle is inset from the crop.

## Native hard-negative mining

Run **Train-AMD.cmd** from the project folder to reproduce the fit with the original local training caches. The launcher unpacks numeric arrays from V4 and V5 with PowerShell and .NET. All model inference, mining, optimization and window evaluation are in src/train.c and src/model.c. Only V6 training products are replaced. The original caches and the work/ folder are unnecessary for inference.

- The original center head scores 10,240 WIDER background windows plus 13,192 enlarged 18 x 18 fragments cropped from labeled full faces. The fragments sample sides, upper face, forehead and lower face. These are incomplete-face proxies. No explicit ear or rear-head labels were available in these arrays.
- The strongest pair of adjacent cells scoring at least 0.50 defines a mined example. Each window contributes at most one pair. The trainer selected 1,097 backgrounds and 9,712 fragments. See validation/mined.csv for sample and cell indices.
- The trainer uses regularized least squares to fit a correction to the original logits. Hard pairs receive a downward correction. Annotated WIDER and CelebA center maps from 15,360 images anchor the fit with 90,841 positive cells and additional off-center constraints. This is one round of head-only fine-tuning. VQC rejections on unlabeled streets are never assumed to be ground truth.

## Validation and limits

The three street clips contain repeated people. Counts are per-frame detections. The saved V5 traces agree with the compatibility mode on every ordered box, class and decision, with score deviations below 0.000001. The reported V6 counts use both default thresholds.

| 120 frames per clip | V5 boxes | V6 boxes | V5 accepted | V6 accepted |
| --- | ---: | ---: | ---: | ---: |
| New Delhi | 138 | 163 | 43 | 69 |
| Bangalore | 72 | 30 | 2 | 8 |
| Sydney | 17 | 5 | 0 | 1 |
| Total | 227 | 198 | 45 | 78 |

**Labeled diagnostic.** The separate WIDER validation check uses every 24th image starting at zero-based index 10, disjoint from the development sample (index 3, stride 48). CheckV6.exe counts one-to-one matches between approximate inset preview boxes and valid annotations at IoU >= 0.30. Accepted boxes take priority. Unmatched boxes overlapping an invalid annotation at that threshold are ignored. This is an internal diagnostic. It is not official WIDER AP, an independent external test or a measure of identity accuracy. V5 previously used WIDER validation data for gate development. The 134 images include 2,235 valid annotations including tiny and occluded faces. A matched center or box does not prove full visibility.

| CNN / search at 0.65, VQC at 0.90 | Unique scored boxes | Matched boxes | Unmatched boxes | Accepted | Matched accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original / single | 180 | 105 | 75 | 34 | 34 |
| Mined / single | 63 | 53 | 10 | 22 | 22 |
| Original / multi | 509 | 215 | 294 | 59 | 59 |
| Mined / multi (V6) | 149 | 107 | 42 | 49 | 49 |

Multi-scale search recovered more matched faces. Mining reduced spurious proposals and also removed some real ones. V6 still misses most annotated faces in these challenging images. For a higher proposal count, use --base-head or test --detector 0.55. More proposals can cost speed and increase false positives. Results on individual screenshots can vary with overlays, resizing and decoder output.

**Separate crop check.** At 0.50 and a single scale, windows with any CNN proposal fell from 2,594 to 655 of 3,513 enlarged validation fragments and from 118 to 106 of 384 background windows. On 3,513 full-face crops they fell from 3,444 to 3,230. This check uses the CNN alone. It counts windows containing a proposal anywhere in the crop.

## Reproduce

- **Build.cmd** builds V6.exe, TrainV6.exe and CheckV6.exe with the MSVC x64 compiler and Windows SDK. This machine has VS 18 Build Tools. If the temporary SDK files are missing use Setup-SDK.ps1 or an x64 developer prompt with the SDK configured. The bundled Khronos OpenCL headers retain their license notices.
- **Prepare-Data.ps1** reads wider.npz and celeba.npz in the sibling FullFrame_10Q_V4 folder plus train.npz, val.npz, bg_val.npz and background.npy under FullFrame_10Q_V5. Parameters -V4 and -V5 can override those paths. Run TrainV6.exe in the V6 directory after preparing the data. The original packed inference model is included.
- **pwsh -File .\Validate.ps1** checks V5 compatibility, scores all three sets of saved street frames, and runs the WIDER test. Use -SkipWider for street checks alone. Use -WiderRaw to specify a directory containing WIDER_val/images and wider_face_split/wider_face_val_bbx_gt.txt. The bundled results in validation/ include per-frame JSON, windows.csv, streets.csv and wider.csv.
- The original, pre-optimization saved New Delhi run reached 18.21 FPS for V6 and 58.24 FPS for V5 compatibility mode. The GPU needs OpenCL 1.2 with workgroups of at least 256. Windows must support the chosen video codec. Webcam and video frame rates include capture and decoding. The saved-frame speed check in validation/speed.log excludes camera and video decoding.
