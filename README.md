# Quantum face research

This repository follows a set of face detection, segmentation and recognition experiments from an eight-qubit crop classifier to a C17 video detector. The circuits run in **software simulation** on a CPU or GPU. The experiments have not demonstrated a quantum advantage or qualified the prototypes for access control.

**[Setup and dependencies](SETUP.md) · [Experiments and results](RESULTS.md) · [Latest V6 source](FullFrame_10Q_V6_C/) · [Check the archive](verify_archive.py)**

## Choose a starting point

| Goal | Start here |
| --- | --- |
| Detect faces in a Windows video without Python | [V6 C and OpenCL](FullFrame_10Q_V6_C/README.md) |
| Get pixel masks for approved regions | [V5 Python](FullFrame_10Q_V5/README.md) |
| Register a consenting person and match a local template | [V5 recognition](FullFrame_10Q_V5_Recognition/README.md) |
| Explore active head turns and passive spoof checks | [10Q camera application](Quantum_Face_10Q/LIVENESS.md) |
| Run an OAK RGB camera on Jetson | [V5 Jetson](FullFrame_10Q_V5_Jetson/README.md) |
| Compare simulated circuits against classical controls | [Identity benchmark](ThreeCircuit_Research/README.md) and [crop segmentation](Hybrid_UNet/README.md) |

## FullFrame version history

The commits reconstruct the development sequence from saved project directories. Each version keeps its own source and settings. The two V6 snapshots share a folder across commits. Follow the snapshot links to compare them.

| Version | What changed | Entry point | Snapshot |
| --- | --- | --- | --- |
| [V1](FullFrame_10Q/) | Moved the shared ten-qubit bottleneck from face crops to the complete padded image | `live.py` | [V1](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/c4c07048d01d76c8b3247255becc141a2e0742b1/FullFrame_10Q) |
| [V2](FullFrame_10Q_V2/) | Added attention, difficult background examples, smoothing and region filtering | `v2.py` and `live.py` | [V2](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/88922d68f4ac0f3616aebc42b0461cdee3d92cb5/FullFrame_10Q_V2) |
| [V3](FullFrame_10Q_V3/) | Trained from scratch with mask, center and auxiliary landmark supervision | `model.py` | [V3](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/80202bd77c7811c59c9c170549004a093c3d30cd/FullFrame_10Q_V3) |
| [V4](FullFrame_10Q_V4/) | Moved verification before decoding, using a binary gate on each CNN proposal | `cascade.py` | [V4](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/a0bfbe855102c8260d1154537314ea00777f6fe0/FullFrame_10Q_V4) |
| [V5](FullFrame_10Q_V5/) | Distinguished background, partial faces and full faces using three circuit measurements | `cascade.py` and `model.py` | [V5](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/f9b860a4c630acb90392d47c45a8542dbc5f25db/FullFrame_10Q_V5) |
| [V5 Jetson](FullFrame_10Q_V5_Jetson/) | Ported inference to CUDA and integrated DepthAI RGB capture | `run.sh` | [Jetson](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/6ec99e3652832937f71b75947520ac829219ad39/FullFrame_10Q_V5_Jetson) |
| [V5 recognition](FullFrame_10Q_V5_Recognition/) | Added SFace embeddings, enrollment and cosine matching after segmentation | `Register.cmd` and `Live.cmd` | [Recognition](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/786ad7ad8bc3b83a17960c8061a4e09b1f371fbc/FullFrame_10Q_V5_Recognition) |
| [V5 C](FullFrame_10Q_V5_C/) | Reproduced proposal and verifier decisions in native Windows code | `Build.cmd` | [V5 C](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/013d2b5d14d0bfbbafd5e21e21b77b9af440a8f3/FullFrame_10Q_V5_C) |
| [V6 original](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/20c36e3c4230c37b0996271167567ce5d7ac069f/FullFrame_10Q_V6_C) | Retrained the center head on hard negatives and searched three scales | `src/train.c` | [Original](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/20c36e3c4230c37b0996271167567ce5d7ac069f/FullFrame_10Q_V6_C) |
| [V6 Fast](FullFrame_10Q_V6_C/) | Optimized resizing and decoding, then added timestamp-paced playback | `Build.cmd` and `Detect-Video.cmd` | [Fast](https://github.com/adhyayanamonline-collab/quantum-face-research/tree/1e54027ca3b4853475c927c46a1085a3daca3fa8/FullFrame_10Q_V6_C) |

## How a candidate becomes a result

```mermaid
flowchart TD
    A[Camera or video] --> B[CNN center heatmap]
    B --> C[Connected regions and 48 x 48 crops]
    C --> D[Shared CNN extracts 2112 features]
    D --> E[Projection to 10 angles]
    E --> F[Simulated 10-qubit circuit]
    F --> G[Three Z measurements and softmax]
    G --> H{Full wins and score at least 0.90?}
    H -->|No| I[Reject candidate]
    H -->|Yes, Python V5| J[Decode and clean mask]
    J -->|Recognition variant| K[SFace and cosine matching]
    H -->|Yes, C variants| L[Report accepted box]
```

V6 runs the detection path at multiple scales and suppresses duplicate boxes before display. Both C variants output boxes. The diagram shows the shared V5 and V6 decision rule. Earlier versions used different paths.

## Earlier and independent projects

- [Eight-qubit gate](earlier/quantum-face-gate/README.md) covers PCA features, PennyLane checks, CUDA state vectors and background training.
- [Quantum Face Detector](earlier/Quantum_Face_Detector/quantum_live_detector/README.md) contains the earlier desktop detector and [Jetson recognition extension](earlier/Quantum_Face_Detector/RELEASE_V4_RECOGNITION.md). Its release numbering is independent of FullFrame.
- [CHAA](earlier/CHAA/FACE_RECOGNITION_PIPELINES.md) contains a hybrid experiment where FaceNetCNN decides acceptance and the VQC score is diagnostic. Its [separate ensemble app](earlier/CHAA/quantum_ensemble_app/) has its own configuration.
- [Quantum 3 reference analysis](Quantum3_REA/ANALYSIS.md) traces the supplied kiosk, ten-qubit classifier, 6/6/4-qubit ensemble and voting. The root [crop adapter](quantum3_gate.py) uses this reference. Read the documented test-mode and fallback limitations before using the kiosk.
- [10Q camera recognition](Quantum_Face_10Q/RECOGNITION.md) combines tracking, quality checks, a face verifier and a separate 512-dimensional identity encoder. Ordinary viewing and verified mode have different liveness requirements.
- [ThreeCircuit Research](ThreeCircuit_Research/) trains a new three-branch encoder on frozen SFace features. [Hybrid U-Net](Hybrid_UNet/) compares a circuit bottleneck with a classical alternative.

## What the numbers mean

- **Segmentation** reached 68.62% Dice with V3 on 128 scene windows with automatically generated masks. V4 reduced background windows with masks to 7 of 192.
- **V5 visibility** accepted 598 of 1,573 full crops, 13 of 460 partial crops and zero of 192 backgrounds. The strict threshold misses many valid faces.
- **V6 detection** matched 49 accepted boxes versus 34 for the V5 baseline on a 134-image WIDER diagnostic. The images contained 2,235 valid annotations. This is an internal check with substantial missed detections.
- **Video** reached 31.38 analyzed FPS in one short exhaustive preview. Near-normal playback on a 60 FPS source required skipping frames.
- **Recognition** saw 574 correct known accepts out of 600 for both the trained hybrid and its classical control. Results varied with threshold and false accepts.

See [the evidence and limitations](RESULTS.md) for protocols, raw result links and interpretation.

## What stays local

The archive includes source, selected model weights, training scripts, calibration settings and numerical records. It excludes private keys, credentials, personal galleries, face embeddings from enrollments, databases, raw datasets, photos, videos, generated masks, environment folders and compiled binaries. A [local helper](restore_models.py) checks and places separately supplied OpenCV and Minivision weights. Training and live operation have additional prerequisites.

Keep the archive private while reviewing dataset and third-party terms. Only enroll people who consent. Treat names, templates and event records as sensitive. A face score or cosine similarity alone cannot establish identity, consent or liveness.

The repository preserves research code and supplied reference components. Existing third-party notices remain with the relevant files, including the [Minivision license](Quantum_Face_10Q/models_liveness/LICENSE) and [Khronos headers](FullFrame_10Q_V6_C/include/CL/). No new blanket license is assigned.
