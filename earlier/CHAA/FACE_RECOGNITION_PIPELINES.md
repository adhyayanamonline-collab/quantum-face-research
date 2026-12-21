# Face Recognition App Pipelines

This document describes the two independent applications in this workspace:

- `classical_face_recognition/`
- `face_recognition_app/`

They have separate configuration, model files, databases, and event logs. Their runtime pipelines are similar in purpose but use different face candidate detection and identity embedding implementations.

## 1. Classical Face Recognition

### Live recognition flow

```mermaid
flowchart LR
    A[Webcam frame] --> B[Grayscale]
    B --> C[CLAHE + gamma enhancement]
    C --> D[Haar Cascade candidate boxes]
    D --> E[Resize candidate ROI to 128x128]
    E --> F[FaceNetCNN face probability]
    E --> G[PCA transform + scaling + Classical MLP score]
    F --> H{CNN score >= configured threshold?}
    H -- No --> I[Mark candidate Non-Face]
    H -- Yes --> J[Crop original BGR frame]
    J --> K[SFace ONNX 128-D normalized embedding]
    K --> L[Cosine similarity against face_db.pkl]
    L --> M{Similarity >= recognition threshold?}
    M -- Yes --> N[Show enrolled name]
    M -- No --> O[Show Unknown]
    N --> P[SQLite access event]
    O --> P
```

1. The kiosk reads webcam frames using the configured camera index.
2. `enhance_image` converts each frame to grayscale and applies CLAHE followed by gamma correction.
3. `ClassicalFaceGate.detect_candidates` uses OpenCV's Haar cascade to produce candidate boxes.
4. Each candidate is resized to 128x128. FaceNetCNN computes a face probability.
5. The gate also computes a PCA plus classical MLP probability when its model files are available. **In the current runtime, this score is returned but does not participate in the face/non-face decision**; that decision uses only the CNN probability and `classify_threshold`.
6. For accepted face candidates, the separate SFace ONNX model embeds a crop from the original color frame into a 128-D L2-normalized vector.
7. `FaceDatabase` compares that vector with stored samples by cosine similarity. A best score below `recognition_threshold` is reported as `Unknown`.
8. The kiosk draws a per-candidate label and writes access decisions to its SQLite event store (rate-limited in the current loop).

### Enrollment flow

The enrollment script supports webcam capture and image folders. It runs the same enhancement, Haar candidate detection, and CNN face gate, then uses SFace to create embeddings. Webcam enrollment captures the configured number of samples (default 3); folder enrollment processes each person's images. The database checks for a likely duplicate identity before saving the embeddings and optional phone/age metadata to `data/face_db.pkl`.

### Main components and configured assets

- Detector candidate source: OpenCV Haar cascade loaded through the project face database module.
- Face/non-face classifier: `models/facenet_classical_robust.pth`.
- Optional PCA/MLP gate artifacts: `models/classical_pca_roi.pkl`, `models/pca_minmax.npz`, and `models/classical_mlp_roi.pth`.
- Identity embedder: shared SFace ONNX model referenced by `sface_model` in `config.yaml`.
- Identity records and event log: `data/face_db.pkl` and `data/events.db`.

## 2. Face Recognition App (FaceNetCNN + optional VQC)

### Live recognition flow

```mermaid
flowchart LR
    A[Webcam frame] --> B[Grayscale]
    B --> C[CLAHE + gamma enhancement]
    C --> D[Multi-scale sliding windows]
    D --> E[FaceNetCNN batch scoring]
    E --> F[Score threshold + NMS]
    F --> G[Resize candidate ROI to 128x128]
    G --> H[FaceNetCNN face probability]
    G --> I[PCA transform + optional 8-qubit VQC score]
    H --> J{CNN score >= configured threshold?}
    J -- No --> K[Mark candidate Non-Face]
    J -- Yes --> L[Custom FaceNet identity embedder]
    L --> M[128-D normalized embedding]
    M --> N[Cosine similarity against face_db.pkl]
    N --> O{Similarity >= recognition threshold?}
    O -- Yes --> P[Show enrolled name]
    O -- No --> Q[Show Unknown]
    P --> R[SQLite access event]
    Q --> R
```

1. The kiosk reads webcam frames.
2. It applies the same grayscale, CLAHE, and gamma enhancement sequence.
3. `FaceGate.detect_candidates` scans the enhanced image at 64, 96, 144, and 200 pixel window scales. Large frames are reduced to at most 640 pixels on their longest side for scanning.
4. FaceNetCNN scores the windows in a batch. Scores above `classify_threshold` are kept, then non-maximum suppression (NMS) removes overlapping boxes.
5. Each retained candidate is resized to 128x128 and evaluated by the face gate. The configured VQC can also produce a score using PCA features and the 8-qubit model, if both artifacts load.
6. **In the current runtime, the VQC score is diagnostic only:** `verify_face` returns it, but the boolean face decision is based on the FaceNetCNN score.
7. Accepted face candidates go to `CustomFaceEmbedder`. If `models/facenet_identity.pth` exists, it uses the trained identity network; otherwise it extracts a 128-D feature from the face gate network. Both paths return normalized embeddings.
8. `FaceDatabase` matches the embedding to stored samples by cosine similarity. Scores below `recognition_threshold` become `Unknown`.
9. The kiosk draws a label and writes access decisions to `data/events.db`.

### Enrollment and optional identity training

The enrollment script accepts webcam samples or a folder organized as `<Person_Name>/*.jpg`. It detects the largest candidate, accepts it when the FaceNetCNN gate says it is a face, computes a 128-D embedding, checks the duplicate-enrollment threshold, and stores samples in the app's own `data/face_db.pkl`.

The optional `scripts/train_identity.py` trains a separate 128-D identity network from labeled person folders using triplet loss. Its output path is `models/facenet_identity.pth`; without that file, runtime uses features from the FaceNetCNN gate model.

### Main components and configured assets

- Candidate detector/classifier: multi-scale windows scored by `outputs/facenet_face_model_roi.pth`.
- Optional VQC face score: `vqc_face_model_roi.pth` plus `pca_detection_roi.pkl`.
- Identity embedder: optional `models/facenet_identity.pth`; otherwise FaceNetCNN penultimate features.
- Identity records and event log: this app's own `data/face_db.pkl` and `data/events.db`.

## 3. Key Differences

| Stage | `classical_face_recognition` | `face_recognition_app` |
|---|---|---|
| Candidate boxes | Haar Cascade | FaceNetCNN multi-scale sliding-window scan + NMS |
| Face/non-face decision | FaceNetCNN threshold | FaceNetCNN threshold |
| Additional gate score | PCA + Classical MLP is computed when available, but currently does not affect the decision | Optional PCA + VQC score is computed when available, but currently does not affect the decision |
| Identity vector | OpenCV SFace ONNX, 128-D | Custom FaceNet identity model if present, otherwise FaceNetCNN features, 128-D |
| Recognition store | App-local pickle DB, cosine similarity | Separate app-local pickle DB, cosine similarity |
| Event log | App-local SQLite database | Separate app-local SQLite database |

The two databases use embeddings from different identity models. Do not copy records between them and expect scores or identity matches to remain meaningful; enroll identities separately in each app.

## 4. Configuration Notes

- Each app reads its own `config.yaml`; thresholds and model paths are not shared.
- Both configs describe an 800x600 camera size, but current kiosk loops open the camera index and do not explicitly set capture width/height.
- The `face_recognition_app` config labels the project zero-pretrained, but its configured SFace path is not used by the current `app.embedder`; the active embedder is the custom FaceNet-based one.
- In `classical_face_recognition`, the README/config refer to PCA-8 while the current gate defaults to 64 PCA components and the current model class is parameterized by the configured component count. The active assets and training script should be checked before relying on the README's PCA-8 wording.
- Benchmark Markdown files record earlier measured pipelines and datasets. They are historical benchmark reports, not a guarantee of current live-camera throughput or recognition accuracy. In particular, their stage descriptions may not exactly match the current runtime code.

## 5. Running Each App

Run commands from the project root, using the environment that has the relevant dependencies installed:

```powershell
# Classical app
cd D:\CHAA_Face_Recognition\classical_face_recognition
python -m app.main

# FaceNetCNN / optional VQC app
cd D:\CHAA_Face_Recognition\face_recognition_app
python -m app.main
```

Enrollment commands and environment-specific setup are documented in each app's README.
