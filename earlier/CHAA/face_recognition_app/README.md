# Face Recognition App

> **Archive note** · See the [setup guide](../../../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

The default configuration points to YuNet for proposals. FaceNetCNN controls acceptance.
- **Stage 1 Detector & Gate:** `FaceNetCNN` scoring (+ optional 8-qubit `VQC`)
- **Stage 2 Identity Embedder:** `CustomFaceEmbedder` (`128-D` L2-normalized embedding from `models/facenet_identity.pth` if trained via `scripts/train_identity.py`, or `outputs/facenet_face_model_roi.pth` penultimate features)

## Run from `face_recognition_app`

### 1. Headless Self-Check
```powershell
..\.venv\Scripts\python.exe scripts\selfcheck.py
```

### 2. (Optional) Train Custom Identity Embedder
If you have an identity-labeled folder `known_faces/<Person_Name>/*.jpg`:
```powershell
..\.venv\Scripts\python.exe scripts\train_identity.py --folder path\to\known_faces
```

### 3. Enroll Faces (`db_creation2.py`)
Webcam enrollment (press `SPACE` 3 times):
```powershell
..\.venv\Scripts\python.exe scripts\db_creation2.py --name "Your Name" --phone 9999999999 --age 25
```
Or batch enroll from `known_faces/<Person_Name>/*.jpg`:
```powershell
..\.venv\Scripts\python.exe scripts\db_creation2.py --folder path\to\known_faces
```

### 4. Launch Live Recognition Kiosk
```powershell
..\.venv\Scripts\python.exe -m app.main
```
Press `q` or `ESC` to quit. Access events are logged to `data/events.db`.
