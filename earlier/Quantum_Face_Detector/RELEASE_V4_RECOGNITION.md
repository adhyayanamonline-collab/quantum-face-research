# Quantum Face Detector — v4 Recognition Extension

## Pipeline contract

| Stage | Implementation |
| --- | --- |
| Video ingestion | OAK/DepthAI on Jetson; DirectShow remains the Windows `run_simple.bat` input |
| Face detection | YuNet ONNX on Jetson |
| Face/non-face gate | Eight-qubit VQC state-vector simulation on Jetson CUDA |
| Recognition embedder | OpenCV SFace ONNX |
| Embedding size | 128-D L2-normalized `float32` vector |
| Vector search | Exact cosine search over unit vectors; returns `UNKNOWN` below threshold |
| Default recognition threshold | 0.45 cosine similarity; requires calibration before production use |
| PII storage | Complete identity and embedding database encrypted with AES-256-GCM |
| Key storage | `QFD_MASTER_KEY` environment variable preferred; local 0600 key file is the development fallback |
| Raw face retention | None; enrollment source images are read but never copied into the database |
| UI | Tkinter live preview with identity, cosine similarity, quantum score, and CUDA marker |

## Enroll an identity

Use several clear images of exactly one consenting person. Enrollment is explicit and refuses an existing name unless `--replace` is supplied.

The live Jetson preview also supports direct camera registration:

| Key | Action |
| --- | --- |
| `R` | Enter a validated name and capture five spaced face embeddings from the OAK camera |
| `L` | List identities currently loaded from the encrypted gallery |
| `U` | Reload the encrypted gallery from disk |
| `H` | Show keyboard help |
| `Q` or `Esc` | Quit and release the camera |

During `R` registration, keep exactly one consenting person in view and slowly turn their head. The application stores only SFace embeddings, never the captured frames.

```bash
cd ~/Quantum_Face_Detector
./run_jetson.sh --no-recognition --headless --frames 1
~/anaconda3/envs/auv2024/bin/python enroll_identity.py \
  --name "Employee Name" \
  --image /path/to/front.jpg \
  --image /path/to/left.jpg \
  --image /path/to/right.jpg
```

Restart the live preview after enrollment so the in-memory encrypted gallery reloads.

## Security boundary

Biometric embeddings are sensitive personal data. AES-GCM protects confidentiality and integrity at rest, but a key file stored beside the database does not protect against a fully compromised device. Production deployment should inject `QFD_MASTER_KEY` from a hardware-backed or centrally managed secret and should document consent/lawful basis, retention, deletion, access control, and audit ownership.

The custom Pure-NTRU metadata code from the older v4 release is not used here. It relies on bespoke cryptography and unsafe pickle deserialization and does not encrypt the vector index. This extension uses a standard authenticated-encryption primitive for the entire biometric database.

## Promotion gates

This is an implemented prototype, not a production-certified biometric system. Before attendance or access-control use:

- Calibrate the recognition threshold on a separate labeled validation set.
- Measure false-accept and false-reject rates, including lighting, pose, masks, and demographic slices.
- Add liveness/anti-spoofing before making attendance or access decisions.
- Add an operator-controlled delete/export workflow and retention policy.
- Keep `UNKNOWN` as the fail-closed result for low similarity or unavailable recognition.
