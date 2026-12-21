# Quantum 3.0.0 face recognition analysis

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

The supplied ZIP was inventoried and extracted using REA on 15 December 2026. Its SHA-256 is `853c7779c0bcdc474563c7f3ec156c6e972b0e0773a7dc3fd106ae7b97547ddc`. REA materialized 67 regular files. The archive contains readable Python source and trained model files. The explanation below follows that source directly. REA's archive inventory and extraction evidence are saved in `rea-evidence.json`.

## Active pipeline

`config.yaml` selects `model.version = ensemble`, the webcam, a 0.60 recognition threshold, a 0.85 duplicate enrollment threshold, and a 0.50 face classifier threshold.

1. `app/main.py` runs the kiosk state machine. It locates a centered, sufficiently large face and runs the liveness state machine before requesting recognition.
2. `app/recognition/engine.py` loads the detector, recognizer and metadata store once. `_detect_roi` uses OpenCV's frontal Haar cascade and selects the largest detected face. The application authenticates one selected face per call.
3. `vendor/src_v3/face_classifier.py` implements a face/non-face gate. It enhances and resizes the crop to 16 by 16 BGR pixels, flattens to 768 values, applies saved PCA to 10 dimensions, then the saved StandardScaler. Values are clipped to [-3, 3] and mapped to [0, pi]. A 10-qubit circuit with 25 trainable parameters produces one expectation, followed by classical 1-to-512-to-2 layers and softmax. Face probability must reach 0.50.
4. `vendor/src_v2/recognition_ensemble.py` embeds the accepted face. Its preprocessing applies CLAHE, gamma correction, luminance histogram equalization, resizing to 16 by 16 and division by 255. Saved PCA and scaling produce ten angles.
5. `vendor/src/ensemble/ensemble_model.py` splits those angles across overlapping inputs. Circuit A receives dimensions 0 through 5 and uses six qubits and twelve parameters. Circuit B receives dimensions 2 through 7 and uses six qubits and fourteen parameters. Circuit C receives dimensions 6 through 9 and uses four qubits and eight parameters. Their Pauli-Z expectations produce 6, 6 and 4 values.
6. `vendor/src/ensemble/fusion_layer.py` projects each circuit output to 64 values, applies learned softmax attention weights, concatenates to 192, then applies classical layers from 192 to 256 to 512. The embedding is L2 normalized. The optional training classifier head is bypassed for recognition.
7. `vendor/src_v2/recognition_v2.py` supplies persistent ChromaDB storage and top-five voting. Cosine similarity is `1 - distance`. Candidates are grouped by stored name. Vote count takes priority, and the winning person's maximum similarity becomes the returned score. The engine accepts a non-Unknown name with score at least 0.60.
8. The engine separately queries the nearest stored vector for `user_id`, loads identity metadata, and the kiosk records the decision in SQLite and can pulse a configured relay. GPIO and cloud sync are disabled in the supplied configuration.

```mermaid
flowchart LR
  A[Webcam frame] --> B[Liveness state machine]
  B --> C[Haar detection and largest face crop]
  C --> D[10-qubit face gate]
  D --> E[Enhancement and PCA to ten angles]
  E --> F[Three simulated circuits]
  F --> G[Classical fusion to 512 values]
  G --> H[ChromaDB top-five voting]
  H --> I[Similarity threshold and access decision]
```

## Enrollment and stored data

Enrollment detects and gates each image, computes embeddings, and rejects a crop if its nearest stored cosine similarity exceeds 0.85. It saves multiple embeddings per person. The user ID is the lowercase name with spaces replaced by underscores.

Identity metadata is written to `vendor/PQC/encrypted_metadata`. Although module comments describe NTRU plus AES-GCM, the current `_encrypt_bytes` implementation uses `PureNTRUEncryptor` for version 4. Legacy hybrid decryption remains supported. This code inspection does not validate cryptographic security.

Name, phone, age and user ID are also stored directly as ChromaDB metadata in `add_person`. Consequently, the encrypted metadata copy does not mean all identity fields are encrypted at rest.

## Findings that affect interpretation

- The three ensemble circuits explicitly select PennyLane `default.qubit`. They are CPU simulations. The `quantum_device` setting does not change those hardcoded devices. The separate face gate attempts `lightning.qubit` and falls back to `default.qubit`. No quantum hardware is contacted.
- The configured `min_votes = 2` is unused by the recognition decision. One available matching embedding can suffice.
- Voting counts all retrieved neighbors, including weak matches. Its tie branch compares a candidate average with the incumbent maximum score, so it does not implement the documented average-versus-average tie rule consistently.
- `local_test_mode = true` marks liveness passed after the assessment frame count once positioning prerequisites pass. That branch does not require the computed motion or depth checks. It must not be interpreted as verified anti-spoofing.
- The face classifier accepts the crop with probability 1.0 when models are unavailable or inference raises. A passing self-check alone therefore cannot prove that classifier inference actually ran. Runtime validation must check the loaded singleton model and actual output.
- The ensemble initializes the older V2 embedder through its base constructor before substituting its own embedding path. Startup messages mentioning Haar wavelets or an 8-qubit embedder do not establish the active ensemble path.
- The circuit comments describe low, mid and high frequencies. The implemented split is over PCA component indices. This source does not establish that those indices are physical frequency bands.
- The metadata lookup uses top-one similarity independently of the voted winner. If those identities differ, returned identity metadata can belong to a different person from the voted name.
- The threshold is marked provisional in the supplied configuration. This archive provides no measured false acceptance rate, false rejection rate, or representative identity evaluation that establishes a suitable deployment threshold.

## Installation

The application is extracted under `Quantum3_REA/Quantum-3.0.0`. Its isolated `.venv` uses the existing Python 3.12 interpreter because the Python 3.11 installer did not respond. Installation retains the application's exact dependency pins. See `logs-install.txt` and the runtime validation files for results.

From the application directory, the kiosk can be launched with `.venv\Scripts\python.exe -m app.main`. Enrollment uses `.venv\Scripts\python.exe scripts\enroll.py --name "Your Name"`. No person was enrolled during analysis.

## Verified installation results

- Python 3.12.10, PyTorch 2.2.2+cpu, PennyLane and Lightning 0.44.0. All application dependency pins installed successfully.
- The initial PennyLane import failed because `gast` was missing. Installing `gast` corrected it. `requirements-local.txt` records the addition plus pytest, and `requirements-installed.txt` records exact installed versions. Original application requirements and recognition behavior were retained.
- `scripts/selfcheck.py --no-camera` finished with RESULT PASS. Startup generated the local NTRU keys and an empty persistent vector collection.
- The three supplied tests passed. These cover synthetic liveness logic and event storage, not identity accuracy.
- `scripts/verify_installation.py` independently confirmed that the face classifier singleton loaded, the ensemble checkpoint had no missing or unexpected keys, and synthetic embeddings were finite, 512-dimensional and unit length. The two synthetic inputs produced a cosine similarity of approximately 0.4632. This number is a component check and is not a face-recognition accuracy result.
- `pip check` found no broken requirements.
- Runtime evidence is in `Quantum-3.0.0/validation-selfcheck.txt`, `validation-models.json`, `validation-details.txt` and `validation-tests.txt`.
- Double-click `Launch-Quantum3.cmd` to launch the installed kiosk. The installation work did not open a camera, enroll identities, or measure recognition accuracy, live latency or anti-spoofing performance.
