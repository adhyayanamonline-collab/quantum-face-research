# Webcam identity recognition

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

## Run it

Open [Recognize-10Q.cmd](Recognize-10Q.cmd) for the normal camera.
A green box shows a registered name after three matching frames.
Orange means Unknown, including while the first matches are being confirmed.
Blurred, incomplete and rejected face crops are hidden.
Normal camera labels are suggestions only. There is no liveness challenge during
ordinary viewing, so a photo or screen could be labeled with a name.

1. Click **+ Register** or press **R**. Enter the display name of a consenting person.
2. Face the camera alone. Follow the two head turns and look straight ahead.
   After liveness passes, three consistent views are saved as one encrypted template.
   **Cancel** or **Esc** cancels registration without saving.
3. The app returns to the camera automatically and uses the updated gallery.
   Press **Q** to close.

For a fresh liveness challenge before matching, open [Verified-10Q.cmd](Verified-10Q.cmd).
The previous standalone [Enroll-10Q.cmd](Enroll-10Q.cmd) and
[Live-10Q.cmd](Live-10Q.cmd) are still available. The video runner does not perform identity searches.

## Data and scope

The identity launchers use a local gallery under
`%LOCALAPPDATA%\Quantum_Face_10Q\gallery`. Each .qface file contains a display name,
a 512-float template and a model version, encrypted for the current Windows
account with DPAPI. The gallery is separate from Quantum-3 and ChromaDB. The
preview does not write webcam frames. Treat the templates as sensitive.
There is no access grant, lock control or unattended registration.

## Identity path

1. Both modes check face quality and the CNN-VQC score. Registration and verified
   recognition also require active and passive liveness. It clears recognition history if the face track changes or liveness drops.
2. YuNet supplies five landmarks. OpenCV SFace aligns the image and extracts a
   normalized 128-value descriptor. The checkpoint is copied from the local
   Quantum_Face_Detector project.
3. [identity_encoder.py](identity_encoder.py) groups the descriptor into sixteen
   eight-value blocks. Each block is encoded into the ten input slots of the
   original ensemble. Inputs 7 and 9 (zero-based) have no observable effect
   on the original circuit because their RZ rotations on zero states only
   contribute a global phase. These slots are fixed.
4. [quantum_identity.py](quantum_identity.py) evaluates three distinct simulated
   circuits in batches over the sixteen blocks. A uses six qubits, B six and C
   four. The fixed gates are compiled into small complex matrices using the
   supplied PennyLane definitions. Each circuit produces one Z expectation per
   qubit. This is CPU state-vector simulation. The earlier 10-qubit face gate
   continues using AMD OpenCL.
5. The original Quantum-3 ensemble checkpoint maps the 6, 6 and 4 outputs to
   three attention-weighted 64-value vectors. The concatenated 192 values pass
   through 256 and 512 units. The classifier head for the checkpoint's original
   classes is excluded from matching. Each normalized 512-value block response
   is centered and projected to 32 components. Sixteen blocks yield 512 values.
   The final L2-normalized embedding depends on all three circuits. The raw SFace
   descriptor is neither saved nor compared by the webcam matcher.
6. The fixed block projection was fitted with SVD on 1,024 seeded synthetic
   input blocks. Preserve vendor/models/identity_projection.npz with the weights.
   No identity training was performed on the Sydney or Delhi videos, or the webcam.
7. [identity_gallery.py](identity_gallery.py) compares each query to normalized
   templates by cosine similarity. The best template must pass the calibration
   cutoff and lead the runner-up by at least 0.05. Cosine similarity is not
   a probability. The earlier gate score and liveness state are separate.

## Reproduction and limitations

- [quantum_identity.py](quantum_identity.py) checks numerical parity with the
  original unbatched PennyLane ensemble and tests sensitivity to each angle.
- [benchmark_identity.py](benchmark_identity.py) compares the original PCA
  encoder, adapted ensemble and SFace using aligned images from the same
  local CelebA archive. The validation partition sets thresholds. A separate
  test partition contains different people. Each uses 50 enrolled identities
  with three images per template and three separate queries, and 50 unknown
  identities with three queries each. Only identities with enough usable
  detections enter the benchmark. No identity gallery is saved by the benchmark.
- [identity_benchmark.json](identity_benchmark.json) contains counts, the model
  version and the calibrated decision settings. Keep it with the application.
  Each method uses its own threshold based on the largest incorrect calibration
  score plus a 0.02 margin and a minimum cutoff. The raw top-1 comparison uses
  no threshold. The known and unknown query splits are independent of the
  calibration people. Pretraining overlap with these celebrities is unknown.
- [test_identity.py](test_identity.py) uses a temporary encrypted test gallery,
  simulated liveness flags and dataset images. It does not open a webcam.
  The photo benchmark measures the embedding and matcher, excluding webcam
  quality gates, registration consistency checks and liveness.
- Use the project .venv Python to run the scripts. Model loading can take a
  few seconds. The local research results do not establish security, performance
  on your webcam, or a quantum advantage.

