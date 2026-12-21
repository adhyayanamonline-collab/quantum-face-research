# Jetson quantum GPU runtime

Start from `~/CHAA_Face_Recognition_Jetson`:

```bash
bash run_jetson_quantum_gpu.sh
```

Uses the existing NVIDIA PyTorch environment `~/anaconda3/envs/auv2024` (Python 3.8, NVIDIA torch 1.14, CUDA 11.4). `CHAA_GPU=1` requires CUDA and enables:

- YuNet inference through TensorRT 8.5 (`face_recognition_app/models/yunet_gpu.engine`).
- CUDA box decoding and non-maximum suppression.
- FaceNetCNN face scoring and identity embedding on CUDA.
- PCA projection and angle scaling on CUDA, using exported PCA mean/components (`models/pca_gpu.npz`).
- Eight-qubit state-vector simulation and its trained two-output linear classifier on CUDA.
- Gallery cosine comparison on CUDA when identities are enrolled.

Camera USB capture, grayscale/CLAHE/gamma enhancement, crop preparation, Tkinter display, video writing, and database files still use CPU. This is GPU inference, not an entirely GPU-only application.

## Classical GPU runtime

Start the classical app with `bash run_jetson_classical_gpu.sh`. Only one app can own the OAK camera at a time; stop the other live app before starting it.

Classical GPU mode uses the same TensorRT YuNet detector, its own FaceNetCNN on CUDA, CUDA PCA projection and min/max scaling, its trained classical MLP on CUDA, SFace through TensorRT (`classical_face_recognition/models/sface_gpu.engine`), and CUDA gallery matching. CPU mode retains Haar detection. Using YuNet for GPU mode changes the proposal detector, so prior Haar timing results are not comparable as an identical pipeline.

On a fixed video-frame crop, CPU versus GPU CNN/MLP probability error was at most 4.5076e-07; SFace embedding cosine similarity was 0.99999994. CNN, MLP and PCA tensors were verified on `cuda:0`. Results are saved as `CLASSICAL_GPU_CHECK.json` on the Jetson.

The VQC implementation matches the current checkpoint architecture: RX embedding, three StronglyEntanglingLayers, two Pauli-Z expectations, and Linear(2,2). Compared five seeded random inputs against the PennyLane CPU model: maximum absolute logit error was 1.3113022e-06. Black-frame detection returned no boxes; video-frame detection returned three boxes. CNN, VQC and embedder parameters were confirmed on `cuda:0`.

Runtime log: `/tmp/chaa_oak_quantum_gpu.log`. The launcher prints the CNN, VQC and detector devices. Press q or Esc in the live window to close it. Earlier CPU benchmarks describe the previous runtime and must not be presented as GPU measurements.

The TensorRT engine is built for this Jetson and TensorRT version. Rebuild after changing device or runtime:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=face_recognition_app/models/face_detection_yunet_2023mar.onnx --saveEngine=face_recognition_app/models/yunet_gpu.engine --buildOnly
```
