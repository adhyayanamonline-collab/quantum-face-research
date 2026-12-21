# Running the archive

Run commands from the repository root unless a section changes folders. Keep the folder names together. Several Windows launchers resolve a sibling Python environment by relative path. The project READMEs describe the machines and data used for the original runs. This guide describes a fresh clone.

## Check a download without a GPU

```powershell
python verify_archive.py
```

Use Python 3.12 for the original Python projects. The verifier uses the standard library. It checks the 57 paths in [weights.sha256](weights.sha256), compiles Python source in memory, checks V5 calibration, compares the saved Python and C decisions, and recomputes V5 and V6 totals from the saved traces. It does not load pickle files or open a camera. A passing result says nothing about GPU availability or performance on new images. Only load serialized models from sources you trust.

## V6 or V5 in C on Windows

Use a Windows x64 machine with MSVC C17 tools, Windows SDK and an OpenCL GPU supporting 256-thread workgroups. Use an x64 developer prompt with the SDK configured. The supplied build script also knows the VS 18 Build Tools location. For that machine layout, `pwsh -File .\Setup-SDK.ps1` from either C folder restores the two pinned Microsoft SDK packages in the temporary directory and checks their hashes. It does not install a compiler.

```powershell
Set-Location .\FullFrame_10Q_V6_C
.\Build.cmd
.\V6.exe --help
.\V6.exe --video "D:\videos\example.mp4" --headless --frames 100 --json trial.json
.\V6.exe --video "D:\videos\example.mp4" --realtime
Set-Location ..
```

Replace the example path with a video you have permission to process. Choose a fresh output filename. For a camera, use `Webcam-AMD.cmd`. Keep `src` and `models` beside the executable. Use `--all-frames` for exhaustive processing. JSON selects exhaustive processing automatically. The New Delhi shortcuts require a matching local MP4 one level up. For V5 use `FullFrame_10Q_V5_C`, `Build.cmd` and `V5.exe` with `--video` or `--camera 0`. Both C folders include packed weights and Khronos headers. Neither requires Python for inference. See [V5 C](FullFrame_10Q_V5_C/README.md) and [V6 C](FullFrame_10Q_V6_C/README.md) for input sizes, color conventions and rebuilds.

## Shared AMD environment for the Python lineage

The saved Windows runs used Python 3.12, PyTorch 2.2.2, NumPy 1.26.4, OpenCV contrib 4.11.0.86 and PyOpenCL 2026.1.5. Install the GPU vendor's OpenCL runtime. The following recreates the historical package layout. It requires the corresponding packages to be available for your platform.

```powershell
py -3.12 -m venv .\ThreeCircuit_Research\.venv
$python = (Resolve-Path .\ThreeCircuit_Research\.venv\Scripts\python.exe).Path
& $python -m pip install -r .\ThreeCircuit_Research\requirements.txt
& $python -m pip install --no-deps torch-directml==0.2.1.dev240521
& $python .\FullFrame_10Q_V5_Recognition\test_gallery.py
Push-Location .\FullFrame_10Q_V5
& $python check_gpu.py
.\Webcam-AMD.cmd
Pop-Location
```

The original DirectML wheel declared Torch 2.2.1. Those runs used 2.2.2 with the wheel isolated in each project's `deps` folder. The example installs it once in the shared environment with dependency resolution disabled for that package. The patch mismatch can affect portability. Use a separate environment for other Torch projects. If a wheel is unavailable, obtain the matching local wheel for CPython 3.12 x64. The gallery test uses synthetic vectors in a temporary directory. The gradient test compares analytic and numerical derivatives. Camera access is needed only for the last launcher.

For V1 through V5, enter the corresponding folder and run `Webcam-AMD.cmd` or `Segment.cmd "D:\videos\example.mp4"`. The latter writes an overlay. Use `Q` to exit. V5 recognition requires SFace. Run `Register.cmd "Demo"` with one consenting person, then `Live.cmd`. Treat `gallery/people.json` as sensitive plaintext. This variant has no liveness challenge.

## External model files

The repository includes project checkpoints and the legacy Quantum 3 model files. Source OpenCV ONNX and Minivision checkpoints separately under their respective terms. The original filenames are listed below. Supply actual binary files, as Git LFS pointer files will fail verification.

| Files | Source | Required by |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Crop preparation, earlier detectors, 10Q camera and three-circuit recognition |
| `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Identity matching and benchmarks |
| `2.7_80x80_MiniFASNetV2.pth` and `4_0_0_80x80_MiniFASNetV1SE.pth` | [Minivision Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | 10Q liveness |

Place any subset in a folder, then run the helper. It checks the exact SHA-256 values recorded locally. It skips missing names and refuses to replace conflicting files. Run again with another source folder if needed.

```powershell
python restore_models.py "D:\models" --check
python restore_models.py "D:\models"
```

## Other environments

- **Quantum Face 10Q** uses its own local `.venv`. Create it inside `Quantum_Face_10Q` with Python 3.12. The [installed package snapshot](Quantum_Face_10Q/requirements-installed.txt) records the original versions. Restore external models first. Read [recognition](Quantum_Face_10Q/RECOGNITION.md) and [liveness](Quantum_Face_10Q/LIVENESS.md) before running `Recognize-10Q.cmd` or `Verified-10Q.cmd`. The ordinary preview can label a photo. The DPAPI gallery stays under the Windows profile.
- **ThreeCircuit Research** uses the shared environment, YuNet and SFace. From that folder run `.\.venv\Scripts\python.exe recognize.py "first.jpg" "second.jpg" --cpu` for photo comparison. The camera preview keeps a temporary reference in memory. Thresholds came from a multi-person benchmark.
- **Jetson** uses CUDA-enabled PyTorch, NumPy, OpenCV and DepthAI on the board. Tk is needed for the desktop preview. Copy `FullFrame_10Q_V5_Jetson` to the board. Use `python live.py --headless --frames 100` with an OAK RGB camera in your board environment, or adjust the interpreter in `run.sh`. The original parity script expects local `reference.npz` and `sample.png` fixtures, excluded here.
- **Legacy projects** have separate requirements. The root `Quantum3-Face.cmd` expects `Quantum3_REA/Quantum-3.0.0/.venv`. The original application has [requirements](Quantum3_REA/Quantum-3.0.0/requirements-app.txt) and [local additions](Quantum3_REA/Quantum-3.0.0/requirements-local.txt). Read the [analysis](Quantum3_REA/ANALYSIS.md) before any use. Earlier CHAA GPU mode additionally needs a locally built TensorRT engine and PCA export. Some earlier scripts refer to a separate classical comparison project.

## Rebuilding training data and experiments

No face corpus, street footage, user registrations, cached feature tensors or virtual environments are distributed. Obtain authorized copies. Run training in a working copy because it replaces saved checkpoints, thresholds and metrics.

| Project | Data and order of operations |
| --- | --- |
| ThreeCircuit | Put `celeba-local.zip` and `identity_CelebA.txt` under `ThreeCircuit_Research/data`. Check the archive layout in [prepare.py](ThreeCircuit_Research/prepare.py). Use `Train.cmd` for preparation, fitting and evaluation. `Benchmark.cmd` assumes the cached splits exist. |
| Hybrid U-Net | Restore YuNet, provide CelebA and run `prepare.py`. The original AMD training entry is `amd.py`. Rebuilding video montages requires the source videos and `sample.py`. |
| V1 and V2 | Set the local WIDER FACE root in `prepare.py` and check `negatives.py`. Prepare foreground and background windows before training. V1 starts from the hybrid crop model. V2 starts from the copied V1 checkpoint. |
| V3 | Set the dataset root in `data.py`. It reads WIDER and `../Quantum_Face_10Q/downloads/celeba-local.zip` with landmark CSV and aligned images. Keep V2 validation arrays available for evaluation. |
| V4 | Supply the V3 training and validation windows, then run CNN training, gate training, tuning and evaluation. The launcher also expects the comparison video inputs. |
| V5 | Update the root in `dataset.py` to the directory with `wider_raw/wider_face_split` and `downloads/WIDER_{train,val}.zip`. Run `dataset.py` and `features.py` before `train.py`. Use `train.py --evaluate` with the cached tensors for calibration and evaluation. |
| V6 | `Prepare-Data.ps1` consumes V4 `wider.npz` and `celeba.npz` and V5 `train.npz`, `val.npz`, `bg_val.npz` and `background.npy`. `Train-AMD.cmd` rebuilds the center head using the native trainer. |

For fresh C parity runs, `Validate.ps1 -Source` expects the original V5 directory with the three city arrays and corresponding gate traces. V6 also accepts `-SkipWider` or `-WiderRaw` for a local WIDER validation tree. Training scripts and historical hash checks can require the original cached files and folder layout. The saved comparisons can be inspected without reconstructing those inputs.
