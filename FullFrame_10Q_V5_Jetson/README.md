# V5 on Jetson Xavier

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

From this folder on the board run ./run.sh for the OAK-D Lite RGB preview.
From the laptop run ssh jetson "cd ~/FullFrame_10Q_V5_Jetson && ./run.sh" after closing any active preview with Q.
The window opens on the Jetson desktop (default :1). B toggles boxes, M changes the lower view, Q or Escape closes the app. Use ./run.sh --width 256 for a larger detector input than the live default of 128.
Run ./run.sh --headless --frames 100 for a bounded camera test.
Run ~/anaconda3/envs/auv2024/bin/python check.py to compare the simulated circuit against AMD reference outputs and exercise the decoder on the sample street frame.

DepthAI provides 640x480 RGB frames in OpenCV BGR order. Stereo depth is unused. CUDA runs the detector, crop encoder, trained 10-qubit simulation, readout and decoder. CPU code prepares fixed circuit matrices at startup and handles proposals, crop preparation, threshold decisions, mask cleanup and Tk display. The verifier uses the saved three-class cutoff. Only accepted full-face candidates reach the decoder. Live counts refer to each frame, with the last count taken after mask cleanup.
This is an inference-only copy. Training and the AMD original stay on the laptop.
