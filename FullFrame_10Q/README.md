# Full-frame 10Q face segmentation

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Run Webcam-AMD.cmd to open camera 0. No camera frames are written to disk. Press M to cycle through overlay, cutout and mask. The lower panel always shows all three source, cutout and mask images. Press + or - to adjust the threshold in 0.05 increments. Press Q or Esc to close. To use another camera or a larger model input, run the following from PowerShell in this directory.

    .\Webcam-AMD.cmd --camera 1 --width 256

Run Segment.cmd with a quoted video path. It writes a silent overlay to results and shows the same live controls. The output long edge is capped at 960 pixels. Stopping early saves the processed portion.

    .\Segment.cmd "D:\videos\example.mp4"

## How it works

The whole image is resized with aspect ratio preserved, then padded to multiples of 32. At 640 x 480 capture the default model input is 128 x 96. The convolutional encoder, extra spatial context block, skip connections and decoder use AMD DirectML. The shared 10-qubit variational circuit runs on AMD OpenCL at each of 12 grid positions. The decoder returns one probability per input pixel. After unpadding and resizing, a threshold of 0.5 defines the face region. Camera capture, preprocessing and display run on the CPU. No detector, tracking, identity search or liveness check runs. The mask combines all predicted faces.

## Training and evaluation

The starting weights in amd_hybrid.pt came from the earlier crop model trained with YuNet-assisted automatic targets. The added context layers start from random weights. No YuNet code or detector weights are required here. prepare.py uses local WIDER FACE annotations to choose varied windows and seed GrabCut with ellipses. Training windows are biased toward visible larger faces. negatives.py selects background windows outside annotated boxes. These approximate labels can include hair or miss faces.

Train-AMD.cmd retrains using the cached arrays, overwriting this project's checkpoints and metrics. The first stage uses 1,536 training windows for eight epochs. Three refinement epochs mix in 512 background windows. Selection uses pixel Dice on 128 WIDER validation windows. Another 128 windows from separate files are used for reporting. Some Adam optimizer work falls back to CPU. The launchers reuse the existing sibling ThreeCircuit_Research Python environment and this folder's private DirectML package.

check.py writes test.json and tests the effect of setting circuit outputs to zero. This is a dependence check, not an independently trained classical control. validation.png shows source, overlay, cutout, prediction and automatic target. streets.jpg shows original, 128-wide and 256-wide predictions on two cached frames per city. These are qualitative samples. The model may miss distant faces or segment unrelated objects in cluttered backgrounds. Larger input sizes change the apparent scale of faces and can introduce additional false positives.
