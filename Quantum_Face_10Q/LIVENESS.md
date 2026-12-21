# Live 10Q webcam checks

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Open [Live-10Q.cmd](Live-10Q.cmd) and keep one face in view.
Start facing forward, turn slightly in the direction shown in the mirrored
preview, return to center, and repeat when prompted. Hold still at the end.
R resets the sequence. Q or Esc closes the camera.

The box and face score come from the CNN and simulated 10-qubit circuit.
Only the separate LIVE status counts as a pass. A green box on its own
does not establish liveness. This demo does not unlock anything.

## What the code checks

- One continuously tracked YuNet candidate, sufficient face size, and two
  prompted head turns measured from eye and nose positions. A new track,
  missing face or multiple candidates starts over.
- The blur, visibility and CNN-VQC checks must pass again at center.
- Two CPU MiniFASNet models score the surrounding RGB crops. After the
  second return, six or more valid scores are required. The median of up
  to nine scores must reach 0.60 and the current score must reach 0.50.
  These are prototype thresholds, not calibrated probabilities.
- Live status lasts at most 15 seconds. When quality is insufficient
  the displayed result returns to NOT VERIFIED. Never use the internal
  phase alone as a decision. Challenge.passed is the current result.
- Webcam images are held only in memory. The video file runner has no
  liveness requirement.

## First run

The USB webcam at 640 x 480 completed TURN1, BACK1, TURN2, BACK2, LIVE
at frames 348, 424, 451, 533 and 555 respectively. The AMD OpenCL circuit
executed on gfx90c. Run .venv/Scripts/python.exe check_pad.py from this
folder to repeat the reference-image and challenge tests. The model
scores on image_F1, image_F2 and image_T1 were 0.229, 0.002 and 1.000
respectively. These three static samples test only the RGB component.
No physical attack trials were established by those tests.

This RGB prototype can make both false accepts and false rejections.
It provides neither depth verification nor identity matching. It has
not been qualified for access control.

## Third-party files

[Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
by Minivision supplies the two checkpoints, MiniFASNet.py,
generate_patches.py, the upstream test.py reference and three example
images under models_liveness. See [the included license](models_liveness/LICENSE).

