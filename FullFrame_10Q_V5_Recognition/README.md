# V5 laptop recognition

> **Archive note** · See the [setup guide](../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

Run from PowerShell in this folder. Both launchers use the existing
`ThreeCircuit_Research\.venv` Python interpreter. V5 inference files, trained
weights, SFace, DirectML dependencies and the gallery are local to this folder.

## Register

    .\Register.cmd "Alex"

This runs register.py. Stand close with one fully visible face, then press
Space. Look forward and turn slightly. Eight consistent samples are averaged
and normalized. Space restarts collection and Q cancels before completion.
The window closes when registration succeeds. Use a different name for each
person. Names use up to 30 printable ASCII characters.

## Recognize

    .\Live.cmd
    .\Live.cmd --similarity 0.60
    .\Live.cmd --video "D:\videos\example.mp4"

This runs live.py. Restart it after registering someone. Q stops the preview,
B toggles boxes, and M changes the lower panel. Both programs accept
`--camera 1` for another webcam. Webcam frames are mirrored. Video frames are
not mirrored. No recordings are saved.

## What gets compared

V5 uses the custom CNN on AMD DirectML, a simulated 10-qubit verifier on AMD
OpenCL with a CPU projection and readout, and the V5 decoder on DirectML.
The CNN proposal level stays at 0.65. Only full-face predictions at or above
0.90 reach the decoder. The cleaned mask locates a crop in the original frame.
OpenCV SFace on CPU extracts a normalized 128-dimensional vector from this
crop without YuNet or landmark alignment. Small crops below 48 pixels on
either side skip recognition. Registration requires at least 72 pixels.

Registration checks cosine similarity against the running template from
the second sample onward (minimum 0.45). Live matching compares each vector
against every saved template. A name requires cosine similarity of at least
0.55 and a lead of at least 0.05 over the runner-up. Otherwise the result
is Unknown. The number beside the name is the best cosine score, not a
probability. Raise --similarity to reduce false matches at the cost of
rejecting more genuine faces.

## Local data and tests

Only register people who agree. The local file `gallery/people.json` contains
names and biometric templates in plain text. Keep it private. No raw
registration pictures are saved. To remove a person, close the apps and
remove their entry from the JSON object. The demo has no liveness check.

Run `test_gallery.py` with the shared Python interpreter to check registration,
cancellation before capture, duplicate handling and matching with synthetic
vectors. `check_faces.py` uses the existing local CelebA test archive for a
small two-photo enrollment check. Neither script changes the real gallery.
