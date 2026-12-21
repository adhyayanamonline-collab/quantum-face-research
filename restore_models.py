"""Copy locally supplied third-party models into a clone. Never scan galleries or overwrite files."""
import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj

ROOT = Path(__file__).resolve().parent
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
PAD1 = "2.7_80x80_MiniFASNetV2.pth"
PAD2 = "4_0_0_80x80_MiniFASNetV1SE.pth"
HASHES = {
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    SFACE: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    PAD1: "a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
    PAD2: "84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990",
}
TARGETS = {
    YUNET: ["Hybrid_UNet/yunet.onnx", "Quantum_Face_10Q/models_10q/" + YUNET,
            "ThreeCircuit_Research/models/" + YUNET,
            "earlier/Quantum_Face_Detector/quantum_live_detector/models/" + YUNET,
            "earlier/CHAA/face_recognition_app/models/" + YUNET,
            "earlier/CHAA/quantum_ensemble_app/models/" + YUNET],
    SFACE: ["Quantum_Face_10Q/vendor/models/" + SFACE, "ThreeCircuit_Research/models/" + SFACE,
            "FullFrame_10Q_V5_Recognition/" + SFACE,
            "earlier/Quantum_Face_Detector/quantum_live_detector/models/" + SFACE,
            "earlier/CHAA/face_recognition_app/models/" + SFACE],
    PAD1: ["Quantum_Face_10Q/models_liveness/" + PAD1],
    PAD2: ["Quantum_Face_10Q/models_liveness/" + PAD2],
}


def verify(path, name):
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise SystemExit(f"Unexpected SHA-256 for {path}. Check the file version.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder with one or more named models")
    parser.add_argument("--check", action="store_true", help="Check only, without copying")
    args = parser.parse_args()
    found = 0
    for name, paths in TARGETS.items():
        src = args.folder / name
        if not src.is_file():
            print("Skipped", name)
            continue
        verify(src, name)
        found += 1
        for path in paths:
            target = ROOT / path
            if target.exists():
                verify(target, name)
            elif not args.check:
                target.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as source, target.open("xb") as output:
                    copyfileobj(source, output)
                verify(target, name)
                print("Copied", path)
        print("Verified", name)
    if not found:
        raise SystemExit("No supported model files supplied.")


if __name__ == "__main__":
    main()
