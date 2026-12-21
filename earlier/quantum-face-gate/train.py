"""Train the earlier VQC architecture; save all inference preprocessing."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import pennylane as qml
import torch

from quantum_gate import PREPROCESS, VQC, MeasurementVQC, pixels, to_angles


def load_data(root, crops, limit):
    cascade = None if crops else cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    features, labels, records, groups = [], [], [], []
    seen = {}
    for label, folder in enumerate(("nonfaces", "faces")):
        count = 0
        for path in sorted((root / folder).rglob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            image = cv2.imread(str(path))
            if image is None:
                continue
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Same image has conflicting labels: {path}")
                continue
            seen[digest] = label
            crop = image
            if not crops:
                if label:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    boxes = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                    if not len(boxes):
                        continue
                    x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
                else:
                    h, w = image.shape[:2]
                    w = h = max(1, min(h, w) // 2)
                    x, y = (image.shape[1] - w) // 2, (image.shape[0] - h) // 2
                crop = image[y:y+h, x:x+w]
            features.append(pixels(crop))
            labels.append(label)
            # WIDER preparation puts all crops from one source in <hash>__*.jpg.
            group = path.stem.split("__")[0] if "__" in path.stem else digest
            groups.append(group)
            records.append({"path": str(path.resolve()), "label": label, "group": group, "sha256_pixels": digest})
            count += 1
            if limit and count >= limit:
                break
        if count < 8:
            raise ValueError(f"Need at least 8 usable unique {folder}; found {count}")
    return np.stack(features), np.array(labels), np.array(groups), records


def split_data(labels, groups, seed):
    # Source grouping prevents positive/negative crops of the same image leaking across partitions.
    for train, heldout in GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=seed).split(labels, labels, groups):
        if len(train) >= 9 and set(labels[train]) == {0, 1} and set(labels[heldout]) == {0, 1}:
            return train, heldout
    raise ValueError("Need more independent source images for a two-class held-out split")


def train(args):
    if args.epochs < 1 or args.batch_size < 1 or args.limit < 0:
        raise ValueError("Epochs/batch size must be positive; limit must be non-negative")
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    measurement = getattr(args, "measurement_head", False)
    def progress(**values):
        state = {"phase": "training", "epochs": args.epochs, "elapsed_s": time.monotonic()-started,
                 "quantum_measurement_head": measurement, "history": history, **values}
        temporary = args.output / "progress.tmp"
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(args.output / "progress.json")
    history = []
    progress(phase="Loading images")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    x, y, groups, records = load_data(args.data, args.crops, args.limit)
    train_ids, heldout_ids = split_data(y, groups, args.seed)
    calibration_ids = np.array([], dtype=int)
    if measurement:
        local_train, local_calibration = split_data(y[train_ids], groups[train_ids], args.seed+1)
        calibration_ids, train_ids = train_ids[local_calibration], train_ids[local_train]
    progress(phase="Fitting training-only PCA", train_count=len(train_ids), heldout_count=len(heldout_ids))
    pca = PCA(n_components=8, svd_solver="randomized", random_state=args.seed)
    reduced = pca.fit_transform(x[train_ids])
    minimum, maximum = float(reduced.min()), float(reduced.max())
    angles = to_angles(x, pca.mean_, pca.components_, minimum, maximum)
    model = MeasurementVQC() if measurement else VQC()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(angles[train_ids]), torch.tensor(y[train_ids], dtype=torch.long)),
        batch_size=args.batch_size, shuffle=True)
    for epoch in range(args.epochs):
        model.train()
        total, correct = 0.0, 0
        for batch, target in loader:
            optimizer.zero_grad()
            logits = model(batch)
            loss = torch.nn.functional.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            correct += int((logits.detach().argmax(dim=1) == target).sum())
        history.append({"epoch": epoch + 1, "train_loss": total / len(train_ids), "train_accuracy": correct / len(train_ids)})
        print(json.dumps(history[-1]), flush=True)
        progress(phase="Training quantum circuit", epoch=epoch+1, train_count=len(train_ids),
                 calibration_count=len(calibration_ids), heldout_count=len(heldout_ids))
    model.eval()
    with torch.inference_mode():
        probabilities = torch.cat([torch.softmax(model(batch), dim=1)[:, 1] for batch in
                                   torch.from_numpy(angles[heldout_ids]).split(args.batch_size)]).numpy()
    threshold = 0.5
    if measurement:
        with torch.inference_mode():
            calibration_probabilities = torch.cat([torch.softmax(model(batch), dim=1)[:, 1] for batch in
                torch.from_numpy(angles[calibration_ids]).split(args.batch_size)]).numpy()
        negative = calibration_probabilities[y[calibration_ids] == 0]
        threshold = min(1.0, float(np.quantile(negative, 0.99, method="higher")) + 1e-6)
        print(f"Calibrated threshold from independent negative crops: {threshold:.6f}", flush=True)
    predicted = (probabilities >= threshold).astype(int)
    metadata = {"architecture": "vqc8x3-z1-measurement-v1" if measurement else "vqc8x3-z2-linear2-v1", "preprocess": PREPROCESS,
                "labels": {"0": "Non-face", "1": "Face"}, "seed": args.seed,
                "epochs": args.epochs, "train_count": len(train_ids), "heldout_count": len(heldout_ids),
                "calibration_count": len(calibration_ids), "threshold": threshold,
                "threshold_method": "99th percentile of calibration non-face scores" if measurement else "fixed 0.5",
                "training_mode": "prepared-crops" if args.crops else "haar-face-center-background",
                "simulator": "default.qubit", "angle_clipping": False,
                "versions": {"torch": str(torch.__version__), "pennylane": qml.__version__, "sklearn": sklearn.__version__},
                "evaluation": {"accuracy": float(accuracy_score(y[heldout_ids], predicted)),
                    "roc_auc": float(roc_auc_score(y[heldout_ids], probabilities)),
                    "confusion_matrix_rows_true_0_1": confusion_matrix(y[heldout_ids], predicted, labels=[0, 1]).tolist()},
                "limitations": "Crop classification only; held-out sources are not guaranteed identity-disjoint. Not a full-frame detector benchmark."}
    torch.save(model.state_dict(), args.output / "weights.pt")
    np.savez_compressed(args.output / "preprocess.npz", mean=pca.mean_, components=pca.components_,
                        minimum=minimum, maximum=maximum)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    train_set, calibration_set = set(train_ids.tolist()), set(calibration_ids.tolist())
    with (args.output / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "group", "sha256_pixels", "split"])
        writer.writeheader()
        for index, row in enumerate(records):
            writer.writerow(dict(row, split="train" if index in train_set else "calibration" if index in calibration_set else "heldout"))
    progress(phase="Complete", epoch=args.epochs, evaluation=metadata["evaluation"], threshold=threshold,
             train_count=len(train_ids), calibration_count=len(calibration_ids), heldout_count=len(heldout_ids))
    print(json.dumps(metadata["evaluation"], indent=2))
    print(f"Saved complete model bundle: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing faces/ and nonfaces/")
    parser.add_argument("--output", type=Path, required=True, help="New bundle directory")
    parser.add_argument("--crops", action="store_true", help="Inputs are already face/background crops")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Maximum usable samples per class; 0 means all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--measurement-head", action="store_true", help="Use qubit measurement directly; no learned classical classifier")
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
