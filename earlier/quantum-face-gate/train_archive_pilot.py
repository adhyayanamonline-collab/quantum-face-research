"""Train and evaluate the original eight-qubit VQC on a balanced archive pilot."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
import pickle
from statistics import median
import tarfile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits
import torch

from quantum_gate import PREPROCESS, QuantumGate, VQC, pixels, to_angles


SPLIT_COUNTS = {"train": 700, "validation": 150, "test": 150}
PARTITIONS = dict(enumerate(SPLIT_COUNTS))
CELEBA_IDENTITY_MD5 = "32bd1bd63d3c78cd57e08160ec5ed1e2"
CIFAR_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


def file_digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def csv_rows(archive, name):
    with TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def identity_map(path):
    if path is None:
        return {}
    if file_digest(path, "md5") != CELEBA_IDENTITY_MD5:
        raise ValueError("The CelebA identity file does not match the published checksum")
    with path.open(encoding="utf-8") as stream:
        return dict(line.split() for line in stream)


def celeba_crop(image, points):
    if image is None:
        raise ValueError("Invalid CelebA JPEG")
    height, width = image.shape[:2]
    if np.any(points < 0) or np.any(points >= (width, height)):
        raise ValueError("Landmarks outside the aligned image")
    low, high = points.min(axis=0), points.max(axis=0)
    side = int(max(80, (high[0] - low[0]) * 2.25, (high[1] - low[1]) * 2.6))
    side = min(side, width, height)
    center = (low + high) / 2
    x = int(np.clip(center[0] - side / 2, 0, width - side))
    y = int(np.clip(center[1] - side * 0.56, 0, height - side))
    return image[y:y + side, x:x + side], (x, y, side, side)


def celeba_examples(path, identities, rng, audit):
    candidates = defaultdict(list)
    duplicates = defaultdict(list)
    archive_ids = {}
    with ZipFile(path) as archive:
        for info in archive.infolist():
            if info.filename.lower().endswith(".jpg"):
                name = PurePosixPath(info.filename).name
                if name in archive_ids:
                    raise ValueError(f"Ambiguous CelebA image name {name}")
                archive_ids[name] = info
                duplicates[info.CRC, info.file_size].append(name)

        partitions = {row["image_id"]: int(row["partition"])
                      for row in csv_rows(archive, "list_eval_partition.csv")}
        if partitions.keys() != archive_ids.keys() or (identities and identities.keys() != archive_ids.keys()):
            raise ValueError("CelebA image names and annotations do not match")

        duplicate_names = set()
        for names in duplicates.values():
            if len(names) < 2:
                continue
            by_digest = defaultdict(list)
            for name in names:
                by_digest[hashlib.sha256(archive.read(archive_ids[name])).hexdigest()].append(name)
            for group in by_digest.values():
                if len(group) > 1:
                    audit["celeba_duplicate_groups"] += 1
                    audit["celeba_cross_partition_duplicate_groups"] += len({partitions[name] for name in group}) > 1
                    duplicate_names.update(group)
        audit["celeba_duplicate_files_excluded"] = len(duplicate_names)

        # Keep a person eligible for only their latest official partition.
        identity_partition = {}
        for name, person in identities.items():
            identity_partition[person] = max(partitions[name], identity_partition.get(person, 0))
        for name, partition in partitions.items():
            if name in duplicate_names:
                continue
            if identities and identity_partition[identities[name]] != partition:
                audit["celeba_cross_partition_identity_files_excluded"] += 1
                continue
            candidates[PARTITIONS[partition]].append(name)

        selected = {name for split, count in SPLIT_COUNTS.items()
                    for name in rng.choice(sorted(candidates[split]), size=count, replace=False)}
        for row in csv_rows(archive, "list_landmarks_align_celeba.csv"):
            name = row["image_id"]
            if name not in selected:
                continue
            data = archive.read(archive_ids[name])
            points = np.array([[int(row[f"{point}_{axis}"]) for axis in ("x", "y")]
                               for point in ("lefteye", "righteye", "nose", "leftmouth", "rightmouth")])
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            crop, bounds = celeba_crop(image, points)
            digest = hashlib.sha256(data).hexdigest()
            yield {"id": name, "source": "celeba", "source_class": "face", "label": 1,
                   "split": PARTITIONS[partitions[name]], "group": identities.get(name, name),
                   "sha256": digest, "crop_xywh": ",".join(map(str, bounds))}, crop


def cifar_examples(path, rng):
    if file_digest(path, "md5") != CIFAR_ARCHIVE_MD5:
        raise ValueError("CIFAR archive checksum differs from the official Python archive")
    train_batches = {f"data_batch_{idx}" for idx in range(1, 6)}
    classes = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            name = PurePosixPath(item.name).name
            if name not in train_batches and name != "test_batch":
                continue
            with archive.extractfile(item) as stream:
                # This exact archive has been checksum-verified before loading its pickle.
                batch = pickle.load(stream, encoding="bytes")
            images = batch[b"data"]
            labels = np.asarray(batch[b"labels"])
            quotas = {"test": 15} if name == "test_batch" else {"train": 14, "validation": 3}
            for category, category_name in enumerate(classes):
                rows = rng.choice(np.flatnonzero(labels == category), size=sum(quotas.values()), replace=False)
                offset = 0
                for split, count in quotas.items():
                    for idx in rows[offset:offset + count]:
                        image_id = f"{name}:{idx}"
                        rgb = images[idx].reshape(3, 32, 32).transpose(1, 2, 0)
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        yield {"id": image_id, "source": "cifar10", "source_class": category_name,
                               "label": 0, "split": split, "group": image_id,
                               "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "crop_xywh": "0,0,32,32"}, bgr
                    offset += count


def prepare(args, random):
    print("Preparing CelebA and CIFAR-10 crops from the original archives", flush=True)
    started = perf_counter()
    identities = identity_map(args.identity_map)
    audit = Counter(celeba_duplicate_groups=0, celeba_cross_partition_duplicate_groups=0,
                    celeba_duplicate_files_excluded=0, celeba_cross_partition_identity_files_excluded=0)
    rows = []
    sample_crops = []
    total = 2 * sum(SPLIT_COUNTS.values())
    native = np.empty((total, 128 * 128), dtype=np.uint8)
    matched = np.empty_like(native)
    for examples in (celeba_examples(args.celeba, identities, random, audit), cifar_examples(args.cifar, random)):
        for row, crop in examples:
            index = len(rows)
            rows.append(row)
            native[index] = np.rint(pixels(crop) * 255).astype(np.uint8)
            small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
            matched[index] = np.rint(pixels(small) * 255).astype(np.uint8)
            if row["split"] == "train" and sum(label == row["label"] for label, _ in sample_crops) < 8:
                sample_crops.append((row["label"], crop.copy()))

    counts = Counter((row["split"], row["label"]) for row in rows)
    expected = {(split, label): count for split, count in SPLIT_COUNTS.items() for label in (0, 1)}
    if counts != expected or len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected split population or exact duplicates: {counts}")
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row["source"], row["group"]].add(row["split"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A source group crosses data partitions")
    with (args.output / "split.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = np.array([row["label"] for row in rows])
    indices = {split: np.flatnonzero([row["split"] == split for row in rows]) for split in SPLIT_COUNTS}
    details = dict(audit, identity_map_verified=bool(identities),
                   exact_duplicate_free=True, group_disjoint=True,
                   counts={split: {str(label): counts[split, label] for label in (0, 1)} for split in SPLIT_COUNTS},
                   preparation_seconds=perf_counter() - started)
    print(json.dumps(details), flush=True)
    return rows, labels, indices, (native, matched), sample_crops, details


def encode(raw, train_ids, seed):
    pca = PCA(n_components=8, svd_solver="randomized", random_state=seed)
    training = raw[train_ids].astype(np.float32) / 255
    pca.fit(training)
    reduced = pca.transform(training)
    low, high = float(reduced.min()), float(reduced.max())
    del training
    parameters = {"mean": pca.mean_, "components": pca.components_, "minimum": low, "maximum": high}
    angles = np.empty((len(raw), 8), dtype=np.float32)
    for start in range(0, len(raw), 128):
        stop = min(start + 128, len(raw))
        angles[start:stop] = to_angles(raw[start:stop].astype(np.float32) / 255, *parameters.values())
    return angles, parameters


def probabilities(model, features, batch_size):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).softmax(dim=1)[:, 1]
                          for batch in torch.from_numpy(features).split(batch_size)]).numpy()


def threshold_for(labels, scores):
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    candidates = np.flatnonzero(np.isfinite(thresholds))
    return float(thresholds[candidates[np.argmax((recall - fpr)[candidates])]])


def evaluate(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {"accuracy": float((tn + tp) / len(labels)), "roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)), "threshold": threshold,
            "face_recall": float(tp / (tp + fn)), "nonface_fpr": float(fp / (fp + tn)),
            "confusion_matrix_rows_true_0_1": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def train_variant(args, name, angles, labels, indices):
    print(f"Training {name} with the original eight-qubit circuit", flush=True)
    torch.manual_seed(args.seed)
    model = VQC()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    train, val, test = (indices[split] for split in SPLIT_COUNTS)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(angles[train]), torch.from_numpy(labels[train])),
        batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    history, best_auc, best_weights = [], -1, None
    gradient_norm = None
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        loss_sum, correct = 0.0, 0
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite VQC loss")
            loss.backward()
            gradient = model.qlayer.weights.grad
            if gradient is None or not torch.isfinite(gradient).all():
                raise FloatingPointError("Missing or non-finite circuit gradients")
            if gradient_norm is None:
                gradient_norm = float(gradient.norm())
                if gradient_norm == 0:
                    raise FloatingPointError("Zero initial circuit gradient")
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            correct += int((logits.detach().argmax(dim=1) == target).sum())

        scores = probabilities(model, angles[val], args.batch_size)
        auc = float(roc_auc_score(labels[val], scores))
        row = {"epoch": epoch, "train_loss": loss_sum / len(train), "train_accuracy": correct / len(train),
               "validation_loss": float(log_loss(labels[val], scores)), "validation_roc_auc": auc,
               "seconds": perf_counter() - started}
        history.append(row)
        print(json.dumps(dict(row, variant=name)), flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_weights)
    vqc_val = probabilities(model, angles[val], args.batch_size)
    vqc_test = probabilities(model, angles[test], args.batch_size)
    baseline = LogisticRegression(random_state=args.seed).fit(angles[train], labels[train])
    baseline_val, baseline_test = (baseline.predict_proba(angles[split])[:, 1] for split in (val, test))
    results = {"best_epoch": best_epoch, "initial_circuit_gradient_norm": gradient_norm,
               "median_epoch_seconds": median(row["seconds"] for row in history),
               "vqc": evaluate(labels[test], vqc_test, threshold_for(labels[val], vqc_val)),
               "logistic_regression": evaluate(labels[test], baseline_test, threshold_for(labels[val], baseline_val))}
    return model, history, results, vqc_test, baseline_test


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    rows, labels, indices, variants, samples, audit = prepare(args, rng)
    metrics, histories, predictions = {}, {}, []
    for name, features in zip(("native_resolution", "matched_32px"), variants, strict=True):
        started = perf_counter()
        angles, parameters = encode(features, indices["train"], args.seed)
        encode_seconds = perf_counter() - started
        model, history, results, vqc_scores, baseline_scores = train_variant(args, name, angles, labels, indices)
        metrics[name] = dict(results, pca_and_encoding_seconds=encode_seconds)
        histories[name] = history
        predictions.extend({"variant": name, "source": rows[idx]["source"], "id": rows[idx]["id"],
                            "label": int(labels[idx]), "vqc_score": float(a), "logistic_score": float(b)}
                           for idx, a, b in zip(indices["test"], vqc_scores, baseline_scores, strict=True))
        if name == "native_resolution":
            torch.save(model.state_dict(), args.output / "weights.pt")
            np.savez_compressed(args.output / "preprocess.npz", **parameters)
            metadata = {"architecture": "vqc8x3-z2-linear2-v1", "preprocess": PREPROCESS,
                        "threshold": results["vqc"]["threshold"], "seed": args.seed, "epochs": args.epochs,
                        "best_epoch": results["best_epoch"], "batch_size": args.batch_size,
                        "labels": {"0": "Non-face", "1": "Face"}, "simulator": "default.qubit",
                        "versions": {"pennylane": qml.__version__, "torch": str(torch.__version__)},
                        "evaluation": results["vqc"], "dataset_audit": audit,
                        "limitations": "CelebA-versus-CIFAR crop pilot. Camera-domain performance is unmeasured."}
            (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            crops = [crop for _, crop in samples]
            raw = np.stack([pixels(crop) for crop in crops])
            expected = probabilities(model, to_angles(raw, *parameters.values()), args.batch_size)
            reloaded = QuantumGate(args.output).probabilities(crops, batch_size=args.batch_size)
            np.testing.assert_allclose(reloaded, expected, rtol=1e-6, atol=1e-7)
            metrics[name]["checkpoint_reloaded"] = True
            metrics[name]["checkpoint_max_score_delta"] = float(np.max(np.abs(reloaded - expected)))
            print("Saved and verified native-resolution inference bundle", flush=True)
        (args.output / "history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("celeba", "cifar", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--identity-map", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()
