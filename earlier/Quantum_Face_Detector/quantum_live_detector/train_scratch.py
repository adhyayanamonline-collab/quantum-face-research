"""
Train Quantum Face Detection Models from Scratch using Raw Dataset Archives.
Reads:
- Faces: CelebA from 'archive (2).zip' (202,000 face images)
- Non-Faces: CIFAR-10 from 'cifar-10-python.tar.gz' (60,000 natural non-face images)

Reads directly from archive streams without extracting hundreds of thousands of files to disk.
"""

import os
import sys
import time
import zipfile
import tarfile
import pickle
import io
import argparse
import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PIL import Image
    PIL_AVAILABLE = True
except Exception:
    Image = None
    PIL_AVAILABLE = False

import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from .preprocessing import ImageEnhancer, QuantumEncoder
from .quantum_circuits import create_vqc_model, create_qcnn_model

DEFAULT_CELEBA_ZIP = "archive (2).zip"
DEFAULT_CIFAR_TAR = "cifar-10-python.tar.gz"


class ArchiveDataLoader:
    """Streams and pre-processes images directly from ZIP and TAR.GZ archives."""
    def __init__(self, enhancer: ImageEnhancer, target_size=(16, 16)):
        self.enhancer = enhancer
        self.target_size = target_size

    def load_celeba_faces(self, zip_path: str, max_samples: int = 5000) -> np.ndarray:
        """Reads face images from CelebA zip."""
        # Check potential paths
        if not os.path.exists(zip_path):
            candidates = [
                os.path.join(os.getcwd(), zip_path),
                os.path.join(os.path.dirname(__file__), "..", zip_path),
                os.path.join(os.path.expanduser("~/Downloads"), "archive (2).zip"),
                os.path.join(os.path.expanduser("~"), "Downloads", "archive (2).zip")
            ]
            for c in candidates:
                if os.path.exists(c):
                    zip_path = c
                    break

        print(f"\n[Loader] Reading {max_samples} Face samples from {zip_path}...")
        faces = []
        with zipfile.ZipFile(zip_path, 'r') as z:
            names = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.png'))]
            selected = names[:max_samples]
            for name in tqdm(selected, desc="Extracting Faces"):
                data = z.read(name)
                if cv2 is not None:
                    nparr = np.frombuffer(data, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                elif PIL_AVAILABLE:
                    try:
                        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
                        img = np.array(pil_img)
                    except Exception:
                        img = None
                else:
                    img = None

                if img is None:
                    continue
                # Center crop to focus on face features (CelebA is aligned)
                h, w = img.shape[:2]
                cy, cx = h // 2, w // 2
                crop_size = int(min(h, w) * 0.75)
                crop = img[cy - crop_size//2 : cy + crop_size//2, cx - crop_size//2 : cx + crop_size//2]
                
                # Enhance
                enhanced = self.enhancer.enhance(crop)
                if cv2 is not None:
                    resized = cv2.resize(enhanced, self.target_size)
                elif PIL_AVAILABLE:
                    pil_res = Image.fromarray(enhanced).resize(self.target_size, Image.Resampling.BILINEAR)
                    resized = np.array(pil_res)
                else:
                    resized = enhanced[:self.target_size[0], :self.target_size[1]]
                faces.append(resized.flatten().astype(np.float32) / 255.0)

        return np.array(faces)

    def load_cifar_nonfaces(self, tar_path: str, max_samples: int = 5000) -> np.ndarray:
        """Reads non-face images from CIFAR-10 tar.gz."""
        # Check potential paths
        if not os.path.exists(tar_path):
            candidates = [
                os.path.join(os.getcwd(), tar_path),
                os.path.join(os.path.dirname(__file__), "..", tar_path),
                os.path.join(os.path.expanduser("~/Downloads"), "cifar-10-python.tar.gz"),
                os.path.join(os.path.expanduser("~"), "Downloads", "cifar-10-python.tar.gz")
            ]
            for c in candidates:
                if os.path.exists(c):
                    tar_path = c
                    break

        print(f"\n[Loader] Reading {max_samples} Non-Face samples from {tar_path}...")
        nonfaces = []
        with tarfile.open(tar_path, 'r:gz') as t:
            batches = [m for m in t.getmembers() if 'data_batch' in m.name]
            for member in batches:
                f = t.extractfile(member)
                if f is None:
                    continue
                batch = pickle.load(f, encoding='bytes')
                raw_data = batch[b'data']  # (10000, 3072) - RGB planar (3x32x32)
                for i in range(len(raw_data)):
                    if len(nonfaces) >= max_samples:
                        break
                    # Reshape planar 3x32x32 to 32x32x3 RGB
                    img_flat = raw_data[i]
                    r = img_flat[0:1024].reshape(32, 32)
                    g = img_flat[1024:2048].reshape(32, 32)
                    b = img_flat[2048:3072].reshape(32, 32)
                    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

                    enhanced = self.enhancer.enhance(rgb)
                    if cv2 is not None:
                        resized = cv2.resize(enhanced, self.target_size)
                    elif PIL_AVAILABLE:
                        pil_res = Image.fromarray(enhanced).resize(self.target_size, Image.Resampling.BILINEAR)
                        resized = np.array(pil_res)
                    else:
                        resized = enhanced[:self.target_size[0], :self.target_size[1]]
                    nonfaces.append(resized.flatten().astype(np.float32) / 255.0)

                if len(nonfaces) >= max_samples:
                    break

        return np.array(nonfaces)


def train_from_scratch(
    celeba_zip: str = DEFAULT_CELEBA_ZIP,
    cifar_tar: str = DEFAULT_CIFAR_TAR,
    model_type: str = "qcnn",
    samples_per_class: int = 3000,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 0.01,
    output_dir: str = "models"
):
    os.makedirs(output_dir, exist_ok=True)
    n_qubits = 10 if model_type == "qcnn" else 8

    print("=" * 60)
    print(f"  TRAINING QUANTUM {model_type.upper()} ({n_qubits} QUBITS) FROM SCRATCH")
    print("=" * 60)

    enhancer = ImageEnhancer()
    loader = ArchiveDataLoader(enhancer, target_size=(16, 16))

    # 1. Load Datasets
    t0 = time.time()
    faces = loader.load_celeba_faces(celeba_zip, max_samples=samples_per_class)
    nonfaces = loader.load_cifar_nonfaces(cifar_tar, max_samples=samples_per_class)

    X = np.concatenate([faces, nonfaces], axis=0)
    y = np.array([1] * len(faces) + [0] * len(nonfaces))
    print(f"\n[Dataset] Total: {len(X)} samples loaded in {time.time() - t0:.1f}s (Faces: {len(faces)}, Non-faces: {len(nonfaces)})")

    # 2. Train-Test Split (BEFORE PCA to prevent data leakage)
    rng = np.random.RandomState(42)
    face_idx = np.where(y == 1)[0]
    nonface_idx = np.where(y == 0)[0]
    rng.shuffle(face_idx)
    rng.shuffle(nonface_idx)
    
    n_test_face = int(0.2 * len(face_idx))
    n_test_nonface = int(0.2 * len(nonface_idx))

    test_idx = np.concatenate([face_idx[:n_test_face], nonface_idx[:n_test_nonface]])
    train_idx = np.concatenate([face_idx[n_test_face:], nonface_idx[n_test_nonface:]])
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 3. Fit PCA and StandardScaler (Exact same method as pre-trained models)
    print(f"\n[Encoder] Fitting PCA ({n_qubits} dimensions) and StandardScaler on training set...")
    encoder = QuantumEncoder(n_components=n_qubits)
    encoder.fit(X_train_raw)

    pca_save_path = os.path.join(output_dir, f"pca_{model_type}_scratch.pkl")
    scaler_save_path = os.path.join(output_dir, f"scaler_{model_type}_scratch.pkl")
    encoder.save(pca_save_path, scaler_save_path)
    print(f"[Encoder] Saved PCA: {pca_save_path}")
    print(f"[Encoder] Saved Scaler: {scaler_save_path}")

    # 4. Transform to quantum rotation angles [0, pi]
    X_train_angles = encoder.transform(X_train_raw)
    X_test_angles = encoder.transform(X_test_raw)

    # Check CUDA Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Hardware] Compute Device: {device}")
    if torch.cuda.is_available():
        print(f"[Hardware] GPU Detected: {torch.cuda.get_device_name(0)}")

    # 5. Build PyTorch DataLoaders
    train_ds = TensorDataset(torch.tensor(X_train_angles, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test_angles, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 6. Instantiate Model
    print(f"\n[Model] Instantiating Quantum Circuit ({model_type.upper()})...")
    if model_type == "qcnn":
        model = create_qcnn_model()
    else:
        model = create_vqc_model(n_qubits=n_qubits)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    # 7. Training Loop
    print(f"\n[Training] Starting {epochs} epochs on {device} (Batch size: {batch_size})...")
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == batch_y).sum().item()
            total += len(batch_y)

        train_loss = total_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss_total, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                v_out = model(batch_x)
                v_loss = criterion(v_out, batch_y)
                val_loss_total += v_loss.item() * len(batch_y)
                v_preds = torch.argmax(v_out, dim=1)
                val_correct += (v_preds == batch_y).sum().item()
                val_total += len(batch_y)

        val_loss = val_loss_total / val_total
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    # 8. Save Weights
    model_save_path = os.path.join(output_dir, f"{model_type}_classifier_scratch.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"\n[Saved] Trained weights saved to: {model_save_path}")

    # 9. Plot Curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Val Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.grid(True)

    plot_path = os.path.join(output_dir, f"{model_type}_scratch_training.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"[Saved] Training plot saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Quantum Face Classifier from Scratch")
    parser.add_argument("--celeba", default=DEFAULT_CELEBA_ZIP, help="Path to CelebA archive (2).zip")
    parser.add_argument("--cifar", default=DEFAULT_CIFAR_TAR, help="Path to CIFAR-10 cifar-10-python.tar.gz")
    parser.add_argument("--model", choices=["qcnn", "vqc"], default="vqc", help="Circuit: 10-qubit qcnn or 8-qubit vqc")
    parser.add_argument("--samples", type=int, default=None, help="Samples per class (e.g. 12500 faces, 12500 non-faces)")
    parser.add_argument("--total_samples", type=int, default=None, help="Total samples across both classes (e.g. 25000)")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--output_dir", default=None, help="Path to save models and plots")
    args = parser.parse_args()

    # Determine samples per class
    if args.total_samples is not None:
        samples_per_class = args.total_samples // 2
    elif args.samples is not None:
        samples_per_class = args.samples
    else:
        samples_per_class = 12500  # Default to 25,000 total samples (12,500 per class)

    # Resolve output directory
    if args.output_dir:
        out_dir = args.output_dir
    elif os.path.exists("quantum_live_detector"):
        out_dir = os.path.join("quantum_live_detector", "models")
    else:
        out_dir = "models"

    train_from_scratch(
        celeba_zip=args.celeba,
        cifar_tar=args.cifar,
        model_type=args.model,
        samples_per_class=samples_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        output_dir=out_dir
    )


if __name__ == "__main__":
    main()
