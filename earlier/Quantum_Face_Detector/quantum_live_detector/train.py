"""
Quantum Face Detection Model Training Pipeline.
Repairs and optimizes the user's training script with:
1. Safe memory footprint (downsamples ROIs before PCA to prevent OOM)
2. Strict train/test split before fitting scalers (prevents data leakage)
3. PyTorch DataLoader with mini-batching
4. lightning.qubit C++ accelerated simulation
5. Automatic model checkpointing and validation plotting
"""

import os
import time
import argparse
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from .preprocessing import ImageEnhancer, QuantumEncoder
from .face_detector import HaarFaceDetector
from .quantum_circuits import create_vqc_model, create_qcnn_model


class QuantumTrainer:
    def __init__(self, output_dir: str = "models", n_qubits: int = 8, roi_size: tuple = (16, 16)):
        self.output_dir = output_dir
        self.n_qubits = n_qubits
        self.roi_size = roi_size  # (16, 16) = 768 dimensions for safe PCA
        self.enhancer = ImageEnhancer()
        self.detector = HaarFaceDetector()
        os.makedirs(output_dir, exist_ok=True)

    def prepare_dataset(self, face_dir: str, nonface_dir: str, max_samples: int = 2000):
        """
        Loads and enhances face and non-face crops.
        """
        print(f"[Trainer] Extracting and enhancing ROIs (Max {max_samples} per class)...")
        X, y = [], []

        # 1. Process Faces
        if os.path.exists(face_dir):
            files = [f for f in os.listdir(face_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_samples]
            for fname in tqdm(files, desc="Processing Face Images"):
                img_path = os.path.join(face_dir, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                enhanced = self.enhancer.enhance(img)
                faces = self.detector.detect(enhanced)
                if faces:
                    # Select largest face
                    bbox = max(faces, key=lambda f: f[2] * f[3])
                    crop = self.detector.extract_roi(enhanced, bbox, target_size=self.roi_size)
                else:
                    crop = cv2.resize(enhanced, self.roi_size)

                X.append(crop.flatten().astype(np.float32) / 255.0)
                y.append(1)

        # 2. Process Non-Faces
        if os.path.exists(nonface_dir):
            files = [f for f in os.listdir(nonface_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_samples]
            for fname in tqdm(files, desc="Processing Non-Face Images"):
                img_path = os.path.join(nonface_dir, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                enhanced = self.enhancer.enhance(img)
                # Take center crop as non-face ROI
                h, w = enhanced.shape[:2]
                ch, cw = min(h, w) // 2, min(h, w) // 2
                cy, cx = h // 2, w // 2
                crop = enhanced[cy - ch//2 : cy + ch//2, cx - cw//2 : cx + cw//2]
                crop = cv2.resize(crop, self.roi_size)

                X.append(crop.flatten().astype(np.float32) / 255.0)
                y.append(0)

        print(f"[Trainer] Total samples collected: {len(X)} (Faces: {sum(y)}, Non-faces: {len(y) - sum(y)})")
        return np.array(X), np.array(y)

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 50, batch_size: int = 32, lr: float = 0.01, model_type: str = "vqc"):
        """
        Trains the Quantum Classifier with mini-batching.
        """
        # Train-test split FIRST to avoid data leakage
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"[Trainer] Fitting PCA ({self.n_qubits} components) & StandardScaler on train set...")
        encoder = QuantumEncoder(n_components=self.n_qubits)
        encoder.fit(X_train_raw)

        # Save encoder
        pca_path = os.path.join(self.output_dir, f"pca_{model_type}_{self.n_qubits}q.pkl")
        scaler_path = os.path.join(self.output_dir, f"scaler_{model_type}_{self.n_qubits}q.pkl")
        encoder.save(pca_path, scaler_path)
        print(f"[Trainer] Saved PCA and Scaler to {self.output_dir}")

        # Transform inputs into quantum rotation angles
        X_train_q = encoder.transform(X_train_raw)
        X_test_q = encoder.transform(X_test_raw)

        # PyTorch DataLoaders
        train_ds = TensorDataset(torch.tensor(X_train_q, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        test_ds = TensorDataset(torch.tensor(X_test_q, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        # Create Model
        print(f"[Trainer] Instantiating Quantum Model: {model_type.upper()}...")
        if model_type == "vqc":
            model = create_vqc_model(n_qubits=self.n_qubits)
        else:
            model = create_qcnn_model()

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        train_losses, val_losses = [], []
        train_accs, val_accs = [], []

        print(f"[Trainer] Starting training for {epochs} epochs...")
        for epoch in range(epochs):
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            for batch_x, batch_y in train_loader:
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
                    val_out = model(batch_x)
                    v_loss = criterion(val_out, batch_y)
                    val_loss_total += v_loss.item() * len(batch_y)
                    v_preds = torch.argmax(val_out, dim=1)
                    val_correct += (v_preds == batch_y).sum().item()
                    val_total += len(batch_y)

            val_loss = val_loss_total / val_total
            val_acc = val_correct / val_total

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)

            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch+1:03d}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save trained weights
        weights_path = os.path.join(self.output_dir, f"{model_type}_face_model.pth")
        torch.save(model.state_dict(), weights_path)
        print(f"[Trainer] Model saved successfully to: {weights_path}")

        # Final Confusion Matrix Plot
        model.eval()
        with torch.no_grad():
            all_preds = []
            for batch_x, _ in test_loader:
                out = model(batch_x)
                all_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            cm = confusion_matrix(y_test, all_preds, normalize="true")

        self._plot_results(train_losses, val_losses, train_accs, val_accs, cm, model_type)
        return model

    def _plot_results(self, train_losses, val_losses, train_accs, val_accs, cm, model_type):
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss")
        plt.plot(val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title(f"{model_type.upper()} Training vs Validation Loss")

        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label="Train Accuracy")
        plt.plot(val_accs, label="Val Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.title(f"{model_type.upper()} Training vs Validation Accuracy")

        plot_path = os.path.join(self.output_dir, f"{model_type}_training_curves.png")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        print(f"[Trainer] Saved training curves plot to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Quantum Face Detection Models")
    parser.add_argument("--face_dir", default="Dataset25k/faces", help="Path to faces directory")
    parser.add_argument("--nonface_dir", default="Dataset25k/nonfaces", help="Path to non-faces directory")
    parser.add_argument("--model", choices=["vqc", "qcnn"], default="vqc", help="Model type to train")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--max_samples", type=int, default=1000, help="Max samples per class")
    args = parser.parse_args()

    trainer = QuantumTrainer(output_dir="models", n_qubits=8 if args.model == "vqc" else 10)
    X, y = trainer.prepare_dataset(args.face_dir, args.nonface_dir, max_samples=args.max_samples)
    if len(X) > 0:
        trainer.train(X, y, epochs=args.epochs, batch_size=args.batch_size, model_type=args.model)
    else:
        print("[Trainer] No data found at specified paths. Please provide valid --face_dir and --nonface_dir.")


if __name__ == "__main__":
    import cv2
    main()
