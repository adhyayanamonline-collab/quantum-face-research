import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import pennylane as qml

from Face_DB2 import (
    load_roi_dataset,
    ROI_FACE_DIR,
    ROI_NONFACE_DIR,
    N_QUBITS,
)
from facenet_cnn import (
    InceptionBlock,
    plot_training_curves,
    plot_confusion_matrix,
    DEVICE,
    OUTPUT_DIR,
)

HYBRID_EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
N_QUANTUM_LAYERS = 3

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch")
def hybrid_quantum_circuit(inputs, weights):
    """8-qubit variational quantum circuit fed by CNN-extracted features."""
    qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class HybridFaceNetVQC(nn.Module):
    """End-to-end Hybrid Classical CNN (Inception) + Quantum VQC face detector."""

    def __init__(self, num_classes=2, n_qubits=N_QUBITS, n_layers=N_QUANTUM_LAYERS):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.inception1 = InceptionBlock(64, 32, 48, 64, 8, 16, 16)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.inception2 = InceptionBlock(128, 64, 64, 96, 16, 32, 32)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Project 224-D CNN features into bounded [0, pi] rotation angles for N_QUBITS
        self.quantum_proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(224, n_qubits),
            nn.Sigmoid(),
        )

        # Quantum Variational Circuit layer (runs on CPU default.qubit)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(hybrid_quantum_circuit, weight_shapes)

        # Classical classification head on top of quantum expectation values
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(n_qubits, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.inception1(x)
        x = self.pool(x)
        x = self.inception2(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        # Scale sigmoid output [0, 1] -> [0, pi] for AngleEmbedding
        angles = self.quantum_proj(x) * np.pi
        q_out = self.qlayer(angles.cpu()).to(x.device, dtype=torch.float32)
        return self.classifier(q_out)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_hybrid_with_validation(X_train, y_train, X_test, y_test, epochs=HYBRID_EPOCHS):
    """Train and validate HybridFaceNetVQC on ROI images."""
    X_train_t = torch.tensor(X_train.reshape(-1, 1, 128, 128), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test.reshape(-1, 1, 128, 128), dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = HybridFaceNetVQC(num_classes=2).to(DEVICE)
    print(f"Hybrid CNN+VQC Parameters: {model.count_parameters():,}")
    print(f"Classical Backbone Device: {DEVICE} | Quantum Layer: default.qubit ({N_QUBITS} qubits)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"Starting hybrid training for {epochs} epochs (batch size {BATCH_SIZE})...")
    print("-" * 70)

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_dataset)
        train_acc = correct / total

        model.eval()
        val_running_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                if epoch == epochs - 1:
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

        val_loss = val_running_loss / len(test_dataset)
        val_acc = val_correct / val_total
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        scheduler.step()

        print(
            f"Epoch {epoch + 1:2d}/{epochs} ({time.time() - epoch_start:.1f}s): "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
        )

    print("-" * 70)
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1], normalize="true")
    print("Normalized Confusion Matrix (Validation Set):\n", cm)

    history = {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_acc": train_accs,
        "val_acc": val_accs,
        "confusion_matrix": cm,
    }
    return model, history


def main_pipeline():
    print("=" * 70)
    print("Hybrid Classical CNN + Quantum VQC Face Detection Training")
    print("=" * 70)
    total_start = time.time()

    X, y = load_roi_dataset(ROI_FACE_DIR, ROI_NONFACE_DIR)
    if len(X) == 0:
        raise RuntimeError("No ROI data found. Run Face_DB2.py data prep first.")

    X = X.reshape(-1, 128, 128)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")

    model, history = train_hybrid_with_validation(
        X_train, y_train, X_test, y_test, epochs=HYBRID_EPOCHS
    )

    model_path = os.path.join(OUTPUT_DIR, "hybrid_cnn_vqc_roi.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Hybrid model saved to: {model_path}")

    curves_path = os.path.join(OUTPUT_DIR, "hybrid_training_curves.png")
    plot_training_curves(history, save_path=curves_path)
    cm_path = os.path.join(OUTPUT_DIR, "hybrid_confusion_matrix.png")
    plot_confusion_matrix(history["confusion_matrix"], save_path=cm_path)

    print("=" * 70)
    print(f"HYBRID TRAINING COMPLETE in {time.time() - total_start:.2f}s")
    print(f"Final Val Acc: {history['val_acc'][-1] * 100:.2f}% | Final Val Loss: {history['val_loss'][-1]:.4f}")
    print("=" * 70)
    return {"model": model, "history": history}


if __name__ == "__main__":
    results = main_pipeline()
