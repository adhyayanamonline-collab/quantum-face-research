import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Face_DB2 import (
    load_roi_dataset,
    prepare_enhanced_dataset,
    prepare_roi_dataset,
    FACE_DIR,
    NONFACE_DIR,
    ENHANCED_FACE_DIR,
    ENHANCED_NONFACE_DIR,
    ROI_FACE_DIR,
    ROI_NONFACE_DIR,
    ROI_SIZE,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FACENET_EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLUE = '#1f77b4'
ORANGE = '#ff7f0e'


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_1x1, out_3x3_reduce, out_3x3, out_5x5_reduce, out_5x5, out_pool):
        super(InceptionBlock, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_1x1, kernel_size=1),
            nn.BatchNorm2d(out_1x1),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_3x3_reduce, kernel_size=1),
            nn.BatchNorm2d(out_3x3_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_3x3_reduce, out_3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_3x3),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_5x5_reduce, kernel_size=1),
            nn.BatchNorm2d(out_5x5_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_5x5_reduce, out_5x5, kernel_size=5, padding=2),
            nn.BatchNorm2d(out_5x5),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_pool, kernel_size=1),
            nn.BatchNorm2d(out_pool),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        return torch.cat([branch1, branch2, branch3, branch4], dim=1)


class FaceNetCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(FaceNetCNN, self).__init__()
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
        self.inception2 = InceptionBlock(128, 64, 64, 96, 16, 32, 32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(224, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.inception1(x)
        x = self.pool(x)
        x = self.inception2(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_facenet_with_validation(X_train, y_train, X_test, y_test, epochs=100):
    X_train = X_train.reshape(-1, 1, 128, 128)
    X_test = X_test.reshape(-1, 1, 128, 128)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = FaceNetCNN(num_classes=2).to(DEVICE)
    print(f"FaceNet Model Parameters: {model.count_parameters():,}")
    print(f"Device: {DEVICE}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"Starting training for {epochs} epochs...")
    print("-" * 70)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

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
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_running_loss / len(test_dataset)
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch+1:3d}/{epochs}: "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
            )

    print("-" * 70)

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1], normalize='true')
    print("Normalized Confusion Matrix (Validation Set):", cm)

    history = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_acc': train_accs,
        'val_acc': val_accs,
        'confusion_matrix': cm,
    }
    return model, history


def plot_training_curves(history, save_path=None):
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history['train_loss'], color=BLUE, linewidth=1.5, label='Training Loss')
    axes[0].plot(epochs, history['val_loss'], color=ORANGE, linewidth=1.5, label='Validation Loss')
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('a) Training vs Validation Loss', fontsize=12, fontweight='bold')
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, len(epochs))

    axes[1].plot(epochs, history['train_acc'], color=BLUE, linewidth=1.5, label='Training Accuracy')
    axes[1].plot(epochs, history['val_acc'], color=ORANGE, linewidth=1.5, label='Validation Accuracy')
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_title('b) Training vs Validation Accuracy', fontsize=12, fontweight='bold')
    axes[1].legend(loc='lower right', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, len(epochs))
    axes[1].set_ylim(0.5, 1.0)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    plt.show()


def plot_confusion_matrix(cm, save_path=None):
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        cmap="Blues",
        fmt=".2f",
        xticklabels=["Non-Face", "Face"],
        yticklabels=["Non-Face", "Face"],
    )
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.title("Normalized Confusion Matrix (FaceNet Validation)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    plt.show()


def main_pipeline(skip_data_prep=False, demo_mode=False):
    print("=" * 70)
    print("Classical FaceNet-style CNN Face Detection Training")
    print("For comparison with Quantum VQC")
    print("=" * 70)
    total_start = time.time()

    if demo_mode:
        print("Demo Mode Generating synthetic data for demonstration...")
        n_samples = 2000
        X = np.random.rand(n_samples, 128, 128).astype(np.float32)
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
        for i in range(n_samples // 2, n_samples):
            X[i, 40:88, 40:88] += 0.3
            X[i] = np.clip(X[i], 0, 1)
        print(f"Synthetic data generated: {n_samples} samples")
    else:
        if not skip_data_prep:
            print("Step 1/4 Preparing Enhanced Dataset...")
            start = time.time()
            prepare_enhanced_dataset(FACE_DIR, NONFACE_DIR, ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR)
            print(f"Enhanced dataset preparation: {time.time() - start:.2f}s")

            print("Step 2/4 Preparing ROI Dataset...")
            start = time.time()
            prepare_roi_dataset(ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR, ROI_FACE_DIR, ROI_NONFACE_DIR, ROI_SIZE)
            print(f"ROI dataset preparation: {time.time() - start:.2f}s")
        else:
            print("Step 1-2/4 Skipping data preparation (using existing ROI data)...")

        print("Step 3/4 Loading ROI Dataset...")
        start = time.time()
        X, y = load_roi_dataset(ROI_FACE_DIR, ROI_NONFACE_DIR)
        if len(X) == 0:
            print("No data loaded. Running in demo mode instead...")
            return main_pipeline(demo_mode=True)
        X = X.reshape(-1, 128, 128)
        print(f"Data loaded: {X.shape[0]} samples, shape: {X.shape}")
        print(f"Data loading time: {time.time() - start:.2f}s")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    print("Step 4/4 Training FaceNet Model...")
    print("-" * 70)
    start = time.time()
    model, history = train_facenet_with_validation(
        X_train, y_train, X_test, y_test, epochs=FACENET_EPOCHS
    )
    training_time = time.time() - start
    print(f"Training time: {training_time:.2f}s")

    model_path = os.path.join(OUTPUT_DIR, "facenet_face_model_roi.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")

    print("=" * 70)
    print("Generating Plots...")
    print("=" * 70)
    curves_path = os.path.join(OUTPUT_DIR, "facenet_training_curves.png")
    plot_training_curves(history, save_path=curves_path)
    cm_path = os.path.join(OUTPUT_DIR, "facenet_confusion_matrix.png")
    plot_confusion_matrix(history['confusion_matrix'], save_path=cm_path)

    total_time = time.time() - total_start
    print("=" * 70)
    print("TRAINING COMPLETE - Final Metrics")
    print("=" * 70)
    print(f" Final Training Loss: {history['train_loss'][-1]:.4f}")
    print(f" Final Validation Loss: {history['val_loss'][-1]:.4f}")
    print(f" Final Training Accuracy: {history['train_acc'][-1]*100:.2f}%")
    print(f" Final Validation Accuracy: {history['val_acc'][-1]*100:.2f}%")
    print(f" Total Pipeline Time: {total_time:.2f}s")
    print(f" Model Parameters: {model.count_parameters():,}")
    print("=" * 70)
    return {
        'model': model,
        'history': history,
    }


if __name__ == "__main__":
    results = main_pipeline(skip_data_prep=True, demo_mode=False)
