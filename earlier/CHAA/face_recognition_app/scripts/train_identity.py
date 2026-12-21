"""
train_identity.py - Train your own 128-D FaceNetIdentityNet from scratch
on identity-labeled folders (known_faces/<Person_Name>/*.jpg) using Triplet Loss.
Zero pretrained models required.
"""
import argparse
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from app.config import load_config, resolve_path
from app.preprocessing import ROI_SIZE
from app.gate import FaceGate
from app.embedder import FaceNetIdentityNet
from facenet_cnn import DEVICE

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_identity_dataset(folder, gate):
    X, y, names = [], [], []
    label_idx = 0
    for person in sorted(os.listdir(folder)):
        pdir = os.path.join(folder, person)
        if not os.path.isdir(pdir):
            continue
        person_samples = []
        for fname in sorted(os.listdir(pdir)):
            if not fname.lower().endswith(IMG_EXT):
                continue
            img = cv2.imread(os.path.join(pdir, fname))
            if img is None:
                continue
            enhanced, boxes = gate.detect_candidates(img)
            if boxes:
                x, y0, w, h = sorted(boxes, key=lambda r: r[2] * r[3], reverse=True)[0]
                roi = enhanced[y0 : y0 + h, x : x + w]
            else:
                roi = enhanced
            resized = cv2.resize(roi, ROI_SIZE, interpolation=cv2.INTER_AREA)
            person_samples.append(resized.astype(np.float32) / 255.0)
        if person_samples:
            X.extend(person_samples)
            y.extend([label_idx] * len(person_samples))
            names.append(person)
            label_idx += 1
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), names


def batch_hard_triplet_loss(embeddings, labels, margin=0.3):
    """Compute batch-hard triplet loss over L2-normalized embeddings."""
    dist_mat = torch.cdist(embeddings, embeddings, p=2)
    same_id = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff_id = ~same_id

    # Hardest positive per anchor
    pos_dist = (dist_mat * same_id.float()).max(dim=1).values
    # Hardest negative per anchor (mask same-ID with large value)
    neg_dist = (dist_mat + same_id.float() * 1e6).min(dim=1).values
    losses = F.relu(pos_dist - neg_dist + margin)
    valid = (diff_id.any(dim=1)) & (same_id.sum(dim=1) > 1)
    return losses[valid].mean() if valid.any() else losses.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="Folder of <Person_Name>/*.jpg")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.001)
    args = ap.parse_args()

    cfg = load_config()
    gate = FaceGate(cfg)
    X, y, names = load_identity_dataset(args.folder, gate)
    if len(set(y)) < 2:
        raise SystemExit("Need at least 2 distinct people in --folder to train identity embeddings.")

    print(f"Loaded {len(X)} images across {len(names)} identities: {names}")
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32).unsqueeze(1),
        torch.tensor(y, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True)

    model = FaceNetIdentityNet(embedding_dim=128).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            emb = model(bx)
            loss = batch_hard_triplet_loss(emb, by, margin=0.3)
            loss.backward()
            opt.step()
            total_loss += loss.item() * bx.size(0)
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"Epoch {epoch + 1:2d}/{args.epochs} | Triplet Loss: {total_loss / len(ds):.4f}")

    out_path = resolve_path(cfg["paths"].get("identity_weights", "models/facenet_identity.pth"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved custom identity embedder to: {out_path}")


if __name__ == "__main__":
    main()
