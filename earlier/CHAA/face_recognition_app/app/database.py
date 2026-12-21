import os
import pickle
from datetime import datetime, timezone
import numpy as np

from app.config import resolve_path


class FaceDatabase:
    """Local vector database (face_db.pkl) with cosine-similarity matching and duplicate guard."""

    def __init__(self, cfg):
        self.db_path = resolve_path(cfg["paths"]["database_path"])
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.records = self._load()

    def _load(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, "rb") as f:
                return pickle.load(f)
        return {}

    def save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump(self.records, f)

    def count(self):
        return len(self.records)

    def match(self, query_embedding, threshold=0.363):
        """Find best matching identity via cosine similarity."""
        if not self.records:
            return "Unknown", 0.0

        if os.environ.get('CHAA_GPU', '0') == '1':
            import torch
            if not hasattr(self, '_cuda_gallery'):
                self._cuda_gallery = {
                    name: torch.as_tensor(entry['embeddings'], dtype=torch.float32, device='cuda')
                    for name, entry in self.records.items()
                }
            query = torch.as_tensor(query_embedding, dtype=torch.float32, device='cuda')
            names = list(self._cuda_gallery)
            scores = torch.stack([(self._cuda_gallery[n] @ query).max() for n in names])
            score, index = scores.max(dim=0)
            score = float(score.item())
            return (names[int(index.item())] if score >= threshold else 'Unknown'), score

        best_name = "Unknown"
        best_score = -1.0
        for name, entry in self.records.items():
            # Compare against all stored sample embeddings for this person (max similarity)
            embs = entry["embeddings"]
            sims = embs @ query_embedding
            score = float(np.max(sims))
            if score > best_score:
                best_score = score
                best_name = name

        if best_score >= threshold:
            return best_name, best_score
        return "Unknown", best_score

    def enroll(self, name, embeddings, phone="", age="", block_threshold=0.70):
        """Enroll a new person after checking for duplicate faces."""
        embs = np.asarray(embeddings, dtype=np.float32)
        mean_emb = embs.mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        existing_name, sim = self.match(mean_emb, threshold=block_threshold)
        if existing_name != "Unknown" and existing_name != name:
            raise ValueError(
                f"Duplicate face detected: already registered as '{existing_name}' (sim={sim:.3f})"
            )

        self.records[name] = {
            "embeddings": embs,
            "mean_embedding": mean_emb,
            "phone": phone,
            "age": age,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if hasattr(self, '_cuda_gallery'):
            del self._cuda_gallery
        self.save()
