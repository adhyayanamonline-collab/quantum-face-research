"""Encrypted 128-D biometric identity store and exact cosine search."""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


AAD = b"QFD-IDENTITY-DB-v1"
DIMENSION = 128
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")


def normalize(vector):
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    if value.size != DIMENSION or not np.isfinite(value).all():
        raise ValueError("Identity embedding must contain 128 finite values")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        raise ValueError("Identity embedding cannot be zero")
    return value / norm


class EncryptedIdentityStore:
    def __init__(self, database_path, key_path=None):
        self.database_path = Path(database_path)
        self.key_path = Path(key_path or self.database_path.with_suffix(".key"))
        self.key = self._load_key()
        self.records = self._load()

    def _load_key(self):
        encoded = os.environ.get("QFD_MASTER_KEY")
        if encoded:
            key = base64.urlsafe_b64decode(encoded.encode("ascii"))
        elif self.key_path.exists():
            key = self.key_path.read_bytes()
        else:
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            key = AESGCM.generate_key(bit_length=256)
            fd = os.open(str(self.key_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(key)
        if len(key) != 32:
            raise ValueError("QFD master key must decode to exactly 32 bytes")
        return key

    def _load(self):
        if not self.database_path.exists():
            return {}
        blob = self.database_path.read_bytes()
        if len(blob) < 13:
            raise ValueError("Encrypted identity database is truncated")
        plaintext = AESGCM(self.key).decrypt(blob[:12], blob[12:], AAD)
        payload = json.loads(plaintext.decode("utf-8"))
        if payload.get("version") != 1 or payload.get("dimension") != DIMENSION:
            raise ValueError("Unsupported identity database format")
        records = {}
        for item in payload.get("identities", []):
            name = self.validate_name(item["name"])
            vectors = [normalize(np.frombuffer(base64.b64decode(raw), dtype="<f4")) for raw in item["vectors"]]
            records[name] = vectors
        return records

    @staticmethod
    def validate_name(name):
        value = str(name).strip()
        if not NAME_PATTERN.fullmatch(value):
            raise ValueError("Name must be 1-64 safe characters")
        return value

    def save(self):
        identities = []
        for name in sorted(self.records):
            encoded = [base64.b64encode(normalize(v).astype("<f4").tobytes()).decode("ascii") for v in self.records[name]]
            identities.append({"name": name, "vectors": encoded})
        plaintext = json.dumps({"version": 1, "dimension": DIMENSION, "identities": identities}, separators=(",", ":")).encode("utf-8")
        nonce = os.urandom(12)
        ciphertext = nonce + AESGCM(self.key).encrypt(nonce, plaintext, AAD)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".identity-", dir=str(self.database_path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(ciphertext)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.database_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def enroll(self, name, vectors, replace=False):
        name = self.validate_name(name)
        values = [normalize(v) for v in vectors]
        if not values:
            raise ValueError("At least one embedding is required")
        if name in self.records and not replace:
            raise ValueError("Identity already exists; use replace=True intentionally")
        self.records[name] = values
        self.save()

    def search(self, query, threshold=0.45):
        query = normalize(query)
        best_name, best_score = None, -1.0
        for name, vectors in self.records.items():
            score = max(float(query @ normalize(vector)) for vector in vectors)
            if score > best_score:
                best_name, best_score = name, score
        if best_name is None or best_score < float(threshold):
            return "UNKNOWN", max(0.0, best_score)
        return best_name, best_score

