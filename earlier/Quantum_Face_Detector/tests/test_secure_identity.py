import os

import numpy as np
import pytest

from quantum_live_detector.secure_identity import EncryptedIdentityStore


def test_encrypted_roundtrip_and_search(tmp_path):
    vector = np.zeros(128, np.float32)
    vector[7] = 1
    store = EncryptedIdentityStore(tmp_path / "identities.enc")
    store.enroll("Person One", [vector])
    raw = (tmp_path / "identities.enc").read_bytes()
    assert b"Person One" not in raw
    loaded = EncryptedIdentityStore(tmp_path / "identities.enc")
    assert loaded.search(vector, threshold=0.9)[0] == "Person One"


def test_unknown_below_threshold(tmp_path):
    known = np.eye(1, 128, 0, dtype=np.float32)[0]
    query = np.eye(1, 128, 1, dtype=np.float32)[0]
    store = EncryptedIdentityStore(tmp_path / "identities.enc")
    store.enroll("Known", [known])
    assert store.search(query, threshold=0.45)[0] == "UNKNOWN"


def test_wrong_key_cannot_decrypt(tmp_path, monkeypatch):
    vector = np.eye(1, 128, 0, dtype=np.float32)[0]
    store = EncryptedIdentityStore(tmp_path / "identities.enc")
    store.enroll("Known", [vector])
    monkeypatch.setenv("QFD_MASTER_KEY", __import__("base64").urlsafe_b64encode(os.urandom(32)).decode())
    with pytest.raises(Exception):
        EncryptedIdentityStore(tmp_path / "identities.enc")
