"""One local, Windows-user-encrypted template per enrolled name."""
import ctypes as ct
import io
import os
import re
from pathlib import Path
from collections import deque
import numpy as np


class Blob(ct.Structure):
    _fields_ = [('size', ct.c_uint32), ('data', ct.c_void_p)]


def protect(data, decrypt=False):
    # Use the current Windows account, never the machine-wide key.
    raw = ct.create_string_buffer(data)
    src, dst = Blob(len(data), ct.addressof(raw)), Blob()
    api = ct.windll.crypt32
    fn = api.CryptUnprotectData if decrypt else api.CryptProtectData
    if not fn(ct.byref(src), None, None, None, None, 1, ct.byref(dst)):
        raise ct.WinError()
    try:
        return ct.string_at(dst.data, dst.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(dst.data))


def valid_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._'-]{0,31}", name) or name.casefold()=='unknown':
        raise ValueError('Use 1-32 letters, digits, spaces, dots, hyphens or underscores. Unknown is reserved.')
    return name


def normalized(vector):
    v = np.asarray(vector, dtype=np.float32)
    if v.shape!=(512,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-6:
        raise ValueError('Invalid face template')
    return v / np.linalg.norm(v)


class Gallery:
    def __init__(self, version, threshold, folder=None, margin=.05):
        self.version = version
        self.threshold = threshold
        self.margin = margin
        self.folder = Path(folder) if folder else Path(os.environ['LOCALAPPDATA'])/'Quantum_Face_10Q'/'gallery'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.entries = {}
        for path in self.folder.glob('*.qface'):
            with np.load(io.BytesIO(protect(path.read_bytes(), True)), allow_pickle=False) as data:
                if str(data['version'])!=version:
                    raise ValueError('Incompatible local template version. Re-enroll in a fresh gallery.')
                label = valid_name(str(data['name']))
                self.entries[label] = normalized(data['vector'])

    def enroll(self, name, vectors):
        name = valid_name(name.strip())
        if len(vectors)!=3:
            raise ValueError('Exactly three good views required')
        views = np.stack([normalized(v) for v in vectors])
        if float((views @ views.T).min())<self.threshold:
            raise ValueError('Views disagree. Retry with one person.')
        vector = normalized(views.mean(0))
        if any(name.casefold()==n.casefold() for n in self.entries):
            raise ValueError('Name already enrolled')
        if any(float(vector @ v)>=self.threshold for v in self.entries.values()):
            raise ValueError('Possible duplicate identity')
        buf = io.BytesIO()
        np.savez(buf, name=name, vector=vector, version=self.version)
        encrypted = protect(buf.getvalue())
        # Random file names avoid exposing the label in directory listings.
        dest = self.folder/(os.urandom(16).hex()+'.qface')
        with dest.open('xb') as f:
            f.write(encrypted)
        self.entries[name]=vector

    def lookup(self, query):
        query = normalized(query)
        if not self.entries:
            return None, 0.
        scores = np.stack(list(self.entries.values())) @ query
        rank = np.argsort(-scores)
        best = float(scores[rank[0]])
        if best < self.threshold or (len(rank)>1 and best-float(scores[rank[1]])<self.margin):
            return None, best
        return list(self.entries)[rank[0]], best


class LiveIdentity:
    """Call only with the current challenge and its matching tracked face."""
    def __init__(self, encoder, gallery, enroll=None):
        self.encoder, self.gallery = encoder, gallery
        self.enroll = enroll
        self.saved = False
        self.clear()

    def clear(self):
        self.owner = None
        self.last_sample = -100.
        self.last_seen = -100.
        self.samples = deque(maxlen=3)
        self.label = 'Identity pending liveness'

    def step(self, frame, row, track, verified, now):
        if self.saved:
            return 'Enrollment saved. Press Q to close.'
        if not verified or track is None or row is None:
            self.clear()
            return self.label
        if track is not self.owner or now-self.last_seen>.55:
            self.clear()
            self.owner = track
        self.last_seen = now
        if not self.enroll and not self.gallery.entries:
            return 'No templates. Run Enroll-10Q.cmd'
        if now-self.last_sample<.22:
            return self.label
        self.last_sample = now
        vec = self.encoder.encode(frame,row)
        if self.enroll:
            self.samples.append(vec)
            self.label = f'Enrolling {self.enroll}  {len(self.samples)}/3'
            if len(self.samples)==3:
                try:
                    self.gallery.enroll(self.enroll,list(self.samples))
                except ValueError as exc:
                    self.samples.clear()
                    self.label = str(exc)
                else:
                    self.saved = True
                    self.label = 'Enrollment saved. Press Q to close.'
        else:
            name,score = self.gallery.lookup(vec)
            self.samples.append(name)
            if name is None:
                self.label = 'Identity: Unknown'
            elif len(self.samples)==3 and all(s==name for s in self.samples):
                self.label = f'{name}   cosine {score:.3f}'
            else:
                self.label = 'Checking identity...'
        return self.label
