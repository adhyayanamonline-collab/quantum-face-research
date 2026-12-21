"""Three-circuit face recognition. All paths return L2-normalized feature vectors."""
from quantum_identity import QuantumIdentity, WEIGHTS, ROOT, YUNET, np, torch, cv2
import hashlib

SFACE = ROOT / 'vendor/models/face_recognition_sface_2021dec.onnx'
PROJECTION = ROOT / 'vendor/models/identity_projection.npz'
AXES = (0, 1, 2, 3, 4, 5, 6, 8)

def unit(arr):
    arr = np.asarray(arr, np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.min(norm) < 1e-7:
        raise ValueError("Zero or invalid identity vector")
    return arr/norm


class IdentityEncoder:
    def __init__(self):
        self.quantum = QuantumIdentity()
        self.aligner = cv2.FaceRecognizerSF.create(str(SFACE), '')
        with np.load(PROJECTION,allow_pickle=False) as data:
            self.mean, self.projection = data['mean'], data['projection']
        digest = hashlib.sha256()
        for path in (WEIGHTS, SFACE, YUNET, PROJECTION):
            digest.update(path.read_bytes())
        self.version = 'ensemble-sface-16x32-v1-' + digest.hexdigest()[:16]

    @classmethod
    def prepare_projection(cls):
        self = cls.__new__(cls)
        self.quantum = QuantumIdentity()
        self.quantum.check()
        # Calibrate the block projection with deterministic random inputs only.
        # Keep the leading 32 centered axes of the original fusion responses.
        rng = np.random.default_rng(941)
        simulation = rng.normal(0, 1/np.sqrt(128), (1024,8)).astype(np.float32)
        response = self.blocks(simulation)
        self.mean = response.mean(0)
        _,_,v = np.linalg.svd(response-self.mean, full_matrices=False)
        self.projection = v[:32].copy()
        # Fix SVD sign ambiguity and reject incompatible gallery versions.
        self.projection *= np.sign(self.projection[np.arange(32),
            abs(self.projection).argmax(axis=1)])[:,None]
        if PROJECTION.exists():
            raise FileExistsError('Existing projection must be preserved for enrolled users')
        np.savez(PROJECTION,mean=self.mean,projection=self.projection)

    @torch.no_grad()
    def blocks(self, descriptor):
        # Each row represents one 8-value block. RZ on |0> only contributes
        # global phase in the vendor model, so reserve inputs 7 and 9.
        angles = torch.full((len(descriptor),10), np.pi/2, dtype=torch.float32)
        angles[:,list(AXES)] += torch.from_numpy(np.clip(descriptor*3.0, -1.45,1.45))
        outputs = self.quantum.circuits(angles)
        return torch.nn.functional.normalize(self.quantum.net.fusion(*outputs),dim=1).numpy()

    def features(self, frame, row):
        aligned = self.aligner.alignCrop(frame,np.asarray(row,np.float32))
        if aligned is None or not aligned.size:
            raise ValueError("Alignment failed")
        return aligned, unit(self.aligner.feature(aligned).reshape(128))

    def fuse(self, descriptors):
        x = unit(descriptors).reshape(-1,128)
        blocks = self.blocks(x.reshape(-1,8))
        fused = ((blocks-self.mean) @ self.projection.T).reshape(-1,512)
        return unit(fused)

    def encode(self, frame, row):
        _,descriptor = self.features(frame,row)
        return self.fuse(descriptor)[0]

