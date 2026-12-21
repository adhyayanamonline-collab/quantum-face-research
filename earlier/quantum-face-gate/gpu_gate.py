"""Load the CUDA-capable, data-reuploading quantum classifier."""
import json
from pathlib import Path
import numpy as np
import torch

from quantum_gate import pixels
from torch_quantum import StateVectorVQC, LocalStateVectorVQC


class GPUQuantumGate:
    def __init__(self, bundle, device='auto'):
        bundle=Path(bundle)
        self.metadata=json.loads((bundle/'metadata.json').read_text())
        if self.metadata.get('architecture') not in ('torch-vqc8-reupload-z1-v2','torch-vqc8-local-zmean-v3') or self.metadata.get('preprocess')!='crop-gray-clahe2-grid8-gamma1.2-resize128-pca32-arctan-v2':
            raise ValueError('Incompatible GPU quantum model bundle')
        device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if device=='cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        self.device=torch.device(device)
        with np.load(bundle/'preprocess.npz',allow_pickle=False) as data:
            self.mean,self.components,self.scales=(data[key].copy() for key in ('mean','components','scales'))
        if self.mean.shape!=(16384,) or self.components.shape!=(32,16384) or self.scales.shape!=(32,):
            raise ValueError('Invalid 32-feature quantum preprocessing')
        if not all(np.isfinite(value).all() for value in (self.mean,self.components,self.scales)) or (self.scales<=0).any():
            raise ValueError('Invalid PCA values')
        constructor=LocalStateVectorVQC if self.metadata['architecture']=='torch-vqc8-local-zmean-v3' else StateVectorVQC
        self.model=constructor(self.metadata['layers'],32).to(self.device)
        self.model.load_state_dict(torch.load(bundle/'weights.pt',map_location=self.device,weights_only=True))
        self.model.eval()

    def probability(self,crop):
        return float(self.probabilities([crop])[0])

    def probabilities(self,crops,batch_size=512):
        if not crops: return np.empty(0,np.float32)
        if batch_size<1: raise ValueError('Batch size must be positive')
        reduced=(np.stack([pixels(crop) for crop in crops])-self.mean)@self.components.T
        angles=(2*np.arctan(reduced/self.scales)).astype(np.float32)
        with torch.inference_mode():
            scores=[self.model(batch.to(self.device)).exp()[:,1] for batch in torch.from_numpy(angles).split(batch_size)]
        return torch.cat(scores).cpu().numpy()
