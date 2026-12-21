import os
import cv2
import time
import tempfile
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
import torch
import torch.nn as nn
import pennylane as qml
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset





BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # Get current script directory path instead of changing working directory all the time

# Original dataset directories
FACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "faces")        # you can change it as per your need
NONFACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "nonfaces")   # you can change it as per your need

# Enhanced dataset directories
ENHANCED_FACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "enhanced_faces")  # you can change it as per your need
ENHANCED_NONFACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "enhanced_nonfaces") # you can change it as per your need

# ROI dataset (rebuilt every run)
ROI_FACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "ROI_faces") # you can change it as per your need
ROI_NONFACE_DIR = os.path.join(BASE_DIR, "Dataset25k", "ROI_nonfaces") # you can change it as per your need

# Detection parameters only
N_QUBITS = 10
ROI_SIZE = (128, 128)
VQC_EPOCHS = 100
MAX_IMAGES = 25000 # This is for non-face images
MAX_IMAGES_FACES = 30000  # This is for face images ,Because in 30k images,there will be some invalid images.In next step we will filter them out and use only 25k good images for training.
# Enhancement parameters
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)
GAMMA_CORRECTION = 1.2


# 1. Load Haar Cascade
# I have downloaded and save the haarcascade_frontalface_default.xml in the working directory. You can also use the one provided by OpenCV.
haar_paths = [
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"),
    os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml"),
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
]

face_cascade = None
for path in haar_paths:
    if os.path.exists(path):
        face_cascade = cv2.CascadeClassifier(path)
        if not face_cascade.empty():
            print(f"Loaded Haar cascade from: {path}")
            break

if face_cascade is None or face_cascade.empty():
    raise RuntimeError("Failed to load Haar cascade. Please ensure the file exists in one of the expected paths.")


# 2. Image Enhancement Functions

def enhance_image(image):
    """
    Apply enhancement pipeline to normalize image style
    Steps: Grayscale -> CLAHE -> Gamma Correction
    """
    # Convert to grayscale 
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    enhanced = clahe.apply(gray)
    
    # Apply gamma correction for brightness normalization
    enhanced = gamma_correction(enhanced, gamma=GAMMA_CORRECTION)
    
    return enhanced

def gamma_correction(image, gamma=1.0):
    """
    Applying gamma correction to normalize brightness
    """
    # Build lookup table
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    
    # Apply gamma correction
    return cv2.LUT(image, table)

# ========================
# 3. Enhanced Dataset Preparation
# ========================
def prepare_enhanced_dataset(face_dir, nonface_dir, enhanced_face_dir, enhanced_nonface_dir):
    """
    Create enhanced versions of all images with consistent style
    """
    # Prepare enhanced directories whenever this function is called
    for directory in [enhanced_face_dir, enhanced_nonface_dir]:
        os.makedirs(directory, exist_ok=True)
    
    face_count, nonface_count = 0, 0

    # Preprocess face images
    if os.path.exists(face_dir):
        face_files = [f for f in os.listdir(face_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]  # i have used only these image formats,if you have other formats please add them here.
        
        for img_file in tqdm(face_files, desc="Enhancing Face images"):
            if face_count >= MAX_IMAGES_FACES:
                break
                
            img_path = os.path.join(face_dir, img_file)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
                
            # Apply enhancement
            enhanced_img = enhance_image(img)
            
            # Save enhanced image
            save_path = os.path.join(enhanced_face_dir, img_file)
            cv2.imwrite(save_path, enhanced_img)
            face_count += 1

    # Process non-face images
    if os.path.exists(nonface_dir):
        nonface_files = [f for f in os.listdir(nonface_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]  # i have used only these image formats,if you have other formats please add them here.
        
        for img_file in tqdm(nonface_files, desc="Enhancing Non-Face images"):
            if nonface_count >= MAX_IMAGES:
                break
                
            img_path = os.path.join(nonface_dir, img_file)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
                
            # Apply enhancement
            enhanced_img = enhance_image(img)
            
            # Save enhanced image
            save_path = os.path.join(enhanced_nonface_dir, img_file)
            cv2.imwrite(save_path, enhanced_img)
            nonface_count += 1

    print(f"Enhanced dataset created:")
    print(f"  - Enhanced face images: {face_count}")
    print(f"  - Enhanced non-face images: {nonface_count}")


# 4. ROI Dataset Builder (Using Enhanced Images)

def prepare_roi_dataset(enhanced_face_dir, enhanced_nonface_dir, roi_face_dir, roi_nonface_dir, roi_size=(128, 128)):
    """
    Extract ROIs from enhanced images and save them in separate directories as you need.
    - For faces: Use Haar cascade to detect face, then extract and resize ROI(128x128)
    - For non-faces: Use center region as ROI and resize to roi_size (Because, non-faces won't have detectable faces)
    """
    
    # Prepare ROI directories whenever this function is called
    for directory in [roi_face_dir, roi_nonface_dir]:
        os.makedirs(directory, exist_ok=True)
    
    face_count, nonface_count = 0, 0
    face_skipped, nonface_processed = 0, 0

    # Process enhanced face images
    if os.path.exists(enhanced_face_dir):
        face_files = [f for f in os.listdir(enhanced_face_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img_file in tqdm(face_files, desc="Extracting Face ROIs from enhanced images"):
            if face_count >= MAX_IMAGES:
                break
                
            existing = os.path.join(roi_face_dir, img_file)
            if os.path.isfile(existing) and cv2.imread(existing, 0) is not None:
                face_count += 1
                continue
            img_path = os.path.join(enhanced_face_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue
                
            # Use improved parameters for face detection on enhanced image
            faces = face_cascade.detectMultiScale(
                img,  # Already grayscale and enhanced image
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            if len(faces) > 0:
                # Take the largest detected face (i.e., most prominent as per area and nearest to camera)
                x, y, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
                roi = img[y:y+h, x:x+w]
                roi_resized = cv2.resize(roi, roi_size, interpolation=cv2.INTER_AREA)
                
                # Save ROI with same filename (to keep track and ease mapping)
                save_path = os.path.join(roi_face_dir, img_file)
                cv2.imwrite(save_path, roi_resized)
                face_count += 1
            else:
                face_skipped += 1

    # Process enhanced non-face images
    if os.path.exists(enhanced_nonface_dir):
        nonface_files = [f for f in os.listdir(enhanced_nonface_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img_file in tqdm(nonface_files, desc="Processing Enhanced Non-Face images"):
            if nonface_count >= MAX_IMAGES:
                break
                
            img_path = os.path.join(enhanced_nonface_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                continue
                
            # Use center region as ROI for non-face images
            h, w = img.shape
            center_size = min(h, w) // 2  # Use half of smaller dimension
            y_center = h // 2
            x_center = w // 2
            y_start = max(0, y_center - center_size // 2)
            x_start = max(0, x_center - center_size // 2)
            y_end = min(h, y_start + center_size)
            x_end = min(w, x_start + center_size)
            
            roi = img[y_start:y_end, x_start:x_end]
            roi_resized = cv2.resize(roi, roi_size, interpolation=cv2.INTER_AREA)
            
            # Save with same filename
            save_path = os.path.join(roi_nonface_dir, img_file)
            cv2.imwrite(save_path, roi_resized)
            nonface_count += 1

    print(f"ROI dataset created from enhanced images:")
    print(f"  - Face ROIs extracted: {face_count}")
    print(f"  - Face images skipped (no face detected): {face_skipped}")
    print(f"  - Non-face center ROIs processed: {nonface_count}")


# 5. ROI Dataset Loader

def load_roi_dataset(roi_face_dir, roi_nonface_dir):
    """
    Load the pre-processed ROI images for training
    """
    X, y = [], []

    # Load face ROIs
    if os.path.exists(roi_face_dir):
        face_files = [f for f in os.listdir(roi_face_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        for img_file in tqdm(face_files, desc=f"Loading Face ROIs"):
            img_path = os.path.join(roi_face_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            # Keep uint8 until each PCA batch
            X.append(img.flatten())
            y.append(1)  # Face label

    # Load non-face ROIs
    if os.path.exists(roi_nonface_dir):
        nonface_files = [f for f in os.listdir(roi_nonface_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        for img_file in tqdm(nonface_files, desc=f"Loading Non-Face ROIs"):
            img_path = os.path.join(roi_nonface_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            # Keep uint8 until each PCA batch
            X.append(img.flatten())
            y.append(0)  # Non-face label

    face_count = sum(1 for label in y if label == 1)
    nonface_count = sum(1 for label in y if label == 0)
    
    print(f"Final ROI dataset loaded:")
    print(f"  - Face ROIs: {face_count}")
    print(f"  - Non-face ROIs: {nonface_count}")
    print(f"  - Total samples: {len(X)}")
    print(f"  - Feature dimension: {len(X[0]) if X else 0}")

    return np.array(X), np.array(y)


# 6. Quantum Detection Model (VQC) - 10 QUBITS

dev = qml.device("default.qubit", wires=N_QUBITS) # Define the quantum device with 10 simulated qubits.

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(2)]

class VQC(nn.Module):
    def __init__(self):
        super().__init__()
        weight_shapes = {"weights": (3, N_QUBITS, 3)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        self.fc = nn.Linear(2, 2)  # Optional final linear layer for classification This will be used if you want to add a final linear layer after quantum layer for better classification.
    
    # def forward(self, x):
    #     return self.qlayer(x)
    def forward(self, x):
        return self.fc(self.qlayer(x))   # Optional final linear layer for classification 

def train_vqc_with_validation(X_train, y_train, X_test, y_test, epochs=100):
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    
    model = VQC()
    from gpu10 import OpenCLLayer
    model.qlayer = OpenCLLayer(model.qlayer.weights)
    print("Starting GPU circuit training", flush=True)
    batches = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(epochs):
        model.train()
        total_loss = correct = 0
        for xb, yb in batches:
            opt.zero_grad()
            outputs = model(xb)
            loss = loss_fn(outputs, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
            correct += (outputs.argmax(1) == yb).sum().item()
        train_acc = correct / len(y_train)
        model.eval()
        with torch.no_grad():
            val_outputs = torch.cat([model(x) for x in X_test.split(32)])
            val_loss = loss_fn(val_outputs, y_test)
            val_acc = (val_outputs.argmax(1) == y_test).float().mean().item()

        train_losses.append(total_loss / len(y_train))
        val_losses.append(val_loss.item())
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        torch.save({'epoch':epoch+1, 'model':model.state_dict(), 'optimizer':opt.state_dict(),
                    'validation_loss':val_loss.item()}, OUTPUT / 'progress.tmp')
        os.replace(OUTPUT / 'progress.tmp', OUTPUT / 'progress.pt')
        print(f"Epoch {epoch+1}/{epochs}: "
                  f"Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_loss.item():.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        val_pred_final = val_outputs.argmax(1).cpu().numpy()
        y_test_np = y_test.cpu().numpy()
        cm = confusion_matrix(y_test_np, val_pred_final, labels=[0,1], normalize='true')
        print("\nNormalized Confusion Matrix (Validation Set):\n", cm)

    np.savez(OUTPUT / 'training_curves.npz', train_loss=train_losses, val_loss=val_losses,
             train_accuracy=train_accs, val_accuracy=val_accs, confusion_matrix=cm)
    # Save model
    torch.save(model.state_dict(), OUTPUT / "vqc_face_model_roi_10q.pth")  # Again you can change the model name as per your need.
    return model


# 7. Enhanced Main Training Pipeline - DETECTION ONLY

def main_pipeline(reuse=False):
    print("Starting ENHANCED ROI-based Quantum Face Detection System\n" + "="*60)
    print("USING 10 QUBITS FOR FACE DETECTION")
    print("="*60)

    # Step 1: Prepare Enhanced datasets (Faces, Non-faces)
    print("PART 1: Preparing Enhanced Datasets\n" + "-"*40)
    start_enhance_prep = time.time()
    
    # Enhance face and non-face datasets
    if not reuse:
        prepare_enhanced_dataset(FACE_DIR, NONFACE_DIR, ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR)
    else:
        print("Reusing saved enhancement and completed crops")
    
    enhance_prep_time = time.time() - start_enhance_prep
    print(f"Enhanced datasets preparation time: {enhance_prep_time:.4f} seconds")

    # Step 2: Prepare ROI datasets from enhanced images (Faces, Non-faces)
    print("PART 2: Preparing ROI Datasets from Enhanced Images\n" + "-"*40)
    start_roi_prep = time.time()
    
    # Prepare face and non-face ROIs for detection training
    prepare_roi_dataset(ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR, ROI_FACE_DIR, ROI_NONFACE_DIR, ROI_SIZE)
    
    roi_prep_time = time.time() - start_roi_prep
    print(f"ROI datasets preparation time: {roi_prep_time:.4f} seconds")

    # Step 3: Load ROI dataset for detection training
    print(f"\nPART 3: Loading ROI Dataset for Detection Training\n" + "-"*40)
    start_load = time.time()
    X, y = load_roi_dataset(ROI_FACE_DIR, ROI_NONFACE_DIR)
    if len(X) == 0:
        print("No ROI data loaded. Exiting...")
        return None
    load_time = time.time() - start_load
    print(f"ROI dataset load time: {load_time:.4f} seconds")

    train, val = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    pca = IncrementalPCA(n_components=N_QUBITS)
    batches = np.array_split(train, max(1, len(train)//128))
    for ids in tqdm(batches, desc="Fitting training PCA"):
        pca.partial_fit(X[ids].astype(np.float32)/255)
    def project(ids):
        return np.vstack([pca.transform(X[b].astype(np.float32)/255)
                          for b in np.array_split(ids, max(1,len(ids)//128))])
    z = project(train)
    lo, hi = float(z.min()), float(z.max())
    if hi <= lo:
        raise ValueError("Constant training features")
    transform = (pca,lo,hi)
    train_angles = (z-lo)*(2*np.pi/(hi-lo))
    val_angles = np.clip((project(val)-lo)/(hi-lo),0,1)*(2*np.pi)
    del X
    joblib.dump(transform, OUTPUT / 'pca_detection_roi_10q.pkl')
    np.savez(OUTPUT / 'angles.npz',train=train_angles,val=val_angles,y_train=y[train],y_val=y[val])
    model = train_vqc_with_validation(train_angles, y[train], val_angles, y[val], epochs=VQC_EPOCHS)
    return {'vqc_model': model, 'transform': transform}


OUTPUT = Path(BASE_DIR) / 'models_10q'


def fit_angles(X):
    pca = PCA(n_components=N_QUBITS, random_state=42)
    z = pca.fit_transform(X)
    lo, hi = float(z.min()), float(z.max())
    if hi <= lo:
        raise ValueError('No variation in PCA features')
    return (z - lo) * (2 * np.pi / (hi - lo)), (pca, lo, hi)


def apply_angles(X, transform):
    pca, lo, hi = transform
    return np.clip((pca.transform(X) - lo) / (hi - lo), 0, 1) * (2 * np.pi)


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['quantum3']:
        from quantum3_gate import main
        main(sys.argv[2:])
        raise SystemExit(0)
    for folder in (FACE_DIR, NONFACE_DIR):
        if not Path(folder).is_dir():
            raise SystemExit(f'Missing dataset folder: {folder}')
    OUTPUT.mkdir(exist_ok=True)
    if sys.argv[1:2] == ['--reuse-enhanced']:
        tmp = Path(sys.argv[2]).resolve()
        if tmp.parent != Path(BASE_DIR) or not tmp.name.startswith('tmp'):
            raise ValueError("Expected a project-local preprocessing folder")
        ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR, ROI_FACE_DIR, ROI_NONFACE_DIR = [
            tmp / name for name in ('enhanced_faces','enhanced_nonfaces','ROI_faces','ROI_nonfaces')]
        if len(list(ENHANCED_FACE_DIR.glob('*.jpg'))) != 30000 or len(list(ENHANCED_NONFACE_DIR.glob('*.png'))) != 25000:
            raise ValueError("Incomplete enhancement cache")
        from gpu10 import OpenCLLayer
        cv2.setNumThreads(2)
        probe = VQC()
        probe.qlayer = OpenCLLayer(probe.qlayer.weights)
        optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
        before = probe.qlayer.weights.detach().clone()
        pred = probe(torch.rand(32, 10)*6.28)
        nn.CrossEntropyLoss()(pred, torch.arange(32)%2).backward()
        optimizer.step()
        assert torch.isfinite(probe.qlayer.weights).all() and not torch.equal(before,probe.qlayer.weights)
        print("GPU optimizer smoke check passed on synthetic data",flush=True)
        del probe, optimizer, pred
        main_pipeline(reuse=True)
        raise SystemExit(0)
    # Rebuild derived images in a fresh directory without deleting existing datasets.
    with tempfile.TemporaryDirectory(dir=BASE_DIR) as tmp:
        ENHANCED_FACE_DIR, ENHANCED_NONFACE_DIR, ROI_FACE_DIR, ROI_NONFACE_DIR = [
            os.path.join(tmp, name) for name in ('enhanced_faces','enhanced_nonfaces','ROI_faces','ROI_nonfaces')]
        main_pipeline()
