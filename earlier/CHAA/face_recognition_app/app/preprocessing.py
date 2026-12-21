import cv2
import numpy as np

ROI_SIZE = (128, 128)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)
GAMMA_CORRECTION = 1.2
_GAMMA_LUT = np.array(
    [((i / 255.0) ** (1.0 / GAMMA_CORRECTION)) * 255 for i in range(256)],
    dtype=np.uint8,
)
_CLAHE = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)


def enhance_image(image):
    """Grayscale -> CLAHE -> Gamma correction (no pretrained models)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.LUT(_CLAHE.apply(gray), _GAMMA_LUT)
