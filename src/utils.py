from typing import Optional, Tuple
import io
import numpy as np
from PIL import Image

def load_image(file_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return img

def resize_max(image: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = image.size
    scale = min(max_side / max(w, h), 1.0)
    if scale < 1.0:
        image = image.resize((int(w*scale), int(h*scale)))
    return image

def overlay_masks(image: Image.Image, masks_np: np.ndarray, alpha: float = 0.5) -> Image.Image:
    base = np.array(image).astype(np.float32)
    color = np.array([0, 255, 0], dtype=np.float32)
    out = base.copy()
    if masks_np.size == 0:
        return image
    for m in masks_np:
        m = (m >= 0.5).astype(np.float32)[..., None]
        out = out*(1-m*alpha) + (color*(m*alpha))
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)
