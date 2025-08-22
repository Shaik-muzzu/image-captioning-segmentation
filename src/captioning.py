from typing import Optional
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

_MODEL_CACHE = {}

def get_blip(device: Optional[str] = None):
    # Load BLIP captioning model and processor
    key = ("blip", device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    model.to(device)
    _MODEL_CACHE[key] = (processor, model, device)
    return _MODEL_CACHE[key]

@torch.no_grad()
def generate_caption(image: Image.Image, prompt: Optional[str] = None, max_length: int = 30, num_beams: int = 5):
    processor, model, device = get_blip()
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_length=max_length, num_beams=num_beams)
    caption = processor.decode(out[0], skip_special_tokens=True).strip()
    return caption
