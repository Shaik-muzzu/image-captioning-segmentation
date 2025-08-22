from typing import List, Dict
import torch
import torchvision
from torchvision.transforms.functional import to_tensor
from PIL import Image

_COCO_INSTANCE_CATEGORIES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter',
    'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet',
    'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
    'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

_MODEL_CACHE = {}

def get_maskrcnn(device: str = None):
    key = ("maskrcnn", device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    model.eval().to(device)
    _MODEL_CACHE[key] = (model, device)
    return _MODEL_CACHE[key]

@torch.no_grad()
def segment(image: Image.Image, score_thresh: float = 0.5):
    model, device = get_maskrcnn()
    x = to_tensor(image).to(device)
    outputs: List[Dict] = model([x])
    pred = outputs[0]
    keep = pred['scores'] >= score_thresh
    boxes = pred['boxes'][keep].detach().cpu()
    labels = pred['labels'][keep].detach().cpu().tolist()
    scores = pred['scores'][keep].detach().cpu().tolist()
    masks = None
    if 'masks' in pred:
        masks = pred['masks'][keep].detach().cpu()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:,0]
    classes = [_COCO_INSTANCE_CATEGORIES[i] if i < len(_COCO_INSTANCE_CATEGORIES) else str(i) for i in labels]
    return {
        "boxes": boxes,
        "labels": labels,
        "classes": classes,
        "scores": scores,
        "masks": masks
    }
