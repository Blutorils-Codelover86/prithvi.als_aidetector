"""Map YOLO/COCO classes to litter categories.

V1 uses pretrained COCO classes as a prototype. Custom litter-trained models
can replace the model file; update LITTER_CLASS_MAP or rely on model class names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# COCO class names that are relevant to litter/waste detection (prototype mapping).
# These are generic object detections mapped to litter-related labels for the dashboard.
COCO_LITTER_MAP: dict[str, str] = {
    "bottle": "bottle",
    "cup": "cup",
    "wine glass": "cup",
    "bowl": "food packaging",
    "banana": "food packaging",
    "apple": "food packaging",
    "sandwich": "food packaging",
    "orange": "food packaging",
    "broccoli": "food packaging",
    "carrot": "food packaging",
    "hot dog": "food packaging",
    "pizza": "food packaging",
    "donut": "food packaging",
    "cake": "food packaging",
    "book": "paper",
    "cell phone": "plastic",
    "remote": "plastic",
    "handbag": "wrapper",
    "backpack": "wrapper",
    "umbrella": "plastic",
    "suitcase": "plastic",
    "frisbee": "plastic",
    "sports ball": "plastic",
    "kite": "plastic",
    "skateboard": "plastic",
    "surfboard": "plastic",
    "tennis racket": "plastic",
    "scissors": "plastic",
    "toothbrush": "plastic",
}

# Future custom model may use these class names directly.
CUSTOM_LITTER_CLASSES: set[str] = {
    "bottle",
    "cup",
    "can",
    "paper",
    "plastic",
    "wrapper",
    "food packaging",
    "trash",
    "litter",
}


@dataclass
class MappedDetection:
    """A detection with optional litter classification."""

    raw_class: str
    litter_class: Optional[str]
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    is_litter: bool


def map_class(raw_class: str, use_custom_model: bool = False) -> Optional[str]:
    """Return litter category for a raw model class, or None if not litter-related."""
    name = raw_class.lower().strip()
    if use_custom_model:
        if name in CUSTOM_LITTER_CLASSES or name == "litter":
            return name if name != "litter" else "trash"
        return None
    return COCO_LITTER_MAP.get(name)


def is_litter_class(raw_class: str, use_custom_model: bool = False) -> bool:
    return map_class(raw_class, use_custom_model) is not None
