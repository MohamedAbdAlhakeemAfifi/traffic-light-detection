"""Loads the trained model and runs detection, then checks each light's lamps."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from model.lamp_check import decide_state, lit_lamps
from model.preprocess import IMG_SIZE

WEIGHTS = Path(__file__).parent / "best.pt"

# Box colours (BGR) for each final state
STATE_COLOURS = {
    "red": (0, 0, 255),
    "yellow": (0, 215, 255),
    "green": (0, 200, 0),
    "unclear": (160, 160, 160),
}


@lru_cache(maxsize=1)
def load_model():
    """Load the weights once and reuse them for every prediction."""
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS}")
    return YOLO(str(WEIGHTS))


def _to_bgr(data):
    """PIL images are RGB; OpenCV frames are already BGR."""
    if isinstance(data, Image.Image):
        return cv2.cvtColor(np.array(data.convert("RGB")), cv2.COLOR_RGB2BGR)
    return data


def _draw(image_bgr, detections):
    out = image_bgr.copy()
    # Scale lines and text with the image so labels stay readable on large photos
    scale = max(0.5, min(out.shape[:2]) / 700)
    line = max(2, round(2 * scale))
    font_weight = max(1, round(scale))
    for d in detections:
        x1, y1, x2, y2 = d["box (x1, y1, x2, y2)"]
        colour = STATE_COLOURS[d["state"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, line)
        label = f'{d["state"]} {d["confidence"]:.2f}'
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, font_weight)
        pad = round(4 * scale)
        top = max(y1 - th - base - 2 * pad, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 2 * pad, top + th + base + 2 * pad), colour, -1)
        cv2.putText(out, label, (x1 + pad, top + pad + th),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), font_weight, cv2.LINE_AA)
    return out


def inference(data, conf=0.25, iou=0.7, agnostic=True, lamp_check=True, model=None):
    """Detect traffic lights in one image and decide each light's state.

    data: an RGB PIL image or a BGR numpy frame from OpenCV.
    agnostic: merge overlapping boxes of different colours, keep the most confident.
    lamp_check: look inside each box for lit lamps; if they don't match the YOLO
    colour (several colours lit, none lit, or a different one), the state is "unclear".
    Returns (detections, annotated) where detections is a list of dicts and
    annotated is an RGB numpy image with the boxes drawn on it.
    """
    model = model or load_model()
    image_bgr = _to_bgr(data)
    result = model.predict(data, imgsz=IMG_SIZE, conf=conf, iou=iou,
                           agnostic_nms=agnostic, verbose=False)[0]

    height, width = image_bgr.shape[:2]
    detections = []
    for cls, score, box in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        yolo_colour = result.names[int(cls)]
        if lamp_check and x2 > x1 and y2 > y1:
            lit = lit_lamps(image_bgr[y1:y2, x1:x2])
            state = decide_state(yolo_colour, y2 - y1, lit)
            lamps = "+".join(lit) if lit else "none"
        else:
            state, lamps = yolo_colour, "not checked"
        detections.append({
            "state": state,
            "YOLO colour": yolo_colour,
            "lamps lit": lamps,
            "confidence": round(float(score), 3),
            "box (x1, y1, x2, y2)": [x1, y1, x2, y2],
        })

    annotated = cv2.cvtColor(_draw(image_bgr, detections), cv2.COLOR_BGR2RGB)
    return detections, annotated
