"""Loads the trained model and runs detection."""

from functools import lru_cache
from pathlib import Path

from ultralytics import YOLO

from model.preprocess import IMG_SIZE

WEIGHTS = Path(__file__).parent / "best.pt"


@lru_cache(maxsize=1)
def load_model():
    """Load the weights once and reuse them for every prediction."""
    return YOLO(str(WEIGHTS))


def inference(data, conf=0.25, iou=0.7, agnostic=True):
    """Detect traffic lights in one image.

    data: an RGB PIL image or a BGR numpy frame from OpenCV.
    agnostic: if True, overlapping boxes of different colours are merged and only
    the most confident one is kept, so one light gets one colour.
    Returns (detections, annotated) where detections is a list of dicts
    and annotated is an RGB numpy image with the boxes drawn on it.
    """
    model = load_model()
    result = model.predict(data, imgsz=IMG_SIZE, conf=conf, iou=iou,
                           agnostic_nms=agnostic, verbose=False)[0]

    detections = []
    for box in result.boxes:
        class_id = int(box.cls)
        detections.append({
            "colour": result.names[class_id],
            "confidence": round(float(box.conf), 3),
            "box (x1, y1, x2, y2)": [round(v) for v in box.xyxy[0].tolist()],
        })

    annotated = result.plot()[:, :, ::-1]  # plot() returns BGR, Streamlit needs RGB
    return detections, annotated
