import types

import cv2
import numpy as np
import torch
from PIL import Image

from model.predict import inference


class FakeModel:
    """Mimics an Ultralytics model that finds one light at a fixed box."""
    names = {0: "green", 1: "red", 2: "yellow"}

    def __init__(self, colour_id, box=(40, 20, 70, 110), score=0.9):
        self.rows = [] if colour_id is None else [(colour_id, box, score)]

    def predict(self, data, **kwargs):
        boxes = types.SimpleNamespace(
            cls=torch.tensor([r[0] for r in self.rows], dtype=torch.float32),
            conf=torch.tensor([r[2] for r in self.rows], dtype=torch.float32),
            xyxy=torch.tensor([r[1] for r in self.rows], dtype=torch.float32).reshape(-1, 4),
        )
        return [types.SimpleNamespace(boxes=boxes, names=self.names)]


def frame_with_light(lit):
    img = np.full((160, 200, 3), 30, np.uint8)
    colours = {"red": (0, 0, 255), "yellow": (0, 200, 255), "green": (80, 255, 0)}
    for i, c in enumerate(("red", "yellow", "green")):
        cv2.circle(img, (55, 35 + 30 * i), 11, colours[c] if c in lit else (60, 60, 60), -1)
    return img


def test_matching_lamp_keeps_colour():
    dets, annotated = inference(frame_with_light(["red"]), model=FakeModel(1))
    assert dets[0]["state"] == "red" and dets[0]["lamps lit"] == "red"
    assert annotated.shape == (160, 200, 3)


def test_three_lit_is_unclear():
    dets, _ = inference(frame_with_light(["red", "yellow", "green"]), model=FakeModel(1))
    assert dets[0]["state"] == "unclear"


def test_green_prediction_on_red_lamp_is_unclear():
    dets, _ = inference(frame_with_light(["red"]), model=FakeModel(0))
    assert dets[0]["state"] == "unclear" and dets[0]["YOLO colour"] == "green"


def test_lamp_check_off_keeps_yolo_colour():
    dets, _ = inference(frame_with_light(["red", "yellow", "green"]), model=FakeModel(1), lamp_check=False)
    assert dets[0]["state"] == "red" and dets[0]["lamps lit"] == "not checked"


def test_no_lights():
    dets, annotated = inference(frame_with_light([]), model=FakeModel(None))
    assert dets == [] and annotated.shape == (160, 200, 3)


def test_pil_input_is_handled_as_rgb():
    rgb = cv2.cvtColor(frame_with_light(["red"]), cv2.COLOR_BGR2RGB)
    dets, _ = inference(Image.fromarray(rgb), model=FakeModel(1))
    assert dets[0]["state"] == "red"


def test_box_past_image_edge_is_clipped():
    dets, _ = inference(frame_with_light(["red"]), model=FakeModel(1, box=(-10, -5, 70, 400)))
    x1, y1, x2, y2 = dets[0]["box (x1, y1, x2, y2)"]
    assert (x1, y1) == (0, 0) and y2 == 160


def test_missing_weights_gives_clear_error(tmp_path, monkeypatch):
    import pytest
    import model.predict as predict
    monkeypatch.setattr(predict, "WEIGHTS", tmp_path / "missing.pt")
    predict.load_model.cache_clear()
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        predict.load_model()
    predict.load_model.cache_clear()
