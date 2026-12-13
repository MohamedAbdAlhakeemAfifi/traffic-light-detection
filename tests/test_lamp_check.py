import cv2
import numpy as np

from model.lamp_check import decide_state, lit_lamps

BGR = {"red": (0, 0, 255), "yellow": (0, 200, 255), "green": (80, 255, 0)}


def make_light(lit, vertical=True):
    """Dark housing with three lamps; the ones in `lit` are switched on."""
    h, w = (90, 30) if vertical else (30, 90)
    img = np.full((h, w, 3), 40, np.uint8)
    for i, colour in enumerate(("red", "yellow", "green")):
        centre = (15, 15 + 30 * i) if vertical else (15 + 30 * i, 15)
        cv2.circle(img, centre, 11, BGR[colour] if colour in lit else (60, 60, 60), -1)
    return img


def test_red_only():
    assert lit_lamps(make_light(["red"])) == ["red"]


def test_green_only():
    assert lit_lamps(make_light(["green"])) == ["green"]


def test_all_three_lit():
    assert lit_lamps(make_light(["red", "yellow", "green"])) == ["red", "yellow", "green"]


def test_nothing_lit():
    assert lit_lamps(make_light([])) == []


def test_horizontal_light():
    assert lit_lamps(make_light(["red"], vertical=False)) == ["red"]


def test_dull_green_sign_is_not_a_lamp():
    img = make_light(["red"])
    img[:20, :] = (60, 120, 40)   # muted green sign above the lamps
    assert lit_lamps(img) == ["red"]


def test_decide_state():
    assert decide_state("red", 60, ["red"]) == "red"
    assert decide_state("green", 60, ["red"]) == "unclear"          # green sign case
    assert decide_state("green", 60, ["red", "yellow", "green"]) == "unclear"
    assert decide_state("red", 60, []) == "red"                     # no lamp found: keep YOLO
    assert decide_state("red", 10, []) == "red"                     # too small to check


def test_red_lamp_with_yellow_white_centre():
    img = make_light(["red"])
    cv2.circle(img, (15, 15), 5, (150, 230, 255), -1)   # overexposed centre looks yellow
    assert lit_lamps(img) == ["red"]


def test_blue_box_line_ignored():
    img = make_light(["green"])
    img[:, :2] = (255, 0, 0)
    img[:, -2:] = (255, 0, 0)
    assert lit_lamps(img) == ["green"]


def test_box_includes_green_sign_above():
    """Sri Lanka case: the box also covers the sign above, so the red lamp is near the middle."""
    img = np.full((110, 30, 3), 40, np.uint8)
    img[:20, :] = (60, 140, 40)                       # dull green sign
    cv2.circle(img, (15, 45), 11, BGR["red"], -1)     # lit red lamp, not in the top third
    cv2.circle(img, (15, 72), 11, (60, 60, 60), -1)
    cv2.circle(img, (15, 99), 10, (60, 60, 60), -1)
    assert lit_lamps(img) == ["red"]


def test_two_lamp_light():
    img = np.full((60, 30, 3), 40, np.uint8)
    cv2.circle(img, (15, 15), 11, BGR["red"], -1)
    cv2.circle(img, (15, 45), 11, (60, 60, 60), -1)
    assert lit_lamps(img) == ["red"]


def test_amber_lamp_is_yellow_not_red():
    img = make_light(["red"])
    cv2.circle(img, (15, 45), 11, (0, 110, 255), -1)   # amber, hue about 13
    assert lit_lamps(img) == ["red", "yellow"]
