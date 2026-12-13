"""Safety check on the colour YOLO predicts.

Finds the lamps that are switched on inside the box (bright spots) and works out
the colour of each one. The colour is read from the saturated pixels in and around
the spot: the centre of a lit lamp is often overexposed (white or yellow-white),
but its glow keeps the real colour.

If lamps of more than one colour are lit, or the lit lamp doesn't match what YOLO
said, the light is reported as "unclear" instead of a possibly wrong colour. If no
lit lamp is found (a dim, overexposed or tiny lamp), the check can't tell, so
YOLO's colour is kept.
"""

import cv2
import numpy as np

COLOURS = ("red", "yellow", "green")

MIN_VALUE = 200          # a lamp that is on is bright
MIN_SATURATION = 80      # pixels used to read the colour must be clearly coloured
BLUE_HUES = (101, 130)   # no lamp is blue; ignore blue pixels (OpenCV H is 0-179)
HUE_RANGES = {           # OpenCV H is 0-179
    "red": [(0, 7), (165, 179)],
    "yellow": [(8, 35)],   # amber lamps sit around 8-15, just next to red
    "green": [(40, 100)],  # includes the teal/cyan of LED green lights
}


def _hue_colour(hues):
    """Majority colour of a set of hue values, or None if no colour has a majority."""
    if len(hues) == 0:
        return None
    votes = {}
    for colour, ranges in HUE_RANGES.items():
        votes[colour] = sum(int(np.count_nonzero((hues >= lo) & (hues <= hi))) for lo, hi in ranges)
    best = max(votes, key=votes.get)
    return best if votes[best] >= 0.5 * len(hues) else None


def lit_lamps(crop_bgr, min_spot=0.01, relative=0.25):
    """Colours of the lamps that are on, in the order red, yellow, green.

    min_spot: smallest bright spot that counts as a lamp, as a fraction of the crop area.
    relative: spots smaller than this fraction of the biggest spot are reflections.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    not_blue = ~((h >= BLUE_HUES[0]) & (h <= BLUE_HUES[1]))
    bright = ((v >= MIN_VALUE) & not_blue).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    area = crop_bgr.shape[0] * crop_bgr.shape[1]
    spots = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_spot * area]
    if not spots:
        return []
    biggest = max(stats[i, cv2.CC_STAT_AREA] for i in spots)

    kernel = np.ones((3, 3), np.uint8)
    found = set()
    for i in spots:
        if stats[i, cv2.CC_STAT_AREA] < relative * biggest:
            continue
        spot = (labels == i).astype(np.uint8)
        glow = cv2.dilate(spot, kernel, iterations=2).astype(bool)   # spot plus a ring around it
        coloured = glow & (s >= MIN_SATURATION) & not_blue
        colour = _hue_colour(h[coloured])
        if colour:
            found.add(colour)
    return [c for c in COLOURS if c in found]


def decide_state(yolo_colour, crop_height, lit, min_check_height=15):
    """Final state: the YOLO colour, or "unclear" when the lamp check disagrees.

    Version 2 (13 Dec): "no lamp found" keeps YOLO's colour. Version 1 returned
    "unclear" there, which turned 42% of the test lights unclear (notebook 6.5).
    """
    if crop_height < min_check_height:
        return yolo_colour          # too small to look inside, trust YOLO
    if not lit:
        return yolo_colour          # no lit lamp found: the check can't tell
    if lit == [yolo_colour]:
        return yolo_colour
    return "unclear"                # several colours, or a different colour
