"""Input handling for inference.

YOLO resizes and normalizes images internally, so the only thing we must match
with training is the image size (imgsz=640) and the colour order:
- PIL images are RGB, and YOLO treats them as RGB.
- OpenCV frames (video) are BGR numpy arrays, and YOLO treats numpy arrays as BGR.
"""

from PIL import Image

IMG_SIZE = 640  # same imgsz used in training


def load_image(file):
    """Read an uploaded image file and return an RGB PIL image."""
    return Image.open(file).convert("RGB")
