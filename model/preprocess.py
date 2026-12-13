"""Input handling for inference.

YOLO resizes and normalizes images internally, so the only thing we must match
with training is the image size (imgsz=640) and the colour order:
- PIL images are RGB, and YOLO treats them as RGB.
- OpenCV frames (video) are BGR numpy arrays, and YOLO treats numpy arrays as BGR.
"""

from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 640  # same imgsz used in training


def load_image(file):
    """Read an uploaded image file and return an upright RGB PIL image.

    Phone photos often store "rotate 90 degrees" in their EXIF data instead of
    rotating the pixels; exif_transpose applies it so the model sees the photo upright.
    Raises ValueError if the file is not a readable image.
    """
    try:
        image = Image.open(file)
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ImportError) as error:
        raise ValueError("Could not read this file as an image.") from error
