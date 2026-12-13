import io

import pytest
from PIL import Image

from model.preprocess import load_image


def as_file(image, fmt, **kwargs):
    buf = io.BytesIO()
    image.save(buf, fmt, **kwargs)
    buf.seek(0)
    return buf


def test_exif_rotation_is_applied():
    img = Image.new("RGB", (40, 20), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # "rotate 90 degrees" as phones store it
    assert load_image(as_file(img, "JPEG", exif=exif)).size == (20, 40)


def test_grayscale_and_rgba_become_rgb():
    assert load_image(as_file(Image.new("L", (10, 10)), "PNG")).mode == "RGB"
    assert load_image(as_file(Image.new("RGBA", (10, 10)), "PNG")).mode == "RGB"


def test_not_an_image_raises_value_error():
    with pytest.raises(ValueError):
        load_image(io.BytesIO(b"this is not an image"))
