"""End-to-end checks of the Streamlit app with uploads simulated."""

import glob
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

RUNNER = '''
import io, os, sys
import streamlit as st
os.chdir({root!r})
sys.path.insert(0, {root!r})

class Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

def fake_uploader(label, *a, **k):
    if "image" in label:
        return Upload({image!r}, "upload.png") if {image!r} is not None else None
    return Upload({video!r}, "clip.mp4") if {video!r} is not None else None

st.file_uploader = fake_uploader
st.button = lambda *a, **k: True
exec(open("app.py").read())
'''


def run_app(image=None, video=None):
    code = RUNNER.format(root=str(ROOT), image=image, video=video)
    return AppTest.from_string(code, default_timeout=180).run()


def light_png():
    img = np.full((360, 480, 3), 30, np.uint8)
    cv2.circle(img, (240, 120), 14, (0, 0, 255), -1)
    return cv2.imencode(".png", img)[1].tobytes()


def tiny_video():
    path = os.path.join(tempfile.mkdtemp(), "v.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(6):
        writer.write(np.full((240, 320, 3), 40, np.uint8))
    writer.release()
    return open(path, "rb").read()


def temp_videos():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "tmp*.mp4")))


def test_valid_image_runs():
    at = run_app(image=light_png())
    assert not at.exception
    assert not at.error


def test_corrupt_image_shows_error_not_traceback():
    at = run_app(image=b"not an image")
    assert not at.exception
    assert "Could not read this file as an image" in at.error[0].value


def test_corrupt_video_shows_error_and_cleans_up():
    before = temp_videos()
    at = run_app(video=b"garbage" * 200)
    assert not at.exception
    assert "Could not read this video" in at.error[0].value
    assert temp_videos() == before


def test_valid_video_runs_and_cleans_up():
    before = temp_videos()
    at = run_app(video=tiny_video())
    assert not at.exception
    assert "Processed 2 of 6 frames." in at.success[0].value
    assert temp_videos() == before
