import os
import tempfile

import cv2
import pandas as pd
import streamlit as st

from model.predict import inference, load_model
from model.preprocess import load_image

MAX_FRAMES = 900  # about 30 seconds of 30 fps video

st.set_page_config(page_title="Traffic Light Detection", layout="wide")
st.title("Traffic Light Detection")
st.caption("Finds traffic lights in an image or video and classifies them as red, yellow or green (YOLO11n). "
           "Lights whose lamps don't match the predicted colour are shown as unclear (grey).")

try:
    load_model()
except FileNotFoundError as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Detections below this confidence are hidden.")
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.7, 0.05,
                    help="How much two boxes may overlap before the weaker one is removed.")
    agnostic = st.checkbox("One colour per light", value=True,
                           help="Remove overlapping boxes even when they have different colours, "
                                "keeping only the most confident one.")
    lamp_check = st.checkbox("Lamp check (safety)", value=True,
                             help="Look inside each box for lamps that are on. If they don't match "
                                  "the colour YOLO predicted (several colours lit, none lit, or a "
                                  "different colour), the light is shown as 'unclear'.")
    st.info("Student project. Do not use it for real driving decisions.")

image_tab, video_tab = st.tabs(["Image", "Video"])

with image_tab:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        try:
            image = load_image(file)
        except ValueError as error:
            st.error(f"{error} Please upload a JPG or PNG photo.")
            st.stop()
        detections, annotated = inference(image, conf=conf, iou=iou, agnostic=agnostic,
                                          lamp_check=lamp_check)

        left, right = st.columns(2)
        left.image(image, caption="Original")
        right.image(annotated, caption="Detections")

        if detections:
            st.subheader(f"{len(detections)} traffic light(s) found")
            st.dataframe(pd.DataFrame(detections))
        else:
            st.warning("No traffic light found. Try lowering the confidence threshold.")

with video_tab:
    video = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"])
    step = st.slider("Process every Nth frame", 1, 10, 3,
                     help="Higher is faster but skips more frames.")
    if video and st.button("Run detection on video"):
        suffix = os.path.splitext(video.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video.read())

        cap = cv2.VideoCapture(tmp.name)
        try:
            if not cap.isOpened():
                st.error("Could not read this video. Please upload an MP4, MOV or AVI file.")
            else:
                total = max(min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), MAX_FRAMES), 1)
                frame_view = st.empty()
                progress = st.progress(0.0)
                frames_with = {"red": 0, "yellow": 0, "green": 0, "unclear": 0}
                processed = 0

                index = 0
                while index < MAX_FRAMES:
                    ok, frame = cap.read()  # BGR numpy frame
                    if not ok:
                        break
                    if index % step == 0:
                        detections, annotated = inference(frame, conf=conf, iou=iou, agnostic=agnostic,
                                                          lamp_check=lamp_check)
                        for state in {d["state"] for d in detections}:
                            frames_with[state] = frames_with.get(state, 0) + 1
                        frame_view.image(annotated, caption=f"Frame {index}")
                        processed += 1
                    index += 1
                    progress.progress(min(index / total, 1.0))

                if index == 0:
                    st.error("The video has no readable frames.")
                else:
                    if index >= MAX_FRAMES:
                        st.warning(f"Stopped after {MAX_FRAMES} frames (about 30 seconds).")
                    st.success(f"Processed {processed} of {index} frames.")
                    st.write("Frames containing each state:", frames_with)
        finally:
            cap.release()
            os.remove(tmp.name)
