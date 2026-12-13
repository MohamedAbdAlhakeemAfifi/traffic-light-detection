# Traffic Light Detection

Finds traffic lights in dashcam images and video and reports each one as **red**, **yellow**, **green**, or **unclear**. A fine-tuned **YOLO11n** detector finds the lights and predicts their colour; a lamp check then looks inside each box and marks the light as unclear when the lamps that are on don't match the prediction (for example, when more than one lamp is lit).

**Live demo:** https://traffic-light-detection-mgclgbndtmmphw9c86ifaq.streamlit.app

## Screenshots

![The app finds a red light; YOLO and the lamp check agree](docs/app_red.jpg)

*A red light: YOLO's colour and the lit lamp agree, so the state is red.*

![A yellow light marked unclear because of green leaves behind it](docs/app_unclear.jpg)

*A yellow light marked unclear: the lamp check took the bright green leaves behind the light for a lit green lamp (see Known limitations).*

Both images come from the Roboflow dataset below (CC BY 4.0) and may be training images.

## How it works

1. **Detection (deep learning).** YOLO11n, fine-tuned on 6,846 images, returns a box and a colour (red, yellow, green) for every traffic light. Overlapping boxes are merged even when their colours differ (class-agnostic NMS), so one light gets one box.
2. **Lamp check (OpenCV).** Inside each box, `model/lamp_check.py` finds the bright spots (lamps that are on) and reads each spot's colour from the saturated glow around it. The centre of a lit lamp is often overexposed and looks white or yellow, so the glow is more reliable than the centre.
3. **Decision.** If the check sees several colours lit, or one lit lamp of a different colour from YOLO's, the light is **unclear**, drawn in grey. Otherwise YOLO's colour is kept: when the lit lamp matches, when no lit lamp is found (dim or overexposed lamps), and for boxes under 15 px tall, which are too small to check.

Both steps can be switched off in the app's sidebar to compare.

## Results

Measured on the held-out test split (987 images, 1,136 lights), which was not used for training or for choosing the best epoch. Settings: imgsz 640, YOLO's own colour (no lamp check).

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| all | 0.934 | 0.877 | 0.916 | 0.632 |
| green | 0.915 | 0.886 | 0.927 | 0.631 |
| red | 0.898 | 0.844 | 0.882 | 0.595 |
| yellow | 0.988 | 0.901 | 0.938 | 0.669 |

Validation scores were 0.944 (mAP@50) and 0.673 (mAP@50-95); the small gap to test means the model generalizes within this dataset.

**Confusion matrix at confidence 0.25** (rows = prediction, columns = truth):

| | true green | true red | true yellow | true background |
|---|---|---|---|---|
| pred green | 273 | 4 | 15 | 19 |
| pred red | 3 | 330 | 15 | 38 |
| pred yellow | 0 | 0 | 400 | 8 |
| pred background | 31 | 51 | 14 | 0 |

- Only 37 of 1,040 detected lights (3.6%) got the wrong colour. Most errors are missed or extra detections, not colour mix-ups.
- Red is the weakest class: 51 of 385 red lights were missed. Missed red lights have a median height of 22 px, against 103 px for the ones found.
- Many "extra" red detections are real lights that were never labeled in the dataset, so the true precision is probably a little higher.

**Choices checked on the data** (notebook section 6):

- **Image size:** running the 640-trained model at a larger size made it worse on the test set (mAP@50 0.897 at 640, 0.886 at 960, 0.849 at 1280; red recall 0.847, 0.810, 0.751), so the app keeps 640.
- **Confidence threshold:** on the validation split, mean F1 is highest at 0.28 and almost flat between 0.2 and 0.5, so the app keeps 0.25.
- **One colour per light:** with class-agnostic NMS, as in the app, test mAP@50 is 0.897 instead of 0.916; precision (0.934) and recall (0.876) are unchanged.
- **Lamp check:** the first version marked 42% of the detected test lights unclear, because it also did so when it found no lit lamp. Version 2 keeps YOLO's colour in that case:

  | Test set (1,037 lights detected) | Correct | Wrong colour | Unclear |
  |---|---|---|---|
  | YOLO only | 1,002 | 35 | 0 |
  | YOLO + lamp check v1 | 594 | 4 | 439 (42%) |
  | YOLO + lamp check v2 (app) | 924 | 31 | 82 (8%) |

  On this dataset YOLO is already right on 96.6% of the lights it finds, and there are no lights with several lamps on, so version 2 fixes only 4 wrong colours. Its value is on input unlike the training data, such as a photo with all three lamps lit, which becomes "unclear" instead of a single colour.

Full details, plots and the error analysis are in `notebooks/traffic_light_detection.ipynb`; every training run is logged in `experiments.md`.

## Known limitations

- **Small, distant lights** are often missed (see the 22 px figure above).
- **One colour per light.** The dataset labels each light with a single colour, so the model can't describe a light with several lamps lit; the lamp check turns those cases into "unclear" instead of guessing.
- **Different from the training data.** The dataset is curated (yellow is as common as red and green, which real traffic is not). On a dashcam clip from another country, the model missed a distant red light and took a car's tail light for a red light.
- **Lamp check.** It marks about 8% of correct lights as "unclear" (often sunlight on unlit lamps or the glow around a bright lamp), and it can't judge dim or overexposed lamps, so it keeps YOLO's colour there and catches only a few of YOLO's colour mistakes. Bright, saturated background inside the box (for example sunlit green leaves) can be read as a lit lamp, which turns a correct light into "unclear" (second screenshot).
- **Video.** Frames are judged one at a time (no smoothing between frames); at most 900 frames (about 30 seconds) are processed.
- This is a student project. **Do not use it for real driving decisions.**

## Run locally

```bash
git clone https://github.com/MohamedAbdAlhakeemAfifi/traffic-light-detection.git
cd traffic-light-detection
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pip install pytest
pytest
```

## Training

Training runs in Google Colab (`notebooks/traffic_light_detection.ipynb`, T4 GPU). The Roboflow API key is read from Colab Secrets (`ROBOFLOW_API_KEY`) and is never stored in the notebook.

| Setting | Value |
|---------|-------|
| Model | YOLO11n, starting from COCO-pretrained `yolo11n.pt` |
| Image size | 640 |
| Epochs | 50 (early stopping patience 15; all 50 ran) |
| Batch | 16 |
| Optimizer | AdamW, learning rate 0.001429 (chosen automatically) |
| Augmentation | Mosaic (off for the last 10 epochs), horizontal flip 0.5, HSV colour jitter. YOLO's vertical flip was off, but the dataset already contains upside-down copies (see Dataset) |
| Seed | 42, deterministic |
| Training time | 1.44 hours |

## Dataset

- **DATA ANALYTICS**, version 2, by the Roboflow Universe workspace *lisatrafficlights*: https://universe.roboflow.com/lisatrafficlights/data-analytics-ncbsw-edeak/dataset/2
- **License:** CC BY 4.0
- 8,579 images from 3,355 original photos, 3 classes: green, red, yellow. 1,192 of the originals have extra copies that were rotated, mirrored, cropped or turned upside down before the dataset was uploaded.
- **Changes we made:** the download had no validation or test set, so we split it 80/10/10 ourselves (train 6,846, valid 746, test 987 images). All copies of a photo were kept in the same split, so the test set never contains a rotated or flipped copy of a training image.

## Repository structure

```
app.py                  Streamlit app (image and video tabs)
model/predict.py        loads the model, runs detection and the lamp check, draws the boxes
model/lamp_check.py     finds lit lamps inside a box and decides the final state
model/preprocess.py     reads uploads (EXIF rotation, RGB), image size
model/best.pt           trained weights
notebooks/              data analysis, training and evaluation
tests/                  automated tests (pytest)
experiments.md          log of every training run
docs/                   screenshots used in this README
.streamlit/config.toml  upload size limit (50 MB)
```

## License

This project is released under the GNU AGPL-3.0 (see `LICENSE`). It uses Ultralytics YOLO, which is licensed under AGPL-3.0. The dataset is licensed under CC BY 4.0.

## Team

- **Mohamed Abdalhakeem Afifi** — data and Colab
- **Mohamed Ibrahim Salah** — code and repository

Details in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
