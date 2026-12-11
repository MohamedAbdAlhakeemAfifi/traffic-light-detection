# Traffic Light Detection

## Project description
A deep learning model that finds traffic lights in dashcam images and video and
classifies each one as **red**, **yellow** or **green**. We fine-tuned a pretrained
**YOLO11n** object detector (Ultralytics) and built a Streamlit app where you can upload
an image or a short video and see the detections with their confidence scores.

## Demo
TODO (Streamlit Community Cloud link)

## Run locally
```bash
git clone TODO
cd traffic-light-detection
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
- **Name:** DATA ANALYTICS, version 2, on Roboflow Universe
- **Link:** https://universe.roboflow.com/lisatrafficlights/data-analytics-ncbsw-edeak/dataset/2
- **License:** CC BY 4.0
- **Size:** 8,579 images (3,355 unique original filenames), 3 classes: green, red, yellow
- The dataset came with no validation or test set, so we created an 80/10/10 split
  ourselves, grouping files by their original name to avoid data leakage
  (see the notebook, section 4).

## Repository structure
```
app.py                 Streamlit app
model/predict.py       loads the model and runs inference
model/preprocess.py    input handling (image size, colour order)
model/best.pt          trained weights
notebooks/             experiments: EDA, preprocessing, training, evaluation
experiments.md         log of every training run
```

## Results
TODO

## Team
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md)
