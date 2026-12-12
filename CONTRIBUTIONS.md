# Contributions

The team has two members. The project guide lists a team of 3 for this Hard project;
our supervisor approved a two-person team.

## Mohamed Abdalhakeem Afifi — data and Colab ([@MohamedAbdAlhakeemAfifi](https://github.com/MohamedAbdAlhakeemAfifi))
- Chose the dataset (DATA ANALYTICS v2, Roboflow Universe) and set up the download with Colab Secrets
- Exploratory data analysis: class distribution, the missing validation and test split, duplicate photos
- Leakage-aware 80/10/10 split that keeps copies of the same photo in one split
- Trained YOLO11n on a Colab T4: a 1-epoch sanity check and the 50-epoch run
- Test-set evaluation, confusion matrices at confidence 0.001 and 0.25, and the red-light error analysis
- Notebook write-up and the experiment log

## Mohamed Ibrahim Salah — code and repository ([@mohamed1553salah-alt](https://github.com/mohamed1553salah-alt))
- Repository structure, requirements and deployment on Streamlit Community Cloud
- Streamlit app: image and video tabs, settings sidebar, detection table
- Inference module (`model/predict.py`), the one-colour-per-light option and the lamp check integration
- Error handling for unreadable images and videos, phone-photo rotation (EXIF), upload limits
- Automated tests (pytest) and the README

## Together
- Choosing and justifying the project
- Testing the app on real-world photos and a dashcam video
- The presentation
