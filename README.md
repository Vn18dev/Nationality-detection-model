

# Nationality and Emotion Detector 🌍
 
A **Machine Learning-based Computer Vision Application** built using Python, TensorFlow, OpenCV, and Streamlit. The application accepts a facial image, detects the largest visible face, and generates predictions for broad group classification, facial emotion, and additional attributes based on predefined conditional rules.

The application provides an interactive Graphical User Interface (GUI) with an uploaded image preview, detected face visualization, and a dedicated prediction results section.

> **⚠️ Important Limitation:** A person's nationality, race, or ethnicity cannot be reliably determined from facial appearance. The group classification model is trained using race-labelled images and maps those labels to broad group categories as an experimental proxy. Its predictions are unreliable estimates and must never be treated as facts or used to make decisions about individuals.

---

## ✨ Features

- **Image Upload:** Upload facial images in JPG, JPEG, and PNG formats.
- **Face Detection:** Detects the largest visible face using OpenCV's Haar Cascade classifier.
- **Emotion Recognition:** Predicts one of seven emotion classes and displays model confidence.
- **Group Classification:** Generates an experimental broad-group classification using a race-labelled training dataset.
- **Age Estimation:** Predicts an approximate age range for applicable categories.
- **Dress Colour Detection:** Estimates the dominant clothing colour from the image region below the detected face.
- **Image Preview:** Displays the original uploaded image.
- **Face Detection Preview:** Displays the uploaded image with the detected face outlined.
- **Conditional Predictions:** Displays additional attributes according to the predicted group category.
- **In-Memory Processing:** Processes uploaded images in memory without saving them to disk.

---

## 🎯 Prediction Categories and Output

The application follows predefined conditional prediction rules to determine which attributes should be displayed.

| Predicted Group | Prediction Results |
|---|---|
| 🇮🇳 Indian | Group, Emotion, Age Range, Dress Colour |
| 🇺🇸 United States | Group, Emotion, Age Range |
| 🌍 African | Group, Emotion, Dress Colour |
| 🌐 Other | Group, Emotion |

### 🧠 Emotion Detection

The emotion recognition model supports seven emotion categories:

| Class | Description |
|---|---|
| Angry | Angry facial expression |
| Disgust | Disgusted facial expression |
| Fear | Fearful facial expression |
| Happy | Happy facial expression |
| Neutral | Neutral facial expression |
| Sad | Sad facial expression |
| Surprise | Surprised facial expression |

The model also displays its prediction confidence score.

### 🎂 Age Estimation

The age estimation model classifies individuals into five predefined age ranges:

- `0-2`
- `3-9`
- `10-19`
- `20-39`
- `40+`

The output represents an approximate age category, not an exact age.

### 👕 Dress Colour Detection

The dress colour detection module estimates the dominant clothing colour using the image region below the detected face.

The supported colour categories include common colour names such as:

- Black
- White
- Red
- Blue
- Green
- Yellow
- Grey
- Other

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning model development and inference |
| Keras | Neural network implementation |
| MobileNetV2 | Lightweight CNN architecture |
| OpenCV | Image processing and face detection |
| Streamlit | Interactive GUI development |
| NumPy | Numerical operations and image manipulation |
| Pandas | Dataset handling and preprocessing |
| Pillow (PIL) | Image loading and processing |
| Pytest | Unit testing and validation |

---

## 🧠 Model Architecture

The application uses independently trained MobileNetV2-based deep learning models for different prediction tasks.

### Model Components

| Model | Architecture | Task |
|---|---|---|
| Emotion Model | MobileNetV2 | Seven-class emotion classification |
| Age Model | MobileNetV2 | Five-class age-range classification |
| Group Model | MobileNetV2 | Experimental broad-group classification |

### Model Specifications

- Input Image Size: `128 × 128` pixels
- Model Architecture: MobileNetV2
- Framework: TensorFlow / Keras
- Face Detection: OpenCV Haar Cascade
- Inference: Local model execution
- Model Storage: HDF5 (`.h5`) format

The application loads pre-trained model files from the local `models/` directory. Model training is not required to run the application.

---

## 📂 Repository Structure

```text
Nationality detection model/
│
├── app.py
├── config.py
├── pipeline.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── age_mobilenetv2.h5
│   ├── emotion_mobilenetv2.h5
│   └── group_mobilenetv2.h5
│
├── training/
│   ├── train_age.py
│   ├── train_emotion.py
│   └── train_group.py
│
└── tests/
    ├── test_routing.py
    └── evaluate.py
```

### File Description

| File / Directory | Description |
|---|---|
| `app.py` | Streamlit GUI and user interface |
| `config.py` | Model paths, class labels, routing rules, and notices |
| `pipeline.py` | Face detection and model inference pipeline |
| `requirements.txt` | Required Python dependencies |
| `models/` | Contains trained deep learning models |
| `training/` | Contains model training scripts |
| `tests/` | Contains routing tests and evaluation scripts |

---

## 📊 Datasets Used

The project uses different datasets for training individual prediction models.

### 1. FER2013 – Emotion Detection

**Purpose:** Training the facial emotion recognition model.

Supported classes:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

The FER2013 dataset provides labelled facial expression images for training and evaluating the emotion classification model.

### 2. UTKFace – Age Estimation

**Purpose:** Training the age estimation model.

The dataset contains facial images with associated age annotations. These ages are grouped into five predefined categories:

- `0-2`
- `3-9`
- `10-19`
- `20-39`
- `40+`

### 3. Race-Labelled Image Dataset – Group Classification

**Purpose:** Training the experimental broad-group classification model.

The training script expects a CSV dataset containing the following columns:

| Column | Description |
|---|---|
| `file` | Image file path or filename |
| `race` | Corresponding race label |

The training script applies the following label mapping:

| Original Dataset Label | Predicted Group |
|---|---|
| Indian | Indian |
| Black | African |
| White | United States |
| Latino_Hispanic | United States |
| East Asian | Other |
| Southeast Asian | Other |
| Middle Eastern | Other |

**Note:** These mappings are experimental dataset-label transformations, not valid demographic or nationality equivalences. In particular, race labels cannot establish citizenship or nationality.

The original training datasets are not included in this repository.

---

## 🚀 Installation and Setup

Follow the instructions below to run the application locally.

### Prerequisites

- Python 3.10 or a compatible version supported by the pinned dependencies.
- Git installed on your system.
- Required trained model files available in the `models/` directory.

### Step 1: Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

### Step 2: Navigate to the Project Directory

```bash
cd "Nationality detection model"
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 7: Access the Application

After executing the command, Streamlit will display a local URL in the terminal.

Open the URL in your web browser.

Upload an image and select **Analyse** to generate predictions.

> **Note:** The application displays an error if no face is detected or a required model file is unavailable.

---

## 🔄 Application Workflow

The application follows the workflow below:

```text
             START
               |
               v
       Upload Facial Image
               |
               v
        Display Image Preview
               |
               v
        OpenCV Face Detection
               |
               v
       Detect Largest Face
               |
               v
       Extract Face Region
               |
               v
       Load Prediction Models
               |
               v
      Predict Broad Group
               |
               v
       Predict Emotion
               |
               v
      Conditional Processing
               |
       +-------+--------+
       |       |        |
       v       v        v
     Indian   USA     African
       |       |        |
       v       v        v
      Age     Age    Dress Colour
    + Colour          Detection
       |       |        |
       +-------+--------+
               |
               v
       Display Predictions
               |
               v
              END
```

For the `Other` category, only group and emotion predictions are displayed.

---

## 🏋️ Model Training

The repository contains separate training scripts for each model.

Training datasets must be downloaded and prepared separately before executing the training scripts.

### 1. Train Emotion Detection Model

Uses FER2013 dataset.

```bash
python training/train_emotion.py --epochs 3 --subset 2000
```

### 2. Train Age Estimation Model

Uses UTKFace dataset.

```bash
python training/train_age.py --epochs 3 --subset 500
```

### 3. Train Group Classification Model

Uses a race-labelled image dataset.

```bash
python training/train_group.py --epochs 3 --subset 5000 --data-dir path/to/data --train-csv train.csv --val-csv validation.csv
```

### Training Notes

- Training scripts save their generated models inside the `models/` directory.
- Existing model files are replaced when the corresponding training script saves a new model.
- The group training directory should contain the required image files and CSV annotations.
- Images are processed using the expected model input dimensions of `128 × 128` pixels.

For additional training options, execute:

```bash
python training/train_emotion.py --help
python training/train_age.py --help
python training/train_group.py --help
```

---

## 🧪 Testing and Evaluation

The project includes testing scripts to verify prediction routing and evaluate model performance.

### 1. Routing Tests

The routing tests verify whether the correct prediction attributes are displayed for each group category.

Execute:

```bash
python -m pytest tests/test_routing.py
```

### 2. Sample Model Evaluation

The evaluation script performs sample emotion and age model evaluation using FER2013 and UTKFace datasets, provided they are available under the `datasets/` directory.

Execute:

```bash
python tests/evaluate.py
```

**Note:** Evaluation results are based on small samples and should not be considered reliable benchmarks of model performance.

---

## 🔒 Privacy and Responsible Use

- Uploaded images are processed in memory.
- The application does not save uploaded images to disk.
- Model predictions may be inaccurate due to lighting, image quality, facial pose, occlusion, and dataset limitations.
- Emotion predictions represent facial expression classifications, not verified emotional states.
- Age predictions are approximate estimates.
- Group classification is an experimental proxy based on race-labelled training data and cannot establish nationality.
- Do not use model predictions for profiling, discrimination, identity verification, employment, healthcare, or other consequential decisions.

---

## ⚠️ Limitations

- Face detection may fail when images have poor lighting, unusual angles, or partial facial occlusion.
- The Haar Cascade detector may produce false positives or miss faces.
- Emotion classification may not generalize across different individuals and environments.
- Age estimation may produce incorrect age ranges.
- Clothing colour estimation is affected by lighting, shadows, and background pixels.
- Group classification is limited by the training dataset and its label definitions.
- Only the largest detected face is processed by the application.

---

## 🔮 Future Improvements

- Implement more robust face detection architectures.
- Improve emotion classification accuracy through dataset augmentation.
- Explore improved age estimation architectures.
- Implement more accurate clothing segmentation before colour detection.
- Add support for multiple face detection.
- Introduce real-time webcam-based analysis.
- Improve GUI responsiveness and visual design.
- Add model performance metrics and confusion matrices.
- Optimize inference speed and memory consumption.

---

## 👨‍💻 Project Information

**Project Name:** Nationality and Emotion Detector

**Domain:** Machine Learning / Deep Learning / Computer Vision

**Programming Language:** Python

**Frameworks:** TensorFlow, Keras, OpenCV, Streamlit

**Model Architecture:** MobileNetV2

**Interface:** Streamlit Web Application

**Project Type:** Educational Machine Learning Project

---

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering Student

GitHub: [VN-18](https://github.com/Vn18dev)

---

## 📜 Disclaimer

This project is developed for educational and experimental purposes only.

The application does not provide verified information about an individual's nationality, ethnicity, race, age, or actual emotional state. Its predictions are probabilistic and may be inaccurate.

**Use responsibly. Never use these predictions to make decisions about individuals.**

## Run locally

From this directory, install the app dependencies and launch Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Create an app in [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select this repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Choose Python 3.11, then deploy.

Cloud installs packages from `requirements.txt`. The trained emotion, age, and
group models are already in `models/`; keep these files in the repository so
the app can load them:

```text
models/emotion_mobilenetv2.h5
models/age_mobilenetv2.h5
models/group_mobilenetv2.h5
```

The upload limit is 10 MB, as configured in `.streamlit/config.toml`. After
pushing dependency or configuration changes, reboot the app so Cloud installs
the updated environment.

