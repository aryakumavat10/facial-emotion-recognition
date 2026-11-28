# Facial Emotion Recognition System

A real-time facial expression classification project that uses a Convolutional Neural Network (CNN), OpenCV, and Flask to classify facial expressions into seven categories.

## Features

- Detects faces using OpenCV Haar Cascade.
- Classifies facial expressions into seven categories.
- Supports real-time webcam-based prediction.
- Displays prediction confidence scores.
- Provides a browser-based interface using Flask.
- Uses ONNX Runtime for web-app model inference.

## Emotion Categories

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | CNN model training |
| OpenCV | Face detection and image processing |
| ONNX Runtime | Model inference in the web app |
| Flask | Backend web framework |
| HTML, CSS, JavaScript | Frontend interface |
| FER2013 | Facial expression dataset |

## Project Structure

```text
emotion-recognition/
├── frontend/
│   └── index.html
├── app.py
├── model.py
├── train.py
├── webcam_demo.py
├── emotion_model.h5
├── emotion_model.onnx
├── haarcascade_frontalface_default.xml
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/aryakumavat10/facial-emotion-recognition.git
cd facial-emotion-recognition
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Web Application

Make sure `emotion_model.onnx` and `haarcascade_frontalface_default.xml` are present in the project root.

Run:

```bash
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

Start the camera to view facial expression predictions.

## Running the Webcam Demo

To run the standalone webcam application:

```bash
python webcam_demo.py
```

Press `q` to close the webcam window.

## Model Training

The project uses the FER2013 dataset for training.

The training script expects the dataset arranged into training and testing folders, with separate folders for each emotion category:

```text
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

After arranging the dataset, run:

```bash
python train.py
```

The training script saves the trained model as `emotion_model.h5` and generates a training accuracy/loss plot.

**Note:** The Flask web application currently loads `emotion_model.onnx`. The training script's H5 output is not automatically converted to ONNX.

## Limitations

- Prediction accuracy depends on lighting, camera quality, face positioning, and dataset quality.
- Facial expressions do not necessarily represent a person's actual emotional state.
- Predictions may vary across individuals and real-world conditions.

## Future Improvements

- Improve model performance and evaluation.
- Add a confusion matrix for detailed classification analysis.
- Improve prediction stability across video frames.
- Enhance the user interface and application experience.

## Model Evaluation

The updated CNN model (v2) was trained using the FER2013 Training split, with the PublicTest split used for validation.

The final model was evaluated on the FER2013 PrivateTest split, containing 3,589 images.

| Metric | Result |
|---|---:|
| Total images | 3,589 |
| Correct predictions | 2,155 |
| Incorrect predictions | 1,434 |
| Overall accuracy | 60.04% |

The previous model achieved 56.81% accuracy on the same holdout split. The updated model improved by 3.23 percentage points.

### Per-Class Performance

| Emotion | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Angry | 52.11% | 47.86% | 49.89% |
| Disgust | 51.28% | 36.36% | 42.55% |
| Fear | 48.28% | 23.86% | 31.94% |
| Happy | 81.16% | 84.30% | 82.70% |
| Neutral | 54.44% | 66.61% | 59.91% |
| Sad | 41.89% | 54.38% | 47.33% |
| Surprise | 75.52% | 70.43% | 72.89% |

The model performs best on happy and surprise expressions. Fear remains a challenging class, with a recall of 23.86%. Disgust also remains difficult to classify reliably.

The confusion matrix is available in `confusion_matrix.csv`.

The evaluation uses preprocessed FER2013 images. Webcam predictions may differ because face detection, lighting, camera quality, facial position, and cropping can affect the input.

The system classifies visible facial-expression patterns. Its predictions should not be treated as a definitive measure of a person's actual emotional state.
