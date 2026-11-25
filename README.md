# Facial Emotion Recognition — Beginner Project

A CNN that classifies facial expressions into 7 emotions (angry, disgust,
fear, happy, neutral, sad, surprise), with a live webcam demo.

## Project Status

The project source code and trained model are available in this repository. Local execution and testing are still in progress.

## Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

(If you're on Colab, TensorFlow and OpenCV are usually pre-installed —
you can skip straight to Step 2.)

## Step 2: Get the dataset

Download the **FER2013** dataset. The easiest version to use with this
code is the folder-organized version on Kaggle, search for:

> "FER2013 dataset folder" or "Face expression recognition dataset" on kaggle.com

You want a version where images are already sorted into folders by
emotion name (angry/, happy/, sad/, etc.) rather than the raw CSV pixel
format — that's what `train.py` expects.

## Step 3: Arrange your folders

Unzip the dataset so it matches this exact structure:

```
emotion_recognition/
├── dataset/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   └── test/
│       ├── angry/
│       ├── disgust/
│       ├── fear/
│       ├── happy/
│       ├── neutral/
│       ├── sad/
│       └── surprise/
├── model.py
├── train.py
├── webcam_demo.py
└── requirements.txt
```

Folder names must be lowercase and match exactly — Keras uses them to
auto-generate your class labels.

## Step 4: Train the model

```bash
python train.py
```

This will:
- Load and lightly augment your training images
- Train the CNN for up to 40 epochs (it stops early if it's not improving)
- Save the best-performing version as `emotion_model.h5`
- Save an accuracy/loss chart as `training_curves.png`

On a free Colab GPU this typically takes 20–40 minutes depending on
dataset size. On CPU it will be much slower — consider using Colab if
you don't have a GPU.

**What to expect:** somewhere in the 60–70% validation accuracy range is
a solid, respectable result for this dataset. FER2013 has real label
noise (even humans agree on the "correct" emotion only ~65% of the
time), so don't chase 90%+ — instead, use your confusion matrix to talk
about *which* emotions get confused and why in your writeup.

## Step 5: Run the live webcam demo

```bash
python webcam_demo.py
```

This opens your webcam, detects faces frame-by-frame, and overlays the
predicted emotion + confidence score in real time. Press `q` to quit.

## Step 6: Level it up (optional stretch goals)

- Swap the custom CNN in `model.py` for a pretrained backbone
  (MobileNetV2 with frozen early layers) — usually boosts accuracy
  with less training time.
- Add a confusion matrix plot using `sklearn.metrics.confusion_matrix`
  to include in your portfolio writeup.
- Try smoothing predictions over multiple frames in `webcam_demo.py`
  (e.g. average over the last 5 frames) to reduce jittery flickering
  between emotion labels.

## Notes on limitations

Be upfront about these in your portfolio writeup — it shows maturity,
not weakness:
- FER2013 has known label noise and skews toward certain demographics,
  so real-world performance will vary across different faces.
- Facial expression ≠ actual felt emotion — this system detects
  *expressions*, which is a meaningfully narrower (and more honest)
  claim than "detecting emotions."

## Run the web app

```bash
python app.py
```

Then open http://127.0.0.1:5000 in your browser and click **Start camera**.
The page sends webcam frames to the Flask `/predict` endpoint, which detects the
face (Haar cascade) and classifies the expression (CNN).

> The dataset is not stored in this repo. Download FER2013 (folder format) and
> place it in `dataset/train` and `dataset/test` before running `train.py`.
