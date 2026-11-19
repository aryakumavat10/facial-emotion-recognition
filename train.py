"""
train.py
Trains the emotion recognition CNN on the FER2013 dataset (folder format).

Expected folder structure:
    dataset/
        train/
            angry/       *.jpg
            disgust/     *.jpg
            fear/        *.jpg
            happy/       *.jpg
            neutral/     *.jpg
            sad/         *.jpg
            surprise/    *.jpg
        test/
            angry/       *.jpg
            ... (same subfolders)

Run with:
    python train.py
"""

import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from model import build_cnn_model

# ---- Config ----
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 40
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
MODEL_OUT = "emotion_model.h5"


def get_data_generators():
    """Sets up data loading with light augmentation on the training set."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, test_gen


def plot_history(history):
    """Saves accuracy/loss curves so you can include them in your writeup."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png")
    print("Saved training curves to training_curves.png")


def main():
    train_gen, test_gen = get_data_generators()
    print("Class label mapping:", train_gen.class_indices)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_gen.classes),
        y=train_gen.classes,
    )
    class_weight_dict = dict(enumerate(class_weights))
    print("Class weights:", class_weight_dict)

    model = build_cnn_model(num_classes=train_gen.num_classes)
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=callbacks,
    class_weight=class_weight_dict,
    )

    plot_history(history)
    print(f"Training complete. Best model saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
