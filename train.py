"""Reproducible training and test-set evaluation script for DenseNet121."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import IMG_SIZE, build_densenet121_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate DenseNet121 on the Chest X-Ray Pneumonia dataset."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Path to dataset root containing train/ and test/ folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("models"),
        help="Directory to save the trained Keras model.",
    )
    parser.add_argument(
        "--assets_dir",
        type=Path,
        default=Path("assets"),
        help="Directory to save training curves and confusion matrix plots.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plot_history(history, save_path: Path) -> None:
    epochs = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history.history["accuracy"], "bo-", label="Training Accuracy")
    axes[0].plot(epochs, history.history["val_accuracy"], "rs-", label="Validation Accuracy")
    axes[0].set_title("Training and Validation Accuracy")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], "bo-", label="Training Loss")
    axes[1].plot(epochs, history.history["val_loss"], "rs-", label="Validation Loss")
    axes[1].set_title("Training and Validation Loss")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal", "Pneumonia"],
        yticklabels=["Normal", "Pneumonia"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix - DenseNet121 Test Set")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    train_dir = args.data_dir / "train"
    test_dir = args.data_dir / "test"

    # Separate generators ensure validation images are never randomly augmented
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.10,
    )
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.10,
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_mode="binary",
        classes=["NORMAL", "PNEUMONIA"],
        subset="training",
        shuffle=True,
        seed=args.seed,
    )
    val_gen = val_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_mode="binary",
        classes=["NORMAL", "PNEUMONIA"],
        subset="validation",
        shuffle=False,
        seed=args.seed,
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_mode="binary",
        classes=["NORMAL", "PNEUMONIA"],
        shuffle=False,
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_gen.classes),
        y=train_gen.classes,
    )
    class_weight = {int(i): float(w) for i, w in enumerate(weights)}
    print("Balanced class weights:", class_weight)

    model = build_densenet121_model(learning_rate=args.lr)
    model_path = args.output_dir / "densenet121_pneumonia.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    test_loss, _ = model.evaluate(test_gen, verbose=1)
    y_prob = model.predict(test_gen, verbose=1).ravel()
    y_pred = (y_prob > 0.5).astype(int)
    y_true = test_gen.classes

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "test_samples": int(len(y_true)),
        "test_loss": round(float(test_loss), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "sensitivity_recall": round(float(recall_score(y_true, y_pred)), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }

    print("\nTest-Set Evaluation Metrics:")
    print(json.dumps(metrics, indent=2))

    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_history(history, args.assets_dir / "training_curves.png")
    plot_confusion_matrix(cm, args.assets_dir / "confusion_matrix.png")
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
