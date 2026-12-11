"""Command-line inference script for a single chest X-ray image."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
import tensorflow as tf

from model import make_gradcam_heatmap, overlay_gradcam, preprocess_pil_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Pneumonia inference on a chest X-ray.")
    parser.add_argument("--image", type=Path, required=True, help="Path to chest X-ray image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/densenet121_pneumonia.keras"),
        help="Path to trained Keras model (.keras or .h5).",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    parser.add_argument(
        "--gradcam_out",
        type=Path,
        default=None,
        help="Optional output path to save a Grad-CAM heatmap overlay.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = tf.keras.models.load_model(args.model)

    pil_img = Image.open(args.image)
    img_array = preprocess_pil_image(pil_img)
    prob = float(model.predict(img_array, verbose=0).ravel()[0])
    label = "PNEUMONIA" if prob > args.threshold else "NORMAL"

    print(f"Image: {args.image}")
    print(f"Prediction: {label}")
    print(f"Pneumonia Probability: {prob:.4f} (threshold={args.threshold:.2f})")

    if args.gradcam_out is not None:
        heatmap = make_gradcam_heatmap(img_array, model)
        if heatmap is not None:
            overlay = overlay_gradcam(pil_img, heatmap)
            args.gradcam_out.parent.mkdir(parents=True, exist_ok=True)
            overlay.save(args.gradcam_out)
            print(f"Saved Grad-CAM overlay to {args.gradcam_out}")


if __name__ == "__main__":
    main()
