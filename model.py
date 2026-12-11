"""DenseNet121 transfer-learning model and Grad-CAM explainability utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image
import matplotlib.cm as cm
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def build_densenet121_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-4,
    train_backbone: bool = False,
) -> Model:
    """Build and compile the DenseNet121 binary classification model.

    Matches the reported architecture:
    - ImageNet-pretrained DenseNet121 backbone (frozen by default)
    - GlobalAveragePooling2D -> Dropout(0.3) -> Dense(1, activation='sigmoid')
    - Adam optimizer (lr=1e-4), binary cross-entropy loss
    """
    backbone = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    backbone.trainable = train_backbone

    x = GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    x = Dropout(dropout_rate, name="head_dropout")(x)
    outputs = Dense(1, activation="sigmoid", name="pneumonia_prob")(x)

    model = Model(inputs=backbone.input, outputs=outputs, name="DenseNet121_Pneumonia")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def preprocess_pil_image(pil_img: Image.Image) -> np.ndarray:
    """Resize a PIL image to 224x224 RGB and apply DenseNet preprocessing."""
    rgb = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return preprocess_input(arr)


def _find_last_conv_layer(model: Model) -> str | None:
    """Locate the last 4D feature-map layer (typically 'relu' in DenseNet121)."""
    for preferred in ("relu", "conv5_block16_concat"):
        try:
            layer = model.get_layer(preferred)
            if len(layer.output.shape) == 4:
                return preferred
        except ValueError:
            pass

    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except AttributeError:
            continue
    return None


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: Model,
    last_conv_layer_name: str | None = None,
) -> np.ndarray | None:
    """Generate a normalized 2D Grad-CAM heatmap for the positive (PNEUMONIA) class."""
    target_layer = last_conv_layer_name or _find_last_conv_layer(model)
    if target_layer is None:
        return None

    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_channel = predictions[:, 0]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) == 0.0:
        return np.zeros(heatmap.shape, dtype=np.float32)
    heatmap /= max_val
    return heatmap.numpy()


def overlay_gradcam(
    pil_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> Image.Image:
    """Blend a Grad-CAM heatmap over the original chest X-ray image."""
    base = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    colored = cm.get_cmap("jet")(heatmap)[:, :, :3]
    heatmap_img = Image.fromarray(np.uint8(colored * 255)).resize(
        IMG_SIZE, Image.Resampling.BILINEAR
    )
    return Image.blend(base, heatmap_img, alpha=alpha)
