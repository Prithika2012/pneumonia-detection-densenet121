"""Interactive Streamlit web app for DenseNet121 Chest X-Ray Pneumonia Detection."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input

st.set_page_config(
    page_title="Pneumonia Detection | DenseNet121",
    page_icon="🫁",
    layout="wide",
)

IMG_SIZE = (224, 224)
MODEL_CANDIDATES = [
    Path("models/densenet121_pneumonia.keras"),
    Path("models/densenet121_pneumonia.h5"),
]
SAMPLE_DIR = Path("sample_images")
ASSETS_DIR = Path("assets")


def preprocess_pil_image(pil_img: Image.Image) -> np.ndarray:
    rgb = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return preprocess_input(arr)


def _find_last_conv_layer(model: tf.keras.Model) -> str | None:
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
    model: tf.keras.Model,
    last_conv_layer_name: str | None = None,
) -> np.ndarray | None:
    target_layer = last_conv_layer_name or _find_last_conv_layer(model)
    if target_layer is None:
        return None

    grad_model = tf.keras.Model(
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
    base = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    cmap = matplotlib.colormaps["jet"]
    colored = cmap(heatmap)[:, :, :3]
    heatmap_img = Image.fromarray(np.uint8(colored * 255)).resize(
        IMG_SIZE, Image.Resampling.BILINEAR
    )
    return Image.blend(base, heatmap_img, alpha=alpha)


def _get_model_url() -> str | None:
    url = os.environ.get("MODEL_URL")
    if url:
        return url
    try:
        return st.secrets.get("MODEL_URL")
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading DenseNet121 model...")
def load_trained_model() -> tuple[tf.keras.Model | None, str]:
    for path in MODEL_CANDIDATES:
        if path.exists():
            return tf.keras.models.load_model(path), str(path)

    model_url = _get_model_url()
    if model_url:
        ext = ".h5" if model_url.lower().endswith(".h5") else ".keras"
        target = Path("models") / f"densenet121_pneumonia{ext}"
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(model_url, target)
        return tf.keras.models.load_model(target), str(target)

    return None, ""


st.title("🫁 Chest X-Ray Pneumonia Detection (DenseNet121)")
st.markdown(
    "Transfer-learning binary classifier (**NORMAL** vs. **PNEUMONIA**) built with "
    "ImageNet-pretrained **DenseNet121**, global average pooling, dropout regularization, "
    "and **Grad-CAM** visual explainability — by **Prithika M**."
)

st.warning(
    "**Research Prototype Only:** This application is an academic demonstration and is "
    "**not** clinically validated or intended for medical diagnosis.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Inference Controls")
    threshold = st.slider(
        "Classification Threshold (PNEUMONIA)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Probabilities above this threshold are classified as PNEUMONIA.",
    )
    show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)
    gradcam_alpha = st.slider(
        "Heatmap Opacity",
        min_value=0.1,
        max_value=0.8,
        value=0.4,
        step=0.05,
        disabled=not show_gradcam,
    )

    st.divider()
    st.subheader("Reported Test-Set Metrics")
    st.caption("Evaluated on 624 held-out test X-rays (234 Normal, 390 Pneumonia)")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "93.27%")
    c2.metric("ROC-AUC", "97.80%")
    c1.metric("Sensitivity", "96.41%")
    c2.metric("Specificity", "88.03%")
    c1.metric("Precision", "91.86%")
    c2.metric("F1-Score", "94.08%")

model, model_source = load_trained_model()

if model is None:
    st.error(
        "Trained model weights were not found. Add `MODEL_URL` in Streamlit Secrets "
        "pointing to your GitHub Release `.keras` file."
    )
else:
    st.success(f"Model loaded from `{model_source}`", icon="✅")

sample_files = sorted(
    [p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
)

selected_image: Image.Image | None = None
image_caption = ""

upload_col, sample_col = st.columns([2, 1])
with upload_col:
    uploaded = st.file_uploader(
        "Upload a Chest X-Ray Image (PNG / JPG / JPEG)",
        type=["png", "jpg", "jpeg"],
    )
with sample_col:
    if sample_files:
        choice = st.selectbox(
            "Or try a sample X-ray",
            options=["(None)"] + [p.name for p in sample_files],
        )
        if choice != "(None)" and uploaded is None:
            selected_image = Image.open(SAMPLE_DIR / choice)
            image_caption = f"Sample: {choice}"
    else:
        st.info("Upload any chest X-ray PNG/JPG on the left to test live inference.")

if uploaded is not None:
    selected_image = Image.open(uploaded)
    image_caption = f"Uploaded: {uploaded.name}"

if selected_image is not None and model is not None:
    img_array = preprocess_pil_image(selected_image)
    prob_pneumonia = float(model.predict(img_array, verbose=0).ravel()[0])
    prob_normal = 1.0 - prob_pneumonia
    is_pneumonia = prob_pneumonia > threshold
    pred_label = "PNEUMONIA" if is_pneumonia else "NORMAL"

    st.divider()
    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.subheader("Prediction")
        if is_pneumonia:
            st.error(f"**{pred_label}** (Pneumonia probability: **{prob_pneumonia:.2%}**)")
        else:
            st.success(f"**{pred_label}** (Normal probability: **{prob_normal:.2%}**)")

        st.progress(min(max(prob_pneumonia, 0.0), 1.0), text=f"PNEUMONIA score: {prob_pneumonia:.2%}")
        st.caption(f"Decision rule: score > {threshold:.2f} → PNEUMONIA; otherwise NORMAL.")

    with res_col2:
        st.subheader("Visual Inspection")
        if show_gradcam:
            heatmap = make_gradcam_heatmap(img_array, model)
            if heatmap is not None:
                overlay = overlay_gradcam(selected_image, heatmap, alpha=gradcam_alpha)
                v1, v2 = st.columns(2)
                v1.image(selected_image, caption=image_caption, use_container_width=True)
                v2.image(overlay, caption="Grad-CAM Attention Overlay", use_container_width=True)
            else:
                st.image(selected_image, caption=image_caption, use_container_width=True)
        else:
            st.image(selected_image, caption=image_caption, use_container_width=True)

with st.expander("View Training Curves, Confusion Matrix & Architecture"):
    wf = ASSETS_DIR / "workflow.png"
    tc = ASSETS_DIR / "training_curves.png"
    cm_img = ASSETS_DIR / "confusion_matrix.png"
    if wf.exists():
        st.image(str(wf), caption="End-to-End DenseNet121 Pipeline", use_container_width=True)
    p1, p2 = st.columns(2)
    if tc.exists():
        p1.image(str(tc), caption="Training & Validation Accuracy and Loss", use_container_width=True)
    if cm_img.exists():
        p2.image(str(cm_img), caption="Test-Set Confusion Matrix (n = 624)", use_container_width=True)
