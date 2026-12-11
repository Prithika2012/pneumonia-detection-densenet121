[readme.md](https://github.com/user-attachments/files/36194795/readme.md)
# Chest X-Ray Pneumonia Detection using DenseNet121

[Live Demo](https://www.google.com/search?q=https://pneumonia-detection-densenet121-prithika2012.streamlit.app/)
[Open In Colab](https://www.google.com/search?q=https://colab.research.google.com/github/Prithika2012/pneumonia-detection-densenet121/blob/main/notebooks/train_and_export_densenet121.ipynb)
[](https://www.python.org/)
[](https://www.tensorflow.org/)
[License: MIT](https://www.google.com/search?q=LICENSE)

A deep-learning pipeline and interactive web application for binary classification of pediatric chest X-ray images into **NORMAL** and **PNEUMONIA** using an ImageNet-pretrained **DenseNet121** backbone, balanced class weighting, and **Grad-CAM** visual explainability.

> **Try it in your browser (no setup required):** Open the [Live Streamlit Demo](https://www.google.com/search?q=https://pneumonia-detection-densenet121-prithika2012.streamlit.app/) to upload a chest X-ray, adjust the classification threshold, and inspect the Grad-CAM heatmap.



## Test-Set Performance

Evaluated on an independent held-out test set of **624 chest X-ray images** (234 NORMAL, 390 PNEUMONIA):

| Metric | Result |
| :--- | :---: |
| **Accuracy** | **93.27%** |
| **Sensitivity / Recall** | **96.41%** |
| **ROC-AUC** | **97.80%** |
| **F1-Score** | **94.08%** |
| **Precision** | **91.86%** |
| **Specificity** | **88.03%** |
| **Test Loss** | **0.1845** |

**Confusion Matrix Breakdown:** 376 True Positives, 206 True Negatives, 28 False Positives, 14 False Negatives.

&lt;p align=&quot;center&quot;&gt;
  &lt;img src=&quot;assets/training_curves.png&quot; alt=&quot;Training and Validation Accuracy and Loss&quot; width=&quot;60%&quot; /&gt;
  &lt;img src=&quot;assets/confusion_matrix.png&quot; alt=&quot;Test-Set Confusion Matrix&quot; width=&quot;36%&quot; /&gt;
&lt;/p&gt;

## Model & Training Configuration

| Component | Specification |
| :--- | :--- |
| **Backbone** | `DenseNet121` (`weights="imagenet"`, `include_top=False`, frozen) |
| **Classification Head** | `GlobalAveragePooling2D` -> `Dropout(0.3)` -> `Dense(1, activation="sigmoid")` |
| **Parameters** | 7,038,529 total (1,025 trainable head / 7,037,504 frozen backbone) |
| **Input & Preprocessing** | 224 x 224 RGB, `densenet.preprocess_input` (ImageNet scaling & normalization) |
| **Training Augmentation** | Random rotation (10 deg), zoom (10%), horizontal flip (training split only) |
| **Optimization** | Adam (`lr=0.0001`), weighted binary cross-entropy, batch size 32 |
| **Callbacks** | EarlyStopping (`patience=4`, best weights restored), ReduceLROnPlateau (`factor=0.5`, `patience=2`) |

## Repository Structure

```text
pneumonia-detection-densenet121/
├── app.py                                  # Interactive Streamlit web app with Grad-CAM
├── notebooks/
│   └── train_and_export_densenet121.ipynb  # 1-click Google Colab training notebook
├── src/
│   ├── model.py                            # DenseNet121 architecture & Grad-CAM utilities
│   ├── train.py                            # Reproducible training & test evaluation pipeline
│   └── predict.py                          # Single-image CLI inference script
├── models/                                 # Place densenet121_pneumonia.keras here
├── sample_images/                          # 1-click sample X-rays for the live demo
├── assets/                                 # Pipeline diagram, training curves, confusion matrix
├── requirements.txt                        # Lightweight CPU dependencies for web deployment
├── requirements-train.txt                  # GPU/Colab training dependencies
└── LICENSE
```

## Quickstart (Run Locally)

```bash
git clone https://github.com/Prithika2012/pneumonia-detection-densenet121.git
cd pneumonia-detection-densenet121
pip install -r requirements.txt
streamlit run app.py
```

### Command-Line Inference

```bash
python src/predict.py --image sample_images/sample_pneumonia.jpeg --gradcam_out gradcam_result.png
```

### Train from Scratch

Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle (Paul Mooney, derived from Kermany et al., 2018, CC BY 4.0) and run:

```bash
pip install -r requirements-train.txt
python src/train.py --data_dir /path/to/chest_xray --epochs 15 --batch_size 32
```

## Clinical Disclaimer

This repository is an academic research prototype developed for computer-aided medical image analysis. It has not undergone external multi-center validation or regulatory review and must **not** be used for clinical diagnosis.

## Author

**Prithika M** — B.E. Biomedical Engineering, Easwari Engineering College, Chennai  
GitHub: [@Prithika2012](https://www.google.com/search?q=https://github.com/Prithika2012)
