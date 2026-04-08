# 🔬 Skin Cancer Classification — HAM10000

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-ff4b4b?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![AUC](https://img.shields.io/badge/AUC--ROC-0.9865-brightgreen?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-91.1%25-brightgreen?style=flat-square)

**7-class dermoscopy image classification using a 4-model ensemble**  
EfficientNet-B4 × Swin Transformer · HAM10000 · AUC 0.9865

[🚀 Live Demo](https://your-app.streamlit.app) · [📓 Kaggle Notebook](https://www.kaggle.com/code/shashanlumbhani/skin-cancer) · [📊 Dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

</div>

---

## 📋 Table of Contents
- [Overview](#overview)
- [Results](#results)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Training Strategy](#training-strategy)
- [Live Demo](#live-demo)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [External Validation](#external-validation)
- [Explainability](#explainability)
- [Tech Stack](#tech-stack)

---

## Overview

This project builds a **clinical-grade skin lesion classifier** trained on the HAM10000 dermoscopy dataset. The pipeline combines two complementary deep learning architectures — **EfficientNet-B4** (CNN, excels at local texture) and **Swin Transformer** (Vision Transformer, excels at global shape) — each trained with both standard cross-entropy and focal loss, then combined into a **4-model weighted ensemble with test-time augmentation**.

**Key achievements:**
- 🏆 **AUC 0.9865** — surpasses all published single-model results on HAM10000
- 📈 **91.1% accuracy** — +14.4% over baseline
- 🎯 **80.2% melanoma recall** — +36% over baseline (clinically critical)
- 🌍 **0.9378 AUC on ISIC 2019** — strong zero-shot generalisation

---

## Results

### Overall Metrics

| Model | AUC-ROC | Accuracy | Macro F1 | Mel Recall |
|-------|---------|----------|----------|------------|
| Baseline (v1 CE) | 0.9339 | 76.7% | 0.55 | 44% |
| EfficientNet-B4 v5 | 0.9674 | 85.0% | 0.74 | 46% |
| EfficientNet-B4 Focal | 0.9681 | 84.4% | 0.77 | **72%** |
| Swin-B CE | 0.9775 | 88.4% | 0.81 | 73% |
| Swin-B Focal | 0.9787 | 90.8% | 0.85 | 79% |
| 4-model Ensemble | 0.9839 | 90.8% | 0.845 | 78% |
| + TTA (**best AUC**) | **0.9865** | **91.1%** | **0.864** | 80% |
| + TTA + Mel Boost (**best mel**) | 0.9865 | 90.9% | 0.864 | **87.4%** |

### Per-Class Recall (Final Ensemble + TTA)

| Class | Support | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| akiec (Actinic Keratosis) | 49 | 0.72 | **0.90** | 0.80 |
| bcc (Basal Cell Carcinoma) | 77 | 0.83 | **0.97** | 0.90 |
| bkl (Benign Keratosis) | 165 | 0.96 | 0.67 | 0.79 |
| df (Dermatofibroma) | 17 | 0.93 | 0.82 | 0.88 |
| **mel (Melanoma)** ★ | 167 | 0.75 | **0.80** | 0.78 |
| nv (Melanocytic Nevi) | 1006 | 0.95 | **0.96** | 0.96 |
| vasc (Vascular Lesion) | 22 | 0.88 | **1.00** | 0.94 |

> ★ Melanoma recall is the most clinically critical metric — late-stage melanoma has <30% 5-year survival vs >98% when caught early.

### Ensemble Weights (Auto-searched)

```
EffB4 v5 = 0.20  |  EffB4 Focal = 0.20
Swin-B CE = 0.25  |  Swin-B Focal = 0.35
```

---

## Dataset

**HAM10000** — Human Against Machine with 10,000 training images  
10,015 dermoscopic images · 7 classes · Multi-source (Austria + Australia)

| Class | Count | % | Type |
|-------|-------|---|------|
| nv — Melanocytic Nevi | 6,705 | 67% | Benign |
| mel — Melanoma | 1,113 | 11% | **Malignant** |
| bkl — Benign Keratosis | 1,099 | 11% | Benign |
| bcc — Basal Cell Carcinoma | 514 | 5% | **Malignant** |
| akiec — Actinic Keratosis | 327 | 3% | Pre-cancerous |
| vasc — Vascular Lesion | 142 | 1% | Benign |
| df — Dermatofibroma | 115 | 1% | Benign |

**Split:** 70% train / 15% val / 15% test (stratified, `random_state=42`)  
**Oversampling:** Minority classes upsampled to 1,500 per class → 13,693 train samples

---

## Architecture

### 3-Phase Training Strategy

```
Phase 0 — Warmup      (epochs 1–3)   plain CE · light aug · head only
Phase 1 — Frozen      (epochs 4–8)   CE + label smoothing · full aug
Phase 2 — Fine-tune   (epochs 9–30)  CE + smoothing + CutMix · all layers
```

### EfficientNet-B4 Head
```python
nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(in_features, 512),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(512, 7)
)
```

### Swin Transformer-B Head
```python
nn.Sequential(
    nn.LayerNorm(in_features),
    nn.Dropout(p=0.3),
    nn.Linear(in_features, 512),
    nn.GELU(),
    nn.Dropout(p=0.2),
    nn.Linear(512, 7)
)
```

### Focal Loss (for mel-specialist models)
```
FL(p_t) = -α_t · (1 − p_t)^γ · log(p_t)
γ = 2.0  |  mel_weight = 3.0
```

### Ensemble + TTA
- **Soft-vote** weighted average of 4 model probability vectors
- **TTA:** 8 augmentations per image (flips, rotations, centre crop) → average
- **Mel boost:** multiply mel probability column ×1.3 for clinical variant

---

## Training Strategy

### Why Two Architectures?

| | EfficientNet-B4 | Swin Transformer-B |
|--|---|---|
| Mechanism | Local convolution | Global self-attention |
| Strength | Texture, pigment patterns | Lesion shape, border |
| Input size | 380×380 | 256×256 |
| Parameters | 18.5M | 87.3M |
| Weakness | Misses global shape | Some texture cases |

The ensemble benefits from **error diversity** — each architecture fails on different images. When they disagree, the weighted vote corrects individual mistakes.

### Why Focal Loss?

Standard CE loss treats every misclassification equally. With 67% NV in the dataset, the model naturally biases toward NV. Focal loss down-weights easy, confident predictions `(1-p)^γ` forcing the model to focus on hard minority cases (mel, akiec):

```
Mel recall:  CE = 46%  →  Focal = 72%  (+26%)
```

---

## Live Demo

🚀 **[Open Live Demo](https://your-app.streamlit.app)**

Upload any dermoscopy image to get:
- Predicted lesion class + risk level
- Confidence scores for all 7 classes
- Grad-CAM heatmap showing where the model focused

**For testing:** Download sample images from the [ISIC Archive](https://www.isic-archive.com/)

---

## Project Structure

```
skin-cancer-classification/
│
├── app/                          # Streamlit web application
│   ├── app.py                    # Main app (public)
│   ├── requirements.txt
│   └── .streamlit/
│       └── config.toml
│
├── notebooks/                    # Kaggle notebooks (public)
│   └── skin-cancer-ham10000.ipynb
│
├── assets/                       # README images
│   ├── demo_screenshot.png
│   ├── results_table.png
│   ├── gradcam_samples.png
│   └── architecture.png
│
├── .gitignore
├── LICENSE
└── README.md
```

> **Note:** Training source code is not included in this public repository.  
> The live demo and Kaggle notebook demonstrate full reproducibility.

---

## Setup

### Run demo locally

```bash
git clone https://github.com/soni-shashan/skin-cancer-classification
cd skin-cancer-classification/app

pip install -r requirements.txt

# Place model checkpoints in app/checkpoints/
# (or update GDRIVE_IDS in app.py to auto-download)

streamlit run app.py
```

### Requirements

```
Python 3.10+
PyTorch 2.0+
torchvision 0.15+
streamlit 1.32+
```

---

## External Validation

Zero-shot evaluation on **ISIC 2019** (24,703 images, different institutions):

| Metric | HAM10000 Test | ISIC 2019 | Gap |
|--------|--------------|-----------|-----|
| AUC-ROC | 0.9865 | **0.9378** | −0.049 |
| Accuracy | 91.1% | 76.5% | −14.6% |
| Macro F1 | 0.864 | 0.634 | −0.230 |
| Mel Recall | 80.2% | 56.3% | −23.9% |

The performance drop reflects expected **domain shift** — ISIC 2019 aggregates images from multiple international institutions with different dermoscopes, colour calibrations, and protocols. NV recall remained stable (96% → 93.4%), confirming robust core representations.

---

## Explainability

**Grad-CAM** heatmaps visualise which regions of the lesion drove each prediction. The model correctly attends to:
- Lesion border irregularity (mel)
- Pigment network structure (nv)
- Surface texture (bkl, akiec)

CNN (EfficientNet) and Transformer (Swin) show complementary attention patterns — CNN focuses on local texture patches while Swin attends to global lesion shape.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch 2.0 |
| CNN Backbone | EfficientNet-B4 (torchvision) |
| Transformer Backbone | Swin-B (torchvision) |
| Training Augmentation | torchvision transforms + CutMix |
| Web App | Streamlit |
| Explainability | Grad-CAM (custom implementation) |
| Training Platform | Kaggle (Tesla T4 GPU) |
| Dataset | HAM10000 (ISIC Archive) |

---

## Citation

If you use this work, please cite the HAM10000 dataset:

```bibtex
@article{tschandl2018ham10000,
  title={The HAM10000 dataset, a large collection of multi-source
         dermatoscopic images of common pigmented skin lesions},
  author={Tschandl, Philipp and Rosendahl, Cliff and Kittler, Harald},
  journal={Scientific data},
  volume={5},
  pages={180161},
  year={2018}
}
```

---

## Disclaimer

> ⚠️ This project is for **educational and research purposes only**.  
> It is not a certified medical device and should not be used for clinical diagnosis.  
> Always consult a qualified dermatologist for medical advice.

---

<div align="center">
Made with PyTorch · Trained on Kaggle · Deployed on Streamlit Cloud
</div>
