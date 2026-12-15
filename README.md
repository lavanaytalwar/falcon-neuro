# 🦅 Falcon-Neuro: Off-Road Semantic Segmentation
### PayLoad Fintech Hackathon 2026 | Track 2: Computer Vision

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![DINOv2](https://img.shields.io/badge/Backbone-DINOv2--Large-00f0ff?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)

> **Achieving 53.07% mIoU on unstructured desert terrain using Vision Transformers and Attention Gates.**

**Author:** Lavanay Talwar · [GitHub](https://github.com/lavanaytalwar) · [Portfolio](https://lavanaytalwar.github.io/portfolio) · [LinkedIn](https://linkedin.com/in/lavanay-talwar)

🏆 First Runner-Up, PayLoad by Devfolio 2026 (Computer Vision track), built as a four-person team.

Original team repository: [thetruth65/payload-offroad-segmentation-dino-attn-unet](https://github.com/thetruth65/payload-offroad-segmentation-dino-attn-unet)

---

## 🏜️ Problem Statement
Autonomous off-road navigation requires precise scene understanding to identify traversable paths vs. obstacles (rocks, logs). Unlike urban environments, off-road terrain lacks structure (lanes, signs) and contains high-frequency textures that confuse standard CNNs.

**The Challenges:** 
- **Data Scarcity:** Only 2.6k synthetic images available (Falcon Digital Twin).
- **Class Imbalance:** Sky/Landscape dominates 90% of pixels; Obstacles represent <1%.
- **Texture Ambiguity:** Distinguishing "Dry Grass" from "Dry Bushes".

---

## 🧠 Solution Architecture: DINOv2 + Attention U-Net

We propose a hybrid architecture that leverages the texture-understanding capabilities of Foundation Models with the localization precision of Attention Mechanisms.

### 1. Encoder: DINOv2 (Frozen)
- **Backbone:** Meta's `dinov2-large` (ViT-L/14).
- **Why?** Pre-trained on 142M images, it provides robust "Zero-Shot" feature extraction for textures (rocks vs. sand) without requiring massive training data.
- **Strategy:** We freeze the encoder to prevent overfitting and speed up convergence.

### 2. Decoder: Attention U-Net
- **Mechanism:** Custom **Attention Gates** in skip connections.
- **Why?** Standard skip connections pass noisy background features. Our gates use the decoder's semantic signal to "filter" the encoder's features, allowing only relevant spatial regions (obstacles) to pass through.

---

## 📊 Performance Results

Evaluated on **1,002 unseen test images**.

| Metric | Score | Note |
| :--- | :--- | :--- |
| **Global mIoU** | **53.07%** | Pixel-wise mean across all classes |
| **Pixel Accuracy** | **69.34%** | Global classification accuracy |
| **Sky IoU** | **98.09%** | Critical for Horizon/Orientation |
| **Landscape IoU** | **67.74%** | Critical for Path Planning |
| **Training Time** | **~8 Epochs** | Rapid convergence due to pre-trained weights |

### 🔍 Visualization (X-Ray Vision)
Unlike black-box models, we visualize the internal decision process using our custom inference pipeline:

1.  **Encoder Features:** Visualizing DINOv2 raw texture extraction.
2.  **Attention Maps:** Heatmaps showing the model gating noise and focusing on object boundaries.

---

## 🛠️ Setup & Usage

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/lavanaytalwar/Falcon-Neuro.git
cd Falcon-Neuro
pip install -r requirements.txt
```

### 2. Dataset Setup
This project uses the **Falcon Digital Twin** synthetic dataset.

1. **Download Data:**
   Download the **Training** and **Test** datasets respectively from the official [Falcon Duality AI Hackathon Portal](https://falcon.duality.ai/auth?destination=/secure/documentation/hackathon-segmentation-desert?utm_source=hackathon%26utm_medium=instructions%26utm_campaign=Payload).

2. **Organize Folders:**
   Extract the downloaded files and ensure your directory looks exactly like this:

data_train_test/
├── Offroad_Segmentation_Training_Dataset/ # Extracted from Training Download
│ ├── Color_Images/
│ └── Segmentation/
├── Offroad_Segmentation_testImages/ # Extracted from Test Download
│ ├── Offroad_Segmentation_testImages/ # (Ensure correct nesting if zip creates it)
│ └── Color_Images/


### 3. Data Augmentation
To handle data scarcity, we use **Albumentations** for offline augmentation (8x dataset size).
```bash
python augment_data.py
```
*Transforms applied: Horizontal Flip, Random Brightness, Gaussian Blur, ISO Noise.*

### 4. Training
We trained on **Kaggle (NVIDIA T4 x2)** using Mixed Precision (FP16).
Open the notebook to reproduce training:
```bash
# Launch Jupyter Notebook
jupyter notebook notebooks/dinov2_attn_unet_training.ipynb
```
*Config: Batch Size=2 (Accum=2), LR=8e-5, Optimizer=AdamW.*

### 5. Inference & Visualization
Run the inference script to generate segmentation masks, metrics, and layer-by-layer visualizations.
```bash
python dinov2_attn_unet_inferencing_vis.py
```
**Outputs are saved to:** `orig_test_inference_results/`

---

## ⚠️ Failure Analysis & Roadmap

While the model excels at structural understanding (Sky/Ground), it faces challenges with **Small Objects**:

### Root Cause Analysis
1.  **Spatial Resolution Loss:** DINOv2 processes images in `14x14` patches. Objects smaller than this (like small rocks/logs) suffer feature collapse in the encoder.
2.  **Long-Tail Imbalance:** For every 1 pixel of "Log", there are ~500 pixels of "Sky". The standard CrossEntropy loss optimizes for the majority class.

### Engineering Roadmap
- [ ] **Loss Function:** Switch to **Focal Loss** to penalize missing rare objects.
- [ ] **Data:** Implement **Copy-Paste Augmentation** to artificially increase obstacle density.
- [ ] **Deploy:** Export to TensorRT (FP16) for deployment on NVIDIA Jetson edge devices.

---

## 👥 Contributors

- **LAVANAY TALWAR** (@lavanaytalwar)
- **AKASH VERMA**
- **LAKSH AGRAWAL**
- **MOHIT SHARMA**

*Built for PayLoad Fintech Hackathon 2026*
