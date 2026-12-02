# Automated Multi-Class Skin Lesion Classification

An automated dermatoscopic skin lesion triage classifier built using transfer learning on the **HAM10000** dataset, developed for the **Big Data & Analytics Association (BDAA) Research Gala** at The Ohio State University.

**Live Interactive App:** [Launch Streamlit Classifier](https://ham10000-skin-lesion-classifier-9hxjsbgjlrfdt4uvtgzwfv.streamlit.app/)

> **Disclaimer:** This is an academic research prototype built for educational demonstration only and is not intended for medical diagnosis.

---

## Overview
Early detection of malignant skin lesions significantly improves patient survival, yet manual dermatoscopic screening is constrained by specialist availability and visual overlap between benign nevi and early-stage melanoma. This project fine-tunes a lightweight **MobileNetV2** convolutional neural network in PyTorch to classify dermatoscopic images across seven diagnostic categories in real time.

## Dataset & Preprocessing
* **Dataset:** [HAM10000 ("Human Against Machine with 10000 training images")](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) containing 10,015 dermatoscopic images across 7 classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`), with over 50% confirmed via histopathology.
* **Leakage Prevention:** Because multiple images exist per physical lesion (`lesion_id`), the dataset was split using an 80/20 group-shuffled split on `lesion_id` (`7,991` training / `2,024` validation images).
* **Class Imbalance Handling:** Benign melanocytic nevi (`nv`) represent ~67% of the dataset. A class-weighted Cross-Entropy Loss was applied during training to prioritize sensitivity on rare malignant categories.
* **Augmentations:** Images were resized to `224x224`, normalized using ImageNet statistics, and augmented with random horizontal/vertical flips and 20-degree rotations.

## Validation Results (n = 2,024)
* **Overall Accuracy:** 78.4%
* **Weighted F1-Score:** 0.80
* **Macro F1-Score:** 0.68
* **Macro Recall:** 0.75

| Diagnostic Category | Code | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Actinic Keratoses / Bowen's Disease | `akiec` | 0.49 | 0.84 | 0.62 | 67 |
| Basal Cell Carcinoma | `bcc` | 0.77 | 0.72 | 0.75 | 90 |
| Benign Keratosis-like Lesions | `bkl` | 0.68 | 0.75 | 0.71 | 243 |
| Dermatofibroma | `df` | 0.44 | 0.44 | 0.44 | 18 |
| Melanoma | `mel` | 0.47 | 0.78 | 0.59 | 236 |
| Melanocytic Nevi | `nv` | 0.96 | 0.79 | 0.87 | 1,336 |
| Vascular Lesions | `vasc` | 0.65 | 0.91 | 0.76 | 34 |

## Repository Structure
* `app.py` — Streamlit web application for real-time image upload, PyTorch inference, and class probability visualization.
* `ham10000_mobilenetv2.pth` — Fine-tuned MobileNetV2 model weights.
* `requirements.txt` — Python dependencies for Streamlit Cloud deployment.
* Sample `.jpg` images — Example dermatoscopic lesions for quick testing.

## Run Locally
```bash
git clone [https://github.com/snehanmukherjee/ham10000-skin-lesion-classifier.git](https://github.com/snehanmukherjee/ham10000-skin-lesion-classifier.git)
cd ham10000-skin-lesion-classifier
pip install -r requirements.txt
streamlit run app.py
