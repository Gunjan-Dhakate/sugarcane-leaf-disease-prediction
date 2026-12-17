# 🌱 AI-Based Sugarcane Leaf Disease Detection and Classification

##code link : https://colab.research.google.com/drive/1i4aNOj9fJ76onKuJk7lmGLJovUYhMVqx?usp=sharing

## 📌 Project Overview

Sugarcane is one of the most important cash crops worldwide, contributing significantly to the agricultural economy. Early identification of leaf diseases is essential to prevent yield loss and improve crop productivity. This project presents an Artificial Intelligence and Machine Learning-based framework for automatic detection and classification of sugarcane leaf diseases using deep learning techniques.

The system analyzes sugarcane leaf images and classifies them into different disease categories using state-of-the-art Convolutional Neural Network (CNN) architectures and Transfer Learning models.

---

## 🎯 Objectives

- Detect diseases in sugarcane leaves automatically.
- Reduce dependency on manual inspection.
- Improve disease diagnosis accuracy.
- Assist farmers in taking timely preventive measures.
- Compare multiple deep learning architectures for optimal performance.

---

## 🦠 Disease Classes

The dataset consists of five classes:

1. Healthy Leaf
2. Mosaic Disease
3. Red Rot
4. Rust Disease
5. Yellow Leaf Disease

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-Learn
- Google Colab / Jupyter Notebook

---

## 🏗️ Project Architecture

```text
Sugarcane Leaf Image
          │
          ▼
   Image Preprocessing
   (Resize, Normalize)
          │
          ▼
    Data Augmentation
          │
          ▼
 Feature Extraction using
 Deep Learning Models
          │
          ▼
 Disease Classification
          │
          ▼
 Predicted Disease Class
```

---

## 📂 Dataset Preparation

### Preprocessing Steps

- Image resizing to 224 × 224 pixels
- Pixel normalization
- Data augmentation:
  - Rotation
  - Zooming
  - Horizontal Flip
  - Width and Height Shift

### Dataset Split

| Dataset | Percentage |
|----------|------------|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

---

## 🤖 Deep Learning Models Evaluated

### 1. CNN (Custom Model)

A custom convolutional neural network built from scratch consisting of:

- Convolution Layers
- ReLU Activation
- Max Pooling
- Dropout
- Fully Connected Layers
- Softmax Classifier

---

### 2. VGG16

- 16-layer deep CNN architecture
- Transfer learning from ImageNet weights
- Strong feature extraction capability

---

### 3. ResNet50

- Residual learning architecture
- Skip connections to overcome vanishing gradients
- Suitable for deeper networks

---

### 4. MobileNetV2

- Lightweight architecture
- Efficient for deployment on mobile and edge devices
- Reduced computational complexity

---

### 5. EfficientNetB0

- Compound scaling approach
- Optimized balance between accuracy and computational cost

---

### 6. DenseNet201

- Dense connectivity between layers
- Better feature reuse
- Improved gradient flow
- Achieved the best performance among all tested models

---

## 📊 Model Performance

| Model | Accuracy (%) |
|---------|------------|
| CNN | 91.80 |
| VGG16 | 95.23 |
| ResNet50 | 97.09 |
| MobileNetV2 | 96.56 |
| EfficientNetB0 | 98.34 |
| DenseNet201 | 99.15 |

---

## 📈 Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Formulas

Accuracy:

\[
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
\]

Precision:

\[
Precision = \frac{TP}{TP + FP}
\]

Recall:

\[
Recall = \frac{TP}{TP + FN}
\]

F1 Score:

\[
F1 = \frac{2 \times Precision \times Recall}{Precision + Recall}
\]

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Gunjan-Dhakate/sugarcane-leaf-disease-prediction.git
cd sugarcane-leaf-disease-prediction
pip install -r requirements.txt
```

---

## ▶️ Usage & Interactive Dashboard

Generate the benchmark HTML report, run tests, and launch the interactive Streamlit dashboard:

```bash
python src/disease_service.py
pytest
streamlit run dashboard.py
```
- **Static HTML Output:** Open `reports/sugarcane_benchmark_dashboard.html` in any browser.
- **Interactive Dashboard:** Run `streamlit run dashboard.py` to upload leaf images and inspect model benchmarks.

---

## 📁 Project Structure

```text
Sugarcane-Disease-Detection/
│
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   ├── CNN
│   ├── VGG16
│   ├── ResNet50
│   ├── MobileNetV2
│   ├── EfficientNetB0
│   └── DenseNet201
│
├── notebooks/
│
├── results/
│   ├── confusion_matrix
│   ├── graphs
│   └── reports
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## 🔍 Key Features

- Automated disease detection
- Transfer learning-based classification
- High classification accuracy
- Comparative analysis of six deep learning models
- Scalable and deployable framework
- Supports precision agriculture applications

---

## 🌾 Future Scope

- Mobile application deployment
- Real-time disease detection using smartphones
- Integration with IoT-based agricultural monitoring systems
- Cloud-based disease advisory platform
- Expansion to additional crop diseases

---

## 📜 License

This project is developed for academic and research purposes.

---

## ⭐ Acknowledgment

We thank our guide, institution, and all contributors who supported this research on AI-driven sugarcane disease detection and classification.
