# DS-Projects
This Repository includes Data Science and Machine Learning projects from basics to advanced mostly done in jupyter notebook or google collab.  


# Project -2
# 🎗️ Breast Cancer Classification with a Neural Network

A complete machine learning project built in Python using **TensorFlow/Keras** and **Scikit-Learn** to classify breast cancer tumors as either **Benign** or **Malignant**.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Characteristics](#-dataset-characteristics)
- [Project Workflow & Methodology](#-project-workflow--methodology)
- [Model Architecture](#-model-architecture)
- [Results & Performance](#-results--performance)
- [Key Insights](#-key-insights)
- [Getting Started & Installation](#-getting-started--installation)
- [Usage](#-usage)

---

## 🔍 Project Overview
Early and accurate detection of breast cancer is vital for effective treatment. This project utilizes the well-known **Breast Cancer Wisconsin (Diagnostic) Dataset** to train a simple Artificial Neural Network (ANN) capable of distinguishing between benign and malignant tumors based on numerical features extracted from fine-needle aspiration (FNA) digitized images[cite: 1].

---

## 📊 Dataset Characteristics
* **Source:** Scikit-Learn built-in dataset (`sklearn.datasets.load_breast_cancer`)[cite: 1] / UCI ML Repository.
* **Total Samples:** 569 instances[cite: 1].
* **Features:** 30 numeric predictive attributes[cite: 1] (mean, standard error, and "worst" values for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension).
* **Target Classes:** 
  * `0` — Malignant (212 samples)[cite: 1]
  * `1` — Benign (357 samples)[cite: 1]
* **Missing Values:** None[cite: 1].

---

## ⚙️ Project Workflow & Methodology
1. **Data Collection & Preparation:** Loaded the dataset[cite: 1] and structured it into a Pandas DataFrame for exploratory data analysis (EDA).
2. **Exploratory Data Analysis:** Inspected statistical distributions, class imbalances, and feature differences across target labels[cite: 1].
3. **Data Splitting:** Partitioned the data into training (80%) and testing (20%) sets using `train_test_split`[cite: 1].
4. **Feature Standardization:** Scaled all features using `StandardScaler` to ensure zero mean and unit variance, preventing variables with larger scales from dominating gradient descent[cite: 1].
5. **Neural Network Construction:** Built a Sequential Keras model[cite: 1].
6. **Training & Evaluation:** Compiled the model with the Adam optimizer and trained it over 10 epochs[cite: 1], monitoring training vs. validation accuracy and loss.
7. **Predictive System:** Developed a robust inference pipeline to classify new, unseen data points[cite: 1].

---

## 🧠 Model Architecture
The neural network model is constructed using `tf.keras.Sequential`[cite: 1]:
* **Input / Flatten Layer:** Accepts the 30 standardized input features[cite: 1].
* **Hidden Layer:** Dense layer with **20 neurons** and **ReLU** activation function[cite: 1].
* **Output Layer:** Dense layer with **2 neurons** and **Sigmoid / Softmax** activation for binary classification[cite: 1].
* **Compilation Loss:** `sparse_categorical_crossentropy` with `adam` optimizer[cite: 1].

---

## 📈 Results & Performance
* **Training Accuracy:** ~97.07%[cite: 1]
* **Validation Accuracy:** ~95.65%[cite: 1]
* **Test Accuracy:** ~94.74%[cite: 1]

---

## 💡 Key Insights
* **Feature Scale Impact:** Malignant samples consistently present significantly larger mean radius, perimeter, and area values compared to benign cases, matching clinical pathology expectations[cite: 1].
* **Fast Convergence:** Because the feature space is well-separated, a lightweight single hidden-layer network achieves >94% test accuracy within just 10 epochs[cite: 1].
* **Importance of Standardization:** Standardizing features prior to training was critical to stabilize the loss curve and accelerate convergence[cite: 1].

---

## 🚀 Getting Started & Installation

### Prerequisites
Make sure you have Python installed. You can install the required libraries using pip:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
