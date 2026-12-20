# WearSense AI
### Human Activity Recognition Using Smartphone Inertial Sensor Data

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://wearableintelligence.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**Explore the live application:** [WearSense AI – Interactive Demo](https://wearableintelligence.streamlit.app/)

---

## Overview

WearSense AI is a machine learning and deep learning research prototype for Human Activity Recognition (HAR) using smartphone inertial sensor data.

The project investigates two complementary approaches to activity classification:

- **Traditional Machine Learning:** Random Forest trained on 561 engineered sensor features.
- **Deep Learning:** A 1D Convolutional Neural Network (CNN) trained on raw multichannel time-series signals.

The objective is to examine how feature-based learning and raw-signal modeling perform on human activity recognition tasks.

## Research Objectives

- Explore inertial sensor data for human activity recognition.
- Compare traditional machine learning with deep learning approaches.
- Evaluate models on the official independent test set.
- Use subject-independent validation for CNN model development.
- Present experimental results through an interactive Streamlit dashboard.

## Dataset

This project uses the [UCI Human Activity Recognition Using Smartphones Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

| Dataset characteristic | Details |
|---|---:|
| Training samples | 7,352 |
| Testing samples | 2,947 |
| Sensor channels | 9 |
| Time steps per sample | 128 |
| Training subjects | 21 |
| Testing subjects | 9 |
| Activity classes | 6 |

**Activity classes:**
1. Walking
2. Walking Upstairs
3. Walking Downstairs
4. Sitting
5. Standing
6. Laying

## Methodology

### 1. Random Forest

A traditional machine learning baseline using the dataset's 561 engineered features.

- Algorithm: Random Forest Classifier
- Number of estimators: 300
- Random state: 42
- Input: 561 features

### 2. 1D Convolutional Neural Network

A deep learning model designed to learn temporal patterns from raw inertial sensor signals.

- Input: 9 sensor channels × 128 time steps
- Architecture: Three Conv1D layers
- Optimizer: Adam
- Loss function: Cross-Entropy
- Validation: Subject-independent split using GroupShuffleSplit
- Early stopping based on validation loss

## Experimental Results

Both models were evaluated on the official UCI test set.

| Evaluation Metric | Random Forest | 1D CNN |
|---|---:|---:|
| Accuracy | 92.87% | **93.48%** |
| Weighted Precision | 92.99% | **93.65%** |
| Weighted Recall | 92.87% | **93.48%** |
| Weighted F1-score | 92.85% | **93.41%** |

The 1D CNN achieved a 0.61 percentage-point improvement in test accuracy over the Random Forest baseline under the current experimental configuration.

These results represent an experimental comparison and do not establish statistical significance or clinical effectiveness.

## Interactive Dashboard

The project includes a Streamlit application for exploring the dataset and model evaluation results.

**[Launch WearSense AI Live Demo →](https://wearableintelligence.streamlit.app/)**

Dashboard sections:

- Research Overview
- Model Comparison
- Dataset Explorer
- Model Results

## Project Structure

```text
WearSense-AI/
│
├── app/
│   └── app.py
│
├── models/
│   ├── random_forest.joblib
│   └── wearsense_cnn.pth
│
├── results/
│   ├── activity_distribution.png
│   ├── feature_distributions.png
│   ├── pca_activity_projection.png
│   ├── cnn_metrics.json
│   ├── cnn_training_history.json
│   ├── cnn_classification_report.txt
│   ├── cnn_confusion_matrix.png
│   ├── cnn_training_curves.png
│   ├── random_forest_metrics.json
│   ├── random_forest_classification_report.csv
│   ├── random_forest_confusion_matrix.png
│   └── random_forest_feature_importance.csv
│
├── src/
│   ├── data_loader.py
│   ├── explore_data.py
│   ├── eda.py
│   ├── train_random_forest.py
│   ├── cnn_data_loader.py
│   └── cnn_train.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/RubabShahzadi/WearSense-AI.git
cd WearSense-AI
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Setup

Download and extract the UCI HAR dataset into:

```text
data/raw/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/
```

Ensure the extracted directory contains the `train/`, `test/`, `features.txt`, and `activity_labels.txt` files.

### Run the Experiments

Explore the dataset:

```bash
python src/explore_data.py
```

Run exploratory data analysis:

```bash
python src/eda.py
```

Train the Random Forest model:

```bash
python src/train_random_forest.py
```

Train the CNN model:

```bash
python src/cnn_train.py
```

### Launch the Dashboard

```bash
streamlit run app/app.py
```

## Limitations

- Experiments use the UCI smartphone inertial sensor dataset.
- No physical wearable hardware integration has been implemented.
- The prototype has not undergone clinical validation.
- Results are specific to the selected dataset and experimental configuration.
- The project is a research prototype, not a medical or diagnostic system.

## Technologies

Python · PyTorch · Scikit-learn · NumPy · Pandas · Matplotlib · Seaborn · Streamlit

## Author

**Rubab Shahzadi**

- GitHub: [@RubabShahzadi](https://github.com/RubabShahzadi)
- Project Repository: [WearSense AI](https://github.com/RubabShahzadi/WearSense-AI)
- Live Application: [wearableintelligence.streamlit.app](https://wearableintelligence.streamlit.app/)

---

*WearSense AI — Exploring machine learning and deep learning approaches for human activity recognition using inertial sensor data.*
