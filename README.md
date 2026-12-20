# WearSense AI

**Human Activity Recognition Using Smartphone Inertial Sensor Data**

WearSense AI is a machine learning and deep learning research prototype for recognizing human physical activities using smartphone inertial sensor data.

The project explores two approaches: traditional machine learning using engineered features and deep learning using raw time-series sensor signals.

## Research Objectives

- Explore inertial sensor data for human activity recognition.
- Compare feature-based machine learning with raw-signal deep learning.
- Evaluate model performance on an independent test set.
- Visualize experimental results through an interactive Streamlit dashboard.

## Dataset

This project uses the [UCI Human Activity Recognition Using Smartphones Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

Dataset overview:

- Training samples: 7,352
- Testing samples: 2,947
- Sensor channels: 9
- Time steps per sample: 128
- Training subjects: 21
- Testing subjects: 9
- Activity classes: 6

The six activities are:

1. WALKING
2. WALKING_UPSTAIRS
3. WALKING_DOWNSTAIRS
4. SITTING
5. STANDING
6. LAYING

**Dataset setup:** Download and extract the dataset into `data/raw/`. The extracted files should be accessible at:

`data/raw/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/`

The expected folder contains `train/`, `test/`, `features.txt`, and `activity_labels.txt`.

## Models

### 1. Random Forest

- Input: 561 engineered features
- Estimators: 300
- Random state: 42

### 2. 1D Convolutional Neural Network

- Input: 9 raw sensor channels
- Sequence length: 128 time steps
- Architecture: Three Conv1D layers
- Optimizer: Adam
- Early stopping based on validation loss
- Subject-independent validation split

## Experimental Results

| Metric | Random Forest | 1D CNN |
|---|---:|---:|
| Accuracy | 92.87% | 93.48% |
| Weighted Precision | 92.99% | 93.65% |
| Weighted Recall | 92.87% | 93.48% |
| Weighted F1-score | 92.85% | 93.41% |

The CNN achieved a 0.61 percentage-point improvement in test accuracy over the Random Forest baseline.

These are results from the current experimental configuration and are not claims of clinical validation.

## Project Structure

```text
WearSense-AI/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── random_forest.joblib
│   └── wearsense_cnn.pth
├── notebooks/
├── reports/
├── results/
│   ├── random_forest_metrics.json
│   ├── random_forest_classification_report.csv
│   ├── random_forest_confusion_matrix.png
│   ├── random_forest_feature_importance.png
│   ├── cnn_metrics.json
│   ├── cnn_classification_report.txt
│   ├── cnn_confusion_matrix.png
│   ├── cnn_training_curves.png
│   └── activity_distribution.png
├── src/
│   ├── data_loader.py
│   ├── explore_data.py
│   ├── eda.py
│   ├── train_random_forest.py
│   ├── cnn_data_loader.py
│   └── cnn_train.py
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/WearSense-AI.git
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
pip install numpy pandas scikit-learn matplotlib seaborn torch streamlit joblib
```

## Running the Experiments

Verify the dataset:

```bash
python src/data_loader.py
python src/cnn_data_loader.py
```

Run the Random Forest experiment:

```bash
python src/train_random_forest.py
```

Run the CNN experiment:

```bash
python src/cnn_train.py
```

## Launching the Dashboard

```bash
streamlit run app/app.py
```

The dashboard provides:

- Research overview
- Model performance comparison
- Dataset exploration
- Confusion matrices and CNN training curves

## Limitations

- The experiments use the UCI smartphone inertial sensor dataset.
- The project does not include physical wearable hardware integration.
- The prototype has not undergone clinical validation.
- Results are specific to the current dataset and experimental configuration.

## Technologies

Python · PyTorch · Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · Streamlit

## Author

**Rubab Shahzadi**

GitHub: [RubabShahzadi](https://github.com/RubabShahzadi)

---

*WearSense AI — A research prototype exploring machine learning and deep learning for human activity recognition.*