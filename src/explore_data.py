
from data_loader import load_dataset, DATA_DIR

import pandas as pd

# Load training and testing data
X_train, y_train, subjects_train = load_dataset("train")
X_test, y_test, subjects_test = load_dataset("test")

# Read activity names
activity_labels = pd.read_csv(
    DATA_DIR / "activity_labels.txt",
    sep=r"\s+",
    header=None,
    names=["activity_id", "activity_name"]
)

# Map numeric labels to activity names
label_map = dict(zip(
    activity_labels["activity_id"],
    activity_labels["activity_name"]
))

y_train_names = y_train.map(label_map)
y_test_names = y_test.map(label_map)

print("\nWEARSENSE AI - ACTIVITY EXPLORATION")
print("=" * 45)

print("\nActivity names:")
for activity_id, activity_name in label_map.items():
    print(f"{activity_id}: {activity_name}")

print("\nTraining activity distribution:")
print(y_train_names.value_counts().sort_index())

print("\nTesting activity distribution:")
print(y_test_names.value_counts().sort_index())

print("\nMissing values in training data:", X_train.isnull().sum().sum())
print("Missing values in testing data:", X_test.isnull().sum().sum())

print("\nDuplicate training rows:", X_train.duplicated().sum())
print("Duplicate testing rows:", X_test.duplicated().sum())

print("\nExploration completed successfully!")
