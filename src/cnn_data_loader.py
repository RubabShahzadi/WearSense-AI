
from pathlib import Path
import numpy as np

from data_loader import DATA_DIR, load_dataset


SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def load_raw_signals(split="train"):
    """
    Load raw inertial signals from the UCI HAR dataset.

    Returns:
        X: NumPy array with shape (samples, channels, time_steps)
        y: Activity labels
        subjects: Subject identifiers
    """

    if split not in ("train", "test"):
        raise ValueError("Split must be 'train' or 'test'.")

    signal_dir = DATA_DIR / split / "Inertial Signals"

    signals = []

    for signal_name in SIGNAL_NAMES:

        file_path = signal_dir / f"{signal_name}_{split}.txt"

        signal_data = np.loadtxt(file_path)

        signals.append(signal_data)

    # Shape: (samples, 9 channels, 128 time steps)
    X = np.stack(signals, axis=1)

    # Reuse existing loader for labels and subject IDs
    _, y, subjects = load_dataset(split)

    return X.astype(np.float32), y.to_numpy(), subjects.to_numpy()


if __name__ == "__main__":

    X_train, y_train, subjects_train = load_raw_signals("train")
    X_test, y_test, subjects_test = load_raw_signals("test")

    print("WEARSENSE AI - RAW SIGNAL VERIFICATION")
    print("-" * 50)

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("Number of sensor channels:", X_train.shape[1])
    print("Time steps per sample:", X_train.shape[2])

    print("Training labels:", np.unique(y_train))
    print("Testing labels:", np.unique(y_test))

    print("Training subjects:", len(np.unique(subjects_train)))
    print("Testing subjects:", len(np.unique(subjects_test)))

    print("Training data dtype:", X_train.dtype)
    print("Missing values:", np.isnan(X_train).sum())

    print("\nRaw signal loading completed successfully!")
