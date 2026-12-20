
from pathlib import Path
import pandas as pd


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "human+activity+recognition+using+smartphones"
    / "UCI HAR Dataset"
    / "UCI HAR Dataset"
)


def make_unique_names(names):
    """Make duplicate feature names unique without changing their meaning."""
    seen = {}
    unique_names = []

    for name in names:
        count = seen.get(name, 0)

        if count == 0:
            unique_names.append(name)
        else:
            unique_names.append(f"{name}__dup{count + 1}")

        seen[name] = count + 1

    return unique_names


def load_dataset(split="train"):
    """
    Load UCI HAR feature data, activity labels,
    and subject identifiers.
    """

    if split not in ("train", "test"):
        raise ValueError("Split must be 'train' or 'test'.")

    split_dir = DATA_DIR / split

    features_path = split_dir / f"X_{split}.txt"
    labels_path = split_dir / f"y_{split}.txt"
    subjects_path = split_dir / f"subject_{split}.txt"

    # Load feature data
    X = pd.read_csv(
        features_path,
        sep=r"\s+",
        header=None
    )

    # Load activity labels
    y = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None
    ).iloc[:, 0]

    # Load subject identifiers
    subjects = pd.read_csv(
        subjects_path,
        sep=r"\s+",
        header=None
    ).iloc[:, 0]

    # Read original feature names
    feature_names = pd.read_csv(
        DATA_DIR / "features.txt",
        sep=r"\s+",
        header=None,
        index_col=0
    )[1].tolist()

    # Make duplicate feature names unique
    unique_feature_names = make_unique_names(feature_names)

    # Assign feature names
    X.columns = unique_feature_names

    return X, y, subjects


if __name__ == "__main__":

    X_train, y_train, subjects_train = load_dataset("train")
    X_test, y_test, subjects_test = load_dataset("test")

    print("WEARSENSE AI - DATASET VERIFICATION")
    print("-" * 45)

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("Total features:", X_train.shape[1])

    print("Training activities:", sorted(y_train.unique()))
    print("Testing activities:", sorted(y_test.unique()))

    print("Unique training subjects:", subjects_train.nunique())
    print("Unique testing subjects:", subjects_test.nunique())

    print(
        "Unique feature names:",
        X_train.columns.nunique()
    )

    print("\nTraining data preview:")
    print(X_train.iloc[:5, :5])

    print("\nDataset verification completed successfully!")
