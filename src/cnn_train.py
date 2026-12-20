
from pathlib import Path
import json
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

from cnn_data_loader import load_raw_signals, DATA_DIR


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 7

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class WearSenseCNN(nn.Module):

    def __init__(self, num_classes=6):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(9, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


def main():

    print("WEARSENSE AI - 1D CNN TRAINING")
    print("=" * 50)

    # Load raw sensor data
    X_train, y_train, subjects_train = load_raw_signals("train")
    X_test, y_test, subjects_test = load_raw_signals("test")

    # Convert activity labels from 1-6 to 0-5
    y_train = y_train.astype(np.int64) - 1
    y_test = y_test.astype(np.int64) - 1

    # Subject-independent validation split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    train_idx, val_idx = next(
        splitter.split(
            X_train,
            y_train,
            groups=subjects_train
        )
    )

    X_tr = X_train[train_idx]
    y_tr = y_train[train_idx]

    X_val = X_train[val_idx]
    y_val = y_train[val_idx]

    print("\nDATA SPLIT")
    print("-" * 40)

    print("Training windows:", len(X_tr))
    print("Validation windows:", len(X_val))
    print("Official test windows:", len(X_test))

    print(
        "Training subjects:",
        np.unique(subjects_train[train_idx])
    )

    print(
        "Validation subjects:",
        np.unique(subjects_train[val_idx])
    )

    # Convert to PyTorch tensors
    train_dataset = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Initialize model
    device = torch.device("cpu")

    model = WearSenseCNN(num_classes=6).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    print("\nTRAINING STARTED")
    print("-" * 40)

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for signals, labels in train_loader:

            signals = signals.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(signals)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * signals.size(0)

        train_loss = running_loss / len(train_dataset)

        # Validation
        model.eval()

        val_loss_total = 0.0
        val_predictions = []
        val_targets = []

        with torch.no_grad():

            for signals, labels in val_loader:

                signals = signals.to(device)
                labels = labels.to(device)

                outputs = model(signals)

                loss = criterion(outputs, labels)

                val_loss_total += loss.item() * signals.size(0)

                predictions = outputs.argmax(dim=1)

                val_predictions.extend(predictions.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        val_loss = val_loss_total / len(val_dataset)

        val_accuracy = accuracy_score(
            val_targets,
            val_predictions
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # Restore best validation model
    model.load_state_dict(best_model_state)

    # Save model
    torch.save(
        model.state_dict(),
        MODELS_DIR / "wearsense_cnn.pth"
    )

    # Save training history
    with open(
        RESULTS_DIR / "cnn_training_history.json",
        "w"
    ) as file:

        json.dump(history, file, indent=4)

    # Final evaluation on untouched official test set
    model.eval()

    test_predictions = []
    test_targets = []

    with torch.no_grad():

        for signals, labels in test_loader:

            outputs = model(signals)

            predictions = outputs.argmax(dim=1)

            test_predictions.extend(
                predictions.cpu().numpy()
            )

            test_targets.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        test_targets,
        test_predictions
    )

    precision = precision_score(
        test_targets,
        test_predictions,
        average="weighted"
    )

    recall = recall_score(
        test_targets,
        test_predictions,
        average="weighted"
    )

    f1 = f1_score(
        test_targets,
        test_predictions,
        average="weighted"
    )

    labels_df = pd.read_csv(
        DATA_DIR / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"]
    )

    class_names = labels_df["activity_name"].tolist()

    print("\nFINAL TEST PERFORMANCE")
    print("-" * 40)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nCLASSIFICATION REPORT")

    report = classification_report(
        test_targets,
        test_predictions,
        target_names=class_names,
        zero_division=0
    )

    print(report)

    with open(
        RESULTS_DIR / "cnn_classification_report.txt",
        "w"
    ) as file:

        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        test_targets,
        test_predictions
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("WearSense AI - 1D CNN Confusion Matrix")
    plt.xlabel("Predicted Activity")
    plt.ylabel("Actual Activity")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cnn_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Training curves
    plt.figure(figsize=(10, 5))

    plt.plot(
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("WearSense AI - CNN Training Curves")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cnn_training_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    metrics = {
        "model": "1D CNN",
        "architecture": "3-layer Conv1D",
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "epochs_completed": len(history["train_loss"]),
        "best_validation_loss": float(best_val_loss),
        "training_samples": len(X_tr),
        "validation_samples": len(X_val),
        "testing_samples": len(X_test),
        "sensor_channels": 9,
        "time_steps": 128,
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1)
    }

    with open(
        RESULTS_DIR / "cnn_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nSAVED OUTPUTS")
    print("- models/wearsense_cnn.pth")
    print("- results/cnn_metrics.json")
    print("- results/cnn_training_history.json")
    print("- results/cnn_classification_report.txt")
    print("- results/cnn_confusion_matrix.png")
    print("- results/cnn_training_curves.png")

    print("\n1D CNN experiment completed successfully!")


if __name__ == "__main__":
    main()
